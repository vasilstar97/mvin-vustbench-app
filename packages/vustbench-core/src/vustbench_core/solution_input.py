"""Synchronous validation of editable WGS84 layers, independent of the job queue."""

from copy import deepcopy
from math import ceil, isclose, isfinite
from sys import float_info

from pyproj import Transformer
from shapely import get_coordinates, transform
from shapely.errors import GEOSException
from shapely.geometry import shape

_POLYGONS = ("Polygon", "MultiPolygon")
_TYPES = {
    "zones": _POLYGONS,
    "buildings": (*_POLYGONS, "Point"),
    "services": (*_POLYGONS, "Point"),
    "roads": ("LineString", "MultiLineString"),
}
_USES = {"residential", "business", "recreation", "special", "industrial", "agriculture", "transport"}


def _number(value):
    return type(value) in (float, int) and abs(value) <= float_info.max


def _nonfinite(value, path):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _nonfinite(child, [*path, key])
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _nonfinite(child, [*path, index])
    elif type(value) in (float, int) and not _number(value):
        yield path


def _coordinates(coords, kind):
    if not isinstance(coords, list) or not coords:
        return False
    if kind == "Point":
        return (len(coords) in (2, 3) and all(map(_number, coords))
                and abs(coords[0]) <= 180 and abs(coords[1]) <= 90)
    if kind == "LineString":
        return len(coords) >= 2 and all(_coordinates(p, "Point") for p in coords)
    if kind == "Polygon":
        return all(_coordinates(r, "LineString") and len(r) >= 4 and r[0] == r[-1] for r in coords)
    return all(_coordinates(part, kind.removeprefix("Multi")) for part in coords)


def _unit(norm, point, area):
    key = "build_floor_area" if point else "site_area"
    candidates = []
    for unit in norm.get("units", []):
        size, capacity = unit.get(key), unit.get("capacity")
        if (_number(size) and size > 0 and _number(capacity)
                and capacity > 0 and float(capacity).is_integer()):
            candidates.append(unit)
    return min(candidates, key=lambda u: (abs(u[key] - area), u["capacity"]), default=None)


def _attributes(layer, props, geom, ref, norms, share, restored, checks, error):
    def fail(key, message):
        error(["properties", key], message)

    def put(key, value, source, **metadata):
        props[key] = value
        restored.append(dict(objects=[ref], field=key, value=value, source=source, **metadata))

    if layer == "zones":
        use = props.get("land_use")
        if not isinstance(use, str) or use not in _USES:
            fail("land_use", "Неизвестный вид использования зоны")
        return
    if layer == "roads":
        props.pop("length_meter", None)
        props.pop("time_min", None)
        if not isfinite(geom.length) or geom.length <= 0:
            error(["geometry"], "Требуется положительная длина дороги")
        return

    building = layer == "buildings"
    field = "footprint_area" if building else "area"
    point = geom.geom_type == "Point"
    stated = props.get(field)
    if stated is not None and (not _number(stated) or stated <= 0):
        fail(field, "Нужна положительная площадь")
        return
    area = stated if point else geom.area
    if not _number(area) or area <= 0:
        fail(field, "Невозможно определить положительную площадь")
        return
    if not point:
        if stated is not None:
            match = isclose(area, stated, abs_tol=1e-6)
            checks.append(dict(code=field + "_match", objects=[ref], severity="warning",
                               status="passed" if match else "failed", actual=stated,
                               expected=area, unit="м²", message="Площадь совпадает" if match
                               else "Заявленная площадь отличается от измеренной"))
        if stated != area:
            put(field, area, "geometry")

    if not building:
        kind = props.get("service_type")
        if not isinstance(kind, str) or kind not in norms:
            fail("service_type", "Неизвестный тип сервиса")
            return
        capacity = props.get("capacity")
        props["capacity_estimated"] = capacity is None
        props["capacity_source"] = "provided"
        if capacity is None:
            unit = _unit(norms[kind], point, area)
            if unit is None:
                fail("capacity", "Нет подходящего типоразмера, укажите вместимость")
            else:
                put("capacity", int(unit["capacity"]), "catalog", unit=deepcopy(unit))
                props["capacity_source"] = "catalog"
        elif type(capacity) is not int or capacity <= 0:
            fail("capacity", "Нужна целая положительная вместимость")
        return

    living, floors = props.get("is_living"), props.get("number_of_floors")
    if type(living) is not bool:
        fail("is_living", "Требуется логическое значение")
    if not _number(floors) or floors <= 0 or floors % 0.5:
        fail("number_of_floors", "Нужна положительная этажность с шагом 0,5")
        return
    bfa = props.get("build_floor_area")
    if bfa is None:
        bfa = area * floors
        put("build_floor_area", bfa, "footprint_area * number_of_floors")
    if not _number(bfa) or (bfa < area and (point or not isclose(bfa, area, rel_tol=1e-10))):
        fail("build_floor_area", "Общая площадь меньше площади пятна или не является числом")
        return
    la, nla = props.get("living_area"), props.get("non_living_area")
    if nla is not None and (not _number(nla) or nla < 0):
        fail("non_living_area", "Нужна неотрицательная нежилая площадь")
        return
    if la is None:
        if not living:
            put("living_area", 0, "non_residential")
        elif nla is not None:
            put("living_area", bfa - nla, "build_floor_area - non_living_area")
        elif share is not None:
            put("living_area", bfa * share, "living_share")
        la = props.get("living_area")
    if not _number(la) or not (0 < la <= bfa if living else la == 0):
        fail("living_area", "Укажите допустимую жилую площадь")
        return
    if nla is None:
        put("non_living_area", bfa - la, "build_floor_area - living_area")
    elif la + nla > bfa and not isclose(la + nla, bfa, rel_tol=1e-10):
        fail("non_living_area", "Сумма площадей превышает общую площадь")
    pop = props.get("population")
    props["population_source"] = "estimated" if pop is None else "provided"
    if pop is None:
        put("population", ceil(la / 25), "ceil(living_area / 25)")
    elif type(pop) is not int or pop < 0 or (not living and pop):
        fail("population", "Нужно целое неотрицательное население, для нежилого здания 0")


def normalize(layers, crs, catalog, living_share=None):
    """Return a normalized copy, provenance and checks, or raise all located input errors."""
    project = Transformer.from_crs(4326, crs, always_xy=True).transform
    norms = {item["name"]: item for item in catalog} if isinstance(catalog, list) else catalog
    normalized = deepcopy(layers)
    restored, checks, errors = [], [], []
    for layer, collection in normalized.items():
        if (layer not in _TYPES or not isinstance(collection, dict)
                or collection.get("type") != "FeatureCollection"
                or not isinstance(collection.get("features"), list)):
            errors.append(dict(loc=[layer], msg="Ожидается слой GeoJSON FeatureCollection"))
            continue
        features = collection["features"]
        explicit = {str(f["id"]) for f in features if isinstance(f, dict) and "id" in f}
        for path in _nonfinite(collection, [layer]):
            errors.append(dict(loc=path, msg="Требуется конечное число"))
        seen = set()
        for index, feature in enumerate(features):
            def error(path, message):
                errors.append(dict(loc=[layer, "features", index, *path], msg=message))

            if not isinstance(feature, dict) or feature.get("type") != "Feature":
                error([], "Ожидается GeoJSON Feature")
                continue
            if "id" not in feature and str(index) in explicit:
                # Do not let an explicit numeric ID steal another feature's index reference.
                fallback = f"index:{index}"
                while fallback in explicit:
                    fallback = "index:" + fallback
                feature["id"] = fallback
            identifier = feature.get("id", index)
            if not isinstance(identifier, str) and not _number(identifier):
                error(["id"], "Нужен строковый или числовой идентификатор")
            elif str(identifier) in seen:
                error(["id"], "Повтор идентификатора")
            seen.add(str(identifier))
            props = feature.get("properties")
            if not isinstance(props, dict):
                error(["properties"], "Ожидается объект properties")
                continue
            geometry = feature.get("geometry")
            if not isinstance(geometry, dict) or geometry.get("type") not in _TYPES[layer]:
                error(["geometry", "type"], "Недопустимый тип геометрии")
                continue
            if not _coordinates(geometry.get("coordinates"), geometry["type"]):
                error(["geometry", "coordinates"], "Нужны непустые координаты WGS84")
                continue
            try:
                geom = transform(shape(geometry), project, interleaved=False)
                if geom.is_empty or not all(map(isfinite, get_coordinates(geom).flat)):
                    raise ValueError
            except (GEOSException, ValueError, TypeError, OverflowError):
                error(["geometry"], "Невозможно прочитать геометрию в проекции задачи")
                continue
            _attributes(layer, props, geom, f"{layer}/{identifier}", norms, living_share,
                        restored, checks, error)
    if errors:
        raise ValueError(errors)
    return normalized, restored, checks
