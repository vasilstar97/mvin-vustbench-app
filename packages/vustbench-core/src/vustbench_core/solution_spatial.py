"""Spatial constraints on submitted and retained objects, in the task CRS."""

from collections import defaultdict
from dataclasses import dataclass

from blocksnet.config.land_use.common import ADJACENCY_RULES_GRAPH
from blocksnet.enums import LandUse
from pyproj import Transformer
from shapely import STRtree, transform, union_all
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry


@dataclass
class _Object:
    ref: str
    geom: BaseGeometry
    props: dict


def _separated(props):
    return any(str(props.get(key)).lower() in {"yes", "true", "1"}
               for key in ("bridge", "tunnel", "is_bridge", "is_tunnel")) or (
        props.get("layer") not in (None, 0, "0")
    )


def spatial(layers, preserved, boundary, crs, catalog, full_zoning=True, min_gap=None):
    """Return check records, unambiguous membership and zones with unknown density."""
    project = Transformer.from_crs(4326, crs, always_xy=True).transform
    site = transform(shape(boundary), project, interleaved=False)
    allowed = {item["name"]: item.get("land_use") for item in catalog}
    checks, assignments, ambiguous = [], {}, set()
    objects = defaultdict(list)
    invalid = defaultdict(list)

    def report(code, refs, ok, message, actual=None, warning=False, **limits):
        status = "not_checked" if ok is None else ("passed" if ok else "failed")
        checks.append(dict(code=code, status=status, objects=refs, actual=actual,
                           severity="warning" if warning else "violation",
                           existing=bool(refs) and all(r.startswith("preserved/") for r in refs),
                           message=message, unit=limits.pop("unit", None), **limits))

    for prefix, source in (("", layers), ("preserved/", preserved)):
        for kind, collection in source.items():
            for i, feature in enumerate(collection["features"]):
                ref = f"{prefix}{kind}/{feature.get('id', i)}"
                geom = transform(shape(feature["geometry"]), project, interleaved=False)
                valid = geom.is_valid and not geom.is_empty
                report("geometry_valid", [ref], valid, "Геометрия должна быть валидной", valid, expected=True)
                if kind in ("buildings", "services"):
                    assignments[ref] = None
                if not valid:
                    invalid[kind].append(geom.envelope)
                    if kind == "zones":
                        ambiguous.add(ref)
                    report("spatial_context", [ref], None, "Невалидная геометрия, пространственные проверки недоступны")
                    continue
                if not prefix:
                    inside = site.covers(geom)
                    report("project_boundary", [ref], inside, "Объект должен быть в границах проекта", inside, expected=True)
                if kind == "roads":
                    report("road_simple", [ref], geom.is_simple, "Ось дороги без самопересечений", geom.is_simple, expected=True)
                objects[kind].append(_Object(ref, geom, feature.get("properties") or {}))

    zones = objects["zones"]
    buildings = objects["buildings"]
    services = objects["services"]
    trees = {kind: STRtree([o.geom for o in objects[kind]])
             for kind in ("zones", "buildings", "roads", "services")}

    def nearby(obj, kind, distance=0):
        indices = trees[kind].query(obj.geom, predicate="dwithin", distance=distance)
        return (objects[kind][i] for i in sorted(indices))

    invalid_zones = STRtree(invalid.get("zones", []))
    for envelope in invalid.get("buildings", []) + invalid.get("zones", []):
        ambiguous.update(zones[i].ref for i in trees["zones"].query(envelope))
    if full_zoning:
        if "zones" in invalid:
            report("zoning_gap", [], None, "Есть невалидные зоны")
        else:
            gap = site.difference(union_all([z.geom for z in zones])).area
            report("zoning_gap", [z.ref for z in zones], gap <= 1e-6,
                   "Зонирование должно покрывать всю территорию", gap, max=0, unit="м²")

    for kind in ("zones", "buildings", "services"):
        for obj in objects[kind]:
            if obj.geom.geom_type == "Point":
                if kind == "buildings":
                    report("building_contour", [obj.ref], None,
                           "Без контура нельзя проверить наложения, разрыв и размещение сервисов")
                continue
            distance = (min_gap or 0) if kind == "buildings" else 0
            for other in nearby(obj, kind, distance):
                if other.ref <= obj.ref or other.geom.geom_type == "Point":
                    continue
                refs = [obj.ref, other.ref]
                overlap = obj.geom.intersection(other.geom).area
                report(kind[:-1] + "_overlap", refs, overlap == 0,
                       "Площади объектов не должны перекрываться", overlap, max=0, unit="м²")
                if kind == "zones" and obj.geom.boundary.intersection(other.geom.boundary).length > 0:
                    uses = [o.props["land_use"] for o in (obj, other)]
                    compatible = ADJACENCY_RULES_GRAPH.has_edge(*map(LandUse, uses))
                    report("zone_adjacency", refs, compatible, "Совместимость соседних зон по BlocksNet", uses, True, expected=True)
                if kind == "buildings" and min_gap is not None and obj.geom.disjoint(other.geom):
                    gap = obj.geom.distance(other.geom)
                    report("building_gap", refs, gap >= min_gap, "Минимальный разрыв зданий", gap, min=min_gap, unit="м")
            if kind == "zones":
                continue
            code = kind[:-1] + "_road"
            if "roads" not in layers and "roads" not in preserved:
                report(code, [obj.ref], None, "Дороги не получены")
            for road in nearby(obj, "roads"):
                if kind == "buildings" and _separated(road.props):
                    report(code, [obj.ref, road.ref], True, "Разные уровни")
                    checks[-1]["status"] = "not_applicable"
                    continue
                crosses = obj.geom.relate_pattern(road.geom, "T********")
                report(code, [obj.ref, road.ref], not crosses, "Проход оси дороги через внутренность объекта",
                       crosses, kind == "services", expected=False)

    for obj in buildings + services:
        candidates = list(nearby(obj, "zones"))
        covering = [z for z in candidates if z.geom.covers(obj.geom)]
        refs = [obj.ref] + [z.ref for z in candidates]
        unique = len(covering) == 1
        uncertain = len(invalid_zones.query(obj.geom)) > 0
        is_service = obj.ref.removeprefix("preserved/").startswith("services/")
        report("zone_assignment", refs, None if uncertain else unique,
               "Рядом есть невалидные зоны" if uncertain else "Одна зона должна покрывать объект целиком",
               len(covering), expected=1)
        if not unique or uncertain:
            if not is_service:
                ambiguous.update(z.ref for z in candidates)
            continue
        zone = covering[0]
        assignments[obj.ref] = zone.ref
        use = zone.props["land_use"]
        if is_service:
            uses = allowed.get(obj.props.get("service_type"))
            report("service_land_use", [obj.ref, zone.ref], use in uses if uses is not None else None,
                   "Допустимость сервиса в зоне по BlocksNet", use, allowed=uses)
        elif obj.props.get("is_living"):
            report("living_land_use", [obj.ref, zone.ref], use == "residential",
                   "Жилой дом допустим только в жилой зоне", use, expected="residential")

    embedded = defaultdict(list)
    points = [b for b in buildings if b.geom.geom_type == "Point"]
    for service in services:
        houses = [b for b in nearby(service, "buildings") if b.geom.geom_type != "Point"]
        if service.geom.geom_type == "Point":
            unavailable = not houses and (points or "buildings" in invalid)
            report("service_building", [service.ref] + [b.ref for b in houses],
                   None if unavailable else len(houses) == 1,
                   "Нет достоверного контура здания" if unavailable else "Точка должна принадлежать одному зданию",
                   len(houses), expected=1)
            if len(houses) == 1:
                embedded[houses[0].ref].append(service)
        else:
            for house in houses:
                area = house.geom.intersection(service.geom).area
                report("service_building_overlap", [house.ref, service.ref], area == 0,
                       "Площадной сервис не должен перекрывать здание", area, max=0, unit="м²")
    for house in buildings:
        group = embedded.get(house.ref)
        if group:
            nla = house.props.get("non_living_area")
            areas = [s.props.get("area") for s in group]
            total = sum(areas) if None not in areas else None
            report("embedded_area", [house.ref] + [s.ref for s in group],
                   total <= nla if None not in (total, nla) else None,
                   "Сумма площадей встроенных сервисов не должна превышать нежилую площадь",
                   total, max=nla, unit="м²")
    return checks, assignments, ambiguous
