"""Experimental zone bounds and travel times for submitted roads only."""

from collections import defaultdict
from math import isclose

from pyproj import Transformer
from shapely import STRtree, transform, union_all
from shapely.geometry import shape


def _features(layers, preserved, name):
    for prefix, source in (("", layers), ("preserved/", preserved)):
        for i, feature in enumerate(source.get(name, {}).get("features", [])):
            yield f"{prefix}{name}/{feature.get('id', i)}", feature


def _record(code, ref, actual, unit, message, *, severity="warning", **bounds):
    if actual is None:
        status = "not_checked"
    elif any(not isclose(actual, value, abs_tol=1e-10)
             and (actual < value if key == "min" else actual > value)
             for key, value in bounds.items()):
        status = "failed"
    else:
        status = "passed"
    return dict(code=code, objects=[ref], actual=actual, unit=unit,
                status=status, severity=severity, message=message, **bounds)


def metrics(layers, preserved, boundary, crs, assignments, ambiguous, limits):
    project = Transformer.from_crs(4326, crs, always_xy=True).transform
    territory = transform(shape(boundary), project, interleaved=False)
    totals = defaultdict(lambda: {"gsi": 0.0, "fsi": 0.0})
    incomplete = set(ambiguous)
    checks = []
    for ref, feature in _features(layers, preserved, "buildings"):
        props = feature["properties"]
        zone = assignments.get(ref)
        if zone is not None:
            for index, field in (("gsi", "footprint_area"), ("fsi", "build_floor_area")):
                if props.get(field) is None:
                    incomplete.add(zone)
                else:
                    totals[zone][index] += props[field]
        if ref.startswith("preserved/"):
            continue
        population = props["population"]
        estimated = props["population_source"] == "estimated"
        check = _record("living_area_per_person", ref,
                        props["living_area"] / population if population else None,
                        "м²/чел.", "Жилая площадь на человека" +
                        (" (население округлено вверх)" if estimated else ""),
                        min=25, severity="warning" if estimated else "violation")
        if not population:
            check.update(status="not_applicable", message="Нет жителей")
        checks.append(check)

    for ref, feature in _features(layers, preserved, "zones"):
        props = feature["properties"]
        ranges = limits[props["land_use"]]
        polygon = transform(shape(feature["geometry"]), project, interleaved=False)
        valid = polygon.is_valid and polygon.area > 0
        complete = valid and territory.covers(polygon)
        if ref.startswith("preserved/"):
            complete = valid and props.get("complete", complete)
        checks.append(_record("zone_area", ref, polygon.area if complete else None,
                              "м²", "Площадь зоны" if complete else "Нет полного контура зоны",
                              min=ranges["area"][0], max=ranges["area"][1]))
        for index in ("gsi", "fsi"):
            actual = None
            if complete and ref not in incomplete:
                actual = totals[ref][index] / polygon.area
            for key, value in zip(("min", "max"), ranges[index]):
                message = (f"{index.upper()}: " + ("нижняя" if key == "min" else "верхняя") +
                           " граница" if actual is not None else
                           "Неполные данные зоны или неоднозначная принадлежность зданий")
                checks.append(_record(f"{index}_{key}", ref, actual, "б.р.", message,
                                      severity="violation" if key == "max" else "warning",
                                      **{key: value}))
    return checks


def road_times(layers, preserved, crs):
    if not layers.get("roads", {}).get("features"):
        return []
    project = Transformer.from_crs(4326, crs, always_xy=True).transform
    zones = list(_features(layers, preserved, "zones"))
    tree = STRtree([transform(shape(f["geometry"]), project, interleaved=False) for _, f in zones])
    checks = []
    for ref, feature in _features(layers, {}, "roads"):
        road = transform(shape(feature["geometry"]), project, interleaved=False)
        props = feature["properties"]
        props.update(length_meter=road.length, time_min=None)
        parts = {30: [], 60: []}
        reason = ""
        for i in tree.query(road):
            polygon = tree.geometries[i]
            if not polygon.is_valid:
                reason = "Невалидная геометрия зоны"
                break
            use = zones[i][1]["properties"]["land_use"]
            parts[30 if use == "residential" else 60].append(polygon)
        if not road.is_valid or not road.is_simple or road.length <= 0:
            reason = "Некорректная геометрия дороги"
        if not reason:
            slow, fast = (union_all(group) for group in parts.values())
            # Shared borders belong to the slower zone; only interior overlap conflicts.
            overlap = slow.intersection(fast)
            if road.difference(slow.union(fast)).length > 1e-7:
                reason = "Пробел в зонировании"
            elif overlap.area > 0 and road.relate_pattern(overlap, "1********"):
                reason = "Наложение зон с разными скоростями"
            else:
                slow_length = road.intersection(slow).length
                props["time_min"] = (slow_length / 30 + (road.length - slow_length) / 60) * 0.06
        checks.append(_record("road_time", ref, props["time_min"], "мин",
                              reason or "Время проезда по зонам", min=0))
    return checks
