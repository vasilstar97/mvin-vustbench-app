"""Расчёт сценария на одном наборе фиксированных кварталов."""

from math import isfinite
from numbers import Real

import geopandas as gpd
import pandas as pd
from shapely import union_all

from . import block_provision
from .block_indicators import housing_share
from .building_inputs import ESTIMATE_COUNTS, estimated_mask, prepare_buildings
from .city_statistics import density_statistics
from . import footprints as spatial
from .risk import SPB_VERSION, RiskState, evaluate_risks, validate_passport
from .scenario import (
    QUANTITIES, as_frame, block_quantities, collection, combine_buildings, feature_parts, geometry,
    import_aggregates, import_buildings, import_services, membership, number, replace_services,
)
from .scenario_network import replace_roads, travel_comparison
from .scenario_provision import service_provision, support_profiles
from . import spb_pilot


def _scalar(value):
    return float(value) if isinstance(value, Real) and not isinstance(value, bool) and isfinite(value) else None


def _point_layer(layer, field, label):
    rows = []
    for pos, feature in enumerate(collection(layer, label), start=1):
        identifier, properties = feature_parts(feature, pos, label)
        geom = geometry(feature.get("geometry"), f"{label} {identifier or pos}", ("Point",))
        value = properties.get(field)
        if field == "weight":
            value = number(value, f"{label} {identifier or pos}, weight", positive=True)
        elif not isinstance(value, str) or not value:
            raise ValueError(f"{label} {identifier or pos}: нужен target_type.")
        rows.append({"id": identifier or f"{label}:{pos}", "geometry": geom, field: value})
    return as_frame(rows, [field])


def validate_assignment(profile, passport, block_ids, support_model):
    validate_passport(profile, passport)
    fixed = set(block_ids)
    model = {node["id"] for node in support_model["nodes"] if node["operation"] == "k_sd"}
    if not set(passport.get("social_groups", [])) <= model:
        raise ValueError("В паспорте есть социальная группа, отсутствующая в методике поддержки.")
    for rule in passport.get("rules", []):
        if profile.get("building") and rule.get("field") == "restricted_m2":
            if rule.get("unit") != "м²" or rule.get("level", "building") != "building":
                raise ValueError("Для пересечения здания с ограничением нужна площадь в м².")
            if "restricted_areas" in rule:
                _environment({"natural_areas": rule["restricted_areas"]}, 32636)
        if not set(map(str, rule.get("block_ids") or [])) <= fixed:
            raise ValueError(f"Правило {rule['id']}: указана область вне контура оценки.")
    for field in ("transport_origins", "transport_targets"):
        if field in passport:
            _point_layer(passport[field], "weight" if field == "transport_origins" else "target_type", field)
    recovery = passport.get("building_recovery", {})
    if not isinstance(recovery, dict) or set(recovery) - {
        "living_area_ratio", "living_m2_per_person", "population_total", "population_weights", "source",
    }:
        raise ValueError("Паспорт: неизвестный параметр восстановления застройки.")
    if recovery and not recovery.get("source"):
        raise ValueError("Паспорт: нужен источник параметров восстановления застройки.")
    if "living_area_ratio" in recovery and number(recovery["living_area_ratio"], "living_area_ratio") > 1:
        raise ValueError("living_area_ratio: значение должно быть от 0 до 1.")
    if "living_m2_per_person" in recovery:
        number(recovery["living_m2_per_person"], "living_m2_per_person", positive=True)
    if "population_total" in recovery:
        number(recovery["population_total"], "population_total", integer=True)
    if "population_weights" in recovery:
        if not isinstance(recovery["population_weights"], dict):
            raise ValueError("population_weights: нужен словарь весов по ID зданий.")
        for identifier, weight in recovery["population_weights"].items():
            number(weight, f"population_weights, {identifier}")


def _environment(data, metric_crs):
    result = dict(data)
    for key in ("natural_areas", "green_areas"):
        if key in result:
            raw = result[key]
            if not isinstance(raw, list):
                raise ValueError(f"{key}: укажите массив полигональных геометрий WGS 84.")
            areas = [geometry(value, key, ("Polygon", "MultiPolygon")) for value in raw]
            result[key] = list(gpd.GeoSeries(areas, crs=4326).to_crs(metric_crs))
    return result


def restricted_areas(rules, metric_crs):
    return [area for rule in rules if rule.get("field") == "restricted_m2" and "restricted_areas" in rule
            for area in _environment({"natural_areas": rule["restricted_areas"]}, metric_crs)["natural_areas"]]


def _assessment(raw, metric_crs):
    if not isinstance(raw, dict):
        raise ValueError("Оценочные входы должны быть объектом JSON.")
    known = {"activities", "plan", "environment", "finance", "indicators", "assignment_id", "assignment_version", "baseline_version", "is_synthetic"}
    if set(raw) - known:
        raise ValueError(f"Неизвестный раздел оценочных входов: {', '.join(sorted(set(raw) - known))}.")
    for section in ("environment", "finance", "indicators", "activities", "plan"):
        if not isinstance(raw.get(section, {}), dict):
            raise ValueError(f"{section}: ожидается объект JSON.")
    values = raw.get("indicators", {})
    for key, row in values.items():
        if not isinstance(row, dict) or _scalar(row.get("value")) is None or not row.get("unit") or not row.get("source"):
            raise ValueError(f"Показатель {key}: нужны численное значение, единица и источник.")
    env = _environment(raw.get("environment", {}), metric_crs)
    if "damage_estimate" in env:
        raise ValueError("Пилотная оценка формируется автоматически.")
    if "damage_parts" in env:
        parts = env["damage_parts"]
        if not isinstance(parts, dict) or set(parts) != {"project", "neighbors"} or "expected_damage" in env:
            raise ValueError("Задайте единый ущерб или две непересекающиеся части проекта и соседей.")
        env["expected_damage"] = sum(number(v, "Ущерб") for v in parts.values())
    return env, raw.get("finance", {}), values


def _legal_rows(frame, area_ids):
    subset = frame.loc[frame.block_id.isin(area_ids)].drop(columns=["geometry", "field_sources"], errors="ignore")
    return subset.astype(object).where(subset.notna(), None).to_dict("records")


def _transport(before, after, baseline_graphs, scenario_graphs, before_services, after_services, passport, detailed,
               pilot=None, walk_by_block=None):
    modes = passport.get("transport", {})
    if not modes:
        return {}
    origin_layer = passport.get("transport_origins")
    origins = _point_layer(origin_layer, "weight", "Точки происхождения") if origin_layer is not None else None
    fixed_layer = passport.get("transport_targets")
    fixed = (_point_layer(fixed_layer, "target_type", "Контрольные цели") if fixed_layer
             else as_frame([], ["target_type"]))
    fixed_kinds = set(fixed.target_type)

    def targets(layers, types):
        if any(layers.get(kind) is None for kind in types - fixed_kinds):
            return None
        frames = [fixed.loc[fixed.target_type.isin(types)]]
        for kind in types - fixed_kinds:
            service = layers[kind]
            frames.append(service[["geometry"]].assign(target_type=kind).rename(index=lambda identifier: f"service:{identifier}"))
        return gpd.GeoDataFrame(pd.concat(frames), geometry="geometry", crs=4326)

    def population(buildings, available):
        if not available or buildings.population.isna().any():
            return None
        current = buildings.loc[buildings.population.gt(0)]
        return current[["geometry", "block_id"]].assign(weight=current.population)

    baseline_population = population(before, True)
    project_population = population(after, detailed)
    if pilot and origins is None:
        origins = population(before, True)
    result = {}
    for mode, settings in modes.items():
        kinds = settings.get("target_types", [])
        if not isinstance(kinds, list) or not kinds or any(not isinstance(kind, str) for kind in kinds):
            result[mode] = {"reason": "В паспорте не заданы типы целей поездок."}
            continue
        if pilot:
            settings = dict(settings, allow_partial=True)
            limits = settings.get("thresholds", {})
            if not all(_scalar(limits.get(k, settings.get("threshold_minutes"))) and
                       limits.get(k, settings.get("threshold_minutes")) > 0 for k in kinds):
                result[mode] = {"reason": "Нет нормативов времени для всех типов целей."}
                continue
        result.update(travel_comparison(
            baseline_graphs, scenario_graphs, origins, targets(before_services, set(kinds)),
            targets(after_services, set(kinds)), {mode: settings},
            baseline_population=baseline_population, scenario_population=project_population,
            transitions=passport.get("transitions"),
            within_by_block=walk_by_block if mode == "walk" else None,
        ))
    return result


def footprint_impact(old, project, natural, contour, crs):
    """Project only. Retain the actual shapes for the block layer and the separate park rule."""
    if natural is None or contour.area <= 0 or project is None:
        return None
    if any(not frame.geom_type.isin(["Polygon", "MultiPolygon"]).all() for frame in (old, project)):
        return None
    protected = natural.intersection(contour)
    before = union_all(old.to_crs(crs).geometry).intersection(protected)
    footprints = project.to_crs(crs).geometry
    after = union_all(footprints).intersection(protected)
    lost = after.difference(before)
    return dict(baseline_m2=before.area, project_m2=after.area, new_m2=lost.area,
                released_m2=before.difference(after).area, natural_m2=protected.area,
                project_area_m2=contour.area, project_share=lost.area / contour.area,
                nature_share=lost.area / protected.area if protected.area else None,
                lost=lost, by_building=footprints.intersection(protected.difference(before)).area.to_dict())


def _building_environment(left, right, old, project, park_layer, selected, blocks, crs, method):
    area = union_all(selected.to_crs(crs).geometry)
    env = left[0].environment
    source = env.get("source")
    natural = None
    estimated = False
    if env.get("complete", True) and "natural_areas" in env and source:
        natural = union_all(env["natural_areas"])
    elif ("natural_areas" not in env and method["park_fallback"] and park_layer is not None
          and env.get("complete", True)):
        local = park_layer.to_crs(crs)
        local = local.loc[local.intersects(area)]
        if local.geom_type.isin(["Polygon", "MultiPolygon"]).all():
            natural = union_all(local.geometry)
            estimated, source = True, method["park_source"]
    impact = footprint_impact(old, project, natural, area, crs)
    if impact is None:
        right[0].environment["occupation"] = None
        return None
    lost = impact.pop("lost")
    impact.update(source=source, is_estimated=estimated, contour_m2=union_all(blocks).area)
    impact["share"] = lost.area / impact["contour_m2"]
    by_building = impact.pop("by_building")
    right[0].environment["occupation"] = impact
    loss = blocks.intersection(lost).area
    green = blocks.intersection(natural)
    for state, stock, occupied in ((left, old, impact["baseline_m2"]), (right, project, impact["project_m2"])):
        free = green.difference(union_all(stock.to_crs(crs).geometry)).area
        state[1]["indicator:12"] = (free / 1e6).where(blocks.index.isin(selected.index))
        state[1]["land_take"] = (loss if state is right else loss * 0).where(blocks.index.isin(selected.index))
        state[0].indicators["indicator:12"] = dict(
            value=(impact["natural_m2"] - occupied) / 1e6, unit="кв.км.", source=source,
            is_estimated=True, basis="Свободная часть природных участков в выбранных кварталах")
    return by_building


def _mark_capacity_estimates(node, estimated_types):
    children = [_mark_capacity_estimates(child, estimated_types) for child in node["components"]]
    node["is_estimated"] = (node.get("service") in estimated_types or any(children)
                            or (node.get("operation") == "activity" and node.get("version") == "spb-building-1"))
    return node["is_estimated"]


def _zoned(legal, zones, rules, metric_crs, contour_index, contour_geometry, metric_blocks, city_model, passport):
    legal = legal.loc[legal.block_id.isin(contour_index)].copy()
    points = legal.to_crs(metric_crs).geometry.representative_point()
    left_ids, right_ids = zones.sindex.query(points, predicate="intersects")
    matches = pd.Series(zones.functional_zone.iloc[right_ids].values, index=legal.index.take(left_ids))
    legal["functional_zone"] = matches.loc[~matches.index.duplicated(keep=False)]
    legal["zone_class"] = legal.functional_zone.map(rules)
    if city_model and any(rule["field"] == "zoned_placement" for rule in passport.get("rules", [])):
        local = zones.iloc[zones.sindex.query(contour_geometry, predicate="intersects")]
        classified = union_all(local.loc[local.functional_zone.map(rules).notna()].geometry)
        footprints = legal.to_crs(metric_crs).geometry
        legal["zoned_placement"] = [
            bool(metric_blocks.loc[bid].covers(shape) and classified.covers(shape))
            if shape.geom_type in ("Polygon", "MultiPolygon") and not classified.is_empty else None
            for bid, shape in zip(legal.block_id, footprints)]
    return legal


def _restrictions(legal, zoning, passport, metric_crs):
    legal = legal.copy()
    if not zoning:
        legal["zone_class"] = legal["functional_zone"] = None
    legal["restricted_m2"] = None
    legal["new_park_m2"] = None
    for rule in passport.get("rules", []):
        if rule["field"] == "restricted_m2":
            legal["restricted_m2:" + rule["id"]] = None
        if rule["field"] == "restricted_m2" and "restricted_areas" in rule:
            layer = _environment({"natural_areas": rule["restricted_areas"]}, metric_crs)
            footprints = legal.to_crs(metric_crs).geometry
            overlap = footprints.intersection(union_all(layer["natural_areas"])).area
            legal["restricted_m2:" + rule["id"]] = overlap.where(footprints.geom_type.isin(["Polygon", "MultiPolygon"]))
    return legal


def _building_layers(before, after, building_inputs, impact_index):
    building_layers = {}
    for state, frame in (("baseline", before), ("scenario", after)):
        counts = building_inputs[state]
        if not counts:
            continue
        homes = frame.loc[frame.block_id.isin(impact_index), ["id", "block_id", "population", "geometry"]].copy()
        fields = {f"{kind}.{key}": values[key].reindex(homes.index)
                  for kind, values in counts.items() for key in ("demand", "supplied")}
        building_layers[state] = homes.join(pd.DataFrame(fields, index=homes.index))
    return building_layers


def project_service_value(counts, ids):
    """Aggregate demand over the project, not the wider impact contour."""
    local = counts.reindex(ids, fill_value=0)
    totals = local[["demand", "supplied"]].sum(min_count=max(1, len(local)))
    ratio = totals.supplied / totals.demand if totals.demand > 0 else None
    return float(ratio) if pd.notna(ratio) else None


def calculate_scenario(city, selected, contour, passport, profile, support_model, norms, baseline_services,
                       baseline_graphs, inputs, indicator_definitions, *, is_synthetic, land_evaluator=None,
                       cached_totals=None, baseline_calculator=None, project_calculator=None, service_errors=None, zoning=None, pilot_land=None,
                       connectivity_evaluator=None, on_criteria=None, on_indicator=None):
    blocks = city.blocks
    contour_index = contour.index
    metric_crs = selected.estimate_utm_crs()
    if metric_crs is None:
        raise ValueError("Не удалось выбрать метрическую проекцию задания.")
    metric_blocks = contour.to_crs(metric_crs).geometry
    contour_geometry = union_all(metric_blocks)
    inherit = "zones" in inputs and not ({"buildings", "aggregates"} & inputs.keys())
    detailed = "buildings" in inputs or inherit
    pilot = profile.get("building")
    recover_areas = profile["version"] == SPB_VERSION
    project = import_buildings(
        inputs["buildings"], selected, metric_crs, passport.get("building_recovery", {}), recover_areas=recover_areas,
        generation=profile.get("generation", False),
    ) if "buildings" in inputs else None
    aggregates = import_aggregates(inputs["aggregates"], selected) if "aggregates" in inputs else None
    before, after = combine_buildings(city.buildings, blocks, selected, project)
    if inherit:
        after = before.copy()
    removed = [] if inherit else before.index[before.block_id.isin(selected.index)]
    keep_services = inputs.get("keep_services", False)
    if keep_services:
        for layer in baseline_services.values():
            if layer is None or "building_id" not in layer:
                continue
            linked = layer.loc[layer.building_id.astype(str).isin(removed)]
            for sid, service in linked.iterrows():
                bid = str(service.building_id)
                if bid not in project.index or not before.at[bid, "geometry"].equals(project.at[bid, "geometry"]):
                    raise ValueError(f"Сервис {sid}: здание {bid} удалено или перемещено. Передайте слой сервисов.")
    supplemental = import_services(inputs["services"], selected, project, norms,
                                   strict=profile.get("generation", False)) if "services" in inputs else None
    after_services = {
        kind: replace_services(layer, supplemental.loc[supplemental.service_type.eq(kind)] if supplemental is not None else None,
                               selected, removed)
        for kind, layer in baseline_services.items() if layer is not None
    }
    availability = after_services if supplemental is not None else (
        baseline_services if inherit or keep_services else dict.fromkeys(after_services))
    requested = set(passport.get("service_types", norms))
    if "goals" not in profile.get("disabled", []):
        requested.update(goal["indicator"].split(":", 1)[1] for goal in passport.get("goals", [])
                         if goal["indicator"].startswith("provision:"))
    city_model = passport.get("spb_pilot") if pilot_land is not None else None
    access_types = spb_pilot.ACCESS_TYPES if city_model else set()
    needed_norms = {kind: norm for kind, norm in norms.items() if kind in requested - access_types}
    scenario_graphs = replace_roads(baseline_graphs, inputs.get("roads"), selected.geometry)
    support_ids = passport.get("social_groups", [])
    all_city = set(contour_index) == set(blocks.index)
    scope = None if all_city else contour_index
    values = []
    block_inputs = {}
    local_totals = {}
    housing_threshold = None
    modular = pilot and pilot.get("modules")
    if pilot and not modular:
        from .city_estimates import housing
        try:
            housing_threshold = housing(prepare_buildings(before, metric_crs))["details"]["threshold"]
        except ValueError:
            pass
    # Replacing a building can change its row position without changing demand or location.
    if after.index.difference(before.index).empty and len(before) == len(after):
        after = after.reindex(before.index)
    states = [
        (before, baseline_services, baseline_graphs, passport.get("baseline_assessment", {}), None),
        (after, availability, scenario_graphs, inputs.get("assessment", {}), aggregates),
    ]
    provisions = []
    building_inputs = {}
    quarterly = passport.get("provision_method") == block_provision.METHOD
    providers = {}
    same_demand = (not quarterly and before.index.equals(after.index) and before.population.eq(after.population).all()
                   and before.geometry.equals(after.geometry)
                   and scenario_graphs.get("walk") is baseline_graphs.get("walk"))

    def reuse_unchanged(kind, norm, buildings):
        original, revised = baseline_services[kind], availability[kind]
        if original is revised or (original is not None and original.geometry.equals(revised.geometry)
                                   and original.capacity.equals(revised.capacity)):
            return building_inputs["baseline"].get(kind)
        return None

    for buildings, layers, graphs, _, _ in states:
        is_project = buildings is after
        aggregates_only = is_project and not detailed
        counts_by_kind = {}
        missing = "Для агрегатов нет координат проектных зданий." if aggregates_only else None
        detail = building_inputs["scenario" if is_project else "baseline"] = {}
        trace = {}
        if modular:
            sources = providers.setdefault("scenario" if is_project else "baseline", {})
            trace = dict(project_ids=selected.index, providers=sources)
            if on_indicator:
                def publish(kind, counts, side="scenario" if is_project else "baseline"):
                    on_indicator(side, kind, project_service_value(counts, selected.index))
        if quarterly:
            service_totals, service_blocks, reasons = block_provision.scenario_counts(
                buildings, layers, needed_norms, graphs.get("walk"), blocks, contour_index,
                compute=project_calculator, base_graph=graphs.get("walk") is baseline_graphs.get("walk"),
                service_errors=service_errors, block_inputs=counts_by_kind, missing_reason=missing,
                on_counts=publish if modular and on_indicator else None, **trace,
            )
        else:
            cache = (reuse_unchanged if same_demand else None) if is_project else cached_totals
            service_totals, service_blocks, reasons = service_provision(
                buildings, layers, needed_norms, graphs.get("walk"), scope, contour_index,
                cached_totals=cache, service_errors=service_errors, block_inputs=counts_by_kind,
                building_inputs=detail, missing_reason=missing,
                calculator=project_calculator if is_project else baseline_calculator,
                on_counts=publish if modular and on_indicator else None, **trace,
            )
        if counts_by_kind and profile.get("generation"):
            for kind, counts in counts_by_kind.items():
                layer = layers[kind]
                local = layer.capacity.groupby(membership(layer, blocks)).agg(["size", "sum"])
                facts = counts.reindex(blocks.index, fill_value=0)
                facts["facilities"] = local["size"].reindex(blocks.index, fill_value=0)
                facts["capacity"] = local["sum"].reindex(blocks.index, fill_value=0)
                counts_by_kind[kind] = facts
        if city_model:
            access_layers = {k: v for k, v in layers.items() if k in access_types}
            for kind, counts in spb_pilot.access_counts(buildings, access_layers, graphs, city_model["calibration"], **trace):
                if modular and on_indicator:
                    publish(kind, counts)
                facts = counts.reindex(blocks.index, fill_value=0)
                counts_by_kind[kind] = facts
                local = facts.loc[contour_index]
                service_totals[kind] = local.sum().to_dict()
                service_blocks[kind] = local.supplied.div(local.demand.where(local.demand > 0))
        provisions.append((service_totals, service_blocks, reasons, counts_by_kind))

    if modular:
        from .block_risk import block_comparison
        from .risk import _capitalization, _legal

        legal_states, activities, estimates = [], [], []
        for buildings, layers, _, raw, _ in states:
            revised = buildings is after
            local = prepare_buildings(buildings.loc[buildings.block_id.isin(contour_index)], metric_crs,
                                      selected.index if revised else ())
            measures = block_quantities(local, contour, metric_crs)
            _assessment(raw, metric_crs)
            derived = {}
            if city_model:
                quantities = pilot_land.loc[blocks.index, ["population", "non_living_area"]].copy()
                if revised:
                    quantities.loc[selected.index] = measures.loc[selected.index, quantities.columns]
                derived = spb_pilot.activities(pilot_land, quantities, city_model["version"])
            activities.append({**derived, **raw.get("activities", {})})
            estimates.append(sorted(k for k in requested if layers.get(k) is not None
                                    and "capacity_estimated" in layers[k] and layers[k].capacity_estimated.any()))
            if zoning:
                zones = zoning[int(revised)].to_crs(metric_crs)
                local = _zoned(local, zones, zoning[2], metric_crs, contour_index, contour_geometry,
                               metric_blocks, city_model, passport)
            local = _restrictions(local, zoning, passport, metric_crs)
            if passport.get("test_profile") == "park-preservation-1":
                parks = baseline_services.get(profile["partial_checks"]["parks"])
                if parks is not None:
                    impact = footprint_impact(before.loc[removed], project, union_all(parks.to_crs(metric_crs).geometry),
                                              contour_geometry, metric_crs)
                    if impact:
                        local["new_park_m2"] = local.index.map(impact["by_building"]) if revised else 0.
            metrics = [dict(id=str(k), block_id=str(k), fsi=_scalar(v.fsi),
                            gsi=_scalar(v.footprint_area / v.site_area)) for k, v in measures.iterrows()]
            legal_states.append(RiskState(buildings=_legal_rows(local, contour_index), block_metrics=metrics))
        _, checks, status = _legal(profile["groups"]["legal"]["inputs"]["rule"], passport, *legal_states, True)
        capitalization = None
        if any(module["id"] == "investment" for module in modular):
            capitalization = (land_evaluator(after, aggregates, scenario_graphs.get("walk")) if land_evaluator else
                              dict(selected_ids=list(selected.index), zone_ids=list(selected.index),
                                   reason="Для этой территории нет модели стоимости земли."))
            _, components, _ = _capitalization(profile["spb_investment"]["inputs"], capitalization)
            capitalization["components"] = components
        if on_criteria:
            on_criteria()
        comparison, sources, facts, scopes = block_comparison(
            support_model, pilot, support_ids, blocks.index, provisions, activities, selected.index,
            before.groupby("block_id").population.sum(), scenario_population=after.groupby("block_id").population.sum(),
            capitalization=capitalization)
        return dict(comparison=comparison, scopes=scopes, capitalization=capitalization,
                    providers=providers, activities=sources, estimates=estimates, checks=checks, status=status,
                    block_inputs=facts, building_provision=_building_layers(before, after, building_inputs, blocks.index),
                    baseline_buildings=before.loc[removed], project_buildings=project, project_services=supplemental,
                    service_reasons=[{k: reason for k, reason in p[2].items() if k not in p[3]} for p in provisions])

    adaptive = pilot and passport.get("impact_method") == "changed-blocks-1"
    impact_index = contour_index
    service_zones = {}
    if adaptive:
        from .scenario_impact import activity_impacts, aggregate_services, service_impacts

        service_zones = service_impacts(selected.index, provisions[0][3], provisions[1][3])
        affected = set(selected.index).union(*service_zones.values())
        if city_model:
            current = prepare_buildings(after.loc[after.block_id.isin(selected.index)], metric_crs, selected.index)
            quantities = block_quantities(current, selected, metric_crs)
            affected.update(activity_impacts(pilot_land, selected.index, quantities, city_model["version"]))
        impact_index = pd.Index(sorted(affected))

    project_frames = []
    eligible = None
    for (buildings, layers, graphs, raw, aggregate), provision in zip(states, provisions):
        is_project = buildings is after
        aggregates_only = is_project and not detailed
        observations = buildings
        if recover_areas or pilot:
            observations = prepare_buildings(
                buildings.loc[buildings.block_id.isin(impact_index)], metric_crs, selected.index if is_project else (),
            )
        local_buildings = observations.loc[observations.block_id.isin(contour_index)] if adaptive else observations
        measures = block_quantities(local_buildings, contour, metric_crs, aggregate, compare=is_project and detailed)
        if pilot:
            # Include the clipped parts of buildings anchored across the project boundary.
            positions = buildings.sindex.query(union_all(contour.geometry), predicate="intersects")
            intersecting = prepare_buildings(buildings.iloc[sorted(positions)], metric_crs,
                                             selected.index if is_project else ())
            project_frames.append(intersecting)
            areas_by_block = spatial.building_areas(metric_blocks, intersecting)
            parcels = areas_by_block[2]
            measures.loc[parcels.index, parcels.columns] = parcels
            measures["fsi"] = measures.build_floor_area / measures.site_area.where(measures.site_area > 0)
        service_totals, service_blocks, reasons, counts_by_kind = provision
        if adaptive:
            service_totals, service_blocks = aggregate_services(counts_by_kind, impact_index, reasons)
        env, finance, indicators = _assessment(raw, metric_crs)
        if city_model:
            activity_inputs = measures
            if adaptive:
                activity_inputs = pilot_land.loc[impact_index, ["population", "non_living_area"]].copy()
                activity_inputs.loc[selected.index] = measures.loc[selected.index, activity_inputs.columns]
            derived = spb_pilot.activities(pilot_land, activity_inputs, city_model["version"])
            raw = {**raw, "activities": {**derived, **raw.get("activities", {})}}
        support, support_blocks = support_profiles(support_model, support_ids, service_totals, service_blocks, impact_index,
                                                    reasons, raw.get("activities"), passport.get("support_limits"),
                                                    city_counts=counts_by_kind if profile.get("generation") else None,
                                                    details_for=selected.index if adaptive else None)
        local_support = {}
        estimated_types = set()
        if pilot:
            estimated_types = {k for k in service_totals if "capacity_estimated" in layers[k]
                               and layers[k].capacity_estimated.any()}
            estimated_types.update(access_types)
            for group in support.values():
                _mark_capacity_estimates(group, estimated_types)
            for name, ids in (("project", selected.index), ("neighbors", impact_index.difference(selected.index))):
                if ids.empty:
                    continue
                totals = {k: counts.loc[ids, ["demand", "supplied"]].sum().to_dict()
                          for k, counts in counts_by_kind.items() if k in service_totals}
                local_totals.setdefault(name, {})["scenario" if is_project else "baseline"] = totals
                activities = {k: {**v, "blocks": {i: row for i, row in v["blocks"].items() if i in ids}}
                              for k, v in raw.get("activities", {}).items()}
                local_support[name], _ = support_profiles(
                    support_model, support_ids, totals, {k: s.reindex(ids) for k, s in service_blocks.items()},
                    ids, reasons, activities, passport.get("support_limits"), details_for=())
        if counts_by_kind and profile.get("generation"):
            block_inputs["scenario" if is_project else "baseline"] = pd.concat(counts_by_kind, axis=1)
        indicators = dict(indicators)

        if "goals" not in profile.get("disabled", []):
            for kind, total in service_totals.items():
                indicators["provision:" + kind] = {
                    "value": total["supplied"] / total["demand"] if total["demand"] else None,
                    "source": "Обеспеченность по спросу", "unit": "б.р.", **total}

        def put(identifier, value, unit, source, reason=None, **extra):
            indicators[identifier] = {"value": value, "unit": unit, "source": source, "reason": reason, **extra}

        for key, column in (("population", "population"), ("floor_area", "build_floor_area"), ("fsi", "fsi")):
            definition = profile["territory_aggregation"][key]
            total = (measures.build_floor_area.sum(skipna=False) / measures.site_area.sum() if key == "fsi"
                     else measures[column].sum(skipna=False))
            value = _scalar(total)
            put(key, value, definition["unit"], definition["source"],
                "Нет обязательных данных по одному или нескольким кварталам." if value is None else None)
        if pilot:
            entry = None
            if housing_threshold is not None:
                try:
                    entry = housing(observations, housing_threshold)
                except ValueError:
                    pass
            put("indicator:74", entry["value"] if entry else None, "%", "Городская медиана в B",
                None if entry else "Нет жителей с известной жилой площадью или медианы B.",
                threshold=housing_threshold, is_estimated=True)
        if recover_areas or pilot:
            measures["non_living_area"] = measures.non_living_area.fillna(measures.build_floor_area - measures.living_area)
            areas = measures[[*QUANTITIES, "site_area"]].rename(
                columns={"build_floor_area": "floor_area"}
            )
            areas["building_count"] = buildings.groupby("block_id").size().reindex(contour_index, fill_value=0)
            if aggregates_only:
                areas.loc[selected.index, "building_count"] = float("nan")
            denominator = parcels.site_area.sum() if pilot else contour_geometry.area
            fields, totals = density_statistics(areas.astype(float), denominator)
            counts = observations.groupby("block_id")[ESTIMATE_COUNTS].sum().reindex(contour_index, fill_value=0)
            fields = fields.join(counts)
            for spec in indicator_definitions:
                if spec["calculator"] != "city_extent":
                    continue
                field = spec["result_field"]
                key = field if field in {"floor_area", "fsi"} else spec["id"]
                measures[key] = fields[field]
                estimated = estimated_mask(fields, field)
                if estimated.any():
                    measures[f"{key}_estimated"] = estimated
                missing = "Недостаточно исходных данных по кварталам."
                if aggregates_only and field in {"building_count", "building_density"}:
                    missing = "Агрегаты не содержат количества проектных зданий."
                put(key, totals[field], spec["unit"], "Застройка в фиксированных кварталах",
                    missing if totals[field] is None else None,
                    is_estimated=totals[field] is not None and bool(estimated.any()))
        if profile.get("lineage"):
            put(profile["lineage"]["contour"], contour_geometry.area / 1e6, "кв.км.", "Контур задания")
        if all_city:
            unassigned = buildings.loc[~buildings.block_id.isin(contour_index), "population"].sum(skipna=False)
            recorded = indicators["population"]["value"]
            count = _scalar(recorded + unassigned) if recorded is not None else None
            indicators["population"]["value"] = count

        if adaptive:
            measures = measures.reindex(impact_index)
            measures["population"] = observations.population.groupby(observations.block_id).sum().reindex(impact_index, fill_value=0)
        if housing_threshold is not None:
            measures["indicator:74"] = housing_share(observations, housing_threshold, observations.block_id)
        for definition in indicator_definitions:
            calculator = definition.get("calculator")
            types = ([definition["service"]] if calculator == "service_provision" else definition.get("services", [])
                     if calculator == "service_provision_group" else [])
            if not types or not any(kind in requested for kind in types):
                continue
            access_only = access_types.intersection(types)
            if pilot and definition["number"] == "9.8.1":
                put(definition["id"], None, definition["unit"], "BlocksNet",
                    "Нет нормативов спроса и вместимости пожарных объектов.")
                definition = {**definition, "id": "access:fire", "group_method": "mean_available"}
                access_only = set(types)
            basis = spb_pilot.ACCESS_SOURCE if access_only else "Нормативный каталог, IduEdu и ObjectNat"
            available = [service_totals[kind] for kind in types if kind in service_totals]
            complete = len(available) == len(types)
            demand = sum(entry["demand"] for entry in available)
            supplied = sum(entry["supplied"] for entry in available)
            reason = None if demand and complete else "; ".join(dict.fromkeys(
                reasons.get(kind, "Нет подтверждённых входных данных сервиса.") for kind in types if not demand or kind not in service_totals
            ))
            put(definition["id"], (supplied / demand if demand and complete else None),
                definition.get("unit") or "б.р.", basis, reason,
                demand=demand if complete else None, supplied=supplied if complete else None,
                is_estimated=bool(estimated_types.intersection(types)))
            if definition.get("group_method") == "mean_available":
                from .aggregation import mean_available
                parts = []
                for kind in types:
                    entry = service_totals.get(kind, {})
                    quantity = entry.get("demand")
                    value = entry["supplied"] / quantity if quantity else None
                    parts.append(dict(service=kind, name=definition.get("labels", {}).get(kind) or norms.get(kind, {}).get("name_ru") or kind,
                                      hidden=value is None and kind in definition.get("hide_unavailable", []),
                                      value=value, demand=quantity, within=entry.get("supplied"),
                                      minutes=norms.get(kind, {}).get("accessibility"),
                                      reason=None if value is not None else reasons.get(kind, "Нет данных типа.")))
                known = [p for p in parts if p["value"] is not None]
                for part in known:
                    part["weight"] = 1 / len(known)
                put(definition["id"], float(mean_available([p["value"] for p in known])) if known else None,
                    definition["unit"], "Среднее доступных сервисов", None if known else reason,
                    components=parts, composition=[p["service"] for p in known],
                    is_estimated=not complete or bool(estimated_types.intersection(types)),
                    method="mean_available", basis=basis if access_only else f"Среднее по типам ({len(known)})")
                if known:
                    measures[definition["id"]] = pd.DataFrame(
                        {p["service"]: service_blocks[p["service"]] for p in known}).mean(axis=1)
            if len(types) == 1 and types[0] in service_blocks:
                measures[definition["id"]] = service_blocks[types[0]]

        if "green_areas" in env and "green_area" not in indicators:
            green = union_all(env["green_areas"])
            area = green.intersection(contour_geometry).area
            put("green_area", area / 10000, "га", env.get("source"), area_m2=area)
            measures["green_area"] = metric_blocks.intersection(green).area / 10000
        legal = observations if pilot else buildings
        if zoning:
            from .city_estimates import classify_zones, footprint, potential
            zones = zoning[int(is_project)].to_crs(metric_crs)
            zones = classify_zones(zones, zoning[2]) if not zones.empty else zones.assign(land_use=None)
            legal = _zoned(legal, zones, zoning[2], metric_crs, contour_index, contour_geometry,
                           metric_blocks, city_model, passport)
            occupied = pd.Series(contour_index.isin(legal.block_id), index=contour_index)
            if aggregates_only:
                occupied.loc[selected.index] = measures.footprint_area.loc[selected.index].gt(0)
            _, built, free, areas = footprint(contour.to_crs(metric_crs), occupied)
            measures["indicator:2"] = occupied.astype(float) * 100
            areas["1.2"]["value"] = min(100., areas["1.2"]["value"])
            if pilot:
                areas = {"1.2": areas["1.2"]}
            else:
                areas.update(potential(zones, built, free))
            for definition in indicator_definitions:
                number = definition.get("number")
                if number in areas:
                    entry = areas[number]
                    put(definition["id"], entry["value"], definition["unit"], entry["details"]["basis"],
                        is_estimated=True)
            if len(zoning) > 3 and zoning[3] is not None:
                from .city_estimates import pressure
                impact = pressure(contour_geometry, zones, zoning[3].to_crs(metric_crs))
                put("indicator:14", impact["value"], "%", impact["details"]["basis"], is_estimated=True)
                if pilot:
                    from .park_pressure import pressure_shares
                    shares = pressure_shares(metric_blocks, zones, zoning[3])
                    if shares is not None:
                        measures["indicator:14"] = shares * 100
        if pilot:
            values_by_block, available_land = spatial.spatial_indicators(
                areas_by_block, zones if zoning else None, restricted_areas(passport.get("rules", []), metric_crs))
            if not is_project and available_land is not None:
                eligible = union_all(available_land.array)
            for spec in indicator_definitions:
                code = spec.get("number")
                if code not in values_by_block:
                    continue
                column = values_by_block[code]
                value = _scalar(column.sum(skipna=False))
                measures[spec["id"]] = column
                basis = spatial.POTENTIAL if code in ("1.3", "1.4") else spatial.BASIS
                put(spec["id"], value, spec["unit"], basis, None if value is not None else
                    "Нужны полные контуры зданий и данные о соответствующих зонах.",
                    is_estimated=code != "1.1", version=spatial.VERSION)
            legal = _restrictions(legal, zoning, passport, metric_crs)
        if profile.get("generation"):
            indicators["indicator:16"] = indicators["population"]
            for row in indicator_definitions:
                if row["id"].startswith("indicator:") or (pilot and row.get("number")):
                    indicators.setdefault(row["id"], dict(value=None, unit=row["unit"], source="Каталог показателей",
                                                          reason="Нет расчёта или прогноза для этого контура."))
        risk_state = RiskState(indicators=indicators, support=support, local_support=local_support, buildings=_legal_rows(legal, contour_index),
                               environment=env, finance=finance,
                               missing_building_blocks=set(selected.index) if aggregates_only else set())
        if pilot:
            risk_state.block_metrics = [
                dict(id=str(key), block_id=str(key), fsi=row.fsi, gsi=row.gsi)
                for key, row in fields[["fsi", "gsi"]].iterrows()
            ]
        values.append((risk_state, measures, support_blocks, service_totals, reasons))

    left, right = values
    before_origins = before if all_city else before.loc[before.block_id.isin(impact_index)]
    after_origins = after if all_city else after.loc[after.block_id.isin(impact_index)]
    transport_services = dict(availability)
    if pilot:
        for mode in passport.get("transport", {}).values():
            for kind in mode.get("target_types", []):
                transport_services[kind] = baseline_services.get(kind)
    walk_by_block = {} if pilot else None
    transport = _transport(before_origins, after_origins, baseline_graphs, scenario_graphs,
                           baseline_services, transport_services, passport, detailed, pilot, walk_by_block)
    if pilot:
        for key, (state, measures, *_) in (("baseline", left), ("scenario", right)):
            walk = transport.get("walk", {})
            population_stats = walk.get(f"population_{key}", {})
            for definition in indicator_definitions:
                target = definition.get("service")
                if definition["calculator"] != "walk_accessibility" or target not in pilot["walk_targets"]:
                    continue
                value = population_stats.get("by_target", {}).get(target)
                if value is not None:
                    measures[definition["id"]] = walk_by_block["walk", key][target]
                state.indicators[definition["id"]] = dict(value=value, unit=definition["unit"],
                    source=pilot["walk_source"], reason=None if value is not None else
                    population_stats.get("reason") or walk.get("reason") or "Нет маршрутов к остановкам.")
    capitalization = land_evaluator(after, aggregates, scenario_graphs.get("walk")) if land_evaluator else None
    evaluation = dict(capitalization=capitalization, records=[left[0], right[0]], measures=[left[1], right[1]])
    if connectivity_evaluator is not None:
        connectivity_evaluator(evaluation)
    checks = profile.get("partial_checks")
    damage_layer = None
    if pilot:
        parks = baseline_services.get(checks["parks"])
        env = right[0].environment
        method = pilot.get("park_pressure")
        if (city_model and method and project is not None and parks is not None
                and not {"expected_damage", "reference_damage", "damage_parts"}.intersection(env)):
            from .park_pressure import park_pressure
            estimate = park_pressure(blocks, selected, before, project, parks, metric_crs, method,
                                     zones=zones if zoning else None,
                                     landfill=zoning[3] if zoning and len(zoning) > 3 else None)
            if estimate is not None:
                damage, damage_layer = estimate
                env.update(damage)
        areas = _building_environment(left, right, before.loc[removed], project,
                                      parks, selected, metric_blocks, metric_crs, pilot)
        if passport.get("test_profile") == "park-preservation-1":
            for row in left[0].buildings:
                row["new_park_m2"] = 0.
            for row in right[0].buildings:
                row["new_park_m2"] = areas.get(row["id"]) if areas is not None else None
    criteria = evaluate_risks(profile, passport, left[0], right[0], transport, contour_geometry,
                              is_synthetic=is_synthetic, capitalization=capitalization)
    efficiency = None
    if pilot:
        social = next(row for row in criteria if row["id"] == "social")
        for area, totals in local_totals.items():
            social["areas"][area]["service_totals"] = totals
            ratios = {}
            for kind in sorted(set(totals["baseline"]) | set(totals["scenario"])):
                before_count, after_count = (totals[side].get(kind, {}) for side in ("baseline", "scenario"))
                b, s = (count["supplied"] / count["demand"] if count.get("demand") else None
                        for count in (before_count, after_count))
                ratios[kind] = dict(baseline=b, scenario=s, delta=s-b if b is not None and s is not None else None)
            social["areas"][area]["provision"] = ratios
        from .management import project_efficiency
        criteria, efficiency = project_efficiency(
            pilot, criteria, left[0], right[0], eligible, *project_frames, metric_crs,
            inputs.get("assessment", {}), contour=contour_geometry, measures=evaluation["measures"])
        efficiency["contour_block_ids"] = list(impact_index)
    if not pilot and all("natural_areas" in state.environment for state in (left[0], right[0])):
        old, new = (union_all(state.environment["natural_areas"]).intersection(contour_geometry) for state in (left[0], right[0]))
        right[1]["land_take"] = metric_blocks.intersection(old.difference(new)).area
        left[1]["land_take"] = 0.0
    building_layers = _building_layers(before, after, building_inputs, impact_index)
    return {
        **evaluation, "damage_layer": damage_layer, "building_provision": building_layers,
        "management_efficiency": efficiency, "criteria": criteria,
        "support_blocks": [left[2], right[2]], "service_totals": [left[3], right[3]],
        "service_reasons": [left[4], right[4]], "transport": transport,
        "baseline_buildings": before.loc[removed] if profile.get("generation") else None,
        "project_buildings": project,
        "project_services": supplemental,
        "block_inputs": block_inputs, "impact_ids": list(impact_index), "service_zones": service_zones,
        "project_ids": list(selected.index) if adaptive else None,
        "estimated_service_area": (
            supplemental.loc[supplemental.area_estimated, ["id", "area"]].to_dict("records")
            if supplemental is not None and not supplemental.empty and supplemental.area_estimated.any() else []
        ),
        "estimated_service_capacity": (
            supplemental.loc[supplemental.capacity_estimated, ["id", "service_type", "capacity", "capacity_source"]].to_dict("records")
            if supplemental is not None and not supplemental.empty else []
        ),
        "external_service_counts": {kind: len(frame) for kind, frame in after_services.items()},
        "routing_mode": "replacement" if "roads" in inputs else "inherited",
    }
