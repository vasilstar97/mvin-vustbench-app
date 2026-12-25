"""Обеспеченность обоих состояний с конкуренцией за вместимость."""

from tempfile import TemporaryFile

import numpy as np
import objectnat
import pandas as pd

from .catalog import validate_norms
from .demand import allocate_demand
from .native import ObjectNatDistanceFrame
from .scenario_network import distance_matrix, sparse_travel_times
from .social import evaluate_support, settlement


METHOD = "objectnat-buildings-1"


def sparse_supply(matrix, demand, capacity, threshold, *, trace=None):
    """ObjectNat 3.1 allocation, without its additional city-sized flow and distance tables."""
    from objectnat._rust import provision_allocate

    if not matrix.nnz:
        return np.zeros(len(demand), dtype=np.int64)
    matrix.sort_indices()
    # Match the column-major order of ObjectNatDistanceFrame, including zero-minute pairs.
    with TemporaryFile() as backing:
        count = matrix.nnz
        indices = np.memmap(backing, dtype=np.int64, mode="w+", shape=(2, count))
        backing.truncate(indices.nbytes + count * 8)
        costs = np.memmap(backing, dtype=np.float64, mode="r+", offset=indices.nbytes, shape=(count,))
        indices[0] = matrix.indices
        for col, (start, end) in enumerate(zip(matrix.indptr, matrix.indptr[1:])):
            indices[1, start:end] = col
        costs[:] = matrix.data
        indices.flush()
        costs.flush()
        rows, cols, units = provision_allocate(indices[0], indices[1], costs, demand, capacity,
                                               float(threshold), seed=0, n_threads=1)
    if not len(rows):
        return np.zeros(len(demand), dtype=np.int64)
    within = np.asarray(matrix[rows.copy(), cols.copy()]).ravel() <= threshold
    if trace is not None:
        trace(rows[within], cols[within], units[within])
    return np.bincount(rows[within], weights=units[within], minlength=len(demand)).astype(np.int64)


def provision_totals(buildings, services, norm, graph, *, project_ids=(), contributions=None):
    """Распределение выполняется по всему входному контексту до отбора кварталов."""
    try:
        validate_norms(norm)
    except ValueError:
        return None, "В каталоге нет корректного норматива сервиса."
    if buildings.population.isna().any():
        return None, "Неизвестно население части зданий."
    # ObjectNat принимает целые единицы. Меняем единицу спроса и вместимости вместе.
    scale = norm.get("demand_scale", 1)
    if type(scale) is not int or scale < 1:
        raise ValueError("Масштаб спроса должен быть положительным целым числом.")
    demand = allocate_demand(buildings.population, norm["demand"] * scale)
    if scale != 1 and services is not None:
        services = services.assign(capacity=services.capacity * scale)
    counts, reason = _allocate(buildings, services, norm, graph, demand, project_ids, contributions, scale)
    if counts is not None and scale != 1:
        counts = counts / scale
    return counts, reason


def _allocate(buildings, services, norm, graph, demand, project_ids, contributions, scale):
    totals = pd.DataFrame({"demand": demand, "supplied": 0}, index=buildings.index)
    if not demand.any():
        return totals, None
    if services is None:
        return None, "Нет полного состава сервисов."
    supply = services.loc[services.capacity > 0]
    if supply.empty:
        return totals, None
    if graph is None:
        return None, "Недоступен пешеходный граф."
    consumers = buildings.loc[demand > 0].assign(demand=demand)
    threshold = float(norm["accessibility"])

    def record(rows, cols, units):
        # Только фактически назначенные ObjectNat места в пределах норматива.
        selected = consumers.block_id.isin(project_ids).to_numpy()[rows]
        used = np.bincount(cols[selected], weights=units[selected], minlength=len(supply))
        contributions.update(zip(supply.index[used > 0], (used[used > 0] / scale).tolist()))

    if len(consumers) * len(supply) > 1_000_000:
        matrix = sparse_travel_times(graph, consumers, supply, cutoff=3 * threshold)
        totals.loc[consumers.index, "supplied"] = sparse_supply(
            matrix, consumers.demand.to_numpy(dtype=np.int64), supply.capacity.to_numpy(dtype=np.int64), threshold,
            trace=record if contributions is not None else None)
        return totals, None
    matrix = distance_matrix(graph, consumers, supply, cutoff=3 * threshold)
    allocation = objectnat.get_service_provision(
        buildings=consumers,
        services=supply,
        distance_matrix=ObjectNatDistanceFrame(matrix),
        threshold=threshold,
        buildings_demand_column="demand",
        services_capacity_column="capacity",
        seed=0,
    )
    if contributions is not None:
        flow = allocation.flow.sparse.to_coo()
        costs = allocation.distance_matrix.to_numpy()[flow.row, flow.col]
        within = costs <= threshold
        record(flow.row[within], flow.col[within], flow.data[within])
    totals["supplied"] = allocation.demand_rows["supplied_demands_within"].reindex(totals.index, fill_value=0)
    return totals, None


def provision_values(counts):
    """Combine service types only after calculating each type at the requested level."""
    ratios = {kind: data.supplied.div(data.demand.where(data.demand > 0)) for kind, data in counts.items()}
    return pd.DataFrame(ratios).mean(axis=1)


def service_provision(buildings, services, norms, graph, contour_ids, block_ids, *, missing_reason=None,
                      cached_totals=None, service_errors=None, block_inputs=None, building_inputs=None, calculator=None,
                      project_ids=(), providers=None, on_counts=None):
    """Reuse building-level counts only before selecting the assessment contour."""
    territory, blocks, reasons = {}, {}, {}
    member = buildings.block_id
    selected_rows = member.isin(contour_ids) if contour_ids is not None else None
    for kind, norm in norms.items():
        reason = (service_errors or {}).get(kind) or missing_reason
        layer = services.get(kind)
        if reason or layer is None:
            reasons[kind] = reason or "Нет полного состава сервисов."
            continue
        contributions = {}
        trace = dict(project_ids=project_ids, contributions=contributions) if providers is not None else {}
        totals = cached_totals(kind, norm, buildings) if not trace and cached_totals and graph is not None else None
        if totals is None:
            totals, reason = (calculator(kind, buildings, layer, norm, graph, **trace) if calculator else
                              provision_totals(buildings, layer, norm, graph, **trace))
        if totals is None:
            reasons[kind] = reason
            continue
        if providers is not None:
            sites = layer.loc[layer.index.isin(contributions), ["geometry", "capacity"]].copy()
            sites["supplied"] = sites.index.map(contributions)
            providers[kind] = sites
        if building_inputs is not None:
            building_inputs[kind] = totals
        selected = totals.loc[selected_rows] if selected_rows is not None else totals
        total = selected[["demand", "supplied"]].sum()
        territory[kind] = total.to_dict()
        grouped = totals.groupby(member)[["demand", "supplied"]].sum()
        if block_inputs is not None:
            block_inputs[kind] = grouped
        if on_counts:
            on_counts(kind, grouped)
        by_block = grouped.reindex(block_ids, fill_value=0)
        blocks[kind] = by_block["supplied"].div(by_block["demand"].where(by_block["demand"] > 0))
        if not total.demand:
            reasons[kind] = "В контуре нет спроса на сервис."
    return territory, blocks, reasons


def activity_inputs(model, activities, index, territory, blocks):
    from .scenario import number

    activities = {} if activities is None else activities
    known = {node["activity"] for node in model["nodes"] if node["operation"] == "activity"}
    if not isinstance(activities, dict) or set(activities) - known:
        raise ValueError("Неизвестный вход деятельности.")
    for key, data in activities.items():
        if not isinstance(data, dict) or not all(isinstance(data.get(k), str) and data[k].strip()
                                                for k in ("source", "version", "method")):
            raise ValueError(f"{key}: нужны источник, метод и версия.")
        rows = data.get("blocks")
        if not isinstance(rows, dict) or set(rows) - set(map(str, index)):
            raise ValueError(f"{key}: неверный состав кварталов.")
        demand = supplied = 0
        ratios = {}
        for bid, row in rows.items():
            if not isinstance(row, dict):
                raise ValueError(f"{key}: нужны спрос и удовлетворённый спрос.")
            d = number(row.get("demand"), "demand")
            s = number(row.get("supplied"), "supplied")
            if s > d:
                raise ValueError(f"{key}: удовлетворённый спрос превышает общий.")
            demand += d
            supplied += s
            ratios[bid] = s / d if d else np.nan
        blocks[key] = pd.Series([ratios.get(str(i), np.nan) for i in index], index=index)
        if len(rows) == len(index):
            territory[key] = {"demand": demand, "supplied": supplied}


def support_profiles(model, group_ids, territory, blocks, index, reasons, activities=None, limits=None,
                     *, city_counts=None, details_for=None):
    """External activity totals use the same sum-before-division rule as services."""
    activities = activities or {}
    territory, blocks = dict(territory), dict(blocks)
    activity_inputs(model, activities, index, territory, blocks)

    def ratio(total):
        return total["supplied"] / total["demand"] if total["demand"] else np.nan

    nodes = model["nodes"]
    definitions = {node["id"]: node for node in nodes}
    urban = pd.Index(["territory"])
    inputs = {service: pd.Series([ratio(total)], index=urban) for service, total in territory.items()}
    at_territory = evaluate_support(nodes, inputs, urban)
    if city_counts:
        city_index = next(iter(city_counts.values())).index
        for kind, counts in city_counts.items():
            blocks[kind] = counts.supplied.div(counts.demand.where(counts.demand > 0))
        at_blocks = evaluate_support(nodes, blocks, city_index)
        # Keep numeric profiles for every block. Expand the tree only in the assessment contour.
        for group in group_ids:
            city_counts[f"support.{group}"] = pd.DataFrame({
                "value": at_blocks.values[group], "coverage": at_blocks.coverage[group],
            })
    else:
        at_blocks = evaluate_support(nodes, blocks, index)

    def visit(identifier, result, row, weight=None):
        definition = definitions[identifier]
        operation = definition["operation"]
        value = result.values.at[row, identifier]
        service = definition.get("service")
        return {
            "id": identifier, "name": definition["name"], "operation": operation,
            **({"service": service} if service else {}),
            "value": float(value) if pd.notna(value) else None,
            "coverage": float(result.coverage.at[row, identifier]),
            "unit": "б.р.", "weight": weight,
            "reason": reasons.get(service, "Нет обязательных входов.") if pd.isna(value) else None,
            "source": activities.get(definition.get("activity"), {}).get("source", model.get("source")),
            **({"method": activities[definition["activity"]]["method"],
                "version": activities[definition["activity"]]["version"]} if definition.get("activity") in activities else {}),
            "components": [visit(dep["id"], result, row, dep.get("weight")) for dep in definition.get("dependencies", [])],
        }

    def known_leaves(node):
        if not node["components"]:
            key = node["id"]
            if "version" in node:
                key += ":" + node["version"] + ":" + node["method"]
            return {key} if node["value"] is not None else set()
        return set().union(*(known_leaves(child) for child in node["components"]))

    def result_at(result, row):
        profiles = {}
        for identifier in group_ids:
            node = visit(identifier, result, row)
            axes = [part["value"] for part in node["components"]]
            node["typology"] = settlement(axes, model, limits)
            node["settlement"] = node["typology"]["type_name"]
            profiles[identifier] = {**node, "details": node["components"],
                                    "composition": [model["model_version"], *sorted(known_leaves(node))]}
        return profiles

    if details_for is None:
        details_for = index
    profiles = {str(row): result_at(at_blocks, row) for row in details_for}
    if city_counts and len(details_for) < len(index):
        # The map only needs the support score and a comparable set of inputs.
        def leaves(identifier):
            deps = definitions[identifier].get("dependencies", [])
            return set().union(*(leaves(d["id"]) for d in deps)) if deps else {identifier}

        for group in group_ids:
            keys = sorted(leaves(group))
            known = at_blocks.values.loc[index, keys].notna()
            for row, flags in zip(index, known.to_numpy()):
                if row in details_for:
                    continue
                value = at_blocks.values.at[row, group]
                profiles.setdefault(str(row), {})[group] = dict(
                    value=float(value) if pd.notna(value) else None,
                    composition=[key for key, valid in zip(keys, flags) if valid])
    return result_at(at_territory, "territory"), profiles
