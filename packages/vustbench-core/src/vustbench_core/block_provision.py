"""Квартальная обеспеченность. Распределение всегда предшествует отбору контура."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import iduedu
import numpy as np
import pandas as pd

from .catalog import validate_norms
from .datasets import fingerprint
from .scenario import membership
from .scenario_network import _project_points, CONNECTOR_SPEED_M_PER_MIN

METHOD = "blocksnet-proportional-2"
# Матрица не зависит от распределения мест. Сохраняем ключ уже построенной сети.
WALK_MATRIX_VERSION = "blocksnet-1"


def walk_matrix(blocks, graph, *, directory=None, walk_path=None):
    """IduEdu, пешие подходы от внутренних точек кварталов. Недостижимое время равно inf."""
    ids = blocks.index
    if not ids.is_unique or ids.empty or ids.hasnans:
        raise ValueError("Для расчёта нужны уникальные ID кварталов.")
    if directory is not None:
        signature = hashlib.sha256(pd.util.hash_pandas_object(blocks.geometry.to_wkb()).values.tobytes())
        signature.update(str([WALK_MATRIX_VERSION, iduedu.__version__, fingerprint([walk_path]), str(blocks.crs),
                              CONNECTOR_SPEED_M_PER_MIN]).encode())
        path = Path(directory) / (signature.hexdigest() + ".npy")
        if path.is_file():
            return pd.DataFrame(np.load(path, mmap_mode="r"), index=ids, columns=ids)
    if graph is None:
        graph = iduedu.read_urban_graph(walk_path)
    if graph.type != "walk":
        raise ValueError("Требуется пешеходный граф.")
    points = blocks.geometry.representative_point().reset_index(drop=True)
    projected, mapping = _project_points(graph, points, CONNECTOR_SPEED_M_PER_MIN, None)
    if mapping.empty or not mapping.index.is_unique or not mapping.index.isin(points.index).all():
        raise ValueError("Не все кварталы удалось связать с графом.")
    nodes = mapping.to_frame("graph_node_id")
    matrix = np.full((len(ids), len(ids)), np.inf, dtype=np.float32)
    offset = 0
    for times in iduedu.iter_od_matrix(projected, gdf_origins=nodes, gdf_destinations=nodes,
                                      weight="time_min", distance_format="dense", max_workers=4):
        matrix[np.ix_(mapping.index[offset:offset+len(times)], mapping.index)] = times
        offset += len(times)
    if offset != len(nodes):
        raise ValueError("Неполная матрица кварталов.")
    if directory is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=directory, delete=False) as tmp:
            np.save(tmp, matrix)
        Path(tmp.name).replace(path)
    return pd.DataFrame(matrix, index=ids, columns=ids)


def _membership(frame, blocks):
    if "block_id" not in frame:
        return membership(frame, blocks)
    member = frame.block_id
    if "geometry" in frame and member.isna().any():
        # При замене объектов внешние строки могут остаться без проектной привязки.
        return member.fillna(membership(frame.loc[member.isna()], blocks))
    return member


def block_population(buildings, blocks):
    member = _membership(buildings, blocks)
    if buildings.population.isna().any() or (buildings.population < 0).any():
        raise ValueError("Неизвестно население части зданий.")
    return buildings.population.groupby(member).sum().reindex(blocks.index, fill_value=0)


def block_capacity(layer, blocks):
    if layer.empty:
        return pd.Series(0, index=blocks.index)
    member = _membership(layer, blocks)
    if layer.capacity.isna().any() or (layer.capacity < 0).any() or (layer.capacity % 1 != 0).any():
        raise ValueError("Неизвестна вместимость части объектов.")
    return layer.capacity.groupby(member).sum().reindex(blocks.index, fill_value=0).astype("int64")


def _shared_supply(need, seats, homes, sites, minutes, trace=None):
    """Одновременно заполняем связи до исчерпания спроса или мест.

    Каждая единица исходного дефицита имеет одинаковый темп при равном пути.
    Связи фиксируются, когда один конец достигает лимита раньше всех соседей.
    Для остальных пересчитываем лимиты с вычетом уже закреплённых долей.
    """
    remaining = need.copy()
    rate = need[homes] / (1.0 + minutes.astype(float))

    def limit(index, budget):
        speed = np.bincount(index, weights=rate, minlength=len(budget))
        return np.divide(budget, speed, out=np.full_like(budget, np.inf), where=speed > 0)

    while homes.size:
        home_limit = limit(homes, remaining)
        site_limit = limit(sites, seats)
        first = np.minimum(home_limit[homes], site_limit[sites])
        # Проверяем все пути квартала, чтобы не учесть одно место дважды.
        home_ready = np.ones(need.size, dtype=bool)
        site_ready = np.ones(seats.size, dtype=bool)
        home_ready[homes[first < home_limit[homes]]] = False
        site_ready[sites[first < site_limit[sites]]] = False
        done = home_ready[homes] | site_ready[sites]
        allocated = rate[done] * first[done]
        if trace is not None:
            trace(homes[done], sites[done], allocated)
        remaining -= np.bincount(homes[done], weights=allocated, minlength=need.size)
        seats -= np.bincount(sites[done], weights=allocated, minlength=seats.size)
        np.maximum(remaining, 0, out=remaining)
        np.maximum(seats, 0, out=seats)
        homes, sites, rate = homes[~done], sites[~done], rate[~done]
    return need - remaining


def competitive_counts(population, capacity, matrix, norm, *, project_ids=(), contributions=None):
    """Кварталы BlocksNet, местное обслуживание и долевое распределение свободных мест."""
    validate_norms(norm)
    ids = population.index
    if not ids.is_unique or not all(ids.equals(axis) for axis in (capacity.index, matrix.index, matrix.columns)):
        raise ValueError("ID кварталов и матрицы времени не совпадают.")
    blocks = pd.DataFrame(dict(population=population, capacity=capacity))
    if not np.isfinite(blocks).all().all() or (blocks < 0).any().any() or (capacity % 1 != 0).any():
        raise ValueError("Некорректное население или вместимость.")
    if not population.any():
        return pd.DataFrame(dict(demand=0, supplied=0), index=ids)
    demand = np.ceil(population / 1000 * norm["demand"]).astype("int64")
    totals = pd.DataFrame(dict(demand=demand, supplied=np.minimum(demand, capacity).astype(float)))
    if contributions is not None:
        selected = ids.isin(project_ids)
        local = totals.supplied[selected & totals.supplied.gt(0)]
        contributions.update(local.to_dict())

    def record(homes, sites, amounts):
        used = selected[homes] & (amounts > 0)
        for site, amount in zip(ids.take(sites[used]), amounts[used]):
            contributions[site] = contributions.get(site, 0.) + float(amount)

    consumers = np.flatnonzero(demand > capacity)
    suppliers = np.flatnonzero(capacity > demand)
    times = matrix.to_numpy(copy=False)
    subset = times[np.ix_(consumers, suppliers)]
    if (subset < 0).any() or np.isnan(subset).any():
        raise ValueError("Некорректное время пути.")
    rows, cols = np.nonzero(subset <= norm["accessibility"])
    if not len(rows):
        return totals
    # Единый порядок суммирования исключает зависимость от порядка строк.
    rank = np.argsort(np.argsort(ids.astype(str).to_numpy()))
    homes, sites = consumers[rows], suppliers[cols]
    order = np.lexsort((rank[sites], rank[homes]))
    need = (demand - totals.supplied).to_numpy()
    seats = (capacity - totals.supplied).to_numpy(copy=True)
    supplied = _shared_supply(need, seats, homes[order], sites[order], subset[rows, cols][order],
                              record if contributions is not None else None)
    totals["supplied"] = np.minimum(demand, totals.supplied + supplied)
    return totals


def scenario_counts(buildings, layers, norms, graph, blocks, contour, *, compute=None, base_graph=True,
                    missing_reason=None, service_errors=None, block_inputs=None, project_ids=(), providers=None,
                    on_counts=None):
    """Тот же расчёт для всего города и контрольного задания, с последующим отбором."""
    from .scenario_impact import aggregate_services

    counts, reasons = {}, {}
    try:
        if missing_reason:
            raise ValueError(missing_reason)
        if graph is None:
            raise ValueError("Недоступен пешеходный граф.")
        population = block_population(buildings, blocks)
        matrix = None
    except ValueError as exc:
        return {}, {}, dict.fromkeys(norms, str(exc))
    for kind, norm in norms.items():
        layer = layers.get(kind)
        if layer is None:
            reasons[kind] = (service_errors or {}).get(kind, "Нет полного состава сервисов.")
            continue
        try:
            capacity = block_capacity(layer, blocks)
            contributions = {}
            trace = dict(project_ids=project_ids, contributions=contributions) if providers is not None else {}
            if compute is not None and base_graph:
                counts[kind] = compute(kind, population, capacity, norm, **trace)
            else:
                if matrix is None:
                    matrix = walk_matrix(blocks, graph)
                counts[kind] = competitive_counts(population, capacity, matrix, norm, **trace)
            if providers is not None:
                # Объекты одного квартала имеют общее время пути. Делим его поток по вместимости.
                member = _membership(layer, blocks)
                participating = member.isin(contributions) & layer.capacity.gt(0)
                sites = layer.loc[participating, ["geometry", "capacity"]].copy()
                hosts = member.loc[participating]
                sites["supplied"] = hosts.map(contributions) * sites.capacity / hosts.map(capacity)
                providers[kind] = sites
        except (ValueError, KeyError) as exc:
            reasons[kind] = str(exc)
        if on_counts and kind in counts:
            on_counts(kind, counts[kind])
    if block_inputs is not None:
        block_inputs.update(counts)
    return *aggregate_services(counts, contour, reasons), reasons
