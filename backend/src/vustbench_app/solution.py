"""Layer validation within the scenario passport and result lifecycle."""
import hashlib
import json
from math import isfinite

from fastapi import HTTPException
from pyproj import CRS
from pyproj.exceptions import CRSError

from vustbench_core.solution_input import normalize
from vustbench_core.solution_metrics import metrics, road_times
from vustbench_core.solution_spatial import spatial
from .workspaces import _save


EDITABLE = {
    "building-iii": {"buildings", "services"},
    "building-iv": {"buildings", "services", "roads"},
    "general": {"buildings", "services", "roads", "zones"},
    "zoning-v": {"buildings", "services", "zones"},
}


def load_task(settings, identifier, block_ids):
    def read(path):
        return json.loads(path.read_text(encoding="utf-8-sig"))

    try:
        task = read(settings.data_dir / "solution_tasks" / f"{identifier}.json")
        if sorted(task["block_ids"]) != block_ids:
            raise HTTPException(422, "Кварталы не соответствуют заданию.")
        editable = EDITABLE[task["profile"]]
        crs = CRS.from_user_input(task["crs"])
        if not crs.is_projected or any(axis.unit_conversion_factor != 1 for axis in crs.axis_info[:2]):
            raise ValueError("Нужна метрическая проекция.")
        for key in ("living_share", "min_gap"):
            value = task.get(key)
            if value is not None and (type(value) not in (int, float) or not isfinite(value)
                                      or value < 0 or key == "living_share" and not 0 < value <= 1):
                raise ValueError(key)
        if not set(task.get("required_objects", [])) <= editable:
            raise ValueError("required_objects")
        fixed = EDITABLE["general"] - editable
        if task["profile"] == "zoning-v":
            fixed.remove("roads")
        if set(task["fixed"]) != fixed or not set(task["preserved"]) <= editable:
            raise ValueError("Неверный состав фиксированных или сохраняемых слоёв.")
        catalog = read(settings.data_dir / "bn_service_types.json")
        limits = read(settings.configuration("solution_limits.json"))
        if not catalog or not all(isinstance(item["name"], str) and
                                  isinstance(item.get("units", []), list) and
                                  isinstance(item.get("land_use", []), list) for item in catalog):
            raise ValueError("bn_service_types")
        if type(task.get("full_zoning", True)) is not bool:
            raise ValueError("full_zoning")
        for use in ("residential", "business", "recreation", "special", "industrial", "agriculture", "transport"):
            for key in ("area", "gsi", "fsi"):
                low, high = limits[use][key]
                if not (isfinite(low) and isfinite(high) and 0 <= low <= high):
                    raise ValueError(f"{use}.{key}")
        context, _, _ = normalize({**task["fixed"], **task["preserved"]}, crs, catalog,
                                  task.get("living_share"))
        task["editable"] = sorted(editable)
        return task, {"catalog": catalog, "limits": limits, "context": context}
    except (OSError, KeyError, TypeError, ValueError, CRSError, OverflowError, AttributeError) as exc:
        raise HTTPException(500, {"code": "assignment_configuration", "message": str(exc)}) from exc


def evaluate(root, assignment, models, name, uploaded, parse, digest, stage=None):
    task = assignment["solution_task"]
    editable = set(task["editable"])
    problems = [{"loc": [role], "msg": "Слой обязателен" if role in editable else "Слой не изменяется"}
                for role in sorted(editable.symmetric_difference(uploaded))]
    layers = {}
    for role in sorted(editable.intersection(uploaded)):
        try:
            layer = parse(uploaded[role])
        except ValueError as exc:
            problems.append({"loc": [role], "msg": str(exc)})
            continue
        for key in ("assignment_id", "assignment_version"):
            if key in layer and layer[key] != assignment["id"]:
                problems.append({"loc": [role, key], "msg": "Несовпадение с паспортом"})
        if role in task.get("required_objects", []) and layer.get("features") == []:
            problems.append({"loc": [role, "features"], "msg": "Нужны объекты"})
        layers[role] = layer
    crs, catalog = task["crs"], models["catalog"]
    try:
        normalized, restored, checks = normalize(layers, crs, catalog, task.get("living_share"))
    except ValueError as exc:
        problems.extend(exc.args[0])
    if problems:
        raise HTTPException(422, problems)

    context, boundary = models["context"], assignment["contour"]
    checks.extend(road_times(normalized, context, crs))
    for index, road in enumerate(normalized.get("roads", {}).get("features", [])):
        for field in ("length_meter", "time_min"):
            value = road["properties"].get(field)
            if value is not None:
                restored.append({"objects": [f"roads/{road.get('id', index)}"], "field": field,
                                 "value": value, "source": "geometry" if field == "length_meter" else "zones"})
    if stage:
        stage("constraints")
    records, assignments, ambiguous = spatial(normalized, context, boundary, crs, catalog,
                                               task.get("full_zoning", True), task.get("min_gap"))
    checks.extend(records)
    if stage:
        stage("indicators")
    checks.extend(metrics(normalized, context, boundary, crs, assignments, ambiguous, models["limits"]))
    current = [item for item in checks if not item.get("existing")]
    failed = any(item["status"] == "failed" and item["severity"] == "violation" for item in current)
    incomplete = any(item["status"] == "not_checked" for item in current)
    hashes = {key: hashlib.sha256(raw).hexdigest() for key, raw in uploaded.items()}
    version = digest({"assignment": assignment["version"], "inputs": hashes, "validation": 1})
    name = (name or "").strip() or "Сценарий"
    identifier = digest({"scenario_version": version, "name": name})
    result = {"id": identifier, "name": name, "scenario_version": version, "input_hashes": hashes,
              "assignment_id": assignment["id"], "assignment_version": assignment["version"],
              "is_synthetic": assignment["is_synthetic"], "status": "completed",
              "compliance": "failed" if failed else "not_checked" if incomplete else "passed",
              "normalized": normalized, "restored": restored, "checks": current,
              "existing_checks": [item for item in checks if item.get("existing")]}
    folder = root / "runs" / identifier
    folder.mkdir(parents=True, exist_ok=True)
    for role, raw in uploaded.items():
        (folder / f"{role}.geojson").write_bytes(raw)
    _save(folder / "result.json", result)
    return result
