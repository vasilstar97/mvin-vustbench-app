"""Паспорта заданий, отдельные файлы сценариев и неизменяемые результаты."""

from dataclasses import dataclass, replace
from functools import lru_cache, partial
import hashlib
from importlib.metadata import version
import json
from math import isclose
from pathlib import Path
import re
from threading import RLock
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
import geopandas as gpd
from iduedu.graph.io import read_urban_graph
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from shapely import union_all
from shapely.geometry import mapping
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
import vustbench_core
from vustbench_core.building_inputs import BLOCK_STATISTICS_VERSION
from vustbench_core.catalog import read_catalog
from vustbench_core.datasets import fingerprint, load_city, read_geometry
from vustbench_core.management import land_loss
from vustbench_core.quarter_effects import block_social_risk
from vustbench_core.risk import SUPPORT_SUMMARY_VERSION, support_risk, spb_profile, SPB_VERSION, validate_building_profile
from vustbench_core.indicator_links import annotate, validate_links, resolve_reference, project_catalog, block_catalog
from vustbench_core.generation import building_services, check_buildings, check_placement, generation_rules
from vustbench_core.scenario import SCENARIO_INPUT_VERSION, collection, replace_zones
from vustbench_core.scenario_calculation import calculate_scenario, validate_assignment
from vustbench_core.scenario_network import NETWORK_VERSION
from vustbench_core.scenario_provision import METHOD as PROVISION_METHOD, provision_values

from . import scenario_demo, land, spb_pilot, block_assessment
from .city_estimates import scenario_connectivity
from .datasets import DatasetStore
from .indicators import IndicatorStore, provision_services
from .scenario_baseline import cached_provision, load_baseline_services
from .runs import RunStore
from .settings import Settings
from .workspaces import MAX_UPLOAD_BYTES, Workspaces, _json, _save
from . import solution

ROLES = ("buildings", "aggregates", "services", "roads", "assessment", "zones")
HASH_ID = re.compile(r"[0-9a-f]{64}")
VERSIONS = {name: version(name) for name in ("vustbench-app", "vustbench-core", "blocksnet", "iduedu", "objectnat", "geopandas", "shapely")}


def _hash(value):
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _file_signature(path):
    stat = path.stat()
    return (path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=256)
def _file_digest(signature):
    return fingerprint([signature[0]])


@lru_cache(maxsize=2)
def _city_snapshot(buildings, blocks, territory):
    return load_city(buildings[0].parent)


@lru_cache(maxsize=3)
def _graph_snapshot(signature):
    return read_urban_graph(signature[0])


def _geojson(frame):
    return json.loads(frame.to_json(drop_id=True, na="null"))


def _building_layer(frame):
    fields = ("id", "block_id", "name", "number_of_floors", "footprint_area", "build_floor_area",
              "is_living", "population", "geometry")
    if "number_of_floors" not in frame and "storeys_count" in frame:
        frame = frame.rename(columns={"storeys_count": "number_of_floors"})
    return _geojson(frame[[key for key in fields if key in frame]])


def _identifier(value):
    if not HASH_ID.fullmatch(value):
        raise FileNotFoundError(value)
    return value


def _strict_json(raw):
    def invalid(value):
        raise ValueError(f"Недопустимое числовое значение {value}.")

    result = json.loads(raw.decode("utf-8-sig"), parse_constant=invalid)
    if not isinstance(result, dict):
        raise ValueError("Ожидается объект JSON.")
    return result


@dataclass(frozen=True)
class Baseline:
    identifier: str
    settings: Settings
    name: str | None = None

    @property
    def synthetic(self):
        return self.identifier == "demo"

    def demo(self):
        return _demo_snapshot(_file_signature(self.settings.data_dir / "blocks.geojson"))

    def blocks(self):
        if self.synthetic:
            return self.demo()[0].blocks
        return _source_blocks(_file_signature(self.settings.data_dir / "blocks.geojson"))

    def city(self):
        if self.synthetic:
            return self.demo()[0]
        data = self.settings.data_dir
        territory = data / "territory.json"
        return _city_snapshot(_file_signature(data / "buildings.geojson"), _file_signature(data / "blocks.geojson"),
                              _file_signature(territory) if territory.is_file() else None)

    def inputs(self):
        if self.synthetic:
            signature = _file_signature(self.settings.data_dir / "blocks.geojson")
            return {"synthetic": scenario_demo.VERSION, "blocks.geojson": _file_digest(signature)}
        source = self.settings.data_dir
        inputs = {name: source / name for name in (
            "blocks.geojson", "buildings.geojson", "territory.json", "bn_service_types.json",
            "scenario_passport.json", "assessment.json", "functional_zones.geojson", "land_use_rules.json",
        )}
        inputs.update({f"services/{path.name}": path for path in (source / "services").glob("*.geojson")})
        inputs.update({f"graph:{mode}": path for mode, path in self.graph_paths().items()})
        hashes = {name: _file_digest(_file_signature(path)) for name, path in sorted(inputs.items()) if path.is_file()}
        if self.identifier == "city":
            hashes["building_recovery"] = BLOCK_STATISTICS_VERSION
            hashes.update({f"land:{k}": value for k, value in land.scenario_inputs(self.settings, self.blocks()).items()})
        return hashes

    def graph_paths(self):
        data = self.settings.data_dir
        configured = self.settings.graph_path
        return {"walk": configured or data / "walk.urbangraph", "car": data / "car.urbangraph"}

    def graphs(self):
        if self.synthetic:
            signature = _file_signature(self.settings.data_dir / "blocks.geojson")
            return {mode: _demo_graph(signature, mode) for mode in ("walk", "car")}
        return {mode: _graph_snapshot(_file_signature(path)) for mode, path in self.graph_paths().items() if path.is_file()}

    def profile_inputs(self, default_support):
        if self.synthetic:
            _, passport, support, norms, _, _ = self.demo()
            return dict(passport), support, norms
        source = self.settings.data_dir
        support_path = self.settings.configuration("social_support.json")
        support = _json(support_path) if support_path.is_file() else default_support
        path = source / "scenario_passport.json"
        passport = _json(path) if path.is_file() else {"source": "Подготовленные входы исходной территории"}
        if not isinstance(passport, dict):
            raise ValueError("Паспорт сценария должен быть объектом JSON.")
        norms = {row["name"]: row for row in read_catalog(source)} if (source / "bn_service_types.json").is_file() else {}
        passport.setdefault("social_groups", [row["id"] for row in support["nodes"] if row["operation"] == "k_sd"])
        if self.identifier == "city" and "service_types" not in passport:
            definitions = IndicatorStore(self.settings, None, None).definitions()
            used = {name for row in definitions for name in provision_services(row)}
            used.update(node["service"] for node in support["nodes"] if node["operation"] == "service")
            passport["service_types"] = sorted(used.intersection(norms))
        passport.setdefault("service_types", list(norms))
        raw_assessment = source / "assessment.json"
        if raw_assessment.is_file() and "baseline_assessment" not in passport:
            environment = _json(raw_assessment)
            passport["baseline_assessment"] = {"environment": {**environment, "source": "data/assessment.json"}}
        return passport, support, norms


@lru_cache(maxsize=3)
def _source_blocks(signature):
    frame = read_geometry(signature[0], "block")
    collections = frame.geom_type.eq("GeometryCollection")
    for key, geom in frame.loc[collections, "geometry"].items():
        frame.at[key, "geometry"] = union_all([part for part in geom.geoms if part.geom_type in {"Polygon", "MultiPolygon"}])
    return frame.loc[frame.geom_type.isin({"Polygon", "MultiPolygon"})]


@lru_cache(maxsize=2)
def _demo_snapshot(signature):
    return scenario_demo.example(_source_blocks(signature))


@lru_cache(maxsize=4)
def _demo_graph(signature, mode):
    return scenario_demo.baseline_graph(mode, _source_blocks(signature))


def _block_selection(blocks, block_ids):
    bad = sorted(set(block_ids) - set(blocks.index))
    if bad:
        raise ValueError(f"Кварталы отсутствуют в исходной территории: {', '.join(bad)}.")
    selected = blocks.loc[block_ids, ["id", "geometry"]]
    if not selected.geom_type.isin({"Polygon", "MultiPolygon"}).all():
        raise ValueError("Выбранные кварталы должны иметь полигональную геометрию.")
    return selected


def _comparison(before, after):
    return {"baseline": before, "scenario": after, "delta": after - before if before is not None and after is not None else None}


def _estimated(before, after):
    return {"baseline": bool(before), "scenario": bool(after), "delta": bool(before or after)}


def _optional_number(value):
    return float(value) if pd.notna(value) else None


def _statistics(result, blocks, definitions, profile):
    base, project = result["records"]
    baseline, scenario = result["measures"]
    before_support, after_support = result["support_blocks"]
    definitions = {row["id"]: row for row in definitions}
    population = next((row for row in definitions.values() if row.get("result_field") == "population"), {})
    definitions["population"] = population
    for field in ("floor_area", "fsi"):
        if f"blocks:{field}" in definitions:
            definitions[field] = definitions[f"blocks:{field}"]
    names = {"population": "Численность населения", "floor_area": "Поэтажная площадь",
             "fsi": "Коэффициент интенсивности застройки (FSI)", "green_area": "Площадь природных территорий"}
    block_columns = {"floor_area": "build_floor_area", "indicator:16": "population"}
    definitions["access:fire"] = dict(name="Автомобильная доступность пожарных частей и постов",
                                      number="", precision=3, groups=[dict(name="Доступность служб", number="")])
    layers, block_layers, indicators = [], {}, []

    project_ids = set(result.get("project_ids") or ())

    def add_layer(identifier, name, unit, columns, bounds=None, metadata=None, *, external=()):
        rows = {str(key): _comparison(_optional_number(columns[0].loc[key]), _optional_number(columns[1].loc[key]))
                for key in blocks.index if not project_ids or key in project_ids or key in external}
        if project_ids:
            rows = {key: row for key, row in rows.items() if key in project_ids or
                    (row["delta"] is not None and abs(row["delta"]) > 1e-12)}
        numbers = [value for row in rows.values() for value in (row["baseline"], row["scenario"]) if value is not None]
        if not numbers and not (project_ids and bounds):
            return None
        spread = max((abs(row["delta"]) for row in rows.values() if row["delta"] is not None), default=0) or 1
        lower, upper = bounds or (min(0, min(numbers)), max(0, max(numbers)))
        layers.append({"id": identifier, "name": name, "unit": unit, "range": [lower, upper if upper > lower else lower + 1],
                       "delta_range": [-spread, spread], **(metadata or {})})
        block_layers[identifier] = rows
        return identifier

    keys = dict.fromkeys([*base.indicators, *project.indicators])
    for key in keys:
        left = base.indicators.get(key, {})
        right = project.indicators.get(key, {})
        definition = definitions.get(key, {})
        name = definition.get("name", names.get(key, key))
        unit = right.get("unit") or left.get("unit") or ""
        column = block_columns.get(key, key)
        views = definition.get("map", {})
        meta = {field: definition[field] for field in ("number", "groups", "precision") if field in definition}
        layer_id = None
        if column in baseline or column in scenario:
            empty = pd.Series(index=blocks.index, dtype=float)
            external = set()
            if project_ids and left.get("composition") == right.get("composition"):
                for kind in provision_services(definition) if "calculator" in definition else ():
                    external.update(result["service_zones"].get(kind, ()))
                if key in {"indicator:50", "indicator:56", "indicator:57", "indicator:74"}:
                    external.update(blocks.index)
            layer_id = add_layer(key, name, unit, (baseline.get(column, empty), scenario.get(column, empty)),
                                 views.get("range"), {**({"colors": views["colors"]} if "colors" in views else {}),
                                                      **({"precision": meta["precision"]} if "precision" in meta else {})}, external=external)
        flag = f"{key}_estimated"
        if layer_id and (flag in baseline or flag in scenario):
            default = pd.Series(False, index=blocks.index)
            left_flags, right_flags = baseline.get(flag, default), scenario.get(flag, default)
            for block_id, row in block_layers[layer_id].items():
                row["estimated"] = _estimated(left_flags.at[block_id], right_flags.at[block_id])
        if left.get("is_estimated") or right.get("is_estimated"):
            meta["estimated"] = _estimated(left.get("is_estimated"), right.get("is_estimated"))
        mismatch = left.get("composition") != right.get("composition") or left.get("unit") != right.get("unit")
        if profile.get("building"):
            mismatch |= any(left.get(k) != right.get(k) for k in ("method", "period", "version", "horizon"))
        comparison = _comparison(left.get("value"), right.get("value"))
        if mismatch:
            comparison["delta"] = None
            if layer_id:
                for block in block_layers[layer_id].values():
                    block["delta"] = None
        if layer_id and definition.get("calculator") in {"service_provision", "service_provision_group"}:
            types = provision_services(definition)
            services = {}
            for state, record in (("baseline", left), ("scenario", right)):
                frame = result.get("building_provision", {}).get(state)
                kinds = record.get("composition", types)
                if frame is not None and kinds and all(f"{kind}.demand" in frame for kind in kinds):
                    services[state] = kinds
            if services:
                layers[-1]["building_services"] = services
                layers[-1]["building_delta"] = not mismatch and len(services) == 2
        indicators.append({"id": key, "name": name, "unit": unit, **meta, "layer_id": layer_id,
                           **comparison,
                           "reason": "Несопоставимые единицы или состав." if mismatch else right.get("reason") or left.get("reason"),
                           "source": {"baseline": left, "scenario": right},
                           "definition": profile["territory_aggregation"].get(key, definition)})

    by_indicator = {row["id"]: row for row in indicators}
    for group in result["criteria"]:
        if group["id"] == "social":
            for row in group["components"]:
                identifier = row["id"]
                sides = [
                    pd.Series({key: support[key].get(identifier, {}).get("value") for key in blocks.index}, dtype=float)
                    for support in (before_support, after_support)
                ]
                row["layer_id"] = add_layer(identifier, row["name"], "б.р.", sides, (0, 1), external=blocks.index)
            losses, original = {}, {}
            for key in blocks.index:
                for end, target in ((after_support, losses), (before_support, original)):
                    values = [support_risk(before_support[str(key)][part["id"]], end[str(key)][part["id"]])
                              for part in group["components"]]
                    if values and None not in values:
                        risk = max(values)
                        if target is losses and group.get("dimensions"):
                            risk = block_social_risk(profile["building"]["social_dimensions"], risk,
                                                     baseline.loc[key], scenario.loc[key])
                        target[key] = risk
            loss = pd.Series(losses, index=blocks.index, dtype=float)
            start = pd.Series(original, index=blocks.index, dtype=float)
            group["layer_id"] = add_layer("social", group["name"],
                                          "б.р.", (start, loss), (0, 1), external=blocks.index)
        elif group["id"] == "land_take":
            loss = None
            if group["aggregation"] == "new_green_occupation":
                free = baseline["indicator:12"] * 1e6
                loss = pd.Series({k: land_loss(scenario.at[k, "land_take"], free[k])
                                  for k in free.dropna().index}, index=blocks.index, dtype=float)
            elif all({"indicator:3", "indicator:5", "indicator:6"}.issubset(frame) for frame in (baseline, scenario)):
                def ratio(frame):
                    area = frame["indicator:5"] + frame["indicator:6"]
                    return frame["indicator:3"] / area.where(area > 0)
                loss = (ratio(baseline) - ratio(scenario)).clip(0, 1)
            if loss is not None:
                group["layer_id"] = add_layer("land_take_ratio", group["name"], "б.р.", (loss * 0, loss), (0, 1))
            for part in group["components"]:
                if part["id"] == "nature:lost" and "land_take" in baseline and "land_take" in scenario:
                    part["layer_id"] = add_layer("land_take", part["name"], "м²",
                                                 (baseline["land_take"], scenario["land_take"]))
                else:
                    part["layer_id"] = by_indicator.get(part["id"], {}).get("layer_id")
        elif group["id"] == "environment" and "land_take" in baseline:
            for row in group["components"]:
                if row["id"] == "land_take":
                    row["layer_id"] = add_layer("land_take", "Площадь новой утраты", "м²",
                                                (baseline["land_take"], scenario["land_take"]))
                    group["layer_id"] = row["layer_id"]
        elif group["id"] == "goals":
            for row in group["components"]:
                metric = row.get("indicator")
                row["layer_id"] = by_indicator.get(metric, {}).get("layer_id")
            group["layer_id"] = next((row["layer_id"] for row in group["components"] if row.get("layer_id")), None)
    return indicators, layers, block_layers


def _scope_city_passport(passport, blocks, contour):
    """Select the local part of validated city rules and block activity data."""
    selected = set(contour)
    rules = []
    for rule in passport.get("rules", []):
        if rule.get("block_ids") is None:
            rules.append(rule)
        else:
            local = [key for key in rule["block_ids"] if str(key) in selected]
            if local:
                rules.append({**rule, "block_ids": local})
    if "rules" in passport:
        passport = {**passport, "rules": rules}
    baseline = passport.get("baseline_assessment", {})
    if not isinstance(baseline, dict) or not isinstance(baseline.get("activities", {}), dict):
        raise ValueError("Исходные оценки и activities должны быть объектами JSON.")
    if "activities" in baseline:
        activities = {}
        for kind, data in baseline["activities"].items():
            rows = data.get("blocks") if isinstance(data, dict) else None
            if not isinstance(rows, dict) or not rows.keys() <= set(blocks):
                raise ValueError(f"{kind}: неверный состав кварталов.")
            activities[kind] = {**data, "blocks": {k: v for k, v in rows.items() if k in selected}}
        passport = {**passport, "baseline_assessment": {**baseline, "activities": activities}}
    return passport


@lru_cache(maxsize=1)
def _project_runtime():
    # При обновлении Python-файлов в контейнере версии установленных пакетов не меняются.
    roots = (Path(__file__).parent, Path(vustbench_core.__file__).parent)
    return {"code": fingerprint([path for root in roots for path in sorted(root.rglob("*.py"))]),
            "packages": {k: version(k) for k in ("numpy", "pandas", "pyarrow", "pyproj", "scipy")}}


def _city_project_inputs(base, test_profile):
    settings = base.settings
    inputs = base.inputs()
    files = {name: settings.configuration(name) for name in
             ("indicators.json", "scenario_risk.json", "social_support.json", "land_value.json")}
    if test_profile:
        files["park_preservation.json"] = settings.configuration("park_preservation.json")
    prepared = inputs.get("land:prepared")
    if prepared:
        folder = settings.artifacts_dir / "land" / prepared
        files["land:blocks"] = folder / "blocks.parquet"
        files["land:summary"] = folder / "summary.json"
        network = _json(files["land:summary"]).get("network", {}).get("version")
        if network and HASH_ID.fullmatch(network):
            folder = settings.artifacts_dir / "intermodal" / network
            files["intermodal:blocks"] = folder / "blocks.parquet"
            files["intermodal:times"] = folder / "time_min.npy"
    inputs.update({f"project:{key}": _file_digest(_file_signature(path))
                   for key, path in files.items() if path.is_file()})
    inputs["project:runtime"] = _hash([_project_runtime(), VERSIONS, NETWORK_VERSION, SCENARIO_INPUT_VERSION])
    if "land:config" in inputs:
        inputs["project:pilot"] = _hash(spb_pilot.snapshot(settings, prepared))
    return inputs


def _complete(folder):
    try:
        manifest = _json(folder / "manifest.json")
        return ({"blocks.parquet", "assessment.parquet", "block-inputs.parquet", "result.json"} <= manifest.keys()
                and all(_file_digest(_file_signature(folder / name)) == digest for name, digest in manifest.items()))
    except (OSError, ValueError, AttributeError):
        return False


class ScenarioStore:
    def __init__(self, settings: Settings, workspaces: Workspaces):
        self.settings = settings
        self.workspaces = workspaces
        self.root = settings.artifacts_dir / "scenarios"
        self.lock = RLock()

    def baseline(self, identifier):
        if identifier in {"demo", "city"}:
            return Baseline(identifier, self.settings)
        try:
            state = self.workspaces.read(identifier)
        except ValueError as error:
            raise FileNotFoundError(identifier) from error
        if state.get("status") != "completed" or state.get("kind") != "territory":
            raise FileNotFoundError(identifier)
        return Baseline(identifier, self.workspaces.sources(identifier), state.get("name"))

    def baselines(self):
        items = []
        ids = ["city", "demo", *(path.parent.name for path in sorted(self.workspaces.base.glob("*/workspace.json")))]
        for identifier in ids:
            try:
                base = self.baseline(identifier)
                if not base.synthetic and not (base.settings.data_dir / "buildings.geojson").is_file():
                    continue
                bounds = list(base.blocks().total_bounds)
            except (FileNotFoundError, ValueError):
                continue
            items.append({"id": identifier, "name": (scenario_demo.NAME if base.synthetic else base.name or "Санкт-Петербург"),
                          "is_synthetic": base.synthetic, "bounds": bounds,
                          **({"example_block_ids": [base.demo()[1]["contour_block_ids"][0]]} if base.synthetic else {})})
        return {"items": items}

    def block_view(self, identifier, bbox, zoom):
        base = self.baseline(identifier)
        return DatasetStore(self.settings, RunStore(self.settings.artifacts_dir)).frame_collection(base.blocks(), "blocks", bbox, zoom)

    def read_assignment(self, identifier):
        return _json(self.root / "assignments" / _identifier(identifier) / "passport.json")

    def profile_definition(self):
        return _json(self.settings.configuration("scenario_risk.json"))

    def create_assignment(self, baseline_id, block_ids, generation=False, test_profile=None, management_version=None,
                          solution_task=None):
        base = self.baseline(baseline_id)
        if solution_task:
            if generation or test_profile or management_version:
                raise ValueError("Задание проверки слоёв несовместимо с расчётом критериев.")
            selected = _block_selection(base.blocks(), sorted(block_ids)).to_crs(4326)
            task, models = solution.load_task(base.settings, solution_task, list(selected.index))
            inputs = {"baseline_id": baseline_id, "block_ids": list(selected.index),
                      "blocks": _geojson(selected), "contour": mapping(union_all(selected.geometry)),
                      "is_synthetic": base.synthetic, "solution_task": task}
            return self._save_assignment(inputs, models)
        if generation:
            management_version = management_version or self.profile_definition()["block_evaluation"]["version"]
        if not generation or baseline_id != "city":
            return self._prepare_assignment(base, base.inputs(), block_ids, generation, test_profile, management_version)
        signatures = _city_project_inputs(base, test_profile)
        block_ids = sorted(block_ids)
        key = _hash([baseline_id, block_ids, test_profile, management_version, signatures])
        index = self.root / "assignment-index" / f"{key}.json"
        with self.lock:
            try:
                identifier = _json(index)["id"]
                cached = self.read_assignment(identifier)
                if (cached["id"] == cached["version"] == identifier and cached["baseline_id"] == baseline_id
                        and cached["input_hashes"] == signatures and cached["block_ids"] == block_ids
                        and cached["passport"].get("test_profile") == test_profile and cached.get("generation")
                        and (management_version is None or cached["management_version"] == management_version)
                        and (self.root / "assignments" / identifier / "models.json").is_file()):
                    return cached
            except (FileNotFoundError, KeyError, TypeError, ValueError):
                pass
            assignment = self._prepare_assignment(base, signatures, block_ids, generation, test_profile, management_version)
            if _city_project_inputs(base, test_profile) != signatures:
                raise ValueError("Исходные данные изменились при подготовке задания. Сформируйте новый паспорт.")
            index.parent.mkdir(parents=True, exist_ok=True)
            _save(index, {"id": assignment["id"]})
            return assignment

    def _prepare_assignment(self, base, signatures, block_ids, generation, test_profile, management_version):
        baseline_id = base.identifier
        blocks = base.blocks()
        selected = _block_selection(blocks, sorted(block_ids))
        default_support = _json(self.settings.configuration("social_support.json"))
        passport, support, norms = base.profile_inputs(default_support)
        profile = self.profile_definition()
        if baseline_id == "city" and "land:config" in signatures:
            profile = spb_profile(profile)
        if test_profile:
            if not generation or baseline_id != "city" or profile["version"] != SPB_VERSION:
                raise ValueError("Тест сохранения парков доступен для генерации зданий в модели Петербурга.")
            rule = _json(self.settings.configuration("park_preservation.json"))
            if test_profile != rule["version"]:
                raise ValueError("Неизвестная версия тестового задания.")
            passport = {**passport, "test_profile": test_profile, "is_synthetic": True,
                        "rules": [*passport.get("rules", []), {**rule, "block_ids": sorted(block_ids)}]}
        profile.pop("project_evaluation", None)
        method = profile.pop("block_evaluation")
        modular = generation and method.get("version") == "project-3"
        if management_version and not generation:
            raise ValueError("Версия оценки застройки требует задания на генерацию.")
        if generation:
            if management_version and management_version != method["version"]:
                raise ValueError("Неизвестная версия оценки застройки.")
            validate_building_profile(method or {})
            profile = {**profile, "disabled": ["goals"], "generation": True, "building": method,
                       "source": method["source"], "groups": {**profile["groups"], "investment": profile["spb_investment"]}}
            passport = {**passport, "generation": True}
            passport.pop("goals", None)
            if not base.synthetic:
                modes = dict(passport.get("transport", {}))
                if not modular:
                    modes.setdefault("walk", {"target_types": method["walk_targets"], "source": method["walk_source"]})
                    walk = modes["walk"]
                    limits = {k: norms.get(k, {}).get("accessibility") for k in walk.get("target_types", [])}
                    if "threshold_minutes" not in walk and "thresholds" not in walk:
                        modes["walk"] = dict(walk, thresholds=limits, threshold_source=method["walk_source"])
                passport["transport"] = modes
                if profile["version"] == SPB_VERSION and baseline_id == "city":
                    model = spb_pilot.snapshot(base.settings, signatures.get("land:prepared"))
                    if model:
                        spb_pilot.configure(passport, norms, model, selected)
                from .block_provision import BlockProvision
                BlockProvision.for_settings(base.settings).configure(passport, norms)
            else:
                passport.update(provision_method=method.get("provision_method", PROVISION_METHOD), provision_types=sorted(norms))
            if "support_limits" in support:
                passport.setdefault("support_limits", support["support_limits"])
        if modular:
            passport.pop("transport", None)
            passport["impact_method"] = "all-blocks-1"
        ids = passport.get("contour_block_ids")
        if ids is None and generation:
            ids = list(selected.index)
            passport.setdefault("impact_method", "changed-blocks-1")
        if ids is None:
            rows = blocks.sindex.query(union_all(selected.geometry), predicate="intersects")
            ids = sorted(blocks.iloc[rows].index)
        if (not isinstance(ids, list) or any(not isinstance(identifier, str) for identifier in ids)
                or not set(selected.index) <= set(ids) or len(set(ids)) != len(ids)):
            raise ValueError("Контур оценки должен включать все выданные кварталы и уникальные ID.")
        contour = _block_selection(blocks, ids)
        if generation and not base.synthetic:
            validate_assignment(profile, passport, blocks.index, support)
            scoped = _scope_city_passport(passport, blocks.index, contour.index)
            if modular and "baseline_assessment" in passport:
                scoped["baseline_assessment"] = passport["baseline_assessment"]
            passport = scoped
        else:
            validate_assignment(profile, passport, contour.index, support)
        kinds = passport["service_types"]
        if not isinstance(kinds, list) or any(not isinstance(kind, str) or kind not in norms for kind in kinds):
            raise ValueError("Паспорт: service_types должен содержать известные типы из каталога.")
        baseline_version = _hash(signatures)
        inputs = {
            "schema_version": SCENARIO_INPUT_VERSION, "baseline_id": baseline_id, "baseline_version": baseline_version,
            "is_synthetic": base.synthetic or passport.get("is_synthetic") is True, "blocks": _geojson(selected),
            "quarter_geometry_source": "data/blocks.geojson", "contour": mapping(union_all(contour.geometry)),
            "block_ids": list(selected.index), "contour_block_ids": list(contour.index),
            "method_version": profile["version"], "support_version": support["model_version"],
            "network_version": NETWORK_VERSION, "passport": passport, "input_hashes": signatures,
        }
        if generation:
            source = base.settings.data_dir
            zones, rules = None, {}
            if base.synthetic:
                zones, rules = scenario_demo.generation_zones(selected, base.demo()[-1])
            elif (source / "functional_zones.geojson").exists() and (source / "land_use_rules.json").exists():
                zones = read_geometry(source / "functional_zones.geojson", "zone").to_crs(4326)
                rules = _json(source / "land_use_rules.json")
            inputs["management_version"] = method["version"]
            inputs["building_evaluation"] = method
            inputs["graphs"] = {m: signatures.get(f"graph:{m}", signatures.get("synthetic"))
                                for m in method["modes"]}
            if "spb_pilot" in passport:
                inputs["graphs"]["car"] = passport["spb_pilot"]["car_sha256"]
            inputs["generation"] = generation_rules(selected, zones, rules, norms)
        definition_store = IndicatorStore(self.settings, None, None)
        definitions = definition_store.definitions()
        if profile["version"] == SPB_VERSION or generation:
            definitions.extend(definition_store.block_definitions())
        models = {"risk": profile, "support": support, "norms": norms, "indicators": definitions}
        if profile.get("lineage"):
            catalog = _json(self.settings.configuration("indicators.json"))
            models["calculations"] = catalog["calculations"]
            if modular:
                links = block_catalog(support, passport["social_groups"], kinds, catalog)
                active_nodes = {r["id"] for r in links["inputs"]}
                for item in links["inputs"]:
                    for dependency in item["dependencies"]:
                        active_nodes.update(dependency["path"])
                models["support"] = dict(support, roots=passport["social_groups"],
                                         nodes=[n for n in support["nodes"] if n["id"] in active_nodes])
                models["comparison"] = links
                inputs["indicator_catalog"] = list(links["criteria"]["social_damage"])
                if any(module["id"] == "investment" for module in method["modules"]):
                    links["criteria"]["investment"] = ["land_value", "land_change_pct"]
                    links["active"] = len(links["criteria"])
                    inputs["indicator_catalog"].extend(links["criteria"]["investment"])
                active = {r["service"] for r in links["inputs"]}
                passport["service_types"] = sorted(active.intersection(kinds))
                models["risk"]["lineage"]["version"] = "block-links-2"
            elif generation:
                models["comparison"] = project_catalog(catalog, support, passport["provision_types"],
                                                       passport["social_groups"], method)
                inputs["indicator_catalog"] = models["comparison"]["catalog"]
                models["risk"]["lineage"]["version"] = "project-links-1"
            validate_links(passport, definitions, models["calculations"])
            inputs["links_version"] = profile["lineage"]["version"]
        return self._save_assignment(inputs, models, refresh=generation and baseline_id == "city")

    def _save_assignment(self, inputs, models, refresh=False):
        revision = _hash({"assignment": inputs, "models": models})
        folder = self.root / "assignments" / revision
        assignment = {**inputs, "id": revision, "version": revision}
        with self.lock:
            folder.mkdir(parents=True, exist_ok=True)
            if refresh or not (folder / "passport.json").is_file():
                _save(folder / "models.json", models)
                _save(folder / "passport.json", assignment)
        return assignment

    def result_file(self, identifier):
        path = self.root / "runs" / _identifier(identifier) / "result.json"
        if not path.is_file():
            raise FileNotFoundError(identifier)
        with path.open("rb") as stream:
            modular = b'"block-assessment-1"' in stream.read(100)
        if (modular or (path.parent / "manifest.json").exists()) and not _complete(path.parent):
            raise ValueError("Повреждены данные расчёта кварталов.")
        return path

    def calculate(self, assignment_id, assignment_version, name, uploaded, keep_services=False, *,
                  experiment_stage=None, on_indicator=None):
        assignment = self.read_assignment(assignment_id)
        if assignment["version"] != assignment_version:
            raise ValueError("Версия задания не совпадает с версией паспорта.")
        if "solution_task" in assignment:
            if keep_services:
                raise ValueError("Задание требует отдельный слой сервисов.")
            models = _json(self.root / "assignments" / assignment_id / "models.json")
            return solution.evaluate(self.root, assignment, models, name, uploaded, _strict_json, _hash)
        modular = assignment.get("management_version") == "project-3"
        constraints = assignment.get("generation")
        if constraints and assignment.get("building_evaluation") != self.profile_definition()["block_evaluation"]:
            raise ValueError("Устаревшая методика. Сформируйте новый паспорт.")
        if constraints:
            invalid = set(uploaded) - {"buildings", "services", "assessment"}
            if invalid or "buildings" not in uploaded:
                raise ValueError("Нужен GeoJSON зданий. Зоны и дороги фиксированы. Недопустимые поля: "
                                 + ", ".join(sorted(invalid)))
        if keep_services and (not constraints or "services" in uploaded):
            raise ValueError("Сохранение сервисов несовместимо с загрузкой слоя или версией задания.")
        base = self.baseline(assignment["baseline_id"])
        pilot = assignment["passport"].get("spb_pilot")

        def unchanged():
            if constraints and base.identifier == "city":
                current = _city_project_inputs(base, assignment["passport"].get("test_profile"))
                return _hash(current) == assignment["baseline_version"]
            current = base.inputs()
            return (_hash(current) == assignment["baseline_version"] and
                    (not pilot or pilot == spb_pilot.snapshot(base.settings, current.get("land:prepared"))))

        if not unchanged():
            raise ValueError("Исходные данные задания изменились. Сформируйте новый паспорт.")
        name = (name or "").strip() or "Сценарий"
        input_hashes = {role: hashlib.sha256(raw).hexdigest() for role, raw in uploaded.items()}
        computation = {"assignment": assignment_version, "inputs": input_hashes,
                       "provision_method": assignment["passport"].get("provision_method", PROVISION_METHOD),
                       "network": NETWORK_VERSION, "schema": SCENARIO_INPUT_VERSION, "versions": VERSIONS,
                       "support_summary": SUPPORT_SUMMARY_VERSION,
                       "calculation_revision": assignment.get("management_version", "indicator-scenario-2"),
                       "keep_services": keep_services}
        if assignment["passport"].get("impact_method"):
            computation["impact_revision"] = "all-blocks-1" if modular else "changed-blocks-2"
        scenario_version = _hash(computation)
        run_id = _hash({"scenario_version": scenario_version, "name": name})
        target = self.root / "runs" / run_id
        with self.lock:
            if (target / "result.json").is_file():
                try:
                    saved = _json(target / "result.json")
                except ValueError:
                    saved = None
                if (isinstance(saved, dict) and saved.get("id") == run_id and saved.get("name") == name
                        and saved.get("scenario_version") == scenario_version and saved.get("input_hashes") == input_hashes
                        and saved.get("assignment_id") == assignment_id and saved.get("assignment_version") == assignment_version
                        and (not modular or _complete(target))
                        and all((target / f"{state}-buildings.parquet").is_file() for state in saved.get("building_states", []))
                        and ("block_model" not in saved or (target / "block-inputs.parquet").is_file())):
                    return saved
            parts = {}
            for role, raw in uploaded.items():
                try:
                    data = _strict_json(raw)
                    for key in ("assignment_id", "assignment_version", "baseline_version"):
                        expected = assignment["id" if key == "assignment_id" else "version" if key == "assignment_version" else key]
                        if key in data and data[key] != expected:
                            raise ValueError(f"{key} не совпадает с паспортом.")
                except (ValueError, UnicodeError) as error:
                    raise ValueError(f"Файл «{role}»: {error}") from error
                parts[role] = data
            if not set(parts) & {"buildings", "aggregates", "zones"}:
                raise ValueError("Приложите застройку, квартальные агрегаты или функциональные зоны.")
            if constraints:
                selected = _block_selection(base.blocks(), assignment["block_ids"])
                if parts["buildings"].get("test_profile") != assignment["passport"].get("test_profile"):
                    raise ValueError("Тестовый профиль GeoJSON не совпадает с заданием.")
                ids = parts["buildings"].get("block_ids")
                if ids is not None and (not isinstance(ids, list) or not all(isinstance(v, str) for v in ids)
                                        or sorted(ids) != sorted(assignment["block_ids"])):
                    raise ValueError("Кварталы в GeoJSON не совпадают с выбранными кварталами.")
                check_buildings(parts["buildings"], selected)
                embedded = building_services(parts["buildings"])
                if embedded is not None:
                    if "services" in parts:
                        embedded["features"].extend(collection(parts["services"], "Сервисы"))
                    if keep_services:
                        raise ValueError("Сервисы уже заданы в зданиях. Выберите один способ передачи сервисов.")
                    parts["services"] = embedded
                if "services" in parts and experiment_stage is None:
                    check_placement(parts["services"], constraints)
                if keep_services:
                    parts["keep_services"] = True
            models = _json(self.root / "assignments" / assignment_id / "models.json")
            if models["risk"].get("lineage"):
                assessments = (assignment["passport"].get("baseline_assessment", {}), parts.get("assessment", {}))
                for assessment in assessments:
                    if not isinstance(assessment, dict) or not isinstance(assessment.get("indicators", {}), dict):
                        raise ValueError("Оценочные входы и indicators должны быть объектами JSON.")
                    external = assessment.get("indicators", {})
                    resolved = {}
                    for ref, row in external.items():
                        key = resolve_reference(ref, models["indicators"])
                        if key in resolved or key not in models["calculations"]:
                            raise ValueError(f"Повтор или неизвестный ID {ref}.")
                        if not isinstance(row, dict) or row.get("unit") != models["calculations"][key]["unit"]:
                            raise ValueError(f"Некорректная единица {ref}.")
                        resolved[key] = row
                    if external:
                        assessment["indicators"] = resolved
            source_city = base.city()
            city = replace(source_city, blocks=base.blocks())
            selected = _block_selection(city.blocks, assignment["block_ids"])
            contour = _block_selection(city.blocks, assignment["contour_block_ids"])
            specs = assignment["passport"]
            roles = {
                role: ("missing" if role not in parts else "empty"
                       if parts[role].get("features") == [] else "provided") for role in ROLES
            }
            if constraints:
                roles.update(zones="inherited", roads="inherited")
                if keep_services:
                    roles["services"] = "inherited"
            requested = set(specs.get("service_types", []))
            if "goals" not in models["risk"].get("disabled", []):
                requested.update(goal["indicator"].split(":", 1)[1] for goal in specs.get("goals", [])
                                 if goal["indicator"].startswith("provision:"))
            requested.update(kind for mode in specs.get("transport", {}).values() for kind in mode.get("target_types", []))
            is_synthetic = assignment["is_synthetic"] or any(parts[role].get("is_synthetic") is True for role in uploaded)

            zoning = None
            source = base.settings.data_dir
            has_zoning = not base.synthetic and all((source / f).is_file() for f in
                                                    ("land_use_rules.json", "functional_zones.geojson"))
            if "zones" in parts and not has_zoning:
                raise ValueError("Для замены зон нужны исходные зоны и справочник кодов.")
            if base.synthetic and constraints:
                zones, rules = scenario_demo.generation_zones(selected, base.demo()[-1])
                zoning = zones, zones, rules
            if has_zoning:
                rules = _json(source / "land_use_rules.json")
                existing = read_geometry(source / "functional_zones.geojson", "zone")
                revised = replace_zones(existing, selected, parts.get("zones"), rules)
                waste = source / "services/landfill.geojson"
                zoning = existing, revised, rules, read_geometry(waste, "waste") if waste.is_file() else None

            block_inputs = {}

            root = spb_pilot.folder(base.settings)
            pilot_land = gpd.read_parquet(root / "land.parquet") if pilot else None

            def land_evaluator(buildings, aggregates, walk):
                return land.project_land(base, selected, buildings, aggregates, walk,
                                         scenario_version if "roads" in parts else None,
                                         **({"pilot_land": pilot_land} if pilot else {}),
                                         **({"block_inputs": block_inputs} if constraints and not modular else {}),
                                         **({"zones": zoning[1]} if zoning else {}))

            with_land = assignment["method_version"] == SPB_VERSION
            bp = None
            if base.synthetic:
                services, errors = base.demo()[4], {}
            elif constraints:
                from .block_provision import BlockProvision
                bp = BlockProvision.for_settings(base.settings)
                if bp.version != specs.get("provision_version"):
                    raise ValueError("Изменились входы обеспеченности. Сформируйте новый паспорт.")
                services, errors = bp.layers.copy(), bp.errors.copy()
            else:
                services, errors = load_baseline_services(base.settings, models["norms"], requested)
            graphs = base.graphs()
            if pilot:
                graphs["car"] = _graph_snapshot(_file_signature(spb_pilot.drive_path(base.settings)))
            if modular:
                services = {k: v for k, v in services.items()
                            if k in requested or (specs.get("test_profile") == "park-preservation-1"
                                                 and k == models["risk"]["partial_checks"]["parks"])}
            if not modular and models["risk"].get("building") and not base.synthetic:
                # Transit access needs locations, even for stops without an inventory of seats.
                for kind in models["risk"]["building"]["walk_targets"]:
                    path = source / "services" / f"{kind}.geojson"
                    if path.is_file() and services.get(kind) is None:
                        services[kind] = read_geometry(path, kind)
            # The preservation test changes the rule, not the original city service inventory.
            reuse_city = base.identifier == "city" and (not assignment["is_synthetic"] or specs.get("test_profile"))
            cached = bp.building_counts if bp else (cached_provision(base.settings) if reuse_city and not constraints else None)
            evaluation = calculate_scenario(
                city, selected, contour, specs, models["risk"], models["support"], models["norms"],
                services, graphs, parts, models["indicators"], pilot_land=pilot_land,
                on_criteria=(lambda: experiment_stage("criteria")) if experiment_stage else None,
                on_indicator=on_indicator,
                cached_totals=cached, service_errors=errors, zoning=zoning,
                baseline_calculator=bp.project_calculator(assignment["block_ids"], {}, False)
                if bp and modular else None,
                project_calculator=bp.project_calculator(
                    assignment["block_ids"], input_hashes, keep_services, specs.get("building_recovery")
                ) if bp else None,
                connectivity_evaluator=partial(scenario_connectivity, base.settings, city.blocks)
                if with_land and not modular and models["risk"].get("building") else None,
                is_synthetic=is_synthetic, land_evaluator=land_evaluator if with_land else None,
            )
            if evaluation.get("project_ids"):
                contour = _block_selection(city.blocks, evaluation["impact_ids"])
            if modular:
                indicators, layers, block_layers = [], [], {}
            else:
                indicators, layers, block_layers = _statistics(evaluation, contour, models["indicators"], models["risk"])
            if with_land and not modular:
                land.append_land_layers(land.configuration(self.settings), evaluation, indicators, layers, block_layers)
            project = evaluation["project_buildings"]
            output = {
                "schema_version": SCENARIO_INPUT_VERSION, "id": run_id, "name": name, "is_synthetic": is_synthetic,
                "assignment_id": assignment_id, "assignment_version": assignment_version,
                "baseline_id": base.identifier, "baseline_version": assignment["baseline_version"],
                "scenario_version": scenario_version, "method_version": assignment["method_version"],
                "support_version": assignment["support_version"], "network_version": NETWORK_VERSION, "versions": VERSIONS,
                "input_hashes": input_hashes, "baseline_input_hashes": assignment["input_hashes"],
                "passport": assignment, "layers": layers, "block_layers": block_layers, "blocks": _geojson(contour),
                "city": {**city.metadata, "bounds": list(contour.total_bounds)},
                "indicators": indicators, "layer_status": roles,
                "service_reasons": dict(zip(("baseline", "scenario"), evaluation["service_reasons"])),
                "building_field_sources": (project["field_sources"].to_dict() if project is not None and "field_sources" in project else {}),
                "service_norms": {
                    kind: {"demand_per_1000": norm.get("demand"), "threshold_minutes": norm.get("accessibility"),
                           "source": norm.get("source") or "data/bn_service_types.json"}
                    for kind, norm in models["norms"].items() if kind in requested
                },
            }
            if modular:
                source_blocks = source_city.blocks[["id", "geometry"]].copy()
                source_blocks.loc[city.blocks.index, "geometry"] = city.blocks.geometry
                block_assessment.describe(output, evaluation, models, source_blocks)
            else:
                output.update(criteria=evaluation["criteria"], routing_mode=evaluation["routing_mode"],
                              transport=evaluation["transport"], retained_service_counts=evaluation["external_service_counts"],
                              estimated_service_capacity=evaluation["estimated_service_capacity"],
                              service_totals=dict(zip(("baseline", "scenario"), evaluation["service_totals"])),
                              block_support=dict(zip(("baseline", "scenario"), evaluation["support_blocks"])))
            damage_layer = evaluation.get("damage_layer")
            if damage_layer is not None:
                rows = {str(key): dict(_comparison(0., float(value)), estimated=_estimated(True, True))
                        for key, value in damage_layer.reindex(
                            damage_layer.index.union(selected.index), fill_value=0.).items()
                        if value > 0 or key in selected.index}
                upper = max(row["scenario"] for row in rows.values()) or 1.
                layers.append(dict(id="expected_damage", name="Прирост нагрузки на парки", unit="м²",
                                   range=[0, upper], delta_range=[-upper, upper], precision=2))
                block_layers["expected_damage"] = rows
                output["damage_blocks"] = _geojson(city.blocks.loc[list(rows), ["id", "geometry"]])
                damage = next(group for group in output["criteria"] if group["id"] == "damage")
                damage["layer_id"] = "expected_damage"
            if with_land and not modular:
                values = evaluation["capitalization"]
                output["capitalization"] = values
                output["land_blocks"] = _geojson(city.blocks.loc[values["zone_ids"], ["id", "geometry"]])
            if evaluation.get("project_ids"):
                output["impact_block_ids"] = evaluation["impact_ids"]
                if with_land:
                    # Use one set of changed plots for all three representations of price.
                    changed = set(selected.index)
                    for key, row in block_layers.get("land_value", {}).items():
                        if row["delta"] is not None and not isclose(
                                row["baseline"], row["scenario"], rel_tol=1e-12, abs_tol=1e-9):
                            changed.add(key)
                    for metric in land.LAND_LAYERS:
                        if metric in block_layers:
                            block_layers[metric] = {key: row for key, row in block_layers[metric].items()
                                                    if key in changed}
                for layer in layers:
                    rows = block_layers[layer["id"]]
                    if rows:
                        layer["bounds"] = list(city.blocks.loc[list(rows)].total_bounds)
            if constraints:
                output["building_layers"] = {
                    "bounds": list(selected.total_bounds),
                    "baseline": _building_layer(evaluation["baseline_buildings"]),
                    "scenario": _building_layer(project),
                }
                supplied = evaluation["project_services"]
                if supplied is not None:
                    service_layer = _geojson(supplied)
                    for feature in service_layer["features"]:
                        props = feature["properties"]
                        props["name"] = models["norms"][props["service_type"]].get("name_ru") or props["service_type"]
                    output["building_layers"]["services"] = service_layer
            if constraints and not modular:
                from vustbench_core.social import compare_profiles
                output["management_efficiency"] = evaluation["management_efficiency"]
                output["typology"] = compare_profiles(
                    *(record.support for record in evaluation["records"]), evaluation["impact_ids"])
                output["estimated_service_area"] = evaluation["estimated_service_area"]
            if not modular and models["risk"].get("lineage"):
                output["lineage"] = annotate(output, models)
            if not unchanged():
                raise ValueError("Исходные данные изменились во время расчёта. Сформируйте новый паспорт.")
            target.mkdir(parents=True, exist_ok=True)
            output["building_states"] = list(evaluation["building_provision"])
            for state, frame in evaluation["building_provision"].items():
                frame.to_parquet(target / f"{state}-buildings.parquet", index=False)
            if constraints and (block_inputs or evaluation["block_inputs"]):
                frames = []
                states = ("baseline", "scenario")
                for state in states:
                    fields = block_inputs.get(state, pd.DataFrame(index=source_blocks.index if modular else city.blocks.index))
                    if modular and evaluation.get("capitalization"):
                        fields["land_value"] = evaluation["comparison"][state + ".land_value"]
                    service_data = evaluation["block_inputs"].get(state)
                    if service_data is not None and not service_data.empty:
                        service_data.columns = [f"{kind}.{key}" for kind, key in service_data.columns]
                        fields = fields.join(service_data, validate="one_to_one")
                    frames.append(fields.assign(state=state).rename_axis("block_id").reset_index())
                block_model = pd.concat(frames, ignore_index=True)
                block_model["selectable"] = block_model.block_id.isin(city.blocks.index)
                block_model.to_parquet(target / "block-inputs.parquet", index=False)
                output["block_model"] = {"blocks": int(block_model.block_id.nunique()),
                                         "selectable_blocks": len(city.blocks), "states": list(states),
                                         "url": f"/api/scenarios/{run_id}/block-inputs"}
            _save(target / "inputs.json", parts)
            if modular:
                block_assessment.save_tables(target, evaluation, source_blocks)
            _save(target / "result.json", output)
            if modular:
                names = ["blocks.parquet", "assessment.parquet", "block-inputs.parquet", "result.json"]
                names.extend(f"{side}-buildings.parquet" for side in output["building_states"])
                _save(target / "manifest.json", {n: _file_digest(_file_signature(target / n)) for n in names})
            return output

    def building_layer(self, identifier, metric, state, bbox, zoom):
        path = self.result_file(identifier)
        result = _json(path)
        layer = next((row for row in result["layers"] if row["id"] == metric), {})
        if metric == "footprints" and state == "scenario" and state in result.get("building_states", []):
            # Проектные здания уже есть в GeoJSON проекта. Соседи берутся из того же запуска.
            frame = gpd.read_parquet(path.with_name("scenario-buildings.parquet"),
                                     columns=["id", "block_id", "geometry"],
                                     filters=[("block_id", "not in", result["passport"]["block_ids"])])
            return DatasetStore(self.settings, RunStore(self.settings.artifacts_dir)).frame_collection(
                frame, "buildings", bbox, zoom, extra_fields=["block_id"])
        services = layer.get("building_services", {})

        def read(side):
            kinds = services.get(side)
            if not kinds:
                raise FileNotFoundError(metric)
            columns = ["id", "population", "block_id", "geometry"]
            columns.extend(f"{k}.{field}" for k in kinds for field in ("demand", "supplied"))
            frame = gpd.read_parquet(path.with_name(f"{side}-buildings.parquet"), columns=columns)
            if "block_ids" not in result:
                frame = frame.loc[frame.block_id.isin(result["block_layers"][metric])]
            frame = frame.set_index("id", drop=False)
            counts = {k: pd.DataFrame({"demand": frame[f"{k}.demand"], "supplied": frame[f"{k}.supplied"]})
                      for k in kinds}
            frame["value"] = provision_values(counts)
            if len(kinds) == 1 and state != "delta":
                data = counts[kinds[0]]
                frame["demand"], frame["supplied_demands_within"] = data.demand, data.supplied
            return frame

        frame = read("baseline" if state == "baseline" else "scenario")
        if state == "delta":
            if not layer.get("building_delta"):
                raise FileNotFoundError(metric)
            previous = read("baseline").reindex(frame.index)
            comparable = previous.block_id.eq(frame.block_id)
            for k in services["scenario"]:
                comparable &= previous[f"{k}.demand"].gt(0).eq(frame[f"{k}.demand"].gt(0))
            frame["value"] = (frame.value - previous.value).where(comparable)
        response = DatasetStore(self.settings, RunStore(self.settings.artifacts_dir)).frame_collection(
            frame, "buildings", bbox, zoom, "value", extra_fields=["block_id"]
        )
        response["metadata"]["is_synthetic"] = result["is_synthetic"]
        return response

    def layer(self, identifier, metric, state, bbox, zoom, axis=None):
        result = _json(self.result_file(identifier))
        if "block_ids" in result:
            frame = block_assessment.layer(self.result_file(identifier), result, metric, state, axis)
            return DatasetStore(self.settings, RunStore(self.settings.artifacts_dir)).frame_collection(
                frame, "blocks", bbox, zoom, "value")
        if axis is not None:
            raise ValueError("В этом расчёте нет поквартальных профилей.")
        metrics = result["block_layers"]
        if metric not in metrics:
            raise FileNotFoundError(metric)
        rows = metrics[metric]
        if metric == "expected_damage" and "damage_blocks" in result:
            geometry = result["damage_blocks"]
        else:
            geometry = result["land_blocks"] if "land_blocks" in result and metric in land.LAND_LAYERS else result["blocks"]
        frame = gpd.GeoDataFrame.from_features(geometry, crs=4326)
        frame = frame.loc[frame.id.isin(rows)].copy()
        frame["value"] = frame["id"].map(lambda key: rows[key][state])
        frame["is_estimated"] = frame.value.notna() & frame.id.map(
            lambda key: rows[key].get("estimated", {}).get(state, False)
        )
        response = DatasetStore(self.settings, RunStore(self.settings.artifacts_dir)).frame_collection(
            frame, "blocks", bbox, zoom, "value", extra_fields=["is_estimated"]
        )
        response["metadata"]["is_synthetic"] = result["is_synthetic"]
        return response


class AssignmentRequest(BaseModel):
    solution_task: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    model_config = ConfigDict(extra="forbid")
    generation: bool = False
    management_version: Literal["project-3"] | None = None
    test_profile: Literal["park-preservation-1"] | None = None
    baseline_id: str = Field(min_length=1, max_length=64)
    block_ids: list[Annotated[str, Field(min_length=1, max_length=128)]] = Field(min_length=1)


def attach_scenario_routes(app: FastAPI, settings: Settings, workspaces: Workspaces, parse_bbox):
    store = ScenarioStore(settings, workspaces)
    app.state.scenarios = store

    def resolve(operation, *args):
        try:
            return operation(*args)
        except FileNotFoundError as error:
            raise HTTPException(404, "Задание, исходная территория или слой не найдены.") from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/risk-profile", tags=["scenarios"])
    def risk_profile():
        profile = resolve(store.profile_definition)
        if land.applies_to_city(settings):
            profile = spb_profile(profile)
        criteria = [{
            "id": identifier, "name": group["name"], "unit": profile["unit"], "scale": profile["scale"],
            "value": None, "status": "disabled" if identifier in profile.get("disabled", []) else "missing", "components": [],
        } for identifier, group in profile["groups"].items()]
        return {"criteria": criteria, "method_version": profile["version"],
                "building_evaluation": profile.get("block_evaluation"),
                "management_efficiency": {k: profile.get("block_evaluation", {}).get(k)
                                          for k in ("name", "version")}}

    @app.get("/api/scenario-baselines", tags=["scenarios"])
    def baselines():
        return resolve(store.baselines)

    @app.get("/api/scenario-baselines/{identifier}/blocks", tags=["scenarios"])
    def blocks(identifier: str, bbox: str | None = None, zoom: Annotated[float, Query(ge=0, le=22)] = 12):
        return resolve(store.block_view, identifier, parse_bbox(bbox), zoom)

    @app.get("/api/scenario-baselines/demo/example/{role}", tags=["scenarios"])
    def example_file(role: Literal["buildings", "aggregates", "services", "roads", "assessment"]):
        return resolve(lambda: store.baseline("demo").demo()[-1][role])

    @app.post("/api/scenario-assignments", status_code=201, tags=["scenarios"])
    def create_assignment(body: AssignmentRequest):
        if len(set(body.block_ids)) != len(body.block_ids):
            raise HTTPException(422, "В задании повторяются ID кварталов.")
        return resolve(store.create_assignment, body.baseline_id, body.block_ids, body.generation,
                       body.test_profile, body.management_version, body.solution_task)

    @app.get("/api/scenario-assignments/{identifier}", tags=["scenarios"])
    def assignment(identifier: str, download: bool = False):
        item = resolve(store.read_assignment, identifier)
        if download:
            return FileResponse(store.root / "assignments" / identifier / "passport.json",
                                media_type="application/json", filename=f"vustbench-assignment-{identifier}.json")
        return item

    @app.post("/api/scenarios", status_code=201, tags=["scenarios"])
    async def create_scenario(request: Request):
        media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
        if media_type != "multipart/form-data":
            raise HTTPException(415, "Файлы сценария передаются через multipart/form-data.")
        try:
            length = int(request.headers.get("content-length", "0"))
        except ValueError as error:
            raise HTTPException(422, "Некорректный размер запроса.") from error
        if length > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Размер файлов превышает 512 МБ.")
        async with request.form(max_files=len(ROLES), max_fields=4, max_part_size=4096) as form:
            uploaded, fields, size = {}, {}, 0
            for key, value in form.multi_items():
                if key in ROLES and isinstance(value, UploadFile) and key not in uploaded:
                    size += value.size or 0
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(413, "Размер файлов превышает 512 МБ.")
                    uploaded[key] = await value.read()
                elif key in {"assignment_id", "assignment_version", "name", "keep_services"} and isinstance(value, str) and key not in fields:
                    fields[key] = value
                else:
                    raise HTTPException(422, f"Неверное или повторяющееся поле «{key}».")
            if not fields.get("assignment_id") or not fields.get("assignment_version") or len(fields.get("name", "")) > 100:
                raise HTTPException(422, "Нужны ID и версия задания. Название может содержать до 100 символов.")
        if fields.get("keep_services", "false") not in {"true", "false"}:
            raise HTTPException(422, "Некорректное значение keep_services.")
        return await run_in_threadpool(resolve, store.calculate, fields["assignment_id"], fields["assignment_version"],
                                       fields.get("name"), uploaded, fields.get("keep_services") == "true")

    @app.get("/api/scenarios/{identifier}", tags=["scenarios"])
    def result(identifier: str, download: bool = False):
        path = resolve(store.result_file, identifier)
        if download:
            if (path.parent / "manifest.json").exists():
                return StreamingResponse(block_assessment.export(path, _json(path)), media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="vustbench-{identifier}.json"'})
            return FileResponse(path, media_type="application/json", filename=f"vustbench-{identifier}.json")
        return FileResponse(path, media_type="application/json")

    @app.get("/api/scenarios/{identifier}/blocks/{block_id}", tags=["scenarios"])
    def block_detail(identifier: str, block_id: str, group: str | None = None):
        path = resolve(store.result_file, identifier)
        result = _json(path)
        if "block_ids" not in result:
            raise HTTPException(404, "Нет квартальных оценок.")
        return resolve(block_assessment.details, path, result, block_id, group)

    @app.get("/api/scenarios/{identifier}/block-inputs", tags=["scenarios"])
    def block_inputs(identifier: str):
        path = resolve(store.result_file, identifier).with_name("block-inputs.parquet")
        if not path.is_file():
            raise HTTPException(404, "В этом расчёте нет поквартальной модели.")
        return FileResponse(path, filename=f"block-inputs-{identifier}.parquet")

    @app.get("/api/scenarios/{identifier}/layers/blocks", tags=["scenarios"])
    def layer(identifier: str, metric: str, state: Literal["baseline", "scenario", "delta"] = "scenario",
              bbox: str | None = None, zoom: Annotated[float, Query(ge=0, le=22)] = 12,
              axis: Annotated[int | None, Query(ge=0, le=3)] = None):
        return resolve(store.layer, identifier, metric, state, parse_bbox(bbox), zoom, axis)


    @app.get("/api/scenarios/{identifier}/layers/buildings", tags=["scenarios"])
    def buildings(identifier: str, metric: str, state: Literal["baseline", "scenario", "delta"] = "scenario",
                  bbox: str | None = None, zoom: Annotated[float, Query(ge=0, le=22)] = 12):
        return resolve(store.building_layer, identifier, metric, state, parse_bbox(bbox), zoom)
