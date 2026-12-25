"""One embedded worker pool per application; SQLite is the durable queue."""
import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Annotated, Literal, Union
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from vustbench_core.solution_input import normalize, _TYPES, _USES
from .experiment_catalog import TITLES, read
from .solution import EDITABLE, evaluate
from . import block_assessment


def now():
    return datetime.now(timezone.utc).isoformat()


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1)
    task_ids: list[str] = Field(min_length=1)
    description: str | None = None
    metadata: dict = Field(default_factory=dict)


class Patch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = None
    task_ids: list[str] | None = None
    description: str | None = None
    metadata: dict | None = None


class Submission(BaseModel):
    model_config = ConfigDict(extra="forbid")
    solution: dict
    client_request_id: str | None = Field(default=None, min_length=1)


@lru_cache
def schema(profile):
    position = Annotated[list[float], Field(min_length=2, max_length=3)]
    line = Annotated[list[position], Field(min_length=2)]
    ring = Annotated[list[position], Field(min_length=4)]
    polygon = Annotated[list[ring], Field(min_length=1)]
    coordinates = {"Point": position, "LineString": line, "Polygon": polygon,
                   "MultiPolygon": Annotated[list[polygon], Field(min_length=1)],
                   "MultiLineString": Annotated[list[line], Field(min_length=1)]}
    fields = {}
    for layer in sorted(EDITABLE[profile]):
        props = {
            "buildings": {"is_living": (bool, ...), "number_of_floors": (float, Field(gt=0, multiple_of=.5))},
            "services": {"service_type": (str, ...)},
            "zones": {"land_use": (Literal[tuple(sorted(_USES))], ...)},
            "roads": {},
        }[layer]
        attributes = create_model(layer + "Attributes", __config__=ConfigDict(extra="allow"), **props)
        variants = tuple(create_model(layer + kind, type=(Literal[kind], ...),
                                      coordinates=(coordinates[kind], ...)) for kind in _TYPES[layer])
        geometry = Annotated[Union[variants], Field(discriminator="type")]
        feature = create_model(layer + "Feature", type=(Literal["Feature"], ...),
                               geometry=(geometry, ...), properties=(attributes, ...))
        collection = create_model(layer + "Collection", type=(Literal["FeatureCollection"], ...),
                                  features=(list[feature], ...))
        fields[layer] = (collection, ...)
    return create_model("Solution", __config__=ConfigDict(extra="forbid"), **fields)


def validate(task, solution, norms):
    errors = []
    try:
        schema(task["profile"]).model_validate(solution, strict=True)
    except ValidationError as exc:
        errors.extend(exc.errors(include_input=False))
    for layer, data in solution.items():
        if isinstance(data, dict) and "crs" in data:
            value = data["crs"]
            name = value.get("properties") if isinstance(value, dict) else None
            if not isinstance(name, dict) or name.get("name") not in (
                    "EPSG:4326", "urn:ogc:def:crs:OGC:1.3:CRS84", "urn:ogc:def:crs:EPSG::4326"):
                errors.append(dict(loc=[layer, "crs"], msg="Требуется WGS 84"))
    if not errors:
        try:
            normalize(solution, task["crs"], norms, task["parameters"].get("living_share"))
        except ValueError as exc:
            errors.extend(exc.args[0])
    if errors:
        details = []
        for problem in errors:
            path = problem["loc"]
            layer = path[0]
            ref = None
            if len(path) >= 3 and path[1] == "features" and isinstance(path[2], int):
                obj = solution[layer]["features"][path[2]]
                ref = str(obj.get("id", path[2]) if isinstance(obj, dict) else path[2])
            code = problem.get("type", "invalid_input")
            message = {"missing": "Обязательное поле отсутствует",
                       "extra_forbidden": "Слой не изменяется"}.get(code, problem["msg"])
            details.append(dict(code=code, layer=layer, object_id=ref, path=path, message=message))
        raise HTTPException(422, details)


def public(task):
    base = "/api/tasks/" + task["id"]
    return {**{k: v for k, v in task.items() if k != "inputs"},
            "inputs_url": base + "/inputs", "schema_url": base + "/solution-schema"}


class Experiments:
    def __init__(self, settings):
        self.settings = settings
        self.db = settings.artifacts_dir / "experiments.sqlite"
        self.path = settings.artifacts_dir / "experiment_catalog.json"
        self.catalog = {"cities": {}, "tasks": {}}

    @contextmanager
    def transaction(self):
        db = sqlite3.connect(self.db, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    def start(self):
        if self.path.exists():
            self.catalog = read(self.path)
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.assessments = ThreadPoolExecutor(max_workers=1)
        self.migrate()
        with self.transaction() as db:
            db.execute("""UPDATE jobs SET status='failed',stage=NULL,ended=?,error='Прервано перезапуском'
                          WHERE status IN ('queued','running')""", (now(),))

    def migrate(self):
        self.db.parent.mkdir(parents=True, exist_ok=True)
        with self.transaction() as db:
            db.execute("CREATE TABLE IF NOT EXISTS experiments(id TEXT PRIMARY KEY, doc TEXT, archived INTEGER DEFAULT 0)")
            db.execute("""CREATE TABLE IF NOT EXISTS jobs(
                id TEXT PRIMARY KEY, experiment TEXT, task TEXT, token TEXT, signature TEXT,
                status TEXT, stage TEXT, created TEXT, started TEXT, ended TEXT, error TEXT,
                solution TEXT, snapshot TEXT, result TEXT, violations INTEGER, UNIQUE(experiment,token))""")
            db.execute("CREATE INDEX IF NOT EXISTS history ON jobs(experiment,task)")
            if "revision" not in {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}:
                db.execute("ALTER TABLE jobs ADD COLUMN revision INTEGER NOT NULL DEFAULT 0")

    def run(self, identifier):
        def stage(name):
            with self.transaction() as db:
                db.execute("UPDATE jobs SET status='running',stage=?,started=coalesce(started,?) WHERE id=?",
                           (name, now(), identifier))
        try:
            stage("geometry")
            with self.transaction() as db:
                row = db.execute("SELECT solution,snapshot FROM jobs WHERE id=?", (identifier,)).fetchone()
            snapshot = json.loads(row["snapshot"])
            task = snapshot["task"]
            fixed = {k: task["inputs"][k] for k in task["fixed"]}
            context = normalize({**fixed, **task["preserved"]}, task["crs"], snapshot["catalog"])[0]
            assignment = dict(id=task["id"], version=digest(snapshot), contour=task["boundary"],
                              solution_task={**task, **task["parameters"]}, is_synthetic=task.get("synthetic", False))
            uploaded = {k: encode(v).encode() for k, v in json.loads(row["solution"]).items()}
            with TemporaryDirectory() as folder:
                result = evaluate(Path(folder), assignment, {**snapshot, "context": context},
                                  identifier, uploaded, json.loads, digest, stage)
            if task["profile"] == "zoning-v":
                result["checks"].append(dict(code="derived_roads", objects=[], actual=None, unit=None,
                    severity="warning", status="not_checked", message="Вывод дорог из зон не реализован"))
            checks = result["checks"]
            for item in checks + result["existing_checks"]:
                item.setdefault("unit", None)
                item["threshold"] = {k: item[k] for k in ("min", "max", "expected") if k in item} or None
            count = sum(c["status"] == "failed" and c["severity"] == "violation" for c in checks)
            if result["compliance"] == "passed" and any(c["status"] == "not_checked" for c in checks):
                result["compliance"] = "not_checked"
            result.update(evaluation_id=identifier, task=task, rules_version=snapshot["rules_version"],
                          schema=snapshot["schema"], spatial_url=f"/api/evaluations/{identifier}/spatial",
                          zone_indicators=[c for c in checks if c["code"].startswith(("fsi_", "gsi_"))],
                          indicators=None, criteria=None, efficiency=None)
            with self.transaction() as db:
                db.execute("UPDATE jobs SET stage='indicators',result=?,violations=? WHERE id=?",
                           (encode(result), count, identifier))
            self.assessments.submit(self.assess, identifier, snapshot, stage)
        except Exception as exc:
            with self.transaction() as db:
                db.execute("UPDATE jobs SET status='failed',stage=NULL,ended=?,error=? WHERE id=?",
                           (now(), str(exc), identifier))

    def assess(self, identifier, snapshot, stage):
        try:
            with self.transaction() as db:
                row = db.execute("SELECT result FROM jobs WHERE id=?", (identifier,)).fetchone()
            if not row:
                return
            result = json.loads(row["result"])
            task = snapshot["task"]
            if not task.get("block_ids") or not result["normalized"]["buildings"]["features"]:
                result["assessment_reason"] = "Для project-3 нужны кварталы и проектные здания."
            else:
                city = snapshot["city"]
                if task.get("version") not in city["versions"]:
                    raise ValueError("Версия города не совпадает с заданием.")
                for key, expected in city["hashes"].items():
                    path = self.settings.data_dir / city["layers"][key]
                    with path.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                            raise ValueError(f"Изменилась версия слоя {key}. Обновите каталог.")
                if (self.settings.data_dir / city["layers"]["blocks"]).resolve() != (
                        self.settings.data_dir / "blocks.geojson").resolve():
                    raise ValueError("Город задания не совпадает с моделью расчёта.")
                def publish(rows):
                    with self.transaction() as db:
                        db.execute("""UPDATE jobs SET revision=revision+1,
                                      result=json_set(result,'$.indicators',json(?))
                                      WHERE id=? AND status='running'""", (encode(rows), identifier))

                result.update(assess_project(self.scenarios, task, result["normalized"], stage, publish))
            with self.transaction() as db:
                db.execute("UPDATE jobs SET status='completed',stage=NULL,ended=?,result=? WHERE id=?",
                           (now(), encode(result), identifier))
        except Exception as exc:
            with self.transaction() as db:
                db.execute("UPDATE jobs SET status='failed',stage=NULL,ended=?,error=? WHERE id=?",
                           (now(), str(exc), identifier))

    def attach(self, app):
        self.scenarios = app.state.scenarios
        router = APIRouter(prefix="/api", tags=["experiments"])

        def lookup(group, key):
            if key not in self.catalog[group]:
                raise HTTPException(404, key)
            return self.catalog[group][key]

        def task_for(key):
            return lookup("tasks", key)

        @router.get("/cities")
        def cities():
            return [city(k) for k in self.catalog["cities"]]

        @router.get("/cities/{city_id}")
        def city(city_id: str):
            item = lookup("cities", city_id)
            return {**item, "layers": list(item["layers"])}

        @router.get("/cities/{city_id}/layers")
        def layers(city_id: str, version: str | None = None):
            item = city(city_id)
            if version and version not in item["versions"]:
                raise HTTPException(404, version)
            return [{"id": k, "url": f"/api/cities/{city_id}/layers/{k}?version={item['versions'][0]}"}
                    for k in item["layers"]]

        def layer_path(city_id, layer_id):
            item = lookup("cities", city_id)
            if layer_id not in item["layers"]:
                raise HTTPException(404, layer_id)
            path = self.settings.data_dir / item["layers"][layer_id]
            expected = item.get("hashes", {}).get(layer_id)
            if not path.is_file():
                raise HTTPException(404, layer_id)
            if expected:
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        raise HTTPException(409, "Версия слоя изменилась. Обновите каталог.")
            return path

        @router.get("/cities/{city_id}/layers/{layer_id}")
        def download(city_id: str, layer_id: str, version: str | None = None):
            layers(city_id, version)
            path = layer_path(city_id, layer_id)
            return FileResponse(path, filename=path.name)

        @router.get("/task-types")
        def types():
            return [dict(id=k, name=TITLES[k], editable=sorted(v),
                         fixed=sorted(EDITABLE["general"] - v) if k != "zoning-v" else [],
                         schema=schema(k).model_json_schema()) for k, v in EDITABLE.items()]

        @router.get("/tasks")
        def tasks(city_id: str | None = None, task_type: str | None = None):
            return [public(t) for t in self.catalog["tasks"].values()
                    if (not city_id or city_id == t["city_id"]) and (not task_type or task_type == t["profile"])]

        @router.get("/tasks/{task_id}")
        def task(task_id: str):
            return public(task_for(task_id))

        @router.get("/tasks/{task_id}/inputs")
        def inputs(task_id: str):
            t = task_for(task_id)
            return [dict(id=k, url=f"/api/tasks/{task_id}/inputs/{k}")
                    for k in ["boundary", "preserved", "parameters", *t["inputs"]]]

        @router.get("/tasks/{task_id}/inputs/{input_id}")
        def source(task_id: str, input_id: str):
            t = task_for(task_id)
            if input_id in ("boundary", "preserved", "parameters"):
                return t[input_id]
            if input_id not in t["inputs"]:
                raise HTTPException(404, input_id)
            return t["inputs"][input_id]

        @router.get("/tasks/{task_id}/solution-schema")
        def solution_schema(task_id: str):
            return schema(task_for(task_id)["profile"]).model_json_schema()

        def doc(db, key):
            row = db.execute("SELECT doc FROM experiments WHERE id=? AND archived=0", (key,)).fetchone()
            if not row:
                raise HTTPException(404, key)
            return json.loads(row[0])

        def history(db, key, tid):
            return [dict(r) for r in db.execute("""SELECT id,status,stage,created,started,ended,error,violations,revision
                    FROM jobs WHERE experiment=? AND task=? ORDER BY rowid DESC LIMIT 1""", (key, tid))]

        def summary(db, item):
            rows = []
            completed = active = 0
            for tid in item["task_ids"]:
                attempts = history(db, item["id"], tid)
                completed += any(a["status"] == "completed" for a in attempts)
                active += sum(a["status"] in ("queued", "running") for a in attempts)
                rows.append(dict(task_id=tid, attempts=len(attempts), latest=attempts[0] if attempts else None))
            return dict(**item, tasks=rows, completed=completed, total=len(rows), active=active)

        def selection(ids):
            for tid in ids:
                task_for(tid)
            return list(dict.fromkeys(ids))

        @router.post("/experiments", status_code=201)
        def create(body: Experiment):
            item = dict(body.model_dump(), id=uuid4().hex, created=now(), updated=now(), task_ids=selection(body.task_ids))
            with self.transaction() as db:
                db.execute("INSERT INTO experiments(id,doc) VALUES (?,?)", (item["id"], encode(item)))
                return summary(db, item)

        @router.get("/experiments")
        def listing():
            with self.transaction() as db:
                return [summary(db, json.loads(r[0])) for r in db.execute(
                    "SELECT doc FROM experiments WHERE archived=0 ORDER BY rowid DESC")]

        @router.get("/experiments/{experiment_id}")
        def get(experiment_id: str):
            with self.transaction() as db:
                return summary(db, doc(db, experiment_id))

        @router.patch("/experiments/{experiment_id}")
        def patch(experiment_id: str, body: Patch):
            with self.transaction() as db:
                item = doc(db, experiment_id)
                changes = body.model_dump(exclude_unset=True)
                try:
                    valid = Experiment.model_validate({**{k: item[k] for k in Experiment.model_fields}, **changes})
                except ValidationError as exc:
                    raise HTTPException(422, str(exc)) from exc
                if set(valid.task_ids) != set(item["task_ids"]):
                    selection(valid.task_ids)
                    if any(t["attempts"] for t in summary(db, item)["tasks"]):
                        raise HTTPException(409, "Состав зафиксирован")
                item.update(valid.model_dump(), updated=now(), task_ids=list(dict.fromkeys(valid.task_ids)))
                db.execute("UPDATE experiments SET doc=? WHERE id=?", (encode(item), experiment_id))
                return summary(db, item)

        @router.delete("/experiments/{experiment_id}", status_code=204)
        def delete_experiment(experiment_id: str):
            with self.transaction() as db:
                if summary(db, doc(db, experiment_id))["active"]:
                    raise HTTPException(409, "Есть активные расчёты")
                db.execute("DELETE FROM jobs WHERE experiment=?", (experiment_id,))
                db.execute("DELETE FROM experiments WHERE id=?", (experiment_id,))

        @router.get("/experiments/{experiment_id}/tasks")
        def rows(experiment_id: str):
            return get(experiment_id)["tasks"]

        path = "/experiments/{experiment_id}/tasks/{task_id}/evaluations"

        def member(db, key, tid):
            if tid not in doc(db, key)["task_ids"]:
                raise HTTPException(409, "Задача не выбрана")

        @router.get(path)
        def attempts(experiment_id: str, task_id: str):
            task_for(task_id)
            with self.transaction() as db:
                member(db, experiment_id, task_id)
                return history(db, experiment_id, task_id)

        @router.post(path, status_code=202)
        def submit(experiment_id: str, task_id: str, body: Submission):
            t = task_for(task_id)
            try:
                signature = digest([task_id, body.solution])
            except ValueError as exc:
                raise HTTPException(422, "Требуются конечные числа JSON") from exc
            token = body.client_request_id
            with self.transaction() as db:
                member(db, experiment_id, task_id)
                previous = db.execute("SELECT id,signature FROM jobs WHERE experiment=? AND token=?",
                                      (experiment_id, token)).fetchone()
                if previous and signature != previous["signature"]:
                    raise HTTPException(409, "Ключ уже использован")
            if previous:
                return evaluation(previous["id"])
            norms = read(layer_path(t["city_id"], "norms"))
            validate(t, body.solution, norms)
            limits = read(self.settings.configuration("solution_limits.json"))
            snapshot = dict(task=t, city=lookup("cities", t["city_id"]), catalog=norms, limits=limits, schema=solution_schema(task_id),
                            rules_version=digest([1, norms, limits]))
            identifier = uuid4().hex
            with self.transaction() as db:
                member(db, experiment_id, task_id)
                # Check the token again under the write lock before replacing anything.
                previous = db.execute("SELECT id,signature FROM jobs WHERE experiment=? AND token=?",
                                      (experiment_id, token)).fetchone()
                if not previous:
                    if db.execute("""SELECT 1 FROM jobs WHERE experiment=? AND task=?
                                     AND status IN ('queued','running')""", (experiment_id, task_id)).fetchone():
                        raise HTTPException(409, "Дождитесь завершения расчёта")
                    db.execute("DELETE FROM jobs WHERE experiment=? AND task=?", (experiment_id, task_id))
                    db.execute("""INSERT INTO jobs(id,experiment,task,token,signature,status,created,solution,snapshot)
                        VALUES(?,?,?,?,?,'queued',?,?,?)""",
                        (identifier, experiment_id, task_id, token, signature, now(), encode(body.solution), encode(snapshot)))
                else:
                    if signature != previous["signature"]:
                        raise HTTPException(409, "Ключ уже использован")
                    identifier = previous["id"]
            if not previous:
                self.pool.submit(self.run, identifier)
            return evaluation(identifier)

        def field(key, column):
            with self.transaction() as db:
                row = db.execute(f"SELECT {column} FROM jobs WHERE id=?", (key,)).fetchone()
                if not row:
                    raise HTTPException(404, key)
                return row

        @router.get("/evaluations/{evaluation_id}")
        def evaluation(evaluation_id: str):
            item = dict(field(evaluation_id, "id,experiment,task,status,stage,created,started,ended,error,violations,revision"))
            url = "/api/evaluations/" + evaluation_id
            return dict(**item, poll_url=url, result_url=url + "/result" if item["violations"] is not None else None)

        @router.get("/evaluations/{evaluation_id}/solution")
        def original(evaluation_id: str):
            return json.loads(field(evaluation_id, "solution")[0])

        @router.get("/evaluations/{evaluation_id}/result")
        def report(evaluation_id: str):
            result = field(evaluation_id, "result")[0]
            if not result:
                raise HTTPException(409, "Нет отчёта")
            return json.loads(result)

        @router.get("/evaluations/{evaluation_id}/spatial")
        def spatial(evaluation_id: str):
            result = report(evaluation_id)
            t = result["task"]
            return dict(boundary=t["boundary"], before=t["inputs"],
                        after={**{k: t["inputs"][k] for k in t["fixed"]}, **result["normalized"]})

        app.include_router(router)


def assess_project(store, task, normalized, stage, publish=None):
    """Project-3 evaluates construction against the original zoning and network."""
    assignment = store.create_assignment("city", task["block_ids"], generation=True, management_version="project-3")
    if publish:
        models = read(store.root / "assignments" / assignment["id"] / "models.json")
        rows = [dict(id=item["id"], name=item["name"], unit=item["unit"], service=item.get("service"),
                     baseline=None, scenario=None, delta=None, pending=["baseline", "scenario"])
                for item in models["comparison"]["inputs"]]
        publish(rows)

    def update(side, kind, value):
        changed = False
        for row in rows:
            if row["service"] != kind or side not in row["pending"]:
                continue
            row[side] = value
            row["pending"].remove(side)
            if row["baseline"] is not None and row["scenario"] is not None:
                row["delta"] = row["scenario"] - row["baseline"]
            changed = True
        if changed:
            publish(rows)
    uploaded = {}
    for role in ("buildings", "services"):
        features = []
        for source in (normalized, task["preserved"]):
            for feature in source.get(role, {}).get("features", []):
                props = dict(feature["properties"])
                # The experiment has an explicit service layer; never import nested duplicates.
                props.pop("services", None)
                props.pop("building_id", None)
                features.append(dict(feature, properties=props, id=f"{role}:{len(features)}"))
        uploaded[role] = encode(dict(type="FeatureCollection", features=features)).encode()
    scenario = store.calculate(assignment["id"], assignment["version"], task["id"], uploaded,
                               experiment_stage=stage, on_indicator=update if publish else None)
    stage("criteria")
    detail = block_assessment.details(store.result_file(scenario["id"]), scenario, "scope:project")
    return dict(scenario_id=scenario["id"], indicators=detail["indicators"],
                criteria=scenario["criteria"], efficiency=scenario["scopes"]["assessment"]["row"]["efficiency"],
                management_version=assignment["management_version"], fixed_for_assessment=["zones", "roads"])


if __name__ == "__main__":
    from .settings import Settings

    Experiments(Settings.from_env()).migrate()
