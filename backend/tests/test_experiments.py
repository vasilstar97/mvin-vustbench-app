import json
import os
import sqlite3
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from shapely.geometry import box
from test_solution import collection, feature

from vustbench_app.api import create_app
from vustbench_app.settings import Settings
from vustbench_app import experiments
from vustbench_app.experiment_catalog import build, read
from shapely.geometry import shape


@pytest.mark.skipif(not os.getenv("EXPERIMENT_CITY_DATA"), reason="requires local city layers")
def test_real_catalog(tmp_path):
    settings = Settings(Path(os.environ["EXPERIMENT_CITY_DATA"]), tmp_path,
                        config_dir=Path(__file__).parents[2] / "config")
    configs = read(settings.configuration("experiment_cities.json"))
    path = tmp_path / "experiment_catalog.json"
    build(settings, configs)
    original = path.read_bytes()
    build(settings, configs)
    assert original == path.read_bytes()
    with TestClient(create_app(settings)) as client:
        tasks = client.get("/api/tasks?city_id=spb").json()
        assert len(tasks) == 20
        sites = {}
        for task in tasks:
            sites.setdefault(task["block_ids"][0], []).append(task)
        assert len(sites) == 5
        polygons = []
        for group in sites.values():
            polygon = shape(group[0]["boundary"])
            assert polygon.is_valid and not polygon.is_empty
            assert all(polygon.intersection(p).area == 0 for p in polygons)
            polygons.append(polygon)
            assert all(shape(t["boundary"]).equals(polygon) for t in group)
            assert len({tuple(client.get(t["schema_url"]).json()["required"]) for t in group}) == 4
        eid = client.post("/api/experiments", json={"name":"catalog", "task_ids":[t["id"] for t in tasks]}).json()["id"]
        for t in tasks:
            url = f"/api/experiments/{eid}/tasks/{t['id']}/evaluations"
            solution = {k: collection() for k in t["editable"]}
            response = client.post(url, json=dict(solution=solution))
            assert response.status_code == 202, response.text
            job = wait(client, response.json()["poll_url"])
            assert job["status"] == "completed", job
        assert client.get("/api/experiments/" + eid).json()["completed"] == 20


def wait(client, url):
    for _ in range(300):
        row = client.get(url).json()
        if row["status"] in ("failed", "completed"):
            return row
        time.sleep(.02)
    pytest.fail("timeout")


def test_partial_report_during_assessment(tmp_path, monkeypatch):
    from threading import Event

    settings = Settings(tmp_path, tmp_path, config_dir=Path(__file__).parents[2] / "config")
    (tmp_path / "norms.json").write_text("[]")
    zone = feature(box(345000, 6655000, 345100, 6655100), land_use="residential")
    city = dict(id="a", versions=["1"], hashes={}, layers={"norms": "norms.json", "blocks": "blocks.geojson"})
    task = dict(id="a", city_id="a", version="1", block_ids=["block:0"], profile="building-iii",
                editable=["buildings", "services"], boundary=zone["geometry"], crs=32636,
                fixed=["zones", "roads"], preserved={}, inputs=dict(zones=collection(zone), roads=collection()),
                parameters={})
    (tmp_path / "experiment_catalog.json").write_text(json.dumps(dict(tasks={"a": task}, cities={"a": city})))
    entered, release = Event(), Event()

    def assess(store, task, layers, stage, publish):
        publish([dict(id="school", baseline=0, scenario=None, pending=["scenario"])])
        stage("criteria")
        entered.set()
        assert release.wait(5)
        return dict(criteria=[dict(value=.2)], indicators=[dict(scenario=.8)], efficiency=.8)

    monkeypatch.setattr(experiments, "assess_project", assess)
    with TestClient(create_app(settings)) as c:
        eid = c.post("/api/experiments", json=dict(name="trial", task_ids=["a"])).json()["id"]
        building = feature(box(345010, 6655010, 345050, 6655060), number_of_floors=16,
                           is_living=True, living_area=8000)
        url = c.post(f"/api/experiments/{eid}/tasks/a/evaluations", json={
            "solution": dict(services=collection(), buildings=collection(building))}).json()["poll_url"]
        try:
            assert entered.wait(5)
            job = c.get(url).json()
            assert job["stage"] == "criteria" and job["status"] == "running"
            assert job["revision"] == 1
            assert c.get(job["result_url"]).json()["indicators"][0]["baseline"] == 0
            assert c.post(f"/api/experiments/{eid}/tasks/a/evaluations", json={
                "solution": dict(services=collection(), buildings=collection(building))}).status_code == 409
            assert c.get(job["result_url"]).json()["compliance"] == "failed"
        finally:
            release.set()
        result = c.get(wait(c, url)["result_url"]).json()
        assert result["criteria"][0]["value"] == .2 and result["indicators"][0]["scenario"] == .8
        assert result["compliance"] == "failed"


def test_lifecycle(tmp_path, monkeypatch):
    settings = Settings(tmp_path, tmp_path, config_dir=Path(__file__).parents[2] / "config")
    (tmp_path / "norms.json").write_text("[]")
    zone = feature(box(345000, 6655000, 345100, 6655100), land_use="residential")
    cities = {k: dict(id=k, versions=["1"], layers={"norms": "norms.json"}) for k in ("a", "b")}
    tasks = {k: dict(id=k, city_id=k, profile="building-iii", editable=["buildings", "services"],
                     boundary=zone["geometry"], crs=32636, fixed=["zones", "roads"], preserved={},
                     inputs=dict(zones=collection(zone), roads=collection()), parameters={}, synthetic=True)
             for k in cities}
    (tmp_path / "experiment_catalog.json").write_text(json.dumps(dict(tasks=tasks, cities=cities)))
    with TestClient(create_app(settings)) as c:
        assert [x["id"] for x in c.get("/api/tasks?city_id=a").json()] == ["a"]
        def create(ids):
            return "/api/experiments/" + c.post("/api/experiments", json=dict(name="trial", task_ids=ids)).json()["id"]
        one, two = create(["a"]), create(["a"])
        path = one + "/tasks/a/evaluations"
        assert c.post(one + "/tasks/b/evaluations", json={"solution": {}}).status_code == 409
        def body(n):
            return dict(client_request_id=str(n), solution=dict(services=collection(), buildings=collection(
                feature(box(345010, 6655010, 345050, 6655060), number_of_floors=n, is_living=True, living_area=8000))))
        bad = body(16)
        del bad["solution"]["services"]
        assert c.post(path, json=bad).status_code == 422
        assert not c.get(path).json()
        assert c.patch(one, json=dict(task_ids=["a", "b"])).status_code == 200
        def send(n):
            response = c.post(path, json=body(n))
            assert response.status_code == 202, response.text
            return response.json()["poll_url"]
        with ThreadPoolExecutor(2) as pool:
            first, repeat = pool.map(send, [16, 16])
        assert first == repeat
        assert c.post(path, json=dict(body(5), client_request_id="16")).status_code == 409
        assert c.patch(one, json=dict(task_ids=["a"])).status_code == 409
        for floors, fsi, status in [(16, 3.2, "failed"), (5, 1, "passed")]:
            url = send(floors)
            job = wait(c, url)
            assert job["status"] == "completed", job
            report = c.get(url + "/result").json()
            check = next(x for x in report["checks"] if x["code"] == "fsi_max")
            assert check["actual"] == pytest.approx(fsi) and check["status"] == status
        second = url
        assert c.get(first).status_code == 404
        assert c.post(path, json=bad).status_code == 422
        assert c.get(second + "/result").status_code == 200
        assert c.get(one).json()["completed"] == 1
        assert c.get(two).json()["completed"] == 0
        assert c.get(two + "/tasks/a/evaluations").json() == []
        monkeypatch.setattr(experiments, "evaluate", lambda *args: 1 / 0)
        assert wait(c, send(8))["status"] == "failed"
        assert c.get(one).json()["completed"] == 0
        assert c.get(one).json()["tasks"][0]["latest"]["violations"] is None
    with sqlite3.connect(tmp_path / "experiments.sqlite") as db:
        db.execute("UPDATE jobs SET status='running' WHERE status='failed'")
    with TestClient(create_app(settings)) as c:
        assert c.get(one).json()["tasks"][0]["latest"]["error"] == "Прервано перезапуском"
        assert c.get(second + "/result").status_code == 404
        assert len(c.get(path).json()) == 1
        assert c.delete(one).status_code == 204
        assert c.get(one).status_code == 404
        assert c.get(first + "/solution").status_code == 404
        assert c.get(second + "/result").status_code == 404
        assert c.get(two).status_code == 200
        assert c.get("/api/tasks/a").status_code == 200
