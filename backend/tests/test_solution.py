import json
from pathlib import Path

import geopandas as gpd
import pytest
from fastapi.testclient import TestClient
from pyproj import Transformer
from shapely import transform
from shapely.geometry import box, Point, mapping

from vustbench_app.api import create_app
from vustbench_app.settings import Settings


def collection(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def feature(geom, **props):
    project = Transformer.from_crs(32636, 4326, always_xy=True)
    return {"type": "Feature", "properties": props,
            "geometry": mapping(transform(geom, project.transform, interleaved=False))}


@pytest.fixture
def scenario(tmp_path):
    zone = box(345000, 6655000, 345100, 6655100)
    gpd.GeoDataFrame(geometry=[zone], crs=32636).to_crs(4326).to_file(tmp_path / "blocks.geojson")
    tasks = tmp_path / "solution_tasks"
    tasks.mkdir()
    fixed = {"zones": collection(feature(zone, land_use="residential")), "roads": collection()}
    (tmp_path / "bn_service_types.json").write_text(json.dumps([
        {"name": "school", "land_use": ["residential"], "units": []}]))
    settings = Settings(tmp_path, tmp_path / "artifacts", config_dir=Path(__file__).parents[2] / "config")
    with TestClient(create_app(settings)) as client:
        def submit(floors=5, profile="building-iii", **changes):
            layers = {"buildings": collection(feature(box(345010, 6655010, 345050, 6655060),
                      is_living=True, number_of_floors=floors, living_area=8000)),
                      "services": collection(feature(Point(345020, 6655020), service_type="school",
                                                     area=100, capacity=10))}
            inherited = fixed.copy()
            if profile in ("general", "building-iv"):
                layers["roads"] = inherited.pop("roads")
            if profile in ("general", "zoning-v"):
                layers["zones"] = inherited.pop("zones")
                inherited.clear()
            layers.update(changes)
            task = dict(profile=profile, block_ids=["block:0"], crs=32636, fixed=inherited, preserved={})
            (tasks / "example.json").write_text(json.dumps(task))
            response = client.post("/api/scenario-assignments", json=dict(
                baseline_id="city", block_ids=task["block_ids"], solution_task="example"))
            assert response.status_code == 201, response.text
            passport = response.json()
            return client.post("/api/scenarios", data=dict(assignment_id=passport["id"],
                               assignment_version=passport["version"]),
                               files={k: (k + ".geojson", json.dumps(v)) for k, v in layers.items()})
        yield client, submit


def test_correct_floors(scenario):
    client, submit = scenario
    for floors, status in [(16, "failed"), (5, "passed")]:
        response = submit(floors)
        assert response.status_code == 201, response.text
        result = response.json()
        assert client.get("/api/scenarios/" + result["id"]).json() == result
        checks = {r["code"]: r for r in result["checks"]}
        assert checks["fsi_max"]["status"] == status
        assert checks["fsi_max"]["actual"] == pytest.approx(.2 * floors)
        assert checks["gsi_max"]["actual"] == pytest.approx(.2)
        assert result["status"] == "completed" and result["compliance"] == status
        props = result["normalized"]["buildings"]["features"][0]["properties"]
        assert props["population"] == 320
        assert props["build_floor_area"] == pytest.approx(2000 * floors)
        assert props["non_living_area"] == pytest.approx(2000 * floors - 8000)


def test_rejection(scenario, tmp_path):
    _, submit = scenario
    point = feature(Point(345020, 6655020), is_living=False, number_of_floors=1)
    response = submit(buildings=collection(point), services=collection(
        feature(Point(345020, 6655020), service_type="unknown", area=1)), roads=collection())
    assert response.status_code == 422
    assert {e["loc"][-1] for e in response.json()["detail"]} >= {"footprint_area", "service_type", "roads"}
    assert not (tmp_path / "artifacts/scenarios/runs").exists()
    point["properties"]["footprint_area"] = 20
    response = submit(buildings=collection(point), services=collection())
    assert response.status_code == 201
    assert any(r["code"] == "building_contour" and r["status"] == "not_checked"
               for r in response.json()["checks"])


def test_missing_task_is_not_a_submission_error(scenario):
    client, _ = scenario
    response = client.post("/api/scenario-assignments", json={
        "baseline_id": "city", "block_ids": ["block:0"], "solution_task": "missing"})
    assert response.status_code == 500
    assert response.json()["detail"]["code"] == "assignment_configuration"


@pytest.mark.parametrize("population,severity", [(None, "warning"), (9, "violation")])
def test_rounding_is_not_a_violation(scenario, population, severity):
    _, submit = scenario
    building = feature(box(345010, 6655010, 345050, 6655060), number_of_floors=5,
                       is_living=True, living_area=201, population=population)
    result = submit(buildings=collection(building)).json()
    check = next(c for c in result["checks"] if c["code"] == "living_area_per_person")
    assert check["actual"] == pytest.approx(201 / 9)
    assert check["status"] == "failed" and check["severity"] == severity
    assert result["compliance"] == ("failed" if population else "passed")


def test_invalid_polygon_with_measurable_area(scenario):
    from shapely.geometry import Polygon

    _, submit = scenario
    crossed = Polygon([(345010, 6655010), (345040, 6655050), (345010, 6655050), (345020, 6655010)])
    response = submit(buildings=collection(feature(crossed, number_of_floors=1, is_living=False)),
                      services=collection())
    assert response.status_code == 201, response.text
    assert any(r["code"] == "geometry_valid" and r["status"] == "failed"
               for r in response.json()["checks"])


@pytest.mark.parametrize("profile", ["building-iv", "general", "zoning-v"])
def test_other_profiles(scenario, profile):
    _, submit = scenario
    response = submit(profile=profile)
    assert response.status_code == 201, response.text
    if profile == "zoning-v":
        assert any("road" in r["code"] and r["status"] == "not_checked" for r in response.json()["checks"])
