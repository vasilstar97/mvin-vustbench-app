import json
from pathlib import Path

import pytest
from pyproj import Transformer
from shapely.geometry import LineString, box, mapping
from shapely import transform

from vustbench_core.solution_metrics import metrics, road_times

CRS = 3857
inverse = Transformer.from_crs(CRS, 4326, always_xy=True).transform
limits = json.loads((Path(__file__).parents[3] / "config/solution_limits.json").read_text())


def feature(geom, **properties):
    return {"type": "Feature", "geometry": mapping(transform(geom, inverse, interleaved=False)),
            "properties": properties}


@pytest.mark.parametrize("cut,x,expected", [(300, 300, 1.2), (301, 300, None), (299, 300, None)])
def test_time(cut, x, expected):
    road = feature(LineString([(0, 10), (900, 10)]), time_min=99)
    layers = {"roads": {"features": [road]}, "zones": {"features": [
        feature(box(0, 0, x, 20), land_use="residential"),
        feature(box(cut, 0, 900, 20), land_use="business")]}}
    check, = road_times(layers, {}, CRS)
    assert road["properties"]["length_meter"] == pytest.approx(900)
    assert road["properties"]["time_min"] == pytest.approx(expected)
    assert check["status"] == ("passed" if expected else "not_checked")


def test_common_border():
    road = feature(LineString([(0, 10), (900, 10)]))
    layers = {"roads": {"features": [road]}, "zones": {"features": [
        feature(box(0, 0, 900, 10), land_use="residential"),
        feature(box(0, 10, 900, 20), land_use="business")]}}
    road_times(layers, {}, CRS)
    assert road["properties"]["time_min"] == pytest.approx(1.8)


def test_fixed_zone_and_preserved_building():
    zone = feature(box(0, 0, 100, 100), land_use="residential")
    building = feature(box(0, 0, 20, 100), footprint_area=2000, build_floor_area=10000)
    fixed = {"zones": {"features": [zone]}, "buildings": {"features": [building]}}
    road = feature(LineString([(0, 10), (100, 10)]))
    layers = {"roads": {"features": [road]}}
    road_times(layers, fixed, CRS)
    assert road["properties"]["time_min"] == pytest.approx(0.2)
    assignment = {"preserved/buildings/0": "preserved/zones/0"}
    checks = metrics(layers, fixed, zone["geometry"], CRS, assignment, set(), limits)
    assert all(c["status"] == "passed" for c in checks)
    checks = metrics(layers, fixed, zone["geometry"], CRS, assignment, set(assignment.values()), limits)
    assert all(c["status"] == "not_checked" for c in checks if c["code"] != "zone_area")


@pytest.mark.parametrize("fa,bfa,status", [(7500, 10000, "passed"), (7501, 10001, "failed")])
def test_special(fa, bfa, status):
    zone = feature(box(0, 0, 500, 100), land_use="special")
    building = feature(box(0, 0, 75, 100), footprint_area=fa, build_floor_area=bfa,
                       living_area=26, population=2, population_source="estimated")
    layers = {"zones": {"features": [zone]}, "buildings": {"features": [building]}}
    checks = metrics(layers, {}, zone["geometry"], CRS, {"buildings/0": "zones/0"}, set(), limits)
    by_code = {c["code"]: c for c in checks}
    assert by_code["zone_area"]["status"] == "passed"
    assert by_code["gsi_max"]["status"] == by_code["fsi_max"]["status"] == status
    assert by_code["living_area_per_person"]["severity"] == "warning"
    assert by_code["living_area_per_person"]["status"] == "failed"
