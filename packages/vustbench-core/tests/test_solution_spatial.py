from shapely.geometry import LineString, Point, Polygon, box, mapping

from vustbench_core.solution_spatial import spatial


def fc(*items):
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": mapping(g), "properties": p} for g, p in items
    ]}


def run(layers, preserved=None):
    return spatial(layers, preserved or {}, mapping(box(0, 0, 2, 1)), 3857,
                   [{"name": "school", "land_use": ["business"]}])


def test_zones_and_embedded():
    checks, assigned, ambiguous = run({
        "zones": fc((box(0, 0, 1, 1), {"land_use": "residential"}),
                    (box(1, 0, 2, 1), {"land_use": "industrial"})),
        "buildings": fc((box(.1, .1, .5, .5), {"non_living_area": 10}),
                        (Point(1, .2), {})),
        "services": fc(*[(Point(.2, .2), {"service_type": "school", "area": 6})] * 2),
    })
    assert assigned["buildings/1"] is None
    assert ambiguous == {"zones/0", "zones/1"}
    failed = {c["code"]: c for c in checks if c["status"] == "failed"}
    assert failed["zone_adjacency"]["severity"] == "warning"
    assert failed["embedded_area"]["objects"] == ["buildings/0", "services/0", "services/1"]
    assert failed["service_land_use"]["actual"] == "residential"
    assert "zoning_gap" not in failed


def test_retained_overlap_touch_invalid_and_road():
    line = LineString([(0, .3), (2, .3)])
    checks, _, _ = run({
        "buildings": fc((box(0, 0, .5, .5), {}), (box(.5, 0, 1, .5), {}),
                        (Polygon([(0, 0), (1, 1), (0, 1), (1, 0)]), {})),
        "roads": fc((line, {}), (line, {"bridge": True})),
    }, {"buildings": fc((box(.1, .1, .2, .2), {}))})
    failed = [c for c in checks if c["status"] == "failed"]
    assert [c["objects"] for c in failed if c["code"] == "building_overlap"] == [
        ["buildings/0", "preserved/buildings/0"]]
    assert sum(c["code"] == "building_road" for c in failed) == 2
    assert any(c["code"] == "geometry_valid" for c in failed)
    assert any(c["code"] == "zoning_gap" for c in failed)
