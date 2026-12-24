import pytest

from vustbench_core.solution_input import normalize


def point(**props):
    return dict(type="Feature", properties=props, geometry=dict(type="Point", coordinates=[30, 60]))


def collection(*features):
    return dict(type="FeatureCollection", features=list(features))


def test_restore_without_mutating_solution():
    building = point(is_living=True, number_of_floors=2.5, footprint_area=100, non_living_area=49)
    data = {"buildings": collection(building)}
    normalized, restored, _ = normalize(data, 32636, [])
    props = normalized["buildings"]["features"][0]["properties"]
    assert props["living_area"] == 201
    assert props["population"] == 9
    assert props["population_source"] == "estimated"
    assert {row["field"] for row in restored} == {"build_floor_area", "living_area", "population"}
    assert "population" not in building["properties"]


@pytest.mark.parametrize("key,value", [
    ("number_of_floors", "2"), ("number_of_floors", 2.25), ("population", False),
    ("is_living", 1), ("living_area", None), ("living_area", float("inf")),
    ("non_living_area", 101), ("footprint_area", None), ("build_floor_area", 0),
])
def test_invalid_fields(key, value):
    building = point(is_living=True, number_of_floors=2, footprint_area=100, living_area=100)
    building["properties"][key] = value
    with pytest.raises(ValueError) as exc:
        normalize({"buildings": collection(building)}, 32636, [])
    assert ["buildings", "features", 0, "properties", key] in [e["loc"] for e in exc.value.args[0]]


def test_unit_selection():
    units = [dict(capacity=50, build_floor_area=110), dict(capacity=20, build_floor_area=90)]
    data = {"services": collection(point(service_type="school", area=100))}
    _, restored, _ = normalize(data, 32636, [dict(name="school", units=units)])
    assert restored[0]["unit"] == units[1]
    assert restored[0]["value"] == 20
    with pytest.raises(ValueError, match="capacity"):
        normalize(data, 32636, [dict(name="school", units=[dict(capacity=10)])])


def test_explicit_id_does_not_collide_with_index():
    service = point(service_type="school", area=100, capacity=10)
    data = {"services": collection(service, dict(service, id=0))}
    normalized, _, _ = normalize(data, 32636, [dict(name="school")])
    first, second = normalized["services"]["features"]
    assert first["id"] == "index:0"
    assert second["id"] == 0
    data["services"]["features"].append(dict(service, id=0))
    with pytest.raises(ValueError, match="id"):
        normalize(data, 32636, [dict(name="school")])
