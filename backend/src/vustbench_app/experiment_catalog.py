"""Build the versioned task snapshot from local city files."""
import hashlib
import json
from zipfile import ZipFile

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, mapping

from .settings import Settings
from .solution import EDITABLE
from .workspaces import _save

TITLES = {"building-iii": "Застройка III", "building-iv": "Застройка IV",
          "general": "Общая", "zoning-v": "Зонирование V"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def collection(frame):
    return json.loads(frame.to_crs(4326).to_json(na="null"))


def build(settings, configs):
    cities, tasks = {}, {}
    for config in configs:
        city, crs = config["id"], config["crs"]
        root = settings.data_dir / config["directory"]
        paths = {k: root / (k + ".geojson") for k in ("blocks", "buildings", "functional_zones")}
        paths.update({"services-" + p.stem: p for p in sorted((root / "services").glob("*.geojson"))})
        paths.update(graph=root / "walk.urbangraph", norms=root / "bn_service_types.json",
                     rules=root / "land_use_rules.json")
        digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
        hashes = {}
        for key, path in paths.items():
            digest.update(key.encode())
            with path.open("rb") as stream:
                hashes[key] = hashlib.file_digest(stream, "sha256").hexdigest()
                digest.update(hashes[key].encode())
        version = digest.hexdigest()
        cities[city] = dict(id=city, name=config["name"], versions=[version], crs=crs, hashes=hashes,
                            layers={k: str(p.relative_to(settings.data_dir)) for k, p in paths.items()})
        blocks = gpd.read_file(paths["blocks"]).to_crs(crs)
        blocks = blocks[blocks.is_valid & blocks.geom_type.eq("Polygon") & blocks.area.between(10000, 200000)]
        zones = gpd.read_file(paths["functional_zones"]).to_crs(crs)
        zones["land_use"] = zones.functional_zone.map(read(paths["rules"])).str.lower()
        zones = zones[zones.is_valid & zones.land_use.isin(read(settings.configuration("solution_limits.json")))]
        buildings = gpd.read_file(paths["buildings"]).to_crs(crs)
        services = pd.concat([gpd.read_file(p).to_crs(crs).filter(items=["geometry", "capacity", "area"]).assign(service_type=p.stem)
                              for k, p in paths.items() if k.startswith("services-")], ignore_index=True)
        with ZipFile(paths["graph"]) as archive:
            roads = gpd.read_parquet(archive.open("edges.parquet")).to_crs(crs)
        roads = roads.loc[roads.highway.isin(["residential", "living_street", "unclassified",
                                              "tertiary", "secondary", "primary", "service"]),
                          ["highway", "name", "bridge", "tunnel", "geometry"]]
        selected = []
        for slug, title, x, y in config["sites"]:
            point = gpd.GeoSeries([Point(x, y)], crs=4326).to_crs(crs)[0]
            for idx in blocks.distance(point).sort_values(kind="stable").index:
                polygon = blocks.geometry[idx]
                if polygon.distance(point) > 2500:
                    raise ValueError(title)
                if any(polygon.intersection(other).area > 0 for other in selected):
                    continue
                inputs = {}
                for key, frame in [("zones", zones), ("buildings", buildings),
                                   ("services", services), ("roads", roads)]:
                    area = polygon.buffer(15) if key == "roads" else polygon
                    part = frame.iloc[sorted(frame.sindex.query(area, predicate="intersects"))]
                    if key in ("zones", "buildings"):
                        part = part[part.intersection(polygon).area > 1]
                    if part.empty or key == "zones" and part.geometry.union_all().intersection(polygon).area < .95 * polygon.area:
                        break
                    inputs[key] = collection(part)
                    if key == "zones":
                        for feature, geometry in zip(inputs[key]["features"], part.geometry):
                            # A full polygon alone does not supply off-site construction totals.
                            feature["properties"]["complete"] = polygon.covers(geometry)
                else:
                    selected.append(polygon)
                    break
            else:
                raise ValueError(title)
            boundary = mapping(blocks.loc[[idx]].to_crs(4326).geometry.iloc[0])
            counts = {k: len(v["features"]) for k, v in inputs.items()}
            print(city, title, idx, round(polygon.area), counts)
            for profile, editable in EDITABLE.items():
                identifier = f"{city}-{slug}-{profile}"
                fixed = sorted(set(inputs) - editable - ({"roads"} if profile == "zoning-v" else set()))
                tasks[identifier] = dict(id=identifier, city_id=city, city=config["name"], territory=title,
                    name=f"{title}: {TITLES[profile]}", profile=profile, type_name=TITLES[profile],
                    description="Замените изменяемые слои в границе квартала. Зоны учитываются целиком. "
                                "Улицы из walk.urbangraph включают контекст 15 м.",
                    version=version, crs=crs, block_ids=[f"block:{idx}"], area=polygon.area,
                    counts=counts, boundary=boundary, editable=sorted(editable), fixed=fixed,
                    preserved={}, inputs=inputs, parameters={"full_zoning": True})
    _save(settings.artifacts_dir / "experiment_catalog.json", dict(cities=cities, tasks=tasks))


if __name__ == "__main__":
    settings = Settings.from_env()
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    build(settings, read(settings.configuration("experiment_cities.json")))
