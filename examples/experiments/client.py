"""Run with httpx installed. Pass the API root as the first argument."""
import json
import sys
import time
from pathlib import Path
from uuid import uuid4

import httpx

root = Path(__file__).parent
with httpx.Client(base_url=sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080/api/") as api:
    tasks = api.get("tasks", params={"city_id": "spb", "task_type": "building-iii"}).raise_for_status().json()
    task = next(t for t in tasks if t["id"] == "spb-north-building-iii")
    experiment = api.post("experiments", json={"name": "Академическая", "task_ids": [task["id"]]}).raise_for_status().json()
    solution = {k: json.loads((root / (k + ".geojson")).read_text(encoding="utf-8")) for k in task["editable"]}
    path = f"experiments/{experiment['id']}/tasks/{task['id']}/evaluations"
    job = api.post(path, json={"solution": solution, "client_request_id": uuid4().hex}).raise_for_status().json()
    url = "evaluations/" + job["id"]
    while job["status"] in ("queued", "running"):
        time.sleep(1)
        job = api.get(url).raise_for_status().json()
    if job["status"] == "failed":
        raise RuntimeError(job["error"])
    print(api.get(url + "/result").raise_for_status().json()["checks"])
