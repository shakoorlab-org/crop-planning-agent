"""Time the parts of a decision on the device, and the search at several step sizes.

Runs on the device over the demo fields. Standard library
only, Python 3.6. Prints one JSON object.

Usage (from the repository folder on the device):  python3 deploy/jetson_search_timing.py [REPEATS]
"""
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from season_agent import climate, planner  # noqa: E402

STEPS = [(1.0, 0.05), (2.0, 0.10), (5.0, 0.10), (10.0, 0.25), (20.0, 0.50)]
repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 5

t0 = time.time()
params = json.load(open(os.path.join(HERE, "params", "model.json")))
recent = climate.WeatherPack(os.path.join(HERE, "data", "recent.json"))
clim = climate.WeatherPack(os.path.join(HERE, "data", "clim.json"))
load_s = time.time() - t0

state_s, by_step = [], dict((s, {"seconds": [], "plans": []}) for s in STEPS)
fields = 0
for path in sorted(glob.glob(os.path.join(HERE, "demo", "fields", "*.json"))):
    field = json.load(open(path))
    if field.get("stage", "planting") != "planting":
        continue
    fields += 1
    crop_key = field["crop"]
    crop, econ = params["crops"][crop_key], params["economics"]
    today = planner.to_date(field.get("decision_date") or field["planting_date"])
    for _ in range(repeats):
        t0 = time.time()
        rain, eto = recent.series(field["lat"], field["lon"])
        state = planner.build_state(field, params, recent.start, rain, eto, today)
        yields = planner.scenario_yields(state, field, params, clim)
        state_s.append(time.time() - t0)
        lim = planner.limits_for(crop, params, float(field.get("n_applied_lb_ac", 0.0)), "planting")
        if lim["n_new_max"] <= 0:
            continue
        for st in STEPS:
            t0 = time.time()
            b = planner.wide_search(float(field.get("n_applied_lb_ac", 0.0)), yields, crop, crop_key, econ, lim, st[0], st[1])
            by_step[st]["seconds"].append(time.time() - t0)
            by_step[st]["plans"].append(b["plans_scored"])


def mean(xs):
    return sum(xs) / float(len(xs)) if xs else None


print(json.dumps({"fields": fields, "repeats": repeats, "load_packs_seconds": round(load_s, 3),
                  "state_and_outlook_seconds": round(mean(state_s), 4),
                  "search": [{"n_step_lb": s[0], "share_step": s[1], "plans_scored": round(mean(by_step[s]["plans"])),
                              "seconds": round(mean(by_step[s]["seconds"]), 4)} for s in STEPS]}))
