"""Run the search-only decision in one long loop, for the energy measurement.

One process, packs loaded once, then whole decisions (state, outlook and search,
no language model) over the demo fields until the time is up. The power sampler
runs beside it, so the mean board power over the loop times the mean time per
decision gives the energy per decision without the cost of starting Python.
Standard library only, Python 3.6.

Usage (from the repository folder on the device):  python3 deploy/jetson_search_energy.py OUT_JSON SECONDS
"""
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from season_agent import agent, climate, planner  # noqa: E402

out_path, seconds = sys.argv[1], float(sys.argv[2])
params = json.load(open(os.path.join(HERE, "params", "model.json")))
recent = climate.WeatherPack(os.path.join(HERE, "data", "recent.json"))
clim = climate.WeatherPack(os.path.join(HERE, "data", "clim.json"))
fields = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(HERE, "demo", "fields", "*.json")))]

times = {"planting": [], "midseason": []}
t_start = time.time()
k = 0
while time.time() - t_start < seconds:
    field = fields[k % len(fields)]
    k += 1
    stage = field.get("stage", "planting")
    today = planner.to_date(field.get("decision_date") or field["planting_date"])
    t0 = time.time()
    rain, eto = recent.series(field["lat"], field["lon"])
    agent.decide(field, params, recent.start, rain, eto, clim, today, stage, None, None)
    times[stage].append(time.time() - t0)
t_stop = time.time()
allt = times["planting"] + times["midseason"]
json.dump({"t_start": round(t_start, 2), "t_stop": round(t_stop, 2), "decisions": len(allt),
           "mean_seconds": round(sum(allt) / len(allt), 4),
           "planting": {"decisions": len(times["planting"]), "mean_seconds": round(sum(times["planting"]) / max(len(times["planting"]), 1), 4)},
           "midseason": {"decisions": len(times["midseason"]), "mean_seconds": round(sum(times["midseason"]) / max(len(times["midseason"]), 1), 4)},
           "busy_share": round(sum(allt) / (t_stop - t_start), 4)}, open(out_path, "w"), indent=1)
print("decisions: %d" % len(allt))
