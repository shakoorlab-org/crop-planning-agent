"""What a decision does when the server goes away. Runs on the device, demo fields only.

Loops planting decisions against one server endpoint for a set time. Before each
decision it checks that the server answers, as the agent's plan command does, and
it records the time of that check, the time of the decision, the mode, any error
and the plan, next to the plan of the search alone. Stop the gateway on the server
while this runs to see the fall-back. Standard library only, Python 3.6.

Usage (from the repository folder on the device):
  python3 deploy/jetson_fallback_test.py OUT_JSON SECONDS [URL]
URL defaults to the first endpoint in config.json. A URL given here is called without a token.
"""
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from season_agent import agent, climate, planner  # noqa: E402
from season_agent.llm import OllamaClient  # noqa: E402

out_path, seconds = sys.argv[1], float(sys.argv[2])
cfg = json.load(open(os.path.join(HERE, "config.json")))
end = dict(cfg["llm_endpoints"][0])
if len(sys.argv) > 3:
    end = {"url": sys.argv[3], "model": end["model"]}
params = json.load(open(os.path.join(HERE, "params", "model.json")))
recent = climate.WeatherPack(os.path.join(HERE, "data", "recent.json"))
clim = climate.WeatherPack(os.path.join(HERE, "data", "clim.json"))
fields = []
for path in sorted(glob.glob(os.path.join(HERE, "demo", "fields", "*.json"))):
    f = json.load(open(path))
    if f.get("stage", "planting") == "planting":
        fields.append(f)

rows, t_end, k = [], time.time() + seconds, 0
while time.time() < t_end:
    field = fields[k % len(fields)]
    k += 1
    today = planner.to_date(field.get("decision_date") or field["planting_date"])
    rain, eto = recent.series(field["lat"], field["lon"])
    t0 = time.time()
    client = OllamaClient(end["url"], end["model"], cfg.get("llm_timeout_s", 900), end.get("token"), end.get("keep_alive", "10m"))
    reachable = client.available()
    t1 = time.time()
    rec = agent.decide(field, params, recent.start, rain, eto, clim, today, "planting", client if reachable else None, None)
    t2 = time.time()
    f, r = rec["final"], rec["rule_only"]
    rows.append({"t": round(t0, 2), "field": field["name"], "reachable": reachable, "reach_check_seconds": round(t1 - t0, 3),
                 "decision_seconds": round(t2 - t1, 3), "total_seconds": round(t2 - t0, 3), "mode": rec["mode"],
                 "proposals": len(rec["proposals"]), "llm_error": (rec["llm_error"] or "")[:120] or None,
                 "plan": [f["n_total_lb_ac"], f["holdback_share"]], "search_plan": [r["n_total_lb_ac"], r["holdback_share"]],
                 "plan_is_search_plan": f["n_total_lb_ac"] == r["n_total_lb_ac"] and f["holdback_share"] == r["holdback_share"]})
    with open(out_path, "w") as fh:
        json.dump(rows, fh, indent=1)
print("decisions: %d" % len(rows))
