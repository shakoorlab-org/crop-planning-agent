"""Command line for the season planner.

  python3 -m season_agent plan      --field demo/fields/garden_city_sorghum.json
  python3 -m season_agent midseason --field FILE --date 2025-07-15
  python3 -m season_agent demo      [--no-llm]
  python3 -m season_agent learn | verify-log | status | selftest
"""
import argparse
import glob
import json
import os
import sys
import tempfile
import time

from . import agent, climate, planner, store
from .llm import OllamaClient

HOME = os.environ.get("SEASON_AGENT_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _p(*parts):
    return os.path.join(HOME, *parts)


def load_config():
    cfg = {"llm_url": "http://127.0.0.1:11434", "llm_model": "", "llm_timeout_s": 900}
    if os.path.exists(_p("config.json")):
        with open(_p("config.json")) as f:
            cfg.update(json.load(f))
    return cfg


def load_all():
    with open(_p("params", "model.json")) as f:
        params = json.load(f)
    return (params, store.file_sha256(_p("params", "model.json")),
            climate.WeatherPack(_p("data", "recent.json")), climate.WeatherPack(_p("data", "clim.json")))


def _token(e):
    """An endpoint's access token, given directly or as a file kept outside the config."""
    if e.get("token"):
        return e["token"]
    if e.get("token_file"):
        path = e["token_file"] if os.path.isabs(e["token_file"]) else _p(e["token_file"])
        try:
            with open(path) as f:
                return f.read().strip()
        except IOError:
            return None
    return None


def get_client(args, cfg):
    """First reachable language-model endpoint, in the configured order. None if there is none."""
    if args.no_llm:
        return None
    if args.llm_url:
        ends = [{"url": args.llm_url, "model": args.model or cfg["llm_model"]}]
    else:
        ends = cfg.get("llm_endpoints") or [{"url": cfg["llm_url"], "model": cfg["llm_model"]}]
    for e in ends:
        if not (args.model or e.get("model")):
            continue  # no model named in config.json for this endpoint
        c = OllamaClient(e["url"], args.model or e["model"], cfg["llm_timeout_s"], _token(e), e.get("keep_alive", "10m"))
        if c.available():
            return c
        print("  (language model %s not reachable at %s)" % (c.model, c.url))
    print("  (no language model reachable: using the deterministic path)")
    return None


def run_one(field_path, stage, date, args, cfg, loaded, log, lessons):
    params, phash, recent, clim = loaded
    with open(field_path) as f:
        field = json.load(f)
    today = planner.to_date(date or field.get("decision_date") or field["planting_date"])
    if args.weather_csv:
        days, rain, eto = climate.read_weather_csv(args.weather_csv)
        w_start = days[0]
    else:
        rain, eto = recent.series(field["lat"], field["lon"])
        w_start = recent.start
    rec = agent.decide(field, params, w_start, rain, eto, clim, today, stage, get_client(args, cfg), lessons)
    rec["params_sha256"] = phash
    rec["weather_source"] = args.weather_csv or "recent pack"
    saved = log.append(rec)
    print(agent.summary(rec))
    print("  Logged as record %d (%s...)" % (saved["seq"], saved["hash"][:12]))
    return rec


def _mem_available_mb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) // 1024
    except IOError:
        pass
    return None


def bench(args, cfg):
    """Time the demo decisions with the search alone and with every configured model endpoint."""
    params, _phash, recent, clim = load_all()
    paths = sorted(glob.glob(_p("demo", "fields", "*.json")))
    if args.limit:
        paths = paths[:args.limit]
    ends = cfg.get("llm_endpoints") or [{"url": cfg["llm_url"], "model": cfg["llm_model"]}]
    if args.no_llm:
        ends = []
    elif args.llm_url:  # time one endpoint only
        ends = [dict(e) for e in ends if e["url"] == args.llm_url] or [{"url": args.llm_url, "model": args.model or cfg["llm_model"]}]
        if args.model:
            for e in ends:
                e["model"] = args.model
    ends = ([] if args.model_only else [None]) + ends
    results = []
    print("%-44s %5s %9s %7s %9s %11s %9s %9s" % ("where the model runs", "runs", "s/decision", "rounds", "load s", "prompt tok/s", "gen tok/s", "free MB"))
    for e in ends:
        client, name = None, "search only (no model)"
        if e is not None:
            client = OllamaClient(e["url"], e["model"], cfg["llm_timeout_s"], _token(e), e.get("keep_alive", "10m"))
            name = "%s at %s" % (e["model"], e["url"].replace("http://", ""))
            if not client.available():
                print("%-44s not reachable, skipped" % name)
                continue
        runs, mem_min = [], _mem_available_mb()
        for path in paths:
            with open(path) as f:
                field = json.load(f)
            today = planner.to_date(field.get("decision_date") or field["planting_date"])
            rain, eto = recent.series(field["lat"], field["lon"])
            t0 = time.time()
            rec = agent.decide(field, params, recent.start, rain, eto, clim, today, field.get("stage", "planting"), client, None)
            m = _mem_available_mb()
            if m is not None and (mem_min is None or m < mem_min):
                mem_min = m
            runs.append({"field": field["name"], "stage": rec["stage"], "t_start": round(t0, 2), "seconds": round(time.time() - t0, 2), "mode": rec["mode"],
                         "llm_seconds": rec["llm_seconds"], "plans_scored": rec["rule_only"]["plans_scored"],
                         "proposal_costs": [p["check"]["expected_cost_per_ac"] for p in rec["proposals"]],
                         "search_cost": rec["rule_only"]["expected_cost_per_ac"],
                         "rounds": len(rec["proposals"]), "calls": [p.get("llm_stats") or {} for p in rec["proposals"]],
                         "final": rec["final"], "llm_error": rec["llm_error"]})
        calls = [c for r in runs for c in r["calls"] if c]
        tot = lambda k: float(sum((c.get(k) or 0) for c in calls))
        row = {"where": name, "runs": len(runs), "seconds_per_decision": round(sum(r["seconds"] for r in runs) / max(len(runs), 1), 2),
               "mean_rounds": round(sum(r["rounds"] for r in runs) / float(max(len(runs), 1)), 2),
               "first_load_seconds": round((calls[0].get("load_duration") or 0) / 1e9, 1) if calls else None,
               "prompt_tokens_per_s": round(tot("prompt_eval_count") / (tot("prompt_eval_duration") / 1e9), 1) if tot("prompt_eval_duration") else None,
               "generated_tokens_per_s": round(tot("eval_count") / (tot("eval_duration") / 1e9), 1) if tot("eval_duration") else None,
               "min_free_memory_mb": mem_min, "decisions": runs}
        results.append(row)
        show = lambda v: "-" if v is None else str(v)
        print("%-44s %5d %9s %7s %9s %11s %9s %9s" % (name, row["runs"], row["seconds_per_decision"], row["mean_rounds"], show(row["first_load_seconds"]),
                                                    show(row["prompt_tokens_per_s"]), show(row["generated_tokens_per_s"]), show(mem_min)))
    out = args.out or _p("state", "bench_%s.json" % time.strftime("%Y%m%d_%H%M%S"))
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    print("saved " + out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="season_agent")
    ap.add_argument("command", choices=["plan", "midseason", "demo", "bench", "learn", "verify-log", "status", "selftest"])
    ap.add_argument("--field")
    ap.add_argument("--date")
    ap.add_argument("--weather-csv")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--llm-url")
    ap.add_argument("--model")
    ap.add_argument("--limit", type=int, help="bench: number of demo fields to run")
    ap.add_argument("--model-only", action="store_true", help="bench: skip the search-only row")
    ap.add_argument("--out", help="bench: where to save the result file")
    args = ap.parse_args(argv)
    cfg = load_config()
    if not os.path.isdir(_p("state")):
        os.makedirs(_p("state"))
    log = store.DecisionLog(_p("state", "decisions.jsonl"))
    lessons = store.Lessons(_p("state", "lessons.json"))

    if args.command in ("plan", "midseason"):
        if not args.field:
            ap.error("--field is required")
        run_one(args.field, "planting" if args.command == "plan" else "midseason", args.date, args, cfg, load_all(), log, lessons)
    elif args.command == "demo":
        loaded = load_all()
        for path in sorted(glob.glob(_p("demo", "fields", "*.json"))):
            with open(path) as f:
                stage = json.load(f).get("stage", "planting")
            run_one(path, stage, None, args, cfg, loaded, log, lessons)
            print("")
    elif args.command == "bench":
        bench(args, cfg)
    elif args.command == "learn":
        changed = lessons.learn(log.records())
        print("%d lesson(s) written or refreshed" % len(changed))
        for c in changed:
            print("  " + c["text"])
    elif args.command == "verify-log":
        ok, n, bad = log.verify()
        print("log %s: %d record(s)%s" % ("intact" if ok else "BROKEN", n, "" if ok else ", first bad record %s" % bad))
        return 0 if ok else 1
    elif args.command == "status":
        params, phash, recent, clim = load_all()
        print("home: %s\nmodel file: %s (sha256 %s...)" % (HOME, params["version"], phash[:12]))
        print("crops: " + ", ".join("%s (%s)" % (k, "validated" if v.get("forecast_pass") else "not validated") for k, v in sorted(params["crops"].items()) if "yield_slope_per_mm" in v))
        print("recent weather: %s to %s | scenario weather: %s to %s" % (recent.start, recent.end, clim.start, clim.end))
        for e in cfg.get("llm_endpoints") or [{"url": cfg["llm_url"], "model": cfg["llm_model"]}]:
            if not e.get("model"):
                print("language model: none named in config.json (search only)")
                continue
            c = OllamaClient(e["url"], e["model"], 5, _token(e))
            print("language model %s at %s: %s" % (c.model, c.url, "ready" if c.available() else "not reachable"))
        ok, n, _bad = log.verify()
        print("decision log: %d record(s), %s | lessons: %d" % (n, "intact" if ok else "BROKEN", len(lessons.items)))
    elif args.command == "selftest":
        loaded = load_all()
        tmp = tempfile.mkdtemp()
        tlog = store.DecisionLog(os.path.join(tmp, "d.jsonl"))
        args.no_llm = True
        first = sorted(glob.glob(_p("demo", "fields", "*.json")))[0]
        with open(first) as f:
            stage = json.load(f).get("stage", "planting")
        rec = run_one(first, stage, None, args, cfg, loaded, tlog, None)
        ok, n, _bad = tlog.verify()
        good = ok and n == 1 and rec["final"]["n_total_lb_ac"] <= rec["limits"]["n_new_max"] + 1e-6
        print("SELFTEST %s" % ("PASS" if good else "FAIL"))
        return 0 if good else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
