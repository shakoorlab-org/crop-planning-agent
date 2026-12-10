"""The decision loop: state, propose, check, revise, select, gate, log.

Authority is split as in Mimir. The language model proposes and may revise up
to the round limit. The frozen water model produces the evidence. A search over
the whole feasible set picks the plan, with no language model involved, and the
gate clamps it to the feasible set.

The model's proposals are scored and logged beside the search. One replaces the
searched plan only if it is cheaper by at least half a cent per acre (BEATS_BY).
"""
import time

from . import llm as llm_mod
from . import planner

SAME_N_LB = 1.0
SAME_SHARE = 0.02
BEATS_BY = 0.005  # dollars per acre: a proposal must be cheaper by half a cent to replace the searched plan


def _field_lines(state, ol, level):
    """The two lines of the message that depend on where the field is.

    They are computed from public weather at the field's grid cell, so a server
    that knows the weather can match them back to a cell. Higher levels round
    them so that many cells would send the same message (see train/leak_test.py,
    which uses the same rounding).
      0  whole millimetres and whole bushels
      1  soil water to 10 mm, yields to 5 bu
      2  soil water as low, medium or high, yields to 10 bu
      3  soil water class and the middle yield to 10 bu
    """
    cap = state["storage_capacity_mm"]
    if level <= 0:
        return ["Soil water in the root zone now: %d of %d mm (%d%%, %s)." % (state["storage_mm"], cap, round(100 * state["storage_fraction"]), state["water_class"]),
                "Yield that the season's water can support, from %d past weather years (bu/ac): low %d, middle %d, high %d." % (ol["scenarios"], ol["low_p10"], ol["middle_p50"], ol["high_p90"])]
    if level == 1:
        s = 10 * round(state["storage_mm"] / 10.0)
        return ["Soil water in the root zone now: about %d of %d mm (%s)." % (s, cap, planner.water_class(s / float(cap))),
                "Yield that the season's water can support, from %d past weather years (bu/ac): low about %d, middle about %d, high about %d." % (
                    ol["scenarios"], 5 * round(ol["low_p10"] / 5.0), 5 * round(ol["middle_p50"] / 5.0), 5 * round(ol["high_p90"] / 5.0))]
    if level == 2:
        return ["Soil water in the root zone now: %s." % state["water_class"],
                "Yield that the season's water can support, from %d past weather years (bu/ac): low about %d, middle about %d, high about %d." % (
                    ol["scenarios"], 10 * round(ol["low_p10"] / 10.0), 10 * round(ol["middle_p50"] / 10.0), 10 * round(ol["high_p90"] / 10.0))]
    return ["Soil water in the root zone now: %s." % state["water_class"],
            "Yield that the season's water can support in a middle year: about %d bu/ac." % (10 * round(ol["middle_p50"] / 10.0))]


def _objective_lines(econ, crop_key, stage):
    """The cost rule in words, with its prices. Sent only when limits.message_objective is set.

    The default message leaves the objective out, so the model first learns that cost matters from
    the check of its first proposal. This arm tests how much of its gap to the search that explains.
    """
    lines = ["Goal: the lowest expected cost per acre across the weather years. The cost is $%.2f per lb of nitrogen applied, "
             "plus $%.2f per acre if held-back nitrogen is applied at the mid-season check, plus $%.2f per bushel of yield lost "
             "when nitrogen runs short, plus $%.2f per lb of nitrogen applied beyond what the crop needs that year." % (
                 econ["n_price_per_lb"], econ.get("second_pass_cost_per_ac", 0.0), econ["grain_price_per_bu"][crop_key],
                 econ["surplus_n_penalty_per_lb"])]
    if stage == "planting":
        lines.append("At the mid-season check, only as much of the held-back nitrogen is applied as that year's yield needs.")
    return lines


def _prompt(state, ol, crop, lim, n_base, stage, lessons, n_held, level=0, objective=None):
    lines = ["Crop: %s. Decision: %s." % (state["crop"], "plan at planting" if stage == "planting" else "mid-season check, day %d after planting" % state["day_after_planting"])]
    lines += _field_lines(state, ol, level)
    lines.append("The crop needs %.1f lb of nitrogen per bushel. The soil supplies about %d lb/ac. Already applied: %d lb/ac." % (crop["n_per_bu"], crop.get("n_credit", 0), n_base))
    if objective:
        lines += objective
    if stage == "planting":
        lines.append("You may apply 0 to %d lb/ac of new nitrogen this season, and hold back 0 to %d%% of it for a mid-season check." % (lim["n_new_max"], round(100 * lim["holdback"][1])))
        fmt = '{"n_total_lb_ac": number, "holdback_share": number from 0 to %.1f, "reason": "one short sentence"}' % lim["holdback"][1]
    else:
        lines.append("Nitrogen held back at planting: %d lb/ac. You may apply 0 to %d lb/ac of it now." % (n_held, lim["n_new_max"]))
        fmt = '{"apply_lb_ac": number, "reason": "one short sentence"}'
    for t in lessons:
        lines.append("Lesson from earlier seasons: " + t)
    lines.append("Reply with JSON only, in this form: " + fmt)
    return "\n".join(lines)


def _feedback(n, h, own, others, stage):
    if stage == "planting":
        head = "Check of your plan (%d lb/ac, hold back %d%%)" % (n, round(100 * h))
    else:
        head = "Check of your plan (apply %d lb/ac now)" % n
    lines = ["%s: expected cost $%.0f per acre, nitrogen limits yield in %d%% of years, unused nitrogen %d lb/ac." % (
        head, own["expected_cost_per_ac"], round(100 * own["chance_n_limits_yield"]), own["unused_n_lb_ac"])]
    for (on, oh, ev) in others:
        if stage == "planting":
            lines.append("For comparison, %d lb/ac with %d%% held back: $%.0f per acre." % (on, round(100 * oh), ev["expected_cost_per_ac"]))
        else:
            lines.append("For comparison, applying %d lb/ac now: $%.0f per acre." % (on, ev["expected_cost_per_ac"]))
    lines.append("Lower cost is better. Revise your plan or keep it. Reply with JSON only, same form as before.")
    return "\n".join(lines)


def decide(field, params, w_start, rain, eto, clim, today, stage, client=None, lessons=None):
    """Run one decision from recorded weather. Returns a record ready for the log."""
    state = planner.build_state(field, params, w_start, rain, eto, today)
    yields = planner.scenario_yields(state, field, params, clim)
    return decide_core(state, yields, field, params, stage, client, lessons)


def decide_core(state, yields, field, params, stage, client=None, lessons=None):
    """Run one decision from a ready state and its scenario yields."""
    t_start = time.time()
    crop_key = field["crop"]
    crop = params["crops"][crop_key]
    econ = params["economics"]
    ol = planner.outlook(yields)
    n_base = float(field.get("n_applied_lb_ac", 0.0))
    n_held = float(field.get("n_held_lb_ac", 0.0))
    lim = planner.limits_for(crop, params, n_base, stage, n_held)
    anchor = planner.default_anchor(ol, crop, n_base, lim, stage)
    # The plan comes from a search over every feasible plan. It needs no language model.
    lims = params["limits"]
    rule_best = planner.wide_search(n_base, yields, crop, crop_key, econ, lim,
                                    lims.get("search_n_step_lb", 1.0), lims.get("search_share_step", 0.05))
    # What the earlier narrow rule would pick: a small set of plans near a formula
    # anchor. It no longer decides anything and is logged for comparison only.
    narrow, narrow_scored = planner.select(planner.candidates(anchor, ol, crop, n_base, lim, stage),
                                           n_base, yields, crop, crop_key, econ, lim)
    active = lessons.for_context(crop_key, state["water_class"], stage) if lessons else []

    proposals, llm_error, llm_seconds, mode = [], None, 0.0, "deterministic"
    if client is not None and crop["n_per_bu"] > 0 and lim["n_new_max"] > 0:
        mode = "fallback"
        messages = [{"role": "system", "content": llm_mod.SYSTEM},
                    {"role": "user", "content": _prompt(state, ol, crop, lim, n_base, stage, active, n_held,
                                                        int(params["limits"].get("message_level", 0)),
                                                        _objective_lines(econ, crop_key, stage) if params["limits"].get("message_objective") else None)}]
        names = ["n_total_lb_ac", "holdback_share"] if stage == "planting" else ["apply_lb_ac"]
        for rnd in range(params["limits"]["max_revisions"]):
            text, secs, err = client.chat(messages)
            llm_seconds += secs
            got = llm_mod.parse_fields(text, names)
            if got is None:
                llm_error = err or "reply was not readable JSON with the required numbers"
                break
            raw_n = got[names[0]]
            raw_h = got.get("holdback_share", 0.0)
            n, h = planner.clamp_plan(raw_n, raw_h, lim)
            own = planner.score(n, h, n_base, yields, crop, crop_key, econ, lim)
            proposals.append({"round": rnd + 1, "raw_n_lb_ac": raw_n, "raw_holdback_share": raw_h,
                              "n_total_lb_ac": n, "holdback_share": h, "reason": got["reason"],
                              "check": own, "seconds": round(secs, 1),
                              "llm_stats": getattr(client, "last_stats", None)})
            mode = "language_model"
            if len(proposals) > 1:
                p = proposals[-2]
                if abs(p["n_total_lb_ac"] - n) < SAME_N_LB and abs(p["holdback_share"] - h) < SAME_SHARE:
                    break
            if rnd + 1 >= params["limits"]["max_revisions"]:
                break
            others = []
            alt_h = 0.0 if h > 0.05 else (0.3 if stage == "planting" else 0.0)
            for on, oh in ((n - 15.0, h), (n + 15.0, h), (n, alt_h)):
                on, oh = planner.clamp_plan(on, oh, lim)
                if (abs(on - n) < SAME_N_LB and abs(oh - h) < SAME_SHARE) or (on, oh) in [(a, b) for a, b, _ in others]:
                    continue
                others.append((on, oh, planner.score(on, oh, n_base, yields, crop, crop_key, econ, lim)))
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content": _feedback(n, h, own, others, stage)})

    # The searched plan stands unless a model proposal is cheaper by a cent or more.
    best = rule_best
    for p in proposals:
        if p["check"]["violations"] == 0 and p["check"]["expected_cost_per_ac"] < best["check"]["expected_cost_per_ac"] - BEATS_BY:
            best = {"label": "model_proposal_%d" % p["round"], "n_total_lb_ac": p["n_total_lb_ac"],
                    "holdback_share": p["holdback_share"], "check": p["check"]}
    scored = [rule_best] + [{"label": "model_proposal_%d" % p["round"], "n_total_lb_ac": p["n_total_lb_ac"],
                             "holdback_share": p["holdback_share"], "check": p["check"]} for p in proposals] + narrow_scored
    scored = [{k: c[k] for k in ("label", "n_total_lb_ac", "holdback_share", "check")} for c in scored]
    scored.sort(key=lambda c: (c["check"]["violations"], c["check"]["expected_cost_per_ac"], c["n_total_lb_ac"]))
    n_final, h_final = planner.clamp_plan(best["n_total_lb_ac"], best["holdback_share"], lim)
    final = {"n_total_lb_ac": n_final, "holdback_share": h_final,
             "apply_now_lb_ac": round(n_final * (1.0 - h_final), 1), "hold_lb_ac": round(n_final * h_final, 1),
             "chosen_from": best["label"], "check": best["check"], "yield_goal_bu_ac": ol["middle_p50"],
             "model_changed_plan": best is not rule_best,
             "model_gap_per_ac": round(proposals[-1]["check"]["expected_cost_per_ac"] - best["check"]["expected_cost_per_ac"], 2) if proposals else None}
    return {
        "kind": "decision", "stage": stage, "field": field.get("name", "field"), "mode": mode,
        "state": state, "outlook": ol, "limits": lim, "lessons_shown": active,
        "proposals": proposals, "llm_error": llm_error, "llm_seconds": round(llm_seconds, 1),
        "llm_model": getattr(client, "model", None) if client is not None else None,
        "selector": "wide_search", "message_level": int(params["limits"].get("message_level", 0)),
        "message_objective": bool(params["limits"].get("message_objective")),
        "rule_only": {"n_total_lb_ac": rule_best["n_total_lb_ac"], "holdback_share": rule_best["holdback_share"],
                      "expected_cost_per_ac": rule_best["check"]["expected_cost_per_ac"], "plans_scored": rule_best["plans_scored"]},
        "narrow_rule": {"n_total_lb_ac": narrow["n_total_lb_ac"], "holdback_share": narrow["holdback_share"],
                        "expected_cost_per_ac": narrow["check"]["expected_cost_per_ac"], "chosen_from": narrow["label"]},
        "candidates": scored[:6], "final": final,
        "forecast_validated": bool(crop.get("forecast_pass", False)),
        "inputs": {"field": field, "n_already_lb_ac": n_base},
        "seconds_total": round(time.time() - t_start, 1),
    }


def summary(rec):
    """Plain-language summary of one decision record."""
    s, o, f = rec["state"], rec["outlook"], rec["final"]
    out = ["%s | %s | %s decision on %s" % (rec["field"], s["crop"], rec["stage"], s["date"]),
           "  Soil water: %d of %d mm (%s)" % (s["storage_mm"], s["storage_capacity_mm"], s["water_class"]),
           "  Yield outlook (bu/ac): low %d, middle %d, high %d" % (o["low_p10"], o["middle_p50"], o["high_p90"])]
    if not rec["forecast_validated"]:
        out.append("  Note: the yield forecast for this crop has not passed a held-out test. Treat it as a rough guide.")
    for p in rec["proposals"]:
        out.append("  Model proposal %d: %d lb/ac, hold back %d%% ($%.0f/ac). %s" % (
            p["round"], p["n_total_lb_ac"], round(100 * p["holdback_share"]), p["check"]["expected_cost_per_ac"], p["reason"]))
    if rec["llm_error"]:
        out.append("  Language model problem: %s" % rec["llm_error"])
    if rec["stage"] == "planting":
        out.append("  PLAN: apply %d lb N/ac now, hold %d lb N/ac for the mid-season check (yield goal %d bu/ac)" % (
            f["apply_now_lb_ac"], f["hold_lb_ac"], f["yield_goal_bu_ac"]))
    else:
        out.append("  PLAN: apply %d lb N/ac of the held nitrogen now" % f["apply_now_lb_ac"])
    if rec["proposals"]:
        out.append("  Search with no model: %d lb N/ac, hold back %d%% ($%.2f/ac). Model's last proposal: $%.2f/ac. The model %s the plan." % (
            rec["rule_only"]["n_total_lb_ac"], round(100 * rec["rule_only"]["holdback_share"]), rec["rule_only"]["expected_cost_per_ac"],
            rec["proposals"][-1]["check"]["expected_cost_per_ac"], "changed" if f["model_changed_plan"] else "did not change"))
    picked = "a model proposal" if f["model_changed_plan"] else "search over %d plans" % rec["rule_only"]["plans_scored"]
    asked = {"deterministic": "not asked", "language_model": "asked, %d proposal(s)" % len(rec["proposals"]), "fallback": "no usable reply"}[rec["mode"]]
    out.append("  Picked by: %s | expected cost $%.2f/ac | nitrogen limits yield in %d%% of years | language model: %s | %.1f s" % (
        picked, f["check"]["expected_cost_per_ac"], round(100 * f["check"]["chance_n_limits_yield"]), asked, rec["seconds_total"]))
    return "\n".join(out)
