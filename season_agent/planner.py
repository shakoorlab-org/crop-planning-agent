"""Trusted decision logic: state, scenario check, candidate plans, selection, gate.

Everything here is deterministic. The plan is picked by wide_search over the
whole feasible set, and the language model takes no part in it.
"""
import datetime as dt

from . import physics


def to_date(s):
    return dt.datetime.strptime(s, "%Y-%m-%d").date()


def water_class(fraction):
    if fraction < 0.33:
        return "low"
    if fraction < 0.66:
        return "medium"
    return "high"


def build_state(field, params, w_start, rain, eto, today):
    """Soil-water state on `today` from recorded weather (lists starting at w_start)."""
    soil = params["soil"]
    crop = params["crops"][field["crop"]]
    taw = soil["taw_mm"]
    plant = to_date(field["planting_date"])
    i_today = (today - w_start).days
    i_plant = (plant - w_start).days
    if i_today < 1 or i_today > len(rain):
        raise ValueError("decision date %s is outside the recorded weather (%s to %s)" % (
            today, w_start, w_start + dt.timedelta(days=len(rain) - 1)))
    i0 = 0
    if field.get("previous_harvest_date"):
        i0 = max(0, (to_date(field["previous_harvest_date"]) - w_start).days)
    s0 = field.get("soil_water_start_mm", soil["start_fraction"] * taw)
    eta_so_far, etm_so_far, day = 0.0, 0.0, 0
    if i_today <= i_plant:
        storage = physics.run_fallow(s0, rain[i0:i_today], eto[i0:i_today], soil)
    else:
        at_plant = physics.run_fallow(s0, rain[i0:i_plant], eto[i0:i_plant], soil)
        r = physics.run_season(at_plant, rain[i_plant:i_today], eto[i_plant:i_today], crop, soil, 0)
        storage, eta_so_far, etm_so_far, day = r["end_storage_mm"], r["eta_mm"], r["etm_mm"], r["days"]
    frac = storage / taw
    return {
        "date": str(today), "crop": field["crop"], "day_after_planting": day,
        "days_to_planting": max(0, i_plant - i_today),
        "storage_mm": round(storage, 1), "storage_capacity_mm": taw,
        "storage_fraction": round(frac, 3), "water_class": water_class(frac),
        "eta_so_far_mm": round(eta_so_far, 1), "etm_so_far_mm": round(etm_so_far, 1),
        "rain_last_30d_mm": round(sum(rain[max(0, i_today - 30):i_today]), 1),
        "spinup_days": i_today - i0,
    }


def scenario_yields(state, field, params, clim):
    """Water-limited yield for each past weather year, played from today's state."""
    crop = params["crops"][field["crop"]]
    soil = params["soil"]
    rain_c, eto_c = clim.series(field["lat"], field["lon"])
    plant = to_date(field["planting_date"])
    ref = plant + dt.timedelta(days=state["day_after_planting"])
    remaining = crop["season_days"] - state["day_after_planting"]
    out = []
    for year in params["scenario_years"]:
        day = 28 if (ref.month == 2 and ref.day == 29) else ref.day
        i = clim.index_of(dt.date(year, ref.month, day))
        if i < 0 or i + remaining > clim.n_days:
            continue
        r = physics.run_season(state["storage_mm"], rain_c[i:i + remaining], eto_c[i:i + remaining],
                               crop, soil, state["day_after_planting"])
        out.append(physics.water_limited_yield(crop, state["eta_so_far_mm"] + r["eta_mm"]))
    if not out:
        raise ValueError("no weather scenario covers the rest of this season")
    return out


def outlook(yields):
    s = sorted(yields)
    return {"low_p10": round(physics.percentile(s, 0.10), 1), "p25": round(physics.percentile(s, 0.25), 1),
            "middle_p50": round(physics.percentile(s, 0.50), 1), "p75": round(physics.percentile(s, 0.75), 1),
            "high_p90": round(physics.percentile(s, 0.90), 1), "scenarios": len(s)}


def evaluate(n_base, n_new, held, yields, crop, crop_key, econ, pass_now=False):
    """Expected outcome of applying n_new now and keeping `held` for a later check.

    n_base is nitrogen already on the field (a sunk cost). In each weather
    scenario the held part is applied only as far as that scenario needs it,
    and only when the grain it saves is worth more than the nitrogen plus the
    extra pass over the field. pass_now charges that pass for n_new itself,
    which is the case at the mid-season decision. Every pass is charged, so a
    search cannot gain from a top-up too small to be worth the trip.
    """
    npb, credit = crop["n_per_bu"], crop.get("n_credit", 0.0)
    p_n, p_g = econ["n_price_per_lb"], econ["grain_price_per_bu"][crop_key]
    pen, pass_cost = econ["surplus_n_penalty_per_lb"], econ.get("second_pass_cost_per_ac", 0.0)
    gain_per_lb = (p_g / npb - p_n) if npb > 0 else 0.0
    now_cost = pass_cost if (pass_now and n_new > 1e-9) else 0.0
    cost = short_n = surplus_sum = applied_sum = yield_sum = 0.0
    for yw in yields:
        need = max(0.0, npb * yw - credit - n_base - n_new)
        use = min(held, need)
        if use * gain_per_lb <= pass_cost:
            use = 0.0
        total = n_base + n_new + use
        y = yw if npb <= 0 else min(yw, (total + credit) / npb)
        short = yw - y
        surplus = max(0.0, min(n_new + use, total + credit - npb * yw))
        cost += p_n * (n_new + use) + (pass_cost if use > 0.0 else 0.0) + now_cost + p_g * short + pen * surplus
        short_n += 1.0 if short > 0.5 else 0.0
        surplus_sum += surplus
        applied_sum += n_new + use
        yield_sum += y
    k = float(len(yields))
    return {"expected_cost_per_ac": round(cost / k, 2), "chance_n_limits_yield": round(short_n / k, 3),
            "unused_n_lb_ac": round(surplus_sum / k, 1), "expected_n_applied_lb_ac": round(applied_sum / k, 1),
            "expected_yield_bu_ac": round(yield_sum / k, 1)}


def limits_for(crop, params, n_base, stage, n_held=0.0):
    """Feasible action set for this decision. Nothing outside it can be executed."""
    hi = crop.get("n_bounds", [0.0, 0.0])[1]
    if stage == "planting":
        return {"n_new_max": max(0.0, hi - n_base), "holdback": params["limits"]["holdback_share"]}
    return {"n_new_max": max(0.0, min(n_held, hi - n_base)), "holdback": [0.0, 0.0], "pass_cost_applies": True}


def clamp_plan(n_total, share, lim):
    """Final gate: project a plan into the feasible set."""
    n_total = min(max(0.0, float(n_total)), lim["n_new_max"])
    share = min(max(lim["holdback"][0], float(share)), lim["holdback"][1])
    return round(n_total, 1), round(share, 2)


def violations(n_total, share, lim):
    v = 0
    if n_total < -1e-6 or n_total > lim["n_new_max"] + 1e-6:
        v += 1
    if share < lim["holdback"][0] - 1e-6 or share > lim["holdback"][1] + 1e-6:
        v += 1
    return v


def default_anchor(ol, crop, n_base, lim, stage):
    """Deterministic anchor used when the language model is absent or unreadable."""
    need = crop["n_per_bu"] * ol["middle_p50"] - crop.get("n_credit", 0.0) - n_base
    spread = (ol["p75"] - ol["p25"]) / max(ol["middle_p50"], 1.0)
    share = 0.3 if (stage == "planting" and spread > 0.3) else 0.0
    return clamp_plan(need, share, lim)


def candidates(anchor, ol, crop, n_base, lim, stage):
    """A small fixed set of plans near the anchor, plus reference plans."""
    a_n, a_h = anchor
    out = []

    def add(label, n, h):
        n, h = clamp_plan(n, h, lim)
        key = (round(n), round(h * 20))
        if key not in [c[3] for c in out]:
            out.append((label, n, h, key))

    add("anchor", a_n, a_h)
    formula = crop["n_per_bu"] * ol["middle_p50"] - crop.get("n_credit", 0.0) - n_base
    add("zero", 0.0, 0.0)
    add("formula_on_middle_outlook", formula, 0.0)
    if stage == "planting":
        add("formula_with_holdback", formula, 0.3)
        add("typical_practice", crop.get("n_typical", 0.0) - n_base, 0.0)
        shares = (-0.2, -0.1, 0.0, 0.1, 0.2)
    else:
        add("apply_all_held", lim["n_new_max"], 0.0)
        shares = (0.0,)
    for dn in (-20.0, -10.0, 0.0, 10.0, 20.0):
        for dh in shares:
            add("near_anchor", a_n + dn, a_h + dh)
    return [(c[0], c[1], c[2]) for c in out]


def score(n_total, share, n_base, yields, crop, crop_key, econ, lim):
    n_new = n_total * (1.0 - share)
    held = n_total * share
    ev = evaluate(n_base, n_new, held, yields, crop, crop_key, econ, bool(lim.get("pass_cost_applies")))
    ev["violations"] = violations(n_total, share, lim)
    return ev


def _steps(lo, hi, step):
    """Values from lo to hi in equal steps, always ending on hi."""
    out, k = [], 0
    while lo + k * step < hi - 1e-9:
        out.append(lo + k * step)
        k += 1
    out.append(hi)
    return out


def wide_search(n_base, yields, crop, crop_key, econ, lim, n_step=1.0, share_step=0.05):
    """Pick the plan by scoring the whole feasible set. No language model is involved.

    1. A coarse pass scores every nitrogen rate from zero to the limit in
       n_step, at every hold-back share in share_step.
    2. For each of those shares, the rate is refined around that share's best.
    3. Both numbers are refined around the best plan found so far, down to the
       gate's own resolution (0.1 lb/ac and 1% hold-back at the default steps).
    Plans that cost the same to the cent tie. A tie goes to less nitrogen, then
    to less hold-back.
    """
    seen = {}

    def consider(n, h):
        n, h = clamp_plan(n, h, lim)
        if (n, h) not in seen:
            seen[(n, h)] = score(n, h, n_base, yields, crop, crop_key, econ, lim)

    def rank(k):
        return (seen[k]["violations"], seen[k]["expected_cost_per_ac"], k[0], k[1])

    lo_h, hi_h = lim["holdback"]
    n_max = lim["n_new_max"]
    shares = [clamp_plan(0.0, h, lim)[1] for h in _steps(lo_h, hi_h, share_step)]
    for h in shares:
        for n in _steps(0.0, n_max, n_step):
            consider(n, h)
    for h in shares:
        n0 = min([k for k in seen if k[1] == h], key=rank)[0]
        for n in _steps(max(0.0, n0 - n_step), min(n_max, n0 + n_step), n_step / 10.0):
            consider(n, h)
    n1, h1 = min(seen, key=rank)
    for h in _steps(max(lo_h, h1 - share_step), min(hi_h, h1 + share_step), share_step / 5.0):
        for n in _steps(max(0.0, n1 - n_step), min(n_max, n1 + n_step), n_step / 10.0):
            consider(n, h)
    n2, h2 = min(seen, key=rank)
    return {"label": "wide_search", "n_total_lb_ac": n2, "holdback_share": h2, "check": seen[(n2, h2)], "plans_scored": len(seen)}


def select(cands, n_base, yields, crop, crop_key, econ, lim):
    """Pick the plan with no limit broken and the lowest expected cost."""
    scored = []
    for label, n, h in cands:
        ev = score(n, h, n_base, yields, crop, crop_key, econ, lim)
        scored.append({"label": label, "n_total_lb_ac": n, "holdback_share": h, "check": ev})
    scored.sort(key=lambda c: (c["check"]["violations"], c["check"]["expected_cost_per_ac"], c["n_total_lb_ac"]))
    return scored[0], scored
