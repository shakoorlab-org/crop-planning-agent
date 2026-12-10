"""Frozen physical model: daily soil-water bucket and water-to-yield function.

Standard library only, and written for Python 3.6 so it runs on small field computers.
Every number the model uses comes from the parameter file (params/model.json).
Nothing in this module can be changed by the language model or by stored lessons.

Units: water in mm, yield in bu/ac, nitrogen in lb/ac, dates as day indexes.
"""
import math


def kc_for_day(crop, days_after_planting, kc_fallow):
    """Crop coefficient on a given day after planting (FAO-56 four-stage curve).

    crop is one entry of params["crops"]. Outside the season the fallow
    coefficient applies.
    """
    length = crop["season_days"]
    d = days_after_planting
    if d < 0 or d >= length:
        return kc_fallow
    f_ini, f_dev, f_mid, _f_late = crop["stage_fractions"]
    k_ini, k_mid, k_end = crop["kc"]
    x = d / float(length)
    if x < f_ini:
        return k_ini
    if x < f_ini + f_dev:
        return k_ini + (k_mid - k_ini) * (x - f_ini) / f_dev
    if x < f_ini + f_dev + f_mid:
        return k_mid
    f_late = 1.0 - (f_ini + f_dev + f_mid)
    return k_mid + (k_end - k_mid) * (x - f_ini - f_dev - f_mid) / f_late


def runoff_mm(rain, curve_number):
    """Surface runoff from one day's rain (SCS curve number method)."""
    if rain <= 0.0:
        return 0.0
    s_max = 25400.0 / curve_number - 254.0
    ia = 0.2 * s_max
    if rain <= ia:
        return 0.0
    return (rain - ia) ** 2 / (rain + 0.8 * s_max)


def step(storage, rain, eto, kc, depletion_p, in_season, soil):
    """Advance the bucket by one day.

    storage is plant-available water in the root zone (0 .. soil["taw_mm"]).
    Returns (new_storage, actual_et, potential_et, drainage).
    """
    taw = soil["taw_mm"]
    pe = rain - runoff_mm(rain, soil["curve_number"])
    etm = kc * eto
    if in_season:
        threshold = (1.0 - depletion_p) * taw
        ks = 1.0 if storage >= threshold else storage / threshold
    else:
        ks = storage / taw
    eta = min(ks * etm, storage + pe)
    if eta < 0.0:
        eta = 0.0
    s = storage + pe - eta
    drain = 0.0
    if s > taw:
        drain = s - taw
        s = taw
    return s, eta, etm, drain


def run_fallow(storage, rain_series, eto_series, soil):
    """Run the bucket over a period with no crop. Returns the final storage."""
    kc = soil["kc_fallow"]
    s = storage
    for rain, eto in zip(rain_series, eto_series):
        s, _eta, _etm, _dr = step(s, rain, eto, kc, 0.0, False, soil)
    return s


def run_season(storage, rain_series, eto_series, crop, soil, start_day=0):
    """Run the bucket through a crop season from day `start_day` after planting.

    rain_series and eto_series start at `start_day` and should reach the end of
    the season. Returns a dict with the season totals and the final storage.
    """
    s = storage
    eta_sum = 0.0
    etm_sum = 0.0
    drain_sum = 0.0
    n = 0
    remaining = crop["season_days"] - start_day
    for rain, eto in zip(rain_series, eto_series):
        if n >= remaining:
            break
        kc = kc_for_day(crop, start_day + n, soil["kc_fallow"])
        s, eta, etm, dr = step(s, rain, eto, kc, crop["depletion_p"], True, soil)
        eta_sum += eta
        etm_sum += etm
        drain_sum += dr
        n += 1
    return {"eta_mm": eta_sum, "etm_mm": etm_sum, "drain_mm": drain_sum,
            "end_storage_mm": s, "days": n}


def water_limited_yield(crop, eta_mm):
    """Yield the season's water can support (bu/ac), from actual crop water use."""
    y = crop["yield_intercept"] + crop["yield_slope_per_mm"] * eta_mm
    if y < 0.0:
        return 0.0
    return min(y, crop["yield_cap"])


def nitrogen_limited_yield(crop, n_applied, n_credit):
    """Yield the nitrogen supply can support (bu/ac)."""
    if crop["n_per_bu"] <= 0.0:
        return float("inf")
    return max(0.0, (n_applied + n_credit) / crop["n_per_bu"])


def percentile(sorted_values, q):
    """Linear-interpolated percentile of an already sorted list (q in 0..1)."""
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)
