"""Unit tests for the trusted parts of the agent. Standard library only.

Run from the agent folder:  python3 -m unittest discover -s tests -v
"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from season_agent import agent, llm, physics, planner, store  # noqa: E402

CROP = {"season_days": 100, "stage_fractions": [0.2, 0.3, 0.3, 0.2], "kc": [0.3, 1.0, 0.5], "depletion_p": 0.5,
        "n_per_bu": 1.6, "n_credit": 40.0, "n_bounds": [5.0, 130.0], "n_typical": 70.0,
        "yield_intercept": -20.0, "yield_slope_per_mm": 0.2, "yield_cap": 160.0}
SOIL = {"taw_mm": 300.0, "kc_fallow": 0.4, "curve_number": 80, "start_fraction": 0.5}
ECON = {"n_price_per_lb": 0.55, "grain_price_per_bu": {"sorghum": 4.2}, "surplus_n_penalty_per_lb": 0.15, "second_pass_cost_per_ac": 8.0}
PARAMS = {"soil": SOIL, "crops": {"sorghum": CROP}, "economics": ECON, "scenario_years": [2005],
          "limits": {"max_revisions": 3, "holdback_share": [0.0, 0.5]}}


class FakeClient(object):
    """Stands in for the language model and returns scripted replies."""
    model = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def chat(self, messages):
        self.calls += 1
        return (self.replies.pop(0) if self.replies else None), 0.01, None


class FakeClim(object):
    n_days = 400

    def series(self, lat, lon):
        return [2.0] * 400, [6.0] * 400

    def index_of(self, date):
        return 0


class Physics(unittest.TestCase):
    def test_kc_curve_shape(self):
        self.assertAlmostEqual(physics.kc_for_day(CROP, 0, 0.4), 0.3)
        self.assertAlmostEqual(physics.kc_for_day(CROP, 60, 0.4), 1.0)
        self.assertAlmostEqual(physics.kc_for_day(CROP, 35, 0.4), 0.3 + 0.7 * 0.5)
        self.assertAlmostEqual(physics.kc_for_day(CROP, 100, 0.4), 0.4)
        self.assertAlmostEqual(physics.kc_for_day(CROP, -1, 0.4), 0.4)

    def test_runoff(self):
        self.assertEqual(physics.runoff_mm(5.0, 80), 0.0)
        self.assertAlmostEqual(physics.runoff_mm(50.0, 80), (50 - 12.7) ** 2 / (50 + 50.8), places=3)

    def test_water_balance_closes(self):
        s, total_in, total_out = 150.0, 0.0, 0.0
        for d in range(100):
            rain = 30.0 if d % 10 == 0 else 0.0
            new, eta, _etm, drain = physics.step(s, rain, 6.0, physics.kc_for_day(CROP, d, 0.4), 0.5, True, SOIL)
            total_in += rain - physics.runoff_mm(rain, 80)
            total_out += eta + drain
            self.assertTrue(0.0 <= new <= SOIL["taw_mm"])
            s = new
        self.assertAlmostEqual(150.0 + total_in - total_out, s, places=6)

    def test_dry_soil_cuts_water_use(self):
        wet = physics.run_season(300.0, [0.0] * 100, [6.0] * 100, CROP, SOIL)
        dry = physics.run_season(40.0, [0.0] * 100, [6.0] * 100, CROP, SOIL)
        self.assertGreater(wet["eta_mm"], dry["eta_mm"])
        self.assertLessEqual(dry["eta_mm"], 40.0 + 1e-6)

    def test_yield_functions(self):
        self.assertEqual(physics.water_limited_yield(CROP, 50.0), 0.0)
        self.assertAlmostEqual(physics.water_limited_yield(CROP, 500.0), 80.0)
        self.assertEqual(physics.water_limited_yield(CROP, 5000.0), 160.0)
        self.assertAlmostEqual(physics.nitrogen_limited_yield(CROP, 40.0, 40.0), 50.0)


class Planner(unittest.TestCase):
    def test_gate_clamps_everything(self):
        lim = planner.limits_for(CROP, PARAMS, 20.0, "planting")
        self.assertEqual(lim["n_new_max"], 110.0)
        self.assertEqual(planner.clamp_plan(9999, 0.9, lim), (110.0, 0.5))
        self.assertEqual(planner.clamp_plan(-50, -1, lim), (0.0, 0.0))

    def test_more_nitrogen_than_needed_costs_more(self):
        yields = [50.0, 60.0, 70.0]
        lim = planner.limits_for(CROP, PARAMS, 0.0, "planting")
        need = planner.score(72.0, 0.0, 0.0, yields, CROP, "sorghum", ECON, lim)
        over = planner.score(130.0, 0.0, 0.0, yields, CROP, "sorghum", ECON, lim)
        self.assertLess(need["expected_cost_per_ac"], over["expected_cost_per_ac"])
        self.assertEqual(over["chance_n_limits_yield"], 0.0)

    def test_selection_never_breaks_a_limit(self):
        ol = planner.outlook([50.0, 60.0, 70.0])
        lim = planner.limits_for(CROP, PARAMS, 0.0, "planting")
        cands = planner.candidates((500.0, 0.9), ol, CROP, 0.0, lim, "planting")
        best, scored = planner.select(cands, 0.0, [50.0, 60.0, 70.0], CROP, "sorghum", ECON, lim)
        self.assertEqual(best["check"]["violations"], 0)
        self.assertTrue(all(c["n_total_lb_ac"] <= lim["n_new_max"] for c in scored))


class Search(unittest.TestCase):
    YIELDS = [38.0, 50.0, 55.0, 60.0, 64.0, 70.0, 83.0]

    def test_search_is_never_dearer_than_the_narrow_rule(self):
        for n_base in (0.0, 30.0):
            lim = planner.limits_for(CROP, PARAMS, n_base, "planting")
            ol = planner.outlook(self.YIELDS)
            anchor = planner.default_anchor(ol, CROP, n_base, lim, "planting")
            narrow, scored = planner.select(planner.candidates(anchor, ol, CROP, n_base, lim, "planting"),
                                            n_base, self.YIELDS, CROP, "sorghum", ECON, lim)
            wide = planner.wide_search(n_base, self.YIELDS, CROP, "sorghum", ECON, lim)
            self.assertLessEqual(wide["check"]["expected_cost_per_ac"], narrow["check"]["expected_cost_per_ac"])
            for c in scored:
                self.assertLessEqual(wide["check"]["expected_cost_per_ac"], c["check"]["expected_cost_per_ac"] + 0.011)

    def test_search_stays_inside_the_limits(self):
        lim = planner.limits_for(CROP, PARAMS, 100.0, "planting")
        wide = planner.wide_search(100.0, self.YIELDS, CROP, "sorghum", ECON, lim)
        self.assertEqual(wide["check"]["violations"], 0)
        self.assertLessEqual(wide["n_total_lb_ac"], 30.0)
        self.assertTrue(0.0 <= wide["holdback_share"] <= 0.5)
        mid = planner.limits_for(CROP, PARAMS, 40.0, "midseason", 25.0)
        wide = planner.wide_search(40.0, self.YIELDS, CROP, "sorghum", ECON, mid)
        self.assertLessEqual(wide["n_total_lb_ac"], 25.0)
        self.assertEqual(wide["holdback_share"], 0.0)

    def test_search_finds_the_known_best_rate(self):
        # One weather outcome, so the best plan is to meet that yield's need exactly, with nothing held back.
        lim = planner.limits_for(CROP, PARAMS, 0.0, "planting")
        wide = planner.wide_search(0.0, [60.5], CROP, "sorghum", ECON, lim)
        self.assertAlmostEqual(wide["n_total_lb_ac"], 1.6 * 60.5 - 40.0, places=1)
        self.assertEqual(wide["holdback_share"], 0.0)

    def test_no_free_top_up(self):
        # Holding back a sliver must not beat applying it up front: a top-up too small to pay for the pass is skipped.
        lim = planner.limits_for(CROP, PARAMS, 0.0, "planting")
        exact = planner.score(56.8, 0.0, 0.0, [60.5], CROP, "sorghum", ECON, lim)
        sliver = planner.score(62.0, 0.09, 0.0, [60.5], CROP, "sorghum", ECON, lim)
        self.assertGreater(sliver["expected_cost_per_ac"], exact["expected_cost_per_ac"])
        big = planner.score(56.8, 0.5, 0.0, [60.5], CROP, "sorghum", ECON, lim)
        self.assertAlmostEqual(big["expected_cost_per_ac"], exact["expected_cost_per_ac"] + 8.0, places=2)

    def test_mid_season_application_pays_for_the_pass(self):
        mid = planner.limits_for(CROP, PARAMS, 40.0, "midseason", 25.0)
        none = planner.score(0.0, 0.0, 40.0, [50.0], CROP, "sorghum", ECON, mid)
        some = planner.score(10.0, 0.0, 40.0, [50.0], CROP, "sorghum", ECON, mid)
        self.assertEqual(none["expected_cost_per_ac"], 0.0)
        self.assertAlmostEqual(some["expected_cost_per_ac"], 8.0 + 10 * 0.55 + 10 * 0.15, places=2)

    def test_search_handles_a_crop_with_no_room_left(self):
        lim = planner.limits_for(CROP, PARAMS, 130.0, "planting")
        wide = planner.wide_search(130.0, self.YIELDS, CROP, "sorghum", ECON, lim)
        self.assertEqual((wide["n_total_lb_ac"], wide["holdback_share"]), (0.0, 0.0))


class Loop(unittest.TestCase):
    FIELD = {"name": "t", "lat": 38.0, "lon": -100.0, "crop": "sorghum", "planting_date": "2025-06-01", "n_applied_lb_ac": 0}

    def run_decision(self, client):
        import datetime as dt
        return agent.decide(self.FIELD, PARAMS, dt.date(2025, 1, 1), [1.0] * 365, [4.0] * 365, FakeClim(),
                            dt.date(2025, 6, 1), "planting", client, None)

    def test_deterministic_path(self):
        rec = self.run_decision(None)
        self.assertEqual(rec["mode"], "deterministic")
        self.assertLessEqual(rec["final"]["n_total_lb_ac"], rec["limits"]["n_new_max"])

    def test_wild_proposal_cannot_leave_the_limits(self):
        rec = self.run_decision(FakeClient(['{"n_total_lb_ac": 100000, "holdback_share": 5, "reason": "x"}'] * 3))
        self.assertEqual(rec["mode"], "language_model")
        self.assertEqual(rec["proposals"][0]["raw_n_lb_ac"], 100000.0)
        self.assertLessEqual(rec["final"]["n_total_lb_ac"], rec["limits"]["n_new_max"])
        self.assertLessEqual(rec["final"]["holdback_share"], 0.5)

    def test_unreadable_reply_falls_back(self):
        rec = self.run_decision(FakeClient(["I think you should apply a lot"]))
        self.assertEqual(rec["mode"], "fallback")
        self.assertEqual(rec["proposals"], [])
        self.assertIsNotNone(rec["llm_error"])

    def test_round_limit_and_early_stop(self):
        same = '{"n_total_lb_ac": 60, "holdback_share": 0.2, "reason": "x"}'
        c = FakeClient([same, same, same])
        self.run_decision(c)
        self.assertEqual(c.calls, 2)
        c = FakeClient(['{"n_total_lb_ac": %d, "holdback_share": 0.2, "reason": "x"}' % n for n in (90, 70, 50, 30, 10)])
        self.run_decision(c)
        self.assertEqual(c.calls, 3)

    def test_poor_anchor_cannot_make_the_plan_worse(self):
        rule = self.run_decision(None)
        rec = self.run_decision(FakeClient(['{"n_total_lb_ac": 0, "holdback_share": 0, "reason": "x"}'] * 3))
        self.assertEqual(rec["mode"], "language_model")
        self.assertLessEqual(rec["final"]["check"]["expected_cost_per_ac"], rule["final"]["check"]["expected_cost_per_ac"])

    def test_search_picks_the_plan_and_the_model_is_only_scored(self):
        rule = self.run_decision(None)
        rec = self.run_decision(FakeClient(['{"n_total_lb_ac": 20, "holdback_share": 0.5, "reason": "x"}'] * 3))
        self.assertEqual(rec["selector"], "wide_search")
        self.assertEqual(rec["final"]["chosen_from"], "wide_search")
        self.assertFalse(rec["final"]["model_changed_plan"])
        self.assertEqual(rec["final"]["n_total_lb_ac"], rule["final"]["n_total_lb_ac"])
        self.assertEqual(rec["final"]["holdback_share"], rule["final"]["holdback_share"])
        self.assertEqual(len(rec["proposals"]), 2)
        self.assertGreater(rec["final"]["model_gap_per_ac"], 0.0)
        self.assertLessEqual(rec["final"]["check"]["expected_cost_per_ac"], rec["narrow_rule"]["expected_cost_per_ac"])

    def test_a_cheaper_model_proposal_is_taken(self):
        # A deliberately coarse search misses the best plan, and the model proposes it.
        yields = Search.YIELDS
        state = {"date": "planting", "crop": "sorghum", "day_after_planting": 0, "storage_mm": 150.0,
                 "storage_capacity_mm": 300.0, "storage_fraction": 0.5, "water_class": "middle"}
        field = {"name": "t", "crop": "sorghum", "n_applied_lb_ac": 0}
        fine = agent.decide_core(state, yields, field, PARAMS, "planting")["final"]
        coarse = dict(PARAMS, limits=dict(PARAMS["limits"], search_n_step_lb=47.0, search_share_step=0.5))
        alone = agent.decide_core(state, yields, field, coarse, "planting")["final"]
        self.assertGreater(alone["check"]["expected_cost_per_ac"], fine["check"]["expected_cost_per_ac"] + 0.01)
        reply = '{"n_total_lb_ac": %s, "holdback_share": %s, "reason": "x"}' % (fine["n_total_lb_ac"], fine["holdback_share"])
        rec = agent.decide_core(state, yields, field, coarse, "planting", FakeClient([reply] * 3))
        self.assertTrue(rec["final"]["model_changed_plan"])
        self.assertEqual(rec["final"]["chosen_from"], "model_proposal_1")
        self.assertEqual(rec["final"]["check"]["expected_cost_per_ac"], fine["check"]["expected_cost_per_ac"])

    def test_rounded_messages_hide_the_exact_numbers(self):
        state = {"crop": "sorghum", "day_after_planting": 0, "storage_mm": 253.4, "storage_capacity_mm": 350.0,
                 "storage_fraction": 0.724, "water_class": "high"}
        ol = {"scenarios": 15, "low_p10": 53.2, "middle_p50": 72.6, "high_p90": 86.1}
        lim = planner.limits_for(CROP, PARAMS, 0.0, "planting")
        full = agent._prompt(state, ol, CROP, lim, 0.0, "planting", [], 0.0, 0)
        self.assertIn("253 of 350 mm", full)
        self.assertIn("low 53, middle 72, high 86", full)
        l1 = agent._prompt(state, ol, CROP, lim, 0.0, "planting", [], 0.0, 1)
        self.assertIn("about 250 of 350 mm", l1)
        self.assertIn("low about 55, middle about 75, high about 85", l1)
        l2 = agent._prompt(state, ol, CROP, lim, 0.0, "planting", [], 0.0, 2)
        self.assertNotIn("mm", l2)
        self.assertIn("low about 50, middle about 70, high about 90", l2)
        l3 = agent._prompt(state, ol, CROP, lim, 0.0, "planting", [], 0.0, 3)
        self.assertIn("about 70 bu/ac", l3)
        for text in (l1, l2, l3):
            self.assertNotIn("253", text)
            self.assertNotIn("72,", text)

    def test_parse_fields(self):
        self.assertIsNone(llm.parse_fields('{"n_total_lb_ac": "abc"}', ["n_total_lb_ac"]))
        self.assertEqual(llm.parse_fields('noise {"apply_lb_ac": 12} noise', ["apply_lb_ac"])["apply_lb_ac"], 12.0)


class Store(unittest.TestCase):
    def test_log_chain_detects_edits(self):
        path = os.path.join(tempfile.mkdtemp(), "d.jsonl")
        log = store.DecisionLog(path)
        for i in range(3):
            log.append({"kind": "decision", "value": i})
        self.assertEqual(log.verify(), (True, 3, None))
        lines = open(path).read().splitlines()
        rec = json.loads(lines[1])
        rec["value"] = 99
        lines[1] = json.dumps(rec, sort_keys=True, separators=(",", ":"))
        open(path, "w").write("\n".join(lines) + "\n")
        ok, _n, bad = log.verify()
        self.assertFalse(ok)
        self.assertEqual(bad, 2)

    def test_lessons_need_recurring_evidence(self):
        path = os.path.join(tempfile.mkdtemp(), "l.json")
        les = store.Lessons(path)

        def rec(first, final):
            return {"kind": "decision", "stage": "planting", "state": {"crop": "sorghum", "water_class": "low"},
                    "proposals": [{"n_total_lb_ac": first}], "final": {"n_total_lb_ac": final}}
        self.assertEqual(les.learn([rec(90, 60), rec(88, 60)]), [])
        changed = les.learn([rec(90, 60), rec(88, 60), rec(95, 62)])
        self.assertEqual(len(changed), 1)
        self.assertIn("Start lower", changed[0]["text"])
        self.assertEqual(les.for_context("sorghum", "low", "planting"), [changed[0]["text"]])
        self.assertEqual(les.for_context("sorghum", "high", "planting"), [])


if __name__ == "__main__":
    unittest.main()
