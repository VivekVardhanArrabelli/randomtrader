"""Run with python3 -I -B study/test_pilot.py. All journals are temporary."""
import ast
import importlib.util
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import timezone
from pathlib import Path

spec = importlib.util.spec_from_file_location("pilot", Path(__file__).with_name("pilot.py"))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
D1, D2, *_ = p.SESSIONS


def packet(days, close=101):
    def bar(day, sym):
        return {
            "symbol": sym, "timestamp": p.et(day, 0).astimezone(timezone.utc).isoformat(),
            "open": 100, "low": min(close, 99), "high": max(close, 102),
            "close": close, "volume": 1234,
        }
    return {
        "tool": "get_stock_bars",
        "request": {"feed": "iex", "symbols": list(p.SYMBOLS), "timeframe": "1Day",
                    "start": p.et(days[0], 0).isoformat(), "sort": "asc",
                    "end": p.et(days[-1], 23, 59).replace(second=59).isoformat()},
        "bars": {s: [bar(d, s) for d in days] for s in p.SYMBOLS},
    }


class PilotTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "trial"
        self.when = p.et(D1, 7)
        self.seed = {"day": D1, "payload": packet(p.HISTORY)}
        self.initial = self.call("seed", **self.seed)

    def call(self, cmd, **kw):
        return p.run(cmd, kw, self.root, lambda: self.when.astimezone(timezone.utc))

    def pick(self, day=D1, action="expose", **changes):
        args = dict(day=day, basis=self.call("brief")["basis"], action=action, p_pct=54,
                    case="Demand persists.", rival="Demand evaporates.",
                    test="Next net return is negative.")
        return dict(args, **changes)

    def settle(self, day=D1, close=101):
        self.when = p.et(day, 20, 30)
        return self.call("settle", day=day, payload=packet([day], close))

    def test_immutable_forecast_and_replay(self):
        args = self.pick()
        locked = self.call("lock", **args)
        self.assertEqual(self.call("status"), locked)
        for cmd, kw in [("lock", args), ("brief", {}), ("seed", self.seed)]:
            with self.assertRaises((ValueError, FileExistsError)):
                self.call(cmd, **kw)
        self.assertEqual(self.call("status"), locked)
        self.assertEqual(locked["balances_and_scores"]["paper_cents"], 200000)
        done = self.settle()
        self.assertEqual(self.call("status"), done)
        self.assertEqual(done["balances_and_scores"]["net_cents"], 179)
        self.assertEqual(done["balances_and_scores"]["net_at_double_cost_cents"], 159)
        self.assertEqual(done["balances_and_scores"]["brier"], 0.2116)
        self.assertIsNone(done["balances_and_scores"]["timing"])
        self.assertEqual(self.call("brief")["prior_sessions"][-1]["day"], D1)
        with self.assertRaises(ValueError):
            self.settle()

    def test_conflicting_simultaneous_calls(self):
        args = self.pick()

        def once(action):
            try:
                self.call("lock", **dict(args, action=action))
                return True
            except ValueError:
                return False

        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(sum(pool.map(once, ["cash", "expose"])), 1)
        self.assertEqual(self.call("status")["step"], "locked")

    def test_no_late_decision_or_early_mark(self):
        args = self.pick()
        self.when = p.et(D1, 9)
        self.assertEqual(self.call("status")["step"], "cutoff_passed")
        with self.assertRaises(ValueError):
            self.call("lock", **args)
        self.when = p.et(D1, 20, 29)
        with self.assertRaises(ValueError):
            self.call("settle", day=D1, payload=packet([D1]))
        self.when = p.et(D1, 20, 30)
        self.assertEqual(self.call("status")["step"], "settle_miss")
        s = self.settle()["balances_and_scores"]
        self.assertEqual((s["misses"], s["forecasts"], s["paper_cents"]), (1, 0, 200000))
        self.assertEqual(s["every_day_cents"], 200179)
        self.assertIsNone(s["brier"])
        with self.assertRaises(ValueError):
            self.call("lock", **dict(args, day=D2))

    def test_invalid_decisions(self):
        for bad in (dict(day=D2), dict(action="short"), dict(p_pct=True), dict(p_pct=101),
                    dict(case=""), dict(rival=""), dict(test=""), dict(basis="stale")):
            with self.assertRaises(ValueError):
                self.call("lock", **self.pick(**bad))
        self.assertEqual(self.call("status"), self.initial)

    def test_wrong_bars_never_substitute_for_missing_data(self):
        self.call("lock", **self.pick())
        self.when = p.et(D1, 21)
        before = self.call("status")
        for edit in [
            lambda x: x["bars"]["IWM"].clear(),
            lambda x: x["bars"]["QQQ"].append(x["bars"]["QQQ"][0]),
            lambda x: x["request"].update(feed="sip"),
            lambda x: x["request"].update(timeframe="5Min"),
            lambda x: x["bars"]["SPY"][0].update(symbol="QQQ"),
            lambda x: x["bars"]["SPY"][0].update(timestamp=p.et(D2, 0).isoformat()),
            lambda x: x["bars"]["SPY"][0].update(close=0),
            lambda x: x["bars"]["SPY"][0].update(close=float("nan")),
            lambda x: x["bars"]["SPY"][0].update(high=97),
            lambda x: x["bars"]["SPY"][0].update(volume=0),
        ]:
            payload = packet([D1])
            edit(payload)
            with self.assertRaises(ValueError):
                self.call("settle", day=D1, payload=payload)
        self.assertEqual(before, self.call("status"))
        with self.assertRaises(ValueError):
            p.checked_bars(packet(p.HISTORY + (D1,)), p.HISTORY)
        with self.assertRaises(ValueError):
            p.unique([("price", 1), ("price", 2)])

    def test_cash_still_scored_exact_timing_and_costs(self):
        for day, action, price in zip(p.SESSIONS, ("cash", "expose", "cash"), (99, 101, 101)):
            self.call("lock", **self.pick(day, action, p_pct=50))
            s = self.settle(day, price)["balances_and_scores"]
        self.assertEqual(s["brier"], 0.25)
        self.assertEqual((s["net_cents"], s["every_day_cents"]), (179, 200138))
        self.assertEqual(s["timing"], {"same_count_subsets": 3, "at_least_as_good": 2,
                                       "mean_net_cents": 46.0, "above_mean_cents": 133.0})

    def test_repeat_uses_only_prior_bar_and_report_is_reproducible(self):
        self.call("lock", **self.pick(action="cash"))
        first = self.settle(close=99)
        self.assertEqual(first["outcomes"][0]["repeat"], "expose")
        self.call("lock", **self.pick(day=D2))
        second = self.settle(D2, 101)
        self.assertEqual(second["outcomes"][1]["repeat"], "cash")
        scores = second["balances_and_scores"]
        self.assertEqual(scores["disagreements"], 2)
        self.assertEqual(scores["vs_repeat_cents"], 399)
        report = self.call("report")
        self.assertEqual(report + "\n", (self.root / "JOURNAL.md").read_text())
        self.assertIn("1 did at least as well", report)
        self.assertIn(second["head"], report)

    def test_small_positive_move_can_lose_to_costs(self):
        self.call("lock", **self.pick(p_pct=0))
        s = self.settle(close=100.10)["balances_and_scores"]
        self.assertEqual(s["net_cents"], -1)
        self.assertEqual(s["brier"], 0)

    def test_weekend_catch_up_cannot_backfill_decisions(self):
        self.when = p.et(D2, 21)
        first = self.call("settle", day=D1, payload=packet([D1]))
        self.assertEqual(first["step"], "settle_miss")
        with self.assertRaises(ValueError):
            self.call("brief")
        second = self.call("settle", day=D2, payload=packet([D2]))
        self.assertEqual(second["balances_and_scores"]["misses"], 2)
        self.assertEqual(second["step"], "forecast")
        self.assertEqual(self.call("brief")["prior_sessions"][-1]["day"], D2)

    def test_nine_extreme_losses_no_replenishment_then_stop(self):
        for day in p.SESSIONS:
            self.call("lock", **self.pick(day))
            end = self.settle(day, 0.000001)
        self.assertEqual(end["step"], "finished")
        self.assertEqual(end["balances_and_scores"]["paper_cents"], 20000)
        self.assertIsNone(end["balances_and_scores"]["timing"])
        with self.assertRaises(ValueError):
            self.call("brief")
        with self.assertRaises(ValueError):
            self.settle(p.SESSIONS[-1])

    def test_tail_loss_and_edit_detected(self):
        self.call("lock", **self.pick())
        last = self.root / "001.json"
        body = json.loads(last.read_text())
        last.unlink()
        with self.assertRaises(ValueError):
            self.call("status")
        body["action"] = "cash"
        last.write_text(json.dumps(body))
        with self.assertRaises(ValueError):
            self.call("status")

    def test_changed_rules_clock_and_missing_journal_stop(self):
        original = p.RULES
        try:
            p.RULES = "changed"
            with self.assertRaises(ValueError):
                self.call("status")
        finally:
            p.RULES = original
        self.when = p.et(D1, 6)
        with self.assertRaises(ValueError):
            self.call("status")
        self.root = self.root.parent / "empty"
        with self.assertRaises(ValueError):
            self.call("status")
        self.assertFalse(self.root.exists())

    def test_import_boundary(self):
        code = ast.parse(Path(p.__file__).read_text())
        allowed = {"__future__", "argparse", "contextlib", "datetime", "decimal",
                   "fcntl", "hashlib", "itertools", "json", "os", "pathlib", "sys", "zoneinfo"}
        for node in ast.walk(code):
            if isinstance(node, ast.Import):
                self.assertTrue(all(n.name in allowed for n in node.names))
            if isinstance(node, ast.ImportFrom):
                self.assertIn(node.module, allowed)


if __name__ == "__main__":
    unittest.main()
