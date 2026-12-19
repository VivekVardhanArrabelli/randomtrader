"""Offline tests with synthetic observations. No market access or real ledger writes."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("market", Path(__file__).with_name("market.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

NAMES = {"SPY": ("Index ETF", True), "TEST": ("Example Common Stock", False)}
FIRST = m.TRIAL[0]


def bar(close, volume=2_000_000):
    return [100, max(101, close+.1), min(99, close), close, volume, 5000]


def sample(days, close=103):
    return {
        "days": days, "feed": "sip", "timeframe": "1Day",
        "start": days[0]+"T00:00:00-05:00", "end": days[-1]+"T23:59:59-05:00",
        "rows": [["SPY", [[i, *bar(100)] for i in range(len(days))]],
                 ["TEST", [[i, *(bar(101) if i < len(days)-1 else bar(close, 4_000_000))]
                           for i in range(len(days))]]],
    }


class Market(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        fake = patch.object(m, "listings", return_value=NAMES)
        fake.start()
        self.addCleanup(fake.stop)
        self.when = m.at(m.START[-1], 22)
        self.initial = self.write(sample(m.START))
        self.run_cmd("start")
        b = self.run_cmd("brief")
        self.assertEqual([r["ticker"] for r in b["shortlist"]], ["TEST"])
        self.pick = dict(day=FIRST, basis=b["basis"], ticker="TEST", size="full",
                         case="This is a synthetic case.", rival="This could be noise.",
                         test="Compare at the close.")

    def write(self, packet):
        p = self.root / "inbox" / packet["days"][-1] / "000.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(m.encode(packet))
        return p

    def run_cmd(self, cmd, **kw):
        return m.run(cmd, kw, self.root, lambda: self.when)

    def test_full_budget_and_no_overdraft(self):
        result = self.run_cmd("lock", **self.pick)
        self.assertEqual(result["pending"]["stake"], 200_000)
        self.assertEqual(self.run_cmd("status")["head"], result["head"])
        for cmd, args in [("start", {}), ("lock", self.pick), ("plan", {}),
                          ("settle", {"day": FIRST})]:
            with self.assertRaises(ValueError):
                self.run_cmd(cmd, **args)
        self.when = m.at(FIRST, 21)
        self.write(sample([FIRST], 98))
        self.assertEqual(self.run_cmd("plan")["days"], [FIRST])
        self.run_cmd("settle", day=FIRST)
        state = self.run_cmd("status")
        self.assertEqual(state["balance"], 200000*98*9990//(100*10010))
        self.assertEqual(state["outcomes"][0]["spy_net"], -400)
        self.assertLess(state["outcomes"][0]["stress"], state["outcomes"][0]["net"])
        self.assertEqual((self.root/"MARKET.md").read_text(), self.run_cmd("report"))
        with self.assertRaises(ValueError):
            self.run_cmd("settle", day=FIRST)
        for balance in [state["balance"], 210_000]:
            state.update(candidates=["TEST"], balance=balance)
            pick = dict(self.pick, basis=state["head"])
            correct = m.select(state["next"], self.when, state, pick)
            self.assertEqual(correct["stake"], min(200_000, balance))

    def test_no_leverage_or_outside_symbol(self):
        for kw in (dict(ticker="SPY"), dict(ticker="CASH"), dict(size="cash"),
                   dict(basis="stale"), dict(day=m.TRIAL[1]), dict(test="")):
            with self.assertRaises(ValueError):
                self.run_cmd("lock", **dict(self.pick, **kw))
        with self.assertRaises(ValueError):
            m.net(m.BANK+1, bar(120))
        with self.assertRaises(ValueError):
            m.net(-1, bar(120))
        self.assertEqual(m.net(m.BANK, bar(0.000001)), -m.BANK)
        self.assertEqual(m.net(m.BANK, bar(100.1)), -200)

    def test_missing_selected_symbol(self):
        self.run_cmd("lock", **self.pick)
        self.when = m.at(FIRST, 21)
        with self.assertRaises(FileNotFoundError):
            self.run_cmd("settle", day=FIRST)
        day = sample([FIRST])
        day["rows"][1][1].clear()
        self.write(day)
        with self.assertRaises(ValueError):
            self.run_cmd("settle", day=FIRST)
        self.assertEqual(self.run_cmd("status")["balance"], m.BANK)
        with self.assertRaises(ValueError):
            m.outcome({"ticker": "TEST", "stake": m.BANK}, ["TEST"],
                      {"TEST": [None], "SPY": [bar(101)]}, m.BANK)

    def test_coverage_and_dates(self):
        for key, val in [("days", [FIRST]), ("feed", "iex"), ("rows", []),
                         ("timeframe", "1Min"), ("end", "2027-01-01")]:
            with self.assertRaises(ValueError):
                m.packet(m.plan(sorted(NAMES), m.START), m.encode(dict(sample(m.START), **{key: val})), 0)
        p = sample(m.START)
        p["rows"][0][1].append(p["rows"][0][1][-1])
        with self.assertRaises(ValueError):
            m.packet(m.plan(sorted(NAMES), m.START), m.encode(p), 0)
        for b in [None, bar(0), bar(90, 0), bar(float("nan")), [1, 2, 0.8, 3, 1, 4]]:
            self.assertFalse(m.valid(b))

    def test_late_missed_and_last_stop(self):
        self.when = m.at(FIRST, 9)
        self.assertEqual(self.run_cmd("status")["step"], "cutoff_passed")
        with self.assertRaises(ValueError):
            self.run_cmd("lock", **self.pick)
        for d in m.TRIAL:
            self.when = m.at(d, 20, 30)
            self.write(sample([d]))
            self.assertEqual(self.run_cmd("status")["step"], "settle_miss")
            self.run_cmd("settle", day=d)
        end = self.run_cmd("status")
        self.assertEqual(end["balance"], m.BANK)
        self.assertEqual(end["step"], "finished")
        self.assertTrue(all(r["ticker"] == "MISS" for r in end["outcomes"]))

    def test_explicit_cash_still_tracks_opportunity(self):
        self.run_cmd("lock", **dict(self.pick, ticker="CASH", size="cash"))
        self.when = m.at(FIRST, 21)
        self.write(sample([FIRST], 102))
        self.run_cmd("settle", day=FIRST)
        r = self.run_cmd("status")["outcomes"][0]
        self.assertEqual((r["stake"], r["net"], r["ticker"]), (0, 0, "CASH"))
        self.assertGreater(r["peer_net"]["TEST"], 0)

    def test_no_lookahead_and_integrity(self):
        self.write(sample([FIRST], 120))
        self.assertEqual(self.run_cmd("brief")["basis"], self.pick["basis"])
        self.assertEqual(self.run_cmd("brief")["shortlist"][0]["last_return_pct"], 3)
        self.run_cmd("lock", **self.pick)
        data = self.initial.read_bytes()
        self.initial.write_bytes(data + b" ")
        with self.assertRaises(ValueError):
            self.run_cmd("status")
        self.initial.write_bytes(data)
        (self.root / "events/001.json").unlink()
        with self.assertRaises(ValueError):
            self.run_cmd("status")

    def test_both_patterns_and_exclusions(self):
        history = [bar(99.5) for _ in range(14)] + [[97, 102, 96, 101.5, 4e6, 20000]]
        result = m.screen(NAMES, {"SPY": [bar(100)]*15, "TEST": history})
        self.assertEqual(result["shortlist"][0]["group"], "recovery")
        history[-1][4] = 2e6
        self.assertFalse(m.screen(NAMES, {"SPY": [bar(100)]*15, "TEST": history})["shortlist"])


if __name__ == "__main__":
    unittest.main()
