"""Prospective December 2026 paper trial. Local files and stdin only."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from zoneinfo import ZoneInfo

HOME = Path.home() / ".local/share/randomtrader/dec26-paper"
NY = ZoneInfo("America/New_York")
SYMBOLS = ("SPY", "QQQ", "IWM")
HISTORY = ("2026-11-30",) + tuple(
    f"2026-12-{i:02}" for i in (1, 2, 3, 4, 7, 8, 9, 10, 11, 14, 15, 16, 17)
)
SESSIONS = tuple(f"2026-12-{i}" for i in (18, 21, 22, 23, 24, 28, 29, 30, 31))
BANK, SLICE, COST = 200_000, 20_000, 5  # cents, cents, basis points per side
RULES = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
GENESIS = "0" * 64


def require(condition, message):
    if not condition:
        raise ValueError(message)


def et(day, hour, minute=0):
    return datetime.fromisoformat(day).replace(hour=hour, minute=minute, tzinfo=NY)


def timestamp(s):
    t = datetime.fromisoformat(s)
    require(t.utcoffset() is not None, "timestamp lacks an offset")
    return t


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def unique(fields):
    obj = dict(fields)
    require(len(obj) == len(fields), "duplicate JSON key")
    return obj


def price(n):
    require(type(n) in (float, int), "non-numeric price")
    x = Decimal(str(n)) * 1_000_000
    require(x.is_finite() and 0 < x < 10**14 and x == int(x), "invalid price")
    return int(x)


def checked_bars(payload, days):
    """Accept only one exact, aligned set of completed IEX daily observations."""
    req, bars = payload["request"], payload["bars"]
    require(payload["tool"] == "get_stock_bars" and req["feed"] == "iex"
            and req["timeframe"] == "1Day" and req.get("currency") in (None, "USD")
            and req.get("asof") is None and req["sort"] == "asc", "wrong source")
    require(sorted(req["symbols"]) == sorted(SYMBOLS) and set(bars) == set(SYMBOLS),
            "wrong universe")
    require(timestamp(req["start"]) == et(days[0], 0)
            and timestamp(req["end"]) == et(days[-1], 23, 59).replace(second=59),
            "wrong request interval")
    rows = []
    for i, day in enumerate(days):
        row = {"day": day}
        for sym in SYMBOLS:
            require(len(bars[sym]) == len(days), "missing or extra bars")
            bar = bars[sym][i]
            require(bar["symbol"] == sym and timestamp(bar["timestamp"]) == et(day, 0),
                    "wrong bar date, order or symbol")
            o, h, l, c = (price(bar[k]) for k in ("open", "high", "low", "close"))
            require(l <= min(o, c) <= max(o, c) <= h, "inconsistent OHLC")
            v = bar["volume"]
            require(type(v) in (float, int) and 0 < v < 10**12 and v == int(v),
                    "invalid volume")
            row[sym] = (o, h, l, c, int(v))
        rows.append(row)
    return rows


def net(row, cost=COST):
    """Hypothetical fractional exposure. The entry charge is inside the slice."""
    o, _, _, c, _ = row["SPY"]
    return SLICE * c * (10_000 - cost) // (o * (10_000 + cost)) - SLICE


def brief(history):
    rows = []
    window = history[-len(HISTORY):]
    for i, day in enumerate(window):
        line = {"day": day["day"]}
        for sym in SYMBOLS:
            o, h, l, c, v = day[sym]
            prev = window[i - 1][sym][3] if i else None
            line[sym] = {
                "gap_bp": round(10_000 * (o - prev) / prev, 1) if prev else None,
                "session_bp": round(10_000 * (c - o) / o, 1),
                "range_bp": round(10_000 * (h - l) / o, 1),
                "finish_pct": round(100 * (c - l) / (h - l), 1) if h != l else None,
                "volume": v,
            }
        rows.append(line)
    return rows


def score(days):
    # An operational miss consumes no cash. It is never a forecast or a choice.
    eligible = [d for d in days if d["action"] != "miss"]
    selected = [d for d in eligible if d["action"] == "expose"]
    n, k = len(eligible), len(selected)
    pnl = sum(d["net_cents"] for d in selected)
    all_days = sum(d["net_cents"] for d in days)
    repeat = [d for d in eligible if d["repeat"] == "expose"]
    repeat_pnl = sum(d["net_cents"] for d in repeat)
    require(BANK >= SLICE * len(SESSIONS) and min(pnl, all_days) >= -BANK, "capital breach")
    result = {
        "completed": len(days), "forecasts": n, "exposures": k, "misses": len(days) - n,
        "cash_cents": BANK, "paper_cents": BANK + pnl,
        "every_day_cents": BANK + all_days, "net_cents": pnl,
        "repeat_cents": BANK + repeat_pnl,
        "disagreements": sum(d["action"] != d["repeat"] for d in eligible),
        "vs_repeat_cents": pnl - repeat_pnl,
        "net_at_double_cost_cents": sum(d["stress_cents"] for d in selected),
        "brier": None, "timing": None,
    }
    if n:
        errors = [(d["p_pct"] - 100 * (d["net_cents"] > 0)) ** 2 for d in eligible]
        result["brier"] = round(sum(errors) / (10_000 * n), 6)
    if 0 < k < n:
        outcomes = [sum(s) for s in combinations([d["net_cents"] for d in eligible], k)]
        result["timing"] = {
            "same_count_subsets": len(outcomes),
            "at_least_as_good": sum(x >= pnl for x in outcomes),
            "mean_net_cents": round(sum(outcomes) / len(outcomes), 2),
            "above_mean_cents": round(pnl - sum(outcomes) / len(outcomes), 2),
        }
    return result


class Trial:
    """The journal is the only state. Recompute balances on each invocation."""

    def __init__(self):
        self.head = GENESIS
        self.last = None
        self.history = []
        self.completed = []
        self.pending = None
        self.choices = []

    @property
    def next_day(self):
        i = len(self.completed)
        return SESSIONS[i] if i < len(SESSIONS) else None

    def apply(self, event):
        require(event["rules"] == RULES and event["previous"] == self.head,
                "code or journal chain changed")
        t = timestamp(event["utc"])
        require(self.last is None or self.last <= t, "clock moved backwards")
        kind = event["kind"]
        day = self.next_day
        require(day and event["day"] == day, "wrong session or trial finished")
        if kind == "seed":
            require(not self.history and et(HISTORY[-1], 20, 30) <= t < et(day, 9),
                    "already seeded or outside initial window")
            self.history = checked_bars(event["payload"], HISTORY)
        elif kind == "lock":
            require(self.history and self.pending is None and t < et(day, 9),
                    "missing history, already locked, or 09:00 ET cutoff passed")
            require(event["basis"] == self.head, "stale decision input")
            require(event["action"] in ("cash", "expose"), "unknown action")
            p = event["p_pct"]
            require(type(p) is int and 0 <= p <= 100, "invalid probability")
            for key in ("case", "rival", "test"):
                s = event[key]
                require(isinstance(s, str) and 10 <= len(s.strip()) <= 600,
                        f"give a concise {key} (10 to 600 characters)")
            self.pending = event
            self.choices.append(event)
        elif kind == "settle":
            require(self.history and t >= et(day, 20, 30), "missing history or too early")
            row, = checked_bars(event["payload"], [day])
            choice = self.pending or {"action": "miss", "p_pct": None}
            self.completed.append({
                "day": day, "action": choice["action"], "p_pct": choice["p_pct"],
                "repeat": "expose" if net(self.history[-1]) > 0 else "cash",
                "net_cents": net(row), "stress_cents": net(row, COST * 2),
                "locked_utc": choice.get("utc"), "settled_utc": event["utc"],
            })
            self.pending = None
            self.history.append(row)
        else:
            raise ValueError("unknown journal entry")
        self.head = digest(event)
        self.last = t

    def status(self, now):
        require(self.last is not None and self.last <= now, "empty journal or clock rollback")
        day = self.next_day
        if not day:
            step = "finished"
        elif now >= et(day, 20, 30):
            step = "settle" if self.pending else "settle_miss"
        elif self.pending:
            step = "locked"
        elif now < et(day, 9):
            step = "forecast"
        else:
            step = "cutoff_passed"
        return {
            "step": step, "session": day, "head": self.head, "rules": RULES,
            "pending": self.pending, "balances_and_scores": score(self.completed),
            "outcomes": self.completed,
        }

    def report(self):
        s = score(self.completed)
        lines = [
            "# December paper journal", "",
            "Simulation only. All amounts are fictional. Times are Eastern.", "",
            f"**{s['completed']} of {len(SESSIONS)} sessions scored** · "
            f"{s['forecasts']} forecasts · {s['exposures']} exposures · {s['misses']} missed", "",
            "| Balance | Paper dollars |", "|---|---:|",
            f"| My choices | {s['paper_cents'] / 100:,.2f} |",
            f"| Cash | {BANK / 100:,.2f} |",
            f"| Every session | {s['every_day_cents'] / 100:,.2f} |",
            f"| Repeat prior result on eligible days | {s['repeat_cents'] / 100:,.2f} |", "",
        ]
        if s["forecasts"]:
            lines += [
                f"Brier score {s['brier']:.4f} against 0.2500 for a constant 50% forecast. "
                f"Lower is better. My choices differed from the repeat rule "
                f"{s['disagreements']} time(s) for a difference of {s['vs_repeat_cents']/100:+.2f}. "
                f"Net with doubled costs would be {s['net_at_double_cost_cents']/100:+.2f}.", "",
            ]
        a = s["timing"]
        if a:
            lines += [f"Of {a['same_count_subsets']} equally sized selections, "
                      f"{a['at_least_as_good']} did at least as well. My result minus their "
                      f"overall mean was {a['above_mean_cents']/100:+.2f}.", ""]
        else:
            lines += ["Timing comparison needs both an exposure and a deliberate cash day.", ""]
        outcomes = {d["day"]: d for d in self.completed}
        choices = {c["day"]: c for c in self.choices}
        for day in reversed(SESSIONS):
            c, d = choices.get(day), outcomes.get(day)
            if not (c or d):
                continue
            lines += [f"## {day}", ""]
            if c:
                at = timestamp(c["utc"]).astimezone(NY)
                lines += [f"**{c['action'].upper()}** · {c['p_pct']}% chance of beating cash "
                          f"after costs · locked {at:%Y-%m-%d %H:%M:%S}", "",
                          c["case"], "", "**Alternative**  " + c["rival"], "",
                          "**Check**  " + c["test"], ""]
            else:
                lines += ["Missed the cutoff. Excluded from forecast and timing scores.", ""]
            if d:
                own = d["net_cents"] if d["action"] == "expose" else 0
                lines += [f"Exposure net {d['net_cents']/100:+.2f} · "
                          f"My result {own/100:+.2f} · Repeat rule {d['repeat']}", ""]
            else:
                lines += ["Outcome pending.", ""]
        lines += ["Journal digest", "", "    " + self.head]
        return "\n".join(lines)


@contextmanager
def journal(root, creating):
    if creating:
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
    require(root.is_dir() and not root.is_symlink() and root.stat().st_mode & 0o077 == 0,
            "missing or unsafe private journal")
    with (root / "LOCK").open("xb" if creating else "rb") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        state = Trial()
        entries = sorted(root.glob("*.json"))
        for i, path in enumerate(entries):
            require(path.name == f"{i:03}.json" and not path.is_symlink(), "journal gap")
            state.apply(json.loads(path.read_bytes(), object_pairs_hook=unique))
        if not creating:
            require(entries and (root / "HEAD").read_text().strip() == state.head,
                    "journal checkpoint mismatch")
        yield state, len(entries)


def sync_write(path, data):
    with path.open("xb") as f:
        f.write(data + b"\n")
        f.flush()
        os.fsync(f.fileno())
    path.chmod(0o400)


def run(command, args, root=HOME, clock=lambda: datetime.now(timezone.utc)):
    if command == "seed":
        # Do not leave a partial directory for invalid input.
        checked_bars(args["payload"], HISTORY)
        require(et(HISTORY[-1], 20, 30) <= clock() < et(SESSIONS[0], 9), "seed window closed")
    with journal(root, command == "seed") as (trial, index):
        now = clock()
        if command in ("status", "brief", "report"):
            view = trial.status(now)
            if command == "report":
                return trial.report()
            if command == "status":
                return view
            require(view["step"] == "forecast", "no open decision window")
            return {"session": trial.next_day, "basis": trial.head,
                    "prior_sessions": brief(trial.history)}
        require(command in ("seed", "lock", "settle"), "invalid command")
        event = {**args, "kind": command, "utc": now.isoformat(),
                 "rules": RULES, "previous": trial.head}
        trial.apply(event)
        view = trial.status(now)
        if command == "lock":
            require(clock() < et(event["day"], 9), "cutoff crossed during validation")
        sync_write(root / f"{index:03}.json", encode(event))
        sync_write(root / "HEAD.new", trial.head.encode())
        os.replace(root / "HEAD.new", root / "HEAD")
        sync_write(root / "JOURNAL.new", trial.report().encode())
        os.replace(root / "JOURNAL.new", root / "JOURNAL.md")
        return view


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="command", required=True)
    cmds.add_parser("status", help="verify, replay, and show the next step")
    cmds.add_parser("report", help="print a human-readable record and scorecard")
    cmds.add_parser("brief", help="read the 14 prior sessions for a new forecast")
    cmds.add_parser("seed", help="initialize once with exact prior daily observations on stdin")
    lock = cmds.add_parser("lock", help="commit an irreversible pre-session paper decision")
    lock.add_argument("--day", required=True)
    lock.add_argument("--basis", required=True)
    lock.add_argument("--action", choices=("cash", "expose"), required=True)
    lock.add_argument("--p-pct", type=int, required=True)
    for k in ("case", "rival", "test"):
        lock.add_argument("--" + k, required=True)
    settle = cmds.add_parser("settle", help="supply that session's daily observations on stdin")
    settle.add_argument("--day", required=True)
    args = vars(cli.parse_args())
    command = args.pop("command")
    if command == "seed":
        args["day"] = SESSIONS[0]
    if command in ("seed", "settle"):
        args["payload"] = json.load(sys.stdin, object_pairs_hook=unique)
    result = run(command, args)
    print(result if command == "report" else json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, ArithmeticError, AttributeError) as exc:
        print(f"Stopped. {exc}", file=sys.stderr)
        sys.exit(1)
