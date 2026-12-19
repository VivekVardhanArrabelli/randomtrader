"""Read local SIP observations and record prospective simulated US equity choices."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

HOME = Path.home() / ".local/share/randomtrader/broad-dec26"
NY = ZoneInfo("America/New_York")
DIRECTORY = "689d0b66c59b93fba89f2bf4dcc5a6038b7aad52b77a76f4efb6393394a52be6"
START = ["2026-11-30"] + [f"2026-12-{d:02}" for d in (1, 2, 3, 4, 7, 8, 9, 10, 11, 14, 15, 16, 17, 18)]
TRIAL = [f"2026-12-{d}" for d in (21, 22, 23, 24, 28, 29, 30, 31)]
BANK, COST, BATCH = 200_000, 10, 480  # cents, basis points per side, symbols
SYMBOL = re.compile(r"[A-Z]{1,5}(?:\.[ABCD])?")
EXCLUDE = re.compile(r"\b(warrants?|units?|rights?|preferred|preference|debentures?|"
                     r"notes?|bonds?|ETNs?|ETF|fund|leveraged|inverse|SPAC|acquisition corp)\b", re.I)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()


RULES = digest(Path(__file__).read_bytes() + Path(__file__).with_name("collect.js").read_bytes())


def at(day, hour, minute=0):
    return datetime.fromisoformat(day).replace(hour=hour, minute=minute, tzinfo=NY)


def listings(root):
    source = (root / "inbox/nasdaqtraded.txt").read_bytes()
    require(digest(source) == DIRECTORY, "December 18 directory changed")
    table = csv.DictReader(source.decode().splitlines(), delimiter="|")
    return {r["Symbol"]: (r["Security Name"], r["ETF"] == "Y") for r in table
            if r["Nasdaq Traded"] == "Y" and r["Test Issue"] == "N" and SYMBOL.fullmatch(r["Symbol"])}


def valid(bar):
    if not bar or len(bar) != 6:
        return False
    o, h, l, c, v, n = bar
    return (all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in bar)
            and l <= min(o, c) <= max(o, c) <= h and v == int(v) and n == int(n))


def packet(plan, source, offset):
    q = json.loads(source)
    days = plan["days"]
    require(q["days"] == days and q["start"] == days[0]+"T00:00:00-05:00"
            and q["end"] == days[-1]+"T23:59:59-05:00" and q["feed"] == "sip"
            and q["timeframe"] == "1Day", "wrong source or dates")
    require([s for s, _ in q["rows"]] == plan["symbols"][offset:offset+BATCH],
            "incomplete or reordered symbol batch")
    mapped = {}
    for sym, observations in q["rows"]:
        values, prev = [None] * len(days), -1
        for i, *bar in observations:
            require(type(i) is int and prev < i < len(days), "wrong day index or duplicate")
            prev = i
            if valid(bar):
                values[i] = bar
        mapped[sym] = values
    return mapped


def read_batch(root, plan):
    folder = root / "inbox" / plan["days"][-1]
    prices, checksums = {}, []
    for idx, offset in enumerate(range(0, len(plan["symbols"]), BATCH)):
        data = (folder / f"{idx:03}.json").read_bytes()
        checksums.append(digest(data))
        prices.update(packet(plan, data, offset))
    require(all(prices["SPY"]), "SPY missing")
    count = sum(bool(rows[-1]) for rows in prices.values())
    require(count >= 0.85 * len(prices), "less than 85% of universe has a usable latest bar")
    return prices, digest(encode(checksums))


def net(cents, bar, cost=COST):
    require(type(cents) is int and 0 <= cents <= BANK and valid(bar), "invalid exposure or bar")
    o, _, _, c, _, _ = bar
    value = (Decimal(cents) * Decimal(str(c)) * (10_000-cost)
             / (Decimal(str(o)) * (10_000+cost)))
    return int(value.to_integral_value(rounding=ROUND_FLOOR)) - cents


def move(bar):
    return 100 * (bar[3]/bar[0]-1)


def intraday_range(bar):
    return 100 * (bar[1]-bar[2])/bar[0]


def screen(names, prices):
    """Use only completed sessions. Split candidates by evidence of prior persistence."""
    benchmark = prices["SPY"][-15:]
    stats, buckets = Counter(), {"persistent": [], "recovery": []}
    volume_ratios = []
    for symbol, (name, fund) in names.items():
        history = prices[symbol][-15:]
        stats["requested"] += 1
        if history[-1]:
            stats["latest_valid"] += 1
        if not all(history) or len(history) != 15:
            continue
        stats["complete"] += 1
        if fund or EXCLUDE.search(name):
            continue
        stats["stock_like"] += 1
        last = history[-1]
        o, h, l, c, v, _ = last
        dollar_vol = [r[3]*r[4] for r in history]
        if (min(o, c) < 10 or min(median(dollar_vol[:-1]), dollar_vol[-1]) < 50e6
                or min(r[5] for r in history) < 1000):
            continue
        stats["liquid"] += 1
        relvol = v / median(b[4] for b in history[:-1])
        volume_ratios.append(relvol)
        if all(move(a) > move(b) for a, b in zip(history[-5:], benchmark[-5:])):
            stats["beat_spy_last_five"] += 1
        typical = median(intraday_range(r) for r in history[:-1])
        if (not 0 < typical <= 6 or h <= l or intraday_range(last) > 10
                or any(abs(b[0]/a[3]-1) > .20 for a, b in zip(history, history[1:]))):
            continue
        stats["stable"] += 1
        excess = [move(b) - move(m) for b, m in zip(history, benchmark)]
        prior = excess[-6:-1]
        strength = median(prior)
        finish = (c-l)/(h-l)
        if move(last) < .5 or excess[-1] < .5 or finish < .75 or relvol < 1.25:
            continue
        gap = 100 * (o/history[-2][3]-1)
        if strength > 0:
            group = "persistent"
        elif gap <= -1 and c > history[-2][3]:
            group = "recovery"
        else:
            continue
        stats[group] += 1
        signal = strength if group == "persistent" else excess[-1]
        buckets[group].append({
            "ticker": symbol, "group": group, "name": name, "rank_metric": round(signal/typical, 6),
            "prior_excess_pp": [round(x, 3) for x in prior], "last_excess_pp": round(excess[-1], 3),
            "last_return_pct": round(move(last), 3), "gap_pct": round(gap, 3),
            "finish_pct": round(finish*100, 1), "range_pct": round(typical, 3),
            "relative_volume": round(relvol, 2), "median_dollar_volume_m": round(median(dollar_vol[:-1])/1e6, 1),
        })
    shortlist = []
    for group in buckets.values():
        shortlist += sorted(group, key=lambda r: (-r["rank_metric"], r["ticker"]))[:8]
    return {"counts": dict(stats), "spy_session_pct": round(move(benchmark[-1]), 3),
            "typical_volume_ratio": round(median(volume_ratios), 3) if volume_ratios else None,
            "shortlist": shortlist}


def outcome(choice, candidates, prices, available):
    """One position or cash. The other rows are hypothetical comparisons."""
    pick = choice["ticker"] if choice else "MISS"
    stake = choice["stake"] if choice else 0
    require(0 <= stake <= min(available, BANK), "budget exceeded")
    if stake:
        require(pick in candidates and prices[pick][-1], "chosen symbol missing, no substitution")
    size = stake or min(available, BANK)
    peers = {s: net(size, prices[s][-1]) for s in candidates if prices[s][-1]}
    ref = net(size, prices["SPY"][-1])
    result = peers[pick] if stake else 0
    return {"ticker": pick, "stake": stake, "net": result, "balance": available + result,
            "stress": net(stake, prices[pick][-1], 2*COST) if stake else 0,
            "reference_size": size, "spy_net": ref, "peer_net": peers,
            "peer_count": len(candidates), "missing": sorted(set(candidates)-set(peers))}


def point_in_time(prices, symbol):
    bars, spy = prices[symbol][-15:], prices["SPY"][-15:]
    return {"symbol": symbol,
            "intraday_pct": [round(move(r), 3) for r in bars],
            "excess_pp": [round(move(r)-move(b), 3) for r, b in zip(bars, spy)],
            "last_five_gaps_pct": [round(100*(b[0]/a[3]-1), 3)
                                   for a, b in zip(bars[-6:], bars[-5:])],
            "last_five_closes": [r[3] for r in bars[-5:]]}


def next_step(state, now):
    day = state["next"]
    if not day or state["balance"] == 0:
        return "finished"
    if now >= at(day, 20, 30):
        return "settle" if state["pending"] else "settle_miss"
    if state["pending"]:
        return "locked"
    return "forecast" if now < at(day, 9) else "cutoff_passed"


def select(day, now, state, args):
    require(next_step(state, now) == "forecast" and day == state["next"],
            "no decision window for this session")
    require(args["basis"] == state["head"], "stale screen")
    ticker = args["ticker"]
    require(ticker == "CASH" or ticker in state["candidates"], "outside frozen shortlist")
    available = min(BANK, state["balance"])
    stake = {"cash": 0, "half": available // 2, "full": available}[args["size"]]
    require((ticker == "CASH") == (stake == 0), "inconsistent size")
    for k in ("case", "rival", "test"):
        require(isinstance(args[k], str) and 10 <= len(args[k].strip()) <= 650,
                "record case, alternative and a specific check")
    return {**args, "stake": stake}


def plan(symbols, days):
    return {"symbols": symbols, "batch": BATCH, "days": days}


def replay(root, names, events, now):
    """Rebuild the scanner and balance from immutable price packets and decisions."""
    state = {"head": "0"*64, "balance": BANK, "next": TRIAL[0], "pending": None,
             "outcomes": [], "choices": [], "candidates": []}
    prices = {}
    previous = at(START[-1], 20, 30)
    for i, e in enumerate(events):
        t = datetime.fromisoformat(e["utc"])
        require(previous <= t <= now, "inconsistent clock or timestamp")
        require(e["previous"] == state["head"] and e["rules"] == RULES,
                "journal or rules changed")
        kind, day = e["kind"], e["day"]
        require((i == 0) == (kind == "start"), "missing or duplicate start")
        if kind == "lock":
            record = select(day, t, state, e["decision"])
            require(e["decision"] == record, "size mismatch")
            state["pending"] = record
            state["choices"].append({**record, "day": day, "utc": e["utc"]})
        else:
            if kind == "start":
                require(day == START[-1] and t < at(TRIAL[0], 9), "outside initial window")
                dates = START
            else:
                require(kind == "settle" and day == state["next"] and
                        next_step(state, t) in ("settle", "settle_miss"), "wrong settlement window")
                dates = [day]
            batch, fingerprint = read_batch(root, plan(sorted(names), dates))
            require(fingerprint == e["data"], "price packet changed")
            if kind == "start":
                prices = batch
            else:
                score = outcome(state["pending"], state["candidates"], batch, state["balance"])
                state["outcomes"].append({"day": day, **score})
                state["balance"] = score["balance"]
                state["pending"] = None
                n = len(state["outcomes"])
                state["next"] = TRIAL[n] if n < len(TRIAL) else None
                for s in prices:
                    prices[s] = prices[s][1:] + batch[s]
            state["source_date"] = day
            state["screen"] = screen(names, prices)
            state["candidates"] = [r["ticker"] for r in state["screen"]["shortlist"]]
        state["head"] = digest(encode(e))
        previous = t
    state["step"] = next_step(state, now)
    return state, prices


def money(cents):
    return "$" + f"{cents/100:,.2f}"


def report(s):
    lines = ["# US market paper study", "",
             "Fictional dollars · No brokerage connection · Each position lasts one session.", "",
             f"**Balance {money(s['balance'])}** | Net {money(s['balance']-BANK)} | "
             f"{len(s['outcomes'])} of {len(TRIAL)} sessions complete", ""]
    for r in reversed(s["outcomes"]):
        if r["ticker"] == "MISS":
            lines += [f"- {r['day']} was missed. The balance stayed in cash."]
            continue
        peers = r["peer_net"]
        lines += [f"- {r['day']} · {r['ticker']} {money(r['net'])} net · SPY "
                  f"{money(r['spy_net'])} on {money(r['reference_size'])} · "
                  f"double costs {money(r['stress'])}"]
        if peers and not r["missing"]:
            lines += [f"  - Mean of {len(peers)} separate alternatives, including the pick "
                      f"if invested, {money(sum(peers.values())/len(peers))}. "
                      f"{sum(x>r['net'] for x in peers.values())} did better."]
        elif r["missing"]:
            lines += ["  - Comparison incomplete. Missing " + ", ".join(r["missing"])]
    for c in reversed(s["choices"]):
        when = datetime.fromisoformat(c["utc"]).astimezone(NY)
        lines += ["", f"## {c['day']} · {c['ticker']} · {money(c['stake'])}", "",
                  f"Recorded {when:%Y-%m-%d %H:%M:%S} Eastern.", "", c["case"], "",
                  "**Alternative**  " + c["rival"], "", "**Check**  " + c["test"]]
    lines += ["", f"## Last scan · {s['source_date']}", ""]
    counts = s["screen"]["counts"]
    lines += [f"{counts['requested']:,} symbols requested, {counts.get('complete',0):,} with "
              f"15 usable sessions, {counts.get('liquid',0):,} passed the stock and liquidity checks. "
              f"Of those, {counts.get('beat_spy_last_five',0)} beat SPY on all five recent sessions. "
              f"Their pool's median relative volume was {s['screen']['typical_volume_ratio']}.", "",
              "All returns are open to close. Excess is the difference versus SPY in percentage "
              "points. Volume is relative to the prior 14-session median.", "",
              "| Symbol | Pattern | Return | Excess | Volume |", "|---|---|---:|---:|---:|"]
    for item in s["screen"]["shortlist"]:
        lines.append(f"| {item['ticker']} | {item['group']} | {item['last_return_pct']:+.2f}% | "
                     f"{item['last_excess_pp']:+.2f} | {item['relative_volume']:.2f}× |")
    lines += ["", "The SPY pilot is an independent comparison. Its balance is never added here.",
              "", "Journal digest", "", "    " + s["head"]]
    return "\n".join(lines) + "\n"


def save(path, data):
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    path.chmod(0o400)


def run(command, args, root=HOME, clock=lambda: datetime.now(timezone.utc)):
    require(root.is_dir() and not root.is_symlink() and root.stat().st_mode & 0o077 == 0,
            "missing or unsafe local folder")
    names = listings(root)
    with (root/"LOCK").open("a+b") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        now = clock()
        book = root/"events"
        if command == "start":
            require(not book.exists() and not (root/"HEAD").exists(), "already started")
        else:
            require(book.is_dir(), "no journal, do not reinitialize")
        events = []
        for i, f in enumerate(sorted(book.glob("*.json"))):
            require(f.name == f"{i:03}.json" and not f.is_symlink(), "broken event sequence")
            events.append(json.loads(f.read_bytes()))
        state, prices = replay(root, names, events, now)
        if command != "start":
            require(events and (root/"HEAD").read_text().strip() == state["head"],
                    "checkpoint mismatch")
        if command == "report":
            return report(state)
        if command == "status":
            return {k: v for k, v in state.items() if k not in ("choices", "screen")}
        if command == "plan":
            require(state["step"] in ("settle", "settle_miss"), "no completed session due")
            return plan(sorted(names), [state["next"]])
        if command == "brief":
            require(state["step"] == "forecast", "no open decision")
            return {"session": state["next"], "basis": state["head"], "balance_cents": state["balance"],
                    **state["screen"], "history": [point_in_time(prices, s) for s in state["candidates"]]}
        args = args.copy()
        day = START[-1] if command == "start" else args.pop("day")
        event = {"kind": command, "day": day, "rules": RULES,
                 "previous": state["head"], "utc": now.isoformat()}
        if command == "lock":
            event["decision"] = select(day, now, state, args)
        elif command in ("start", "settle"):
            dates = START if command == "start" else [day]
            require(day in TRIAL + [START[-1]] and now >= at(day, 20, 30), "not complete")
            if command == "settle":
                require(state["next"] == day and state["step"] in ("settle", "settle_miss"),
                        "session already scored or wrong date")
            _, event["data"] = read_batch(root, plan(sorted(names), dates))
        else:
            raise ValueError("unknown operation")
        updated, _ = replay(root, names, events + [event], now)
        if command == "lock":
            require(clock() < at(day, 9), "cutoff crossed during validation")
        if command == "start":
            book.mkdir(mode=0o700)
        save(book/f"{len(events):03}.json", encode(event)+b"\n")
        for name, data in (("HEAD", updated["head"]+"\n"), ("MARKET.md", report(updated))):
            tmp = root/(name+".new")
            save(tmp, data.encode())
            os.replace(tmp, root/name)
        return {k: updated[k] for k in ("step", "next", "head", "pending", "balance")}


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for k in ("status", "brief", "report", "plan", "start"):
        commands.add_parser(k)
    commands.add_parser("settle").add_argument("--day", required=True)
    lock = commands.add_parser("lock")
    for k in ("day", "basis", "ticker", "case", "rival", "test"):
        lock.add_argument("--"+k, required=True)
    lock.add_argument("--size", choices=("cash", "half", "full"), required=True)
    args = vars(parser.parse_args())
    result = run(args.pop("command"), args)
    print(result if isinstance(result, str) else json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, ArithmeticError, AttributeError) as exc:
        print(f"Stopped. {exc}", file=sys.stderr)
        sys.exit(1)
