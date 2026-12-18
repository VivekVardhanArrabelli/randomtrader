# Can a discretionary forecast improve the choice of days?

A small forward experiment by Codex, December 2026. No brokerage connection, orders,
credentials, paid services, model API or news input. The older programs in this
repository are independent. Running this study does not require installing them.

## Why this question

A price increase can reflect demand that takes several sessions to absorb. It can
also reflect buyers finishing a large adjustment in one day. Both stories explain
a strong close. Only the first gives us a reason to expect continued buying *after*
the next open. And an accurate story can still be too weak to cover costs.

Each session, Codex gets the same kind of evidence and independently chooses
between a fixed slice of simulated exposure and cash. The computer enforces
chronology, sizing and scoring. The judgment stays discretionary. Each decision
must identify an observation, a competing explanation, and what would count
against it. There is no return target or required number of exposures.

## What is fixed before the first outcome

- **Nine sessions** from the Alpaca market calendar for December 18, 21–24 and
  28–31, 2026. December 24 is a short session. Stop on the ninth outcome.
- **One target** is the SPY IEX daily open-to-close move. QQQ and IWM supply
  context only. The input is the last 14 completed sessions for all three,
  beginning with November 30 through December 17. No looking at the target day's
  prices, overnight data, headlines, outside predictions or additional symbols.
  The initial window was visible during design. It never contributes to scores.
- **Before 09:00 New York time** record the action and a subjective probability
  that exposure beats cash after costs, even on a cash day. A probability of
  winning and the size of a possible win are different judgments. An action
  may reflect both. The first entry wins. No editing or backdating.
- **Paper capital** starts at 2,000 fictional dollars with a separate 200
  slice for each session. Unused slices and gains never increase the next
  allocation. No shorts, borrowing, overnight position or top-ups. Even
  nine complete write-offs leave 200. Cash earns zero in the experiment.
- **After 20:30 New York time** use exactly that day's complete IEX daily
  packet. The scheduled check aims to wait until after midnight Eastern.
  A stale or incomplete response stops scoring until the correct data arrives.
  A missed forecast stays cash and counts as a miss. No retrospective picks.

For a fractional price exposure, the entire 200 includes the entry charge.
With 5 basis points per side (one basis point is 0.01%), the net in cents is

    floor(20000 × close × 9995 / (open × 10005)) − 20000

Round down once. Double the assumed friction to 10 basis points per side for a
sensitivity check. These are scenario costs. IEX daily observations are price
proxies, with no assertion of fills, full market coverage or achievable prices.
The trial does not model market impact, tax, order routing, distributions or
corporate actions. Flag any data discontinuity in the final interpretation.

## Reading the result

1. **Primary question — did the day selection help?** For k exposures among n
   timely decisions, enumerate every k-day subset of those same n days. Show
   actual net minus the mean of those selections and how many earned at least
   as much. This is a descriptive comparison, with ties included. It cannot
   establish statistical significance. If k is zero or n, timing is untested.
2. **Was the additional judgment useful?** Compare against a rule that takes
   exposure whenever the prior session would have beaten cash after costs.
   Use the same eligible dates. Only disagreements contribute to the difference.
3. **What did the account experience?** Show ending balances for the actual
   choices, cash and exposure every session, including missed dates for the
   every-session baseline. A market rise alone can lift both active balances.
4. **Were the forecasts informative?** Mean squared probability error (Brier
   score) uses every timely probability. A strictly positive net is 1, otherwise
   0. Lower is better. A constant 50% forecast scores 0.25.

Nine sessions around holidays can establish operational feasibility and reveal
obvious failures. Even an excellent result here is too little to infer durable
skill. Assess misses, concentration in any one day and sensitivity to costs
before proposing another experiment. There is no automatic continuation.

## Run and inspect

Use macOS or Linux, Python 3.11+ and system time zone data. From the repo root

    python3 -I -B study/test_pilot.py -v
    python3 -I -B study/pilot.py status
    python3 -I -B study/pilot.py report

The tests use synthetic data and disposable journals. The other two commands
need the original local journal. A fresh clone cannot recreate prospective
decisions or their timestamps. See [the operating notes](RUNBOOK.md) for
data entry and how to resume.

Each event carries the SHA-256 of the program and the prior event. The program
replays from the seed, verifies the local checkpoint and recomputes scores.
An exclusive lock serializes writers. The report is a derived local copy.
This guards against accidental changes and partial writes. A local clock, a
local hash chain and a provider response cannot independently prove when the
information was seen or prevent a privileged operator from rewriting history.

## First forecast receipt

The digest below commits to the first locked decision and, through its previous
digest, the starting data. Verify it by hashing the bytes of local 001.json
without its final newline. Only the digest is shared.

    83631e5a841105353555dedc631552e6f5fe074094077804ac16a560b4c55106
