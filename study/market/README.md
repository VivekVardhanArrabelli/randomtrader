# Can choosing a stock improve on taking the same exposure in SPY?

We make one prospective paper choice per session from December 21 through
December 31, 2026 (eight sessions). Each choice is cash or one long position
lasting from the next open through that day's close. Only the simulator
handles money. This module has no order path, broker credentials or account
connection. The original SPY pilot remains a separate reference experiment.
Never add the two balances together.

## Universe and observations

The initial universe comes from [Nasdaq Trader's traded symbol directory](https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt),
frozen at the December 18, 2026 file stamp. It spans US listings across
exchanges. There were 13,273 non-test records marked Nasdaq Traded. The
collector requested the 12,781 symbols with one to five capital letters and
an optional .A through .D suffix. The other 492 are outside this screen.
The snapshot stays fixed for eight sessions. It excludes later listings
and cannot support a survivorship-free historical test.

Use completed [Alpaca SIP daily bars](https://docs.alpaca.markets/us/reference/stockbars)
in 480-symbol batches. The field order is day index, open, high, low, close,
volume, trade count. Validate timestamps in New York time, symbols, universe
order, feed and coverage. Exclude invalid, missing or zero-volume bars. Stop
on a missing batch, a missing SPY bar or less than 85% coverage of the latest
date. That completeness check cannot detect every data error. Data in the
private inbox stays outside Git.

## Screen before making a decision

The screen rolls forward one completed session at a time using 15 sessions.
The rules below were chosen while exploring the initial window. No return
from that window counts toward the experiment.

1. Require 15 usable bars. Exclude ETFs and product names suggesting warrants,
   units, rights, preferred stock, debt, funds, leverage or acquisition vehicles.
   The name filter is imperfect. It can include depositary receipts or special
   listings, and can miss ordinary shares. Avoid ambiguous issues when choosing.
2. Require both latest open and close of at least 10 dollars. Latest and prior
   14-session median closing price times volume must each reach 50 million
   dollars. Require at least 1,000 trades each day.
3. Require a positive median prior range no more than 6% of the open,
   latest range no more than 10% and no overnight gap over 20% in magnitude.
4. Require a positive intraday gain of at least 0.5%, outperforming SPY by
   at least 0.5 percentage points, closing in the top quarter of the range
   with volume at least 1.25 times its prior 14-session median.
5. **Persistent strength** requires positive median excess return over SPY
   across the five sessions preceding the latest. Rank by this median divided
   by the stock's typical range. **Recovery** uses the remaining names that
   opened at least 1% lower and finished above the preceding close. Rank by
   latest excess return divided by typical range. Break ties by symbol and
   take up to eight per group.

Codex chooses from the finalists using their supplied histories. Look for
evidence that buying could persist after the next open. Note any broad rise
in volume and the strongest competing explanation. Record what would count
against the choice. Cash is always allowed. Never change a pick after seeing
the target session. The screen is exploratory and deliberately selects
extreme observations from thousands of names. Outliers are expected by chance.

## Exposure and scoring

The simulation starts with 2,000 fictional dollars. A full position uses the
smaller of that cap and the current balance. Half uses half of the available
amount rounded down to the cent. Losses carry forward. No deposits, short
positions, margin, options or reinvestment above the original cap.

At 10 basis points of modeled costs per side, for fractional exposure in
cents, net equals

    floor(stake × close × 9990 / (open × 10010)) − stake

Repeat with 20 basis points per side as a sensitivity check. Entry costs are
included in the stake. Use the open and close as price proxies. No executable
fills, slippage beyond the scenario costs, dividends, borrowing, taxes, or
corporate action handling are assumed. Record disruptions as limitations.

The primary result is the ending balance versus holding cash. Compare each
timely choice with SPY at identical size and costs, and with the mean of
separately simulating each finalist, including the chosen stock. For cash
use the full available size in comparisons. A missed cutoff stays cash and
is reported separately. Missing a selected price halts scoring. If only a
peer is missing, mark that comparison incomplete.

The scorecard is a prospective pilot. Eight sessions cannot establish a
persistent advantage. No automatic promotion or extension follows the pilot.

## Reproduction and verification

From the repository root on macOS or Linux with Python 3.11 or later

    python3 -I -B study/market/test_market.py -v
    python3 -I -B study/market/market.py status
    python3 -I -B study/market/market.py report

Only the tests run in a fresh clone. The private inbox and event log are
needed for replay. The first lock commits to the observations, program and
decision via SHA-256. Verify the bytes of events/001.json, excluding the
final newline, against

    9f6fb6424646bab9dd10942b02b505ddc8a06b35dd4ed4c7614adf42786a4b9e

This detects accidental changes and provides an external comparison for
the initial decision. A local clock and journal cannot independently prove
forecast timing. The [operating notes](RUNBOOK.md) cover subsequent sessions.
