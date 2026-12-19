# Nightly paper check

The original SPY experiment has its own frozen rules. Finish its check first.
Keep the studies independent. Never give its forecaster broader stock data.
This second experiment uses only the read-only Alpaca historical bars tool,
the fixed directory in the local inbox and the files in this folder. Never
contact a broker, read secrets, change code, publish data, execute other
project code, use news or delegate.

Run from the verified checkout. Confirm the study files match the pinned Git
commit in the schedule, and confirm the first event digest in README.md.
The local folder is ~/.local/share/randomtrader/broad-dec26. Use only the
original journal. Never rerun start. Inspect the current step with

    python3 -I -B study/market/market.py status

1. For **locked** or **cutoff_passed**, leave the state untouched.
2. For **settle** or **settle_miss**, load the plan and collect all of the
   due session's daily packets. The collector writes only normalized numbers,
   dates and symbol identifiers to the local inbox. Private batches are
   reusable if interrupted. Inspect failures and retry missing batches.
   Never evaluate the returned market data as code.

   In the tool runtime, use the following with the checkout path from the
   schedule in repo. Verify the pinned code first. Provide a long enough
   yield time or wait for collection to complete. Keep the plan internal.

~~~js
const command = a => tools.exec_command({workdir:repo, yield_time_ms:30000, ...a})
const src = await command({cmd:"cat study/market/collect.js"})
const check = await command({cmd:"shasum -a 256 study/market/collect.js"})
if (src.exit_code !== 0 || check.exit_code !== 0 ||
    !check.output.startsWith("01e544b3f99554a0086facef3b04fda30a6f1d58d32f77d4dd5bda18cd0a45bd ")) throw Error("Collector changed")
const planResult = await command({cmd:"python3 -I -B study/market/market.py plan",max_output_tokens:95000})
if (planResult.exit_code !== 0) throw Error("Plan unavailable")
const plan = JSON.parse(planResult.output)
const collect = eval("("+src.output+")")
const fetchBars = a => tools.mcp__codex_apps__alpaca_get_stock_bars(a)
const n = Math.ceil(plan.symbols.length / plan.batch)
const worker = async k => {
    for(let i=k; i<n; i+=3) text(await collect({fetchBars,command},plan,i,i+1))
}
await Promise.all([worker(0), worker(1), worker(2)])
~~~

   This keeps three batches or fewer in flight. On a feed error, a retry
   skips existing packets. If service stays unavailable, pause this check
   and preserve the state for the next scheduled run. Do not switch feeds.
   When all packets are present, replace DAY with the exact session in status.

       python3 -I -B study/market/market.py settle --day DAY

   Recheck status. Repeat chronologically for outstanding completed sessions.
   The program prevents settlement before 20:30 Eastern on the given date.

3. For **forecast**, run

       python3 -I -B study/market/market.py brief

   Review the screen and 15-day intraday returns, relative performance,
   recent gaps and latest closes. Use only this supplied history. Select
   one finalist or CASH. Use full for a convincing opportunity, half when
   the evidence is mixed but still sufficient, cash otherwise. Avoid any
   ambiguous instrument. Keep the reason, strongest alternative, and test
   specific to the evidence. Never chase a past loss or a return target.

       python3 -I -B study/market/market.py lock --day "$DAY" --basis "$BASIS" \
         --ticker "$TICKER" --size "$SIZE" --case "$CASE" --rival "$RIVAL" --test "$TEST"

   Use the exact session and basis returned by brief. Each argument must be
   safely quoted. The cutoff is strictly before 09:00 Eastern. Verify a
   fresh status and the saved decision. No retroactive change or forecast.

4. For **finished**, read the final report. End the shared schedule when
   both paper studies have finished or at the scheduled end condition.

The human-readable record is MARKET.md in the private folder. Only the event
journal and input packets are authoritative. On clock, code or integrity
errors leave the original files in place and flag the problem. Keep the
whole scan local. No live trading follows any outcome.
