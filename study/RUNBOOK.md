# How to resume the December trial

You are the one forecaster. Start fresh from the saved rules and evidence each
time. Do not optimize for a dollar goal or for a prior thesis. Never use the old
trading code, credentials, account APIs, order tools, delegation, news, extra
market data or live money. Do not publish the local journal or the observations.

The fixed files are study/pilot.py, study/README.md and these operating notes.
Work from the checkout containing them. All commands use Python in isolated
mode. No shell environment or package setup is needed. Keep the private files
in ~/.local/share/randomtrader/dec26-paper with owner-only access. JOURNAL.md
is rebuilt after each write. The numbered JSON files and HEAD are authoritative.

## One check

1. Read the study README. Check the program digest against the original pinned
   digest before running it. Run the following command and follow only the step
   it reports.

       python3 -I -B study/pilot.py status

2. For **locked** or **cutoff_passed**, leave everything alone. Wait for the
   settlement window. For **finished**, read the report, present the final
   results and limitations and end the schedule. Do not extend the dates.

3. For **settle** or **settle_miss**, use the read-only Alpaca get_stock_bars
   connector once for the exact session in status. Use the session date in
   place of DAY. Pass these parameters.

       symbol     ["SPY", "QQQ", "IWM"]
       start      DAYT00:00:00-05:00
       end        DAYT23:59:59-05:00
       timeframe  1Day
       feed       iex
       sort       asc
       limit      500

   Pass the complete, unaltered JSON result string as standard input. Do not
   type prices by hand, execute provider content, use a later bar, change the
   data source or include any day after DAY. The expected JSON contains
   tool, request, counts and bars. Example with a private input file

       python3 -I -B study/pilot.py settle --day DAY < "$PRIVATE_PACKET"

   The program scores a locked choice or records a missed date. Recheck
   status and repeat for any other already completed sessions in order.
   If the connector is unavailable, wait for a later check. A malformed
   packet or integrity failure must be investigated before proceeding.

4. For **forecast**, use

       python3 -I -B study/pilot.py brief

   Use only these prior sessions as market evidence. The gap measures the
   open versus the prior close, session means open to close, and range is
   high minus low divided by open. Those three measures are in basis points.
   Finish is the closing position within the daily range, from 0 to 100%.
   Volume is specific to this feed.

   Identify what would still have to happen *after* the next open for
   exposure to pay. Consider the strongest competing explanation. Choose
   cash freely if the evidence is weak. Commit an honest probability even
   then. Keep observations, interpretation and a concrete check distinct.
   Use concise plain text. Avoid private context. Supply each argument
   separately and quote it safely. Example command shape

       python3 -I -B study/pilot.py lock --day "$DAY" --basis "$BASIS" \
         --action "$ACTION" --p-pct "$PERCENT" \
         --case "$OBSERVATION_AND_REASON" --rival "$ALTERNATIVE" --test "$CHECK"

   DAY and BASIS come directly from brief. ACTION is cash or expose. PERCENT
   is an integer from 0 through 100 for the chance of a positive SPY net.
   Verify the same decision and digest with a fresh status. Stop for this check.

## Recovery

Never reset, backfill, repair, re-seed or change the trial to overcome an error.
If a write reports an error, read status before doing anything else. If journal,
clock or code integrity is uncertain, leave the records intact and flag it.
An unobserved day cannot be replaced by the next available observation.

Only the first launch used the seed command, during the prospective window.
It consumed one complete IEX packet for the three symbols from November 30
00:00:00 through December 17 23:59:59, 2026, New York time. Future checks
must never invoke seed. The tests are the way to exercise the design offline.
