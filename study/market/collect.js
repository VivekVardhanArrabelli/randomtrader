async function collect({fetchBars, command}, plan, first, stop, cached) {
    // Normalize read-only daily packets. No provider text is executed.
    const {days, symbols, batch} = plan;
    const start = days[0] + "T00:00:00-05:00";
    const last = days[days.length - 1];
    const end = last + "T23:59:59-05:00";
    const pattern = /^[A-Z]{1,5}(?:\.[ABCD])?$/;
    if (!days.every(d => /^2026-(11|12)-\d\d$/.test(d)) ||
        !symbols.every(s => pattern.test(s)) || batch !== 480 ||
        days.length > 15 || first < 0 || !Number.isInteger(first))
        throw Error("Invalid scan plan");
    const results = [];
    for (let index = first; index < Math.min(stop, Math.ceil(symbols.length / batch)); index++) {
        const symbol = symbols.slice(index * batch, (index + 1) * batch);
        const file = String(index).padStart(3, "0");
        const pre = 'umask 077; dir="$HOME/.local/share/randomtrader/broad-dec26/inbox/' +
                     last + '"; mkdir -p "$dir" && cd "$dir" || exit 1; ';
        const seen = await command({cmd: pre + "test -s " + file + ".json"});
        if (!seen.exit_code) {
            results.push([index, "already collected"]);
            continue;
        }
        const args = {symbol, start, end, timeframe:"1Day", feed:"sip", sort:"asc", limit:10000};
        let p;
        if (cached && cached[index]) p = JSON.parse(cached[index]);
        else {
            const r = await fetchBars(args);
            const raw = r.structuredContent?.result ?? r.content.map(c=>c.text).join("\n");
            if (r.isError || !raw.startsWith("{")) {
                results.push([index, "feed unavailable"]);
                continue;
            }
            p = JSON.parse(raw);
        }
        const q = p.request;
        if (p.tool !== "get_stock_bars" || q.feed !== "sip" || q.start !== start ||
            q.end !== end || q.timeframe !== "1Day" || q.sort !== "asc" || q.asof ||
            (q.currency && q.currency !== "USD") ||
            JSON.stringify(q.symbols) !== JSON.stringify(symbol) ||
            Object.keys(p.bars).some(s => !symbol.includes(s)))
            throw Error("Wrong source or symbol list for batch " + index);
        let count = 0;
        const rows = symbol.map(t => {
            const data = (p.bars[t] ?? []).map(b => {
                const day = days.indexOf(b.timestamp.slice(0,10));
                if (b.symbol !== t || day < 0 ||
                    Date.parse(b.timestamp) !== Date.parse(days[day] + "T00:00:00-05:00"))
                    throw Error("Wrong symbol or timestamp for batch " + index);
                count++;
                return [day, b.open, b.high, b.low, b.close, b.volume, b.trade_count];
            });
            return [t, data];
        });
        if (p.counts.records !== count || count >= args.limit)
            throw Error("Truncated response for batch " + index);
        const json = JSON.stringify({days, feed:"sip", start, end, timeframe:"1Day", rows});
        if (!/^[\x20-\x7e]+$/.test(json) || json.includes("'"))
            throw Error("Unexpected input");
        const tmp = file + ".part";
        for (let off = 0; off < json.length; off += 85000) {
            const data = json.slice(off, off+85000);
            const out = await command({cmd:pre + "printf '%s' '" + data + "'" +
                (off === 0 ? " > " : " >> ") + tmp});
            if (out.exit_code !== 0) throw Error("Local write failed, batch " + index);
        }
        const ready = await command({cmd:pre + "test $(wc -c < " + tmp + ") -eq " + json.length +
            " && ln " + tmp + " " + file + ".json && rm " + tmp});
        if (ready.exit_code !== 0) throw Error("Cannot finish batch " + index);
        results.push([index, count]);
    }
    return results;
}
