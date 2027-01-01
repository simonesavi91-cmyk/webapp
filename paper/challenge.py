"""Sfida simulata tra due conti virtuali da 1000 USDT. Solo dati pubblici: nessun ordine, nessuna chiave.

Conto A (Aster): ogni giorno alle 00:00 UTC 4 operazioni da 200 USDT a leva 4x, long o short, sui contratti
che si sono mossi di più il giorno prima, nella stessa direzione. Target 3,5%, stop 7%, chiusura a fine giornata.
Conto B (Hyperliquid): trend lento, canali 30-100 giorni sulle 30 coin più scambiate, volatilità 20%, senza leva.

Conto C (Aster, aggiunto dopo): le stesse scelte del conto A, ma solo se Bitcoin il giorno prima si è mosso
nella stessa direzione. Le operazioni scartate non vengono sostituite.

Regole congelate all'avvio. Ogni esecuzione elabora i giorni UTC conclusi e mancanti, poi annota le posizioni di oggi.
Uso: python paper/challenge.py [--dir CARTELLA] [--start AAAA-MM-GG]
"""
import argparse
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HL = "https://api.hyperliquid.xyz/info"
ASTER = "https://fapi.asterdex.com/fapi/v1/"
CAPITAL, DAYS = 1000.0, 56
MARGIN, LEVERAGE, SLOTS, TARGET, STOP = 200, 4, 4, 0.035, 0.07
COST = 0.001  # per lato: commissione + slippage stimati
WINDOWS, VOL_TARGET, TOP = (30, 40, 50, 60, 80, 100), 0.20, 30
DAY = pd.Timedelta(days=1)


def get(url, body=None):
    for attempt in range(6):
        try:
            data = json.dumps(body).encode() if body else None
            request = urllib.request.Request(url, data, {"Content-Type": "application/json", "User-Agent": "python"})
            with urllib.request.urlopen(request, timeout=25) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in (418, 429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(3 * 2**attempt)
    raise RuntimeError(f"nessuna risposta da {url.split('?')[0]}")


def ms(day):
    return int(day.timestamp() * 1000)


def table(frames, field):
    return pd.DataFrame({name: frame[field] for name, frame in frames.items()}).sort_index()


# ---------- Conto A ----------
def aster_daily(first, today, hl_names):
    def one(symbol):
        rows = get(f"{ASTER}klines?symbol={symbol}&interval=1d&limit=1500&startTime={ms(first - 45 * DAY)}")
        rows = [r for r in rows if r[0] < ms(today)]
        index = pd.to_datetime([r[0] for r in rows], unit="ms")
        return symbol, pd.DataFrame([[float(r[i]) for i in (1, 2, 3, 4, 7)] for r in rows], index, list("ohlcv"))

    symbols = []
    for item in get(ASTER + "exchangeInfo")["symbols"]:
        name = item["symbol"]
        base = "k" + name[4:-4] if name.startswith("1000") else name[:-4]
        if name.endswith("USDT") and name.isascii() and item.get("contractType") == "PERPETUAL" and base in hl_names:
            symbols.append(name)
    with ThreadPoolExecutor(4) as pool:
        return {s: f for s, f in pool.map(one, symbols) if len(f)}


def pick_a(daily, day):
    """Scelte per `day` usando solo i giorni precedenti."""
    known = day - DAY
    o, h, l, c, v = (table(daily, k).loc[:known] for k in "ohlcv")
    if known not in o.index:
        raise RuntimeError(f"mancano le candele Aster del {known.date()}")
    volume = v.rolling(30, min_periods=30).mean().loc[known]
    spread = ((h - l) / o).rolling(14).mean().loc[known]
    move = (c / o - 1).loc[known]
    valid = (volume.rank(ascending=False) <= TOP) & (spread >= 0.05) & move.ne(0) & move.notna()
    best = move[valid].abs().sort_values(ascending=False, kind="stable").index[:SLOTS]
    return [(symbol, int(np.sign(move[symbol]))) for symbol in best]


def pick_c(daily, day):
    """Le scelte del conto A concordi con la direzione di Bitcoin del giorno prima."""
    bar = daily["BTCUSDT"].loc[day - DAY]
    return [(symbol, side) for symbol, side in pick_a(daily, day) if side * (bar["c"] - bar["o"]) > 0]


@lru_cache(maxsize=None)
def trade_a(symbol, side, day):
    bars = get(f"{ASTER}klines?symbol={symbol}&interval=1h&limit=24&startTime={ms(day)}&endTime={ms(day + DAY) - 1}")
    if not bars:
        return None
    entry, reason, exit_price, end = float(bars[0][1]), "Fine giornata", float(bars[-1][4]), ms(day + DAY)
    for t, o, h, l, *_ in bars:
        o, h, l = float(o), float(h), float(l)
        favorable, adverse = (h / entry - 1, 1 - l / entry) if side > 0 else (1 - l / entry, h / entry - 1)
        if adverse >= STOP:  # stop prima del target nella stessa ora: ipotesi prudente
            level = entry * (1 - side * STOP)
            reason, exit_price, end = "Stop", min(o, level) if side > 0 else max(o, level), t + 3_600_000
            break
        if favorable >= TARGET:
            reason, exit_price, end = "Target", entry * (1 + side * TARGET), t + 3_600_000
            break
    rates = get(f"{ASTER}fundingRate?symbol={symbol}&startTime={ms(day) + 60_000}&endTime={end}&limit=100")
    funding = side * sum(float(r["fundingRate"]) for r in rates)
    result = side * (exit_price / entry - 1) - 2 * COST - funding
    return {"ingresso": entry, "uscita": exit_price, "esito": reason, "usdt": MARGIN * LEVERAGE * result}


# ---------- Conto B ----------
def hl_daily(first, today, held):
    meta, contexts = get(HL, {"type": "metaAndAssetCtxs"})
    names = {m["name"] for m in meta["universe"]}
    volume = {m["name"]: float(x["dayNtlVlm"]) for m, x in zip(meta["universe"], contexts, strict=True)}
    # Le 45 più scambiate oggi bastano a contenere le prime 30 per volume medio mensile
    chosen = sorted(set(sorted(volume, key=volume.get, reverse=True)[:45]) | set(held))

    def one(coin):
        request = {"coin": coin, "interval": "1d", "startTime": ms(first - 420 * DAY), "endTime": ms(today) - 1}
        rows = get(HL, {"type": "candleSnapshot", "req": request})
        index = pd.to_datetime([r["t"] for r in rows], unit="ms").normalize()
        frame = pd.DataFrame([[float(r[k]) for k in "cv"] for r in rows], index, list("cv"))
        return coin, frame[~frame.index.duplicated()]

    with ThreadPoolExecutor(3) as pool:
        return {c: f for c, f in pool.map(one, chosen) if len(f)}, names


def channel(enter, leave):
    state = pd.DataFrame(np.nan, index=enter.index, columns=enter.columns)
    state[leave] = 0.0
    state[enter] = 1.0
    return state.ffill()


def weights_b(daily, day):
    """Pesi (quota del conto, negativi = short) per `day` usando solo le chiusure precedenti."""
    known = day - DAY
    c, v = table(daily, "c").loc[:known], table(daily, "v").loc[:known]
    if known not in c.index:
        raise RuntimeError(f"mancano le candele Hyperliquid del {known.date()}")
    returns = c.pct_change(fill_method=None)
    valid = c.notna() & (c.notna().rolling(120).sum() >= 120) & (returns.rolling(10).std() > 0)
    volume = (c * v).rolling(30).mean().where(valid).loc[known]
    valid = (volume.rank(ascending=False) <= TOP) & (volume > 0)
    signal = 0
    for n in WINDOWS:
        high, low, exit_low, exit_high = (c.rolling(n).max(), c.rolling(n).min(),
                                          c.rolling(n // 2).min(), c.rolling(n // 2).max())
        signal = signal + (channel(c >= high, c <= exit_low) - channel(c <= low, c >= exit_high)) / len(WINDOWS)
    inverse = (1 / returns.rolling(30, min_periods=20).std().loc[known].clip(lower=0.01)).where(valid)
    raw = (signal.loc[known] * inverse / inverse.sum()).fillna(0)
    gross = raw.abs().sum()
    if gross == 0:
        return raw
    volatility = (returns.fillna(0).tail(60) @ raw).std(ddof=0) * 365**0.5
    return raw * min(VOL_TARGET / max(volatility, 1e-6), 1 / gross)


@lru_cache(maxsize=None)
def hl_funding(coin, start, end):
    """Una sola richiesta per coin: l'API restituisce fino a 500 tassi orari, circa 20 giorni."""
    rows = get(HL, {"type": "fundingHistory", "coin": coin, "startTime": start, "endTime": end})
    return [(r["time"], float(r["fundingRate"])) for r in rows]


def result_b(daily, weights, previous, day, first, today):
    c = table(daily, "c")
    returns = (c.loc[day] / c.loc[day - DAY] - 1).reindex(weights.index).fillna(0)
    held = weights[weights.abs() > 1e-6]

    def funding(coin):
        rates = hl_funding(coin, ms(first) + 60_000, ms(min(today, first + 20 * DAY)) + 60_000)
        return held[coin] * sum(rate for t, rate in rates if ms(day) + 60_000 <= t < ms(day + DAY) + 60_000)

    with ThreadPoolExecutor(3) as pool:
        paid = sum(pool.map(funding, held.index))
    turnover = weights.sub(previous, fill_value=0).abs().sum()
    return float((weights * returns).sum() - paid - turnover * COST)


# ---------- Registro ----------
def slots(equity):
    return min(SLOTS, int(max(equity, 0) // MARGIN))  # senza margine non si apre


def run_trades(picks, day):
    rows = []
    for symbol, side in picks:
        result = trade_a(symbol, side, day)
        if result:
            rows.append({"giorno": day.date(), "contratto": symbol, "lato": "long" if side > 0 else "short", **result})
    return rows


def labels(picks):
    return [f"{s} {'long' if z > 0 else 'short'}" for s, z in picks]


def report(name, frame):
    curve, pnl = frame[f"{name}_conto"], frame[f"{name}_usdt"]
    drop = (curve / np.maximum(curve.cummax(), CAPITAL) - 1).min()
    print(f"Conto {name}: {curve.iloc[-1]:.2f} USDT | media {pnl.mean():+.2f}/giorno | giorni a +30: "
          f"{(pnl >= 30).sum()}/{len(frame)} | peggior giorno {pnl.min():.2f} | calo massimo {drop:.1%}")


def append(path, rows):
    if rows:
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False, float_format="%.6g")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=Path(__file__).parent / "dati")
    parser.add_argument("--start", help="solo al primo avvio; se manca parte dalla prossima mezzanotte UTC")
    args = parser.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    path = args.dir / "stato.json"
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    if path.exists():
        state = json.loads(path.read_text())
    else:
        start = pd.Timestamp(args.start) if args.start else today + DAY
        state = {"inizio": str(start.date()), "prossimo": str(start.date()), "A": CAPITAL, "B": CAPITAL, "pesi_B": {}}
    if "C" not in state:  # aggiunto a sfida iniziata: parte dalla prima giornata non ancora cominciata
        state["C"], state["inizio_C"] = CAPITAL, args.start or str((today + DAY).date())
    start_c = pd.Timestamp(state["inizio_C"])
    start, day = pd.Timestamp(state["inizio"]), pd.Timestamp(state["prossimo"])
    finish = start + DAYS * DAY
    if today < start:
        path.write_text(json.dumps(state, indent=1))
        print(f"Avvio fissato: primo giorno {start.date()}, ultimo {(finish - DAY).date()}")
        return

    hl, names = hl_daily(day, today, state["pesi_B"])
    aster = aster_daily(day, today, names)
    trades, balance, first = [], [], day
    trades_c, balance_c = [], []
    while day < min(today, finish, first + 20 * DAY):  # recuperi più lunghi: rilanciare
        done = run_trades(pick_a(aster, day)[:slots(state["A"])], day)
        trades += done
        pnl_a = sum(t["usdt"] for t in done)
        if day >= start_c:
            done = run_trades(pick_c(aster, day)[:slots(state["C"])], day)
            trades_c += done
            pnl_c = sum(t["usdt"] for t in done)
            state["C"] += pnl_c
            balance_c.append({"giorno": day.date(), "C_usdt": pnl_c, "C_conto": state["C"], "operazioni": len(done)})
        weights, previous = weights_b(hl, day), pd.Series(state["pesi_B"], dtype=float)
        pnl_b = state["B"] * result_b(hl, weights, previous, day, first, today)
        state["A"], state["B"] = state["A"] + pnl_a, state["B"] + pnl_b
        state["pesi_B"] = {k: round(float(x), 6) for k, x in weights.items() if abs(x) > 1e-6}
        balance.append({"giorno": day.date(), "A_usdt": pnl_a, "A_conto": state["A"], "B_usdt": pnl_b,
                        "B_conto": state["B"], "B_esposizione": weights.abs().sum()})
        day += DAY
    state["prossimo"] = str(day.date())
    append(args.dir / "operazioni_A.csv", trades)
    append(args.dir / "saldi.csv", balance)
    append(args.dir / "operazioni_C.csv", trades_c)
    append(args.dir / "saldi_C.csv", balance_c)

    if day == today and day < finish:  # posizioni di oggi, scritte prima di conoscerne l'esito
        now = weights_b(hl, day)
        state["oggi"] = {"giorno": str(day.date()),
                         "A": labels(pick_a(aster, day)[:slots(state["A"])]),
                         "C": labels(pick_c(aster, day)[:slots(state["C"])]) if day >= start_c else "non ancora partito",
                         "B": {k: round(float(x), 3) for k, x in now.items() if abs(x) > 1e-3}}
    else:
        state.pop("oggi", None)
    path.write_text(json.dumps(state, indent=1))

    log = args.dir / "saldi.csv"
    if log.exists():
        s = pd.read_csv(log)
        print(s.tail(7).round(2).to_string(index=False))
        report("A", s)
        report("B", s)
        log_c = args.dir / "saldi_C.csv"
        if log_c.exists():
            c = pd.read_csv(log_c)
            report("C", c)
            same = s[s["giorno"] >= state["inizio_C"]]["A_usdt"].sum()
            print(f"Dal {state['inizio_C']}: A {same:+.2f}, C {c['C_usdt'].sum():+.2f} ({c['operazioni'].sum()} operazioni)")
        print(f"Giorno {len(s)} di {DAYS}")
    print("Oggi:", json.dumps(state.get("oggi", "prova conclusa"), ensure_ascii=False))


if __name__ == "__main__":
    main()
