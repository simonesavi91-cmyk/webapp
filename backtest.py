"""Verifica storica dei segnali: ogni segnale passato diventa una riga con il suo esito, perdite comprese.

Regole fisse, decise prima di guardare i risultati:
- segnale a chiusura giornaliera, ingresso all'apertura successiva;
- stop a 1 ATR e target a 1 ATR (rischio/rendimento 1:1);
- chiusura forzata dopo MAX_DAYS sedute;
- se stop e target cadono nella stessa giornata si conta lo stop (ipotesi prudente);
- una sola operazione aperta per volta su ogni asset, costi inclusi.
"""

from math import sqrt

import numpy as np
import pandas as pd

from indicators import BUY_THRESHOLD, SELL_THRESHOLD

MAX_DAYS = 10
ROUND_TRIP_COST = 0.002  # 0,2% tra acquisto e vendita (commissioni + spread), stima
COLUMNS = ["Ticker", "Direzione", "Data segnale", "Punteggio", "Ingresso", "Stop", "Target",
           "Data uscita", "Uscita", "Esito", "R"]


def _simulate(bars: dict, start: int, side: int, risk: float) -> tuple[int, float, str] | None:
    """Restituisce (indice uscita, prezzo, esito), oppure None se l'operazione è ancora aperta."""
    entry = bars["Open"][start]
    stop, target = entry - side * risk, entry + side * risk
    end = start + MAX_DAYS - 1
    for i in range(start, min(end + 1, len(bars["Open"]))):
        open_, high, low = bars["Open"][i], bars["High"][i], bars["Low"][i]
        # Apertura in gap oltre il livello: si esce al prezzo di apertura, non al livello
        if side * (open_ - stop) <= 0:
            return i, open_, "Stop"
        if side * (open_ - target) >= 0:
            return i, open_, "Target"
        if (low <= stop) if side == 1 else (high >= stop):
            return i, stop, "Stop"
        if (high >= target) if side == 1 else (low <= target):
            return i, target, "Target"
    if end < len(bars["Open"]):
        return end, bars["Close"][end], "Scadenza"
    return None


def run_backtest(ticker: str, df: pd.DataFrame, side: int, every_day: bool = False) -> pd.DataFrame:
    """Registro delle operazioni. side: 1 rialzo, -1 ribasso.

    every_day=True ignora il punteggio: serve da termine di paragone.
    """
    score = df["Score"].to_numpy()
    if every_day:
        active = ~np.isnan(score)
    else:
        active = score >= BUY_THRESHOLD if side == 1 else score <= SELL_THRESHOLD

    bars = {name: df[name].to_numpy() for name in ("Open", "High", "Low", "Close")}
    atr = df["ATR"].to_numpy()
    rows, free_from = [], 0
    for i in np.flatnonzero(active[:-1]):
        if i < free_from or not atr[i] > 0:
            continue
        entry, risk = bars["Open"][i + 1], atr[i]
        levels = [ticker, side, df.index[i], score[i], entry, entry - side * risk, entry + side * risk]
        result = _simulate(bars, i + 1, side, risk)
        if result is None:
            rows.append([*levels, pd.NaT, np.nan, "Aperta", np.nan])
            break
        exit_bar, exit_price, outcome = result
        r = (side * (exit_price - entry) - ROUND_TRIP_COST * entry) / risk
        rows.append([*levels, df.index[exit_bar], exit_price, outcome, r])
        free_from = exit_bar

    log = pd.DataFrame(rows, columns=COLUMNS)
    log["Direzione"] = log["Direzione"].map({1: "Rialzo", -1: "Ribasso"})
    return log


def summarize(log: pd.DataFrame) -> dict:
    """Percentuale di operazioni in guadagno (al netto dei costi) con intervallo di Wilson al 95%."""
    r = log["R"].dropna()
    n = len(r)
    if n == 0:
        return {"n": 0, "win_rate": np.nan, "low": np.nan, "high": np.nan, "avg_r": np.nan, "total_r": 0.0}
    p, z = float((r > 0).mean()), 1.96
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    margin = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"n": n, "win_rate": 100 * p, "low": 100 * (center - margin), "high": 100 * (center + margin),
            "avg_r": float(r.mean()), "total_r": float(r.sum())}


def difference_interval(log: pd.DataFrame, baseline: pd.DataFrame, draws: int = 2000) -> tuple[float, float]:
    """Intervallo al 95% della differenza di R medio rispetto al paragone.

    Ricampiona mesi interi: le operazioni dello stesso periodo si muovono insieme e non sono prove indipendenti.
    """
    monthly = []
    for frame in (log, baseline):
        done = frame.dropna(subset=["R"])
        monthly.append(done.groupby(pd.to_datetime(done["Data segnale"]).dt.strftime("%Y-%m"))["R"].agg(["sum", "count"]))
    table = pd.concat(monthly, axis=1, keys=["log", "base"]).fillna(0).to_numpy()
    picks = np.random.default_rng(0).integers(0, len(table), (draws, len(table)))
    totals = table[picks].sum(axis=1)
    valid = totals[(totals[:, 1] > 0) & (totals[:, 3] > 0)]
    differences = valid[:, 0] / valid[:, 1] - valid[:, 2] / valid[:, 3]
    low, high = np.percentile(differences, [2.5, 97.5])
    return float(low), float(high)
