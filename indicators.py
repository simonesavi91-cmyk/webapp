"""Indicatori tecnici e punteggio: regole scritte, uguali per scanner, analisi AI e verifica storica."""

import numpy as np
import pandas as pd

MIN_BARS = 60  # serve abbastanza storia perché la EMA 50 sia significativa
BUY_THRESHOLD = 65
SELL_THRESHOLD = 35


def _wilder(series: pd.Series, period: int = 14) -> pd.Series:
    return series.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def completed_days(prices: pd.DataFrame, ticker: str, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Scarta la giornata in corso: i suoi segnali potrebbero sparire prima della chiusura."""
    zone = prices.index.tz or ("UTC" if ticker.endswith("-USD") else "America/New_York")
    today = (now or pd.Timestamp.now(tz="UTC")).tz_convert(zone).date()
    return prices[prices.index.date < today]


def add_indicators(prices: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge RSI, EMA, Bollinger, ATR e punteggio. Ogni riga usa solo dati fino a quel giorno."""
    df = prices[["Open", "High", "Low", "Close"]].dropna().copy()
    close = df["Close"]

    delta = close.diff()
    gain = _wilder(delta.clip(lower=0))
    loss = _wilder(-delta.clip(upper=0))
    total = gain + loss
    # Prezzo immobile: RSI neutro invece di una divisione 0/0
    df["RSI"] = (100 * gain / total.where(total > 0)).where(total != 0, 50.0)

    df["EMA20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA50"] = close.ewm(span=50, adjust=False).mean()
    middle = close.rolling(20).mean()
    deviation = close.rolling(20).std()
    df["BB_UP"] = middle + 2 * deviation
    df["BB_LOW"] = middle - 2 * deviation

    previous = close.shift()
    true_range = pd.concat(
        [df["High"] - df["Low"], (df["High"] - previous).abs(), (df["Low"] - previous).abs()], axis=1
    ).max(axis=1)
    df["ATR"] = _wilder(true_range)

    df["Score"] = _score(df)
    df.loc[df.index[: MIN_BARS - 1], "Score"] = np.nan
    return df


def _score(df: pd.DataFrame) -> pd.Series:
    rsi, close = df["RSI"], df["Close"]
    fast, slow = df["EMA20"], df["EMA50"]
    up, down = (close > fast) & (fast > slow), (close < fast) & (fast < slow)
    flat = df["BB_UP"] <= df["BB_LOW"]
    score = pd.Series(50.0, index=df.index)
    score += np.select([rsi < 30, rsi < 40, rsi > 70, rsi > 60], [25, 10, -25, -10], 0)
    score += np.select([up, down], [15, -15], 0)
    score += np.select([flat, close <= df["BB_LOW"], close >= df["BB_UP"]], [0, 15, -15], 0)
    return score.clip(5, 95)


def describe(row: pd.Series) -> str:
    """Spiega a parole il punteggio di una riga."""
    labels = []
    if row["RSI"] < 30:
        labels.append("RSI Ipervenduto")
    elif row["RSI"] < 40:
        labels.append("RSI Basso")
    elif row["RSI"] > 70:
        labels.append("RSI Ipercomprato")
    elif row["RSI"] > 60:
        labels.append("RSI Alto")

    if row["Close"] > row["EMA20"] > row["EMA50"]:
        labels.append("Trend Rialzista")
    elif row["Close"] < row["EMA20"] < row["EMA50"]:
        labels.append("Trend Ribassista")

    if row["BB_UP"] > row["BB_LOW"]:
        if row["Close"] <= row["BB_LOW"]:
            labels.append("Sotto Banda Inf.")
        elif row["Close"] >= row["BB_UP"]:
            labels.append("Sopra Banda Sup.")
    return ", ".join(labels) or "Neutrale"
