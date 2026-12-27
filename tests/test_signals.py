import numpy as np
import pandas as pd
import pytest

from backtest import MAX_DAYS, ROUND_TRIP_COST, difference_interval, run_backtest, summarize
from indicators import MIN_BARS, add_indicators, completed_days, describe


def make_prices(n=300, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {"Open": open_, "High": np.maximum(open_, close) * 1.005,
         "Low": np.minimum(open_, close) * 0.995, "Close": close},
        index=pd.bdate_range("2024-01-01", periods=n),
    )


def bars(rows, score=80.0, atr=10.0):
    """Prima riga = giorno del segnale; le altre non generano segnali."""
    df = pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], dtype=float,
                      index=pd.bdate_range("2024-01-01", periods=len(rows)))
    df["ATR"] = atr
    df["Score"] = [score] + [50.0] * (len(rows) - 1)
    return df


SIGNAL = (100, 101, 99, 100)
QUIET = (100, 101, 99, 100)
COST_R = ROUND_TRIP_COST * 100 / 10


@pytest.mark.parametrize("side,score", [(1, 80.0), (-1, 20.0)])
@pytest.mark.parametrize("move,outcome,gross", [(1, "Target", 1.0), (-1, "Stop", -1.0)])
def test_target_and_stop(side, score, move, outcome, gross):
    end = 100 + side * move * 12
    day = (100, max(100, end), min(100, end), end)
    log = run_backtest("X", bars([SIGNAL, day], score), side)
    assert log["Esito"].tolist() == [outcome]
    assert log["R"].iloc[0] == pytest.approx(gross - COST_R)


def test_same_day_stop_and_target_counts_as_stop():
    log = run_backtest("X", bars([SIGNAL, (100, 115, 85, 100)]), 1)
    assert log["Esito"].iloc[0] == "Stop"


def test_gap_through_stop_exits_at_open():
    log = run_backtest("X", bars([SIGNAL, QUIET, (70, 75, 65, 72)]), 1)
    assert log["R"].iloc[0] == pytest.approx(-3.0 - COST_R)


def test_expiry_and_open_trades():
    expired = run_backtest("X", bars([SIGNAL] + [QUIET] * MAX_DAYS), 1)
    assert expired["Esito"].tolist() == ["Scadenza"]
    still_open = run_backtest("X", bars([SIGNAL] + [QUIET] * (MAX_DAYS - 1)), 1)
    assert still_open["Esito"].tolist() == ["Aperta"]
    assert summarize(still_open)["n"] == 0


def test_signal_on_last_bar_has_no_trade_yet():
    assert run_backtest("X", bars([SIGNAL]), 1).empty


def test_trades_never_overlap():
    log = run_backtest("X", add_indicators(make_prices()), 1, every_day=True)
    done = log.dropna(subset=["Data uscita"])
    assert len(done) > 10
    assert (done["Data segnale"].iloc[1:].to_numpy() >= done["Data uscita"].iloc[:-1].to_numpy()).all()


def test_indicators_do_not_use_future_data():
    prices = make_prices()
    full = add_indicators(prices)
    pd.testing.assert_frame_equal(full.iloc[:200], add_indicators(prices.iloc[:200]), check_freq=False)


def test_score_needs_enough_history_and_is_bounded():
    score = add_indicators(make_prices())["Score"]
    assert score.iloc[: MIN_BARS - 1].isna().all()
    assert score.iloc[MIN_BARS - 1:].between(5, 95).all()


def test_flat_price_is_neutral():
    prices = make_prices(100)
    prices[:] = 100.0
    last = add_indicators(prices).iloc[-1]
    assert (last["RSI"], last["Score"], describe(last)) == (50, 50, "Neutrale")


def test_only_gains_gives_rsi_100():
    prices = make_prices(100)
    for column in prices:
        prices[column] = np.linspace(100, 200, 100)
    assert add_indicators(prices)["RSI"].iloc[-1] == pytest.approx(100)


def test_summary_wilson_interval():
    stats = summarize(pd.DataFrame({"R": [1.0] * 64 + [-1.0] * 36}))
    assert stats["win_rate"] == pytest.approx(64)
    assert (stats["low"], stats["high"]) == (pytest.approx(54.2, abs=0.1), pytest.approx(72.7, abs=0.1))


@pytest.mark.parametrize("ticker,now,kept", [
    ("AAPL", "2024-01-05 18:00", 4),     # venerdì, mercato USA aperto
    ("AAPL", "2024-01-06 03:00", 4),     # a New York è ancora venerdì
    ("AAPL", "2024-01-06 12:00", 5),
    ("BTC-USD", "2024-01-06 03:00", 5),  # le cripto chiudono a mezzanotte UTC
])
def test_day_in_progress_is_dropped(ticker, now, kept):
    assert len(completed_days(make_prices(5), ticker, pd.Timestamp(now, tz="UTC"))) == kept


def test_difference_interval_separates_edge_from_noise():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2021-01-01", periods=1000)
    base = pd.DataFrame({"Data segnale": dates, "R": rng.choice([1.0, -1.0], 1000)})
    low, high = difference_interval(base.iloc[::3], base)
    assert low < 0 < high
    low, _ = difference_interval(base.assign(R=base["R"] + 0.5), base)
    assert low > 0
