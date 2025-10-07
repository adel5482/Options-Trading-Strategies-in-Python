"""Utilities to replicate the logic of the TradingView *SPX Pro — Master Indicator* in Python.

The original indicator was authored in Pine Script (version 6).  This module
translates the core calculations into pandas based routines so that the signal
generation process can be reproduced in research notebooks and backtests.  The
focus of the port is transparency – every intermediate value (RSI, MACD,
volatility bands, regime filters, etc.) is exposed as a column on the returned
``DataFrame`` which makes it easy to audit the trading logic.

Example
-------
To run the indicator on a CSV file that contains OHLCV data::

    python spx_pro_core_plus.py --csv path/to/data.csv --date-column Date

The script expects ``Open``, ``High``, ``Low``, ``Close`` and ``Volume``
columns.  The resulting console output shows the most recent signals and the
calculated Fibonacci retracement levels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import argparse

import numpy as np
import pandas as pd


@dataclass
class SPXProConfig:
    """Configuration parameters that mirror the Pine Script inputs."""

    # RSI settings
    rsi_length: int = 14
    rsi_overbought: int = 70
    rsi_oversold: int = 30

    # MACD settings
    macd_fast_length: int = 12
    macd_slow_length: int = 26
    macd_signal_length: int = 9

    # Moving averages
    ma_type: str = "EMA"
    ma_fast_len: int = 21
    ma_slow_len: int = 50
    ma_trend_len: int = 200

    # Bollinger / Keltner channels
    bb_length: int = 20
    bb_mult: float = 2.0
    use_kc_squeeze: bool = True
    bb_width_threshold: float = 0.10
    kc_length: int = 20
    kc_mult: float = 1.5

    # Volatility / ATR stop
    atr_length: int = 14
    atr_multiplier: float = 2.0

    # Volume confirmation
    vol_len: int = 20
    vol_multiplier: float = 1.2

    # Regime filter
    enable_regime_filter: bool = True
    adx_len: int = 14
    adx_trend_threshold: float = 20.0

    # Candle strength weights
    enable_candle_strength: bool = True
    tf_5: str = "5m"
    tf_15: str = "15m"
    cs_body_rng_weight: float = 0.6
    cs_wick_balance_weight: float = 0.2
    cs_rel_volume_weight: float = 0.2

    # Auto Fibonacci
    enable_fib: bool = True
    fib_lookback: int = 200
    fib_levels_str: str = "0,0.236,0.382,0.5,0.618,0.786,1.0"


def _ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def _sma(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(window=length, min_periods=length).mean()


def moving_average(series: pd.Series, length: int, ma_type: str) -> pd.Series:
    if ma_type.upper() == "EMA":
        return _ema(series, length)
    if ma_type.upper() == "SMA":
        return _sma(series, length)
    raise ValueError(f"Unsupported moving average type: {ma_type}")


def rsi(series: pd.Series, length: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi_value = 100 - (100 / (1 + rs))
    return rsi_value.fillna(0)


def macd(series: pd.Series, fast: int, slow: int, signal: int) -> Tuple[pd.Series, pd.Series, pd.Series]:
    fast_ma = _ema(series, fast)
    slow_ma = _ema(series, slow)
    macd_line = fast_ma - slow_ma
    macd_signal = _ema(macd_line, signal)
    histogram = macd_line - macd_signal
    return macd_line, macd_signal, histogram


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    ranges = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1)


def atr(df: pd.DataFrame, length: int) -> pd.Series:
    return true_range(df).ewm(alpha=1 / length, adjust=False).mean()


def dmi_adx(df: pd.DataFrame, length: int) -> Tuple[pd.Series, pd.Series, pd.Series]:
    up_move = df["high"].diff()
    down_move = -df["low"].diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = true_range(df)
    tr_smoothed = tr.ewm(alpha=1 / length, adjust=False).mean()

    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / length, adjust=False).mean() / tr_smoothed
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / length, adjust=False).mean() / tr_smoothed

    dx = 100 * (plus_di.subtract(minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    adx = dx.ewm(alpha=1 / length, adjust=False).mean()
    return plus_di.fillna(0), minus_di.fillna(0), adx.fillna(0)


def bollinger_bands(series: pd.Series, length: int, mult: float) -> Tuple[pd.Series, pd.Series, pd.Series]:
    basis = _sma(series, length)
    stdev = series.rolling(window=length, min_periods=length).std()
    upper = basis + stdev * mult
    lower = basis - stdev * mult
    return upper, lower, basis


def keltner_channels(df: pd.DataFrame, length: int, mult: float) -> Tuple[pd.Series, pd.Series, pd.Series]:
    mid = _ema(df["close"], length)
    atr_val = atr(df, length)
    upper = mid + atr_val * mult
    lower = mid - atr_val * mult
    return upper, lower, mid


def candle_strength(df: pd.DataFrame, weights: Tuple[float, float, float]) -> pd.Series:
    body_range_weight, wick_balance_weight, rel_vol_weight = weights

    rng = df["high"] - df["low"]
    body = (df["close"] - df["open"]).abs()
    wick_up = df["high"] - df[["close", "open"]].max(axis=1)
    wick_down = df[["close", "open"]].min(axis=1) - df["low"]

    body_ratio = np.where(rng != 0, body / rng, 0)
    wick_balance = np.where(rng != 0, 1 - (np.maximum(wick_up, wick_down) / rng), 0.5)

    vol_avg = df["volume"].rolling(window=20, min_periods=1).mean()
    vol_score = np.where(vol_avg != 0, df["volume"] / vol_avg, 1.0)
    vol_score_norm = np.minimum(vol_score, 2.0) / 2.0

    strength = (
        body_range_weight * body_ratio
        + wick_balance_weight * wick_balance
        + rel_vol_weight * vol_score_norm
    )
    return pd.Series(strength, index=df.index)


def resample_to_timeframe(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    if rule.isdigit():
        pandas_rule = f"{rule}T"
    elif rule.lower().endswith("m"):
        pandas_rule = f"{rule[:-1]}T"
    elif rule.lower().endswith("h"):
        pandas_rule = f"{rule[:-1]}H"
    else:
        pandas_rule = rule

    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    return df.resample(pandas_rule).agg(agg).dropna(how="any")


def parse_fib_levels(levels: str) -> Iterable[float]:
    for entry in levels.split(","):
        entry = entry.strip()
        if not entry:
            continue
        try:
            yield float(entry)
        except ValueError:
            raise ValueError(f"Invalid Fibonacci level: {entry}") from None


def compute_spx_pro_core_plus(
    df: pd.DataFrame,
    config: Optional[SPXProConfig] = None,
    higher_timeframes: Optional[Dict[str, pd.DataFrame]] = None,
) -> Tuple[pd.DataFrame, Optional[Dict[float, float]]]:
    """Compute indicator values and signals for the supplied OHLCV data."""

    if config is None:
        config = SPXProConfig()

    data = df.copy().sort_index()
    required_cols = {"open", "high", "low", "close", "volume"}
    missing = required_cols - set(map(str.lower, data.columns))
    if missing:
        raise ValueError(f"Input data is missing required columns: {sorted(missing)}")

    # Normalise column names to lower-case.
    data = data.rename(columns={col: col.lower() for col in data.columns})

    data["rsi"] = rsi(data["close"], config.rsi_length)
    data["rsi_bull"] = data["rsi"] < config.rsi_oversold
    data["rsi_bear"] = data["rsi"] > config.rsi_overbought

    macd_line, macd_signal, _ = macd(
        data["close"], config.macd_fast_length, config.macd_slow_length, config.macd_signal_length
    )
    data["macd_line"] = macd_line
    data["macd_signal"] = macd_signal
    data["macd_bull"] = (macd_line > macd_signal) & (macd_line.shift(1) <= macd_signal.shift(1))
    data["macd_bear"] = (macd_line < macd_signal) & (macd_line.shift(1) >= macd_signal.shift(1))

    bb_upper, bb_lower, bb_basis = bollinger_bands(data["close"], config.bb_length, config.bb_mult)
    data["bb_upper"] = bb_upper
    data["bb_lower"] = bb_lower
    data["bb_basis"] = bb_basis
    data["bb_bull"] = (data["close"] < bb_lower) & (data["close"].shift(1) >= bb_lower.shift(1))
    data["bb_bear"] = (data["close"] > bb_upper) & (data["close"].shift(1) <= bb_upper.shift(1))

    kc_upper, kc_lower, kc_mid = keltner_channels(data, config.kc_length, config.kc_mult)
    data["kc_upper"] = kc_upper
    data["kc_lower"] = kc_lower
    data["kc_mid"] = kc_mid

    data["bb_width"] = np.where(bb_basis != 0, (bb_upper - bb_lower) / bb_basis, np.nan)
    if config.use_kc_squeeze:
        data["bb_squeeze"] = (bb_upper < kc_upper) & (bb_lower > kc_lower)
    else:
        data["bb_squeeze"] = data["bb_width"] < config.bb_width_threshold

    data["ma_fast"] = moving_average(data["close"], config.ma_fast_len, config.ma_type)
    data["ma_slow"] = moving_average(data["close"], config.ma_slow_len, config.ma_type)
    data["ma_trend"] = moving_average(data["close"], config.ma_trend_len, config.ma_type)

    data["trend_bull"] = (data["ma_fast"] > data["ma_slow"]) & (data["ma_slow"] > data["ma_trend"])
    data["trend_bear"] = (data["ma_fast"] < data["ma_slow"]) & (data["ma_slow"] < data["ma_trend"])

    data["atr"] = atr(data, config.atr_length)
    data["stop_long"] = data["close"] - data["atr"] * config.atr_multiplier
    data["stop_short"] = data["close"] + data["atr"] * config.atr_multiplier
    data["active_stop"] = np.where(data["trend_bull"], data["stop_long"], data["stop_short"])

    data["vol_sma"] = _sma(data["volume"], config.vol_len)
    data["vol_ok"] = data["volume"] > (data["vol_sma"] * config.vol_multiplier)

    data["pdi"], data["mdi"], data["adx"] = dmi_adx(data, config.adx_len)
    data["is_trending"] = data["adx"] >= config.adx_trend_threshold

    bull_components = ["rsi_bull", "macd_bull", "bb_bull", "trend_bull"]
    bear_components = ["rsi_bear", "macd_bear", "bb_bear", "trend_bear"]
    data["bull_score"] = data[bull_components].sum(axis=1)
    data["bear_score"] = data[bear_components].sum(axis=1)
    data["regular_buy"] = (data["bull_score"] >= 3) & data["vol_ok"]
    data["regular_sell"] = (data["bear_score"] >= 3) & data["vol_ok"]

    # Candle strength calculations
    if config.enable_candle_strength:
        weights = (
            config.cs_body_rng_weight,
            config.cs_wick_balance_weight,
            config.cs_rel_volume_weight,
        )

        if higher_timeframes is None:
            higher_timeframes = {}

        tf5 = higher_timeframes.get(
            config.tf_5,
            resample_to_timeframe(data, config.tf_5) if not data.index.inferred_type == "integer" else None,
        )
        tf15 = higher_timeframes.get(
            config.tf_15,
            resample_to_timeframe(data, config.tf_15) if not data.index.inferred_type == "integer" else None,
        )

        cs5 = candle_strength(tf5, weights) if tf5 is not None and not tf5.empty else None
        cs15 = candle_strength(tf15, weights) if tf15 is not None and not tf15.empty else None

        cs5_aligned = cs5.reindex(data.index, method="ffill") if cs5 is not None else None
        cs15_aligned = cs15.reindex(data.index, method="ffill") if cs15 is not None else None

        if cs5_aligned is not None and cs15_aligned is not None:
            data["cs_combo"] = 0.5 * cs5_aligned + 0.5 * cs15_aligned
            data["ok_cs"] = data["cs_combo"].fillna(1.0) >= 0.4
        else:
            data["cs_combo"] = np.nan
            data["ok_cs"] = True
    else:
        data["cs_combo"] = np.nan
        data["ok_cs"] = True

    if config.enable_regime_filter:
        data["buy_signal"] = data["regular_buy"] & data["is_trending"] & data["ok_cs"]
        data["sell_signal"] = data["regular_sell"] & data["is_trending"] & data["ok_cs"]
    else:
        data["buy_signal"] = data["regular_buy"] & data["ok_cs"]
        data["sell_signal"] = data["regular_sell"] & data["ok_cs"]

    # Auto Fibonacci levels – returned separately for the most recent bar.
    fib_levels = None
    if config.enable_fib and len(data) >= config.fib_lookback:
        swing_high = data["high"].rolling(window=config.fib_lookback, min_periods=1).max()
        swing_low = data["low"].rolling(window=config.fib_lookback, min_periods=1).min()
        sma5 = _sma(data["close"], 5)
        direction_up = data["close"] >= sma5
        fib_range = (swing_high - swing_low).abs()

        latest = data.index[-1]
        dir_up = bool(direction_up.loc[latest])
        rng = float(fib_range.loc[latest])
        high = float(swing_high.loc[latest])
        low = float(swing_low.loc[latest])

        levels = {}
        for lvl in parse_fib_levels(config.fib_levels_str):
            price = (low + rng * lvl) if dir_up else (high - rng * lvl)
            levels[float(lvl)] = price
        fib_levels = levels

    return data, fib_levels


def load_ohlcv(path: str, date_column: str = "Date") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=[date_column])
    df = df.set_index(date_column)
    rename_map = {col: col.lower() for col in df.columns}
    df = df.rename(columns=rename_map)
    return df[["open", "high", "low", "close", "volume"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the SPX Pro Core+ indicator on OHLCV data")
    parser.add_argument("--csv", required=True, help="Path to a CSV file with OHLCV data")
    parser.add_argument(
        "--date-column", default="Date", help="Name of the column containing timestamps (default: Date)"
    )
    args = parser.parse_args()

    df = load_ohlcv(args.csv, args.date_column)
    results, fib_levels = compute_spx_pro_core_plus(df)

    print(results[["buy_signal", "sell_signal", "bull_score", "bear_score"]].tail())
    if fib_levels:
        print("\nLatest Fibonacci levels:")
        for level, price in fib_levels.items():
            print(f"  Level {level:.3f}: {price:.2f}")


if __name__ == "__main__":
    main()

