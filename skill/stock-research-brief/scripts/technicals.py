#!/usr/bin/env python3
"""Compute a technical snapshot for one or more tickers and print JSON.

Usage:
    python technicals.py NVDA
    python technicals.py NVDA AAPL --period 2y
    python technicals.py NVDA --csv path/to/ohlcv.csv   # offline: Date,Open,High,Low,Close,Volume

Requires: pandas, yfinance (yfinance only when --csv is not used).
"""
import argparse
import json
import math
import sys

import pandas as pd


def load_prices(ticker: str, period: str, csv_path: str | None) -> pd.DataFrame:
    if csv_path:
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    else:
        try:
            import yfinance as yf
        except ImportError:
            sys.exit("yfinance is not installed. Run: pip install yfinance pandas")
        df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if len(df) < 60:
        raise ValueError(f"only {len(df)} rows of price data for {ticker}; need at least 60")
    return df


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    # Wilder's smoothing, same definition as most charting tools
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    return (100 - 100 / (1 + rs)).fillna(100)


def pct(a: float, b: float) -> float:
    return round((a / b - 1) * 100, 2)


def r(x, n=2):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def snapshot(ticker: str, df: pd.DataFrame) -> dict:
    close, vol = df["Close"], df["Volume"]
    last = float(close.iloc[-1])

    sma = {w: close.rolling(w).mean() for w in (20, 50, 200)}
    rsi14 = rsi(close)
    ema12, ema26 = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal
    bb_mid, bb_std = sma[20], close.rolling(20).std()
    bb_pct_b = (close - (bb_mid - 2 * bb_std)) / (4 * bb_std)
    daily_ret = close.pct_change()
    vol20 = daily_ret.rolling(20).std() * math.sqrt(252) * 100

    window = close.tail(252)
    drawdown = (window / window.cummax() - 1).min() * 100

    def ret(days):
        return pct(last, float(close.iloc[-days - 1])) if len(close) > days else None

    # Historical analogs: past days in this ticker's own history with a similar
    # RSI level and the same MACD-histogram sign, and what happened afterwards.
    cur_rsi, cur_sign = float(rsi14.iloc[-1]), hist.iloc[-1] > 0
    fwd5 = close.shift(-5) / close - 1
    fwd20 = close.shift(-20) / close - 1
    mask = (rsi14.sub(cur_rsi).abs() <= 5) & ((hist > 0) == cur_sign)
    mask.iloc[-20:] = False  # exclude days whose forward window is incomplete
    mask.iloc[:30] = False   # exclude indicator warm-up period
    analogs = {
        "n_cases": int(mask.sum()),
        "fwd_5d_median_pct": r(fwd5[mask].median() * 100) if mask.any() else None,
        "fwd_5d_up_rate": r(fwd5[mask].gt(0).mean(), 3) if mask.any() else None,
        "fwd_20d_median_pct": r(fwd20[mask].median() * 100) if mask.any() else None,
        "fwd_20d_up_rate": r(fwd20[mask].gt(0).mean(), 3) if mask.any() else None,
        "baseline_20d_up_rate": r(fwd20.iloc[30:-20].gt(0).mean(), 3),
    }

    macd_cross = None
    if len(hist) > 5:
        recent = hist.tail(6)
        flips = (recent.gt(0) != recent.gt(0).shift()).iloc[1:]
        if flips.any():
            macd_cross = "bullish" if hist.iloc[-1] > 0 else "bearish"

    return {
        "ticker": ticker.upper(),
        "data_as_of": str(df.index[-1])[:10],
        "rows": len(df),
        "price": r(last),
        "returns_pct": {"1d": ret(1), "5d": ret(5), "20d": ret(20), "60d": ret(60), "252d": ret(252)},
        "trend": {
            f"vs_sma{w}_pct": (pct(last, float(s.iloc[-1])) if not math.isnan(s.iloc[-1]) else None)
            for w, s in sma.items()
        },
        "momentum": {
            "rsi14": r(cur_rsi, 1),
            "rsi_zone": "overbought" if cur_rsi > 70 else "oversold" if cur_rsi < 30 else "neutral",
            "macd": r(macd.iloc[-1], 4),
            "macd_signal": r(signal.iloc[-1], 4),
            "macd_hist": r(hist.iloc[-1], 4),
            "macd_cross_last_5d": macd_cross,
        },
        "volatility": {
            "bollinger_pct_b": r(bb_pct_b.iloc[-1], 2),
            "realized_vol_20d_annualized_pct": r(vol20.iloc[-1], 1),
            "max_drawdown_252d_pct": r(drawdown, 1),
            "from_52w_high_pct": pct(last, float(window.max())),
            "from_52w_low_pct": pct(last, float(window.min())),
        },
        "volume": {"vs_20d_avg": r(float(vol.iloc[-1]) / float(vol.tail(20).mean()), 2)},
        "historical_analogs": analogs,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--period", default="2y", help="yfinance period, e.g. 1y, 2y, 5y (default 2y)")
    ap.add_argument("--csv", help="read OHLCV from a CSV instead of yfinance (single ticker)")
    args = ap.parse_args()
    if args.csv and len(args.tickers) > 1:
        ap.error("--csv works with a single ticker only")

    out = []
    for t in args.tickers:
        try:
            out.append(snapshot(t, load_prices(t, args.period, args.csv)))
        except Exception as e:  # report per-ticker failures without aborting the batch
            out.append({"ticker": t.upper(), "error": str(e)})
    print(json.dumps(out[0] if len(out) == 1 else out, indent=2))


if __name__ == "__main__":
    main()
