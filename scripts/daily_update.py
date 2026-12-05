"""
Daily post-close incremental update script
Purpose: fetch today's prices and news, compute today's features, and refresh the caches read by QuantTool/SentimentTool/RAGTool
Suggested schedule: run once after the US market close (16:00 ET) via cron or Task Scheduler
"""

import pandas as pd
import numpy as np
import joblib
import os
import time
import requests
from datetime import datetime, timedelta
from dotenv import load_dotenv
import ta

load_dotenv()
TIINGO_API_KEY = os.getenv("TIINGO_API_KEY")

TICKERS = [
    "AAPL", "MSFT", "GOOGL", "META", "AMZN", "NFLX", "TSLA", "ABNB",
    "NVDA", "AMD", "INTC", "QCOM", "AVGO", "MU", "ARM", "AMAT",
    "V", "MA", "PYPL", "COIN", "HOOD",
    "JPM", "GS", "BAC", "WFC", "MS", "BLK",
    "CRM", "NOW", "SNOW", "PLTR", "NET", "DDOG", "MDB",
    "WMT", "TGT", "COST", "EBAY", "SHOP",
    "UNH", "ISRG", "DXCM",
    "ENPH", "FSLR", "RIVN"
]

FEATURE_COLS = joblib.load("data/ml/feature_cols.pkl")
SCALER = joblib.load("data/ml/scaler.pkl")


# =========================
# Step 1: incremental price update
# =========================
def update_price(ticker):
    """Fetch only the last few days of prices and append to the existing CSV instead of re-downloading all history"""
    path = f"data/raw/{ticker}_price.csv"
    df_old = pd.read_csv(path, index_col=0)
    df_old.index = pd.to_datetime(df_old.index)
    last_date = df_old.index.max()

    start = (last_date + timedelta(days=1)).strftime("%Y-%m-%d")
    end = datetime.today().strftime("%Y-%m-%d")

    if start > end:
        return df_old  # already updated today, nothing to fetch

    url = f"https://api.tiingo.com/tiingo/daily/{ticker}/prices"
    params = {"startDate": start, "endDate": end, "token": TIINGO_API_KEY, "format": "json"}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    new = pd.DataFrame(resp.json())

    if len(new) == 0:
        return df_old  # market not closed yet / no new data

    out_new = pd.DataFrame({
        "Date": pd.to_datetime(new["date"]).dt.tz_localize(None),
        "Open": new["adjOpen"], "High": new["adjHigh"],
        "Low": new["adjLow"], "Close": new["adjClose"], "Volume": new["adjVolume"]
    }).set_index("Date")

    df_all = pd.concat([df_old, out_new])
    df_all = df_all[~df_all.index.duplicated(keep="last")].sort_index()
    df_all.to_csv(path)
    return df_all


# =========================
# Step 2: incremental technical indicators (only the last row, but computed over the last 70 days for window indicators)
# =========================
def compute_today_features(df_price, ticker):
    """Same logic as add_features in notebook 03, but only needs the recent window; returns the last row"""
    df = df_price.tail(70).copy()  # 70 days covers the longest window indicator (SMA_50)
    close = df["Close"]

    df["SMA_20"] = ta.trend.sma_indicator(close, window=20)
    df["SMA_50"] = ta.trend.sma_indicator(close, window=50)
    df["EMA_20"] = ta.trend.ema_indicator(close, window=20)
    df["RSI_14"] = ta.momentum.rsi(close, window=14)

    macd = ta.trend.MACD(close)
    df["MACD"] = macd.macd()
    df["MACD_signal"] = macd.macd_signal()
    df["MACD_diff"] = macd.macd_diff()

    bb = ta.volatility.BollingerBands(close, window=20)
    df["BB_upper"] = bb.bollinger_hband()
    df["BB_lower"] = bb.bollinger_lband()
    df["BB_width"] = bb.bollinger_wband()

    df["Volatility_20"] = close.pct_change().rolling(20).std()
    df["Return_1d"] = close.pct_change(1)
    df["Return_3d"] = close.pct_change(3)
    df["Return_5d"] = close.pct_change(5)

    today_row = df.iloc[[-1]].copy()  # last row only (today)
    today_row["ticker"] = ticker
    return today_row


# =========================
# Step 3: today's news + FinBERT sentiment (same logic as notebooks 05/06, limited to today)
# =========================
def scrape_today_news(ticker):
    """Same logic as scrape_finviz_news in notebook 05, filtered to today's news only"""
    import requests
    from bs4 import BeautifulSoup

    url = f"https://finviz.com/quote.ashx?t={ticker}"
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://finviz.com/"}
    resp = requests.get(url, headers=headers, timeout=10)
    soup = BeautifulSoup(resp.text, "html.parser")
    news_table = soup.find("table", {"id": "news-table"})

    news = []
    if news_table:
        rows = news_table.find_all("tr")
        current_date = None
        today_str = datetime.today().strftime("%b-%d-%y")  # e.g. "Jul-14-26"

        for row in rows:  # scan until past today, not just the first 15 rows
            cols = row.find_all("td")
            if len(cols) < 2:
                continue
            date_col = cols[0].text.strip()
            headline = cols[1].text.strip()

            if len(date_col) > 8:
                current_date = date_col.split(" ")[0]

            date_str = current_date
            if date_str == "Today":
                date_str = today_str

            # Keep only news whose date is actually today
            if date_str == today_str:
                news.append({"ticker": ticker, "date": date_str, "headline": headline})
            elif current_date is not None and date_str != today_str and len(news) > 0:
                # Reached an earlier date after collecting today's news: today's part is done, stop early
                break

    return news



def analyze_today_sentiment(news_list, sentiment_pipeline):
    if not news_list:
        return {"sentiment_mean": 0.0, "sentiment_pos_ratio": 0.0,
                "sentiment_neg_ratio": 0.0, "news_count_log": 0.0}

    headlines = [n["headline"][:512] for n in news_list]
    preds = sentiment_pipeline(headlines, batch_size=16)
    numeric = [1 if p["label"] == "positive" else -1 if p["label"] == "negative" else 0 for p in preds]

    return {
        "sentiment_mean": float(np.mean(numeric)),
        "sentiment_pos_ratio": float(np.mean([p["label"] == "positive" for p in preds])),
        "sentiment_neg_ratio": float(np.mean([p["label"] == "negative" for p in preds])),
        "news_count_log": float(np.log1p(len(news_list)))
    }


# =========================
# Step 4: assemble the full 23-dim feature row and standardize it with the existing scaler
# =========================
def build_today_row(price_features_row, sentiment_dict, sentiment_history):
    row = price_features_row.copy()
    for k, v in sentiment_dict.items():
        row[k] = v

    # sentiment_lag1/lag3/lag5 need past sentiment history (read from the cache, see main flow below)
    row["sentiment_lag1"] = sentiment_history.get("lag1", 0.0)
    row["sentiment_lag3"] = sentiment_history.get("lag3", 0.0)
    row["sentiment_lag5"] = sentiment_history.get("lag5", 0.0)

    X_today = row[FEATURE_COLS]
    X_today_scaled = pd.DataFrame(
        SCALER.transform(X_today.values.reshape(1, -1)),
        columns=FEATURE_COLS,
        index=row.index
    )
    return X_today_scaled


# =========================
# Main flow
# =========================
def run_daily_update(sentiment_pipeline):
    os.makedirs("data/daily_cache", exist_ok=True)
    all_today_rows = []

    for ticker in TICKERS:
        try:
            df_price = update_price(ticker)
            price_row = compute_today_features(df_price, ticker)

            news = scrape_today_news(ticker)
            sent = analyze_today_sentiment(news, sentiment_pipeline)

            # Simplification: fill sentiment_lag with today's value for now; could read real history from yesterday's cache
            sentiment_history = {"lag1": sent["sentiment_mean"],
                                  "lag3": sent["sentiment_mean"],
                                  "lag5": sent["sentiment_mean"]}

            today_scaled = build_today_row(price_row, sent, sentiment_history)
            today_scaled["ticker"] = ticker
            all_today_rows.append(today_scaled)

            print(f"{ticker} updated")
            time.sleep(2)
        except Exception as e:
            print(f"{ticker} update failed: {e}")

    df_cache = pd.concat(all_today_rows)
    df_cache.to_csv("data/daily_cache/today_features.csv")
    print(f"\nDaily cache updated, covering {len(df_cache)} tickers")



if __name__ == "__main__":
    from transformers import pipeline
    sentiment_pipeline = pipeline("text-classification", model="ProsusAI/finbert", device=-1)
    run_daily_update(sentiment_pipeline)
