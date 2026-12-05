import os
import re
import json
import sqlite3
import time
import joblib

import pandas as pd
import numpy as np
import yfinance as yf
import ta

from datetime import datetime, timezone
from typing import TypedDict, Annotated, Sequence, Optional
from dotenv import load_dotenv

load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

import chromadb
from sentence_transformers import SentenceTransformer


# =========================
# Global loading
# =========================
BEST_MODEL   = joblib.load("data/models/best_model.pkl")
BEST_NAME    = joblib.load("data/models/best_model_name.pkl")
SHAP_IMP     = pd.read_csv("data/models/shap/shap_importance.csv")
SCHEMA       = joblib.load("data/ml/schema.pkl")
SCALER       = joblib.load("data/ml/scaler.pkl")
SENTIMENT_DF = pd.read_csv("data/sentiment/news_with_sentiment.csv")
try:
    SIMILAR_CASE_INDEX = joblib.load("data/models/similar_case_index.pkl")
    SIMILAR_CASE_INFO  = pd.read_csv("data/models/similar_case_info.csv", parse_dates=["date"])
except FileNotFoundError:
    SIMILAR_CASE_INDEX = None
    SIMILAR_CASE_INFO  = None
    print("Warning: similar_case_index not found; SimilarCaseTool will be unavailable")


# Precomputed feature cache for QuantTool (from notebook 08; already scaled, fed directly to the model)
X_TEST_CACHE = pd.read_csv("data/ml/X_test.csv",   index_col=0, parse_dates=True)
META_CACHE   = pd.read_csv("data/ml/test_meta.csv", index_col=0, parse_dates=True)
print(f"X_TEST_CACHE: {X_TEST_CACHE.shape}, tickers: {META_CACHE['ticker'].nunique()}")

print("Loading Sentence Transformer...")
EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")

# ticker -> sector mapping, used by RAGTool to retrieve sector/macro news
SECTOR_MAP = {
    "NVDA": "semiconductor", "AMD": "semiconductor", "INTC": "semiconductor",
    "QCOM": "semiconductor", "AVGO": "semiconductor", "MU": "semiconductor",
    "ARM": "semiconductor", "AMAT": "semiconductor",
    "AAPL": "big_tech", "MSFT": "big_tech", "GOOGL": "big_tech",
    "META": "big_tech", "AMZN": "big_tech", "NFLX": "big_tech",
    "V": "fintech", "MA": "fintech", "PYPL": "fintech", "COIN": "fintech", "HOOD": "fintech",
    "JPM": "banking", "GS": "banking", "BAC": "banking", "WFC": "banking",
    "MS": "banking", "BLK": "banking",
    "CRM": "cloud_saas", "NOW": "cloud_saas", "SNOW": "cloud_saas",
    "PLTR": "cloud_saas", "NET": "cloud_saas", "DDOG": "cloud_saas", "MDB": "cloud_saas",
    "WMT": "retail", "TGT": "retail", "COST": "retail", "EBAY": "retail", "SHOP": "retail",
    "UNH": "healthcare", "ISRG": "healthcare", "DXCM": "healthcare",
    "ENPH": "clean_energy", "FSLR": "clean_energy", "RIVN": "clean_energy",
    "TSLA": "clean_energy", "ABNB": "consumer_travel",
}

os.makedirs("data/rag", exist_ok=True)
CHROMA_CLIENT = chromadb.PersistentClient(path="data/rag/chroma_db")

try:
    COLLECTION = CHROMA_CLIENT.get_collection("news_headlines")
    print(f"ChromaDB loaded ({COLLECTION.count()} docs)")
except Exception:
    COLLECTION = CHROMA_CLIENT.create_collection("news_headlines")
    df_news    = SENTIMENT_DF.dropna(subset=["headline"])
    headlines  = df_news["headline"].tolist()

    embeddings = []
    for i in range(0, len(headlines), 64):
        emb = EMBEDDER.encode(headlines[i:i+64], show_progress_bar=False)
        embeddings.extend(emb.tolist())

    COLLECTION.add(
        ids=[f"doc_{i}" for i in range(len(df_news))],
        documents=headlines,
        embeddings=embeddings,
        metadatas=[{"ticker": t, "sentiment": s}
                   for t, s in zip(df_news["ticker"], df_news["sentiment_label"])]
    )
    print(f"ChromaDB built ({len(df_news)} docs)")


# =========================
# Macro/sector news collection (separate from per-ticker news; gives RAGTool extra context)
# =========================
try:
    MACRO_COLLECTION = CHROMA_CLIENT.get_collection("macro_sector_news")
    print(f"MacroChromaDB loaded ({MACRO_COLLECTION.count()} docs)")
except Exception:
    macro_csv_path = "data/news/macro_sector_news.csv"
    if os.path.exists(macro_csv_path):
        MACRO_COLLECTION = CHROMA_CLIENT.create_collection("macro_sector_news")
        df_macro = pd.read_csv(macro_csv_path).dropna(subset=["headline"])
        macro_headlines = df_macro["headline"].tolist()

        macro_embeddings = []
        for i in range(0, len(macro_headlines), 64):
            emb = EMBEDDER.encode(macro_headlines[i:i+64], show_progress_bar=False)
            macro_embeddings.extend(emb.tolist())

        MACRO_COLLECTION.add(
            ids=[f"macro_{i}" for i in range(len(df_macro))],
            documents=macro_headlines,
            embeddings=macro_embeddings,
            metadatas=[{"sector": s, "date": d, "source": src}
                       for s, d, src in zip(df_macro["sector"], df_macro["date"], df_macro["source"])]
        )
        print(f"MacroChromaDB built ({len(df_macro)} docs)")
    else:
        MACRO_COLLECTION = None
        print("Warning: data/news/macro_sector_news.csv not found; run scripts/build_macro_news.py first")


# =========================
# LLM
# =========================
llm = ChatOpenAI(
    model="gpt-5.5",
    temperature=0,
    max_completion_tokens=1000,
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
)


# =========================
# Tools
# =========================
def _load_local_ohlcv(ticker: str, min_rows: int = 60) -> pd.DataFrame | None:
    """
    Load OHLCV data from local data/raw/{ticker}_price.csv first.
    Return None if the file is missing or has too few rows.
    """
    path = f"data/raw/{ticker}_price.csv"
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path, header=[0, 1], index_col=0)
        df.index = pd.to_datetime(df.index)
        df.columns = df.columns.get_level_values(0)   # flatten MultiIndex columns
        df = df.dropna().sort_index()
        if len(df) < min_rows:
            return None
        return df
    except Exception:
        return None


def _fetch_yfinance(ticker: str, period: str = "6mo",
                    min_rows: int = 60, max_attempts: int = 3) -> pd.DataFrame | None:
    """Fetch from yfinance with exponential backoff, as a fallback to local data."""
    for attempt in range(max_attempts):
        try:
            hist = yf.Ticker(ticker).history(period=period, auto_adjust=True)
            if len(hist) >= min_rows:
                return hist
        except Exception:
            pass
        time.sleep(2 ** (attempt + 1))   # 2 -> 4 -> 8 seconds
    return None


def normalize_ticker(ticker: str | None) -> str | None:
    """Upper-case and trim a ticker symbol ("nvda " -> "NVDA")."""
    return ticker.strip().upper() if isinstance(ticker, str) and ticker.strip() else None


# Local CSVs older than this many calendar days are treated as stale
LOCAL_MAX_AGE_DAYS = 4


def _days_old(df: pd.DataFrame) -> int:
    last = pd.Timestamp(df.index[-1]).tz_localize(None).normalize()
    return int((pd.Timestamp.now().normalize() - last).days)


def _pct(a: float, b: float) -> float | None:
    return round((a / b - 1) * 100, 2) if b else None


@tool
def PriceTool(ticker: str) -> dict:
    """Get current price, returns, trend (SMA 20/50/200), RSI, MACD, Bollinger %B, volatility and 52-week range for a ticker."""
    try:
        ticker = normalize_ticker(ticker)
        # 1) Use the local CSV only if it is fresh, otherwise fetch live data.
        #    A stale local file is kept as a last resort and flagged as such.
        local = _load_local_ohlcv(ticker, min_rows=30)
        df, source = None, None
        if local is not None and _days_old(local) <= LOCAL_MAX_AGE_DAYS:
            df, source = local, "local_csv"
        else:
            live = _fetch_yfinance(ticker, period="1y", min_rows=30)
            if live is not None and len(live) >= 30:
                df, source = live, "yfinance"
            elif local is not None:
                df, source = local, "local_csv"
        if df is None:
            return {"success": False, "error": "Price data unavailable (local & yfinance both failed)"}

        close = df["Close"]
        last  = float(close.iloc[-1])
        rsi   = float(ta.momentum.rsi(close, window=14).iloc[-1])
        ema12 = close.ewm(span=12).mean()
        ema26 = close.ewm(span=26).mean()
        macd_line = ema12 - ema26
        macd  = float(macd_line.iloc[-1])
        macd_hist = float((macd_line - macd_line.ewm(span=9).mean()).iloc[-1])

        sma = {w: float(close.rolling(w).mean().iloc[-1]) for w in (20, 50, 200) if len(close) >= w}
        bb_std = float(close.rolling(20).std().iloc[-1])
        pct_b = (last - (sma[20] - 2 * bb_std)) / (4 * bb_std) if 20 in sma and bb_std else None
        vol20 = float(close.pct_change().rolling(20).std().iloc[-1] * np.sqrt(252) * 100)
        window = close.tail(252)

        def ret(days):
            return _pct(last, float(close.iloc[-days - 1])) if len(close) > days else None

        days_old = _days_old(df)
        return {
            "success": True,
            "data": {
                "ticker": ticker,
                "current_price": round(last, 2),
                "rsi": round(rsi, 2),
                "macd": round(macd, 4),
                "macd_histogram": round(macd_hist, 4),
                "rsi_signal": ("OVERBOUGHT" if rsi > 70
                               else "OVERSOLD" if rsi < 30
                               else "NEUTRAL"),
                "returns_pct": {"1d": ret(1), "5d": ret(5), "20d": ret(20), "60d": ret(60)},
                "vs_sma_pct": {f"sma{w}": _pct(last, v) for w, v in sma.items()},
                "bollinger_pct_b": round(pct_b, 2) if pct_b is not None else None,
                "volatility_20d_annualized_pct": round(vol20, 1),
                "from_52w_high_pct": _pct(last, float(window.max())),
                "from_52w_low_pct": _pct(last, float(window.min())),
                "data_source": source,
                # Date of the last trading day, so the LLM knows how fresh the data is
                "data_as_of": str(df.index[-1])[:10],
                "is_stale": days_old > LOCAL_MAX_AGE_DAYS,
            }
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


def _parse_news_dates(dates: pd.Series) -> pd.Series:
    """Parse mixed news date formats ("Jun-16-26", "2026-06-16", "Today")."""
    parsed = pd.to_datetime(dates.where(dates != "Today"), errors="coerce", format="mixed")
    # "Today" rows were scraped on the most recent collection day
    return parsed.fillna(parsed.max()) if parsed.notna().any() else parsed


SENTIMENT_DF["date_parsed"] = _parse_news_dates(SENTIMENT_DF["date"].astype(str))

# Only news this close to the ticker's latest article counts toward its sentiment
SENTIMENT_WINDOW_DAYS = 14


@tool
def SentimentTool(ticker: str) -> dict:
    """Get recent news sentiment (FinBERT scores over the latest two weeks of news) for a stock ticker."""
    try:
        ticker = normalize_ticker(ticker)
        df_t = SENTIMENT_DF[SENTIMENT_DF["ticker"] == ticker]
        if len(df_t) == 0:
            return {"success": False, "error": "No sentiment data"}

        latest = df_t["date_parsed"].max()
        if pd.notna(latest):
            cutoff = latest - pd.Timedelta(days=SENTIMENT_WINDOW_DAYS)
            df_t = df_t[df_t["date_parsed"] >= cutoff].sort_values("date_parsed", ascending=False)

        mean_score = float(df_t["sentiment_numeric"].mean())
        counts = df_t["sentiment_label"].value_counts().to_dict()

        return {
            "success": True,
            "data": {
                "ticker": ticker,
                "avg_sentiment": round(mean_score, 3),
                "signal": "BULLISH" if mean_score > 0.1 else "BEARISH" if mean_score < -0.1 else "NEUTRAL",
                "n_articles": int(len(df_t)),
                "label_counts": {k: int(v) for k, v in counts.items()},
                "window_days": SENTIMENT_WINDOW_DAYS,
                "latest_news_date": str(latest)[:10] if pd.notna(latest) else None,
                "sample_headlines": df_t["headline"].head(3).tolist(),
            }
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


def _load_test_accuracy() -> float | None:
    try:
        df = pd.read_csv("data/models/model_comparison.csv")
        df.columns = [c.lower() for c in df.columns]
        return round(float(df.loc[df["model"] == BEST_NAME, "test_accuracy"].iloc[0]), 3)
    except Exception:
        return None


MODEL_TEST_ACCURACY = _load_test_accuracy()


def _prediction_drivers(X_input: pd.DataFrame, k: int = 5) -> list[dict]:
    """
    Per-prediction SHAP values via the tree model's native TreeSHAP
    (XGBoost pred_contribs / LightGBM pred_contrib), top-k by magnitude.
    Positive contribution pushes toward UP, negative toward DOWN.
    """
    try:
        if hasattr(BEST_MODEL, "get_booster"):  # XGBoost sklearn API
            import xgboost as xgb
            contribs = BEST_MODEL.get_booster().predict(xgb.DMatrix(X_input), pred_contribs=True)[0]
        else:  # LightGBM sklearn API
            contribs = BEST_MODEL.predict(X_input, pred_contrib=True)[0]
    except Exception:
        return []
    values = contribs[: X_input.shape[1]]  # last column is the bias term
    order = np.argsort(-np.abs(values))[:k]
    return [
        {
            "feature": X_input.columns[i],
            "shap_value": round(float(values[i]), 4),
            "direction": "UP" if values[i] > 0 else "DOWN",
        }
        for i in order
    ]


@tool
def QuantTool(ticker: str) -> dict:
    """Run the ML model's next-day direction prediction (weak signal, ~50% test accuracy) with per-prediction SHAP drivers."""
    try:
        ticker = normalize_ticker(ticker)
        X_input = None
        last_date = None
        data_mode = None

        # 1) Prefer the daily incremental cache (produced by daily_update.py)
        daily_path = "data/daily_cache/today_features.csv"

        if os.path.exists(daily_path):
            df_daily = pd.read_csv(daily_path, index_col=0)

            row = df_daily[df_daily["ticker"] == ticker]

            if len(row) > 0:
                X_input = row[X_TEST_CACHE.columns].tail(1)
                last_date = "today (live)"
                data_mode = "daily_cache"

        # 2) No daily cache (or ticker not in it): fall back to the precomputed test set
        if X_input is None:
            mask = META_CACHE["ticker"].values == ticker
            if mask.sum() == 0:
                return {
                    "success": False,
                    "error": f"No data available for {ticker} (neither daily cache nor test set). "
                             f"Available: {sorted(META_CACHE['ticker'].unique())[:10]}..."
                }

            row_indices = mask.nonzero()[0]
            X_input = X_TEST_CACHE.iloc[row_indices].tail(1)
            last_date = str(X_input.index[-1])[:10]
            data_mode = "precomputed_test_set"

        pred = int(BEST_MODEL.predict(X_input)[0])
        prob = float(BEST_MODEL.predict_proba(X_input)[0][1])

        return {
            "success": True,
            "data": {
                "ticker": ticker,
                "model": BEST_NAME,
                "prediction": "UP" if pred == 1 else "DOWN",
                "up_probability": round(prob, 3),
                "signal": "BUY" if prob > 0.55 else "SELL" if prob < 0.45 else "HOLD",
                # SHAP values for THIS prediction (log-odds contributions)
                "prediction_drivers": _prediction_drivers(X_input, k=5),
                # Model-wide SHAP importance, the same for every ticker
                "global_feature_importance": SHAP_IMP.head(5)[["feature", "mean_abs_shap"]].to_dict("records"),
                "model_test_accuracy": MODEL_TEST_ACCURACY,
                "data_as_of": last_date,
                "data_mode": data_mode,
            }
        }

    except Exception as e:
        return {"success": False, "error": str(e)}




def _relevance(dist: float) -> float:
    """Map a Chroma L2 distance to a 0-1 relevance score (higher is closer)."""
    return round(1.0 / (1.0 + float(dist)), 3)


@tool
def RAGTool(query: str, ticker: str = None) -> dict:
    """Retrieve relevant financial news (company-specific) and sector/macro context using semantic search."""
    try:
        ticker = normalize_ticker(ticker)
        emb = EMBEDDER.encode([query]).tolist()

        # 1) Company news retrieved by ticker
        company_results = COLLECTION.query(
            query_embeddings=emb,
            n_results=5,
            where={"ticker": ticker} if ticker else None
        )

        out = []
        for doc, meta, dist in zip(
            company_results["documents"][0],
            company_results["metadatas"][0],
            company_results["distances"][0]
        ):
            out.append({
                "headline": doc,
                "ticker": meta["ticker"],
                "sentiment": meta["sentiment"],
                "relevance": _relevance(dist),
                "source_type": "company_news"
            })

        # 2) Sector/macro news retrieved by sector (separate source from company news)
        sector = SECTOR_MAP.get(ticker)
        if sector and MACRO_COLLECTION is not None:
            macro_results = MACRO_COLLECTION.query(
                query_embeddings=emb,
                n_results=3,
                where={"sector": sector}
            )
            for doc, meta, dist in zip(
                macro_results["documents"][0],
                macro_results["metadatas"][0],
                macro_results["distances"][0]
            ):
                out.append({
                    "headline": doc,
                    "sector": meta["sector"],
                    "source": meta.get("source", ""),
                    "relevance": _relevance(dist),
                    "source_type": "sector_macro"
                })

        return {"success": True, "data": {"query": query, "ticker_sector": sector, "results": out}}

    except Exception as e:
        return {"success": False, "error": str(e)}
    

@tool
def SimilarCaseTool(ticker: str) -> dict:
    """Find historically similar market situations (based on technical + sentiment feature similarity) and how they resolved next-day."""
    if SIMILAR_CASE_INDEX is None:
        return {"success": False, "error": "SimilarCaseTool index not available"}
    try:
        ticker = normalize_ticker(ticker)
        # Same 'current features' logic as QuantTool: daily cache first, else the test set
        X_input = None
        daily_path = "data/daily_cache/today_features.csv"
        if os.path.exists(daily_path):
            df_daily = pd.read_csv(daily_path, index_col=0)
            row = df_daily[df_daily["ticker"] == ticker]
            if len(row) > 0:
                X_input = row[X_TEST_CACHE.columns].tail(1)

        if X_input is None:
            mask = META_CACHE["ticker"].values == ticker
            if mask.sum() == 0:
                return {"success": False, "error": f"No feature data available for {ticker}"}
            row_indices = mask.nonzero()[0]
            X_input = X_TEST_CACHE.iloc[row_indices].tail(1)

        # Find the 20 nearest historical samples in the training set
        distances, indices = SIMILAR_CASE_INDEX.kneighbors(X_input.values, n_neighbors=20)

        similar_cases = SIMILAR_CASE_INFO.iloc[indices[0]].copy()
        similar_cases["distance"] = distances[0]

        up_rate = float(similar_cases["target"].mean())
        # Pick a few concrete cases as citable evidence
        examples = similar_cases.sort_values("distance").head(5)[["ticker", "date", "target"]].copy()
        examples["date"] = examples["date"].astype(str).str[:10]
        examples["outcome"] = examples["target"].map({1: "UP", 0: "DOWN"})

        return {
            "success": True,
            "data": {
                "ticker": ticker,
                "n_similar_cases": len(similar_cases),
                "historical_up_rate": round(up_rate, 3),
                "example_cases": examples[["ticker", "date", "outcome"]].to_dict("records"),
            }
        }
    except Exception as e:
        return {"success": False, "error": str(e)}



# =========================
# Memory
# =========================
class MemoryStore:
    def __init__(self, db_path="data/memory/agent_memory.db"):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("""CREATE TABLE IF NOT EXISTS recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            ticker TEXT,
            signal TEXT,
            reasoning TEXT,
            tool_data TEXT
        )""")
        conn.commit()
        conn.close()

    # format_for_prompt reads the stored history
    def format_for_prompt(self, ticker: str = None, limit: int = 5) -> str:
        rows = self.get_history(ticker=ticker, limit=limit)
        if not rows:
            return "No previous recommendations on record."
        lines = []
        for r in rows:
            ts = r["timestamp"][:10]  # date part only, YYYY-MM-DD
            lines.append(f"  - [{ts}] {r['ticker']} → {r['signal']}: {r['reasoning'][:120]}...")
        header = f"Past recommendations for {ticker}:" if ticker else "Recent recommendations:"
        return header + "\n" + "\n".join(lines)

    def save(self, ticker: str, signal: str, reasoning: str, tool_data: dict = None):
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """INSERT INTO recommendations (timestamp, ticker, signal, reasoning, tool_data)
               VALUES (?, ?, ?, ?, ?)""",
            (
                datetime.now(timezone.utc).isoformat(),
                ticker,
                signal,
                reasoning,
                json.dumps(tool_data) if tool_data is not None else None,
            ),
        )
        conn.commit()
        conn.close()

    def get_history(self, ticker: str = None, limit: int = 10):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        if ticker:
            cur.execute(
                "SELECT * FROM recommendations WHERE ticker = ? ORDER BY id DESC LIMIT ?",
                (ticker, limit),
            )
        else:
            cur.execute(
                "SELECT * FROM recommendations ORDER BY id DESC LIMIT ?",
                (limit,),
            )
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()
        return rows


memory = MemoryStore()


# =========================
# SYSTEM PROMPT
# =========================
SYSTEM_PROMPT = """
You are an AI investment research assistant.

TOOLS AVAILABLE:
- PriceTool    → current price, returns, trend vs SMA 20/50/200, RSI, MACD, Bollinger %B, volatility, 52-week range
- SentimentTool → FinBERT sentiment over the latest ~2 weeks of news
- QuantTool    → ML model next-day direction + per-prediction SHAP drivers (weak signal, see below)
- RAGTool      → semantic search over financial news (conditional, see below)
- SimilarCaseTool → finds historically similar market situations (by feature similarity) and their actual next-day outcome (conditional, see below)

WORKFLOW: Always call Price → Sentiment → Quant, in that order. Then
decide whether to call RAGTool and/or SimilarCaseTool using the rules
below before giving your final answer.

RAGTOOL RULE (evaluate this yourself from the tool results you already
have — do not guess):
- Call RAGTool if SentimentTool's `signal` is "NEUTRAL", OR
- Call RAGTool if SentimentTool's `signal` and QuantTool's `signal`
  point in different directions (e.g. one is bullish/BUY and the
  other is bearish/SELL), OR
- Call RAGTool if you are not confident enough to state HIGH or
  MEDIUM confidence in your final answer without it.
- Otherwise RAGTool is optional — skip it and go straight to your
  final answer to keep latency down.
When you skip RAGTool, do not claim to have reviewed specific news
articles in your reasoning.

SIMILARCASETOOL RULE:
- Call SimilarCaseTool if QuantTool's `up_probability` is between 0.45
  and 0.60 (i.e. the model's conviction is weak), to check whether
  historical precedent supports or contradicts the model's prediction.
- Otherwise it is optional — skip it if QuantTool's signal is already
  strongly one-directional.
- When you do call it, compare `historical_up_rate` against QuantTool's
  `up_probability`: if they agree, mention this as corroborating
  evidence; if they diverge meaningfully, flag this as a reason for
  lower confidence.

DATA QUALITY RULES:
- QuantTool's model has ~50% test accuracy (`model_test_accuracy`). Treat its
  probability as a weak input, never as the main reason for BUY or SELL. Use
  `prediction_drivers` to explain which features push the model up or down.
- If PriceTool returns `is_stale: true`, say the price data is out of date
  and lower your confidence.
- Mention the `data_as_of` / `latest_news_date` dates you relied on.

CRITICAL OUTPUT FORMAT (MANDATORY — NO EXCEPTIONS):
Your final answer MUST start with exactly one of these lines, with NOTHING before it:

Final Signal: BUY
Final Signal: SELL
Final Signal: HOLD

Then immediately follow with:

Confidence: HIGH / MEDIUM / LOW
Reasoning:
- key point 1
- key point 2
- key point 3
Risk Factors:
- risk 1
- risk 2

Rules:
- Do NOT use "Bullish"/"Bearish"/"Moderate" instead of BUY/SELL/HOLD.
- Do NOT put any text before "Final Signal:".
- If ALL tools fail, still output "Final Signal: HOLD" with low confidence.
- You MAY add additional analysis AFTER the required block.
"""


# =========================
# State
# =========================
class AgentState(TypedDict):
    # add_messages appends new messages and replaces ones with a matching id
    messages: Annotated[Sequence[BaseMessage], add_messages]
    ticker: str
    iterations: int


tools_list = [PriceTool, SentimentTool, QuantTool, RAGTool, SimilarCaseTool]
llm_with_tools = llm.bind_tools(tools_list)


# =========================
# Agent Node
# The SystemMessage is prepended to the local message list on every turn
# and is not returned in the state, so it never accumulates there.
# On the first turn the memory history is included as well.
# =========================
def agent_node(state: AgentState):
    iterations = state.get("iterations", 0)
    ticker     = state.get("ticker", "")

    # Build the message list for this invoke only (not written back to state)
    if iterations == 0:
        # First turn: system + memory history + user message
        history_context = memory.format_for_prompt(ticker=ticker or None)
        system_with_memory = SYSTEM_PROMPT.rstrip() + f"\n\n{history_context}"
        invoke_messages = (
            [SystemMessage(content=system_with_memory)]
            + list(state["messages"])
        )
    else:
        # Later turns (after tool results): system + full conversation history
        invoke_messages = (
            [SystemMessage(content=SYSTEM_PROMPT)]
            + list(state["messages"])
        )

    try:
        response = llm_with_tools.invoke(invoke_messages)
    except Exception as e:
        response = AIMessage(content=f"""Final Signal: HOLD
Confidence: LOW
Reasoning:
- LLM call failed: {str(e)}
Risk Factors:
- API error, treat output with caution
""")

    return {
        "messages": [response],
        "iterations": iterations + 1,
    }


# Agent turns allowed before the agent must answer. The full workflow is up to
# 5 tool rounds (Price, Sentiment, Quant, RAG, SimilarCase) plus the final answer.
MAX_ITERATIONS = 8


def should_continue(state: AgentState):
    last = state["messages"][-1]
    has_tool_calls = bool(getattr(last, "tool_calls", None))

    if has_tool_calls and state["iterations"] >= MAX_ITERATIONS:
        return "force_final"
    if has_tool_calls:
        return "tools"
    return "end"


FORCE_FINAL_PROMPT = (
    "Tool budget reached. Do not call any more tools. Give your final answer now, "
    "in the required format, using only the tool results above."
)


def force_final(state: AgentState):
    """Budget hit with tool calls still pending: ask the LLM (without tools) for the final answer."""
    # Drop the trailing tool-call request: it has no tool results, which the API would reject
    history = list(state["messages"])[:-1]
    try:
        response = llm.invoke(
            [SystemMessage(content=SYSTEM_PROMPT)] + history + [HumanMessage(content=FORCE_FINAL_PROMPT)]
        )
    except Exception as e:
        response = AIMessage(content=f"Final Signal: HOLD\nConfidence: LOW\nReasoning:\n- LLM call failed: {e}\n"
                                     "Risk Factors:\n- API error, treat output with caution\n")
    return {"messages": [response]}


# Safety net: make sure the final output always contains the Final Signal format
SIGNAL_RE = re.compile(r"Final\s*Signal\s*:\s*(BUY|SELL|HOLD)", re.IGNORECASE)

FORMAT_FALLBACK = (
    "\n\nFinal Signal: HOLD\n"
    "Confidence: LOW\n"
    "Reasoning:\n"
    "- Model output did not follow required format\n"
    "Risk Factors:\n"
    "- Format fallback triggered; verify data manually\n"
)


def ensure_final(state: AgentState):
    """Return a replacement for the last message (same id) only when it lacks a Final Signal."""
    last = state["messages"][-1]
    if isinstance(last, AIMessage):
        content = last.content or ""
        if not SIGNAL_RE.search(content):
            return {"messages": [AIMessage(content=content + FORMAT_FALLBACK, id=last.id)]}
    return {}


# =========================
# Graph
# =========================
tool_node = ToolNode(tools_list)

graph = StateGraph(AgentState)

graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.add_node("force_final", force_final)
graph.add_node("final_fix", ensure_final)

graph.set_entry_point("agent")

graph.add_conditional_edges(
    "agent",
    should_continue,
    {"tools": "tools", "force_final": "force_final", "end": "final_fix"}
)

graph.add_edge("tools", "agent")
graph.add_edge("force_final", "final_fix")
graph.add_edge("final_fix", END)

agent_app = graph.compile()

print("Agent ready.")
print("Memory methods:", [m for m in dir(memory) if not m.startswith("_")])