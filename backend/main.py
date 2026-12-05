import os
import json
import re
import hashlib
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, Depends, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, field_validator
from dotenv import load_dotenv

load_dotenv()

from backend.agent import agent_app, memory, AgentState
from langchain_core.messages import HumanMessage

import redis.asyncio as redis
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded


app = FastAPI(title="Stock Research Agent API", version="1.1")


# =========================
# CORS
# =========================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# Redis
# A separate client, so agent.py needs no changes.
# If Redis is unreachable, everything degrades to "just run the agent"; the main flow is unaffected.
# =========================
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
redis_client = redis.from_url(REDIS_URL, decode_responses=True)

ANALYZE_CACHE_TTL = int(os.getenv("ANALYZE_CACHE_TTL", "300"))  # seconds


def cache_key(ticker: str, query: str) -> str:
    raw = f"{ticker}:{query or ''}"
    return "analyze:" + hashlib.sha256(raw.encode()).hexdigest()


# =========================
# Rate limiting (backed by Redis so limits are shared across processes/instances)
# =========================
try:
    import redis as redis_sync
    redis_sync.from_url(REDIS_URL).ping()
    limiter_storage = REDIS_URL
    print("Rate limiter using Redis storage")
except Exception:
    limiter_storage = "memory://"
    print("Redis unavailable; rate limiter falls back to in-memory storage (single-process local testing only)")

limiter = Limiter(key_func=get_remote_address, storage_uri=limiter_storage)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


# =========================
# API key is read from .env, not hard-coded in source
# Add a line to .env: API_KEY=dev-local-key
# =========================
API_KEY = os.getenv("API_KEY", "dev-local-key")

def verify_api_key(x_api_key: str = Header(default=None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return x_api_key


# =========================
# Request Models
# =========================
TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


class AnalyzeRequest(BaseModel):
    ticker: str
    query: str | None = None

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, v: str) -> str:
        v = v.strip().upper()
        if not TICKER_RE.match(v):
            raise ValueError("ticker must look like a stock symbol, e.g. NVDA or BRK.B")
        return v


# =========================
# Signal parsing
# =========================
SIGNAL_RE = re.compile(r"Final\s*Signal\s*:\s*(BUY|SELL|HOLD)", re.IGNORECASE)

def parse_signal(text: str) -> str:
    if not text:
        return "UNKNOWN"
    match = SIGNAL_RE.search(text)
    if match:
        return match.group(1).upper()
    # Lenient fallback
    upper = text.upper()
    for word in ("BUY", "SELL", "HOLD"):
        if word in upper:
            return word
    return "UNKNOWN"


# =========================
# SSE STREAM
# =========================
async def stream_agent(ticker: str, query: str) -> AsyncGenerator[str, None]:

    if not query:
        query = f"Analyze {ticker} and provide a detailed investment recommendation."

    # ---------- Cache hit: return directly, skip the ReAct loop and the LLM ----------
    key = cache_key(ticker, query)
    try:
        cached = await redis_client.get(key)
    except Exception as e:
        cached = None
        print(f"[redis get error] {e}")

    if cached:
        payload = json.loads(cached)
        yield f"data: {json.dumps({'type': 'final', 'content': payload['final_response'], 'cached': True})}\n\n"
        yield f"data: {json.dumps({'type': 'done', 'signal': payload['signal'], 'cached': True})}\n\n"
        return

    state: AgentState = {
        "messages": [HumanMessage(content=f"Ticker: {ticker}. {query}")],
        "ticker": ticker,
        "iterations": 0,
    }

    final_response = ""
    signal = "UNKNOWN"
    collected_tool_data = []

    try:
        # astream keeps the event loop free while the LLM and tools run
        async for step in agent_app.astream(state):
            node = list(step.keys())[0]
            data = step[node] or {}

            # ---------- agent ----------
            if node == "agent":
                msg = data["messages"][-1]

                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        yield f"data: {json.dumps({'type': 'tool_call', 'tool': tc['name'], 'args': tc['args']})}\n\n"

                elif msg.content:
                    final_response = msg.content
                    yield f"data: {json.dumps({'type': 'final', 'content': final_response})}\n\n"

            # ---------- tools ----------
            elif node == "tools":
                for m in data["messages"]:
                    try:
                        result = json.loads(m.content)
                    except Exception:
                        result = {"raw": str(m.content)}

                    tool_name = getattr(m, "name", "unknown")
                    collected_tool_data.append({"tool": tool_name, "result": result})

                    yield f"data: {json.dumps({'type': 'tool_result', 'tool': tool_name, 'result': result})}\n\n"

            # ---------- force_final / final_fix ----------
            elif node in ("force_final", "final_fix"):
                # force_final writes the answer after the tool budget ran out;
                # final_fix only returns a message when it had to repair the format
                msgs = data.get("messages") or []
                if msgs and getattr(msgs[-1], "content", None):
                    final_response = msgs[-1].content
                    if node == "force_final":
                        yield f"data: {json.dumps({'type': 'final', 'content': final_response})}\n\n"


        # ---------- Parse the signal & persist ----------
        if final_response:
            signal = parse_signal(final_response)
            try:
                memory.save(
                    ticker=ticker,
                    signal=signal,
                    reasoning=final_response,
                    tool_data=collected_tool_data,
                )
            except Exception as save_err:
                print(f"[memory.save error] {save_err}")

            # ---------- Write the cache for repeated requests shortly after ----------
            try:
                await redis_client.set(
                    key,
                    json.dumps({"final_response": final_response, "signal": signal}),
                    ex=ANALYZE_CACHE_TTL,
                )
            except Exception as e:
                print(f"[redis set error] {e}")

        yield f"data: {json.dumps({'type': 'done', 'signal': signal})}\n\n"

    except Exception as e:
        yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"


# =========================
# Routes
# =========================
@app.get("/")
def root():
    return {"status": "ok", "service": "Stock Research Agent"}


@app.get("/health")
async def health():
    try:
        await redis_client.ping()
        redis_status = "connected"
    except Exception:
        redis_status = "unavailable"
    return {"status": "healthy", "redis": redis_status}


@app.post("/analyze")
@limiter.limit("10/minute")
async def analyze(request: Request, req: AnalyzeRequest, api_key: str = Depends(verify_api_key)):
    return StreamingResponse(
        stream_agent(req.ticker, req.query),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Access-Control-Allow-Origin": "*",
        },
    )


@app.get("/history")
def get_history(
    ticker: str = None,
    limit: int = 10,
    api_key: str = Depends(verify_api_key),
):
    records = memory.get_history(ticker=ticker, limit=limit)
    return {"records": records, "count": len(records)}


@app.get("/performance")
def get_performance(api_key: str = Depends(verify_api_key)):
    import pandas as pd

    out = {}
    if os.path.exists("data/models/model_comparison.csv"):
        out["models"] = pd.read_csv("data/models/model_comparison.csv").to_dict("records")
    if os.path.exists("data/backtest/backtest_results.csv"):
        out["backtest"] = pd.read_csv("data/backtest/backtest_results.csv").to_dict("records")
    return out