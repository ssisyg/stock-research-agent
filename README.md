# Stock Research Agent

An LLM-orchestrated stock research agent. A LangGraph ReAct loop
coordinates tools for technical indicators, FinBERT news sentiment, an
XGBoost/LightGBM model with SHAP explanations, ChromaDB semantic
news search and historical similar-case lookup, behind a FastAPI + SSE
backend, with a React dashboard that streams the agent's reasoning in
real time.

The repo covers the full path from data to product: an offline
pipeline (notebooks 01-10) that collects prices and news, engineers
features, scores sentiment, trains and backtests the models, and the
online agent that uses those artifacts, plus tests, evaluation and
CI/CD.

## Architecture

```mermaid
flowchart LR
    subgraph Data Pipeline [Notebooks 01-09: offline, run once]
        A[Raw OHLCV + news<br/>yfinance / NewsAPI] --> B[Feature engineering<br/>RSI/MACD/lags]
        B --> C[FinBERT sentiment<br/>scoring]
        C --> D[XGBoost/LightGBM<br/>training + SHAP]
        D --> E[(data/models<br/>data/ml<br/>data/sentiment<br/>data/rag)]
    end

    subgraph Agent [backend/agent.py: LangGraph ReAct loop]
        F[agent_node<br/>LLM decides next step] -->|tool_calls| G[ToolNode<br/>Price/Sentiment/Quant/RAG]
        G --> F
        F -->|no tool_calls| H[ensure_final<br/>format guardrail]
    end

    E -.reads precomputed files.-> G
    I[MemoryStore<br/>SQLite] <--> F

    subgraph API [backend/main.py]
        J[FastAPI + SSE] --> Agent
    end

    K[React dashboard] <-->|SSE stream| J
    L[scripts/watch_loop.py<br/>outer loop] -->|invokes| Agent
```

The LangGraph state machine itself: `agent → (tools → agent)* → final_fix`,
with a budget of 8 agent turns (the full workflow needs at most 6). If the
budget runs out while the model still wants tools, a `force_final` node asks
the LLM, without tools, for an answer from the results it already has.
LangSmith traces every transition. See
[`docs/HARNESS%20AND%20LOOP%20ENGINEERING.md`](./docs/HARNESS%20AND%20LOOP%20ENGINEERING.md)
for how the harness (tools/context/observability/eval) and the loop
(inner ReAct loop vs. the outer `watch_loop.py` scheduler) fit together.

## Project structure

```
├── 01_data_collection.ipynb ... 10_agent_orchestration.ipynb   # offline pipeline (run once, in order)
├── backend/
│   ├── agent.py            # Tools + LangGraph ReAct agent + MemoryStore
│   └── main.py             # FastAPI app, SSE streaming, auth, endpoints
├── frontend/                # React + Vite dashboard
├── scripts/
│   ├── evaluate_agent.py   # Agent Evaluation Framework 
│   └── watch_loop.py       # Autonomous watchlist scanner (Loop Engineering)
├── tests/                   # pytest suite (tools, memory, agent logic, API)
├── data/
│   ├── raw/                 # Local OHLCV cache (PriceTool's first choice before yfinance)
│   ├── ml/                  # X_test/scaler/schema -- what QuantTool actually loads
│   ├── models/               # best_model.pkl + SHAP importance
│   ├── sentiment/            # Precomputed FinBERT scores -- SentimentTool reads this, not live inference
│   └── rag/chroma_db/        # Pre-built vector index for RAGTool
├── skill/
│   └── stock-research-brief/  # Portable agent skill (SKILL.md + scripts), see below
├── docs/
│   └── HARNESS_AND_LOOP_ENGINEERING.md
├── Dockerfile, docker-compose.yml, .dockerignore
├── .github/workflows/ci.yml
├── requirements.txt          # Full dev env (notebooks + backend)
├── requirements-backend.txt  # Lean runtime deps only -- what Docker/CI actually installs
└── requirements-test.txt
```

## Setup

### 1. Clone and create a virtual environment

```bash
git clone <this-repo-url>
cd stock-research-agent
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 2. Install dependencies

For notebook work + running the backend locally:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

If you only need to run/test the backend (no notebooks), the lighter
`requirements-backend.txt` is enough and matches what Docker/CI install
-- see the comments in that file for why it's a separate, smaller list.

For running the test suite, also install:

```bash
pip install -r requirements-test.txt
```

### 3. Environment variables

Create a `.env` file in the project root:

```bash
# Required -- backend/agent.py's ChatOpenAI client
OPENAI_API_KEY=your-key-here
OPENAI_BASE_URL=https://api.openai.com/v1   # or your provider's endpoint

# Required for /analyze, /history, /performance auth (x-api-key header)
# Defaults to "dev-local-key" if unset -- override this for anything
# beyond local experimentation.
API_KEY=choose-your-own-key

# Optional -- only needed to re-run the data notebooks / daily_update.py
NEWSAPI_KEY=your-newsapi-key
TIINGO_API_KEY=your-tiingo-key

# Optional -- enables LangSmith tracing (Thought -> Action -> Observation)
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your-langsmith-key
LANGCHAIN_PROJECT=ai-investment-agent
```

`.env` is gitignored -- never commit real keys.

### 4. Run the notebooks (only if regenerating data/models)

Notebooks `01` through `10` reproduce the full pipeline: data
collection -> features -> sentiment -> model training + SHAP ->
backtesting -> agent orchestration setup. Run them in order with
Jupyter/JupyterLab if you need to regenerate anything under `data/`.
If you're just running the existing backend, the precomputed files are
already committed and this step isn't necessary.

## Running the backend

### Locally

```bash
uvicorn backend.main:app --reload --port 8000
```

### With Docker

```bash
docker build -t investment-agent-backend .
docker run -p 8000:8000 --env-file .env \
  -v $(pwd)/data/memory:/app/data/memory \
  investment-agent-backend
```

Or with Compose (also mounts `.env` and the memory volume):

```bash
docker-compose up --build
```

Check it's alive:

```bash
curl http://localhost:8000/health
```

### API endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/` | -- | Basic status |
| GET | `/health` | -- | Health check |
| POST | `/analyze` | `x-api-key` | SSE stream of the agent's reasoning for `{ticker, query}` |
| GET | `/history` | `x-api-key` | Past recommendations from MemoryStore |
| GET | `/performance` | `x-api-key` | Model comparison + backtest results |

## Running the frontend

```bash
cd frontend
npm install
npm run dev
```

Points at the backend's SSE endpoint; set the backend URL/API key
wherever `App.jsx` expects them (see the frontend's own `README.md`).

## Testing

```bash
pytest -v
```

45 tests across `tests/test_tools.py`, `test_memory.py`,
`test_agent_logic.py`, and `test_main.py`. No real API key needed --
every test that would otherwise hit the LLM mocks `llm_with_tools`
directly (see `tests/test_agent_logic.py` for why this has to replace
the whole object rather than patch `.invoke`, given how recent
`langchain-core` implements tool-bound models).

## Agent evaluation

```bash
python scripts/evaluate_agent.py --n 5
```

Scores the live agent (real LLM calls -- costs money) on four
dimensions: core tool-calling accuracy, response latency,
groundedness against QuantTool's own signal, and a hallucination
check. Outputs a CSV, a JSON summary, a chart, and a raw JSON dump of
every full run for manual audit, all under `data/models/eval/`. See
the script's module docstring for exactly how each metric is computed
and why.

## Autonomous watchlist loop

```bash
python scripts/watch_loop.py --once
```

Meant to be triggered by cron / Windows Task Scheduler on a cadence,
not run as a standing process. See
[`docs/HARNESS%20AND%20LOOP%20ENGINEERING.md`](./docs/HARNESS%20AND%20LOOP%20ENGINEERING.md)
for the design rationale (budget caps, no-progress detection, what
counts as alert-worthy).

## CI/CD

`.github/workflows/ci.yml` runs on every push/PR to `main`:
1. **test** -- installs `requirements-backend.txt` + `requirements-test.txt`, runs `pytest`
2. **docker-build** -- builds the image and smoke-tests `/health` in a running container (no registry push, no deploy)

No GitHub Secrets required -- all tests use placeholder credentials and
mock the LLM.

## Model performance

The ML model predicts next-day direction (up/down) for 45 large-cap US
stocks. Next-day direction is close to a coin flip, and the numbers
say so:

| Model | Test accuracy | Test AUC | CV accuracy (walk-forward) |
|---|---|---|---|
| XGBoost | 0.506 | 0.508 | 0.507 |
| LightGBM | 0.500 | 0.502 | 0.511 |

Backtest over the test period (0.1% one-way cost):

| Strategy | Total return | Sharpe | Max drawdown |
|---|---|---|---|
| Model, all BUY signals | 54.3% | 1.55 | -15.8% |
| Model, top-5 by probability | 101.7% | 2.29 | -12.5% |
| Equal weight, all 45 stocks | 74.1% | 2.22 | -14.4% |

The all-signals strategy trails the equal-weight benchmark; the top-5
variant beats it over this single test window, which is too short to
treat as evidence of an edge. So `QuantTool` is best read as an
explainability component: for every call it returns the SHAP values of
that specific prediction (`prediction_drivers`, computed with the tree
model's native TreeSHAP) so the agent can say which features push the
model up or down, plus the model's test accuracy so the agent treats the
probability as one weak input among several, not as a forecast. See `data/models/model_comparison.csv` and
`data/backtest/backtest_results.csv`.

## Agent skill: `stock-research-brief`

`skill/stock-research-brief/` packages the agent's research workflow as
a portable SKILL.md
skill that runs inside Claude Code, Cursor, Codex CLI and other coding
agents, with no backend, no precomputed data and no API keys. It keeps
the parts that generalize and runs them on live data:

| This repo | In the skill |
|---|---|
| PriceTool | `scripts/technicals.py`: live yfinance OHLCV -> RSI, MACD, SMA 20/50/200, Bollinger %B, volatility, drawdown |
| SentimentTool | `scripts/news_sentiment.py`: FinBERT on headlines the agent just found (falls back to the agent's own judgment) |
| RAGTool | the agent's own web search |
| SimilarCaseTool | historical analogs in the ticker's own history, always compared with the base rate |
| QuantTool | left out (see Model performance) |
| `ensure_final` guardrail | a fixed report template and rules in SKILL.md |

Install for Claude Code:

```bash
cp -r skill/stock-research-brief ~/.claude/skills/
pip install yfinance pandas            # transformers torch optional, for FinBERT
```

Then ask your agent something like "analyze NVDA".

## Agent tools and guardrails

| Tool | Returns |
|---|---|
| `PriceTool` | price, 1/5/20/60-day returns, distance from SMA 20/50/200, RSI, MACD and histogram, Bollinger %B, 20-day volatility, 52-week range, `data_as_of` and `is_stale` |
| `SentimentTool` | FinBERT sentiment over the ticker's latest 14 days of news, article count, label counts, latest news date |
| `QuantTool` | next-day direction and probability, per-prediction SHAP drivers, global SHAP importance, model test accuracy |
| `RAGTool` | semantic search over company news and sector/macro news, relevance in 0-1 |
| `SimilarCaseTool` | 20 nearest historical feature vectors and how often the next day was up |

Guardrails:
- Local price CSVs are used only when fresh (4 days or less); otherwise live
  yfinance data is fetched, and a stale fallback is flagged `is_stale`.
- Tickers are normalized (`" nvda "` -> `NVDA`) and validated by the API (422 on bad input).
- `ensure_final` repairs an answer missing the `Final Signal` block by
  replacing the message (same id), so the history is never duplicated.
- `/analyze` streams with `agent_app.astream`, so one long analysis does
  not block other requests.

## Known limitations

- RAGTool is called conditionally (see `SYSTEM_PROMPT`'s RAGTOOL RULE
  in `backend/agent.py`), not on every request -- by design, but worth
  being able to explain if asked.
- `SentimentTool` and the notebooks' FinBERT scoring are decoupled:
  the agent reads precomputed scores from
  `data/sentiment/news_with_sentiment.csv` rather than running
  inference live, so sentiment is only as fresh as the last time
  `06_sentiment_analysis.ipynb` (or `scripts/daily_update.py`) was run;
  `latest_news_date` in the tool output says how fresh it is.
- `scikit-learn` is pinned to an exact version (`==1.8.0`) matching
  what `best_model.pkl` was trained with -- bump both together if you
  retrain.
