---
name: stock-research-brief
description: Produce a structured, evidence-based research brief on a US-listed stock (technicals, recent news and sentiment, historical analogs, risks) with live data. Use when the user asks to analyze, research or give a view on a ticker or company, e.g. "analyze NVDA", "what's going on with Tesla stock", "is AAPL overbought".
---

# Stock Research Brief

Turn "analyze <ticker>" into a short, sourced brief. You gather the evidence with live data, weigh it, and give a view with its reasoning and its risks. You never invent numbers: every figure in the brief comes from a script output or a cited source.

## Setup (once)

```bash
pip install yfinance pandas            # required
pip install transformers torch         # optional: enables FinBERT sentiment
```

If the user's environment cannot install packages or reach Yahoo Finance, use any market-data tool you have (quotes, OHLCV, financials) and compute the same indicators from it.

## Workflow

Run steps 1 and 2 in parallel when you can.

1. **Technicals.** Run `python scripts/technicals.py <TICKER>` (several tickers are allowed). It prints JSON with price, returns, trend vs. SMA 20/50/200, RSI(14), MACD, Bollinger %B, realized volatility, drawdown, distance from the 52-week high/low, relative volume, and historical analogs. Note `data_as_of`: if it is not the latest trading day, say so.

2. **News.** Search the web for news on the company from the last 7-14 days. Collect 8-15 headlines from reputable sources (company IR, Reuters, Bloomberg, CNBC, WSJ, FT, SEC filings), each with date and source. Note the catalysts: earnings date, guidance, product launches, regulation, analyst rating changes, macro events that affect the sector.

3. **Sentiment.** Pipe the headlines to `python scripts/news_sentiment.py -` (one per line). If it exits with code 2 (FinBERT not installed), classify each headline yourself as positive / negative / neutral for the stock and say the sentiment is your own judgment. Either way, weigh by importance: one guidance cut outweighs five neutral product stories.

4. **Historical analogs.** Read `historical_analogs` from step 1: past days in this stock's own history with a similar RSI and the same MACD direction, and what the price did 5 and 20 trading days later. Always compare `fwd_20d_up_rate` with `baseline_20d_up_rate` (the up-rate over all days). An analog up-rate close to the baseline means the current setup carries no special signal; say that rather than presenting the analog rate as a forecast.

5. **Weigh and decide.** Combine the evidence into one view: **Bullish**, **Bearish**, **Neutral**, or **Mixed**, with a confidence of low / medium / high. Confidence is high only when technicals, news and analogs agree and nothing major is pending. If earnings or another binary event is within ~10 days, cap confidence at medium and say why.

6. **Write the brief** using the template below.

## Brief template

```markdown
# <TICKER> — <Company name> · research brief (<data_as_of>)

**View: <Bullish | Bearish | Neutral | Mixed> · confidence <low | medium | high>**
<2-3 sentences: the view and the main reason for it.>

## Price and technicals
| Metric | Value | Read |
|---|---|---|
| Price / 1d / 20d / 1y | ... | ... |
| Trend (vs SMA 50 / 200) | ... | ... |
| RSI(14) | ... | ... |
| MACD | ... | ... |
| Volatility (20d ann.) / drawdown | ... | ... |
<one line on what the technical picture says overall>

## News and catalysts (last ~2 weeks)
- <date> · <source> · <headline> → <why it matters>
- ...
**Sentiment:** <bullish / bearish / neutral>, <FinBERT mean score or "analyst judgment">. <one line>
**Upcoming:** <earnings date, events>

## Historical analogs
<n> past setups like today's: 20-day up-rate <x>% vs <baseline>% for all days, median 20-day move <y>%. <one line: informative or not>

## Bull case / Bear case
- **Bull:** ...
- **Bear:** ...

## Key risks and what would change the view
- ...

*Sources:* <links>
*This brief is for research and education, not investment advice. Past patterns do not predict future returns.*
```

## Rules

- Every number must come from script output or a cited source. If a figure is unavailable, write "n/a"; never estimate it.
- Do not give price targets, position sizes, or "buy now / sell now" instructions. The view describes the evidence, not a trade.
- Keep facts and interpretation separate: the table states values, the "Read" column and the summary interpret them.
- If the user holds a position or asks "should I buy", give the brief plus the factors they should weigh, and remind them that you are not a financial advisor.
- For several tickers, write one brief each, then a short comparison table (view, confidence, RSI, 20d return, main catalyst).
- Prefer the user's language for the brief; keep tickers and indicator names (RSI, MACD, SMA) in English.

## Reading the indicators

- **RSI(14)**: above 70 overbought, below 30 oversold. In strong trends RSI can stay extreme for weeks, so treat it as context, not a reversal call.
- **MACD histogram**: positive means short-term momentum is above its average. `macd_cross_last_5d` flags a fresh crossover.
- **vs SMA 200**: above means the long-term trend is up. Price below SMA 50 but above SMA 200 is a pullback inside an uptrend.
- **Bollinger %B**: above 1 is outside the upper band, below 0 outside the lower band.
- **Relative volume**: above ~1.5 means today's move had unusual participation.
