# Institutional Investment Research Platform

This project is a Python research platform that combines equity valuation,
fixed-income curve modelling, GenAI-assisted research narration, calibration
tracking, real-market data adapters, and walk-forward backtesting.

I built it around one rule: the system can use language models to explain
research, but every financial number must come from deterministic,
auditable Python code. That makes the project easy to defend in an interview:
the valuation math, rate-risk model, backtest windows, and calibration metrics
can all be opened, tested, and explained line by line.

## What It Does

- Runs a CFA-style valuation stack: FCFF, FCFE, WACC, multi-stage DCF,
  EV/EBITDA and P/E comps, residual income, bear/base/bull scenarios, and
  margin of safety.
- Retrieves SEC 10-K/10-Q filings from EDGAR, chunks Business/Risk
  Factors/MD&A sections, and ranks excerpts with a from-scratch BM25 index --
  no embeddings, no vector DB. Valuation assumptions (revenue growth,
  terminal growth, margin pressure, capex intensity) are each linked to a
  specific retrieved excerpt rather than asserted as an unsupported opinion.
- Constructs multi-ticker portfolios with Hierarchical Risk Parity: Ledoit-Wolf
  shrunk covariance, de Prado correlation-distance clustering, recursive
  bisection weights, a risk-contribution table, and a backtest vs. equal-weight.
- Fits a Nelson-Siegel Treasury curve and uses a Kalman filter to track
  level, slope, and curvature through time.
- Flags equities with duration-like sensitivity to 10Y Treasury yield changes.
- Combines valuation and rate-risk signals through an investment committee
  orchestrator.
- Logs recommendations and confidence scores, then evaluates calibration with
  Brier score, Expected Calibration Error, realized accuracy, precision/recall,
  and decision entropy.
- Forces research narration into a structured JSON schema and checks mentioned
  numbers against the deterministic valuation/risk outputs before treating the
  narrative as faithful. The same discipline extends to retrieved filing
  evidence: the narration layer can only reference text retrieval actually
  surfaced.
- Runs expanding-window walk-forward backtests to avoid look-ahead bias.
- Supports synthetic data by default and real-data mode through yfinance,
  FRED Treasury yield curves, and live SEC EDGAR filing retrieval.

## Quick Start

```bash
pip install -r requirements.txt

# Full offline demo using synthetic market and yield-curve data
python demo.py

# Browser dashboard for interviews (Valuation Committee / SEC RAG / HRP tabs)
streamlit run streamlit_app.py

# Real-data mode for a US-listed ticker
python demo.py --real --ticker AAPL --peers MSFT,GOOGL,META,AMZN

# Test suite
python -m pytest tests/ -v
```

If real-data mode cannot reach a provider or a ticker is missing required
fundamentals, the demo prints the reason and falls back to synthetic data so
the rest of the pipeline still runs. The SEC RAG layer follows the same
pattern: if EDGAR is unreachable, rate-limited, or a ticker isn't found,
`RAGAgent` falls back to a synthetic-but-realistically-structured filing so
retrieval and narration still run end to end.

Live EDGAR filings are cached under `edgar_cache/` after the first fetch
(filed documents never change, so the cache has no expiry) -- repeated runs
during development or a live demo do not re-hit SEC's servers.

## Architecture

```text
quant-research-platform/
|-- core/
|   |-- valuation.py        # FCFF/FCFE/WACC/DCF/comps/residual income/scenarios
|   |-- fixed_income.py     # Nelson-Siegel, Kalman filter, duration, convexity, KRD
|   |-- rag.py               # BM25 chunking/indexing/retrieval over SEC filings
|   |-- portfolio.py         # Ledoit-Wolf cov, de Prado distance, HRP weights, backtest
|   |-- calibration.py      # Brier score, ECE, precision/recall, decision entropy
|   `-- metrics.py          # Sharpe, Sortino, Calmar, IR, alpha/beta, drawdown
|-- agents/
|   |-- llm_client.py       # Provider-agnostic research narration interface
|   |-- narrative_guardrails.py # JSON schema, number checks, audit logging
|   |-- valuation_agent.py  # Wraps the valuation core and narrates the output
|   |-- fixed_income_agent.py
|   |-- rag_agent.py         # Wraps SEC retrieval and narrates retrieved evidence
|   `-- orchestrator.py     # Investment committee and calibration logging
|-- backtest/
|   `-- walk_forward.py     # Expanding/rolling walk-forward engine
|-- data/
|   |-- synthetic_market.py # Offline market/yield-curve generator
|   |-- real_market.py      # yfinance prices/fundamentals + FRED yield curves
|   `-- sec_edgar.py         # EDGAR filing fetch, HTML->text, section split, local cache
|-- tests/                  # Unit and integration tests
|-- demo.py                 # Single-command terminal demo
`-- streamlit_app.py        # Browser dashboard for interview demos
```

## Design Choices

**1. Financial math first, narration second.**
`core/valuation.py`, `core/fixed_income.py`, `core/metrics.py`, and
`core/calibration.py` contain the auditable calculations. The narration layer
only receives already-computed outputs and turns them into analyst-style text.

**2. Narration is structured and checked.**
`agents/narrative_guardrails.py` requires narration to parse into a JSON schema
with thesis, valuation summary, key risks, confidence rationale, numbers used,
and sources. A deterministic faithfulness checker extracts every mentioned
number and compares it with the approved research outputs. If the narrative
mentions a number that does not match the model output, the report is flagged.

**3. Every model call has an audit trail.**
The agents record prompt, response, parsed JSON, client name, timestamp, and
faithfulness result in an audit record. In a deployed fintech setting, the same
record shape can be written to durable storage for model risk review. The
dashboard persists the same audit shape as JSONL under `audit_logs/`.

**4. Confidence is model-derived, not guessed.**
The valuation confidence score is based on agreement across DCF, comps, and
residual income. The fixed-income confidence score is based on Kalman filter
state uncertainty. The calibration framework then checks whether those
confidence scores match realized outcomes.

**5. Backtesting uses forward-only windows.**
`backtest/walk_forward.py` trains on one window, predicts the next unseen
window, then repeats. This is intentionally more realistic than a single static
train/test split.

**6. Real data and offline reproducibility both matter.**
The project can run fully offline with synthetic data, which makes testing and
presentation reliable. It can also pull delayed equity prices/fundamentals from
yfinance and Treasury curves from FRED when internet access is available.

**7. Retrieval is deterministic; only narration is generative.**
`core/rag.py` ranks filing excerpts with a from-scratch BM25 index -- the same
"reimplement it so it's auditable" choice as `core/calibration.py`'s
precision/recall. The LLM layer never selects which excerpts matter; it only
explains excerpts retrieval already chose, and `check_narrative_faithfulness`
applies the same number-grounding discipline to RAG narratives as it does to
valuation and fixed-income narratives.

**8. HRP uses shrinkage and a real distance metric, not shortcuts.**
`core/portfolio.py` uses Ledoit-Wolf shrunk covariance rather than raw sample
covariance, because sample covariance is poorly conditioned once the number of
assets approaches the number of return observations -- a standard quant
interview question ("why shrinkage?") with the answer living in the
docstring. Clustering uses de Prado's `sqrt(0.5*(1-rho))` distance rather than
`1-|rho|`, because only the former satisfies the triangle inequality required
for valid hierarchical clustering.

## GenAI Integration

The platform exposes a small `LLMClient` interface. The default
`MockLLMClient` is deterministic so the test suite and demo remain reproducible.
For live narration, `AnthropicLLMClient` is already implemented:

```bash
pip install anthropic
set ANTHROPIC_API_KEY=your_key_here
```

Then construct the agents with `AnthropicLLMClient()` instead of
`MockLLMClient()`. No valuation, risk, calibration, faithfulness checking, or
backtesting code needs to change.

## Dashboard

`streamlit_app.py` turns the project into a browser demo with three tabs:

- **Valuation Committee** -- ticker inputs, synthetic/real-data mode, valuation
  cards, scenario charts, a yield-curve view, committee decisioning, structured
  narration, faithfulness status, persistent prompt/response audit records,
  walk-forward performance, and calibration tables.
- **SEC Filing RAG** -- pick a ticker and form type, retrieve ranked excerpts
  from Risk Factors/MD&A/Business, see each valuation assumption linked to a
  specific retrieved passage, and read the narrative with its faithfulness
  check result.
- **HRP Portfolio Construction** -- pick a ticker universe, see the
  quasi-diagonal correlation clustering, HRP weights vs. equal-weight, the
  risk-contribution table, and a cumulative-return backtest.

Run it with:

```bash
streamlit run streamlit_app.py
```

The app is designed to run offline with synthetic data for reliable
interviews. Real-data mode uses the same yfinance/FRED adapter as `demo.py`
for the Valuation Committee tab, and the same EDGAR adapter as the RAG agent
for the SEC Filing RAG tab. The HRP tab can pull live yfinance return history
for the configured ticker universe, or use deterministic synthetic correlated
returns when offline.

## Verification

The test suite covers:

| Suite | Focus |
|---|---|
| `test_valuation.py` | WACC, FCFF, DCF monotonicity, comps, residual income, scenarios, recommendation logic |
| `test_fixed_income.py` | Nelson-Siegel parameter recovery, Kalman tracking, bond pricing, duration/convexity, rate sensitivity |
| `test_calibration_and_metrics.py` | Brier score, ECE, overconfidence flagging, drawdown, Calmar, alpha/beta, performance reporting |
| `test_end_to_end.py` | Synthetic data, both research agents, committee decisioning, walk-forward backtest, calibration logging |
| `test_real_market.py` | Mocked yfinance/FRED normalization for prices, statements, peer multiples, and Treasury curves |
| `test_narrative_guardrails.py` | Structured narration, audit logging, and detection of invented financial numbers |
| `test_dashboard.py` | Offline dashboard pipeline without requiring a browser session |
| `test_rag_and_portfolio.py` | BM25 chunking/scoring, EDGAR HTML/section parsing, Ledoit-Wolf/distance/linkage/HRP-weight math, HRP end-to-end construction, RAG agent faithfulness in synthetic mode |

One useful regression test is
`test_residual_income_is_per_share_not_total`: it protects against a units bug
where residual income could be compared as total equity value while DCF and
comps were per-share values.

## Interview Walkthrough

1. Start with `streamlit_app.py` and show the browser dashboard.
2. Run `demo.py` if you want a fast terminal view of the same pipeline.
3. Open `core/valuation.py` and explain how FCFF, WACC, DCF, comps, residual
   income, scenarios, and margin of safety are calculated.
4. Open `core/fixed_income.py` and explain the Nelson-Siegel factors plus the
   Kalman filter state update.
5. Open `agents/orchestrator.py` and show how a BUY can be downgraded to HOLD
   by the fixed-income risk overlay.
6. Open `agents/narrative_guardrails.py` and show how invented numbers are
   flagged before narration is trusted.
7. Open `core/calibration.py` and explain how confidence is checked against
   realized outcomes.
8. Open `backtest/walk_forward.py` and show why `test_start == train_end`
   prevents look-ahead bias.
9. Open `core/rag.py` and walk through chunking and BM25 scoring by hand on a
   small example -- this is the part of the project most likely to get
   "how does this actually work" follow-up questions, and it's short enough
   to trace end to end on a whiteboard.
10. Open `core/portfolio.py` and explain why Ledoit-Wolf shrinkage and de
    Prado's distance metric are used instead of the naive versions -- both
    are common quant interview questions with the answer already written
    into the docstrings.

## Suggested CV Bullet

Built an institutional investment research platform in Python combining a
CFA-style equity valuation engine (FCFF/FCFE/WACC/DCF/comps/residual income),
a from-scratch BM25 retrieval layer over SEC 10-K/10-Q filings with
valuation-assumption evidence linking, Hierarchical Risk Parity portfolio
construction (Ledoit-Wolf shrinkage, de Prado clustering, risk-contribution
analysis, backtest vs. equal-weight), a Kalman-filtered Nelson-Siegel
fixed-income risk overlay, structured GenAI research narration with
deterministic number- and citation-faithfulness checks and persistent JSONL
audit logging, yfinance/FRED/SEC EDGAR real-data adapters, calibration metrics
(Brier score and Expected Calibration Error), a three-tab Streamlit interview
dashboard, and walk-forward backtesting with institutional performance
statistics.

## Methodology References

- CFA Institute Level I/II curriculum: Equity Valuation, Corporate Issuers,
  Fixed Income, and Portfolio Management
- Damodaran, A., *Investment Valuation*
- Penman, S., *Financial Statement Analysis and Security Valuation*
- Nelson, C.R. and Siegel, A.F. (1987), "Parsimonious Modeling of Yield Curves"
- Diebold, F.X. and Li, C. (2006), "Forecasting the Term Structure of
  Government Bond Yields"
- Brier, G.W. (1950), "Verification of Forecasts Expressed in Terms of
  Probability"
- Guo, C. et al. (2017), "On Calibration of Modern Neural Networks"
- Sharpe, W.F. (1994), "The Sharpe Ratio"
- Robertson, S.E. and Zaragoza, H. (2009), "The Probabilistic Relevance
  Framework: BM25 and Beyond"
- de Prado, M.L. (2016), "Building Diversified Portfolios that Outperform
  Out-of-Sample," *Journal of Portfolio Management*, 42(4)
- Ledoit, O. and Wolf, M. (2004), "A Well-Conditioned Estimator for
  Large-Dimensional Covariance Matrices," *Journal of Multivariate Analysis*, 88(2)

## Scope

This is a research and interview project, not a broker-connected trading
system. It does not place trades and should not be used as financial advice.
Synthetic data is used by default; real-data mode depends on delayed or
third-party provider data (yfinance, FRED, SEC EDGAR). EDGAR filing retrieval
respects SEC's fair-access policy (descriptive User-Agent, local caching to
avoid repeat requests) and falls back to a synthetic filing if EDGAR is
unreachable or rate-limited, so the RAG demo never depends on live network
access being available at presentation time.

## License

MIT, for educational and research purposes.
