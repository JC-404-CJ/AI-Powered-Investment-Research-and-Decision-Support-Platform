# Interview Presentation Guide

## 60-Second Pitch

I built an institutional-style investment research platform that combines
fundamental equity valuation, SEC filing retrieval-augmented narration,
Hierarchical Risk Parity portfolio construction, fixed-income curve modelling,
GenAI-assisted research narration, calibration tracking, and walk-forward
backtesting.

The main design choice is that language models never create the financial
numbers, and they never select what evidence to retrieve either. Valuation,
yield-curve modelling, filing retrieval (BM25, not embeddings), portfolio
construction, performance metrics, and calibration are all deterministic
Python modules. The narration layer returns structured JSON, and a
faithfulness checker verifies that any number or cited excerpt it mentions
matches the approved model output or the retrieved filing text.

## Demo Flow

1. Launch the browser dashboard:

```bash
streamlit run streamlit_app.py
```

2. Keep the terminal demo available as a fallback:

```bash
python demo.py
```

3. Point out the dashboard's three tabs:

**Valuation Committee**
- Synthetic or real market data loading
- CFA valuation agent
- Fixed-income / credit risk overlay
- Investment committee decision
- Walk-forward backtest
- Calibration report
- GenAI narration governance

**SEC Filing RAG**
- BM25 retrieval over a real (or synthetic-fallback) 10-K/10-Q
- Per-assumption evidence linking (revenue growth, margins, capex, terminal growth)
- Narrative with citation-grounded faithfulness check

**HRP Portfolio Construction**
- Quasi-diagonal correlation clustering
- HRP weights vs. equal-weight, risk-contribution table
- Backtest vs. equal-weight

4. If internet access is available, run:

```bash
python demo.py --real --ticker AAPL --peers MSFT,GOOGL,META,AMZN
```

## Strong Talking Points

- The valuation engine includes FCFF, FCFE, WACC, multi-stage DCF, comparable
  multiples, residual income, and scenario analysis.
- The fixed-income module fits Nelson-Siegel curves and tracks level/slope/
  curvature with a Kalman filter.
- The risk overlay can downgrade an attractive equity call when rate
  sensitivity is high.
- Narration is schema-constrained and checked for invented numbers before it
  is treated as faithful.
- Every narration call records the prompt, raw response, parsed JSON, client
  name, timestamp, and faithfulness result. The dashboard persists this to
  JSONL under `audit_logs/`.
- Confidence is checked with calibration metrics instead of being taken at
  face value.
- The backtester uses expanding walk-forward windows, so the strategy never
  trains on future data.
- The real-data adapter normalizes yfinance statements and FRED Treasury
  curves into the same contracts used by the synthetic data path.
- SEC filing retrieval is BM25 (term-frequency/inverse-document-frequency over
  chunked sections), not an embeddings API or vector database -- every
  retrieved excerpt's score can be recomputed and explained by hand, and it
  works fully offline against a synthetic filing when EDGAR isn't reachable.
- HRP portfolio weights come from Ledoit-Wolf shrunk covariance and de Prado
  correlation-distance clustering, not a textbook-shortcut version -- both
  choices are deliberate fixes for known failure modes (singular sample
  covariance; a non-metric "1 minus correlation" distance) and are documented
  inline for follow-up questions.

## Files To Open Live

- `demo.py` for the complete pipeline
- `streamlit_app.py` for the browser demo
- `core/valuation.py` for the valuation math
- `core/fixed_income.py` for Nelson-Siegel and Kalman filtering
- `core/rag.py` for BM25 chunking/indexing/retrieval
- `data/sec_edgar.py` for EDGAR fetch, caching, and section extraction
- `core/portfolio.py` for Ledoit-Wolf covariance, de Prado distance, and HRP weights
- `agents/narrative_guardrails.py` for structured narration and number checks
- `agents/orchestrator.py` for the committee decision rule
- `core/calibration.py` for Brier score, ECE, and overconfidence detection
- `backtest/walk_forward.py` for no-look-ahead evaluation

## Likely Questions

**Why use GenAI here?**  
For analyst-style narration and communication, not for unverified calculation
or evidence selection. That keeps the outputs explainable while still showing
how GenAI fits into a finance workflow.

**How do you stop hallucinated financial numbers?**  
Narration must return JSON with an explicit `numbers_used` list. The
faithfulness checker extracts mentioned numbers and compares them against the
deterministic valuation and risk outputs. Mismatches are flagged and logged.

**Why not just embed the filing and use a vector DB?**  
For a project this size, BM25 is the more defensible choice in an interview:
it's a few hundred lines of inspectable Python with no external service
dependency, no embedding-model version to track, and a score you can
recompute by hand for any retrieved excerpt. Embeddings would be the right
call at a much larger corpus scale (cross-filing, cross-company semantic
search) where BM25's vocabulary-overlap limitation actually bites; for
single-filing retrieval the trade-off favors transparency.

**Why Ledoit-Wolf shrinkage instead of plain sample covariance?**  
Sample covariance becomes singular or numerically unstable once the number of
assets isn't much smaller than the number of return observations. Shrinking
toward a structured target (scaled identity) guarantees a well-conditioned,
invertible matrix, which HRP's recursive bisection needs to be stable.

**How do you know the agents are reliable?**  
Each decision can be logged with its confidence and realized outcome. The
calibration tracker computes Brier score, Expected Calibration Error, realized
accuracy, and an overconfidence flag.

**What would you add next?**  
Options Greeks (Black-Scholes price, the full Greek set, an IV stress table),
wrapping the platform as a FastAPI service for `/analyze`, `/valuation`,
`/risk-overlay`, and `/narration-audit` endpoints, and a Docker
Compose one-command launch. The dashboard, audit layer, RAG retrieval, and
portfolio construction are already in place to build those on top of.

**What is the biggest engineering lesson?**  
Keep the numerical core deterministic and tested. Then add GenAI as an
interface layer around the analysis rather than as the source of truth --
and extend that same discipline to retrieval (deterministic ranking) once
the project needs evidence, not just numbers, to be trustworthy.
