"""
FastAPI service for the institutional research platform.

Run locally:
    uvicorn api_app:app --reload
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from agents.llm_client import MockLLMClient
from agents.rag_agent import RAGAgent
from core.portfolio import build_hrp_portfolio, synthetic_returns
from core.report_export import generate_research_report
from core.valuation import FinancialInputs, PeerMultiples, full_valuation
from streamlit_app import run_dashboard_analysis

try:
    from fastapi import FastAPI
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install FastAPI extras: python -m pip install fastapi uvicorn pydantic") from exc


class AnalyzeRequest(BaseModel):
    ticker: str = "AAPL"
    peers: list[str] = ["MSFT", "GOOGL", "META", "AMZN"]
    use_real: bool = False
    start: str = "2023-01-01"
    end: str = "2026-06-01"
    yield_start: str = "2024-01-01"
    yield_end: str = "2026-06-01"


class PortfolioRequest(BaseModel):
    tickers: list[str] = ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA"]
    n_obs: int = 756


app = FastAPI(title="Investment Research Platform", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok", "service": "investment-research-platform"}


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    result = run_dashboard_analysis(
        ticker=req.ticker,
        peers=req.peers,
        use_real=req.use_real,
        start=req.start,
        end=req.end,
        yield_start=req.yield_start,
        yield_end=req.yield_end,
    )
    return _analysis_summary(result)


@app.post("/valuation")
def valuation(inputs: dict):
    fin = FinancialInputs(**inputs["financial_inputs"])
    peers = PeerMultiples(**inputs.get("peer_multiples", {}))
    report = full_valuation(fin, peers)
    return {
        "ticker": report.ticker,
        "recommendation": report.recommendation,
        "dcf_value": report.dcf.intrinsic_value_per_share,
        "monte_carlo_expected": report.monte_carlo.expected_value,
        "probability_undervalued": report.monte_carlo.probability_undervalued,
        "sensitivity": report.sensitivity.grid.where(pd.notna(report.sensitivity.grid), None).to_dict(),
    }


@app.get("/rag/{ticker}")
def rag(ticker: str, form_type: str = "10-K", synthetic: bool = True):
    agent = RAGAgent(MockLLMClient(), use_synthetic=synthetic)
    output = agent.analyze(ticker, form_type=form_type)
    return {
        "ticker": output.ticker,
        "form_type": output.form_type,
        "filed_date": output.filed_date,
        "from_synthetic": output.from_synthetic,
        "assumption_evidence": {k: len(v.excerpts) for k, v in output.assumption_blocks.items()},
    }


@app.post("/portfolio")
def portfolio(req: PortfolioRequest):
    returns = synthetic_returns(req.tickers, n_obs=req.n_obs)
    result = build_hrp_portfolio(returns)
    frontier_records = []
    if result.efficient_frontier is not None and not result.efficient_frontier.empty:
        cols = [c for c in ["Return", "Volatility", "Sharpe"] if c in result.efficient_frontier.columns]
        frontier_records = result.efficient_frontier[cols].head(20).to_dict("records")
    return {
        "tickers": result.tickers,
        "weights": result.weights,
        "risk_contribution": result.risk_contribution,
        "frontier": frontier_records,
    }


@app.post("/committee")
def committee(req: AnalyzeRequest):
    result = run_dashboard_analysis(
        ticker=req.ticker,
        peers=req.peers,
        use_real=req.use_real,
        start=req.start,
        end=req.end,
        yield_start=req.yield_start,
        yield_end=req.yield_end,
    )
    decision = result["decision"]
    return {
        "ticker": decision.ticker,
        "decision": decision.final_decision,
        "rationale": decision.rationale,
        "votes": [vars(v) for v in decision.votes],
        "provenance_nodes": len(decision.provenance),
    }


@app.get("/audit")
def audit(limit: int = 50):
    rows = []
    for path in Path("audit_logs").glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines()[-limit:]:
            rows.append(json.loads(line))
    return {"records": rows[-limit:]}


@app.post("/report")
def report(req: AnalyzeRequest):
    result = run_dashboard_analysis(
        ticker=req.ticker,
        peers=req.peers,
        use_real=req.use_real,
        start=req.start,
        end=req.end,
        yield_start=req.yield_start,
        yield_end=req.yield_end,
    )
    path = generate_research_report(result)
    return {"report_path": str(path)}


def _analysis_summary(result: dict) -> dict:
    val = result["valuation_output"].raw_report
    decision = result["decision"]
    return {
        "ticker": decision.ticker,
        "decision": decision.final_decision,
        "dcf_value": val.dcf.intrinsic_value_per_share,
        "monte_carlo_expected": val.monte_carlo.expected_value,
        "probability_undervalued": val.monte_carlo.probability_undervalued,
        "data_quality": result["data_quality"],
        "votes": [vote.__dict__ for vote in decision.votes],
        "provenance_nodes": len(decision.provenance),
    }
