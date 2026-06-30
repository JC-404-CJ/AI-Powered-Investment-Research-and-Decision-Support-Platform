"""
streamlit_app.py

Browser dashboard for the investment research platform.

Run:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from agents.fixed_income_agent import FixedIncomeAgent
from agents.llm_client import MockLLMClient
from agents.narrative_guardrails import JsonlNarrativeAuditLogger
from agents.orchestrator import InvestmentCommittee
from agents.rag_agent import RAGAgent
from agents.valuation_agent import ValuationAgent
from backtest.walk_forward import run_walk_forward
from core.calibration import AgentCalibrationTracker, simulate_agent_calls
from core.metrics import full_performance_report, rolling_performance_metrics
from core.portfolio import build_hrp_portfolio, synthetic_returns
from core.report_export import generate_research_report
from core.valuation import FinancialInputs, PeerMultiples
from data.real_market import RealMarketDataSource
from data.synthetic_market import SyntheticMarketDataSource


def main():
    st = _load_streamlit()
    st.set_page_config(page_title="Investment Research Platform", layout="wide")

    st.title("Investment Research Platform")
    st.caption("Research Workspace | Portfolio | Valuation | Risk | Evidence | Audit | Performance | Committee")

    with st.sidebar:
        st.header("Analysis Setup")
        use_real = st.toggle("Use real market data", value=False)
        ticker = st.text_input("Ticker", value="AAPL" if use_real else "DEMOCORP").upper().strip()
        peers_text = st.text_input("Peers", value="MSFT,GOOGL,META,AMZN")
        start = st.text_input("Price start", value="2018-01-01")
        end = st.text_input("Price end", value=date.today().isoformat())
        yield_start = st.text_input("Yield start", value="2022-01-01")
        yield_end = st.text_input("Yield end", value=date.today().isoformat())
        run_button = st.button("Run analysis", type="primary")

    if run_button:
        with st.spinner("Running market data, SEC evidence, valuation, risk, committee, and audit checks..."):
            st.session_state["analysis_result"] = run_dashboard_analysis(
                ticker=ticker or "DEMOCORP",
                peers=[p.strip().upper() for p in peers_text.split(",") if p.strip()],
                use_real=use_real,
                start=start,
                end=end,
                yield_start=yield_start,
                yield_end=yield_end,
            )

    result = st.session_state.get("analysis_result")

    tab_workspace, tab_portfolio, tab_valuation, tab_risk, tab_evidence, tab_audit, tab_performance, tab_committee = (
        st.tabs(["Research", "Portfolio", "Valuation", "Risk", "Evidence", "Audit", "Performance", "Committee"])
    )

    with tab_workspace:
        _render_research_tab(st, result)

    with tab_evidence:
        _render_evidence_tab(st, result, ticker, use_real)

    with tab_portfolio:
        _render_hrp_tab(st, ticker, peers_text, use_real, start, end)

    with tab_valuation:
        _render_valuation_tab(st, result)

    with tab_risk:
        _render_risk_tab(st, result)

    with tab_audit:
        _render_audit_tab(st, result)

    with tab_performance:
        _render_performance_tab(st, result)

    with tab_committee:
        _render_committee_vote_tab(st, result)


def _require_analysis(st, result) -> bool:
    if result is None:
        st.info("Choose inputs in the sidebar and click **Run analysis** to populate this workspace.")
        return False
    if result["data_warning"]:
        st.warning(result["data_warning"])
    return True


def _render_research_tab(st, result):
    if not _require_analysis(st, result):
        return

    decision = result["decision"]
    val_output = result["valuation_output"]
    fi_output = result["fixed_income_output"]
    audit_logger = result["audit_logger"]

    st.subheader("Research Workspace")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final decision", decision.final_decision)
    c2.metric("DCF value/share", f"${val_output.raw_report.dcf.intrinsic_value_per_share:.2f}")
    c3.metric("Monte Carlo EV", f"${val_output.raw_report.monte_carlo.expected_value:.2f}")
    c4.metric("Rate overlay", fi_output.decision)
    st.write(decision.rationale)

    if st.button("Generate research report PDF", key="report_pdf_workspace"):
        report_path = generate_research_report(result)
        st.success(f"Research report generated: {report_path}")

    st.markdown("#### Workspace Map")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Workspace": "Valuation",
                    "Why it exists": "Turns fundamentals into DCF, comps, scenarios, Monte Carlo, and sensitivity outputs.",
                },
                {
                    "Workspace": "Risk",
                    "Why it exists": "Checks macro/rates exposure and evidence reliability before accepting a recommendation.",
                },
                {
                    "Workspace": "Evidence",
                    "Why it exists": "Shows which SEC excerpts support revenue, margin, capex, terminal growth, and risk assumptions.",
                },
                {
                    "Workspace": "Audit",
                    "Why it exists": "Documents data quality, lineage, faithfulness checks, and persistent audit records.",
                },
                {
                    "Workspace": "Performance",
                    "Why it exists": "Validates decisions with walk-forward returns and rolling institutional metrics.",
                },
                {
                    "Workspace": "Committee",
                    "Why it exists": "Shows role-by-role votes and decision provenance from source evidence to final call.",
                },
            ]
        ),
        use_container_width=True,
    )

    st.markdown("#### Data Quality Snapshot")
    _render_data_quality(st, result)
    st.caption(f"Narration checks: {_pass_fail_count(audit_logger.records)}")


def _render_data_quality(st, result):
    dq = result["data_quality"]
    dq_cols = st.columns(5)
    dq_cols[0].metric("Market data", dq["market_data"])
    dq_cols[1].metric("SEC filing", dq["sec_filing"])
    dq_cols[2].metric("Synthetic mode", dq["synthetic_mode"])
    dq_cols[3].metric("Latency", dq["latency_ms"])
    dq_cols[4].metric("Missing fields", dq["missing_fields"])
    st.dataframe(pd.DataFrame(dq["source_status"]), use_container_width=True)
    with st.expander("Data Lineage"):
        st.dataframe(pd.DataFrame(result["data_lineage"]), use_container_width=True)


def _render_valuation_tab(st, result):
    if not _require_analysis(st, result):
        return

    val_output = result["valuation_output"]
    report = val_output.raw_report

    st.subheader("Valuation")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("DCF value/share", f"${report.dcf.intrinsic_value_per_share:.2f}")
    c2.metric("Residual income/share", f"${report.residual_income:.2f}")
    c3.metric("Margin of safety", f"{val_output.margin_of_safety:.1%}")
    c4.metric("WACC", f"{report.wacc:.2%}")

    scenario_df = pd.DataFrame(
        {
            "Scenario": ["Bear", "Base", "Bull"],
            "Value/share": [report.scenarios.bear_value, report.scenarios.base_value, report.scenarios.bull_value],
        }
    )
    st.bar_chart(scenario_df, x="Scenario", y="Value/share")

    st.markdown("#### Monte Carlo Valuation")
    mc = report.monte_carlo
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Expected value/share", f"${mc.expected_value:.2f}")
    m2.metric("95% CI", f"${mc.ci_95_low:.2f} - ${mc.ci_95_high:.2f}")
    m3.metric("Probability undervalued", f"{mc.probability_undervalued:.1%}")
    m4.metric("5% CVaR", f"${mc.cvar_5:.2f}")
    hist_counts, hist_edges = np.histogram(mc.values, bins=40)
    st.bar_chart(
        pd.DataFrame({"Value/share": hist_edges[:-1], "Simulation count": hist_counts}).set_index("Value/share")
    )
    st.line_chart(mc.fan_chart())

    st.markdown("#### Sensitivity Surface")
    st.dataframe(report.sensitivity.grid.round(2), use_container_width=True)

    st.markdown("#### Method Cross-Check")
    st.dataframe(
        pd.DataFrame(
            [
                {"Method": "DCF", "Value/share": report.dcf.intrinsic_value_per_share},
                {"Method": "EV/EBITDA comps", "Value/share": report.comps.implied_value_ev_ebitda},
                {"Method": "P/E comps", "Value/share": report.comps.implied_value_pe},
                {"Method": "Residual income", "Value/share": report.residual_income},
            ]
        ),
        use_container_width=True,
    )


def _render_risk_tab(st, result):
    if not _require_analysis(st, result):
        return

    fi_output = result["fixed_income_output"]
    yield_panel_df = result["yield_panel_df"]
    reliability = _reliability_metrics(result["rag_output"], result["audit_logger"].records)

    st.subheader("Risk")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("NS level", f"{fi_output.ns_level:.4f}")
    c2.metric("NS slope", f"{fi_output.ns_slope:.4f}")
    c3.metric("NS curvature", f"{fi_output.ns_curvature:.4f}")
    c4.metric("10Y beta", f"{fi_output.rate_sensitivity.beta_to_10y:.2f}")
    st.write(fi_output.rate_sensitivity.message)
    st.line_chart(yield_panel_df.tail(126))

    st.markdown("#### Reliability Metrics")
    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("Evidence coverage", f"{reliability['evidence_coverage']:.0%}")
    r2.metric("Grounded claims", f"{reliability['grounded_claims']:.0%}")
    r3.metric("Unsupported claims", f"{reliability['unsupported_claims']:.0%}")
    r4.metric("Retrieval confidence", f"{reliability['retrieval_confidence']:.0%}")
    r5.metric("Overall reliability", f"{reliability['overall_reliability']:.0%}")


def _render_evidence_tab(st, result, ticker, use_real):
    if result is None:
        _render_rag_tab(st, ticker, use_real)
        return

    rag_output = result["rag_output"]
    st.subheader("SEC Evidence")
    if rag_output.from_synthetic:
        st.warning("Current analysis is using synthetic SEC evidence.")
    else:
        st.success(f"{rag_output.ticker} {rag_output.form_type}, filed {rag_output.filed_date}")
    _render_assumption_evidence(st, rag_output.assumption_blocks)
    st.markdown("#### Evidence-Grounded Narrative")
    st.write(rag_output.narrative)


def _render_audit_tab(st, result):
    if not _require_analysis(st, result):
        return

    audit_logger = result["audit_logger"]
    val_output = result["valuation_output"]
    fi_output = result["fixed_income_output"]

    st.subheader("Audit")
    _render_data_quality(st, result)
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("#### Valuation Narrative")
        st.write(val_output.narrative)
        st.success(
            "Faithfulness check passed" if val_output.faithfulness_report.passed else "Faithfulness check failed"
        )
    with g2:
        st.markdown("#### Fixed-Income Narrative")
        st.write(fi_output.narrative)
        st.success("Faithfulness check passed" if fi_output.faithfulness_report.passed else "Faithfulness check failed")

    audit_rows = [
        {
            "timestamp_utc": r.timestamp_utc,
            "agent": r.agent_name,
            "client": r.client_name,
            "faithful": r.faithfulness_report.passed,
            "numbers_checked": len(r.faithfulness_report.checked_numbers),
        }
        for r in audit_logger.records
    ]
    st.dataframe(pd.DataFrame(audit_rows), use_container_width=True)
    st.caption(f"Persistent audit log: {audit_logger.path}")


def _render_performance_tab(st, result):
    if not _require_analysis(st, result):
        return

    perf = result["performance"]
    price_df = result["price_df"]
    st.subheader("Performance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CAGR", f"{perf.cagr:.2%}")
    c2.metric("Sharpe", f"{perf.sharpe:.2f}")
    c3.metric("Max drawdown", f"{perf.max_drawdown:.2%}")
    c4.metric("Beta", f"{perf.beta:.2f}")
    st.line_chart(price_df[["close"]])

    wf_result = _walk_forward_result(price_df)
    rolling = rolling_performance_metrics(
        wf_result.strategy_returns,
        wf_result.benchmark_returns,
        window=min(63, max(21, len(wf_result.strategy_returns) // 3)),
    )
    if not rolling.empty:
        st.markdown("#### Rolling Metrics")
        st.line_chart(rolling)
        st.dataframe(rolling.tail(10).round(4), use_container_width=True)


def _render_committee_vote_tab(st, result):
    if not _require_analysis(st, result):
        return

    decision = result["decision"]
    st.subheader("Multi-Agent Investment Committee")
    vote_rows = [
        {
            "Role": vote.role,
            "Vote": vote.vote,
            "Confidence": f"{vote.confidence:.1%}",
            "Institutional rationale": vote.rationale,
        }
        for vote in decision.votes
    ]
    st.dataframe(pd.DataFrame(vote_rows), use_container_width=True)

    st.markdown("#### Decision Provenance")
    st.caption(
        "Trace from final committee decision back to valuation outputs, risk overlays, assumptions, "
        "and specific SEC evidence."
    )
    st.dataframe(_provenance_summary(decision.provenance), use_container_width=True)

    st.markdown("#### Source Evidence Behind The Vote")
    _render_committee_evidence_cards(st, decision.provenance)

    st.markdown("#### Calibration Snapshot")
    calibration_df = pd.DataFrame(
        [
            {
                "Agent": name,
                "Mean confidence": rep.mean_confidence,
                "Realized accuracy": rep.overall_accuracy,
                "Brier score": rep.brier_score,
                "ECE": rep.expected_calibration_error,
                "Overconfident": rep.is_overconfident,
            }
            for name, rep in result["calibration_reports"].items()
        ]
    )
    st.dataframe(calibration_df, use_container_width=True)


def _provenance_summary(provenance: list[dict]) -> pd.DataFrame:
    rows = []
    for node in provenance:
        if node.get("type") == "retrieved_chunk":
            continue
        rows.append(
            {
                "Decision layer": node.get("type", "").replace("_", " ").title(),
                "Node": node.get("label"),
                "Depends on": node.get("parent") or "Final decision",
                "Why it matters": _provenance_reason(node),
            }
        )
    return pd.DataFrame(rows)


def _provenance_reason(node: dict) -> str:
    node_type = node.get("type")
    if node_type == "committee":
        return "Final aggregated recommendation."
    if node_type == "valuation":
        return "Deterministic valuation anchor used by the committee."
    if node_type == "risk_overlay":
        return "Macro and rates risk can downgrade or temper the valuation call."
    if node_type == "assumption":
        return "DCF assumption that materially drives intrinsic value."
    if node_type == "sec_evidence":
        return "SEC filing evidence used to justify an assumption."
    return "Supporting decision artifact."


def _render_committee_evidence_cards(st, provenance: list[dict]) -> None:
    grouped: dict[str, list[dict]] = {}
    for node in provenance:
        if node.get("type") != "retrieved_chunk":
            continue
        key = node.get("parent", "SEC evidence").replace("sec_", "").replace("_", " ").title()
        grouped.setdefault(key, [])
        dedupe_key = (node.get("section"), node.get("char_start"), node.get("char_end"))
        if any(
            (item.get("section"), item.get("char_start"), item.get("char_end")) == dedupe_key for item in grouped[key]
        ):
            continue
        grouped[key].append(node)

    if not grouped:
        st.info("No retrieved SEC evidence is attached to this committee decision.")
        return

    for assumption, nodes in grouped.items():
        with st.expander(f"{assumption} | {len(nodes)} unique evidence excerpts"):
            for node in sorted(nodes, key=lambda item: item.get("score", 0), reverse=True):
                st.markdown(
                    f"**{node.get('section', '').replace('_', ' ').title()} evidence** "
                    f"| BM25 `{node.get('score', 0):.2f}` "
                    f"| chars `{node.get('char_start')}-{node.get('char_end')}`"
                )
                st.write(_trim_text(node.get("text", ""), 900))


def _trim_text(text: str, limit: int) -> str:
    clean = " ".join(str(text).split())
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


def _render_rag_tab(st, ticker, use_real):
    st.subheader("SEC 10-K / 10-Q Retrieval-Augmented Narration")
    st.caption(
        "Retrieval is deterministic BM25 over chunked filing sections (core/rag.py) -- "
        "no embeddings, no vector DB. The LLM only narrates the excerpts retrieval already "
        "selected, and a faithfulness check confirms it didn't introduce numbers absent from them."
    )

    col_a, col_b = st.columns([2, 1])
    with col_a:
        rag_ticker = st.text_input("Filing ticker", value=ticker or "AAPL", key="rag_ticker")
        rag_query = st.text_input(
            "Retrieval query",
            value="margin pressure revenue growth capex risk factors",
            key="rag_query",
        )
    with col_b:
        form_type = st.selectbox("Form type", ["10-K", "10-Q"], key="rag_form_type")
        force_synthetic = st.checkbox(
            "Force synthetic filing (skip EDGAR)",
            value=not use_real,
            help="Synthetic mode never touches the network -- useful offline or when EDGAR is rate-limited.",
            key="rag_force_synthetic",
        )
    run_rag = st.button("Retrieve & narrate", key="rag_run")

    if not run_rag:
        st.info("Enter a ticker and click **Retrieve & narrate**.")
        return

    with st.spinner(f"Fetching {form_type} for {rag_ticker}, chunking, and retrieving..."):
        output = _run_rag_analysis(rag_ticker, rag_query, form_type, force_synthetic)

    if output.from_synthetic:
        st.warning(
            f"Using a synthetic filing for {output.ticker} (real EDGAR fetch unavailable, "
            "rate-limited, or 'force synthetic' was checked). Retrieval and narration logic "
            "are identical in both modes -- only the source text differs."
        )
    else:
        cache_note = "(from local cache)" if output.from_cache else "(freshly fetched from EDGAR)"
        st.success(f"Live filing: {output.ticker} {output.form_type}, filed {output.filed_date} {cache_note}")

    st.markdown("#### Retrieved Excerpts")
    if not output.citation_block.excerpts:
        st.write("No excerpts matched this query in the searched sections.")
    for i, exc in enumerate(output.citation_block.excerpts, 1):
        with st.expander(f"Excerpt {i} -- {exc.section} (BM25 score {exc.score:.3f})"):
            st.write(exc.text)
            st.caption(f"chars {exc.char_start}-{exc.char_end} of the {exc.section} section")

    st.markdown("#### Valuation Assumption Linking")
    st.caption(
        "Each valuation assumption is matched against the filing via its own retrieval query, "
        "so the bear/base/bull narrative can cite a specific passage rather than asserting an opinion."
    )
    for assumption, block in output.assumption_blocks.items():
        label = assumption.replace("_", " ").title()
        if block.excerpts:
            best = block.excerpts[0]
            st.markdown(f"**{label}**")
            st.write(f"> {best.text[:280].strip()}{'...' if len(best.text) > 280 else ''}")
        else:
            st.markdown(f"**{label}**: _no supporting excerpt retrieved_")

    st.markdown("#### Narrative")
    st.write(output.narrative)
    st.success("Faithfulness check passed" if output.faithfulness_report.passed else "Faithfulness check FAILED")
    if not output.faithfulness_report.passed:
        for issue in output.faithfulness_report.issues:
            st.error(f"{issue.number} -- {issue.reason} ({issue.context})")


def _render_hrp_tab(st, ticker, peers_text, use_real, start, end):
    st.subheader("Hierarchical Risk Parity Portfolio Construction")
    st.caption(
        "Ledoit-Wolf shrunk covariance -> de Prado distance -> Ward linkage -> "
        "quasi-diagonalisation -> recursive bisection weights -> risk-contribution table -> "
        "backtest vs. equal-weight. (core/portfolio.py)"
    )

    default_universe = (
        ",".join([ticker] + [p.strip().upper() for p in peers_text.split(",") if p.strip()])
        if ticker
        else "AAPL,MSFT,GOOGL,AMZN,META,NVDA"
    )

    universe_text = st.text_input("Ticker universe (comma-separated)", value=default_universe, key="hrp_universe")
    n_obs = st.slider("Trading days of history", min_value=120, max_value=1500, value=500, step=20, key="hrp_n_obs")
    linkage_method = st.selectbox("Linkage method", ["ward", "average", "complete", "single"], key="hrp_linkage")
    run_hrp = st.button("Build HRP portfolio", key="hrp_run")

    if not run_hrp:
        st.info("Enter a ticker universe and click **Build HRP portfolio**.")
        return

    tickers = [t.strip().upper() for t in universe_text.split(",") if t.strip()]
    tickers = list(dict.fromkeys(tickers))  # de-dupe, keep order
    if len(tickers) < 2:
        st.error("Need at least 2 distinct tickers for HRP construction.")
        return

    with st.spinner(f"Fetching returns for {len(tickers)} tickers and constructing HRP portfolio..."):
        result, data_warning = _run_hrp_analysis(tickers, use_real, start, end, n_obs, linkage_method)

    if data_warning:
        st.warning(data_warning)

    st.markdown("#### HRP Weights vs. Equal Weight")
    weights_df = pd.DataFrame(
        {
            "Ticker": result.tickers,
            "HRP weight": [result.weights[t] for t in result.tickers],
            "Equal weight": [1.0 / len(result.tickers)] * len(result.tickers),
            "Risk contribution": [result.risk_contribution[t] for t in result.tickers],
        }
    ).sort_values("HRP weight", ascending=False)
    weights_display = weights_df.copy()
    for col in ["HRP weight", "Equal weight", "Risk contribution"]:
        weights_display[col] = weights_display[col].map(lambda v: f"{v:.2%}")
    st.dataframe(weights_display, use_container_width=True)
    st.bar_chart(weights_df.set_index("Ticker")[["HRP weight", "Equal weight"]])

    st.markdown("#### Risk Contribution")
    st.bar_chart(weights_df.set_index("Ticker")[["Risk contribution"]])

    st.markdown("#### Quasi-Diagonal Order (Dendrogram Leaf Order)")
    st.caption(
        "Assets are reordered so that highly correlated names sit next to each other -- "
        "this is the structural step that makes HRP different from a flat Markowitz optimisation."
    )
    st.write(" -> ".join(result.sorted_order))

    st.markdown("#### Correlation Matrix (Quasi-Diagonal Order)")
    corr_reordered = result.corr_matrix.loc[result.sorted_order, result.sorted_order]
    st.dataframe(corr_reordered.round(2), use_container_width=True)
    st.caption(
        "Values closer to 1.0 (warm) indicate assets that move together; closer to 0 or negative indicate diversification benefit."
    )

    st.markdown("#### Interactive Dendrogram Linkage")
    if result.dendrogram_edges is not None and not result.dendrogram_edges.empty:
        st.dataframe(result.dendrogram_edges.round({"Distance": 4}), use_container_width=True)

    st.markdown("#### Efficient Frontier")
    if result.efficient_frontier is not None and not result.efficient_frontier.empty:
        frontier = result.efficient_frontier[["Volatility", "Return", "Sharpe"]].copy()
        st.scatter_chart(frontier, x="Volatility", y="Return", size="Sharpe")
        st.dataframe(frontier.sort_values("Sharpe", ascending=False).head(10).round(4), use_container_width=True)

    if result.backtest is not None:
        bt = result.backtest
        st.markdown("#### Backtest: HRP vs Equal-Weight")
        st.caption(
            f"Walk-forward out-of-sample test: HRP weights are estimated on the prior "
            f"{bt.training_window} trading days and applied to the next "
            f"{bt.rebalance_size} trading days before rebalancing."
        )
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("HRP Sharpe", f"{bt.hrp_sharpe:.2f}", f"{bt.hrp_sharpe - bt.ew_sharpe:+.2f} vs EW")
        c2.metric("HRP CAGR", f"{bt.hrp_cagr:.2%}", f"{(bt.hrp_cagr - bt.ew_cagr) * 100:+.2f}pp vs EW")
        c3.metric("HRP Max DD", f"{bt.hrp_max_drawdown:.2%}")
        c4.metric("EW Max DD", f"{bt.ew_max_drawdown:.2%}")

        bt_df = pd.DataFrame(
            {"HRP": bt.hrp_cumulative, "Equal-weight": bt.ew_cumulative}, index=pd.DatetimeIndex(bt.dates)
        )
        st.line_chart(bt_df)

        st.markdown("#### Rolling Metrics")
        hrp_returns = pd.Series(bt.hrp_cumulative, index=pd.DatetimeIndex(bt.dates)).pct_change().fillna(0.0).values
        ew_returns = pd.Series(bt.ew_cumulative, index=pd.DatetimeIndex(bt.dates)).pct_change().fillna(0.0).values
        rolling = rolling_performance_metrics(hrp_returns, ew_returns, window=min(63, max(21, len(hrp_returns) // 3)))
        if not rolling.empty:
            rolling.index = pd.DatetimeIndex(bt.dates)[rolling.index]
            st.line_chart(rolling)
            st.dataframe(rolling.tail(10).round(4), use_container_width=True)


def run_dashboard_analysis(
    *,
    ticker: str,
    peers: list[str],
    use_real: bool,
    start: str,
    end: str,
    yield_start: str,
    yield_end: str,
) -> dict:
    started = time.perf_counter()
    data_warning = ""
    market_data_status = "Synthetic"
    if use_real:
        try:
            source = RealMarketDataSource()
            bundle = source.build_data_bundle(ticker, start, end, yield_start, yield_end, peers=peers or None)
            ticker = bundle.ticker
            price_df = bundle.price_history
            yield_panel_df = bundle.yield_curve_panel
            inputs = bundle.financial_inputs
            peer_multiples = bundle.peer_multiples
            market_data_status = "Live"
        except (ConnectionError, ValueError, ImportError) as exc:
            data_warning = f"Real-data mode failed: {exc}. Falling back to synthetic data."
            price_df, yield_panel_df, inputs, peer_multiples = _synthetic_bundle()
            ticker = "DEMOCORP"
    else:
        price_df, yield_panel_df, inputs, peer_multiples = _synthetic_bundle()
        ticker = "DEMOCORP"

    missing_fields = _missing_financial_fields(inputs)

    audit_path = Path("audit_logs") / f"{ticker.lower()}_narration_audit.jsonl"
    audit_logger = JsonlNarrativeAuditLogger(audit_path)
    llm = MockLLMClient()
    rag_agent = RAGAgent(llm, audit_logger=audit_logger, use_synthetic=not use_real or market_data_status != "Live")
    rag_output = rag_agent.analyze(ticker, form_type="10-K")
    valuation_agent = ValuationAgent(llm, audit_logger=audit_logger)
    fixed_income_agent = FixedIncomeAgent(llm, audit_logger=audit_logger)

    maturities = yield_panel_df.columns.values.astype(float)
    current_yields = yield_panel_df.iloc[-1].values
    yield_panel = yield_panel_df.values
    equity_returns, ten_year_changes = _aligned_rate_inputs(price_df, yield_panel_df)

    fi_output = fixed_income_agent.analyze(maturities, current_yields, yield_panel, equity_returns, ten_year_changes)

    tracker = AgentCalibrationTracker()
    committee = InvestmentCommittee(valuation_agent, fixed_income_agent, tracker)
    decision = committee.decide(
        ticker,
        inputs,
        peer_multiples,
        maturities,
        current_yields,
        yield_panel,
        equity_returns,
        ten_year_changes,
        assumption_evidence=rag_output.assumption_blocks,
    )
    val_output = decision.valuation_output
    fi_output = decision.fixed_income_output

    wf_result = _walk_forward_result(price_df)
    performance = full_performance_report(wf_result.strategy_returns, wf_result.benchmark_returns)
    calibration_reports = _calibration_reports(tracker)

    return {
        "data_warning": data_warning,
        "price_df": price_df,
        "yield_panel_df": yield_panel_df,
        "valuation_output": val_output,
        "fixed_income_output": fi_output,
        "decision": decision,
        "rag_output": rag_output,
        "performance": performance,
        "calibration_reports": calibration_reports,
        "audit_logger": audit_logger,
        "data_quality": {
            "market_data": market_data_status,
            "sec_filing": "Synthetic" if rag_output.from_synthetic else "Live",
            "synthetic_mode": "Yes" if market_data_status != "Live" or rag_output.from_synthetic else "No",
            "price_rows": str(len(price_df)),
            "filing_source": (
                "Cache" if rag_output.from_cache else ("Synthetic" if rag_output.from_synthetic else "EDGAR")
            ),
            "latency_ms": f"{(time.perf_counter() - started) * 1000:.0f} ms",
            "missing_fields": "None" if not missing_fields else ", ".join(missing_fields),
            "source_status": [
                {
                    "Provider": "Yahoo Finance",
                    "Status": "OK" if market_data_status == "Live" else "Synthetic fallback",
                    "Freshness": _freshness_label(price_df.index.max()),
                    "Cache": "No",
                    "Used by": "Prices, fundamentals, CCA, DCF",
                },
                {
                    "Provider": "SEC EDGAR",
                    "Status": "OK" if not rag_output.from_synthetic else "Synthetic fallback",
                    "Freshness": rag_output.filed_date,
                    "Cache": "Yes" if rag_output.from_cache else "No",
                    "Used by": "Evidence, assumptions, provenance",
                },
                {
                    "Provider": "FRED",
                    "Status": "OK" if market_data_status == "Live" else "Synthetic fallback",
                    "Freshness": _freshness_label(yield_panel_df.index.max()),
                    "Cache": "No",
                    "Used by": "Fixed-income overlay",
                },
            ],
        },
        "data_lineage": _data_lineage(inputs, market_data_status, rag_output),
    }


def _synthetic_bundle():
    source = SyntheticMarketDataSource(seed=42)
    ticker = "DEMOCORP"
    price_df = source.get_price_history(ticker, "2018-01-01", "2023-12-31")
    yield_panel_df = source.get_yield_curve_panel("2022-01-01", "2023-12-31")
    inputs = FinancialInputs(
        ticker=ticker,
        revenue=5000,
        ebit=900,
        ebitda=1100,
        tax_rate=0.22,
        capex=350,
        depreciation_amortization=200,
        change_in_nwc=50,
        net_debt=1200,
        shares_outstanding=400,
        cost_of_debt=0.045,
        cost_of_equity=0.095,
        market_cap=8000,
        total_debt=1800,
        revenue_growth_rate=0.07,
        terminal_growth_rate=0.025,
        net_income=600,
        book_value_equity=3500,
        current_price=20.0,  # calibrated: ~70% P(undervalued) vs DCF ~$23; realistic for a BUY scenario
    )
    peers = PeerMultiples(ev_ebitda_peers=[9.5, 10.5, 11.5, 12.0], pe_peers=[17, 19, 21, 23])
    return price_df, yield_panel_df, inputs, peers


def _aligned_rate_inputs(price_df: pd.DataFrame, yield_panel_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    aligned_rates = pd.concat(
        [price_df["return"].rename("equity_return"), yield_panel_df[10.0].diff().rename("ten_year_change")],
        axis=1,
        join="inner",
    ).dropna()
    if len(aligned_rates) >= 20:
        return aligned_rates["equity_return"].values, aligned_rates["ten_year_change"].values
    return price_df["return"].iloc[-len(yield_panel_df) :].values, yield_panel_df[10.0].diff().fillna(0).values


def _walk_forward_result(price_df: pd.DataFrame):
    def fit_fn(train_df):
        return {"trailing_mean": train_df["return"].tail(20).mean()}

    def decide_fn(fitted_state, current_row):
        return "BUY" if fitted_state["trailing_mean"] > 0 else "HOLD"

    initial_train_size = min(500, max(126, len(price_df) // 2))
    test_size = min(126, max(21, (len(price_df) - initial_train_size) // 4))
    return run_walk_forward(
        price_df,
        fit_fn,
        decide_fn,
        initial_train_size=initial_train_size,
        test_size=test_size,
        expanding=True,
    )


def _calibration_reports(tracker: AgentCalibrationTracker):
    rng = np.random.default_rng(123)
    tracker.log_many(simulate_agent_calls("FundamentalAgent_Demo", 300, 0.61, 0.32, rng))
    tracker.log_many(simulate_agent_calls("RiskAgent_Demo", 300, 0.58, 0.0, rng))
    return tracker.report_all()


def _missing_financial_fields(inputs: FinancialInputs) -> list[str]:
    fields = [
        "revenue",
        "ebit",
        "ebitda",
        "capex",
        "depreciation_amortization",
        "change_in_nwc",
        "net_debt",
        "shares_outstanding",
        "market_cap",
        "total_debt",
        "net_income",
        "book_value_equity",
        "current_price",
    ]
    missing = []
    for field in fields:
        value = getattr(inputs, field)
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            missing.append(field)
    return missing


def _freshness_label(ts) -> str:
    try:
        days = max(0, (pd.Timestamp(date.today()) - pd.Timestamp(ts).tz_localize(None)).days)
    except Exception:
        return "Unknown"
    if days == 0:
        return "Today"
    if days == 1:
        return "1 day"
    return f"{days} days"


def _data_lineage(inputs: FinancialInputs, market_data_status: str, rag_output) -> list[dict]:
    financial_source = "Yahoo Finance" if market_data_status == "Live" else "SyntheticMarketDataSource"
    filing_source = "SEC EDGAR" if not rag_output.from_synthetic else "Synthetic filing"
    revenue_block = rag_output.assumption_blocks.get("revenue_growth")
    revenue_evidence_count = len(revenue_block.excerpts) if revenue_block is not None else 0
    return [
        {
            "Field": "Revenue",
            "Value": inputs.revenue,
            "Source": financial_source,
            "Dataset": "Income Statement",
            "Transform": "Latest fiscal year",
            "Used by": "DCF revenue growth, CCA context",
        },
        {
            "Field": "EBIT / EBITDA",
            "Value": f"{inputs.ebit} / {inputs.ebitda}",
            "Source": financial_source,
            "Dataset": "Income Statement",
            "Transform": "Operating income and EBITDA",
            "Used by": "FCFF, EV/EBITDA",
        },
        {
            "Field": "CapEx",
            "Value": inputs.capex,
            "Source": financial_source,
            "Dataset": "Cash Flow Statement",
            "Transform": "Absolute capital expenditure",
            "Used by": "FCFF, evidence linking",
        },
        {
            "Field": "Net Debt",
            "Value": inputs.net_debt,
            "Source": financial_source,
            "Dataset": "Balance Sheet",
            "Transform": "Debt minus cash",
            "Used by": "Equity value bridge",
        },
        {
            "Field": "Revenue Growth Evidence",
            "Value": revenue_evidence_count,
            "Source": filing_source,
            "Dataset": rag_output.form_type,
            "Transform": "BM25 retrieval",
            "Used by": "Assumption justification",
        },
    ]


def _run_rag_analysis(ticker: str, query: str, form_type: str, force_synthetic: bool):
    audit_path = Path("audit_logs") / f"{ticker.lower()}_rag_audit.jsonl"
    audit_logger = JsonlNarrativeAuditLogger(audit_path)
    agent = RAGAgent(MockLLMClient(), audit_logger=audit_logger, use_synthetic=force_synthetic)
    return agent.analyze(ticker, query=query, form_type=form_type)


def _render_assumption_evidence(st, assumption_blocks: dict):
    rows = []
    for assumption, block in assumption_blocks.items():
        excerpts = block.excerpts
        rows.append(
            {
                "Assumption": assumption.replace("_", " ").title(),
                "Evidence": "Yes" if excerpts else "No",
                "Top section": excerpts[0].section if excerpts else "",
                "BM25": round(excerpts[0].score, 3) if excerpts else None,
                "Filing": f"{block.form_type} filed {block.filed_date}",
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    for assumption, block in assumption_blocks.items():
        label = assumption.replace("_", " ").title()
        with st.expander(label):
            if not block.excerpts:
                st.write("No filing excerpt retrieved for this assumption.")
            for exc in block.excerpts:
                st.caption(f"{exc.section} | BM25 {exc.score:.3f} | chars {exc.char_start}-{exc.char_end}")
                st.write(exc.text)


def _reliability_metrics(rag_output, audit_records) -> dict[str, float]:
    blocks = list(rag_output.assumption_blocks.values())
    evidence_coverage = sum(1 for block in blocks if block.excerpts) / len(blocks) if blocks else 0.0
    scores = [exc.score for block in blocks for exc in block.excerpts]
    retrieval_confidence = min(1.0, float(np.mean(scores)) / 5.0) if scores else 0.0
    faithful = sum(1 for record in audit_records if record.faithfulness_report.passed)
    grounded_claims = faithful / len(audit_records) if audit_records else 0.0
    unsupported_claims = 1.0 - grounded_claims
    overall = 0.4 * evidence_coverage + 0.3 * grounded_claims + 0.3 * retrieval_confidence
    return {
        "evidence_coverage": evidence_coverage,
        "grounded_claims": grounded_claims,
        "unsupported_claims": unsupported_claims,
        "retrieval_confidence": retrieval_confidence,
        "overall_reliability": overall,
    }


def _run_hrp_analysis(tickers: list[str], use_real: bool, start: str, end: str, n_obs: int, linkage_method: str):
    data_warning = ""
    returns_df = None

    if use_real:
        try:
            source = RealMarketDataSource()
            series = {}
            for t in tickers:
                price_df = source.get_price_history(t, start, end)
                series[t] = price_df["return"]
            returns_df = pd.DataFrame(series).dropna()
            if len(returns_df) < max(30, len(tickers) * 2):
                raise ValueError(
                    f"Only {len(returns_df)} overlapping return observations across "
                    f"{len(tickers)} tickers -- not enough history for a stable HRP fit."
                )
        except Exception as exc:
            data_warning = f"Real-data HRP fetch failed: {exc}. Falling back to synthetic correlated returns."
            returns_df = None

    if returns_df is None:
        returns_df = synthetic_returns(tickers, n_obs=n_obs, seed=42)
        if not data_warning:
            data_warning = (
                "Using synthetic correlated returns (toggle 'Use real market data' in the "
                "sidebar for live yfinance history)."
            )

    result = build_hrp_portfolio(returns_df, linkage_method=linkage_method)
    return result, data_warning


def _pass_fail_count(records) -> str:
    passed = sum(1 for record in records if record.faithfulness_report.passed)
    return f"{passed}/{len(records)} passed"


def _load_streamlit():
    try:
        import streamlit as st
    except ImportError as exc:
        raise ImportError("Install Streamlit to run the dashboard: python -m pip install streamlit") from exc
    return st


if __name__ == "__main__":
    main()
