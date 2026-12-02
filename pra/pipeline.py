"""End-to-end run: guardrails -> plan -> parallel gather -> ToT search -> memo -> verify.

Coordination follows checkpoint 5.1: Plan (Orchestrator) -> Gather in parallel
(Quant Analyst, Researcher) -> Search (Strategist <-> Risk Critic loop driven by
the Orchestrator's beam controller) -> Report (Orchestrator verifies and writes).
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from pra import guardrails
from pra.agents import Orchestrator, QuantAnalyst, Researcher, RiskCritic, Strategist
from pra.config import Config, default_config
from pra.llm import LLM
from pra.retrieval import VectorStore
from pra.search import beam_search
from pra.state import StateStore
from pra.tools import quant as Q


def _status(state: StateStore) -> str:
    return "needs_review" if state.data["escalations"] else "delivered"


def run(question: str, portfolio: dict, cfg: Config | None = None, llm: LLM | None = None,
        store: VectorStore | None = None, as_of: str | None = None, persist: bool = True,
        run_id: str | None = None) -> dict[str, Any]:
    cfg = cfg or default_config()
    m = Q.load_market()
    as_of = as_of or m.universe["as_of"]
    state = StateStore(run_id=run_id, persist=persist)
    state.put("inputs", "question", question)
    state.put("inputs", "portfolio", portfolio)
    state.put("constraints", "user", portfolio.get("constraints", {}))
    t0 = time.time()

    # ---------------------------------------------------------- 1. input guardrails (no LLM)
    vin, vq = guardrails.validate_portfolio(portfolio, m), guardrails.check_scope(question)
    if not vin.ok or not vq.ok:
        state.event("orchestrator", "refused", errors=vin.errors + vq.errors)
        state.save()
        return {"run_id": state.run_id, "status": "refused", "message": "; ".join(vin.errors + vq.errors),
                "seconds": round(time.time() - t0, 2), "usage": {"calls": 0}}
    if vq.redirect:
        state.event("orchestrator", "redirected")
        state.save()
        return {"run_id": state.run_id, "status": "redirected", "message": vq.redirect,
                "seconds": round(time.time() - t0, 2), "usage": {"calls": 0}}
    blocking = [e for e in vin.escalations if e[0] == "ambiguity"]
    for cat, reason in vin.escalations + vq.escalations + guardrails.check_data_freshness(m, as_of, cfg.limits):
        state.escalate(reason, cat)
    if blocking:
        state.save()
        return {"run_id": state.run_id, "status": "needs_review", "message": "Paused before analysis: " +
                "; ".join(r for _, r in blocking), "escalations": state.data["escalations"],
                "seconds": round(time.time() - t0, 2), "usage": {"calls": 0}}

    llm = llm or LLM(cfg.models)
    store = store or VectorStore.from_corpus()
    orch, analyst = Orchestrator(llm, cfg), QuantAnalyst(llm, cfg, m)
    researcher, strategist = Researcher(llm, cfg, store), Strategist(llm, cfg, m)
    critic = RiskCritic(llm, cfg, m)
    constraints = portfolio.get("constraints", {})
    weights = Q.weights_from_holdings(portfolio["holdings"], m)
    state.put("inputs", "weights", weights)

    # ---------------------------------------------------------- 2. plan
    plan = orch.plan(question, list(portfolio["holdings"]))
    state.put("orchestrator", "plan", plan)
    if plan.get("ambiguous"):
        state.escalate(plan.get("ambiguity_reason") or "question is ambiguous", "ambiguity")
        state.save()
        return {"run_id": state.run_id, "status": "needs_review",
                "message": "Paused: " + (plan.get("ambiguity_reason") or "question is ambiguous"),
                "escalations": state.data["escalations"], "usage": llm.usage.summary(),
                "seconds": round(time.time() - t0, 2)}
    shock = plan.get("oil_shock")
    shock = 0.30 if shock is None else float(shock)

    # ---------------------------------------------------------- 3. gather in parallel
    lt = {c: w for c, w in Q.look_through(weights, m).items() if c != Q.CASH and w >= 0.005}
    companies = {c: m.companies[c]["name"] for c in lt}
    with ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(analyst.run, weights, {**plan, "oil_shock": shock}, state)
        fr = ex.submit(researcher.run, companies, state) if cfg.use_retrieval else None
        analysis = fa.result()
        research = fr.result() if fr else {"hedges": {}, "hedge_sources": {}, "evidence": {}, "facts": {},
                                           "blocked": []}
    hedges = research["hedges"]

    scenario = Q.scenario_oil_shock(weights, m, shock, hedges, paths=cfg.search.final_paths, seed=cfg.seed)
    state.put("orchestrator", "scenario", scenario)
    monthly_vol = analysis["risk_metrics"]["annual_vol_pct"] / np.sqrt(12)
    if (scenario["p95_pct"] - scenario["p05_pct"]) / 2 > 1.645 * monthly_vol:
        state.escalate("scenario range is wider than the portfolio's typical monthly move", "low_confidence",
                       {"range": [scenario["p05_pct"], scenario["p95_pct"]]})

    # ---------------------------------------------------------- 4. ToT search (Strategist <-> Critic)
    rec = None
    if plan.get("wants_recommendation", True):
        hedge_summaries = {t: v.get("summary") for t, v in research.get("facts", {}).items()}
        ctx_base = {"constraints": constraints, "hedge_summaries": hedge_summaries}

        def context_for(w: dict) -> dict:
            sc = Q.scenario_oil_shock(w, m, shock, hedges, paths=cfg.search.search_paths, seed=cfg.seed)
            return {**ctx_base, "contributions": sc["contributions_pct"],
                    "sectors": Q.risk_metrics(w, m)["sector_weights_pct"], "root_impact": scenario["expected_impact_pct"]}

        def propose(node: dict, n: int) -> list[dict]:
            return strategist.propose(node, context_for(node["weights"]), n)

        def judge(cands: list[dict]) -> list[float]:
            return critic.judge_rationales(cands, context_for(weights))

        res = beam_search(weights, shock, hedges, constraints, cfg, critic, propose, judge, state)
        chosen = res["chosen"]
        if chosen:
            final = Q.scenario_oil_shock(chosen["weights"], m, shock, hedges, paths=cfg.search.final_paths,
                                         seed=cfg.seed)
            rec = {"actions": [Q.describe_action(a) for a in chosen["actions"]], "score": chosen["score"],
                   "turnover_pct": round(chosen["parts"]["turnover"] * 100, 2),
                   "scenario_after": {k: final[k] for k in ("expected_impact_pct", "p05_pct", "p95_pct")},
                   "var95_after_pct": round(chosen["parts"]["var95"], 2), "node": chosen["id"],
                   "weights_after": dict(chosen["weights"]),
                   "raw_actions": chosen["actions"]}
            for cat, reason in guardrails.plan_escalations(weights, chosen["weights"], chosen["actions"], cfg.limits):
                state.escalate(reason, cat)
        else:
            state.escalate("no plan passed the constraints and scoring; recommending no change", "low_confidence")
        state.put("orchestrator", "search", {"stop_reason": res["stop_reason"], "nodes_scored": res["nodes_scored"],
                                             "seconds": res["seconds"], "recommendation": rec})

    # ---------------------------------------------------------- 5. memo + verification loop
    facts = {
        "portfolio_weights_pct": {k: round(v * 100, 2) for k, v in weights.items()},
        "risk": {k: v for k, v in analysis["risk_metrics"].items() if k != "fund_overlap"},
        "fund_overlap_pct": {k: round(v * 100, 2) for k, v in analysis["risk_metrics"]["fund_overlap"].items()},
        "scenario": {k: scenario[k] for k in ("shock_pct", "horizon_days", "expected_impact_pct", "p05_pct",
                                               "p95_pct", "contributions_pct")},
        "hedges_used_pct": {k: round(v * 100, 1) for k, v in hedges.items()},
        "hedge_sources": research["hedge_sources"],
        "stress_tests": analysis.get("stress_test"),
        "recommendation": ({k: v for k, v in rec.items() if k not in ("weights_after", "raw_actions", "node")}
                           if rec else None),
        "constraints": constraints,
    }
    evidence = research["evidence"]
    feedback, verdict, memo = None, None, ""
    for attempt in range(cfg.limits.max_verify_retries + 1):
        memo = orch.write_memo(question, facts, evidence, feedback)
        verdict = guardrails.verify_memo(memo, facts, evidence)
        state.event("orchestrator", "verify", attempt=attempt, passed=verdict["passed"], problems=verdict["problems"])
        if verdict["passed"]:
            break
        feedback = verdict["problems"]
    if not verdict["passed"]:
        state.escalate("memo failed verification after retries", "low_confidence", verdict["problems"])

    state.put("orchestrator", "memo", memo)
    state.put("orchestrator", "verification", verdict)
    usage = llm.usage.summary()
    out = {"run_id": state.run_id, "status": _status(state), "memo": memo, "facts": facts,
           "recommendation": rec, "verification": verdict, "escalations": state.data["escalations"],
           "usage": usage, "seconds": round(time.time() - t0, 2), "shock": shock,
           "hedges": hedges, "blocked_chunks": research.get("blocked", []),
           "evidence_ids": list(research.get("evidence", {})),
           "analyst_tools_called": [e["tool"] for e in state.data["log"] if e["kind"] == "tool"],
           "analyst_fallbacks": [e["tool"] for e in state.data["log"] if e["kind"] == "fallback_tool"]}
    state.put("orchestrator", "usage", usage)
    path = state.save()
    if path:
        (path.parent / "memo.md").write_text(memo)
    return out
