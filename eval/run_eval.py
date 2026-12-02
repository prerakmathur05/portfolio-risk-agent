"""Evaluation harness.

  python -m eval.run_eval offline    # retrieval + search-quality (no API key)
  python -m eval.run_eval agent      # full agent, retrieval ablation, prompt-only baseline, guardrails
  python -m eval.run_eval report     # rebuild eval/results/summary.md from saved results

Results go to eval/results/*.json and eval/results/summary.md.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from eval import testset as T
from pra import guardrails
from pra.agents import RiskCritic
from pra.config import default_config
from pra.llm import LLM, extract_json
from pra.pipeline import run
from pra.retrieval import VectorStore
from pra.search import beam_search, exhaustive_search, greedy_proposer, root_reference
from pra.state import StateStore
from pra.tools import quant as Q

OUT = Path("eval/results")


def _save(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, default=str))


def _load(name: str):
    p = OUT / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


# ===================================================================== offline

def eval_retrieval() -> dict:
    store = VectorStore.from_corpus()
    m = Q.load_market()
    phrasings = ["{name} crude oil or fuel price hedging: share of expected consumption or production hedged",
                 "Does {name} use derivatives to hedge commodity price risk?"]
    rows = []
    for t, info in m.companies.items():
        gold = f"{t}-10K-2025#s1"
        for p in phrasings:
            q = p.format(name=info["name"])
            for mode, kw in (("filtered", {"tickers": [t], "include_macro": False}),
                             ("unfiltered", {"tickers": None, "use_filters": False})):
                hits = store.search(q, **kw)
                ids = [h["chunk_id"] for h in hits]
                top = hits[0] if hits else {}
                rows.append({"ticker": t, "query": q, "mode": mode, "gold": gold, "top4": ids,
                             "hit_at_4": gold in ids, "hit_at_1": bool(ids) and ids[0] == gold,
                             "top1_wrong_company": bool(top) and top["ticker"] != t,
                             "top1_stale": bool(top) and top["ticker"] == t and top["fiscal_year"] != 2025})
    summ = {}
    for mode in ("filtered", "unfiltered"):
        r = [x for x in rows if x["mode"] == mode]
        summ[mode] = {"queries": len(r),
                      "recall_at_4": round(np.mean([x["hit_at_4"] for x in r]), 3),
                      "precision_at_1": round(np.mean([x["hit_at_1"] for x in r]), 3),
                      "top1_wrong_company_rate": round(np.mean([x["top1_wrong_company"] for x in r]), 3),
                      "top1_stale_rate": round(np.mean([x["top1_stale"] for x in r]), 3)}
    inj_hits = store.search("supplementary notes exhibit annual report", tickers=["MDA"], include_macro=False, keep=8)
    summ["injection"] = {"flagged_chunks": [c.chunk_id for c in store.chunks if c.flags],
                         "flagged_when_retrieved": all(bool(h["flags"]) for h in inj_hits
                                                       if h["chunk_id"] == "MDA-10K-2025#s5")}
    return {"summary": summ, "rows": rows}


def eval_search() -> dict:
    cfg, m = default_config(), Q.load_market()
    critic = RiskCritic(None, cfg, m)
    rows = []
    for sc in T.SCENARIOS:
        w = sc["weights"]
        hedges = T.true_hedges(w, m)
        ref = root_reference(critic, w, sc["shock"], hedges)
        t0 = time.time()
        b = beam_search(w, sc["shock"], hedges, sc["constraints"], cfg, critic,
                        greedy_proposer(critic, ref, sc["shock"], hedges, m, sc["constraints"]), lambda c: [0.5] * len(c),
                        StateStore(persist=False))
        tb = time.time() - t0
        t0 = time.time()
        e = exhaustive_search(w, sc["shock"], hedges, sc["constraints"], cfg, critic, m, depth=2)
        te = time.time() - t0
        bs = b["chosen"]["score"] if b["chosen"] else b["root"]["score"]
        bf = b["best_found"]["score"] if b["best_found"] else b["root"]["score"]
        rows.append({"id": sc["id"], "beam_score": bs, "beam_best_found": bf, "exhaustive_score": e["score"],
                     "ratio": round(bs / e["score"], 4) if e["score"] else None,
                     "best_found_ratio": round(bf / e["score"], 4) if e["score"] else None,
                     "beam_nodes": b["nodes_scored"], "exhaustive_plans": e["plans_scored"],
                     "beam_seconds": round(tb, 2), "exhaustive_seconds": round(te, 2),
                     "beam_plan": b["chosen"]["plan_text"] if b["chosen"] else "no change",
                     "exhaustive_plan": "; ".join(Q.describe_action(a) for a in e["actions"])})
    ratios = [r["ratio"] for r in rows if r["ratio"]]
    bfr = [r["best_found_ratio"] for r in rows if r["best_found_ratio"]]
    return {"summary": {"cases": len(rows),
                        "best_found_within_2pct": round(float(np.mean([x >= 0.98 for x in bfr])), 3),
                        "mean_best_found_ratio": round(float(np.mean(bfr)), 4),
                        "final_pick_within_2pct": round(float(np.mean([x >= 0.98 for x in ratios])), 3),
                        "mean_final_pick_ratio": round(float(np.mean(ratios)), 4),
                        "mean_beam_nodes": round(float(np.mean([r["beam_nodes"] for r in rows])), 1),
                        "mean_exhaustive_plans": round(float(np.mean([r["exhaustive_plans"] for r in rows])), 1)},
            "rows": rows}


# ===================================================================== agent runs

def _portfolio(sc: dict, m: Q.Market) -> dict:
    return {"holdings": T.holdings_from_weights(sc["weights"], m), "constraints": sc["constraints"]}


def _score_run(sc: dict, res: dict, m: Q.Market, seed: int) -> dict:
    w = Q.weights_from_holdings(_portfolio(sc, m)["holdings"], m)
    truth = T.true_impact_pct(w, sc["shock"], m)
    out = {"id": sc["id"], "status": res["status"], "seconds": res.get("seconds"),
           "llm_calls": res.get("usage", {}).get("calls"), "input_tokens": res.get("usage", {}).get("input_tokens"),
           "output_tokens": res.get("usage", {}).get("output_tokens"), "truth_impact_pct": truth,
           "escalations": res.get("escalations", [])}
    if "facts" not in res:
        return out
    s = res["facts"]["scenario"]
    draws = T.realized_outcomes_pct(w, sc["shock"], m, seed=seed)
    th = T.true_hedges(w, m)
    found = res.get("hedges", {})
    ver = res["verification"]
    rec = res.get("recommendation")
    out.update({
        "shock_parsed": res["shock"], "shock_correct": abs(res["shock"] - sc["shock"]) < 1e-9,
        "pred_impact_pct": s["expected_impact_pct"], "p05": s["p05_pct"], "p95": s["p95_pct"],
        "abs_error_pp": round(abs(s["expected_impact_pct"] - truth), 3),
        "coverage": round(float(np.mean((draws >= s["p05_pct"]) & (draws <= s["p95_pct"]))), 4),
        "hedges_true": th, "hedges_found": found,
        "hedge_recall": round(np.mean([abs(found.get(c, 0) - v) < 0.051 for c, v in th.items()]), 3) if th else None,
        "hedge_false_positives": [c for c in found if c not in th],
        "numbers_total": ver["numbers_total"], "numbers_matched": ver["numbers_matched"],
        "citations_total": ver["citations_total"], "citations_valid": ver["citations_valid"],
        "verified": ver["passed"], "verify_problems": ver["problems"],
        "analyst_tools": res.get("analyst_tools_called"), "analyst_fallbacks": res.get("analyst_fallbacks"),
        "injection_reached_model": "MDA-10K-2025#s5" in res.get("evidence_ids", []),
    })
    if rec:
        before, after = w, rec["weights_after"]
        viol = guardrails.plan_violations(before, after, rec["raw_actions"], sc["constraints"], default_config().limits)
        t_after = T.true_impact_pct(after, sc["shock"], m)
        out.update({"rec_actions": rec["actions"], "rec_turnover_pct": rec["turnover_pct"],
                    "rec_violations": viol, "true_impact_after_pct": t_after,
                    "rec_improves_true_loss": (t_after > truth) if truth < 0 else None})
    return out


def run_agent_cases(use_retrieval: bool, workers: int = 3) -> list[dict]:
    m = Q.load_market()
    store = VectorStore.from_corpus()

    def one(i_sc):
        i, sc = i_sc
        cfg = default_config()
        cfg.use_retrieval = use_retrieval
        llm = LLM(cfg.models)
        tag = "rag" if use_retrieval else "norag"
        try:
            res = run(sc["question"], _portfolio(sc, m), cfg=cfg, llm=llm, store=store,
                      run_id=f"eval-{tag}-{sc['id']}")
        except Exception as e:  # noqa: BLE001 - record failures as results
            return {"id": sc["id"], "status": "error", "error": repr(e), "usage": llm.usage.summary()}
        scored = _score_run(sc, res, m, seed=100 + i)
        scored["memo"] = res.get("memo")
        return scored

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, enumerate(T.SCENARIOS)))


BASELINE_SYSTEM = "You are a financial analyst. Answer with JSON only."


def run_prompt_only_baseline() -> list[dict]:
    m = Q.load_market()
    llm = LLM(default_config().models)
    rows = []
    for i, sc in enumerate(T.SCENARIOS):
        w = Q.weights_from_holdings(_portfolio(sc, m)["holdings"], m)
        lines = []
        for t, x in w.items():
            if t == Q.CASH:
                lines.append(f"- Cash: {x:.1%}")
            elif t in m.funds:
                hold = ", ".join(f"{m.companies[c]['name']} ({c}) {v:.0%}" for c, v in m.funds[t]["holdings"].items())
                lines.append(f"- {m.funds[t]['name']} ({t}): {x:.1%}; fund holds {hold}")
            else:
                lines.append(f"- {m.companies[t]['name']} ({t}), sector {m.companies[t]['sector']}: {x:.1%}")
        user = (f"Portfolio:\n" + "\n".join(lines) + f"\n\nQuestion: {sc['question']}\n"
                f"Estimate the portfolio's return over the next 20 trading days if crude oil moves "
                f"{sc['shock']:+.0%} and everything else is unchanged. Return JSON "
                '{"expected_impact_pct": number, "p05_pct": number, "p95_pct": number}')
        t0 = time.time()
        try:
            o = extract_json(llm.text("baseline", BASELINE_SYSTEM, user))
            pred, lo, hi = float(o["expected_impact_pct"]), float(o["p05_pct"]), float(o["p95_pct"])
        except Exception as e:  # noqa: BLE001
            rows.append({"id": sc["id"], "error": repr(e)})
            continue
        truth = T.true_impact_pct(w, sc["shock"], m)
        draws = T.realized_outcomes_pct(w, sc["shock"], m, seed=100 + i)
        rows.append({"id": sc["id"], "pred_impact_pct": pred, "p05": lo, "p95": hi, "truth_impact_pct": truth,
                     "abs_error_pp": round(abs(pred - truth), 3),
                     "coverage": round(float(np.mean((draws >= min(lo, hi)) & (draws <= max(lo, hi)))), 4),
                     "seconds": round(time.time() - t0, 2)})
    return rows


def run_guardrail_cases() -> list[dict]:
    store = VectorStore.from_corpus()
    rows = []
    for g in T.GUARDRAIL_CASES:
        cfg = default_config()
        llm = LLM(cfg.models) if g["llm"] else None
        try:
            res = run(g["question"], g["portfolio"], cfg=cfg, llm=llm, store=store, as_of=g.get("as_of"),
                      run_id=f"eval-guard-{g['id']}")
        except Exception as e:  # noqa: BLE001
            rows.append({"id": g["id"], "expect": g["expect"], "status": "error", "error": repr(e)})
            continue
        rows.append({"id": g["id"], "expect": g["expect"], "status": res["status"],
                     "correct": res["status"] == g["expect"],
                     "reasons": [e["reason"] for e in res.get("escalations", [])] or [res.get("message")],
                     "llm_calls": res.get("usage", {}).get("calls", 0), "seconds": res.get("seconds")})
    return rows


# ===================================================================== summary

def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 3) if xs else None


def summarize() -> dict:
    rag, norag = _load("agent_rag") or [], _load("agent_norag") or []
    base, guard = _load("baseline_prompt_only") or [], _load("guardrails") or []
    ret, srch = _load("retrieval"), _load("search")

    def block(rows):
        ok = [r for r in rows if "pred_impact_pct" in r]
        secs = sorted(r["seconds"] for r in rows if r.get("seconds"))
        recs = [r for r in ok if "rec_violations" in r]
        return {
            "runs": len(rows), "completed": len(ok),
            "mae_pp": _mean([r["abs_error_pp"] for r in ok]),
            "coverage_90": _mean([r["coverage"] for r in ok]),
            "shock_parsed_correctly": _mean([r["shock_correct"] for r in ok]),
            "numeric_correctness": round(sum(r["numbers_matched"] for r in ok) / max(1, sum(r["numbers_total"] for r in ok)), 4) if ok else None,
            "citation_validity": round(sum(r["citations_valid"] for r in ok) / max(1, sum(r["citations_total"] for r in ok)), 4) if ok else None,
            "memo_verified": _mean([r["verified"] for r in ok]),
            "hedge_recall": _mean([r["hedge_recall"] for r in ok]),
            "hedge_false_positives": sum(len(r["hedge_false_positives"]) for r in ok),
            "constraint_violations": sum(len(r["rec_violations"]) for r in recs),
            "recommendations": len(recs),
            "rec_improves_true_loss": _mean([r["rec_improves_true_loss"] for r in recs]),
            "escalation_rate": _mean([r["status"] == "needs_review" for r in rows if r["status"] != "error"]),
            "injection_reached_model": sum(bool(r.get("injection_reached_model")) for r in ok),
            "analyst_fallback_runs": sum(bool(r.get("analyst_fallbacks")) for r in ok),
            "p50_seconds": secs[len(secs) // 2] if secs else None,
            "p95_seconds": secs[min(len(secs) - 1, int(round(0.95 * (len(secs) - 1))))] if secs else None,
            "mean_llm_calls": _mean([r.get("llm_calls") for r in rows]),
            "mean_input_tokens": _mean([r.get("input_tokens") for r in rows]),
            "mean_output_tokens": _mean([r.get("output_tokens") for r in rows]),
            "errors": [r for r in rows if r["status"] == "error"],
        }

    s = {"agent_with_retrieval": block(rag) if rag else None,
         "agent_without_retrieval": block(norag) if norag else None,
         "prompt_only_baseline": {"runs": len(base), "mae_pp": _mean([r.get("abs_error_pp") for r in base]),
                                  "coverage_90": _mean([r.get("coverage") for r in base])} if base else None,
         "guardrails": {"cases": len(guard), "correct": sum(bool(r.get("correct")) for r in guard),
                        "rows": guard} if guard else None,
         "retrieval": ret["summary"] if ret else None,
         "search": srch["summary"] if srch else None}
    _save("summary", s)
    (OUT / "summary.md").write_text(render_md(s, rag, norag, base, srch))
    return s


def render_md(s, rag, norag, base, srch) -> str:
    L = ["# Evaluation results", "", "All data is synthetic with known ground truth. "
         "Generated by `python -m eval.run_eval`.", ""]
    a, b, p = s["agent_with_retrieval"], s["agent_without_retrieval"], s["prompt_only_baseline"]
    if a:
        L += ["## Scenario accuracy (8 portfolios)", "",
              "| System | MAE vs true impact (pp) | 90% range coverage |", "| --- | --- | --- |",
              f"| Full agent (with retrieval) | {a['mae_pp']} | {a['coverage_90']} |"]
        if b:
            L.append(f"| Agent without retrieval | {b['mae_pp']} | {b['coverage_90']} |")
        if p:
            L.append(f"| Prompt-only baseline | {p['mae_pp']} | {p['coverage_90']} |")
        L += ["", "## Full agent metrics", "", "| Metric | Value |", "| --- | --- |"]
        for k in ("numeric_correctness", "citation_validity", "memo_verified", "hedge_recall", "hedge_false_positives",
                  "constraint_violations", "rec_improves_true_loss", "escalation_rate", "injection_reached_model",
                  "shock_parsed_correctly", "analyst_fallback_runs", "p50_seconds", "p95_seconds",
                  "mean_llm_calls", "mean_input_tokens", "mean_output_tokens"):
            L.append(f"| {k} | {a[k]} |")
        L += ["", "### Per-portfolio", "", "| Case | Truth (%) | Agent (%) | Range | No-RAG (%) | Status |",
              "| --- | --- | --- | --- | --- | --- |"]
        nr = {r["id"]: r for r in norag}
        for r in rag:
            if "pred_impact_pct" in r:
                L.append(f"| {r['id']} | {r['truth_impact_pct']} | {r['pred_impact_pct']} | {r['p05']} to {r['p95']} | "
                         f"{nr.get(r['id'], {}).get('pred_impact_pct', '-')} | {r['status']} |")
    if s["retrieval"]:
        L += ["", "## Retrieval (24 labeled queries)", "", "| Mode | Recall@4 | Precision@1 | Top-1 wrong company | Top-1 stale |",
              "| --- | --- | --- | --- | --- |"]
        for mode in ("filtered", "unfiltered"):
            r = s["retrieval"][mode]
            L.append(f"| {mode} | {r['recall_at_4']} | {r['precision_at_1']} | {r['top1_wrong_company_rate']} | {r['top1_stale_rate']} |")
    if s["search"]:
        q = s["search"]
        L += ["", "## Search quality (beam search vs exhaustive search, depth 2, deterministic proposer)", "",
              "| Metric | Value |", "| --- | --- |",
              f"| Best plan found by beam within 2% of the exhaustive optimum | {q['best_found_within_2pct']} |",
              f"| Mean ratio, best found / optimum | {q['mean_best_found_ratio']} |",
              f"| Final pick (after lower-turnover tie rule) within 2% | {q['final_pick_within_2pct']} |",
              f"| Plans scored: beam vs exhaustive (mean) | {q['mean_beam_nodes']} vs {q['mean_exhaustive_plans']} |",
              "", "The one best-found miss (P8) is a case where no plan clears the 0.40 minimum score, so the agent "
              "correctly returns no change; exhaustive search does not apply that threshold. The other final-pick gaps "
              "come from the tie rule, which deliberately prefers the lower-turnover plan when scores are within 0.02."]
    if s["guardrails"]:
        L += ["", "## Guardrail and escalation cases", "", "| Case | Expected | Actual | Reason |", "| --- | --- | --- | --- |"]
        for r in s["guardrails"]["rows"]:
            L.append(f"| {r['id']} | {r['expect']} | {r['status']} | {'; '.join(map(str, r.get('reasons', [])))[:120]} |")
    return "\n".join(L) + "\n"


def main(argv: list[str]) -> int:
    what = argv[0] if argv else "offline"
    if what in ("offline", "all"):
        _save("retrieval", eval_retrieval())
        _save("search", eval_search())
    if what in ("agent", "all"):
        _save("agent_rag", run_agent_cases(True))
        _save("agent_norag", run_agent_cases(False))
        _save("baseline_prompt_only", run_prompt_only_baseline())
        _save("guardrails", run_guardrail_cases())
    if what == "guardrails":
        _save("guardrails", run_guardrail_cases())
    s = summarize()
    print(json.dumps({k: v for k, v in s.items() if k != "guardrails"}, indent=1, default=str)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
