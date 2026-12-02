"""Tree-of-Thought beam search over recommendation plans (checkpoint 4.1).

The controller is plain code (deterministic control flow). The Strategist
proposes thoughts; the Risk Critic scores them. Exhaustive search over the same
action space is provided for evaluation (beam vs BFS agreement).
"""

from __future__ import annotations

import itertools
import time
from typing import Callable, Protocol

from pra import guardrails
from pra.config import Config
from pra.state import StateStore
from pra.tools import quant as Q


class Proposer(Protocol):
    def __call__(self, node: dict, n: int) -> list[dict]: ...


class Judge(Protocol):
    def __call__(self, cands: list[dict]) -> list[float]: ...


def root_reference(critic, weights: dict, shock: float, hedges: dict) -> dict:
    tmp = {"weights": weights, "scenario_impact": 0.0, "scenario_p05": 0.0, "var95": 1.0, "max_sector": 1.0}
    parts = critic.quant_parts(tmp, weights, shock, hedges)
    return {"weights": weights, "scenario_impact": parts["scenario_impact"], "scenario_p05": parts["scenario_p05"],
            "var95": parts["var95"], "max_sector": parts["max_sector"]}


def beam_search(weights: dict, shock: float, hedges: dict, constraints: dict, cfg: Config, critic,
                propose: Proposer, judge: Judge, state: StateStore | None = None) -> dict:
    sc, lim = cfg.search, cfg.limits
    t0 = time.time()
    state = state or StateStore(persist=False)
    ref = root_reference(critic, weights, shock, hedges)
    root_parts = critic.quant_parts(ref, weights, shock, hedges)
    root = {"parent": None, "depth": 0, "actions": [], "plan_text": "", "weights": weights,
            "parts": root_parts, "rationale": 0.5, "score": critic.combine(root_parts, 0.5)}
    state.save_node(root)
    frontier, scored, stop_reason = [root], 0, "depth limit"
    best_so_far = root["score"]
    for depth in range(1, sc.max_depth + 1):
        children: list[dict] = []
        for parent in frontier:
            if scored >= sc.max_nodes:
                stop_reason = "node budget"
                break
            if time.time() - t0 > sc.time_limit_s:
                stop_reason = "time limit"
                break
            n = min(sc.branching, sc.max_nodes - scored)
            raw = propose(parent, n)
            cands, seen = [], set()
            for r in raw:
                a = r["action"]
                try:
                    w_new = Q.apply_action(parent["weights"], a)
                except ValueError as e:
                    node = {"parent": parent["id"], "depth": depth, "actions": parent["actions"] + [a],
                            "plan_text": "; ".join(filter(None, [parent["plan_text"], Q.describe_action(a)])),
                            "reason": r.get("reason", ""), "score": None}
                    state.save_node(node)
                    state.mark_pruned(node["id"], f"infeasible: {e}")
                    scored += 1
                    continue
                key = tuple(sorted((k, round(v, 4)) for k, v in w_new.items()))
                if key in seen:
                    continue
                seen.add(key)
                actions = parent["actions"] + [a]
                node = {"parent": parent["id"], "depth": depth, "actions": actions,
                        "plan_text": "; ".join(Q.describe_action(x) for x in actions),
                        "reason": r.get("reason", ""), "weights": w_new}
                viol = guardrails.plan_violations(weights, w_new, actions, constraints, lim)
                state.save_node(node)
                scored += 1
                if viol:
                    node["score"] = None
                    state.mark_pruned(node["id"], "constraint: " + "; ".join(viol))
                    continue
                node["parts"] = critic.quant_parts(ref, w_new, shock, hedges)
                cands.append(node)
            if cands:
                rats = judge(cands)
                for node, rat in zip(cands, rats):
                    node["rationale"] = rat
                    node["score"] = critic.combine(node["parts"], rat)
                    if node["score"] < sc.min_score:
                        state.mark_pruned(node["id"], f"score {node['score']:.2f} below {sc.min_score}")
                    elif node["score"] <= parent["score"]:
                        state.mark_pruned(node["id"], "no improvement over parent")
                    else:
                        children.append(node)
        if not children:
            stop_reason = "no surviving branches" if stop_reason == "depth limit" else stop_reason
            break
        children.sort(key=lambda x: -x["score"])
        keep = children[: sc.beam_width]
        if len(children) > sc.beam_width and keep[-1]["score"] - children[sc.beam_width]["score"] <= sc.cutoff_buffer:
            keep.append(children[sc.beam_width])          # uncertainty buffer at the cutoff
        for c in children:
            if c not in keep:
                state.mark_pruned(c["id"], "outside beam")
        frontier = keep
        new_best = keep[0]["score"]
        if best_so_far > 0 and (new_best - best_so_far) / best_so_far < sc.min_gain and depth > 1:
            stop_reason = "improvement below 2%"
            best_so_far = max(best_so_far, new_best)
            break
        best_so_far = max(best_so_far, new_best)
        if stop_reason != "depth limit":
            break

    nodes = state.data["tree"]["nodes"].values()
    alive = [n for n in nodes if n.get("depth", 0) > 0 and not n.get("pruned") and n.get("score") is not None]
    chosen = None
    if alive:
        alive.sort(key=lambda x: -x["score"])
        top = alive[0]
        ties = [n for n in alive if top["score"] - n["score"] <= sc.tie_margin]
        chosen = min(ties, key=lambda n: (n["parts"]["turnover"], len(n["actions"]), -n["score"]))
    best_found = alive[0] if alive else None
    return {"chosen": chosen, "best_found": best_found, "root": root, "nodes_scored": scored, "stop_reason": stop_reason,
            "seconds": round(time.time() - t0, 2)}


# ----------------------------------------------------------------- evaluation helpers

def action_space(weights: dict, m: Q.Market, sizes=(0.05, 0.10)) -> list[dict]:
    """Every action the agent could take from `weights` (used for exhaustive search and the
    deterministic proposer in the search-quality evaluation)."""
    acts = []
    held = [t for t in weights if t != Q.CASH]
    funds = list(m.funds)
    for s in sizes:
        acts += [{"type": "trim", "ticker": t, "size": s} for t in held]
        acts += [{"type": "add", "ticker": f, "size": s} for f in funds]
        acts += [{"type": "swap", "from": t, "to": f, "size": s} for t in held for f in funds if f != t]
        acts.append({"type": "raise_cash", "size": s})
    return acts


def greedy_proposer(critic, ref: dict, shock: float, hedges: dict, m: Q.Market,
                    constraints: dict | None = None) -> Proposer:
    """Deterministic stand-in for the Strategist: the n best one-step moves by quant score.
    Like the Strategist's prompt, it does not propose selling a do-not-sell holding."""
    dns = set((constraints or {}).get("do_not_sell", []))

    def propose(node: dict, n: int) -> list[dict]:
        scored = []
        for a in action_space(node["weights"], m):
            if a.get("ticker") in dns and a["type"] == "trim" or a.get("from") in dns:
                continue
            try:
                w = Q.apply_action(node["weights"], a)
            except ValueError:
                continue
            scored.append((critic.combine(critic.quant_parts(ref, w, shock, hedges), 0.5), a))
        scored.sort(key=lambda x: -x[0])
        return [{"action": a, "reason": "greedy"} for _, a in scored[:n]]
    return propose


def exhaustive_search(weights: dict, shock: float, hedges: dict, constraints: dict, cfg: Config, critic,
                      m: Q.Market, depth: int = 2) -> dict:
    """Score every feasible plan up to `depth` changes (rationale fixed at 0.5)."""
    ref = root_reference(critic, weights, shock, hedges)
    best, n = None, 0
    frontier = [([], weights)]
    for _ in range(depth):
        nxt = []
        for acts, w in frontier:
            for a in action_space(w, m):
                try:
                    w2 = Q.apply_action(w, a)
                except ValueError:
                    continue
                plan = acts + [a]
                if guardrails.plan_violations(weights, w2, plan, constraints, cfg.limits):
                    continue
                n += 1
                s = critic.combine(critic.quant_parts(ref, w2, shock, hedges), 0.5)
                if best is None or s > best[0]:
                    best = (s, plan, w2)
                nxt.append((plan, w2))
        frontier = nxt
    return {"score": best[0] if best else None, "actions": best[1] if best else [], "plans_scored": n}


__all__ = ["beam_search", "exhaustive_search", "greedy_proposer", "action_space", "root_reference"]
_ = itertools  # reserved for future combinatorial helpers
