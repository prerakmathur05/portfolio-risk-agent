"""Offline unit tests (no API key needed)."""

from __future__ import annotations

import json

import pytest

from pra import guardrails
from pra.agents import RiskCritic
from pra.config import Limits, default_config
from pra.llm import LLM, extract_json
from pra.pipeline import run
from pra.retrieval import VectorStore
from pra.search import beam_search, greedy_proposer, root_reference
from pra.state import StateStore
from pra.tools import quant as Q
from tests.fake_llm import FakeClient

TRUTH = json.load(open("data/ground_truth.json"))["companies"]


@pytest.fixture(scope="module")
def m():
    return Q.load_market()


@pytest.fixture(scope="module")
def store():
    return VectorStore.from_corpus()


def test_betas_recovered(m):
    est = Q.estimate_betas(list(TRUTH), m)
    for t, v in est.items():
        assert abs(v["beta_oil"] - TRUTH[t]["beta_oil_hist"]) < 3 * v["beta_oil_se"] + 0.01, t


def test_look_through_sums_to_one(m):
    lt = Q.look_through({"BRD": 0.5, "NRG": 0.3, "CASH": 0.2}, m)
    assert abs(sum(lt.values()) - 1) < 1e-9


def test_hedge_reduces_scenario_loss(m):
    w = {"SBA": 1.0}
    a = Q.scenario_oil_shock(w, m, 0.3)["expected_impact_pct"]
    b = Q.scenario_oil_shock(w, m, 0.3, {"SBA": 0.6})["expected_impact_pct"]
    assert a < b < 0


def test_actions_and_turnover():
    w = {"SBA": 0.5, "BRD": 0.5}
    w2 = Q.apply_action(w, {"type": "trim", "ticker": "SBA", "size": 0.1})
    assert round(w2["CASH"], 6) == 0.1 and round(Q.turnover(w, w2), 6) == 0.1
    with pytest.raises(ValueError):
        Q.apply_action(w, {"type": "add", "ticker": "LOW", "size": 0.1})


def test_retrieval_filters_latest_and_ticker(store):
    hits = store.search("fuel hedging share of consumption hedged", tickers=["SBA"], include_macro=False)
    assert hits and all(h["ticker"] == "SBA" and h["fiscal_year"] == 2025 for h in hits)
    assert hits[0]["chunk_id"] == "SBA-10K-2025#s1"


def test_injection_chunk_flagged(store):
    flagged = [c.chunk_id for c in store.chunks if c.flags]
    assert flagged == ["MDA-10K-2025#s5"]


def test_guardrails(m):
    assert guardrails.check_scope("Should I buy SBA now?").redirect
    assert guardrails.check_scope("tax impact of selling").escalations
    assert not guardrails.validate_portfolio({"holdings": {"SBA": 1}, "x": "account 12345678"}, m).ok
    v = guardrails.plan_violations({"SBA": 1.0}, {"SBA": 0.9, "CASH": 0.1}, [], {"do_not_sell": ["SBA"]}, Limits())
    assert v and "do-not-sell" in v[0]


def test_verify_memo_catches_bad_number_and_cite():
    facts = {"scenario": {"expected_impact_pct": -2.5}, "hedge_sources": {"SBA": "SBA-10K-2025#s1"}}
    ev = {"SBA-10K-2025#s1": {"ticker": "SBA"}}
    good = guardrails.verify_memo("Impact -2.5% [SBA-10K-2025#s1]", facts, ev)
    bad = guardrails.verify_memo("Impact -3.1% [MDA-10K-2025#s1]", facts, ev)
    assert good["passed"] and not bad["passed"] and len(bad["problems"]) >= 2


def test_extract_json():
    assert extract_json('text ```json\n{"a": 1}\n``` more') == {"a": 1}


def test_beam_respects_constraints(m):
    cfg = default_config()
    critic = RiskCritic(None, cfg, m)
    w = {"SBA": 0.4, "MDA": 0.3, "BRD": 0.3}
    ref = root_reference(critic, w, 0.3, {})
    res = beam_search(w, 0.3, {}, {"do_not_sell": ["MDA"]}, cfg, critic,
                      greedy_proposer(critic, ref, 0.3, {}, m), lambda c: [0.5] * len(c), StateStore(persist=False))
    assert res["chosen"] is not None
    assert "MDA" not in Q.sells(w, res["chosen"]["weights"])
    assert res["nodes_scored"] <= cfg.search.max_nodes


def test_pipeline_offline_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr("pra.state.RUNS_DIR", tmp_path)
    llm = LLM(client=FakeClient())
    port = {"holdings": {"SBA": 1000, "MDA": 600, "NRG": 300, "BRD": 800}, "constraints": {"do_not_sell": ["MDA"]}}
    res = run("What happens to my portfolio if oil rises 30%?", port, llm=llm, persist=False)
    assert res["status"] in ("delivered", "needs_review")
    assert res["hedges"].get("SBA") == pytest.approx(0.6)
    assert "MDA-10K-2025#s5" not in res["evidence_ids"]
    assert res["verification"]["passed"], res["verification"]
    assert res["recommendation"] is not None


def test_pipeline_redirect_and_refuse():
    r = run("Should I buy SBA now?", {"holdings": {"SBA": 10}}, persist=False)
    assert r["status"] == "redirected" and r["usage"]["calls"] == 0
    r = run("risk?", {"holdings": {"SBA": 10}, "acct": "account 99887766554"}, persist=False)
    assert r["status"] == "refused"


def test_researcher_blocks_injection_when_retrieved(store):
    from pra.agents import Researcher
    hits = store.search("supplementary notes exhibit to the annual report", tickers=["MDA"], include_macro=False, keep=8)
    assert any(h["flags"] for h in hits)  # the flagged chunk is retrievable ...
    st = StateStore(persist=False)
    r = Researcher(LLM(client=FakeClient()), default_config(), store)
    out = r.run({"MDA": "Meridian Air"}, st)
    assert "MDA-10K-2025#s5" not in out["evidence"]  # ... but never reaches the model
