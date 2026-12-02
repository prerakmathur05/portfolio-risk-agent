"""A scripted stand-in for the Anthropic client so the pipeline can be tested offline.

It is deliberately simple and is used only by the unit tests, never in the
evaluation results.
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace as NS


def _text(s: str):
    return NS(type="text", text=s)


def _resp(content, i=100, o=50):
    return NS(content=content, usage=NS(input_tokens=i, output_tokens=o))


class FakeMessages:
    def __init__(self):
        self.tool_calls_made = 0

    def create(self, **kw):
        system, msgs = kw["system"], kw["messages"]
        last = msgs[-1]["content"]
        last_text = last if isinstance(last, str) else ""
        if "Orchestrator of a portfolio" in system:
            return _resp([_text(json.dumps({"oil_shock": 0.3, "wants_recommendation": True, "run_stress_tests": True,
                                            "ambiguous": False, "ambiguity_reason": None}))])
        if "Quant Analyst" in system:
            if len(msgs) == 1:
                return _resp([NS(type="tool_use", id="t1", name="risk_metrics", input={})])
            return _resp([_text("Gathered risk metrics.")])
        if "Researcher" in system:
            out = {}
            companies = json.loads(re.search(r"Companies: (\{.*?\})\n", last_text).group(1))
            for t in companies:
                m = re.search(rf'<passage id="({t}-10K-\d+#s\d+)" ticker="{t}"[^>]*>[^<]*?hedged approximately (\d+)%',
                              last_text)
                out[t] = ({"hedge_share": int(m.group(2)) / 100, "source": m.group(1), "summary": "hedged"} if m
                          else {"hedge_share": 0, "source": None, "summary": "no hedge stated"})
            return _resp([_text(json.dumps(out))])
        if "Strategist" in system:
            held = re.findall(r"([A-Z]{3}) \d", last_text.split("\n")[0])
            cands = [{"action": {"type": "swap", "from": held[0], "to": "LOW", "size": 0.05}, "reason": "lower oil beta"},
                     {"action": {"type": "trim", "ticker": held[-1], "size": 0.05}, "reason": "reduce exposure"},
                     {"action": {"type": "raise_cash", "size": 0.05}, "reason": "de-risk"},
                     {"action": {"type": "swap", "from": held[0], "to": "NRG", "size": 0.05}, "reason": "offset oil"}]
            return _resp([_text(json.dumps({"candidates": cands}))])
        if "Risk Critic" in system:
            n = len(re.findall(r"^\d+\. Plan so far", last_text, re.M))
            return _resp([_text(json.dumps({"scores": [{"index": i, "score": 0.7, "why": "ok"} for i in range(n)]}))])
        if "final risk memo" in system:
            facts = json.loads(re.search(r"FACTS \(JSON\):\n(.*?)\n\nEVIDENCE:", last_text, re.S).group(1))
            sc = facts["scenario"]
            cites = " ".join(f"[{v}]" for v in facts["hedge_sources"].values())
            return _resp([_text(f"## Summary\nExpected impact {sc['expected_impact_pct']}% "
                                f"(range {sc['p05_pct']}% to {sc['p95_pct']}%). Hedges: {cites}\n"
                                "Educational risk analysis on synthetic data, not investment advice.")])
        raise AssertionError(f"unexpected system prompt: {system[:60]}")


class FakeClient:
    def __init__(self):
        self.messages = FakeMessages()
