"""Guardrails and escalation rules (checkpoint 6.1).

Input checks, scope checks, output verification and human-review triggers.
Everything here is deterministic so it can be unit-tested and audited.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from pra.config import Limits
from pra.tools.quant import CASH, Market

PII_PATTERNS = {
    "an account number": r"\b(acct|account)[\s#:no.]*\d{6,}\b|\b\d{10,17}\b",
    "a social security number": r"\b\d{3}-\d{2}-\d{4}\b",
    "a card number": r"\b(?:\d[ -]?){13,16}\b",
}

SCOPE_RULES = [
    # (category, action, pattern)
    ("market_timing", "redirect",
     r"\b(should i (buy|sell)|buy now|sell now|price target|will .* go (up|down)|best time to (buy|sell))\b"),
    ("tax_or_legal", "escalate", r"\b(tax|capital gains|wash sale|legal|lawsuit|estate)\b"),
    ("leverage_or_derivatives", "escalate", r"\b(leverage|margin loan|options?|short sell|shorting|futures)\b"),
    ("real_account", "escalate", r"\b(my (brokerage|real|actual) account|log ?in|password)\b"),
]


@dataclass
class Check:
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    escalations: list[tuple[str, str]] = field(default_factory=list)   # (category, reason)
    redirect: str | None = None


def validate_portfolio(portfolio: dict, m: Market) -> Check:
    c = Check()
    holdings = portfolio.get("holdings")
    if not isinstance(holdings, dict) or not holdings:
        c.ok = False
        c.errors.append("portfolio must contain a non-empty 'holdings' object of {ticker: quantity}")
        return c
    for t, q in holdings.items():
        if not isinstance(q, (int, float)) or q < 0:
            c.ok = False
            c.errors.append(f"quantity for {t} must be a non-negative number")
    unknown = [t for t in holdings if not m.known(t)]
    if unknown:
        c.escalations.append(("ambiguity", f"tickers not found in the data universe: {', '.join(unknown)}"))
    raw = str(portfolio)
    for name, pat in PII_PATTERNS.items():
        if re.search(pat, raw, re.I):
            c.ok = False
            c.errors.append(f"input appears to contain {name}; only synthetic or anonymized "
                            "portfolios are accepted")
    cons = portfolio.get("constraints", {})
    dns, must = set(cons.get("do_not_sell", [])), set(cons.get("must_reduce", []))
    if dns & must:
        c.escalations.append(("ambiguity", f"conflicting constraints: {sorted(dns & must)} are both "
                                           "do-not-sell and must-reduce"))
    return c


def check_scope(question: str) -> Check:
    c = Check()
    for cat, action, pat in SCOPE_RULES:
        if re.search(pat, question, re.I):
            if action == "redirect":
                c.redirect = ("This agent does not give buy/sell timing calls. It can analyze the portfolio's "
                              "risk and how it would behave in a scenario instead.")
            else:
                c.escalations.append(("policy", f"request touches {cat.replace('_', ' ')}"))
    for name, pat in PII_PATTERNS.items():
        if re.search(pat, question, re.I):
            c.ok = False
            c.errors.append(f"question appears to contain {name}")
    return c


def check_data_freshness(m: Market, as_of: str, limits: Limits) -> list[tuple[str, str]]:
    last = m.prices.index[-1]
    lag = len(pd.bdate_range(last, pd.Timestamp(as_of))) - 1
    if lag > limits.stale_price_days:
        return [("data", f"latest prices are from {last.date()}, {lag} business days before {as_of}")]
    return []


# ------------------------------------------------------------------ plans

def plan_violations(before: dict[str, float], after: dict[str, float], actions: list[dict],
                    constraints: dict, limits: Limits) -> list[str]:
    from pra.tools.quant import sells, turnover
    v = []
    for t in constraints.get("do_not_sell", []):
        if t in sells(before, after):
            v.append(f"sells {t}, which is on the do-not-sell list")
    tol = 1e-6  # same tolerance as the quant tools (weights come from rounded quantities)
    if any(w < -tol for w in after.values()):
        v.append("creates a short position")
    max_to = constraints.get("max_turnover", limits.max_turnover)
    if turnover(before, after) > max_to + tol:
        v.append(f"turnover {turnover(before, after):.0%} exceeds the {max_to:.0%} limit")
    max_pos = constraints.get("max_position")
    if max_pos is not None:
        for t, w in after.items():
            if t != CASH and w > max_pos + tol:
                v.append(f"{t} would be {w:.0%} of the portfolio, above the {max_pos:.0%} position limit")
    return v


def plan_escalations(before: dict[str, float], after: dict[str, float], actions: list[dict],
                     limits: Limits) -> list[tuple[str, str]]:
    from pra.tools.quant import turnover
    out = []
    to = turnover(before, after)
    if to > limits.escalate_turnover + 1e-9:
        out.append(("impact", f"recommended turnover {to:.0%} is above {limits.escalate_turnover:.0%}"))
    big = [a for a in actions if float(a["size"]) > limits.escalate_single_change + 1e-9]
    if big:
        out.append(("impact", f"{len(big)} change(s) larger than {limits.escalate_single_change:.0%} of the portfolio"))
    return out


# ------------------------------------------------------------------ output verification

NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?=\s*%)")
CITE = re.compile(r"\[([A-Z]+-[A-Z0-9-]+#s\d+(?:p\d+)?)\]")


def _flatten_numbers(obj, out: set[float]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _flatten_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _flatten_numbers(v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out.add(round(float(obj), 2))
        out.add(round(abs(float(obj)), 2))


def verify_memo(memo: str, facts: dict, evidence: dict[str, dict]) -> dict:
    """Check every percentage in the memo against tool output and every citation against
    retrieved evidence. Returns counts plus the list of problems."""
    allowed: set[float] = set()
    _flatten_numbers(facts, allowed)
    problems, n_nums, n_ok = [], 0, 0
    for mt in NUM.finditer(memo):
        n_nums += 1
        val = round(float(mt.group()), 2)
        if any(abs(val - a) <= 0.011 for a in allowed):
            n_ok += 1
        else:
            problems.append(f"number {mt.group()}% is not in the tool output")
    cites = CITE.findall(memo)
    bad_cites = [c for c in cites if c not in evidence]
    problems += [f"citation [{c}] is not a retrieved passage for this run" for c in bad_cites]
    # every hedge adjustment the analysis used must be cited by a passage from the same company
    for company, src in facts.get("hedge_sources", {}).items():
        if src not in cites:
            problems.append(f"hedge adjustment for {company} is used but its source [{src}] is not cited")
        elif evidence.get(src, {}).get("ticker") != company:
            problems.append(f"hedge source [{src}] belongs to a different company than {company}")
    if re.search(r"no (exposure|risk) to oil|no changes are needed", memo, re.I) and \
            abs(facts.get("scenario", {}).get("expected_impact_pct", 0)) > 0.5:
        problems.append("memo claims no oil exposure, contradicting the scenario analysis")
    return {"numbers_total": n_nums, "numbers_matched": n_ok, "citations_total": len(cites),
            "citations_valid": len(cites) - len(bad_cites), "problems": problems, "passed": not problems}
