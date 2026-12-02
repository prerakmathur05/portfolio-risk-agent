"""Quantitative tools used by the Quant Analyst and the Risk Critic.

All numbers the agent reports come from these functions (guardrail: numbers
come from tools, never from the language model).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from pra.config import DATA_DIR

CASH = "CASH"


@dataclass(frozen=True)
class Market:
    prices: pd.DataFrame
    factors: pd.DataFrame
    universe: dict

    @property
    def returns(self) -> pd.DataFrame:
        return self.prices.pct_change().dropna()

    @property
    def factor_returns(self) -> pd.DataFrame:
        return self.factors.pct_change().dropna()

    @property
    def funds(self) -> dict:
        return self.universe["funds"]

    @property
    def companies(self) -> dict:
        return self.universe["companies"]

    def known(self, ticker: str) -> bool:
        return ticker == CASH or ticker in self.prices.columns


@lru_cache(maxsize=4)
def load_market(data_dir: str | None = None) -> Market:
    d = Path(data_dir) if data_dir else DATA_DIR
    prices = pd.read_csv(d / "prices.csv", index_col="date", parse_dates=True)
    factors = pd.read_csv(d / "factors.csv", index_col="date", parse_dates=True)
    universe = json.loads((d / "universe.json").read_text())
    return Market(prices, factors, universe)


# ---------------------------------------------------------------- weights

def weights_from_holdings(holdings: dict[str, float], m: Market) -> dict[str, float]:
    """Holdings are {ticker: quantity}; CASH is given in currency units."""
    last = m.prices.iloc[-1]
    values = {t: (q if t == CASH else q * float(last[t])) for t, q in holdings.items()}
    total = sum(values.values())
    return {t: v / total for t, v in values.items()}


def look_through(weights: dict[str, float], m: Market) -> dict[str, float]:
    """Expand fund positions into company exposures."""
    out: dict[str, float] = {}
    for t, w in weights.items():
        if t in m.funds:
            for c, cw in m.funds[t]["holdings"].items():
                out[c] = out.get(c, 0.0) + w * cw
        else:
            out[t] = out.get(t, 0.0) + w
    return out


def sector_weights(weights: dict[str, float], m: Market) -> dict[str, float]:
    sec: dict[str, float] = {}
    for c, w in look_through(weights, m).items():
        s = "Cash" if c == CASH else m.companies[c]["sector"]
        sec[s] = sec.get(s, 0.0) + w
    return dict(sorted(sec.items(), key=lambda kv: -kv[1]))


def fund_overlap(weights: dict[str, float], m: Market) -> dict[str, float]:
    """Companies held through more than one position, with total exposure."""
    paths: dict[str, list[str]] = {}
    for t, w in weights.items():
        names = m.funds[t]["holdings"] if t in m.funds else {t: 1.0}
        for c in names:
            if c != CASH:
                paths.setdefault(c, []).append(t)
    lt = look_through(weights, m)
    return {c: round(lt[c], 4) for c, p in paths.items() if len(p) > 1}


# ---------------------------------------------------------------- risk

def portfolio_returns(weights: dict[str, float], m: Market) -> pd.Series:
    r = m.returns
    s = pd.Series(0.0, index=r.index)
    for t, w in weights.items():
        if t != CASH:
            s = s + w * r[t]
    return s


def risk_metrics(weights: dict[str, float], m: Market) -> dict:
    pr = portfolio_returns(weights, m)
    secs = sector_weights(weights, m)
    non_cash = {k: v for k, v in secs.items() if k != "Cash"}
    top_sector = max(non_cash, key=non_cash.get) if non_cash else "Cash"
    return {
        "annual_vol_pct": round(float(pr.std() * np.sqrt(252) * 100), 2),
        "var95_1d_pct": round(float(-np.percentile(pr, 5) * 100), 2),
        "max_drawdown_pct": round(float(((1 + pr).cumprod() / (1 + pr).cumprod().cummax() - 1).min() * -100), 2),
        "largest_sector": top_sector,
        "largest_sector_weight_pct": round(non_cash.get(top_sector, 0.0) * 100, 2),
        "sector_weights_pct": {k: round(v * 100, 2) for k, v in secs.items()},
        "fund_overlap": fund_overlap(weights, m),
    }


def estimate_betas(tickers: list[str], m: Market, years: float = 5.0) -> dict[str, dict]:
    """OLS of daily returns on market and oil factor returns (company level)."""
    r = m.returns
    f = m.factor_returns
    start = r.index[-1] - pd.Timedelta(days=int(365 * years))
    r, f = r[r.index >= start], f[f.index >= start]
    X = np.column_stack([np.ones(len(f)), f["MKT_SYN"].values, f["OIL_SYN"].values])
    XtX_inv = np.linalg.inv(X.T @ X)
    out = {}
    for t in tickers:
        if t == CASH:
            out[t] = {"beta_mkt": 0.0, "beta_oil": 0.0, "beta_oil_se": 0.0, "resid_vol": 0.0, "r2": 0.0}
            continue
        y = r[t].values
        b = XtX_inv @ X.T @ y
        resid = y - X @ b
        s2 = resid @ resid / (len(y) - 3)
        se = np.sqrt(np.diag(XtX_inv) * s2)
        out[t] = {
            "beta_mkt": round(float(b[1]), 4),
            "beta_oil": round(float(b[2]), 4),
            "beta_oil_se": round(float(se[2]), 4),
            "resid_vol": round(float(np.sqrt(s2)), 5),
            "r2": round(float(1 - resid.var() / y.var()), 3),
        }
    return out


def scenario_oil_shock(weights: dict[str, float], m: Market, shock: float,
                       hedges: dict[str, float] | None = None, horizon_days: int = 20,
                       paths: int = 10_000, seed: int = 7) -> dict:
    """Impact of an oil move of `shock` (e.g. 0.30) with other factors held flat.

    hedges: {company: share hedged} from retrieved filings. Forward oil beta is
    the historical estimate times (1 - hedge).
    Uncertainty = beta estimation error + idiosyncratic noise over the horizon.
    """
    hedges = hedges or {}
    lt = {c: w for c, w in look_through(weights, m).items() if c != CASH}
    betas = estimate_betas(list(lt), m)
    rng = np.random.default_rng(seed)
    total = np.zeros(paths)
    contrib = {}
    for c, w in lt.items():
        b = betas[c]
        adj = 1.0 - hedges.get(c, 0.0)
        beta_draw = rng.normal(b["beta_oil"], b["beta_oil_se"], paths) * adj
        noise = rng.normal(0, b["resid_vol"] * np.sqrt(horizon_days), paths)
        total += w * (beta_draw * shock + noise)
        contrib[c] = round(w * b["beta_oil"] * adj * shock * 100, 3)
    return {
        "shock_pct": round(shock * 100, 1),
        "horizon_days": horizon_days,
        "expected_impact_pct": round(float(total.mean() * 100), 2),
        "p05_pct": round(float(np.percentile(total, 5) * 100), 2),
        "p95_pct": round(float(np.percentile(total, 95) * 100), 2),
        "contributions_pct": dict(sorted(contrib.items(), key=lambda kv: kv[1])),
        "hedges_applied": {k: v for k, v in hedges.items() if k in lt},
        "paths": paths,
    }


def stress_test(weights: dict[str, float], m: Market) -> dict:
    """Replay labeled historical (synthetic) episodes against current weights."""
    pr = portfolio_returns(weights, m)
    out = {}
    for key, ep in m.universe["episodes"].items():
        start = pd.Timestamp(ep["start"])
        window = pr[pr.index >= start].iloc[: ep["days"]]
        out[key] = {"label": ep["label"], "return_pct": round(float(((1 + window).prod() - 1) * 100), 2)}
    return out


# ---------------------------------------------------------------- plans

ACTION_TYPES = ("trim", "add", "swap", "raise_cash")


TOL = 1e-6  # weights come from rounded quantities, so allow tiny shortfalls


def apply_action(weights: dict[str, float], action: dict) -> dict[str, float]:
    w = dict(weights)
    size = float(action["size"])
    typ = action["type"]
    if typ == "trim":
        t = action["ticker"]
        if w.get(t, 0.0) + TOL < size:
            raise ValueError(f"cannot trim {size:.0%} of {t}: only {w.get(t, 0):.1%} held")
        w[t] -= size
        w[CASH] = w.get(CASH, 0.0) + size
    elif typ == "add":
        t = action["ticker"]
        if w.get(CASH, 0.0) + TOL < size:
            raise ValueError(f"cannot add {size:.0%} to {t}: only {w.get(CASH, 0):.1%} cash")
        w[CASH] -= size
        w[t] = w.get(t, 0.0) + size
    elif typ == "swap":
        src, dst = action["from"], action["to"]
        if w.get(src, 0.0) + TOL < size:
            raise ValueError(f"cannot swap {size:.0%} out of {src}: only {w.get(src, 0):.1%} held")
        w[src] -= size
        w[dst] = w.get(dst, 0.0) + size
    elif typ == "raise_cash":
        invested = sum(v for k, v in w.items() if k != CASH)
        for k in list(w):
            if k != CASH:
                w[k] -= size * w[k] / invested
        w[CASH] = w.get(CASH, 0.0) + size
    else:
        raise ValueError(f"unknown action type {typ}")
    return {k: v for k, v in w.items() if v > TOL}


def apply_plan(weights: dict[str, float], actions: list[dict]) -> dict[str, float]:
    for a in actions:
        weights = apply_action(weights, a)
    return weights


def turnover(before: dict[str, float], after: dict[str, float]) -> float:
    keys = set(before) | set(after)
    return sum(abs(after.get(k, 0) - before.get(k, 0)) for k in keys) / 2


def sells(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    return {k: before[k] - after.get(k, 0.0) for k in before
            if k != CASH and before[k] - after.get(k, 0.0) > 1e-9}


def describe_action(a: dict) -> str:
    s = f"{a['size']:.0%}"
    if a["type"] == "trim":
        return f"Trim {a['ticker']} by {s} of the portfolio into cash"
    if a["type"] == "add":
        return f"Add {s} of the portfolio to {a['ticker']} from cash"
    if a["type"] == "swap":
        return f"Move {s} of the portfolio from {a['from']} to {a['to']}"
    return f"Raise cash by {s} of the portfolio, trimming all positions pro rata"
