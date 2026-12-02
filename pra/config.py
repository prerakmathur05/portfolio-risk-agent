"""Central configuration. Values mirror the design decisions in checkpoints 2.1-6.1."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("PRA_DATA_DIR", ROOT / "data"))
RUNS_DIR = Path(os.environ.get("PRA_RUNS_DIR", ROOT / "runs"))


@dataclass
class SearchConfig:
    beam_width: int = 3          # plans kept per level (4.1)
    branching: int = 4           # candidate thoughts per node (4.1)
    max_depth: int = 3           # max number of changes in a plan (4.1)
    max_nodes: int = 28          # 4 + 12 + 12 (4.1)
    tie_margin: float = 0.02     # final-selection tie window (4.1)
    cutoff_buffer: float = 0.03  # keep near-ties at the beam cutoff (4.1 risk mitigation)
    min_score: float = 0.40      # prune threshold (4.1)
    min_gain: float = 0.02       # stop when next level improves < 2% (4.1)
    time_limit_s: float = 240.0  # see report: raised from the 60 s design target after measuring LLM latency
    search_paths: int = 1_000    # Monte Carlo paths during search
    final_paths: int = 10_000    # Monte Carlo paths for the final re-check


@dataclass
class Weights:
    risk: float = 0.45
    diversification: float = 0.15
    cost: float = 0.20
    rationale: float = 0.20


@dataclass
class Limits:
    max_turnover: float = 0.20        # hard constraint (4.1)
    escalate_turnover: float = 0.20   # human review above this (6.1)
    escalate_single_change: float = 0.10
    max_verify_retries: int = 3
    retrieval_k: int = 8              # retrieve top 8 (3.1)
    retrieval_keep: int = 4           # pass top 4 to the model (3.1)
    stale_price_days: int = 5


@dataclass
class ModelConfig:
    # Model ids are configurable; defaults can be overridden with env vars.
    main: str = os.environ.get("PRA_MODEL", "claude-sonnet-5-5")
    fast: str = os.environ.get("PRA_FAST_MODEL", "claude-haiku-5-5")
    max_tokens: int = 4000   # the models may spend output tokens on reasoning before answering


@dataclass
class Config:
    search: SearchConfig = field(default_factory=SearchConfig)
    weights: Weights = field(default_factory=Weights)
    limits: Limits = field(default_factory=Limits)
    models: ModelConfig = field(default_factory=ModelConfig)
    seed: int = 7
    use_retrieval: bool = True


def default_config() -> Config:
    return Config()
