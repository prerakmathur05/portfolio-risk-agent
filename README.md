# Portfolio Risk Research Agent

A multi-agent system that does Aladdin-style risk research for a self-directed investor. It measures a portfolio's risk, answers oil-price what-if questions, runs historical stress tests, and recommends risk-reducing changes. Every number traces back to a tool call, and every claim taken from a filing cites its source.

Built as the capstone for an agentic AI program. **All companies, funds, prices and filings in this repository are synthetic.** Because the data is synthetic, the true answers are known, so the agent's accuracy can be measured exactly. The output is educational risk analysis, not investment advice, and the system has no ability to place trades.

## What it does

```
$ python -m pra.cli run --portfolio examples/portfolio_airline_heavy.json \
      --question "What happens to my portfolio if oil prices rise 30%? Recommend changes."
```

The output is a short memo with:

- the risk profile (volatility, VaR, sector concentration, hidden fund overlap);
- the oil scenario as an expected impact plus a 90% range, broken down by holding;
- historical stress-test results;
- a recommended plan that respects the user's constraints (for example, a do-not-sell list);
- citations such as `[SBA-10K-2025#s1]` for every fact taken from a filing.

If a run needs human judgment, it stops with status `needs_review` and gives the reason. Examples include an unknown ticker, conflicting constraints, a tax question, stale data, or a memo that keeps failing verification.

## Architecture

```
            ┌────────────── input guardrails (schema, PII, scope, data freshness) ──────────────┐
question ──►│ Orchestrator: plan                                                                  │
            │      │                                                                              │
            │      ├──► Quant Analyst (ReAct tool use) ──┐   parallel                             │
            │      └──► Researcher (RAG over filings) ───┤                                        │
            │                                            ▼                                        │
            │      scenario with hedge adjustments (tools)                                        │
            │                                            │                                        │
            │      Strategist ⇄ Risk Critic  (Tree-of-Thought beam search, width 3, depth 3)       │
            │                                            │                                        │
            │      Orchestrator: write memo ⇄ verify numbers + citations (≤ 3 retries)            │
            └──► delivered  or  needs_review (human)                                              │
                         shared state + audit log (StateStore, exposed over MCP)
```

| Agent | Role | Model use |
| --- | --- | --- |
| Orchestrator | Plans the run, merges results, drives the search controller, writes and verifies the memo | Plan + memo (main model) |
| Quant Analyst | ReAct loop over risk, beta-regression, stress-test and scenario tools | Tool use (main model) |
| Researcher | Retrieves filing passages per holding and extracts hedge facts with citations | Extraction (fast model) |
| Strategist | Tree-of-Thought generator: proposes 4 distinct changes per plan | Main model |
| Risk Critic | Hard-constraint checks, tool-computed scores, rationale judgment | Rationale only (fast model) |

Key design rules carried over from the design checkpoints:

- **Numbers come from tools only.** The memo verifier rejects any percentage that is not in the tool output.
- **Retrieval for text, tools for numbers.** Filings explain *why* exposures exist, for example a new fuel-hedging program, and those facts adjust the tool calculation.
- **Filter before search.** Retrieval is limited to the holding's own, latest filing, and passages containing prompt-injection patterns are blocked.
- **Beam search, not a single chain.** Plans are scored as 0.45 × risk reduction + 0.15 × diversification + 0.20 × cost + 0.20 × rationale. Plans that break a constraint, score below 0.40, or do not improve on their parent are pruned.

### How this differs from the design checkpoints

| Design (checkpoints) | Implementation | Why |
| --- | --- | --- |
| CrewAI agents, LangChain control flow | Plain Python classes on the Anthropic SDK; search controller in code | Fewer dependencies and a fully deterministic, testable controller. Each role still has its own prompt, tools and model tier. |
| Chroma + small neural embedding model | In-memory vector store; LSA embeddings (TF-IDF + SVD) with entity masking | The build environment had no access to model hubs. The `Embedder` interface accepts a neural model. |
| Live market, SEC and FRED data | Synthetic data with planted ground truth | The build environment could not reach those sites, and synthetic data makes accuracy measurable. |
| MCP for shared state | `StateStore` used in-process, plus an MCP server (`pra/mcp_server.py`) to inspect runs | Agents run in one process, and MCP is the external interface. |
| 60-second time limit | 240 seconds | Measured LLM latency for up to 14 model calls in the search did not fit 60 seconds (the search step alone took 11–83 seconds in the evaluation runs). |

## Repository layout

```
pra/
  agents.py        five agents
  pipeline.py      end-to-end run (guardrails → plan → gather → search → memo → verify)
  search.py        beam search + exhaustive search used for evaluation
  retrieval.py     chunking, embeddings, metadata filters, reranking, injection flags
  guardrails.py    input, scope, plan and output checks; escalation rules
  tools/quant.py   look-through, risk metrics, beta regression, stress tests, Monte Carlo
  state.py         shared state + audit log;  mcp_server.py  MCP access to runs
  data/synthetic.py  synthetic market + filings generator (ground truth in data/)
eval/              test set, evaluation harness, results (eval/results/summary.md)
examples/          sample portfolios and sample outputs
tests/             offline unit tests (no API key needed)
```

## Setup

Requires Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pra.cli generate-data          # regenerates ./data (already included)
pytest -q                                # offline tests, no key needed
export ANTHROPIC_API_KEY=...             # needed for agent runs
python -m pra.cli run --portfolio examples/portfolio_airline_heavy.json \
    --question "What happens to my portfolio if oil prices rise 30%? Recommend changes."
```

Useful options: `--no-retrieval` (ablation), `--as-of 2026-11-30` (triggers the stale-data review), `--json`. Model ids can be changed with `PRA_MODEL` and `PRA_FAST_MODEL`.

Each run writes `runs/<run_id>/state.json` (full audit log and search tree) and `memo.md`. To browse runs from an MCP client, run `python -m pra.mcp_server`.

## Evaluation

```bash
python -m eval.run_eval offline   # retrieval + search quality, no key needed
python -m eval.run_eval agent     # full agent, no-retrieval ablation, prompt-only baseline, guardrail cases
```

See [`eval/results/summary.md`](eval/results/summary.md) for the latest numbers and `eval/results/*.json` for per-case detail. The metrics are:

- scenario error against the true impact;
- calibration, meaning how often 5,000 simulated true outcomes fall inside the agent's 90% range;
- numeric correctness and citation validity of memos;
- hedge-fact recall;
- constraint violations;
- whether recommendations reduce the true loss;
- escalation behaviour;
- retrieval recall with and without filters;
- beam vs exhaustive search;
- latency and token use.

### Results (December 2026 run)

Full agent: `claude-sonnet-5-5` for the main roles and `claude-haiku-5-5` for extraction and judging. 8 synthetic portfolios with oil shocks from -25% to +50%.

| System | Mean abs. error vs true scenario impact | Coverage of true outcomes by the 90% range |
| --- | --- | --- |
| **Full agent (with retrieval)** | **0.20 pp** | **0.90** |
| Same agent, retrieval switched off | 0.96 pp | 0.88 |
| Prompt-only baseline (one LLM call, same holdings info) | 1.33 pp | 0.93 |

| Check | Result |
| --- | --- |
| Memo numbers that match tool output | 100% (all memos passed verification) |
| Citations that point to a retrieved passage from the right company | 100% |
| Hedge facts found (SBA 60%, CPX 50%), false positives | 100%, 0 |
| Constraint violations in recommendations | 0 of 7 |
| Recommendations that reduce the *true* loss (adverse scenarios) | 4 of 4 |
| Prompt-injection passage reaching the model | 0 of 8 runs |
| Guardrail cases handled as expected | 7 of 7 |
| Retrieval recall@4, with vs without filters | 1.00 vs 0.33 (top hit from the wrong company: 0% vs 71%) |
| Beam search finds the exhaustive-search optimum (score within 2%) | 7 of 8, scoring 21 plans instead of 1,281 |
| Runs sent to human review | 2 of 8 (one plan with a 15% single trade; one case where no plan cleared the bar) |
| Latency p50 / p95, LLM calls per run | 78 s / 120 s, 12.3 |

Why retrieval matters here: two companies hedged in their latest filing. Price history cannot show that, so without retrieval the agent overstates their oil sensitivity. Hedge-free portfolios (P4, P6) score the same with or without retrieval, which is what you would expect.

Known issues found during evaluation:

- The Quant Analyst skipped the stress-test tool in 7 of 8 runs, and the deterministic fallback filled the gap.
- The escalation rate (25%) is above the 5–15% target from the safety plan.
- The memo verifier only accepts numbers stored as numbers, so trade sizes that appear only inside action text are paraphrased instead of stated.

## Limitations

- The data is synthetic and linear by construction (a two-factor model plus noise), so real markets will be harder.
- LSA embeddings are weaker than neural embeddings on varied real-world text.
- The scenario holds other factors flat, so it ignores second-order effects such as an oil shock moving the whole market.
- Recommendations come from a small action menu (trim, add, swap, raise cash in 5–15% steps).
- The evaluation set is small: 8 portfolios and 7 guardrail cases.

## License

MIT. Synthetic data and code only; no real company data.
