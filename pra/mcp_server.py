"""MCP server exposing the shared run state (checkpoint 4.1 / 5.1).

Lets any MCP client (for example Claude Desktop or another agent) inspect a
finished or running analysis: constraints, the ToT search tree and the audit log.

Run:  python -m pra.mcp_server   (stdio transport)
"""

from __future__ import annotations

import json

from mcp.server.fastmcp import FastMCP

from pra.config import RUNS_DIR
from pra.state import StateStore

mcp = FastMCP("portfolio-risk-agent-state")


def _store(run_id: str) -> StateStore:
    return StateStore.load(run_id)


@mcp.tool()
def list_runs() -> list[str]:
    """List saved analysis runs, newest first."""
    if not RUNS_DIR.exists():
        return []
    return sorted((p.name for p in RUNS_DIR.iterdir() if (p / "state.json").exists()), reverse=True)


@mcp.tool()
def get_constraints(run_id: str) -> dict:
    """User constraints that applied to a run (do-not-sell list, limits)."""
    return _store(run_id).data["constraints"]


@mcp.tool()
def get_branch(run_id: str, node_id: str) -> list[dict]:
    """The chain of plan nodes from the root to `node_id` in the search tree."""
    return _store(run_id).get_branch(node_id)


@mcp.tool()
def get_tree_summary(run_id: str) -> dict:
    """Every node in the search tree with its score and pruned status."""
    nodes = _store(run_id).data["tree"]["nodes"]
    return {k: {"parent": v.get("parent"), "depth": v.get("depth"), "score": v.get("score"),
                "pruned": v.get("pruned", False), "reason": v.get("prune_reason"),
                "plan": v.get("plan_text")} for k, v in nodes.items()}


@mcp.tool()
def get_log(run_id: str, agent: str | None = None) -> str:
    """Audit log of agent events, optionally for one agent."""
    log = _store(run_id).data["log"]
    if agent:
        log = [e for e in log if e["agent"] == agent]
    return json.dumps(log, indent=1)


if __name__ == "__main__":
    mcp.run()
