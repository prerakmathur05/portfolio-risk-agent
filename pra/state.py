"""Shared state for the multi-agent workflow (checkpoint 5.1).

One run = one JSON document with a namespace per agent (so parallel writers
cannot collide), the ToT search tree, and an append-only audit log. The same
store is exposed to external clients through the MCP server in mcp_server.py.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from pra.config import RUNS_DIR

NAMESPACES = ("orchestrator", "analyst", "researcher", "strategist", "critic")


class StateStore:
    def __init__(self, run_id: str | None = None, root: Path = RUNS_DIR, persist: bool = True):
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.dir = root / self.run_id
        self.persist = persist
        self._lock = threading.Lock()
        self.data: dict[str, Any] = {
            "run_id": self.run_id,
            "inputs": {},
            "constraints": {},
            **{ns: {} for ns in NAMESPACES},
            "tree": {"nodes": {}, "root": None},
            "log": [],
            "escalations": [],
        }
        self._t0 = time.time()

    # ------------------------------------------------------------- basic I/O
    def put(self, namespace: str, key: str, value: Any) -> None:
        if namespace not in NAMESPACES and namespace not in ("inputs", "constraints"):
            raise KeyError(f"unknown namespace {namespace}")
        with self._lock:
            self.data[namespace][key] = value
        self.event(namespace, "write", key=key)

    def get(self, namespace: str, key: str, default: Any = None) -> Any:
        return self.data.get(namespace, {}).get(key, default)

    def event(self, agent: str, kind: str, **details: Any) -> None:
        with self._lock:
            self.data["log"].append({"t": round(time.time() - self._t0, 3), "agent": agent,
                                     "kind": kind, **details})

    def escalate(self, reason: str, category: str, evidence: Any = None) -> None:
        with self._lock:
            self.data["escalations"].append({"category": category, "reason": reason, "evidence": evidence})
        self.event("orchestrator", "escalation", category=category, reason=reason)

    # ------------------------------------------------------------- search tree
    def save_node(self, node: dict) -> str:
        node_id = node.get("id") or f"n{len(self.data['tree']['nodes'])}"
        node["id"] = node_id
        with self._lock:
            self.data["tree"]["nodes"][node_id] = node
            if node.get("parent") is None:
                self.data["tree"]["root"] = node_id
        return node_id

    def mark_pruned(self, node_id: str, reason: str) -> None:
        with self._lock:
            n = self.data["tree"]["nodes"][node_id]
            n["pruned"], n["prune_reason"] = True, reason

    def get_branch(self, node_id: str) -> list[dict]:
        nodes, path = self.data["tree"]["nodes"], []
        while node_id is not None:
            path.append(nodes[node_id])
            node_id = nodes[node_id].get("parent")
        return list(reversed(path))

    # ------------------------------------------------------------- persistence
    def save(self) -> Path | None:
        if not self.persist:
            return None
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.dir / "state.json"
        p.write_text(json.dumps(self.data, indent=2, default=str))
        return p

    @classmethod
    def load(cls, run_id: str, root: Path = RUNS_DIR) -> "StateStore":
        s = cls(run_id=run_id, root=root)
        s.data = json.loads((root / run_id / "state.json").read_text())
        return s
