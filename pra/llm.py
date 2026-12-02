"""Thin wrapper over the Anthropic Messages API with per-agent accounting.

Every call is logged (agent, model, tokens, latency) so the evaluation can
report cost and latency per run. Structured outputs are requested as JSON and
parsed defensively.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pra.config import ModelConfig


@dataclass
class CallRecord:
    agent: str
    model: str
    input_tokens: int
    output_tokens: int
    seconds: float


@dataclass
class Usage:
    calls: list[CallRecord] = field(default_factory=list)

    def summary(self) -> dict:
        by_agent: dict[str, dict] = {}
        for c in self.calls:
            a = by_agent.setdefault(c.agent, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0})
            a["calls"] += 1
            a["input_tokens"] += c.input_tokens
            a["output_tokens"] += c.output_tokens
            a["seconds"] = round(a["seconds"] + c.seconds, 2)
        return {"calls": len(self.calls),
                "input_tokens": sum(c.input_tokens for c in self.calls),
                "output_tokens": sum(c.output_tokens for c in self.calls),
                "llm_seconds": round(sum(c.seconds for c in self.calls), 2),
                "by_agent": by_agent}


def extract_json(text: str) -> Any:
    """Parse the first JSON object or array in a model reply."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    body = m.group(1) if m else text
    start = min([i for i in (body.find("{"), body.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError(f"no JSON found in reply: {text[:200]}")
    dec = json.JSONDecoder()
    obj, _ = dec.raw_decode(body[start:])
    return obj


class LLM:
    def __init__(self, models: ModelConfig | None = None, client: Any = None):
        self.models = models or ModelConfig()
        if client is None:
            import anthropic
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY is not set")
            client = anthropic.Anthropic(max_retries=4)
        self.client = client
        self.usage = Usage()

    def _model(self, tier: str) -> str:
        return self.models.fast if tier == "fast" else self.models.main

    def create(self, agent: str, system: str, messages: list[dict], tier: str = "main",
               tools: list[dict] | None = None, max_tokens: int | None = None) -> Any:
        model = self._model(tier)
        kw: dict[str, Any] = dict(model=model, system=system, messages=messages,
                                  max_tokens=max_tokens or self.models.max_tokens)
        if tools:
            kw["tools"] = tools
        t0 = time.time()
        resp = self.client.messages.create(**kw)
        self.usage.calls.append(CallRecord(agent, model, resp.usage.input_tokens, resp.usage.output_tokens,
                                           round(time.time() - t0, 2)))
        return resp

    def text(self, agent: str, system: str, user: str, tier: str = "main", max_tokens: int | None = None) -> str:
        resp = self.create(agent, system, [{"role": "user", "content": user}], tier=tier, max_tokens=max_tokens)
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")

    def json(self, agent: str, system: str, user: str, tier: str = "main",
             validate: Callable[[Any], None] | None = None, retries: int = 2) -> Any:
        msg = user
        last_err = None
        for _ in range(retries + 1):
            raw = self.text(agent, system + "\nReply with JSON only, no prose.", msg, tier=tier)
            try:
                obj = extract_json(raw)
                if validate:
                    validate(obj)
                return obj
            except Exception as e:  # noqa: BLE001 - retry with the error shown to the model
                last_err = e
                msg = f"{user}\n\nYour previous reply could not be used ({e}). Reply again with valid JSON only."
        raise ValueError(f"{agent}: could not get valid JSON: {last_err}")
