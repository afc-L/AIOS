"""LLM cores: the Claude backend and an offline mock backend."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

MODEL = "claude-opus-5-5"


def get(block: Any, key: str, default: Any = None) -> Any:
    """Read a field from an SDK content block or a plain dict."""
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


@dataclass
class LLMResult:
    content: list[Any]          # appended back to history unchanged
    stop_reason: str
    usage: dict = field(default_factory=dict)


class ClaudeCore:
    """Claude through the Anthropic SDK (Messages API, manual loop).

    The kernel owns the agent loop on purpose: every model call is a
    "syscall" that the scheduler queues, so we use plain Messages requests
    rather than a hosted agent loop.
    """

    def __init__(self, model: str = MODEL, effort: str = "medium"):
        import anthropic

        self.client = anthropic.AsyncAnthropic()
        self.model = model
        self.effort = effort

    async def complete(self, system: str, messages: list, tools: list) -> LLMResult:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            # Re-run on a fallback model if a safety classifier declines.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if tools:
            kwargs["tools"] = tools
        resp = await self.client.beta.messages.create(**kwargs)
        return LLMResult(
            content=list(resp.content),
            stop_reason=resp.stop_reason or "end_turn",
            usage={"input": resp.usage.input_tokens, "output": resp.usage.output_tokens},
        )


class MockCore:
    """Deterministic offline backend so the OS runs without an API key.

    Behaviour: if the latest user text contains arithmetic and a calculator
    tool is available, call it once; otherwise answer with a canned reply.
    """

    def __init__(self) -> None:
        self._n = 0

    async def complete(self, system: str, messages: list, tools: list) -> LLMResult:
        import asyncio

        await asyncio.sleep(0.05)  # pretend to be a model
        last = messages[-1]
        tool_names = {t["name"] for t in tools}
        content = last["content"]
        if isinstance(content, list) and content and get(content[0], "type") == "tool_result":
            result = get(content[0], "content")
            return LLMResult([{"type": "text", "text": f"[mock] Tool returned: {result}"}], "end_turn")
        text = content if isinstance(content, str) else ""
        expr = re.search(r"[\d.()\s]*\d[\d.()\s]*(?:[-+*/%][\d.()\s]+)+", text)
        if expr and "calculator" in tool_names:
            self._n += 1
            call = {
                "type": "tool_use",
                "id": f"toolu_mock_{self._n}",
                "name": "calculator",
                "input": {"expression": expr.group(0).strip()},
            }
            return LLMResult([call], "tool_use")
        return LLMResult(
            [{"type": "text", "text": f"[mock] Received task: {text[:80]!r}"}], "end_turn"
        )


def to_json(v: Any) -> str:
    return v if isinstance(v, str) else json.dumps(v, default=str)
