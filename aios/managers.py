"""Context, memory, storage and access managers."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class ContextManager:
    """Saves each agent's conversation between LLM steps (its 'process state'),
    so an agent can be paused after any step and resumed later."""

    def __init__(self) -> None:
        self._ctx: dict[str, dict] = {}

    def create(self, agent: str, task: str) -> None:
        self._ctx[agent] = {"messages": [{"role": "user", "content": task}], "steps": 0}

    def load(self, agent: str) -> dict:
        return self._ctx[agent]

    def snapshot(self, agent: str) -> dict:
        c = self._ctx[agent]
        return {"steps": c["steps"], "messages": len(c["messages"])}


class MemoryManager:
    """Short-term, per-agent key/value memory. Cleared when the agent exits."""

    def __init__(self, limit: int = 100) -> None:
        self.limit = limit
        self._mem: dict[str, dict[str, str]] = {}

    def save(self, agent: str, key: str, value: str) -> str:
        m = self._mem.setdefault(agent, {})
        if key not in m and len(m) >= self.limit:
            m.pop(next(iter(m)))  # evict oldest
        m[key] = value
        return f"saved {key!r}"

    def recall(self, agent: str, key: str | None = None) -> Any:
        m = self._mem.get(agent, {})
        return m if key is None else m.get(key, f"no memory named {key!r}")

    def free(self, agent: str) -> None:
        self._mem.pop(agent, None)


class StorageManager:
    """Long-term storage: one JSONL file per agent, with keyword search."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _file(self, owner: str) -> Path:
        safe = "".join(ch for ch in owner if ch.isalnum() or ch in "-_")
        return self.root / f"{safe}.jsonl"

    def write(self, owner: str, text: str) -> str:
        with self._file(owner).open("a") as f:
            f.write(json.dumps({"t": time.time(), "text": text}) + "\n")
        return "stored"

    def search(self, owner: str, query: str, k: int = 5) -> list[str]:
        f = self._file(owner)
        if not f.exists():
            return []
        words = {w.lower() for w in query.split()}
        scored = []
        for line in f.read_text().splitlines():
            text = json.loads(line)["text"]
            score = sum(w in text.lower() for w in words)
            if score:
                scored.append((score, text))
        return [t for _, t in sorted(scored, reverse=True)[:k]]


class AccessManager:
    """Decides which tools an agent may use and whose storage it may read."""

    def __init__(self) -> None:
        self._tools: dict[str, set[str]] = {}
        self._readers: dict[str, set[str]] = {}  # owner -> agents allowed to read

    def grant_tools(self, agent: str, tools: set[str]) -> None:
        self._tools[agent] = set(tools)

    def share_storage(self, owner: str, reader: str) -> None:
        self._readers.setdefault(owner, set()).add(reader)

    def can_use(self, agent: str, tool: str) -> bool:
        return tool in self._tools.get(agent, set())

    def can_read(self, agent: str, owner: str) -> bool:
        return agent == owner or agent in self._readers.get(owner, set())
