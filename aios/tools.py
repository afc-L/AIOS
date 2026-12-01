"""Tool manager: tool registry, input checks, and locking for shared resources."""
from __future__ import annotations

import ast
import asyncio
import operator
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_eval(expr: str) -> float:
    def ev(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("only numbers and + - * / % ** are allowed")
    return ev(ast.parse(expr, mode="eval").body)


@dataclass
class Tool:
    name: str
    description: str
    params: dict[str, dict]           # JSON-schema properties
    fn: Callable[..., Any]            # fn(kernel, agent, **input)
    exclusive: bool = False           # one caller at a time across all agents

    def schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "strict": True,
            "input_schema": {
                "type": "object",
                "properties": self.params,
                "required": list(self.params),
                "additionalProperties": False,
            },
        }

    def validate(self, data: Any) -> None:
        if not isinstance(data, dict):
            raise ValueError("input must be an object")
        missing = set(self.params) - set(data)
        extra = set(data) - set(self.params)
        if missing or extra:
            raise ValueError(f"bad fields: missing={sorted(missing)} extra={sorted(extra)}")
        for k, spec in self.params.items():
            want = {"string": str, "number": (int, float), "integer": int}.get(spec["type"])
            if want and not isinstance(data[k], want):
                raise ValueError(f"{k} must be {spec['type']}")


class ToolManager:
    def __init__(self, workspace: str | Path) -> None:
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.tools: dict[str, Tool] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        for t in builtin_tools(self):
            self.register(t)

    def register(self, tool: Tool) -> None:
        self.tools[tool.name] = tool
        if tool.exclusive:
            self._locks[tool.name] = asyncio.Lock()

    def schemas(self, names: set[str]) -> list[dict]:
        return [self.tools[n].schema() for n in sorted(names) if n in self.tools]

    def path(self, rel: str) -> Path:
        p = (self.workspace / rel).resolve()
        if not p.is_relative_to(self.workspace):
            raise ValueError("path escapes the workspace")
        return p

    async def call(self, kernel, agent: str, name: str, data: Any) -> tuple[str, bool]:
        """Run a tool. Returns (result text, is_error)."""
        if name not in self.tools:
            return f"unknown tool {name!r}", True
        if not kernel.access.can_use(agent, name):
            return f"permission denied: {agent} may not use {name}", True
        tool = self.tools[name]
        try:
            tool.validate(data)
            lock = self._locks.get(name)
            if lock:
                async with lock:
                    out = tool.fn(kernel, agent, **data)
            else:
                out = tool.fn(kernel, agent, **data)
            if asyncio.iscoroutine(out):
                out = await out
            return (out if isinstance(out, str) else repr(out)), False
        except Exception as e:
            return f"{type(e).__name__}: {e}", True


def builtin_tools(tm: ToolManager) -> list[Tool]:
    S = {"type": "string"}

    def storage_search(k, a, owner, query):
        if not k.access.can_read(a, owner):
            raise PermissionError(f"{a} may not read {owner}'s storage")
        return k.storage.search(owner, query) or "no matches"

    def file_write(k, a, path, content):
        p = tm.path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return f"wrote {len(content)} chars to {path}"

    def file_read(k, a, path):
        return tm.path(path).read_text()[:20000]

    return [
        Tool("calculator", "Evaluate an arithmetic expression, e.g. '(3+4)*2'.",
             {"expression": S}, lambda k, a, expression: str(safe_eval(expression))),
        Tool("current_time", "Get the current UTC time. Pass an empty string.",
             {"unused": S}, lambda k, a, unused: time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())),
        Tool("memory_save", "Save a short note to your working memory under a key.",
             {"key": S, "value": S}, lambda k, a, key, value: k.memory.save(a, key, value)),
        Tool("memory_recall", "Recall a note by key; pass an empty key to list all notes.",
             {"key": S}, lambda k, a, key: k.memory.recall(a, key or None)),
        Tool("storage_write", "Store text permanently in your long-term storage.",
             {"text": S}, lambda k, a, text: k.storage.write(a, text)),
        Tool("storage_search", "Keyword-search an agent's long-term storage (yours, or one shared with you).",
             {"owner": S, "query": S}, storage_search),
        Tool("send_message", "Send a message to another agent's mailbox.",
             {"to": S, "message": S}, lambda k, a, to, message: k.send(a, to, message)),
        Tool("read_mailbox", "Read and clear the messages other agents sent you. Pass an empty string.",
             {"unused": S}, lambda k, a, unused: k.read_mailbox(a)),
        Tool("file_write", "Write a text file in the shared workspace.",
             {"path": S, "content": S}, file_write, exclusive=True),
        Tool("file_read", "Read a text file from the shared workspace.",
             {"path": S}, file_read),
    ]
