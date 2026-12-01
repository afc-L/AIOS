"""The kernel: spawns agents and runs each one's loop through the scheduler."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

from .llm import ClaudeCore, MockCore, get
from .managers import AccessManager, ContextManager, MemoryManager, StorageManager
from .scheduler import Scheduler
from .tools import ToolManager

BASE_SYSTEM = (
    "You are an agent running inside AIOS, an operating system for LLM agents. "
    "Your name is {name}. Other agents may be running at the same time; you can "
    "reach them with send_message and check yours with read_mailbox. "
    "Use your tools when they help, then give a concise final answer."
)


@dataclass
class AgentSpec:
    name: str
    task: str
    instructions: str = ""
    tools: set[str] = field(default_factory=lambda: {"calculator", "memory_save", "memory_recall"})
    max_steps: int = 12


class Kernel:
    def __init__(self, backend: str = "auto", policy: str = "rr", workers: int = 2,
                 data_dir: str | Path = "aios_data", verbose: bool = True,
                 model: str | None = None, effort: str = "medium"):
        self.log = print if verbose else (lambda *a, **k: None)
        if backend == "auto":
            backend = "claude" if _has_credentials() else "mock"
        kw = {"effort": effort} | ({"model": model} if model else {})
        self.llm = ClaudeCore(**kw) if backend == "claude" else MockCore()
        self.backend = backend
        data = Path(data_dir)
        self.scheduler = Scheduler(policy, workers, self.log)
        self.context = ContextManager()
        self.memory = MemoryManager()
        self.storage = StorageManager(data / "storage")
        self.access = AccessManager()
        self.tools = ToolManager(data / "workspace")
        self.mailboxes: dict[str, list[str]] = {}
        self.specs: dict[str, AgentSpec] = {}
        self.usage = {"input": 0, "output": 0}

    # ---- IPC ---------------------------------------------------------------
    def send(self, sender: str, to: str, message: str) -> str:
        if to not in self.specs:
            raise ValueError(f"no agent named {to!r}; running: {sorted(self.specs)}")
        self.mailboxes.setdefault(to, []).append(f"from {sender}: {message}")
        return f"delivered to {to}"

    def read_mailbox(self, agent: str) -> str:
        msgs = self.mailboxes.pop(agent, [])
        return "\n".join(msgs) if msgs else "mailbox empty"

    # ---- processes ---------------------------------------------------------
    async def run(self, specs: list[AgentSpec]) -> dict[str, str]:
        """Run agents concurrently; return each agent's final answer."""
        for s in specs:
            if s.name in self.specs:
                raise ValueError(f"duplicate agent name {s.name!r}")
            self.specs[s.name] = s
            self.access.grant_tools(s.name, s.tools)
        self.log(f"[kernel] backend={self.backend} policy={self.scheduler.policy} "
                 f"cores={self.scheduler.workers} agents={[s.name for s in specs]}")
        self.scheduler.start()
        try:
            results = await asyncio.gather(*(self._agent_loop(s) for s in specs),
                                           return_exceptions=True)
        finally:
            await self.scheduler.stop()
        out = {}
        for s, r in zip(specs, results):
            out[s.name] = f"ERROR: {type(r).__name__}: {r}" if isinstance(r, BaseException) else r
            self.memory.free(s.name)
        return out

    async def _agent_loop(self, spec: AgentSpec) -> str:
        name = spec.name
        self.context.create(name, spec.task)
        system = BASE_SYSTEM.format(name=name) + ("\n\n" + spec.instructions if spec.instructions else "")
        tools = self.tools.schemas(spec.tools)
        ctx = self.context.load(name)
        msgs = ctx["messages"]
        for _ in range(spec.max_steps):
            # One LLM step = one syscall; the scheduler decides when it runs.
            res = await self.scheduler.submit(name, lambda: self.llm.complete(system, msgs, tools))
            ctx["steps"] += 1
            for k in self.usage:
                self.usage[k] += res.usage.get(k, 0)
            msgs.append({"role": "assistant", "content": res.content})

            if res.stop_reason == "refusal":
                return "[refused by the model]"
            if res.stop_reason == "pause_turn":
                continue
            calls = [b for b in res.content if get(b, "type") == "tool_use"]
            if res.stop_reason == "max_tokens" and not calls:
                return _text(res.content) + " [truncated]"
            if not calls:
                answer = _text(res.content)
                self.log(f"[{name}] done in {ctx['steps']} steps")
                return answer

            results = []
            for c in calls:
                if res.stop_reason == "max_tokens":
                    out, err = "tool call cut off by max_tokens; try again", True
                else:
                    out, err = await self.tools.call(self, name, get(c, "name"), get(c, "input"))
                self.log(f"[{name}] {get(c, 'name')}({get(c, 'input')}) -> {out[:100]}")
                r = {"type": "tool_result", "tool_use_id": get(c, "id"), "content": out}
                if err:
                    r["is_error"] = True
                results.append(r)
            msgs.append({"role": "user", "content": results})
        return f"[stopped after {spec.max_steps} steps] " + _text(msgs[-2]["content"])


def _text(content) -> str:
    return "\n".join(get(b, "text", "") for b in content if get(b, "type") == "text").strip()


def _has_credentials() -> bool:
    import os
    import shutil
    import subprocess
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    if shutil.which("ant"):
        try:
            out = subprocess.run(["ant", "auth", "status"], capture_output=True, text=True, timeout=10)
            return "(active)" in out.stdout
        except Exception:
            return False
    return False
