"""Scheduler: queues LLM syscalls from all agents onto a limited pool of cores."""
from __future__ import annotations

import asyncio
import itertools
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable


@dataclass
class Syscall:
    agent: str
    run: Callable[[], Awaitable[Any]]
    future: asyncio.Future = field(default_factory=lambda: asyncio.get_running_loop().create_future())


class Scheduler:
    """Policies:
    - "fifo": syscalls run in arrival order.
    - "rr":   round robin across agents, so one chatty agent can't starve others.
    `workers` is how many LLM calls may be in flight at once.
    """

    def __init__(self, policy: str = "rr", workers: int = 2, log=print):
        if policy not in ("fifo", "rr"):
            raise ValueError("policy must be 'fifo' or 'rr'")
        self.policy, self.workers, self.log = policy, workers, log
        self._fifo: deque[Syscall] = deque()
        self._per_agent: dict[str, deque[Syscall]] = {}
        self._rr_order: deque[str] = deque()
        self._ready = asyncio.Event()
        self._tasks: list[asyncio.Task] = []
        self.stats = {"dispatched": 0}
        self._seq = itertools.count(1)

    def start(self) -> None:
        self._tasks = [asyncio.create_task(self._worker(i)) for i in range(self.workers)]

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def submit(self, agent: str, run: Callable[[], Awaitable[Any]]) -> Any:
        sc = Syscall(agent, run)
        if self.policy == "fifo":
            self._fifo.append(sc)
        else:
            q = self._per_agent.setdefault(agent, deque())
            if not q and agent not in self._rr_order:
                self._rr_order.append(agent)
            q.append(sc)
        self._ready.set()
        return await sc.future

    def _next(self) -> Syscall | None:
        if self.policy == "fifo":
            return self._fifo.popleft() if self._fifo else None
        while self._rr_order:
            agent = self._rr_order.popleft()
            q = self._per_agent.get(agent)
            if q:
                sc = q.popleft()
                if q:
                    self._rr_order.append(agent)  # back of the line
                return sc
        return None

    async def _worker(self, wid: int) -> None:
        while True:
            sc = self._next()
            if sc is None:
                self._ready.clear()
                await self._ready.wait()
                continue
            n = next(self._seq)
            self.stats["dispatched"] += 1
            self.log(f"[sched] #{n} core{wid} <- {sc.agent}")
            try:
                sc.future.set_result(await sc.run())
            except Exception as e:  # deliver errors to the waiting agent
                sc.future.set_exception(e)
