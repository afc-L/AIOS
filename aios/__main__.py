"""CLI: python -m aios [demo | run "task" ...]"""
from __future__ import annotations

import argparse
import asyncio

from .kernel import AgentSpec, Kernel

ALL = {"calculator", "current_time", "memory_save", "memory_recall", "storage_write",
       "storage_search", "send_message", "read_mailbox", "file_write", "file_read"}


def demo_agents() -> list[AgentSpec]:
    return [
        AgentSpec("math", "What is (1234 * 5678) + 91011? Save the answer in memory as 'result'.",
                  tools={"calculator", "memory_save"}),
        AgentSpec("writer", "Write a two-line poem about operating systems and save it to poem.txt.",
                  tools={"file_write", "storage_write"}),
        AgentSpec("researcher", "Find out the current UTC time, store a note about it in long-term "
                  "storage, then tell the 'writer' agent the time via send_message.",
                  tools={"current_time", "storage_write", "send_message"}),
    ]


def main() -> None:
    p = argparse.ArgumentParser(prog="aios", description="A small LLM agent operating system.")
    p.add_argument("command", choices=["demo", "run"])
    p.add_argument("tasks", nargs="*", help="tasks for `run`: one agent per task")
    p.add_argument("--backend", choices=["auto", "claude", "mock"], default="auto")
    p.add_argument("--policy", choices=["rr", "fifo"], default="rr")
    p.add_argument("--cores", type=int, default=2, help="LLM calls allowed in flight at once")
    p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="medium")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()

    if a.command == "demo":
        specs = demo_agents()
    else:
        if not a.tasks:
            p.error("`run` needs at least one task")
        specs = [AgentSpec(f"agent{i+1}", t, tools=ALL) for i, t in enumerate(a.tasks)]

    k = Kernel(backend=a.backend, policy=a.policy, workers=a.cores,
               verbose=not a.quiet, effort=a.effort)
    results = asyncio.run(k.run(specs))
    print("\n=== results ===")
    for name, ans in results.items():
        print(f"\n[{name}]\n{ans}")
    if k.backend == "claude":
        print(f"\ntokens: {k.usage}")


if __name__ == "__main__":
    main()
