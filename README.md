# mini-AIOS

A small operating system for LLM agents, modeled on the AIOS design.
Several agents run at once. Every model call they make is a "syscall" that the
kernel's scheduler queues onto a limited number of LLM "cores".

```
 agents ──► Kernel ──► Scheduler (rr / fifo, N cores) ──► LLM core (Claude or mock)
              │
              ├─ ContextManager   saves each agent's conversation between steps
              ├─ MemoryManager    short-term per-agent notes (freed on exit)
              ├─ StorageManager   long-term JSONL storage with keyword search
              ├─ ToolManager      tool registry, input checks, locks on shared tools
              ├─ AccessManager    which tools an agent may use, whose storage it may read
              └─ Mailboxes        agent-to-agent messages (IPC)
```

## Open in a browser

Double-click **`aios.html`** (or drag it into a browser window). It runs
entirely in the page: pick agents, press **Run agents**, and watch the
scheduler hand model calls to the cores. It uses the offline mock model by
default; choose **Claude** and paste an API key to use the real model (the key
stays in that browser tab and is never saved).

## Run from the command line

```bash
pip install -e .
aios demo                      # three agents at once
aios run "what is 17*23" "write hello.txt saying hi"
aios demo --policy fifo --cores 1
```

With no Claude credentials it uses an offline **mock** backend. To use Claude,
set `ANTHROPIC_API_KEY` (or run `ant auth login`); `--backend claude` forces it.
Default model is `claude-opus-5-5` at `--effort medium`, with adaptive thinking
and server-side refusal fallbacks turned on.

## Use as a library

```python
import asyncio
from aios import Kernel, AgentSpec

k = Kernel(policy="rr", workers=2)
results = asyncio.run(k.run([
    AgentSpec("planner", "Plan a 3-step study schedule and send it to 'coach'.",
              tools={"send_message", "memory_save"}),
    AgentSpec("coach", "Read your mailbox and give feedback on the plan.",
              tools={"read_mailbox"}),
]))
```

Add your own tool:

```python
from aios.tools import Tool
k.tools.register(Tool("shout", "Uppercase text.", {"text": {"type": "string"}},
                      lambda kernel, agent, text: text.upper()))
```

## Built-in tools

`calculator`, `current_time`, `memory_save`, `memory_recall`, `storage_write`,
`storage_search`, `send_message`, `read_mailbox`, `file_write` (locked, one
writer at a time), `file_read`. File tools are confined to `aios_data/workspace/`.

## Tests

```bash
pip install -e ".[dev]" && pytest -q
```
