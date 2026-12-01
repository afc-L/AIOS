import asyncio

from aios import AgentSpec, Kernel
from aios.scheduler import Scheduler
from aios.tools import safe_eval


def test_mock_demo_math(tmp_path):
    k = Kernel(backend="mock", data_dir=tmp_path, verbose=False)
    out = asyncio.run(k.run([AgentSpec("m", "compute (1234 * 5678) + 91011")]))
    assert "7097663" in out["m"]


def test_access_denied(tmp_path):
    k = Kernel(backend="mock", data_dir=tmp_path, verbose=False)
    k.specs["a"] = AgentSpec("a", "x", tools={"calculator"})
    k.access.grant_tools("a", {"calculator"})
    out, err = asyncio.run(k.tools.call(k, "a", "file_write", {"path": "x", "content": "y"}))
    assert err and "permission denied" in out


def test_workspace_escape_blocked(tmp_path):
    k = Kernel(backend="mock", data_dir=tmp_path, verbose=False)
    k.access.grant_tools("a", {"file_read"})
    out, err = asyncio.run(k.tools.call(k, "a", "file_read", {"path": "../../etc/passwd"}))
    assert err and "escapes" in out


def test_storage_sharing(tmp_path):
    k = Kernel(backend="mock", data_dir=tmp_path, verbose=False)
    k.storage.write("alice", "the launch code is blue")
    k.access.grant_tools("bob", {"storage_search"})
    call = lambda: asyncio.run(k.tools.call(k, "bob", "storage_search", {"owner": "alice", "query": "launch"}))
    assert call()[1] is True
    k.access.share_storage("alice", "bob")
    out, err = call()
    assert not err and "blue" in out


def test_round_robin_is_fair():
    order = []

    async def main():
        s = Scheduler("rr", workers=1, log=lambda *a: None)
        async def job(tag):
            order.append(tag)
        # agent A floods 3 calls before B submits 1; RR should interleave B second.
        tasks = [asyncio.create_task(s.submit("A", lambda: job("A"))) for _ in range(3)]
        tasks.append(asyncio.create_task(s.submit("B", lambda: job("B"))))
        await asyncio.sleep(0)
        s.start()
        await asyncio.gather(*tasks)
        await s.stop()

    asyncio.run(main())
    assert order == ["A", "B", "A", "A"]


def test_safe_eval_rejects_code():
    assert safe_eval("2**10") == 1024
    try:
        safe_eval("__import__('os')")
        assert False
    except ValueError:
        pass
