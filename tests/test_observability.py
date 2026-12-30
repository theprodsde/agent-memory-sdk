import logging

from agent_memory import Memory
from agent_memory.observability import query_fingerprint, span


def test_fingerprint_has_no_content():
    fp = query_fingerprint("my secret password is hunter2")
    assert "hunter2" not in fp and "secret" not in fp
    assert fp.startswith("len=29 sha=")


def test_span_noop_without_otel():
    with span("agent_memory.decide", {"mode": "auto", "query": "secret"}):
        pass


def test_decide_logs_do_not_leak_query(caplog, tmp_path):
    mem = Memory(persist_dir=tmp_path / "mem")
    mem.remember("What is the wifi password?", "hunter2-secret-value")
    with caplog.at_level(logging.DEBUG, logger="agent_memory"):
        mem.resolve("What is the wifi password?")
    assert "wifi password" not in caplog.text
    assert "hunter2" not in caplog.text
