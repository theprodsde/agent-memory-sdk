"""Zero-case eval must fail loudly (follow-up to #106); failures typed."""

import json

import pytest

from agent_memory.cli import main
from agent_memory.eval import EvalDataset, EvalFailure


def _write(tmp_path, name, cases):
    path = tmp_path / name
    path.write_text(json.dumps({"name": name, "memories": [], "cases": cases}))
    return path


def test_zero_case_dataset_load_refused(tmp_path):
    with pytest.raises(ValueError, match="no cases"):
        EvalDataset.load(_write(tmp_path, "empty.json", []))


def _run_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["agent-memory", "--data-dir", str(tmp_path / "db"), "eval",
         "--datasets", str(tmp_path)],
    )
    with pytest.raises(SystemExit) as exit_info:
        main()
    return exit_info.value.code


def test_cli_eval_zero_case_exits_1(tmp_path, monkeypatch):
    _write(tmp_path, "empty.json", [])
    assert _run_cli(tmp_path, monkeypatch) == 1


def test_cli_eval_mixed_empty_and_passing_exits_1(tmp_path, monkeypatch):
    _write(tmp_path, "empty.json", [])
    _write(tmp_path, "ok.json", [{"query": "weather?", "expected_action": "none"}])
    assert _run_cli(tmp_path, monkeypatch) == 1


def test_eval_failure_is_plain_dict_at_runtime():
    failure: EvalFailure = {
        "query": "refund window?", "expected": "replay", "actual": "none",
        "confidence": 0.1, "reasons": ["no_match"],
    }
    assert json.loads(json.dumps(failure))["expected"] == "replay"
