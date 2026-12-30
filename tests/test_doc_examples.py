"""Documentation examples must stay valid and runnable.

Every ```python block in README/docs must at least parse. The
self-contained core examples (README quickstart, getting-started,
core-contracts) are executed in a temp dir so API-contract drift
breaks CI instead of a new user's first run.
"""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOC_FILES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
BLOCK_RE = re.compile(r"```python\n(.*?)```", re.S)
MERMAID_RE = re.compile(r"```mermaid\n(.*?)```", re.S)


def _blocks(path):
    return BLOCK_RE.findall(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", DOC_FILES, ids=lambda p: p.name)
def test_python_blocks_parse(path):
    for i, block in enumerate(_blocks(path)):
        try:
            ast.parse(block)
        except SyntaxError as exc:  # pragma: no cover - failure message
            pytest.fail(f"{path.name} python block {i} does not parse: {exc}")


# Blocks that are complete programs against the frozen core API.
# (file, block index) — indices pinned so a docs edit that reorders
# blocks fails loudly here instead of silently skipping coverage.
EXECUTABLE = [
    ("README.md", 0),
    ("docs/getting-started.md", 0),
    ("docs/core-contracts.md", 0),
]


@pytest.mark.parametrize("rel,index", EXECUTABLE)
def test_core_doc_examples_run(rel, index, tmp_path, monkeypatch):
    blocks = _blocks(ROOT / rel)
    assert index < len(blocks), f"{rel} lost python block {index}"
    monkeypatch.chdir(tmp_path)
    # Docs assume the reader's own LLM call / query; stub those names.
    env = {
        "__name__": "__main__",
        "call_llm": lambda q, **kw: "stub answer",
        "revalidate_or_regenerate": lambda d: "stub answer",
        "user_query": "How do I reset my password?",
        "query": "How do I reset my password?",
    }
    exec(compile(blocks[index], f"{rel}:{index}", "exec"), env)


@pytest.mark.parametrize("path", DOC_FILES, ids=lambda p: p.name)
def test_mermaid_blocks_render_on_github(path):
    """GitHub Mermaid does not treat a literal backslash-n as a line
    break; labels must use <br/> (and be quoted when they contain
    specials). Regression guard for the raw/unrendered diagrams."""
    for i, block in enumerate(MERMAID_RE.findall(path.read_text(encoding="utf-8"))):
        assert r"\n" not in block, (
            f"{path.name} mermaid block {i} contains a literal \\n; "
            "use <br/> inside a quoted label instead"
        )
