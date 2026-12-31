"""Slim default install + offline first-run contract (#90).

The default install must not pull chromadb/tokenizers, importing the
package must not require them, and the documented quickstart must return
a decision with no network and no model download.
"""

from __future__ import annotations

import builtins
import sys
from pathlib import Path
from unittest import mock

import pytest

from agent_memory import Memory, MemoryAction
from agent_memory.exceptions import ConfigurationError


def test_core_dependencies_exclude_chromadb_and_tokenizers() -> None:
    text = Path("pyproject.toml").read_text()
    core = text.split("dependencies = [", 1)[1].split("]", 1)[0]
    assert "chromadb" not in core
    assert "tokenizers" not in core
    assert "chromadb = [" in text  # available as an extra


def test_chromadb_backend_without_extra_fails_clearly(tmp_path: Path) -> None:
    real_import = builtins.__import__

    def blocked(name: str, *args: object, **kwargs: object) -> object:
        if name == "chromadb" or name.startswith("chromadb."):
            raise ImportError("No module named 'chromadb'")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    with mock.patch.dict(sys.modules, {"chromadb": None}):
        with mock.patch("builtins.__import__", side_effect=blocked):
            with pytest.raises(ConfigurationError, match=r"agent-memory-sdk\[chromadb\]"):
                Memory(persist_dir=tmp_path / "chroma", backend="chromadb")


def test_quickstart_offline_no_download(tmp_path: Path) -> None:
    """Fresh dir, download path rigged to explode: quickstart still decides."""
    import agent_memory.embeddings as embeddings

    embeddings.get_default_embedder.cache_clear()
    with mock.patch(
        "agent_memory.embeddings.get_default_embedder",
        side_effect=AssertionError("auto mode must not load/download a model"),
    ):
        memory = Memory(persist_dir=tmp_path / "mem", enable_embeddings=False)
        memory.remember(
            "How do I reset my password?",
            "Go to Settings, then Security, then Reset Password.",
            type="conversation",
            tags=["auth"],
        )
        decision = memory.resolve("How do I reset my password?")
    assert decision.action == MemoryAction.REPLAY


def test_auto_embedder_never_downloads() -> None:
    """allow_download=False passes local_files_only to the model loader."""
    import agent_memory.embeddings as embeddings

    embeddings.get_default_embedder.cache_clear()
    fake = mock.MagicMock(side_effect=RuntimeError("not in cache"))
    with mock.patch.dict(sys.modules, {"fastembed": mock.MagicMock(TextEmbedding=fake)}):
        assert embeddings.get_default_embedder(allow_download=False) is None
    assert fake.call_args.kwargs["local_files_only"] is True
    embeddings.get_default_embedder.cache_clear()


def test_explicit_download_failure_is_clear() -> None:
    import agent_memory.embeddings as embeddings

    embeddings.get_default_embedder.cache_clear()
    fake = mock.MagicMock(side_effect=OSError("network unreachable"))
    with mock.patch.dict(sys.modules, {"fastembed": mock.MagicMock(TextEmbedding=fake)}):
        with pytest.raises(ConfigurationError, match="enable_embeddings=False"):
            embeddings.get_default_embedder(allow_download=True)
    embeddings.get_default_embedder.cache_clear()


def test_chromadb_extra_caps_tokenizers_below_1() -> None:
    """chromadb's default ONNX embedding calls Tokenizer.enable_truncation(),
    removed in tokenizers 1.0, and chromadb does not cap that transitive
    dependency. The extra (and dev, which exercises it) must keep
    tokenizers<1.0 until chromadb ships a compatible release, or a fresh
    `pip install 'agent-memory-sdk[chromadb]'` breaks on first add."""
    text = Path("pyproject.toml").read_text()
    for extra in ("chromadb", "dev"):
        section = text.split(f"{extra} = [", 1)[1].split("]", 1)[0]
        assert "tokenizers<1.0" in section, f"{extra} extra lost the tokenizers cap"
