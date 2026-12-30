"""Core API freeze contract (docs/stability.md).

These lists are the contract, not a snapshot for its own sake: every
top-level export is classified frozen / supported / experimental, and a
new export fails here until it is classified in docs/stability.md too.
Removing or renaming a frozen name must fail here — that is the point of
the freeze. Changing a tier is a deliberate policy change: update this
file and docs/stability.md in the same PR and say why in the changelog.
"""

from __future__ import annotations

from pathlib import Path

import agent_memory
from agent_memory import (
    AgentMemoryError,
    Memory,
    MemoryAction,
    MemoryManager,
    MemoryScope,
    MemoryState,
    MemoryStoreError,
    MemoryType,
    SqliteMemoryStore,
)
from agent_memory.store import MemoryStore

FROZEN_CORE = frozenset(
    {
        "Memory",
        "MemoryManager",
        "MemoryView",
        "MemoryEntry",
        "MemoryDecision",
        "RetrievalResult",
        "MemoryAction",
        "MemoryType",
        "MemoryScope",
        "MemoryState",
        "SqliteMemoryStore",
        "DecisionPolicy",
        "DefaultPolicy",
        "DecisionConfig",
        "IngestionConfig",
        "AgentMemoryError",
        "BackendConnectionError",
        "ConfigurationError",
        "DecisionError",
        "ExtractionError",
        "MemoryNotFoundError",
        "MemoryStoreError",
        "MemoryWriteError",
        "RetrievalError",
    }
)

SUPPORTED = frozenset(
    {
        "DecisionEngine",
        "ManualClock",
        "configure_debug_logging",
        "get_logger",
        "EntityExtractor",
        "ExtractedMemory",
        "ConfidenceEvent",
        "ConfidenceLearner",
        "ConfidenceUpdate",
        "FusionStrategy",
        "LinearFusionStrategy",
        "RRFFusionStrategy",
        "AuthorityBinding",
        "CURRENT_OWNER_ONLY",
        "AttributeFact",
        "TurnKind",
        "classify_turn",
        "Tenant",
        "TenantRegistry",
        "FixedWindowRateLimiter",
        "AuthError",
        "JwtVerifier",
        "OidcConfig",
        "EvalDataset",
        "EvalFailure",
        "EvalResult",
        "format_eval_report",
        "run_eval",
        "run_eval_suite",
        "BenchmarkDataset",
        "BenchmarkHarness",
        "BenchmarkResult",
        "HarnessConfig",
        "HarnessResult",
        "format_benchmark_report",
        "run_benchmark",
    }
)

EXPERIMENTAL = frozenset(
    {
        # Graph / knowledge graph
        "MemoryEdge",
        "MemoryGraph",
        "KnowledgeGraph",
        "KnowledgeEntity",
        "KnowledgeRelation",
        "GraphBuilder",
        "EntityType",
        "RelationType",
        "EntityExtractionStrategy",
        "CompositeExtractionStrategy",
        "PatternExtractionStrategy",
        "SpacyExtractionStrategy",
        "ExtractionResult",
        # Multi-agent, streaming, paged memory
        "MultiAgentMemory",
        "IsolationMode",
        "ResolveEventKind",
        "ResolveStreamEvent",
        "PagedMemory",
        "PagedContext",
        # Non-default backend exported at top level
        "ShardedSqliteMemoryStore",
    }
)

FROZEN_MEMORY_METHODS = (
    "remember",
    "aremember",
    "resolve",
    "aresolve",
    "get",
    "aget",
    "list",
    "alist",
    "forget",
    "aforget",
    "forget_where",
    "aforget_where",
    "supersede",
    "history",
    "archive",
    "aarchive",
    "cleanup",
    "acleanup",
    "stats",
    "astats",
    "scoped",
    "format_restore_context",
    "format_verify_context",
)


def test_every_top_level_export_is_classified_exactly_once() -> None:
    exported = agent_memory.__all__
    assert len(exported) == len(set(exported)), "duplicate names in __all__"
    # Tiers are disjoint: an experimental name is never also frozen core.
    assert not (FROZEN_CORE & SUPPORTED)
    assert not (FROZEN_CORE & EXPERIMENTAL)
    assert not (SUPPORTED & EXPERIMENTAL)
    unclassified = set(exported) - FROZEN_CORE - SUPPORTED - EXPERIMENTAL
    missing = (FROZEN_CORE | SUPPORTED | EXPERIMENTAL) - set(exported)
    assert not unclassified, (
        f"new top-level exports need a stability tier in docs/stability.md "
        f"and this test: {sorted(unclassified)}"
    )
    assert not missing, f"classified exports no longer exported: {sorted(missing)}"


def test_frozen_core_exports_exist() -> None:
    for name in sorted(FROZEN_CORE):
        assert hasattr(agent_memory, name), f"frozen core export missing: {name}"
    assert isinstance(agent_memory.__version__, str)
    assert agent_memory.__version__


def test_memory_manager_is_permanent_alias() -> None:
    assert MemoryManager is Memory


def test_frozen_memory_methods_exist() -> None:
    for method in FROZEN_MEMORY_METHODS:
        assert callable(getattr(Memory, method, None)), f"Memory.{method} missing"


def test_frozen_enum_values() -> None:
    assert {member.value for member in MemoryAction} == {
        "replay",
        "restore",
        "verify",
        "none",
    }
    assert {member.value for member in MemoryType} == {
        "conversation",
        "fact",
        "workflow",
        "tool_output",
        "document",
        "summary",
        "code",
        "preference",
    }
    assert {member.value for member in MemoryScope} == {
        "session",
        "user",
        "project",
        "workspace",
        "team",
        "global",
    }
    assert {member.value for member in MemoryState} == {
        "active",
        "archived",
        "expired",
        "deleted",
        "superseded",
    }


def test_exception_hierarchy_is_frozen() -> None:
    for name in FROZEN_CORE:
        obj = getattr(agent_memory, name)
        if isinstance(obj, type) and issubclass(obj, Exception):
            assert issubclass(obj, AgentMemoryError), name
    assert issubclass(agent_memory.MemoryNotFoundError, MemoryStoreError)
    assert issubclass(agent_memory.MemoryWriteError, MemoryStoreError)


def test_memory_store_interface_is_frozen() -> None:
    # The custom-store contract lives at agent_memory.store.MemoryStore;
    # adding an abstract method would break every third-party store.
    assert MemoryStore.__abstractmethods__ == frozenset(
        {
            "store",
            "get",
            "update",
            "delete",
            "list_all",
            "search",
            "keyword_search",
            "count",
        }
    )
    assert issubclass(SqliteMemoryStore, MemoryStore)


def test_frozen_model_fields_exist() -> None:
    entry_fields = set(agent_memory.MemoryEntry.model_fields)
    assert {
        "id",
        "query",
        "response",
        "content",
        "type",
        "scope",
        "metadata",
        "tags",
        "confidence",
        "created_at",
        "updated_at",
        "state",
        "valid_from",
        "valid_until",
        "supersedes",
        "superseded_by",
    } <= entry_fields
    decision_fields = set(agent_memory.MemoryDecision.model_fields)
    assert {
        "action",
        "query",
        "confidence",
        "response",
        "memory",
        "context",
        "diagnostic_context",
        "reason",
        "reasons",
        "scores",
    } <= decision_fields


def test_stability_doc_classifies_every_export() -> None:
    doc = (Path(__file__).resolve().parents[1] / "docs" / "stability.md").read_text(
        encoding="utf-8"
    )
    undocumented = [name for name in agent_memory.__all__ if f"`{name}`" not in doc]
    assert not undocumented, (
        f"exports missing from docs/stability.md tiers: {sorted(undocumented)}"
    )
