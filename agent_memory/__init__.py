"""Persistent agentic memory with semantic retrieval and restore/replay/verify decisions."""

from agent_memory.api.auth import AuthError, JwtVerifier, OidcConfig
from agent_memory.authority import CURRENT_OWNER_ONLY, AuthorityBinding
from agent_memory.benchmark import BenchmarkResult, format_benchmark_report, run_benchmark
from agent_memory.benchmarks.harness import (
    BenchmarkDataset,
    BenchmarkHarness,
    HarnessConfig,
    HarnessResult,
)
from agent_memory.clock import ManualClock
from agent_memory.confidence import ConfidenceEvent, ConfidenceLearner, ConfidenceUpdate
from agent_memory.decision import DecisionEngine
from agent_memory.decision_context import DecisionConfig
from agent_memory.entity_extractor import EntityExtractor, ExtractedMemory
from agent_memory.eval import (
    EvalDataset,
    EvalFailure,
    EvalResult,
    format_eval_report,
    run_eval,
    run_eval_suite,
)
from agent_memory.exceptions import (
    AgentMemoryError,
    BackendConnectionError,
    ConfigurationError,
    DecisionError,
    ExtractionError,
    MemoryNotFoundError,
    MemoryStoreError,
    MemoryWriteError,
    RetrievalError,
)
from agent_memory.graph import MemoryEdge, MemoryGraph
from agent_memory.ingestion import IngestionConfig
from agent_memory.knowledge_graph import (
    CompositeExtractionStrategy,
    EntityExtractionStrategy,
    EntityType,
    ExtractionResult,
    GraphBuilder,
    KnowledgeEntity,
    KnowledgeGraph,
    KnowledgeRelation,
    PatternExtractionStrategy,
    RelationType,
    SpacyExtractionStrategy,
)
from agent_memory.logging_config import configure_debug_logging, get_logger
from agent_memory.manager import Memory, MemoryManager
from agent_memory.models import (
    MemoryAction,
    MemoryDecision,
    MemoryEntry,
    MemoryScope,
    MemoryState,
    MemoryType,
    RetrievalResult,
)
from agent_memory.multiagent import IsolationMode, MultiAgentMemory
from agent_memory.paged_memory import PagedContext, PagedMemory
from agent_memory.policy import DecisionPolicy, DefaultPolicy
from agent_memory.retriever import FusionStrategy, LinearFusionStrategy, RRFFusionStrategy
from agent_memory.scoped import MemoryView
from agent_memory.sharded_sqlite_store import ShardedSqliteMemoryStore
from agent_memory.sqlite_store import SqliteMemoryStore
from agent_memory.streaming import ResolveEventKind, ResolveStreamEvent
from agent_memory.supersession import AttributeFact, TurnKind, classify_turn
from agent_memory.tenancy import FixedWindowRateLimiter, Tenant, TenantRegistry

try:
    from agent_memory._version import __version__
except ImportError:
    __version__ = "0.0.0"

__all__ = [
    "BenchmarkDataset",
    "BenchmarkHarness",
    "BenchmarkResult",
    "HarnessConfig",
    "HarnessResult",
    "EntityExtractor",
    "EntityType",
    "ExtractedMemory",
    "AgentMemoryError",
    "BackendConnectionError",
    "CompositeExtractionStrategy",
    "ConfigurationError",
    "DecisionError",
    "ExtractionError",
    "FusionStrategy",
    "LinearFusionStrategy",
    "MemoryNotFoundError",
    "MemoryStoreError",
    "MemoryWriteError",
    "RRFFusionStrategy",
    "RetrievalError",
    "configure_debug_logging",
    "get_logger",
    "EntityExtractionStrategy",
    "ExtractionResult",
    "GraphBuilder",
    "KnowledgeEntity",
    "KnowledgeGraph",
    "KnowledgeRelation",
    "PagedContext",
    "PagedMemory",
    "PatternExtractionStrategy",
    "RelationType",
    "SpacyExtractionStrategy",
    "ConfidenceEvent",
    "ConfidenceLearner",
    "ConfidenceUpdate",
    "DecisionConfig",
    "DecisionEngine",
    "DecisionPolicy",
    "DefaultPolicy",
    "EvalDataset",
    "EvalFailure",
    "EvalResult",
    "IngestionConfig",
    "IsolationMode",
    "Memory",
    "MemoryAction",
    "MemoryDecision",
    "MemoryEdge",
    "MemoryEntry",
    "MemoryGraph",
    "ManualClock",
    "MemoryManager",
    "MemoryScope",
    "MemoryState",
    "MemoryType",
    "MemoryView",
    "MultiAgentMemory",
    "ResolveEventKind",
    "ResolveStreamEvent",
    "RetrievalResult",
    "FixedWindowRateLimiter",
    "ShardedSqliteMemoryStore",
    "SqliteMemoryStore",
    "Tenant",
    "TenantRegistry",
    "AuthError",
    "JwtVerifier",
    "OidcConfig",
    "AttributeFact",
    "AuthorityBinding",
    "CURRENT_OWNER_ONLY",
    "TurnKind",
    "classify_turn",
    "format_benchmark_report",
    "format_eval_report",
    "run_benchmark",
    "run_eval",
    "run_eval_suite",
]
