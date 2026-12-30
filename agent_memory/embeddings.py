"""Optional embedding support for the SQLite backend.

Installed via the ``semantic`` extra::

    pip install agent-memory-sdk[semantic]

which pulls in ``sqlite-vec`` (vector index inside SQLite) and ``fastembed``
(ONNX embeddings, no torch). Everything here degrades gracefully: if the
extras are missing, the SQLite backend stays lexical-only.

Offline contract (#90): the default ``enable_embeddings="auto"`` never
downloads a model. It only uses an embedding model already in the local
cache; otherwise the backend stays lexical and first run works fully
offline. Downloading happens only on explicit opt-in
(``enable_embeddings=True``), and that path logs one clear line saying what
will download and how to opt out.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import lru_cache

from agent_memory.exceptions import ConfigurationError

log = logging.getLogger("agent_memory.embeddings")

Embedder = Callable[[list[str]], list[list[float]]]

_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"
_ST_MODEL = "all-MiniLM-L6-v2"


def _download_notice(model: str) -> None:
    log.warning(
        "enable_embeddings=True: downloading embedding model %s from "
        "HuggingFace on first use. Set enable_embeddings=False for the "
        "fully offline lexical path.",
        model,
    )


def _load_failure(model: str, exc: Exception, *, allow_download: bool) -> None:
    if allow_download:
        raise ConfigurationError(
            f"Could not download/load embedding model {model} from "
            f"HuggingFace ({exc}). Check network access, or set "
            "enable_embeddings=False for the fully offline lexical path."
        ) from exc
    log.info(
        "No cached embedding model; staying lexical-only (offline). "
        "Pass enable_embeddings=True to download %s explicitly.",
        model,
    )


@lru_cache(maxsize=2)
def get_default_embedder(*, allow_download: bool = False) -> Embedder | None:
    """Embedding callable from whichever optional backend is installed.

    fastembed first, then sentence-transformers. ``allow_download=False``
    (the ``"auto"`` default) uses only a locally cached model — no network
    on first run — and returns ``None`` when none is cached.
    ``allow_download=True`` (explicit ``enable_embeddings=True``) may
    download from HuggingFace and raises ``ConfigurationError`` naming the
    opt-out on failure. Cached so the model loads once.
    """
    try:
        from fastembed import TextEmbedding
    except ImportError:
        TextEmbedding = None  # type: ignore[assignment,misc]

    if TextEmbedding is not None:
        try:
            if allow_download:
                _download_notice(_FASTEMBED_MODEL)
            model = TextEmbedding(_FASTEMBED_MODEL, local_files_only=not allow_download)
        except Exception as exc:  # cache miss / network / corrupt cache
            _load_failure(_FASTEMBED_MODEL, exc, allow_download=allow_download)
            return None

        def _fastembed(texts: list[str]) -> list[list[float]]:
            return [vec.tolist() for vec in model.embed(texts)]

        return _fastembed

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None

    try:
        if allow_download:
            _download_notice(_ST_MODEL)
        st_model = SentenceTransformer(_ST_MODEL, local_files_only=not allow_download)
    except Exception as exc:
        _load_failure(_ST_MODEL, exc, allow_download=allow_download)
        return None

    def _sentence_transformers(texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = st_model.encode(
            texts, normalize_embeddings=True
        ).tolist()
        return vectors

    return _sentence_transformers


def embedding_dimension(embedder: Embedder) -> int:
    """Probe the embedder once to learn its output dimension."""
    return len(embedder(["dimension probe"])[0])
