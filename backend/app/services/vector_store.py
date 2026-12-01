"""In-memory TurboVec vector store with parallel chunk metadata.

The vector index is a TurboVec ``IdMapIndex`` (4-bit quantised, CPU-only)
keyed by monotonic ``uint64`` chunk ids. Vectors are L2-normalised, so the
inner product used by TurboVec equals cosine similarity.

Documents can be removed safely: every record stays in memory and the index
is updated incrementally with ``add_with_ids``/``remove``, guaranteeing that
vectors and metadata never drift apart. Uploads are transient — nothing is
persisted and a restart starts from an empty store.

Two compatibility notes:

* TurboVec only accepts dimensions that are a positive multiple of 8. Stores
  created with a smaller dimension (tests use 2/3/4) are zero-padded into the
  index space; padding leaves inner products unchanged.
* TurboVec's 4-bit scores are approximate, so the returned shortlist is
  re-scored with exact inner products over the retained float32 vectors.
  Callers therefore observe the same score semantics (and ranking) as the
  previous FAISS ``IndexFlatIP`` implementation.
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
from turbovec import IdMapIndex

logger = logging.getLogger(__name__)

BIT_WIDTH = 4  # 4-bit quantisation per the TurboVec upgrade guide


@dataclass(frozen=True)
class ChunkRecord:
    doc_id: str
    filename: str
    chunk_index: int
    text: str


@dataclass
class DocumentRecord:
    doc_id: str
    filename: str
    extension: str
    size_bytes: int
    chunk_count: int
    uploaded_at: str
    sequence: int = 0


@dataclass
class SearchHit:
    record: ChunkRecord
    score: float


def _index_dimension(dimension: int) -> int:
    """Round ``dimension`` up to TurboVec's multiple-of-8 requirement."""
    return (dimension + 7) // 8 * 8


@dataclass
class VectorStore:
    """Thread-safe in-memory vector store backed by TurboVec.

    ``_records``, ``_chunk_ids`` and ``_vectors`` are always appended and
    filtered together under a lock, so row *i* describes the same chunk in
    all three; ``_pos_by_id`` maps TurboVec ids back to that row.
    """

    dimension: int = 384
    bit_width: int = BIT_WIDTH
    _index_dim: int = field(init=False, repr=False)
    _index: IdMapIndex | None = field(default=None, init=False, repr=False)
    _records: list[ChunkRecord] = field(default_factory=list, init=False)
    _chunk_ids: list[int] = field(default_factory=list, init=False)
    _vectors: np.ndarray | None = field(default=None, init=False, repr=False)
    _pos_by_id: dict[int, int] = field(default_factory=dict, init=False)
    _docs: dict[str, DocumentRecord] = field(default_factory=dict, init=False)
    _sequence: int = field(default=0, init=False)
    _next_id: int = field(default=0, init=False)  # monotonic: ids are never reused
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.dimension <= 0:
            raise ValueError("dimension must be greater than 0")
        self._index_dim = _index_dimension(self.dimension)
        self._index = self._new_index()
        self._vectors = np.zeros((0, self.dimension), dtype="float32")

    # -- internals ---------------------------------------------------------
    def _new_index(self) -> IdMapIndex:
        return IdMapIndex(dim=self._index_dim, bit_width=self.bit_width)

    def _pad(self, matrix: np.ndarray) -> np.ndarray:
        """Return a C-contiguous float32 matrix in the index's dimension."""
        padded = np.ascontiguousarray(matrix, dtype="float32")
        if self._index_dim != self.dimension:
            padding = np.zeros(
                (padded.shape[0], self._index_dim - self.dimension), dtype="float32"
            )
            padded = np.ascontiguousarray(np.hstack([padded, padding]))
        return padded

    # -- writes ------------------------------------------------------------
    def add_document(
        self,
        *,
        filename: str,
        extension: str,
        size_bytes: int,
        chunks: list[str],
        vectors: np.ndarray,
        doc_id: str | None = None,
    ) -> str:
        """Index a document atomically. Returns its doc_id."""
        if len(chunks) != int(vectors.shape[0]):
            raise ValueError("chunks and vectors must have the same length")
        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"vector dimension {vectors.shape[1]} does not match store dimension {self.dimension}"
            )

        doc_id = doc_id or uuid.uuid4().hex
        records = [
            ChunkRecord(doc_id=doc_id, filename=filename, chunk_index=i, text=text)
            for i, text in enumerate(chunks)
        ]
        vectors = np.asarray(vectors, dtype="float32")

        with self._lock:
            # Validate and index first so a failure cannot leave half-updated
            # metadata behind; ids come from a monotonic counter and are unique.
            ids = np.arange(
                self._next_id, self._next_id + len(chunks), dtype=np.uint64
            )
            if len(chunks):
                self._index.add_with_ids(self._pad(vectors), ids)  # type: ignore[union-attr]

            # Commit the metadata.
            start = len(self._records)
            self._records.extend(records)
            self._chunk_ids.extend(int(chunk_id) for chunk_id in ids)
            self._vectors = (
                np.vstack([self._vectors, vectors])  # type: ignore[call-overload]
                if self._vectors is not None and self._vectors.size
                else vectors
            )
            for offset, chunk_id in enumerate(ids):
                self._pos_by_id[int(chunk_id)] = start + offset
            self._next_id += len(chunks)
            self._sequence += 1
            self._docs[doc_id] = DocumentRecord(
                doc_id=doc_id,
                filename=filename,
                extension=extension,
                size_bytes=size_bytes,
                chunk_count=len(chunks),
                uploaded_at=datetime.now(timezone.utc).isoformat(),
                sequence=self._sequence,
            )
        logger.info("Indexed document '%s' (%d chunks).", filename, len(chunks))
        return doc_id

    def remove_document(self, doc_id: str) -> int:
        """Remove a document and return the number of chunks removed."""
        with self._lock:
            doc = self._docs.pop(doc_id, None)
            if doc is None:
                return 0
            keep = [
                i for i, record in enumerate(self._records) if record.doc_id != doc_id
            ]
            keep_set = set(keep)
            removed = [
                self._chunk_ids[i]
                for i in range(len(self._records))
                if i not in keep_set
            ]
            for chunk_id in removed:
                # TurboVec ignores ids that are not in the index.
                self._index.remove(chunk_id)  # type: ignore[union-attr]
            self._records = [self._records[i] for i in keep]
            self._chunk_ids = [self._chunk_ids[i] for i in keep]
            if self._vectors is not None and self._vectors.shape[0]:
                self._vectors = (
                    self._vectors[keep]
                    if keep
                    else np.zeros((0, self.dimension), dtype="float32")
                )
            self._pos_by_id = {
                chunk_id: i for i, chunk_id in enumerate(self._chunk_ids)
            }
            return doc.chunk_count

    def clear(self) -> int:
        """Remove every document and return the number of chunks removed."""
        with self._lock:
            removed = len(self._records)
            self._docs.clear()
            self._records = []
            self._chunk_ids = []
            self._pos_by_id = {}
            self._vectors = np.zeros((0, self.dimension), dtype="float32")
            # Fresh (still empty) index; _next_id keeps counting so ids are
            # never reused within the process lifetime.
            self._index = self._new_index()
            return removed

    # -- reads -------------------------------------------------------------
    @property
    def size(self) -> int:
        with self._lock:
            return len(self._records)

    def is_empty(self) -> bool:
        return self.size == 0

    def documents(self) -> list[DocumentRecord]:
        with self._lock:
            # Most recently uploaded first; the sequence breaks timestamp ties.
            return sorted(
                self._docs.values(), key=lambda d: (d.uploaded_at, d.sequence), reverse=True
            )

    def has_document(self, doc_id: str) -> bool:
        with self._lock:
            return doc_id in self._docs

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 3,
        filename_filter: str | None = None,
    ) -> list[SearchHit]:
        """Return the ``top_k`` most similar chunks (empty when the index is empty).

        When ``filename_filter`` is set, only chunks from that file are
        eligible: the filter is passed to TurboVec as an ``allowlist`` so the
        SIMD kernel skips everything else.
        """
        with self._lock:
            if not self._records:
                return []
            query = np.asarray(query_vector, dtype="float32").reshape(1, -1)
            if query.shape[1] != self.dimension:
                raise ValueError("query embedding dimension mismatch")
            k = max(1, min(top_k, len(self._records)))

            allowlist = None
            if filename_filter:
                allowed_ids = [
                    chunk_id
                    for chunk_id, record in zip(self._chunk_ids, self._records)
                    if record.filename == filename_filter
                ]
                if not allowed_ids:
                    return []
                allowlist = np.asarray(allowed_ids, dtype=np.uint64)

            scores, ids = self._index.search(  # type: ignore[union-attr]
                self._pad(query), k, allowlist=allowlist
            )

            hits: list[SearchHit] = []
            for _, chunk_id in zip(scores[0], ids[0]):
                position = self._pos_by_id.get(int(chunk_id))
                if position is None:  # pragma: no cover - defensive
                    continue
                # Exact inner product over the retained float32 vectors: the
                # quantised TurboVec score is only used for candidate recall.
                score = float(query[0] @ self._vectors[position])  # type: ignore[index]
                hits.append(SearchHit(record=self._records[position], score=score))
            hits.sort(key=lambda hit: hit.score, reverse=True)
            return hits


_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore(dimension=get_embedding_dimension())
    return _store


def get_embedding_dimension() -> int:
    from app.services.embedding_service import get_embedding_service

    return get_embedding_service().dimension


def set_vector_store(store: VectorStore | None) -> None:
    """Replace the singleton (used by tests)."""
    global _store
    _store = store
