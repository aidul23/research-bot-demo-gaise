"""
FAISS-based long-term memory for ResearchBot demo.

Stores research findings with OpenAI embeddings and supports similarity
search to avoid redundant API calls (cost optimization demo).
"""

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import config
from utils.logger import logger

# Lazy imports for optional heavy dependencies
_faiss = None
_OpenAIEmbeddings = None


def _get_faiss():
    global _faiss
    if _faiss is None:
        import faiss as f
        _faiss = f
    return _faiss


def _get_embeddings():
    global _OpenAIEmbeddings
    if _OpenAIEmbeddings is None:
        from langchain_openai import OpenAIEmbeddings
        _OpenAIEmbeddings = OpenAIEmbeddings(
            model=config.EMBEDDING_MODEL,
            openai_api_key=config.get_openai_api_key(),
        )
    return _OpenAIEmbeddings


@dataclass
class MemoryEntry:
    """Single stored research result."""

    query: str
    answer: str
    sources: List[str]
    timestamp: str
    embedding_id: int = -1


@dataclass
class SearchResult:
    """Similarity search result with score."""

    entry: MemoryEntry
    similarity: float


class VectorStore:
    """
    FAISS vector store with OpenAI text-embedding-3-small embeddings.

    Persists index and metadata to disk between sessions.
    Pre-load with sample data for cold-start-free demos.
    """

    EMBEDDING_DIM = 1536  # text-embedding-3-small dimension

    def __init__(self, persist_path: Optional[str] = None):
        self.persist_path = persist_path or config.VECTOR_STORE_PATH
        self.metadata_path = self.persist_path + "_meta.json"
        self._entries: List[MemoryEntry] = []
        self._index = None
        self._embeddings = None
        self._cache_hits = 0
        self._cache_misses = 0
        self._load_or_create()

    def _load_or_create(self) -> None:
        faiss = _get_faiss()
        os.makedirs(os.path.dirname(self.persist_path) or ".", exist_ok=True)

        if os.path.exists(self.persist_path) and os.path.exists(self.metadata_path):
            self._index = faiss.read_index(self.persist_path)
            with open(self.metadata_path, "r") as f:
                data = json.load(f)
            self._entries = [MemoryEntry(**e) for e in data.get("entries", [])]
            self._cache_hits = data.get("cache_hits", 0)
            self._cache_misses = data.get("cache_misses", 0)
            logger.info("vector_store", f"Loaded {len(self._entries)} entries from disk")
        else:
            self._index = faiss.IndexFlatIP(self.EMBEDDING_DIM)  # Inner product (cosine after norm)
            self._seed_sample_data()

    def _seed_sample_data(self) -> None:
        """Pre-load sample research results for demo cold start."""
        samples = [
            {
                "query": "What is transformer architecture in AI?",
                "answer": (
                    "The transformer architecture, introduced in 'Attention Is All You Need' (2017), "
                    "uses self-attention mechanisms instead of recurrence. Key components include "
                    "multi-head attention, positional encoding, and feed-forward layers. "
                    "It powers models like GPT, BERT, and modern LLMs."
                ),
                "sources": ["arXiv:1706.03762", "Wikipedia: Transformer (machine learning model)"],
            },
            {
                "query": "Tell me about quantum computing",
                "answer": (
                    "Quantum computing uses quantum bits (qubits) that exploit superposition and "
                    "entanglement to perform computations. Unlike classical bits (0 or 1), qubits "
                    "can exist in multiple states simultaneously, enabling potential speedups for "
                    "specific problems like factorization and optimization."
                ),
                "sources": ["Wikipedia: Quantum computing"],
            },
            {
                "query": "Compare gradient descent and Adam optimizer",
                "answer": (
                    "Gradient descent updates parameters using the negative gradient with a fixed "
                    "learning rate. Adam (Adaptive Moment Estimation) combines momentum and adaptive "
                    "learning rates per parameter, typically converging faster and handling sparse "
                    "gradients better than vanilla SGD."
                ),
                "sources": ["arXiv:1412.6980", "Wikipedia: Stochastic gradient descent"],
            },
        ]
        for sample in samples:
            try:
                self.add(
                    query=sample["query"],
                    answer=sample["answer"],
                    sources=sample["sources"],
                )
            except Exception as e:
                logger.warning("vector_store", f"Could not seed sample: {e}")

    def _embed(self, text: str) -> np.ndarray:
        if self._embeddings is None:
            self._embeddings = _get_embeddings()
        vector = self._embeddings.embed_query(text)
        arr = np.array(vector, dtype=np.float32).reshape(1, -1)
        # L2 normalize for cosine similarity via inner product
        faiss = _get_faiss()
        faiss.normalize_L2(arr)
        return arr

    def add(
        self,
        query: str,
        answer: str,
        sources: Optional[List[str]] = None,
    ) -> MemoryEntry:
        """Store a research finding with its embedding."""
        faiss = _get_faiss()
        embedding = self._embed(query)
        entry = MemoryEntry(
            query=query,
            answer=answer,
            sources=sources or [],
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            embedding_id=len(self._entries),
        )
        self._index.add(embedding)
        self._entries.append(entry)
        self._persist()
        logger.info("vector_store", f"Stored result for: {query[:60]}...")
        return entry

    def search(self, query: str, top_k: int = 3) -> List[SearchResult]:
        """Return top-k similar past results."""
        if not self._entries:
            self._cache_misses += 1
            return []

        embedding = self._embed(query)
        k = min(top_k, len(self._entries))
        scores, indices = self._index.search(embedding, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._entries):
                continue
            results.append(SearchResult(entry=self._entries[idx], similarity=float(score)))

        return results

    def get_cached_answer(
        self, query: str, similarity_threshold: float = 0.85
    ) -> Optional[Tuple[str, float]]:
        """
        Check if a highly similar past query exists.

        Returns (answer, similarity) or None — used for cost optimization demo.
        """
        results = self.search(query, top_k=1)
        if results and results[0].similarity >= similarity_threshold:
            self._cache_hits += 1
            sim = results[0].similarity
            logger.memory_hit(query, sim, cost_saved=0.015)
            return results[0].entry.answer, sim
        self._cache_misses += 1
        return None

    @property
    def size(self) -> int:
        return len(self._entries)

    @property
    def cache_hit_rate(self) -> float:
        total = self._cache_hits + self._cache_misses
        if total == 0:
            return 0.0
        return round(self._cache_hits / total * 100, 1)

    def _persist(self) -> None:
        faiss = _get_faiss()
        faiss.write_index(self._index, self.persist_path)
        with open(self.metadata_path, "w") as f:
            json.dump(
                {
                    "entries": [asdict(e) for e in self._entries],
                    "cache_hits": self._cache_hits,
                    "cache_misses": self._cache_misses,
                },
                f,
                indent=2,
            )

    def stats(self) -> Dict[str, Any]:
        return {
            "size": self.size,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "cache_hit_rate_pct": self.cache_hit_rate,
        }


# Session singleton
_vector_store: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store
