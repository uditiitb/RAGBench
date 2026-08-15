"""
strategies.py
Five retrieval strategies under one interface: retrieve(index, query, top_k)
-> list[Chunk]. Every strategy reads from the same prebuilt Index, so
differences in results come only from retrieval logic, not incidental
indexing differences.
"""

import os
from .corpus_loader import Chunk
from .index_builder import Index

try:
    from sentence_transformers import CrossEncoder
except ImportError:  # pragma: no cover
    CrossEncoder = None

_reranker_cache = {}


def _get_reranker():
    if "model" not in _reranker_cache:
        model_name = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        _reranker_cache["model"] = CrossEncoder(model_name) if CrossEncoder else None
    return _reranker_cache["model"]


def naive_dense(index: Index, query: str, top_k: int = 5) -> list[Chunk]:
    """Pure semantic search. The baseline every other strategy is measured against."""
    results = index.dense_search(query, top_k)
    return [c for c, _ in results]


def bm25_only(index: Index, query: str, top_k: int = 5) -> list[Chunk]:
    """Pure keyword search. Strong on exact terms, weak on paraphrase."""
    results = index.bm25_search(query, top_k)
    return [c for c, _ in results]


def _reciprocal_rank_fusion(ranked_lists: list[list[Chunk]], k: int = 60) -> list[Chunk]:
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank + 1)
            by_id[chunk.chunk_id] = chunk
    fused_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [by_id[cid] for cid in fused_ids]


def hybrid_rrf(index: Index, query: str, top_k: int = 5, candidate_pool: int = 20) -> list[Chunk]:
    """Dense + BM25, fused with Reciprocal Rank Fusion."""
    dense = [c for c, _ in index.dense_search(query, candidate_pool)]
    sparse = [c for c, _ in index.bm25_search(query, candidate_pool)]
    fused = _reciprocal_rank_fusion([dense, sparse])
    return fused[:top_k]


def hybrid_rerank(index: Index, query: str, top_k: int = 5, candidate_pool: int = 20) -> list[Chunk]:
    """Hybrid RRF fusion, then a cross-encoder reranking pass for precision."""
    fused = hybrid_rrf(index, query, top_k=candidate_pool, candidate_pool=candidate_pool)
    reranker = _get_reranker()
    if not reranker or not fused:
        return fused[:top_k]
    pairs = [(query, c.text) for c in fused]
    scores = reranker.predict(pairs)
    ranked = [c for _, c in sorted(zip(scores, fused), key=lambda x: x[0], reverse=True)]
    return ranked[:top_k]


def graphrag_lite(index: Index, query: str, top_k: int = 5, candidate_pool: int = 20) -> list[Chunk]:
    """
    Entity-graph hits first (chunks sharing proper nouns with the query),
    backfilled with dense search results to reach top_k. A simplified
    approximation of GraphRAG's entity-centric retrieval, not the full
    LLM-based entity/relationship extraction and community summarization
    that production GraphRAG systems use.
    """
    graph_hits = [c for c, _ in index.graph_search(query, candidate_pool)]
    if len(graph_hits) >= top_k:
        return graph_hits[:top_k]

    dense_hits = [c for c, _ in index.dense_search(query, candidate_pool)]
    seen = {c.chunk_id for c in graph_hits}
    for c in dense_hits:
        if c.chunk_id not in seen:
            graph_hits.append(c)
            seen.add(c.chunk_id)
        if len(graph_hits) >= top_k:
            break
    return graph_hits[:top_k]


STRATEGIES = {
    "naive_dense": naive_dense,
    "bm25_only": bm25_only,
    "hybrid_rrf": hybrid_rrf,
    "hybrid_rerank": hybrid_rerank,
    "graphrag_lite": graphrag_lite,
}
