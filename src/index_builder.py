"""
index_builder.py
Builds every index the retrieval strategies need, exactly once, over the
same set of chunks. This matters for a fair comparison: if each strategy
re-embedded the corpus separately you couldn't be sure differences in
results were caused by retrieval logic rather than incidental
re-embedding noise or timing skew.

Three indexes are built:
  1. Dense: sentence-transformer embeddings in a FAISS flat inner-product
     index (cosine similarity on normalized vectors).
  2. Sparse: BM25 over whitespace-tokenized chunk text.
  3. Entity graph: a lightweight proper-noun co-occurrence graph, used by
     the graphrag_lite strategy. This is a deliberately simplified stand-in
     for real GraphRAG (which uses LLM-based entity/relation extraction and
     community summarization) — good enough to demonstrate the idea and
     compare it fairly against vector-only approaches, not a production
     GraphRAG implementation.
"""

import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from . import config
from .corpus_loader import Chunk

_PROPER_NOUN_RE = re.compile(r"\b([A-Z][a-zA-Z0-9]*(?:\s[A-Z][a-zA-Z0-9]*)*)\b")

# Common sentence-initial / question words that look like proper nouns
# but aren't useful entities — stripped from the front of every candidate
# (not just filtered when they're the whole match) so phrases like
# "The Apollo" collapse to "Apollo" instead of leaking as their own entity.
_LEADING_STOPWORDS = {
    "The", "A", "An", "In", "On", "It", "Its", "This", "That", "As", "Of",
    "For", "With", "Over", "Unlike", "Because", "Both", "Who", "What",
    "When", "Where", "Why", "How", "Which",
}


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def _extract_entities(text: str) -> set[str]:
    found = set()
    for match in _PROPER_NOUN_RE.findall(text):
        words = match.strip().split()
        while words and words[0] in _LEADING_STOPWORDS:
            words = words[1:]
        candidate = " ".join(words)
        if len(candidate) < 3:
            continue
        found.add(candidate)
    return found


@dataclass
class Index:
    chunks: list[Chunk]
    embeddings: np.ndarray
    faiss_index: faiss.IndexFlatIP
    bm25: BM25Okapi
    embedder: SentenceTransformer
    chunk_entities: dict[str, set[str]] = field(default_factory=dict)
    entity_to_chunks: dict[str, set[str]] = field(default_factory=dict)

    def dense_search(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        q_emb = self.embedder.encode([query], normalize_embeddings=True)
        q_emb = np.asarray(q_emb, dtype="float32")
        scores, indices = self.faiss_index.search(q_emb, min(top_k, len(self.chunks)))
        return [
            (self.chunks[i], float(s)) for s, i in zip(scores[0], indices[0]) if i != -1
        ]

    def bm25_search(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        scores = self.bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in ranked]

    def graph_search(self, query: str, top_k: int) -> list[tuple[Chunk, int]]:
        """Chunks ranked by number of shared entities with the query."""
        query_entities = _extract_entities(query)
        if not query_entities:
            return []
        hit_counts: dict[str, int] = defaultdict(int)
        for entity in query_entities:
            for chunk_id in self.entity_to_chunks.get(entity, set()):
                hit_counts[chunk_id] += 1
        ranked_ids = sorted(hit_counts, key=lambda cid: hit_counts[cid], reverse=True)[:top_k]
        id_to_chunk = {c.chunk_id: c for c in self.chunks}
        return [(id_to_chunk[cid], hit_counts[cid]) for cid in ranked_ids]


def build_index(chunks: list[Chunk]) -> Index:
    embedder = SentenceTransformer(config.EMBEDDING_MODEL)
    texts = [c.text for c in chunks]

    embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embeddings = np.asarray(embeddings, dtype="float32")

    faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
    faiss_index.add(embeddings)

    bm25 = BM25Okapi([_tokenize(t) for t in texts])

    chunk_entities: dict[str, set[str]] = {}
    entity_to_chunks: dict[str, set[str]] = defaultdict(set)
    for c in chunks:
        entities = _extract_entities(c.text)
        chunk_entities[c.chunk_id] = entities
        for e in entities:
            entity_to_chunks[e].add(c.chunk_id)

    return Index(
        chunks=chunks,
        embeddings=embeddings,
        faiss_index=faiss_index,
        bm25=bm25,
        embedder=embedder,
        chunk_entities=chunk_entities,
        entity_to_chunks=dict(entity_to_chunks),
    )
