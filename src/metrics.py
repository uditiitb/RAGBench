"""
metrics.py
Every metric the harness computes, split honestly into two families:

DETERMINISTIC (no LLM involved, no judge bias, exactly reproducible):
  - context_recall: did retrieval actually find the hand-labeled gold
    passage? Computed by substring match against qa_dataset.json's
    gold_snippet, not by asking a model to guess. This is the metric
    that most directly and reliably separates naive vs. hybrid vs.
    graph retrieval, and it costs zero LLM calls.
  - doc_match_precision: fraction of retrieved chunks that came from the
    question's gold document. A cheap, fast proxy for precision.
  - latency, cost: wall-clock time and token spend per query.

LLM-JUDGED (qualitative, costs API calls, has some judge variance):
  - faithfulness: fraction of the generated answer's claims that are
    actually supported by the retrieved context.
  - answer_relevancy: does the answer address the question asked? Scored
    by generating hypothetical questions from the answer and comparing
    their embedding similarity to the real question.
  - llm_context_precision: like doc_match_precision but judged by an LLM
    reading each chunk, for when "same document" isn't a fine-grained
    enough relevance signal.

Both families are reported side by side in the final table so it's clear
which numbers are ground-truth and which are model opinion.
"""

import re
import numpy as np
from .corpus_loader import Chunk
from . import judge


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


# ---------- Deterministic metrics ----------

def context_recall(retrieved: list[Chunk], gold_snippet: str) -> float:
    """1.0 if any retrieved chunk contains the gold snippet, else 0.0."""
    target = _normalize(gold_snippet)
    for c in retrieved:
        if target in _normalize(c.text):
            return 1.0
    return 0.0


def doc_match_precision(retrieved: list[Chunk], gold_doc: str) -> float:
    """Fraction of retrieved chunks that came from the gold document."""
    if not retrieved:
        return 0.0
    matches = sum(1 for c in retrieved if c.doc_name == gold_doc)
    return matches / len(retrieved)


# ---------- LLM-judged metrics ----------

def faithfulness(answer: str, retrieved: list[Chunk], usage_accum: dict) -> float | None:
    """Fraction of the answer's atomic claims that are supported by context."""
    claims = judge.extract_claims(answer, usage_accum)
    if not claims:
        return None
    context = "\n\n".join(c.text for c in retrieved)
    supported = sum(1 for claim in claims if judge.claim_is_supported(claim, context, usage_accum))
    return supported / len(claims)


def answer_relevancy(question: str, answer: str, embedder, usage_accum: dict, n: int = 3) -> float | None:
    """Mean cosine similarity between the real question and N hypothetical
    questions generated from the answer. High = the answer stays on-topic."""
    hypothetical = judge.generate_hypothetical_questions(answer, n, usage_accum)
    if not hypothetical:
        return None
    q_emb = embedder.encode([question], normalize_embeddings=True)[0]
    h_embs = embedder.encode(hypothetical, normalize_embeddings=True)
    sims = h_embs @ q_emb
    return float(np.mean(sims))


def llm_context_precision(question: str, retrieved: list[Chunk], usage_accum: dict) -> float | None:
    """Fraction of retrieved chunks an LLM judge marks as actually relevant."""
    if not retrieved:
        return None
    relevant = sum(1 for c in retrieved if judge.chunk_is_relevant(question, c.text, usage_accum))
    return relevant / len(retrieved)


# ---------- Cost ----------

def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    from . import config
    return config.estimate_cost_usd(input_tokens, output_tokens)
