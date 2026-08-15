"""
generator.py
Generates an answer from retrieved chunks. Deliberately identical across
every strategy (same model, same system prompt) — the only variable being
measured in this harness is retrieval quality, so generation must be held
constant.
"""

import anthropic
from . import config
from .corpus_loader import Chunk

SYSTEM_PROMPT = """You are a research assistant answering questions using ONLY \
the provided context excerpts. Cite the source document inline as [DocName] \
after each claim. If the context doesn't contain the answer, say so plainly \
instead of guessing. Be concise."""

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def generate_answer(question: str, chunks: list[Chunk]) -> dict:
    """
    Returns {"answer": str, "input_tokens": int, "output_tokens": int}
    """
    context = "\n\n---\n\n".join(f"[{c.doc_name}]\n{c.text}" for c in chunks)
    user_turn = (
        f"Context excerpts:\n\n{context}\n\nQuestion: {question}\n\n"
        "Answer using only the context above, citing [DocName] inline."
    )

    client = _get_client()
    response = client.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=512,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_turn}],
    )

    answer_text = "".join(b.text for b in response.content if b.type == "text")

    return {
        "answer": answer_text,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
    }
