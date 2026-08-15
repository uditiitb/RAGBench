"""
judge.py
LLM-as-judge helpers for the two qualitative metrics (faithfulness,
answer relevancy). Kept separate from metrics.py so the "ask the model
something" boundary is in one obvious place — useful if you want to swap
in a cheaper/different judge model than the generator model later.

All judge calls request strict, parseable output (a single word or a
JSON list) rather than free text, so scoring doesn't depend on regexing
a paragraph.
"""

import json
import anthropic
from . import config

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def _judge_usage(usage_accum: dict, response) -> None:
    usage_accum["input_tokens"] = usage_accum.get("input_tokens", 0) + response.usage.input_tokens
    usage_accum["output_tokens"] = usage_accum.get("output_tokens", 0) + response.usage.output_tokens


def extract_claims(answer: str, usage_accum: dict) -> list[str]:
    """Break an answer into individual atomic factual claims."""
    prompt = (
        "Break the following answer into a JSON list of short, atomic factual "
        "claims (one fact per item, no citations, no commentary). "
        "Respond with ONLY the JSON list, nothing else.\n\n"
        f"Answer:\n{answer}"
    )
    client = _get_client()
    response = client.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )
    _judge_usage(usage_accum, response)
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        claims = json.loads(text)
        return [str(c) for c in claims] if isinstance(claims, list) else []
    except json.JSONDecodeError:
        return []


def claim_is_supported(claim: str, context: str, usage_accum: dict) -> bool:
    """Yes/no: is this claim supported by the given context?"""
    prompt = (
        "Context:\n" + context + "\n\n"
        f"Claim: {claim}\n\n"
        "Is this claim directly supported by the context above? "
        "Answer with exactly one word: YES or NO."
    )
    client = _get_client()
    response = client.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=8,
        messages=[{"role": "user", "content": prompt}],
    )
    _judge_usage(usage_accum, response)
    text = "".join(b.text for b in response.content if b.type == "text").strip().upper()
    return text.startswith("YES")


def generate_hypothetical_questions(answer: str, n: int, usage_accum: dict) -> list[str]:
    """Generate N questions that this answer would be a good response to."""
    prompt = (
        f"Generate exactly {n} distinct questions that the following answer "
        "would be a good, direct response to. Respond with ONLY a JSON list "
        "of strings, nothing else.\n\n"
        f"Answer:\n{answer}"
    )
    client = _get_client()
    response = client.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )
    _judge_usage(usage_accum, response)
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        questions = json.loads(text)
        return [str(q) for q in questions] if isinstance(questions, list) else []
    except json.JSONDecodeError:
        return []


def chunk_is_relevant(question: str, chunk_text: str, usage_accum: dict) -> bool:
    """Yes/no: is this retrieved chunk actually relevant to answering the question?"""
    prompt = (
        f"Question: {question}\n\nRetrieved passage:\n{chunk_text}\n\n"
        "Is this passage relevant to answering the question? "
        "Answer with exactly one word: YES or NO."
    )
    client = _get_client()
    response = client.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=8,
        messages=[{"role": "user", "content": prompt}],
    )
    _judge_usage(usage_accum, response)
    text = "".join(b.text for b in response.content if b.type == "text").strip().upper()
    return text.startswith("YES")
