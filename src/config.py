"""
config.py
Central configuration: model names and pricing, all overridable via .env.
Pricing lives here (not hardcoded in metrics.py) because it changes over
time and shouldn't require touching evaluation logic to update.
"""

import os
from dotenv import load_dotenv

load_dotenv()

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# USD per million tokens. Verify against https://docs.claude.com before
# trusting cost numbers in a published report — these change over time.
PRICE_INPUT_PER_MTOK = float(os.getenv("PRICE_INPUT_PER_MTOK", "2.00"))
PRICE_OUTPUT_PER_MTOK = float(os.getenv("PRICE_OUTPUT_PER_MTOK", "10.00"))

CORPUS_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "corpus")
QA_DATASET_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "qa_dataset.json")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

CHUNK_SIZE_WORDS = 120
CHUNK_OVERLAP_WORDS = 20


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens / 1_000_000) * PRICE_INPUT_PER_MTOK + (
        output_tokens / 1_000_000
    ) * PRICE_OUTPUT_PER_MTOK
