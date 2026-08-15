"""
corpus_loader.py
Loads the markdown corpus and splits it into overlapping chunks, each
tagged with its source document name. This is the same doc-aware chunking
approach used across the eval — every chunk knows exactly where it came
from, which is what makes ground-truth context recall possible.
"""

import os
import re
from dataclasses import dataclass
from . import config


@dataclass
class Chunk:
    chunk_id: str
    doc_name: str
    text: str


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _split_words(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(chunk_size - overlap, 1)
    pieces = []
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_size]
        if not piece:
            break
        pieces.append(" ".join(piece))
        if start + chunk_size >= len(words):
            break
    return pieces


def load_corpus(corpus_dir: str | None = None) -> list[Chunk]:
    corpus_dir = corpus_dir or config.CORPUS_DIR
    chunks: list[Chunk] = []

    for fname in sorted(os.listdir(corpus_dir)):
        if not fname.endswith(".md"):
            continue
        path = os.path.join(corpus_dir, fname)
        with open(path, encoding="utf-8") as f:
            raw = f.read()

        # Strip the leading markdown title so it doesn't dominate every chunk
        body = re.sub(r"^#.*\n", "", raw, count=1)
        text = _normalize(body)

        pieces = _split_words(text, config.CHUNK_SIZE_WORDS, config.CHUNK_OVERLAP_WORDS)
        for idx, piece in enumerate(pieces):
            chunks.append(Chunk(chunk_id=f"{fname}::c{idx}", doc_name=fname, text=piece))

    return chunks
