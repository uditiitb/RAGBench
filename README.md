# RAGBench — A RAG Retrieval Strategy Evaluation Harness

Most RAG projects ship one retrieval strategy and never measure it against
alternatives. This isn't a RAG app — it's the thing that grades RAG apps:
a harness that runs multiple retrieval strategies over the *same* corpus,
the *same* questions, and the *same* generator, and scores them on
faithfulness, relevancy, retrieval quality, latency, and cost — so you get
an actual comparison table instead of a vibe.

## The five strategies compared

| Strategy | What it does |
|---|---|
| `naive_dense` | Pure semantic search — the baseline everything else is measured against |
| `bm25_only` | Pure keyword search (BM25) — strong on exact terms, weak on paraphrase |
| `hybrid_rrf` | Dense + BM25 fused with Reciprocal Rank Fusion |
| `hybrid_rerank` | Hybrid RRF, then a cross-encoder reranking pass for precision |
| `graphrag_lite` | Entity co-occurrence graph retrieval, backfilled with dense search |

All five read from **one shared index** (embeddings, BM25, and entity graph
are built once), so differences in scores come from retrieval logic, not
incidental re-embedding noise or timing skew.

`graphrag_lite` is a deliberately simplified stand-in for real GraphRAG —
proper-noun co-occurrence instead of LLM-based entity/relationship
extraction and community summarization. It's here to demonstrate the idea
and give it a fair, cheap comparison point, not to claim parity with
Microsoft's GraphRAG.

## The metrics — and why they're split into two families

**Deterministic (no LLM, no judge bias, exactly reproducible):**
- `context_recall` — did retrieval actually find the hand-labeled gold
  passage for this question? Checked by substring match against
  `qa_dataset.json`'s `gold_snippet`, not by asking a model to guess.
  This is the metric that most reliably separates naive vs. hybrid vs.
  graph retrieval, and it costs zero API calls.
- `doc_match_precision` — fraction of retrieved chunks that came from the
  question's actual source document.
- `latency`, `cost` — wall-clock time and token spend per query.

**LLM-judged (qualitative, costs API calls, carries some judge variance):**
- `faithfulness` — the generated answer is broken into atomic claims, and
  each is checked against the retrieved context. Score = fraction
  supported. This is what actually detects hallucination.
- `answer_relevancy` — hypothetical questions are generated from the
  answer and compared (via embedding similarity) to the real question.
  High score = the answer stays on-topic, not just faithful to context.
- `llm_context_precision` — an LLM judge rates each retrieved chunk's
  relevance, a finer-grained signal than `doc_match_precision`.

Reporting these side by side, clearly labeled, matters: most people
building RAG evals lean entirely on LLM-judged numbers and never realize
how much of their "faithfulness score" is judge noise rather than signal.

## The corpus and ground truth

`data/corpus/` contains 8 short factual documents on space exploration
(chosen because the facts are checkable and unambiguous — no reliance on
opinion or ambiguous phrasing). `data/qa_dataset.json` has 24 hand-labeled
questions (3 per document), each with a `gold_doc` and an exact
`gold_snippet` — a verbatim substring from the source document that
supports the answer. Every snippet is checked at build time to actually
exist verbatim in its source file, so ground truth can't silently drift
out of sync with the corpus.

Swap in your own corpus + QA pairs to evaluate retrieval on your actual
domain — the harness doesn't care what the documents are about, only that
`gold_doc` / `gold_snippet` are accurate.

## Project structure

```
ragbench/
├── run_eval.py              # CLI entry point — orchestrates everything
├── requirements.txt
├── .env.example
├── data/
│   ├── corpus/*.md            # 8 source documents
│   └── qa_dataset.json        # 24 hand-labeled Q&A pairs with gold snippets
└── src/
    ├── config.py               # models, pricing constants (edit here)
    ├── corpus_loader.py         # doc-aware overlapping chunking
    ├── index_builder.py         # dense (FAISS) + BM25 + entity graph, built once
    ├── strategies.py            # the 5 retrieval strategies
    ├── generator.py             # Claude call, identical across strategies
    ├── judge.py                 # LLM-as-judge: claim extraction, support checks
    ├── metrics.py                # all scoring logic, deterministic + LLM-judged
    └── report.py                 # aggregation, markdown report, charts
```

## Setup

```bash
cd ragbench
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env: add your ANTHROPIC_API_KEY, check current pricing constants
```

## Running it

```bash
# Full run: all 5 strategies × 24 questions, with LLM-judged metrics
python run_eval.py

# Quick smoke test: 2 strategies, 6 questions, no judge calls (fast, free)
python run_eval.py --strategies naive_dense hybrid_rrf --limit 6 --skip-llm-judge

# Just the strategies you care about
python run_eval.py --strategies naive_dense hybrid_rrf hybrid_rerank

# Change how many chunks each strategy retrieves per question
python run_eval.py --top-k 3
```

Output lands in `results/`:
- `report.md` — the summary table + methodology notes, ready to paste into a writeup
- `summary.csv` / `raw_results.csv` — per-strategy aggregates and per-query raw rows
- `quality_vs_latency.png` — scatter plot of the actual trade-off
- `metric_comparison.png` — bar chart across all metrics and strategies

## Cost awareness

A full run (5 strategies × 24 questions, LLM-judged) makes roughly
`5 × 24 × (1 generation + ~3-5 judge calls)` ≈ 500-700 short API calls.
At Claude Sonnet 5 pricing this typically costs a few cents to low dollars
total — check `.env`'s `PRICE_*` constants against
[Anthropic's current pricing](https://docs.claude.com) before a large run,
and use `--limit` or `--skip-llm-judge` for a cheap smoke test first.

## Extending this

- **Add a strategy**: write a function `(index, query, top_k) -> list[Chunk]`
  in `src/strategies.py` and add it to the `STRATEGIES` dict.
- **Swap corpora**: replace `data/corpus/*.md` and `data/qa_dataset.json`
  with your own domain — just keep the same JSON shape and make sure
  `gold_snippet` is a verbatim substring of the doc.
- **Swap the judge model**: point `CLAUDE_MODEL` in `.env` at a cheaper
  model for judging (Haiku) while keeping a stronger model for generation,
  by splitting the client calls in `generator.py` vs `judge.py`.
- **Persist the index**: `index_builder.py` rebuilds in-memory each run;
  swap `faiss.IndexFlatIP` for `write_index`/`read_index` if the corpus
  is large enough that rebuilding becomes slow.
