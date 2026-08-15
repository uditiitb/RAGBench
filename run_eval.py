"""
run_eval.py
Orchestrates the full evaluation: build the index once, run every
strategy over every question, score each result, and write the
comparison report.

Usage:
    python run_eval.py                        # all strategies, full dataset
    python run_eval.py --strategies naive_dense hybrid_rrf
    python run_eval.py --limit 6               # quick smoke test
    python run_eval.py --skip-llm-judge        # deterministic metrics only, no API calls
    python run_eval.py --top-k 5
"""

import argparse
import json
import time

import pandas as pd
from tqdm import tqdm

from src import config
from src.corpus_loader import load_corpus
from src.index_builder import build_index
from src.strategies import STRATEGIES
from src.generator import generate_answer
from src import metrics
from src import report


def load_qa_dataset(limit: int | None = None) -> list[dict]:
    with open(config.QA_DATASET_PATH) as f:
        data = json.load(f)
    return data[:limit] if limit else data


def run(strategy_names: list[str], top_k: int, limit: int | None, skip_llm_judge: bool) -> pd.DataFrame:
    print("Loading corpus and building shared index (embeddings computed once)...")
    chunks = load_corpus()
    index = build_index(chunks)
    print(f"  {len(chunks)} chunks indexed from {len({c.doc_name for c in chunks})} documents.\n")

    qa_dataset = load_qa_dataset(limit)
    rows = []

    for strategy_name in strategy_names:
        retrieve_fn = STRATEGIES[strategy_name]
        print(f"Running strategy: {strategy_name}")

        for item in tqdm(qa_dataset, desc=strategy_name):
            usage_accum = {"input_tokens": 0, "output_tokens": 0}

            t0 = time.perf_counter()
            retrieved = retrieve_fn(index, item["question"], top_k)
            retrieval_time = time.perf_counter() - t0

            t0 = time.perf_counter()
            gen_result = generate_answer(item["question"], retrieved)
            generation_time = time.perf_counter() - t0

            usage_accum["input_tokens"] += gen_result["input_tokens"]
            usage_accum["output_tokens"] += gen_result["output_tokens"]

            row = {
                "strategy": strategy_name,
                "question_id": item["id"],
                "question": item["question"],
                "answer": gen_result["answer"],
                "retrieval_latency_sec": retrieval_time,
                "generation_latency_sec": generation_time,
                "context_recall": metrics.context_recall(retrieved, item["gold_snippet"]),
                "doc_match_precision": metrics.doc_match_precision(retrieved, item["gold_doc"]),
            }

            if skip_llm_judge:
                row["faithfulness"] = None
                row["answer_relevancy"] = None
                row["llm_context_precision"] = None
            else:
                row["faithfulness"] = metrics.faithfulness(gen_result["answer"], retrieved, usage_accum)
                row["answer_relevancy"] = metrics.answer_relevancy(
                    item["question"], gen_result["answer"], index.embedder, usage_accum
                )
                row["llm_context_precision"] = metrics.llm_context_precision(
                    item["question"], retrieved, usage_accum
                )

            row["total_latency_sec"] = retrieval_time + generation_time
            row["cost_usd"] = metrics.estimate_cost_usd(
                usage_accum["input_tokens"], usage_accum["output_tokens"]
            )
            rows.append(row)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="RAG retrieval strategy evaluation harness")
    parser.add_argument("--strategies", nargs="+", choices=list(STRATEGIES.keys()),
                         default=list(STRATEGIES.keys()))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="Limit number of questions (for a quick run)")
    parser.add_argument("--skip-llm-judge", action="store_true",
                         help="Skip faithfulness/relevancy/llm-precision (no extra API calls)")
    args = parser.parse_args()

    results_df = run(args.strategies, args.top_k, args.limit, args.skip_llm_judge)
    summary_df = report.summarize(results_df)

    print("\n" + "=" * 70)
    print(summary_df.to_string())
    print("=" * 70)

    report.save_report(summary_df, results_df)
    print(f"\nFull report written to {config.RESULTS_DIR}/ "
          f"(report.md, summary.csv, raw_results.csv, quality_vs_latency.png, metric_comparison.png)")


if __name__ == "__main__":
    main()
