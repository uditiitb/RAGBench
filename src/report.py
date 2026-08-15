"""
report.py
Aggregates per-query result rows into a per-strategy summary table, prints
it, and saves a markdown report plus a quality-vs-latency comparison chart.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from . import config


def summarize(results_df: pd.DataFrame) -> pd.DataFrame:
    agg = results_df.groupby("strategy").agg(
        context_recall=("context_recall", "mean"),
        doc_match_precision=("doc_match_precision", "mean"),
        faithfulness=("faithfulness", "mean"),
        answer_relevancy=("answer_relevancy", "mean"),
        llm_context_precision=("llm_context_precision", "mean"),
        avg_latency_sec=("total_latency_sec", "mean"),
        avg_cost_usd=("cost_usd", "mean"),
        total_cost_usd=("cost_usd", "sum"),
        n_queries=("question_id", "count"),
    ).round(4)
    return agg.sort_values("context_recall", ascending=False)


def save_report(summary_df: pd.DataFrame, results_df: pd.DataFrame, out_dir: str | None = None) -> None:
    out_dir = out_dir or config.RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)

    results_df.to_csv(os.path.join(out_dir, "raw_results.csv"), index=False)
    summary_df.to_csv(os.path.join(out_dir, "summary.csv"))

    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("# RAG Retrieval Strategy Comparison\n\n")
        f.write(f"Corpus: {results_df['question_id'].nunique()} questions, ")
        f.write(f"{results_df['strategy'].nunique()} strategies.\n\n")
        f.write("## Summary\n\n")
        f.write(summary_df.to_markdown())
        f.write("\n\n## Notes\n\n")
        f.write(
            "- `context_recall` and `doc_match_precision` are deterministic, "
            "ground-truth metrics (no LLM judge involved).\n"
            "- `faithfulness`, `answer_relevancy`, and `llm_context_precision` "
            "are LLM-judged and carry some judge variance.\n"
            "- `avg_cost_usd` is per query (retrieval is free; cost comes from "
            "generation + judge calls).\n"
        )

    _plot_quality_vs_latency(summary_df, out_dir)
    _plot_metric_bars(summary_df, out_dir)


def _plot_quality_vs_latency(summary_df: pd.DataFrame, out_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for strategy, row in summary_df.iterrows():
        ax.scatter(row["avg_latency_sec"], row["context_recall"], s=90)
        ax.annotate(strategy, (row["avg_latency_sec"], row["context_recall"]),
                    xytext=(6, 6), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Avg latency per query (s)")
    ax.set_ylabel("Context recall (ground truth)")
    ax.set_title("Retrieval quality vs. latency trade-off")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "quality_vs_latency.png"), dpi=150)
    plt.close(fig)


def _plot_metric_bars(summary_df: pd.DataFrame, out_dir: str) -> None:
    metrics = ["context_recall", "doc_match_precision", "faithfulness", "answer_relevancy"]
    available = [m for m in metrics if m in summary_df.columns]
    fig, ax = plt.subplots(figsize=(9, 5))
    summary_df[available].plot(kind="bar", ax=ax)
    ax.set_ylabel("Score")
    ax.set_title("Metric comparison across retrieval strategies")
    ax.set_xticklabels(summary_df.index, rotation=20, ha="right")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "metric_comparison.png"), dpi=150)
    plt.close(fig)
