"""Create versioned search/retrieval charts from saved aggregate metrics."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval/results"
PLOTS = ROOT / "eval/plots"


def main():
    search = json.loads((RESULTS / "semantic_search_summary.json").read_text(encoding="utf-8"))
    retrieval = json.loads((RESULTS / "retrieval_v2_cached/aggregate.json").read_text(encoding="utf-8"))
    PLOTS.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["Filter violations", "Exceptions"]
    values = [int(search["filter_violations"]), int(search["exceptions"])]
    bars = ax.bar(labels, values, color=["#4c8c72", "#607d8b"])
    ax.set_ylim(0, max(1, max(values) + 1)); ax.set_ylabel("Cases")
    ax.set_title(f"Persian product search checks (n={search['cases']})")
    for bar, value in zip(bars, values):
        ax.annotate(str(value), (bar.get_x() + bar.get_width()/2, value), xytext=(0, 4),
                    textcoords="offset points", ha="center")
    fig.tight_layout(); fig.savefig(PLOTS / "search_checks_v2.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    value = float(search["resolution_accuracy"])
    ax.bar(["Resolution accuracy"], [value], color="#4c8c72")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Accuracy")
    ax.set_title(f"Machine-derived product resolution (n={search['resolution_cases']})")
    ax.annotate(f"{value:.3f}", (0, value), xytext=(0, 5), textcoords="offset points", ha="center")
    fig.tight_layout(); fig.savefig(PLOTS / "resolution_accuracy_v2.png", dpi=160); plt.close(fig)

    bm25 = next(row for row in retrieval["results"] if row["method"] == "bm25")
    fig, ax = plt.subplots(figsize=(6, 4))
    keys = ["Recall@5", "Recall@10"]
    vals = [float(bm25[key]) for key in keys]
    bars = ax.bar(keys, vals, color="#607d8b")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Recall")
    ax.set_title(f"v2 BM25 source recovery (n={retrieval['queries']}; pool mean={retrieval['mean_candidate_pool']:.2f})")
    for bar, value in zip(bars, vals):
        ax.annotate(f"{value:.3f}", (bar.get_x()+bar.get_width()/2, value), xytext=(0, 5),
                    textcoords="offset points", ha="center")
    fig.tight_layout(); fig.savefig(PLOTS / "retrieval_v2_bm25.png", dpi=160); plt.close(fig)
    print(json.dumps({"charts": ["search_checks_v2.png", "resolution_accuracy_v2.png", "retrieval_v2_bm25.png"],
                      "source": "eval/results/semantic_search_summary.json and retrieval_v2_cached/aggregate.json",
                      "api_calls": 0}))


if __name__ == "__main__":
    main()
