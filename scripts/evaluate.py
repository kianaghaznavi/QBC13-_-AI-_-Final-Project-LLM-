"""Unified DigiSmart evaluation entrypoint; offline is the safe default."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    command = [sys.executable, *map(str, args)]
    print("RUN:", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("offline", "live"), default="offline")
    p.add_argument("--max-qa-cases", type=int, default=3)
    if p.parse_args().mode == "offline":
        args = p.parse_args()
        run("-m", "pytest", "-q")
        run("scripts/prepare_eval_fixture_v2.py")
        run("scripts/evaluate_product_statistics.py")
        run("scripts/run_gold_qa_live.py", "--self-test")
        run("scripts/run_retrieval_live.py", "--self-test")
        run("scripts/evaluate_saved_retrieval.py", "--retrieval-dir",
            "eval/results/retrieval_live_20261130_214320_d0508")
        run("scripts/run_retrieval_cached_eval.py")
        run("scripts/run_semantic_search_eval.py")
        run("scripts/create_eval_charts.py")
        run("scripts/aggregate_saved_evaluations.py")
        print("Offline mode completed; no API client was initialized and API calls=0.", flush=True)
        return
    args = p.parse_args()
    if not os.getenv("QBC13_API_KEY"):
        p.error("QBC13_API_KEY is unavailable; live mode stopped before any request")
    if not 1 <= args.max_qa_cases <= 5:
        p.error("--max-qa-cases must be 1..5")
    print("LIVE call ceilings: embeddings build 8 + retrieval 12 + QA embeddings 8 + generation/judge 2*cases; maximum 38.", flush=True)
    run("scripts/build_fixture_v2_embeddings.py", "--batch", 32, "--max-requests", 8)
    run("scripts/run_retrieval_live.py", "--fixture", "fixtures/v2", "--batch", 16, "--max-requests", 12)
    run("scripts/run_rag_qa_live.py", "--max-cases", args.max_qa_cases, "--embedding-requests", 8)


if __name__ == "__main__":
    main()
