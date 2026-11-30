"""Privacy-safe pre-staging audit; reports paths/counts, never matched values."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECRET = re.compile(r"sk-[A-Za-z0-9]{20,}|QBC13_API_KEY\s*=\s*['\"][^$]", re.I)
SKIP_PARTS = {".git", ".venv", "data", "cache", "__pycache__", ".pytest_cache"}
SKIP_FILES = {"qa_gold.csv", "human_review_sheet.csv"}


def main():
    secret_files = []
    scanned = 0
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".py", ".md", ".json", ".txt", ".ipynb"}:
            continue
        if any(part in SKIP_PARTS for part in path.relative_to(ROOT).parts) or path.name in SKIP_FILES:
            continue
        # Only sanitized summary results are eligible for content inspection.
        if "results" in path.relative_to(ROOT).parts and path.name not in {
            "consolidated_evaluation.json", "semantic_search_summary.json", "aggregate.json",
            "cache_benchmark.json", "metadata.json", "summary.json", "status.json",
        }:
            continue
        scanned += 1
        try:
            if SECRET.search(path.read_text(encoding="utf-8", errors="ignore")):
                secret_files.append(path.relative_to(ROOT).as_posix())
        except OSError:
            pass

    try:
        import nbformat
        notebooks = []
        for path in list((ROOT / "notebooks").glob("*.ipynb")) + list((ROOT / "eval").glob("*.ipynb")):
            notebook = nbformat.read(path, as_version=4)
            outputs = [o for cell in notebook.cells if cell.cell_type == "code" for o in cell.get("outputs", [])]
            serialized = [str(o) for o in outputs]
            text_like = [s for s in serialized if re.search(r"body|comment|review_text|Ø|Ù", s, re.I)
                         or len(re.findall(r"[\u0600-\u06ff]", s)) > 200]
            notebooks.append({"path": path.relative_to(ROOT).as_posix(), "output_cells": sum(bool(c.get("outputs")) for c in notebook.cells if c.cell_type == "code"),
                              "output_count": len(outputs), "output_bytes": sum(len(s) for s in serialized),
                              "review_text_like_outputs": len(text_like)})
    except ImportError:
        notebooks = [{"error": "nbformat unavailable"}]

    print({"text_files_scanned": scanned, "potential_secret_files": secret_files,
           "notebook_outputs": notebooks,
           "raw_inputs_excluded_from_scan": sorted(SKIP_FILES)})


if __name__ == "__main__":
    main()
