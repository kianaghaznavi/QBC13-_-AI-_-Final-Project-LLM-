"""Build bounded real embedding artifacts for fixtures/v2 (never publish arrays)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assistant.embedder import Embedder, MODEL


def digest(values) -> str:
    h = hashlib.sha256()
    for value in values:
        h.update(str(value).encode("utf-8")); h.update(b"\0")
    return h.hexdigest()


def build(name, ids, texts, out, embedder, batch):
    id_path = out / f"{name}_ids.json"
    vec_path = out / f"{name}_checkpoint.npy"
    ids = [int(x) for x in ids]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name} IDs are not unique")
    if id_path.exists() and vec_path.exists():
        saved_ids = json.loads(id_path.read_text(encoding="utf-8"))
        vectors = np.load(vec_path).astype(np.float32)
        if saved_ids != ids[:len(saved_ids)] or vectors.shape[0] != len(saved_ids):
            raise ValueError(f"{name} checkpoint does not match requested fixture order")
    else:
        saved_ids, vectors = [], None
    for start in range(len(saved_ids), len(ids), batch):
        end = min(len(ids), start + batch)
        part = embedder.embed(texts[start:end])
        if part.ndim != 2 or part.shape[0] != end - start or not np.isfinite(part).all():
            raise ValueError(f"invalid {name} embeddings")
        if vectors is not None and part.shape[1] != vectors.shape[1]:
            raise ValueError("embedding dimensions changed within checkpoint")
        vectors = part if vectors is None else np.concatenate([vectors, part])
        saved_ids = ids[:end]
        np.save(vec_path, vectors)
        id_path.write_text(json.dumps(saved_ids), encoding="utf-8")
        print(json.dumps({"artifact": name, "completed": end, "total": len(ids),
                          "requests": embedder.stats["requests"], "cache_hits": embedder.stats["cache_hits"]}), flush=True)
    if vectors is None:
        vectors = np.empty((0, 0), dtype=np.float32)
    if len(vectors) != len(ids) or len(ids) != len(set(ids)):
        raise ValueError(f"{name} vector/ID mismatch")
    np.save(out / f"{name}_embeddings.npy", vectors)
    return {"count": len(ids), "dimensions": int(vectors.shape[1]) if vectors.ndim == 2 else None,
            "ids_sha256": digest(ids), "finite": bool(np.isfinite(vectors).all())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-requests", type=int, default=8)
    p.add_argument("--fixture", type=Path, default=ROOT / "fixtures/v2")
    a = p.parse_args()
    if a.batch < 1 or a.batch > 64 or a.max_requests < 1:
        p.error("batch must be 1..64 and max-requests must be positive")
    products = pd.read_parquet(a.fixture / "products.parquet")
    reviews = pd.read_parquet(a.fixture / "reviews.parquet")
    if not products.id.is_unique or not reviews.id.is_unique or not reviews.product_id.isin(products.id).all():
        p.error("fixture IDs or product relationships are invalid")
    out = ROOT / "embeddings/artifacts/v2_openai_text_embedding_3_small"
    out.mkdir(parents=True, exist_ok=True)
    embedder = Embedder(model=MODEL, batch_size=a.batch, max_requests=a.max_requests)
    metadata = {
        "model": MODEL, "fixture": "fixtures/v2", "batch_size": a.batch,
        "request_budget_per_invocation": a.max_requests,
        "review_source_sha256": digest(reviews.id.tolist()),
        "product_source_sha256": digest(products.id.tolist()),
        "reviews": build("reviews", reviews.id.tolist(), reviews.text.fillna("").astype(str).tolist(), out, embedder, a.batch),
        "products": build("products", products.id.tolist(), products.title_fa.fillna("").astype(str).tolist(), out, embedder, a.batch),
        "stats": embedder.stats, "real_api": True,
    }
    if metadata["reviews"]["dimensions"] != metadata["products"]["dimensions"]:
        raise ValueError("model dimensions differ between product and review vectors")
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(out), **metadata}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
