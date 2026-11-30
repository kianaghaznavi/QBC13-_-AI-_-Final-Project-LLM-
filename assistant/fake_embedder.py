"""DEVELOPMENT ONLY deterministic hash-vector embedder; never a real embedding model."""
import hashlib
import numpy as np

class FakeEmbedder:
    development_only = True
    def __init__(self, dimensions=64): self.dimensions = dimensions
    def embed(self, texts):
        out=[]
        for text in texts:
            seed=int.from_bytes(hashlib.sha256(str(text).encode('utf-8')).digest()[:8], 'little')
            rng=np.random.default_rng(seed); v=rng.standard_normal(self.dimensions).astype(np.float32)
            v/=max(float(np.linalg.norm(v)),1e-12); out.append(v)
        return np.stack(out) if out else np.empty((0,self.dimensions),dtype=np.float32)
