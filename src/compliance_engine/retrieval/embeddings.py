"""Embedding backends.

HashingEmbedder: dependency-free n-gram hashing embedder (offline default).
Swap in Bedrock Titan / OpenAI embeddings for production semantic quality —
the vector store only sees np.ndarray, so nothing else changes.
"""
import hashlib
import re

import numpy as np


class HashingEmbedder:
    def __init__(self, dim: int = 256):
        self.dim = dim

    def _tokens(self, text: str) -> list[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])]
        return words + bigrams

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in self._tokens(text):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            idx, sign = h % self.dim, 1.0 if (h >> 1) % 2 == 0 else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.embed(t) for t in texts]) if texts else np.zeros((0, self.dim))
