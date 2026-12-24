"""BM25 keyword retrieval — the sparse leg of the hybrid retriever.

Complements embedding similarity with classic term-frequency/document-
length-normalized scoring, which tends to win on exact-term queries (error
codes, product names like "CloudWatch", article-specific jargon) where
embedding similarity can be diluted.
"""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Bm25Store:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        corpus = [_tokenize(f"{c['title']} {c['content']}") for c in chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, top_k: int = 5) -> list[tuple[dict, float]]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(zip(self.chunks, scores), key=lambda pair: pair[1], reverse=True)
        return [(chunk, float(score)) for chunk, score in ranked[:top_k] if score > 0]
