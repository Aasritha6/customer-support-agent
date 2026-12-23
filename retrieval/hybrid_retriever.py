"""Hybrid retrieval: dense (Chroma) + sparse (BM25), merged with Reciprocal
Rank Fusion, then reranked by the LLM.

Why RRF instead of adding the scores: cosine similarity and BM25 are on
different scales, so a weighted sum lets whichever is numerically larger win.
RRF only looks at rank positions, so neither retriever dominates.
"""
from __future__ import annotations

from typing import Optional

from llm.client import LLMClient
from llm.embeddings import EmbeddingClient
from models.schemas import ExtractedEntities, RetrievedChunk
from retrieval.bm25_store import Bm25Store
from retrieval.reranker import llm_rerank, metadata_boost
from retrieval.vector_store import ChromaVectorStore


# Chunks the reranker scores below this (0-5 scale) are dropped, so a question
# the knowledge base can't answer gets no citations. Chosen with
# eval/run_eval.py; the numbers are in the README.
MIN_RELEVANCE = 1


class HybridRetriever:
    def __init__(
        self,
        chunks: list[dict],
        embedding_client: EmbeddingClient,
        llm: LLMClient,
        rrf_k: int = 60,
        reset_index: bool = True,
        min_relevance: int = MIN_RELEVANCE,
    ):
        self.chunks = chunks
        self.llm = llm
        self.vector_store = ChromaVectorStore(embedding_client, chunks, reset=reset_index)
        self.bm25 = Bm25Store(chunks)
        self.rrf_k = rrf_k
        self.min_relevance = min_relevance

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        category_filter: Optional[str | list[str]] = None,
        entities: Optional[ExtractedEntities] = None,
    ) -> list[RetrievedChunk]:
        candidate_k = max(top_k * 4, 10)
        dense_results = self.vector_store.search(query, top_k=candidate_k)
        sparse_results = self.bm25.search(query, top_k=candidate_k)

        fused = self._reciprocal_rank_fusion([dense_results, sparse_results])
        reranked = llm_rerank(self.llm, query, fused, top_n=min(len(fused), max(top_k * 3, 8)))
        reranked = [(chunk, score) for chunk, score in reranked if score >= self.min_relevance]
        reranked = metadata_boost(reranked, entities)

        if isinstance(category_filter, str):
            category_filter = [category_filter]
        allowed = set(category_filter) if category_filter else None

        out: list[RetrievedChunk] = []
        seen_articles: set[str] = set()
        for chunk, score in reranked:
            if allowed is not None and chunk["category"] not in allowed:
                continue
            if chunk["article_id"] in seen_articles:
                continue  # one chunk per article
            seen_articles.add(chunk["article_id"])
            out.append(
                RetrievedChunk(
                    article_id=chunk["article_id"],
                    title=chunk["title"],
                    category=chunk["category"],
                    content=chunk["content"],
                    score=round(score, 4),
                )
            )
            if len(out) >= top_k:
                break
        return out

    def _reciprocal_rank_fusion(
        self, ranked_lists: list[list[tuple[dict, float]]]
    ) -> list[tuple[dict, float]]:
        fused_scores: dict[str, float] = {}
        chunk_lookup: dict[str, dict] = {}
        for ranked in ranked_lists:
            for rank, (chunk, _score) in enumerate(ranked):
                cid = chunk["chunk_id"]
                chunk_lookup[cid] = chunk
                fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        ordered = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)
        return [(chunk_lookup[cid], score) for cid, score in ordered]
