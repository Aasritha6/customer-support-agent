"""KB ingestion: load -> validate -> chunk -> embed -> index.

`load_retriever()` is cached so the KB is embedded once per process, not
once per request.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from llm.client import LLMClient, get_llm_client
from llm.embeddings import EmbeddingClient, get_embedding_client
from models.schemas import KBArticle
from retrieval.chunking import chunk_articles
from retrieval.hybrid_retriever import HybridRetriever

KB_PATH = Path(__file__).parent / "articles.json"


def load_articles(path: Path = KB_PATH) -> list[KBArticle]:
    raw = json.loads(path.read_text())
    return [KBArticle(**item) for item in raw]


@lru_cache(maxsize=1)
def load_retriever(
    embedding_client: EmbeddingClient | None = None,
    llm: LLMClient | None = None,
) -> HybridRetriever:
    articles = load_articles()
    chunks = chunk_articles(articles)
    embedding_client = embedding_client or get_embedding_client()
    llm = llm or get_llm_client()
    return HybridRetriever(chunks, embedding_client=embedding_client, llm=llm)


if __name__ == "__main__":
    articles = load_articles()
    chunks = chunk_articles(articles)
    print(f"Loaded {len(articles)} articles -> {len(chunks)} chunks")
    embedding_client = get_embedding_client()
    print(f"Using embedding client: {embedding_client.__class__.__name__}")
    retriever = HybridRetriever(chunks, embedding_client=embedding_client, llm=get_llm_client())
    demo = retriever.retrieve("AWS alerts stopped firing after credential rotation", top_k=3)
    for r in demo:
        print(f"  [{r.score:.4f}] {r.article_id} — {r.title}")
