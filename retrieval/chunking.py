"""Chunking strategy for KB ingestion.

The knowledge base articles are short, single-topic how-to/policy documents
(typically 60-150 words). For content this size, splitting an article into
multiple sub-chunks would fragment the procedural steps that make the
content useful (e.g. a 5-step fix), hurting retrieval precision rather than
helping it. So the chosen strategy is "one chunk per article" with a
sentence-based overflow split only for unusually long articles, capped at
`max_chunk_chars`. This is a deliberate, documented trade-off — see
ARCHITECTURE.md — not an oversight; a larger/real KB with multi-page
articles would warrant semantic/paragraph chunking instead.
"""
from __future__ import annotations

import re

from models.schemas import KBArticle


def chunk_article(article: KBArticle, max_chunk_chars: int = 800) -> list[dict]:
    text = article.content.strip()
    if len(text) <= max_chunk_chars:
        return [_make_chunk(article, text, 0)]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current = [], ""
    for sentence in sentences:
        if len(current) + len(sentence) > max_chunk_chars and current:
            chunks.append(current.strip())
            current = ""
        current += sentence + " "
    if current.strip():
        chunks.append(current.strip())

    return [_make_chunk(article, chunk_text, i) for i, chunk_text in enumerate(chunks)]


def _make_chunk(article: KBArticle, text: str, index: int) -> dict:
    return {
        "chunk_id": f"{article.id}::{index}",
        "article_id": article.id,
        "title": article.title,
        "category": article.category,
        "tags": article.tags,
        "applies_to": article.applies_to,
        "content": text,
    }


def chunk_articles(articles: list[KBArticle], max_chunk_chars: int = 800) -> list[dict]:
    chunks: list[dict] = []
    for article in articles:
        chunks.extend(chunk_article(article, max_chunk_chars))
    return chunks
