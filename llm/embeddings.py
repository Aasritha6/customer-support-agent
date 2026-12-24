"""Embedding clients.

- `HuggingFaceEmbeddingClient`: local sentence-transformers model
  (all-MiniLM-L6-v2) via langchain-huggingface. Used when GROQ_API_KEY is set
  and EMBEDDINGS=minilm.
- `MockEmbeddingClient`: hashed bag-of-words vector, L2-normalised. Not
  semantic (no paraphrase matching), but deterministic and offline, and it
  still exercises Chroma, RRF and reranking the same way.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

logger = logging.getLogger("support.embeddings")

MOCK_EMBEDDING_DIM = 256


class EmbeddingClient(ABC):
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimension this client produces."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts. Returns one vector per input text."""

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


class HuggingFaceEmbeddingClient(EmbeddingClient):
    """Wraps LangChain's `HuggingFaceEmbeddings` (runs locally).

    Uses `all-MiniLM-L6-v2` by default.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "langchain-huggingface is not installed. Run "
                "`pip install -r requirements-llm.txt` "
                "or unset GROQ_API_KEY to fall back to MockEmbeddingClient."
            ) from exc

        # all-MiniLM-L6-v2 produces 384-dim vectors
        self._dim = 384
        self._embeddings = HuggingFaceEmbeddings(model_name=model_name)

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embeddings.embed_documents(texts)

    def embed_one(self, text: str) -> list[float]:
        return self._embeddings.embed_query(text)


class MockEmbeddingClient(EmbeddingClient):
    """Deterministic, dependency-free stand-in for a neural embedding.

    Builds a fixed-size vector via feature hashing over word unigrams +
    bigrams (each token hashed into one of `dimension` buckets, sign chosen
    by a second hash to reduce collision bias), then L2-normalizes. This is
    the standard "hashing trick" for turning sparse bag-of-words into a
    fixed-dimension dense vector without fitting a vocabulary — which
    matters here because, unlike TF-IDF, it needs no corpus-wide `fit()`
    step, so it behaves like a real embedding model (stateless, one text in,
    one vector out) for every caller.
    """

    def __init__(self, dimension: int = MOCK_EMBEDDING_DIM):
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        tokens = self._tokenize(text)
        vec = np.zeros(self._dim, dtype=np.float64)
        for tok in tokens:
            idx, sign = self._hash_token(tok)
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        grams = list(words)
        grams.extend(f"{a}_{b}" for a, b in zip(words, words[1:]))
        return grams

    def _hash_token(self, token: str) -> tuple[int, float]:
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        idx = int(digest[:8], 16) % self._dim
        sign = 1.0 if int(digest[8], 16) % 2 == 0 else -1.0
        return idx, sign


def get_embedding_client() -> EmbeddingClient:
    """Factory: hashed vectors, unless a key is set and EMBEDDINGS=minilm.

    Set EMBEDDINGS=minilm to use the Hugging Face model. It needs requirements-llm.txt,
    which pulls in PyTorch and does not fit on a small server.
    """
    from dotenv import load_dotenv
    load_dotenv()
    if os.getenv("GROQ_API_KEY") and os.getenv("EMBEDDINGS") == "minilm":
        try:
            return HuggingFaceEmbeddingClient()
        except Exception as exc:  # noqa: BLE001 - fall back rather than crash the app
            logger.warning("Falling back to MockEmbeddingClient: %s", exc)
    return MockEmbeddingClient()
