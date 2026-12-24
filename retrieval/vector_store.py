"""Dense leg of hybrid retrieval: chunks embedded with `EmbeddingClient` and
stored in an in-process ChromaDB collection.

Chroma over FAISS because it runs in-process with no server, persists to
disk, and stores metadata (category, tags, applies_to) next to each vector,
which the reranker uses.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings

from llm.embeddings import EmbeddingClient

CHROMA_PATH = Path(__file__).parent.parent / "data" / "chroma"
COLLECTION_NAME = "clouddash_kb"


class ChromaVectorStore:
    def __init__(
        self,
        embedding_client: EmbeddingClient,
        chunks: Optional[list[dict]] = None,
        persist_path: Path = CHROMA_PATH,
        collection_name: str = COLLECTION_NAME,
        reset: bool = True,
    ):
        self.embedding_client = embedding_client
        persist_path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(persist_path), settings=Settings(anonymized_telemetry=False)
        )

        if reset:
            # The KB is small and re-ingested on every process start
            # (see knowledge_base/ingest.py); resetting avoids stale vectors
            # from a previous run/embedding-model swap silently lingering
            # alongside new ones with mismatched dimensionality.
            try:
                self._client.delete_collection(collection_name)
            except Exception:
                pass

        self._collection = self._client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

        if chunks:
            self.index(chunks)

    def index(self, chunks: list[dict]) -> None:
        if not chunks:
            return
        ids = [c["chunk_id"] for c in chunks]
        documents = [self._doc_text(c) for c in chunks]
        metadatas = [self._metadata(c) for c in chunks]
        vectors = self.embedding_client.embed(documents)

        self._collection.upsert(
            ids=ids,
            embeddings=vectors,
            documents=documents,
            metadatas=metadatas,
        )

    def search(self, query: str, top_k: int = 5) -> list[tuple[dict, float]]:
        if self._collection.count() == 0:
            return []
        query_vec = self.embedding_client.embed_one(query)
        result = self._collection.query(
            query_embeddings=[query_vec],
            n_results=min(top_k, self._collection.count()),
            include=["metadatas", "documents", "distances"],
        )
        out: list[tuple[dict, float]] = []
        ids = result.get("ids", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        for chunk_id, meta, distance in zip(ids, metadatas, distances):
            # Chroma returns cosine *distance* (0 = identical); convert to a
            # similarity score so it composes the same way TF-IDF cosine
            # similarity did, and so RRF (which only needs rank order, not
            # scale) sees a "higher is better" ranking on both legs.
            similarity = 1.0 - distance
            out.append((self._chunk_from_metadata(chunk_id, meta), similarity))
        return out

    @staticmethod
    def _doc_text(chunk: dict) -> str:
        return f"{chunk['title']} {' '.join(chunk.get('tags', []))} {chunk['content']}"

    @staticmethod
    def _metadata(chunk: dict) -> dict:
        # Chroma metadata values must be primitives (str/int/float/bool), so
        # list fields are joined into delimited strings and split back out
        # on read in `_chunk_from_metadata`.
        return {
            "article_id": chunk["article_id"],
            "title": chunk["title"],
            "category": chunk["category"],
            "content": chunk["content"],
            "tags": "|".join(chunk.get("tags", [])),
            "applies_to": "|".join(chunk.get("applies_to", [])),
        }

    @staticmethod
    def _chunk_from_metadata(chunk_id: str, meta: dict) -> dict:
        return {
            "chunk_id": chunk_id,
            "article_id": meta["article_id"],
            "title": meta["title"],
            "category": meta["category"],
            "content": meta["content"],
            "tags": meta["tags"].split("|") if meta.get("tags") else [],
            "applies_to": meta["applies_to"].split("|") if meta.get("applies_to") else [],
        }
