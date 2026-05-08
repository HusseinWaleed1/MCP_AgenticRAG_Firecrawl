"""
Vector store logic using Chroma (replaces Qdrant).
"""

import os
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from .embeddings import EmbedData, get_embedding_model

CHROMA_PERSIST_DIR = Path(__file__).resolve().parents[3] / "chroma_db"
COLLECTION_NAME = "ml_faq_collection"
TOP_K = 3


class ChromaVDB:
    """Manages a Chroma vector collection: create, ingest, and retrieve."""

    def __init__(
        self,
        collection_name: str = COLLECTION_NAME,
        persist_dir: str | Path = CHROMA_PERSIST_DIR,
        embed_model_name: str = "nomic-ai/nomic-embed-text-v1.5",
    ):
        self.collection_name = collection_name
        self.persist_dir = str(persist_dir)
        self.embedding_fn = get_embedding_model(embed_model_name)
        self._store: Chroma | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_store(self) -> Chroma:
        """Lazy-load the Chroma store."""
        if self._store is None:
            self._store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding_fn,
                persist_directory=self.persist_dir,
            )
        return self._store

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ingest(self, embeddata: EmbedData) -> None:
        """Add documents from an EmbedData object into the collection."""
        documents = [
            Document(page_content=ctx, metadata={"source": "faq"})
            for ctx in embeddata.contexts
        ]
        store = self._get_store()
        store.add_documents(documents)
        print(f"[ChromaVDB] Ingested {len(documents)} documents.")

    def ingest_texts(self, texts: list[str]) -> None:
        """Convenience: ingest raw texts directly (no EmbedData needed)."""
        documents = [
            Document(page_content=t, metadata={"source": "faq"}) for t in texts
        ]
        self._get_store().add_documents(documents)
        print(f"[ChromaVDB] Ingested {len(documents)} texts.")

    def search(self, query: str, top_k: int = TOP_K) -> list[str]:
        """Return the top-k most similar document contents for a query."""
        results = self._get_store().similarity_search(query, k=top_k)
        return [doc.page_content for doc in results]

    def is_empty(self) -> bool:
        """Return True if the collection has no documents."""
        return self._get_store()._collection.count() == 0
