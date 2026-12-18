import os

import chromadb
from chromadb.utils import embedding_functions

from .documents import GameDocument


def build_embedding_function():
    """OpenAI embedding function pointed at the same key/base URL used for chat,
    not the separate CHROMA_OPENAI_API_KEY chromadb looks for by default."""
    return embedding_functions.OpenAIEmbeddingFunction(
        api_key_env_var="OPENAI_API_KEY",
        api_base=os.getenv("OPENAI_BASE_URL"),
    )


class VectorStoreManager:
    """Reusable wrapper around a persistent ChromaDB collection of games."""

    def __init__(self, path: str = "chromadb", collection_name: str = "udaplay"):
        self.path = path
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=path)
        self.embedding_fn = build_embedding_function()
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
        )

    def add_games(self, games: list[GameDocument]) -> None:
        """Upsert so re-running the notebook doesn't fail on duplicate ids."""
        if not games:
            return
        self.collection.upsert(
            ids=[g.id for g in games],
            documents=[g.to_text() for g in games],
            metadatas=[g.to_metadata() for g in games],
        )

    def query(self, query_text: str, n_results: int = 3) -> list[dict]:
        results = self.collection.query(query_texts=[query_text], n_results=n_results)
        return [
            {"id": id_, "document": doc, "metadata": meta, "distance": dist}
            for id_, doc, meta, dist in zip(
                results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0]
            )
        ]

    def count(self) -> int:
        return self.collection.count()
