from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from src.retrieval.base import BaseRetriever


class DenseRetriever(BaseRetriever):
    """
    Dense semantic retriever powered by vector embeddings and ChromaDB.
    Excels at conceptual queries, semantic synonyms, and paraphrase matching.
    """

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 3) -> list[Document]:
        if top_k <= 0:
            return []
        return self.vector_store.similarity_search(query, k=top_k)
