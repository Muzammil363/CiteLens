from typing import Sequence

from langchain_core.documents import Document

from src.retrieval.base import BaseRetriever


class HybridRetriever(BaseRetriever):
    """
    Hybrid retriever that fuses Dense semantic search and Sparse BM25 keyword search
    using Reciprocal Rank Fusion (RRF).

    RRF formula:
        RRF_Score(d) = sum_{system} ( weight / (rrf_k + rank(d)) )

    This eliminates the need for arbitrary score normalization scales between
    cosine distance (0..1) and BM25 scores (unbounded floats).
    """

    def __init__(
        self,
        dense_retriever: BaseRetriever,
        bm25_retriever: BaseRetriever,
        rrf_k: int = 60,
        candidate_pool_size: int = 20,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ):
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k
        self.candidate_pool_size = candidate_pool_size
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

    def retrieve(self, query: str, top_k: int = 3) -> list[Document]:
        if top_k <= 0:
            return []

        # Retrieve candidate pools from both subsystems
        fetch_k = max(top_k, self.candidate_pool_size)
        dense_docs = self.dense_retriever.retrieve(query, top_k=fetch_k)
        bm25_docs = self.bm25_retriever.retrieve(query, top_k=fetch_k)

        doc_store: dict[str, Document] = {}
        rrf_scores: dict[str, float] = {}

        # Helper to get a stable unique identifier for a document
        def get_doc_key(doc: Document) -> str:
            if doc.metadata and "id" in doc.metadata:
                return str(doc.metadata["id"])
            return doc.page_content.strip()

        # Score Dense candidates
        for rank, doc in enumerate(dense_docs, start=1):
            key = get_doc_key(doc)
            doc_store[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (
                self.dense_weight / (self.rrf_k + rank)
            )

        # Score BM25 candidates
        for rank, doc in enumerate(bm25_docs, start=1):
            key = get_doc_key(doc)
            doc_store[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0.0) + (
                self.bm25_weight / (self.rrf_k + rank)
            )

        # Sort documents by accumulated RRF score descending
        sorted_keys = sorted(
            rrf_scores.keys(),
            key=lambda k: rrf_scores[k],
            reverse=True
        )

        return [doc_store[key] for key in sorted_keys[:top_k]]
