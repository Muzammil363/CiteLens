from typing import Sequence

from flashrank import Ranker, RerankRequest
from langchain_core.documents import Document

from src.retrieval.base import BaseRetriever


class RerankedRetriever(BaseRetriever):
    """
    Two-Stage Retriever that wraps any first-stage retriever (e.g. HybridRetriever)
    and applies a Cross-Encoder (FlashRank) to rescore candidate documents.

    Bi-encoders are fast for initial candidate retrieval, while cross-encoders
    perform joint attention between query and document text for precision.
    """

    def __init__(
        self,
        base_retriever: BaseRetriever,
        model_name: str = "ms-marco-TinyBERT-L-2-v2",
        candidate_pool_size: int = 10,
    ):
        self.base_retriever = base_retriever
        self.candidate_pool_size = candidate_pool_size
        self.ranker = Ranker(model_name=model_name)

    def retrieve(self, query: str, top_k: int = 3) -> list[Document]:
        if top_k <= 0:
            return []

        # Retrieve a broader pool of candidates from the base retriever
        fetch_k = max(top_k, self.candidate_pool_size)
        candidates = self.base_retriever.retrieve(query, top_k=fetch_k)

        if not candidates or len(candidates) <= 1:
            return candidates[:top_k]

        # Prepare passages for FlashRank
        passages = [
            {"id": idx, "text": doc.page_content}
            for idx, doc in enumerate(candidates)
        ]

        rerank_req = RerankRequest(query=query, passages=passages)
        reranked_results = self.ranker.rerank(rerank_req)

        # Map back to original Document objects
        reranked_docs = [candidates[res["id"]] for res in reranked_results]
        return reranked_docs[:top_k]
