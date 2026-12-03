import re
from typing import Sequence

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.retrieval.base import BaseRetriever


def default_tokenizer(text: str) -> list[str]:
    """
    Tokenizes text into lowercase terms, preserving alphanumeric tokens
    and compound terms like error codes (e.g. ERR_AUTH_EXPIRED, v1, 429).
    """
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


class BM25Retriever(BaseRetriever):
    """
    Sparse keyword retriever powered by the BM25Okapi algorithm.
    Excels at exact term matching, error codes, identifiers, and rare vocabulary.
    """

    def __init__(
        self,
        documents: Sequence[Document],
        tokenizer=default_tokenizer
    ):
        self.documents = list(documents)
        self.tokenizer = tokenizer
        self.tokenized_corpus = [
            self.tokenizer(doc.page_content) for doc in self.documents
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def retrieve(self, query: str, top_k: int = 3) -> list[Document]:
        if not self.documents or top_k <= 0:
            return []

        tokenized_query = self.tokenizer(query)
        if not tokenized_query:
            return self.documents[:top_k]

        scores = self.bm25.get_scores(tokenized_query)
        # Sort indices by score in descending order
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        top_indices = ranked_indices[:top_k]
        return [self.documents[i] for i in top_indices]
