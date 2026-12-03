from abc import ABC, abstractmethod
from typing import Sequence

from langchain_core.documents import Document


class BaseRetriever(ABC):
    """
    Abstract Base Class for all retrieval implementations in AskMyDocs.
    Enforces a standardized retrieve interface across Dense, BM25, and Hybrid strategies.
    """

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 3) -> list[Document]:
        """
        Retrieves top_k most relevant documents for the given search query.
        """
        pass
