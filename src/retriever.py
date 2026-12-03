import os
import sys
from pathlib import Path

# Ensure root directory is in sys.path
root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.embeddings import embeddings
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import RerankedRetriever

CHROMA_PATH = "data/chroma"

vector_store = Chroma(
    collection_name="ask_my_docs",
    embedding_function=embeddings,
    persist_directory=CHROMA_PATH
)

dense_retriever = DenseRetriever(vector_store)


def build_production_retriever(use_reranker: bool = True):
    """
    Constructs the production hybrid retriever combining Chroma vector store
    and BM25 keyword index over the persisted documents.
    """
    try:
        # Fetch all stored documents from Chroma to initialize BM25
        data = vector_store.get() 
        documents = []
        if data and "documents" in data and data["documents"]:
            for i, text in enumerate(data["documents"]):
                metas = data["metadatas"][i] if data.get("metadatas") else {}
                documents.append(Document(page_content=text, metadata=metas))

        if documents:
            bm25_retriever = BM25Retriever(documents)
            hybrid = HybridRetriever(
                dense_retriever=dense_retriever,
                bm25_retriever=bm25_retriever
            )
            if use_reranker:
                return RerankedRetriever(base_retriever=hybrid)
            return hybrid
    except Exception as e:
        print(f"Notice: Falling back to dense retrieval ({e})")

    return dense_retriever


active_retriever = build_production_retriever(use_reranker=True)


def retrieve_documents(query: str, k: int = 3) -> list[Document]:
    """
    Main entry point for document retrieval used by chat and app modules.
    """
    return active_retriever.retrieve(query, top_k=k)


if __name__ == "__main__":
    question = input("Ask a question: ")
    results = retrieve_documents(question, k=3)
    for i, document in enumerate(results, start=1):
        print(f"\n--- Result {i} ---")
        print(document.page_content)
        print("Metadata:", document.metadata)
