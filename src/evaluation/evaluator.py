import json
import time
from pathlib import Path
from typing import Sequence

from langchain_chroma import Chroma
from langchain_core.documents import Document
from tabulate import tabulate

from src.evaluation.metrics import evaluate_query_results
from src.evaluation.mock_embeddings import CachedEmbeddings
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import RerankedRetriever

DATASET_PATH = Path("data/eval/golden_dataset.json")


def load_golden_dataset(path: Path = DATASET_PATH) -> tuple[list[Document], list[dict]]:
    """
    Loads golden corpus as LangChain Documents and evaluation queries with ground-truth IDs.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    corpus_docs = [
        Document(
            page_content=item["text"],
            metadata={"id": item["id"]}
        )
        for item in data["corpus"]
    ]

    queries = data["queries"]
    return corpus_docs, queries


def build_evaluation_retrievers(
    corpus_docs: list[Document],
    cached_embeddings: CachedEmbeddings | None = None
) -> dict:
    """
    Constructs the 4 retriever variants in-memory using cached embeddings (0 API cost).
    """
    if cached_embeddings is None:
        cached_embeddings = CachedEmbeddings()

    # 1. In-memory Chroma vector store
    vector_store = Chroma.from_documents(
        documents=corpus_docs,
        embedding=cached_embeddings,
        collection_name="eval_collection"
    )
    dense_retriever = DenseRetriever(vector_store)

    # 2. BM25 keyword retriever
    bm25_retriever = BM25Retriever(corpus_docs)

    # 3. Hybrid retriever (Dense + BM25 with RRF)
    hybrid_retriever = HybridRetriever(
        dense_retriever=dense_retriever,
        bm25_retriever=bm25_retriever,
        rrf_k=60,
        candidate_pool_size=10
    )

    # 4. Hybrid + Cross-Encoder Reranker
    reranked_retriever = RerankedRetriever(
        base_retriever=hybrid_retriever,
        candidate_pool_size=10
    )

    return {
        "Dense (Chroma)": dense_retriever,
        "BM25 Only": bm25_retriever,
        "Hybrid (Dense + BM25)": hybrid_retriever,
        "Hybrid + FlashRank": reranked_retriever
    }


def evaluate_retriever_on_dataset(
    retriever,
    queries: list[dict],
    k_values: Sequence[int] = (1, 3, 5)
) -> tuple[dict[str, float], float]:
    """
    Runs all queries through a retriever, records retrieved IDs,
    measures total latency, and calculates IR metrics.
    """
    max_k = max(k_values)
    eval_records = []
    latencies = []

    for item in queries:
        query_text = item["text"]
        expected_ids = item["ground_truth_ids"]

        start_time = time.perf_counter()
        retrieved_docs = retriever.retrieve(query_text, top_k=max_k)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        latencies.append(elapsed_ms)

        retrieved_ids = [doc.metadata.get("id") for doc in retrieved_docs]
        eval_records.append({
            "retrieved_ids": retrieved_ids,
            "ground_truth_ids": expected_ids
        })

    metrics = evaluate_query_results(eval_records, k_values=k_values)
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    return metrics, avg_latency


def run_benchmark():
    print("=" * 70)
    print("  AskMyDocs Information Retrieval (IR) Evaluation Benchmark")
    print("=" * 70)

    corpus_docs, queries = load_golden_dataset()
    print(f"Loaded {len(corpus_docs)} corpus chunks and {len(queries)} evaluation queries.")
    print("Initializing in-memory retrievers with pre-computed embeddings...")

    retrievers = build_evaluation_retrievers(corpus_docs)
    table_rows = []

    for name, retriever in retrievers.items():
        print(f"Evaluating: {name}...")
        metrics, avg_lat = evaluate_retriever_on_dataset(retriever, queries, k_values=[1, 3, 5])
        table_rows.append([
            name,
            f"{metrics['hit_rate@1'] * 100:.1f}%",
            f"{metrics['hit_rate@3'] * 100:.1f}%",
            f"{metrics['hit_rate@5'] * 100:.1f}%",
            f"{metrics['mrr@3']:.3f}",
            f"{metrics['ndcg@3']:.3f}",
            f"{avg_lat:.2f} ms"
        ])

    headers = [
        "Retriever Strategy",
        "HitRate@1",
        "HitRate@3",
        "HitRate@5",
        "MRR@3",
        "NDCG@3",
        "Avg Latency"
    ]

    print("\n" + tabulate(table_rows, headers=headers, tablefmt="github") + "\n")
    return table_rows


if __name__ == "__main__":
    run_benchmark()
