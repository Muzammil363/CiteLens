import pytest

from src.evaluation.evaluator import (
    load_golden_dataset,
    build_evaluation_retrievers,
    evaluate_retriever_on_dataset,
)

# Service Level Agreements (SLAs) for CI Quality Gate
SLA_MIN_HIT_RATE_AT_3 = 0.80  # At least 80% of queries must retrieve ground truth in top-3
SLA_MIN_MRR_AT_3 = 0.70       # Mean Reciprocal Rank must be at least 0.70
SLA_MAX_LATENCY_MS = 100.0    # Mean query latency must remain below 100ms


@pytest.fixture(scope="module")
def dataset_and_retrievers():
    """
    Initializes test corpus and in-memory retrievers once per test session.
    Uses pre-computed embedding cache fixture (zero external API calls).
    """
    corpus_docs, queries = load_golden_dataset()
    retrievers = build_evaluation_retrievers(corpus_docs)
    return corpus_docs, queries, retrievers


def test_hybrid_retrieval_meets_hit_rate_sla(dataset_and_retrievers):
    _, queries, retrievers = dataset_and_retrievers
    retriever = retrievers["Hybrid (Dense + BM25)"]

    metrics, _ = evaluate_retriever_on_dataset(retriever, queries, k_values=[3])
    hit_rate = metrics["hit_rate@3"]

    assert hit_rate >= SLA_MIN_HIT_RATE_AT_3, (
        f"CI QUALITY GATE FAILED: Hybrid HitRate@3 dropped to {hit_rate:.2%} "
        f"(SLA requires >= {SLA_MIN_HIT_RATE_AT_3:.2%}). "
        f"A recent change caused a retrieval regression!"
    )


def test_hybrid_retrieval_meets_mrr_sla(dataset_and_retrievers):
    _, queries, retrievers = dataset_and_retrievers
    retriever = retrievers["Hybrid (Dense + BM25)"]

    metrics, _ = evaluate_retriever_on_dataset(retriever, queries, k_values=[3])
    mrr = metrics["mrr@3"]

    assert mrr >= SLA_MIN_MRR_AT_3, (
        f"CI QUALITY GATE FAILED: Hybrid MRR@3 dropped to {mrr:.3f} "
        f"(SLA requires >= {SLA_MIN_MRR_AT_3:.3f}). "
        f"Ranking precision has degraded!"
    )


def test_reranked_retrieval_meets_quality_gate(dataset_and_retrievers):
    _, queries, retrievers = dataset_and_retrievers
    retriever = retrievers["Hybrid + FlashRank"]

    metrics, avg_latency = evaluate_retriever_on_dataset(retriever, queries, k_values=[3])
    hit_rate = metrics["hit_rate@3"]
    mrr = metrics["mrr@3"]

    assert hit_rate >= SLA_MIN_HIT_RATE_AT_3, f"Reranked HitRate@3 too low: {hit_rate:.2%}"
    assert mrr >= SLA_MIN_MRR_AT_3, f"Reranked MRR@3 too low: {mrr:.3f}"
    assert avg_latency < SLA_MAX_LATENCY_MS, (
        f"Latency regression: Reranker latency {avg_latency:.2f}ms exceeds {SLA_MAX_LATENCY_MS}ms SLA"
    )


def test_exact_code_matching_resilience(dataset_and_retrievers):
    """
    Validates that the retriever correctly handles hard identifier and error code queries.
    """
    _, _, retrievers = dataset_and_retrievers
    retriever = retrievers["Hybrid (Dense + BM25)"]

    code_queries = [
        ("ERR_AUTH_EXPIRED", "doc_01"),
        ("ERR_RATE_429", "doc_02"),
        ("ERR_POOL_EXHAUSTED", "doc_03"),
        ("UID 10001", "doc_11"),
    ]

    for query, expected_id in code_queries:
        docs = retriever.retrieve(query, top_k=3)
        retrieved_ids = [d.metadata.get("id") for d in docs]
        assert expected_id in retrieved_ids, (
            f"Failed to retrieve code identifier '{query}'. Expected {expected_id}, got {retrieved_ids}"
        )
