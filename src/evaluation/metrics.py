import math
from typing import Sequence


def hit_rate_at_k(
    retrieved_ids: Sequence[str],
    ground_truth_ids: Sequence[str],
    k: int = 3
) -> float:
    """
    Computes Hit Rate@K.
    Returns 1.0 if at least one ground truth ID is in the top-k retrieved IDs, else 0.0.
    """
    if not ground_truth_ids or not retrieved_ids or k <= 0:
        return 0.0

    top_k_retrieved = set(retrieved_ids[:k])
    gt_set = set(ground_truth_ids)

    return 1.0 if bool(top_k_retrieved & gt_set) else 0.0


def mrr_at_k(
    retrieved_ids: Sequence[str],
    ground_truth_ids: Sequence[str],
    k: int = 3
) -> float:
    """
    Computes Mean Reciprocal Rank (MRR)@K for a single query.
    Returns 1 / rank of the first relevant document found within the top-k retrieved items.
    If no relevant document is found in the top-k, returns 0.0.
    """
    if not ground_truth_ids or not retrieved_ids or k <= 0:
        return 0.0

    gt_set = set(ground_truth_ids)
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in gt_set:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    ground_truth_ids: Sequence[str],
    k: int = 3
) -> float:
    """
    Computes Normalized Discounted Cumulative Gain (NDCG)@K with binary relevance.
    """
    if not ground_truth_ids or not retrieved_ids or k <= 0:
        return 0.0

    gt_set = set(ground_truth_ids)
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        rel = 1.0 if doc_id in gt_set else 0.0
        dcg += rel / math.log2(rank + 1)

    # Ideal DCG (all relevant items ranked at the very top, up to k)
    ideal_hits = min(len(gt_set), k)
    if ideal_hits == 0:
        return 0.0

    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_query_results(
    eval_records: list[dict],
    k_values: Sequence[int] = (1, 3, 5)
) -> dict[str, float]:
    """
    Given a list of query evaluation records:
    [
        {"retrieved_ids": ["doc_1", "doc_2"], "ground_truth_ids": ["doc_2"]},
        ...
    ]
    Computes aggregate average HitRate@K, MRR@K, and NDCG@K across all queries.
    """
    if not eval_records:
        return {}

    num_queries = len(eval_records)
    aggregated_metrics: dict[str, float] = {}

    for k in k_values:
        total_hit_rate = 0.0
        total_mrr = 0.0
        total_ndcg = 0.0

        for record in eval_records:
            retrieved = record["retrieved_ids"]
            gt = record["ground_truth_ids"]

            total_hit_rate += hit_rate_at_k(retrieved, gt, k=k)
            total_mrr += mrr_at_k(retrieved, gt, k=k)
            total_ndcg += ndcg_at_k(retrieved, gt, k=k)

        aggregated_metrics[f"hit_rate@{k}"] = round(total_hit_rate / num_queries, 4)
        aggregated_metrics[f"mrr@{k}"] = round(total_mrr / num_queries, 4)
        aggregated_metrics[f"ndcg@{k}"] = round(total_ndcg / num_queries, 4)

    return aggregated_metrics
