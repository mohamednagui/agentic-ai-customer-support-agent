"""Lightweight, deterministic metrics for evaluating FAQ retrieval."""


RAG_EVALUATION_CASES = (
    {
        "query": "Which order statuses and dates can the system show?",
        "expected_section": "1. ORDER STATUS",
    },
    {
        "query": "Does the system provide live GPS tracking?",
        "expected_section": "2. SHIPPING AND DELIVERY",
    },
    {
        "query": "What must happen before recording an order cancellation?",
        "expected_section": "3. ORDER CANCELLATION",
    },
    {
        "query": "Does recording a refund mean that money was transferred?",
        "expected_section": "4. REFUND POLICY",
    },
    {
        "query": "Does this system process physical product returns?",
        "expected_section": "5. RETURNS",
    },
    {
        "query": "Can I access orders from another customer's account?",
        "expected_section": "6. CUSTOMER DATA AND PRIVACY",
    },
    {
        "query": "What kinds of support can the assistant provide?",
        "expected_section": "7. GENERAL SUPPORT",
    },
)


def evaluate_retrieval(retrieve, test_cases=RAG_EVALUATION_CASES, top_k=5):
    """Measure Recall@K and MRR for a callable returning ranked RAG results."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    results = []

    for case in test_cases:
        ranked_results = retrieve(case["query"], top_k=top_k) or []
        expected_section = case["expected_section"]
        matching_rank = None

        for rank, result in enumerate(ranked_results[:top_k], start=1):
            text = result.get("text", "") if isinstance(result, dict) else str(result)
            if expected_section.casefold() in text.casefold():
                matching_rank = rank
                break

        results.append({
            "query": case["query"],
            "expected_section": expected_section,
            "relevant_rank": matching_rank,
            "hit": matching_rank is not None,
        })

    total = len(results)
    hits = sum(result["hit"] for result in results)
    reciprocal_rank_sum = sum(
        1 / result["relevant_rank"]
        for result in results
        if result["relevant_rank"] is not None
    )

    return {
        "query_count": total,
        "top_k": top_k,
        "recall_at_k": hits / total if total else 0.0,
        "mrr": reciprocal_rank_sum / total if total else 0.0,
        "results": results,
    }
