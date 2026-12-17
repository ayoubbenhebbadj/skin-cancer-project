"""Content-Based Image Retrieval (CBIR) via L2-normalized cosine similarity."""

from src.cbir.retrieval import (
    compute_cosine_similarity,
    evaluate_cbir,
    prepare_normalized_embeddings,
    summarize_cbir_metrics,
)

__all__ = [
    "prepare_normalized_embeddings",
    "compute_cosine_similarity",
    "evaluate_cbir",
    "summarize_cbir_metrics",
]
