"""Cosine-similarity CBIR retrieval and mAP / Precision@K / Recall@K evaluation (cells 92, 99–104)."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize


def prepare_normalized_embeddings(
    X_gallery: np.ndarray,
    X_queries: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalize gallery and query embedding matrices for cosine similarity."""
    return normalize(X_gallery, norm="l2"), normalize(X_queries, norm="l2")


def compute_cosine_similarity(
    X_queries_norm: np.ndarray,
    X_gallery_norm: np.ndarray,
    query_lesions: np.ndarray | None = None,
    gallery_lesions: np.ndarray | None = None,
) -> np.ndarray:
    """Compute cosine similarity matrix and optionally mask same-lesion pairs to -inf."""
    similarities = X_queries_norm @ X_gallery_norm.T
    if query_lesions is not None and gallery_lesions is not None:
        same_lesion = query_lesions[:, None] == gallery_lesions[None, :]
        similarities[same_lesion] = -np.inf
    return similarities


def evaluate_cbir(
    similarities: np.ndarray,
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    query_ids: np.ndarray,
    k_values: tuple[int, ...] = (1, 5, 10),
) -> pd.DataFrame:
    """Compute per-query Average Precision, Precision@K, and Recall@K (cell 100)."""
    rows = []
    for i in range(similarities.shape[0]):
        ranked_indices = np.argsort(similarities[i])[::-1]
        relevant = gallery_labels[ranked_indices] == query_labels[i]
        total_relevant = int(relevant.sum())
        if total_relevant == 0:
            continue

        cumulative_relevant = np.cumsum(relevant)
        ranks = np.arange(1, len(relevant) + 1)
        precision_at_ranks = cumulative_relevant / ranks
        ap = float((precision_at_ranks * relevant).sum() / total_relevant)

        row = {
            "query_id": query_ids[i],
            "class": query_labels[i],
            "relevant_gallery_images": total_relevant,
            "AP": ap,
        }
        for k in k_values:
            top_k_relevant = int(relevant[:k].sum())
            row[f"Precision@{k}"] = top_k_relevant / k
            row[f"Recall@{k}"] = top_k_relevant / total_relevant
        rows.append(row)

    return pd.DataFrame(rows)


def summarize_cbir_metrics(cbir_results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Compute query-averaged summary, per-class metrics, and macro-averaged class metrics (cells 100, 104)."""
    summary = pd.DataFrame(
        {
            "Metric": ["mAP", "Precision@1", "Precision@5", "Precision@10", "Recall@5", "Recall@10"],
            "Score": [
                cbir_results["AP"].mean(),
                cbir_results["Precision@1"].mean(),
                cbir_results["Precision@5"].mean(),
                cbir_results["Precision@10"].mean(),
                cbir_results["Recall@5"].mean(),
                cbir_results["Recall@10"].mean(),
            ],
        }
    )

    class_metrics = cbir_results.groupby("class").agg(
        AP=("AP", "mean"),
        Precision_at_1=("Precision@1", "mean"),
        Precision_at_5=("Precision@5", "mean"),
        Precision_at_10=("Precision@10", "mean"),
        Recall_at_5=("Recall@5", "mean"),
        Recall_at_10=("Recall@10", "mean"),
    )
    macro_metrics = class_metrics.mean()
    return summary, class_metrics, macro_metrics
