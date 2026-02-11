"""Evaluation metrics for code generation."""

import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator for pass@k.

    Args:
        n: Total number of samples generated.
        c: Number of correct (passing) samples.
        k: k in pass@k.

    Returns:
        Estimated pass@k probability.
    """
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))


def compute_pass_at_k(results: list[dict], k: int) -> float:
    """Compute pass@k across multiple problems.

    Args:
        results: List of dicts with keys 'n_samples' and 'n_correct'.
        k: k in pass@k.

    Returns:
        Average pass@k across all problems.
    """
    scores = []
    for r in results:
        n = r["n_samples"]
        c = r["n_correct"]
        if n >= k:
            scores.append(pass_at_k(n, c, k))
    if not scores:
        return 0.0
    return float(np.mean(scores))
