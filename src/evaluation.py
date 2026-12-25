from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np
from tqdm.auto import tqdm

from .constants import ModelKey, RECALL_K_MAP
from .utils import compute_recall_at_k


def run_evaluation(
    eval_descs: List[str],
    eval_positions: np.ndarray,
    top_k_values: List[int],
    search_fns: Dict[ModelKey, Callable[[str, int], Tuple[np.ndarray, np.ndarray]]],
) -> Dict[str, Dict[str, float]]:
    """
    Compute Recall@K for each method in search_fns.

    search_fns maps ModelKey to a callable: fn(query, k) -> (indices, scores).
    Returns { method_key_value: { "recall@K": float, ... } }.
    """
    n_eval = len(eval_descs)
    results: Dict[str, Dict[str, float]] = {}

    for key, search_fn in search_fns.items():
        hits = {k: 0 for k in top_k_values}
        for desc, gt_pos in tqdm(
            zip(eval_descs, eval_positions),
            desc=key.value,
            total=n_eval,
        ):
            retrieved, _ = search_fn(desc, max(top_k_values))
            for k in top_k_values:
                hits[k] += compute_recall_at_k(retrieved, int(gt_pos), k)
        results[key.value] = {RECALL_K_MAP[k].value: hits[k] / n_eval for k in top_k_values}

    return results


def find_failures(
    eval_descs: List[str],
    eval_positions: np.ndarray,
    search_fn: Callable[[str, int], Tuple[np.ndarray, np.ndarray]],
    top_k_values: List[int],
) -> List[Dict]:
    """
    Find queries where CLIP Recall@1 == 0.
    Returns list of dicts with keys: desc, gt_pos, top1_pos, top1_score.
    """
    failures = []
    for desc, gt_pos in tqdm(
        zip(eval_descs, eval_positions),
        desc="Finding failures",
        total=len(eval_descs),
    ):
        retrieved, scores = search_fn(desc, max(top_k_values))
        if compute_recall_at_k(retrieved, int(gt_pos), 1) == 0:
            failures.append({
                "desc": desc,
                "gt_pos": int(gt_pos),
                "top1_pos": int(retrieved[0]),
                "top1_score": float(scores[0]),
            })
    return failures
