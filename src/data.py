from __future__ import annotations

from typing import Dict, FrozenSet, List, Tuple

import numpy as np
from tqdm.auto import tqdm

from .constants import Col, ValidationIssue, FATAL_ISSUES


def canonicalise_hf_columns(dataset, cfg) -> object:
    """Rename HuggingFace columns to internal Col.* names when the hub schema differs."""
    out = dataset
    desc_src = cfg["data"].get("hf_desc_column")
    if (
        desc_src
        and desc_src != Col.DESC.value
        and desc_src in out.column_names
    ):
        out = out.rename_column(desc_src, Col.DESC.value)
    label_src = cfg["data"].get("hf_label_column")
    if (
        label_src
        and label_src != Col.LABEL.value
        and label_src in out.column_names
        and Col.LABEL.value not in out.column_names
    ):
        out = out.rename_column(label_src, Col.LABEL.value)
    return out


def validate_dataset(
    dataset,
    min_desc_words: int,
    min_image_px: int,
    image_validation_sample: int,
    seed: int = 42,
) -> Dict[ValidationIssue, List[int]]:
    """
    Scan dataset for six issue types. Image validation is sample-based to
    avoid scanning all 200K images (prohibitively slow).
    Returns a mapping from ValidationIssue to affected row indices.
    """
    issues: Dict[ValidationIssue, List[int]] = {v: [] for v in ValidationIssue}
    seen: Dict[str, int] = {}

    descs = dataset[Col.DESC.value]
    for idx, desc in enumerate(tqdm(descs, desc="Validating descriptions")):
        if not isinstance(desc, str) or not desc.strip():
            issues[ValidationIssue.EMPTY_DESC].append(idx)
            continue
        stripped = desc.strip()
        if len(stripped.split()) < min_desc_words:
            issues[ValidationIssue.SHORT_DESC].append(idx)
        try:
            stripped.encode("utf-8").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            issues[ValidationIssue.INVALID_UTF8].append(idx)
        if stripped in seen:
            issues[ValidationIssue.DUPLICATE].append(idx)
        else:
            seen[stripped] = idx

    rng = np.random.default_rng(seed=seed)
    sample_idxs = rng.choice(
        len(dataset), size=min(image_validation_sample, len(dataset)), replace=False
    )
    for raw_idx in tqdm(sample_idxs, desc="Validating images (sample)"):
        idx = int(raw_idx)
        row = dataset[idx]
        img = row[Col.IMAGE.value]
        if img is None:
            issues[ValidationIssue.NULL_IMAGE].append(idx)
            continue
        try:
            w, h = img.size
            if w < min_image_px or h < min_image_px:
                issues[ValidationIssue.SMALL_IMAGE].append(idx)
        except Exception:
            issues[ValidationIssue.NULL_IMAGE].append(idx)

    return issues


def build_valid_indices(
    issues: Dict[ValidationIssue, List[int]],
    fatal_issues: FrozenSet[ValidationIssue] = FATAL_ISSUES,
    n_total: int = 0,
) -> List[int]:
    """
    Return sorted list of row indices that have no fatal issues.
    n_total must equal len(dataset) so that valid rows beyond the last
    invalid index are not silently dropped.
    """
    invalid: set = set()
    for issue in fatal_issues:
        invalid.update(issues.get(issue, []))
    return [i for i in range(n_total) if i not in invalid]


def clean_dataset(dataset, valid_idxs: List[int], max_desc_chars: int):
    """
    Select valid rows and normalise descriptions: strip, lowercase, truncate
    to max_desc_chars // 5 words. Returns a new HuggingFace Dataset.
    """
    max_words = max_desc_chars // 5

    def _normalise(row: dict) -> dict:
        cleaned = " ".join(row[Col.DESC.value].strip().lower().split()[:max_words])
        return {Col.DESC.value: cleaned}

    return dataset.select(valid_idxs).map(_normalise, desc="Normalising descriptions")


def train_test_split(
    dataset,
    train_fraction: float,
    seed: int = 42,
) -> Tuple[object, object, List[int], List[int]]:
    """
    Deterministic random split of a HuggingFace Dataset.
    Returns (train_dataset, test_dataset, train_local_indices, test_local_indices).
    """
    n = len(dataset)
    n_train = int(n * train_fraction)
    rng = np.random.default_rng(seed=seed)
    perm = rng.permutation(n).tolist()
    train_local = perm[:n_train]
    test_local = perm[n_train:]
    return dataset.select(train_local), dataset.select(test_local), train_local, test_local
