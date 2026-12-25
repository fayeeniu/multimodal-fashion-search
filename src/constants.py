from enum import Enum
from typing import Dict, FrozenSet


class Col(str, Enum):
    IMAGE = "image"
    DESC = "description"
    LABEL = "labels"


class Split(str, Enum):
    TRAIN = "train"
    TEST = "test"


class Metric(str, Enum):
    RECALL_1 = "recall@1"
    RECALL_5 = "recall@5"
    RECALL_10 = "recall@10"


class ModelKey(str, Enum):
    BM25 = "bm25"
    CLIP = "clip"
    CLIP_RERANK = "clip+rerank"
    CLIP_EXPANDED = "clip+expanded"


class ValidationIssue(str, Enum):
    NULL_IMAGE = "null_image"
    SMALL_IMAGE = "small_image"
    EMPTY_DESC = "empty_description"
    SHORT_DESC = "short_description"
    INVALID_UTF8 = "invalid_utf8"
    DUPLICATE = "duplicate"


RECALL_K_MAP: Dict[int, Metric] = {
    1: Metric.RECALL_1,
    5: Metric.RECALL_5,
    10: Metric.RECALL_10,
}

FATAL_ISSUES: FrozenSet[ValidationIssue] = frozenset({
    ValidationIssue.NULL_IMAGE,
    ValidationIssue.EMPTY_DESC,
    ValidationIssue.INVALID_UTF8,
})
