from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import faiss
from PIL import Image
from rank_bm25 import BM25Okapi
from transformers import CLIPModel, CLIPProcessor

from .embeddings import encode_single_text, encode_single_image
from .utils import normalise_array


@dataclass
class SearchContext:
    """
    Bundles all runtime state needed by search functions.
    Pass one instance to every search call instead of using module-level globals.
    """
    model: CLIPModel
    processor: CLIPProcessor
    device: str
    faiss_index: faiss.Index
    bm25_index: BM25Okapi
    rerank_candidate_pool: int
    rerank_alpha: float
    expansion_max_synonyms: int


def search_by_text(
    query: str,
    k: int,
    ctx: SearchContext,
) -> Tuple[np.ndarray, np.ndarray]:
    """CLIP text-to-image search. Returns (indices, scores), each shape (k,)."""
    vec = encode_single_text(query, ctx.model, ctx.processor, ctx.device)
    faiss.normalize_L2(vec)
    scores, indices = ctx.faiss_index.search(vec, k)
    return indices[0], scores[0]


def bm25_search(
    query: str,
    k: int,
    ctx: SearchContext,
) -> Tuple[np.ndarray, np.ndarray]:
    """BM25 lexical search over training descriptions. Returns (indices, scores), each shape (k,)."""
    raw_scores = ctx.bm25_index.get_scores(query.lower().split())
    top_positions = np.argsort(raw_scores)[::-1][:k]
    return top_positions, raw_scores[top_positions]


def search_by_image(
    image: Image.Image,
    k: int,
    ctx: SearchContext,
) -> Tuple[np.ndarray, np.ndarray]:
    """CLIP image-to-image search. Returns (indices, scores), each shape (k,)."""
    vec = encode_single_image(image, ctx.model, ctx.processor, ctx.device)
    faiss.normalize_L2(vec)
    scores, indices = ctx.faiss_index.search(vec, k)
    return indices[0], scores[0]


def expand_query(query: str, max_synonyms: int) -> str:
    """
    Append WordNet noun synonyms to the query (up to max_synonyms per token).
    Caller must ensure the NLTK wordnet corpus is downloaded before calling.
    """
    from nltk.corpus import wordnet

    tokens = query.lower().split()
    expanded = list(tokens)
    for token in tokens:
        for syn in wordnet.synsets(token, pos=wordnet.NOUN)[:2]:
            for lemma in syn.lemmas()[:max_synonyms]:
                candidate = lemma.name().replace("_", " ")
                if candidate not in expanded:
                    expanded.append(candidate)
    return " ".join(expanded)


def rerank(
    query: str,
    candidate_idxs: np.ndarray,
    clip_scores: np.ndarray,
    k: int,
    ctx: SearchContext,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Re-rank CLIP candidates by blending normalised CLIP and BM25 scores.
    combined = alpha * clip + (1 - alpha) * bm25
    Returns (top_k_indices, combined_scores), each shape (k,).
    """
    bm25_raw = ctx.bm25_index.get_scores(query.lower().split())[candidate_idxs]
    combined = (
        ctx.rerank_alpha * normalise_array(clip_scores)
        + (1.0 - ctx.rerank_alpha) * normalise_array(bm25_raw)
    )
    order = np.argsort(combined)[::-1][:k]
    return candidate_idxs[order], combined[order]
