from __future__ import annotations

import gc
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import faiss
from PIL import Image
from rank_bm25 import BM25Okapi
from transformers import CLIPModel, CLIPProcessor
from tqdm.auto import tqdm

from .constants import Col


def _feature_tensor(features) -> torch.Tensor:
    """Return the embedding tensor across transformers CLIP output variants."""
    if isinstance(features, torch.Tensor):
        return features
    if hasattr(features, "pooler_output"):
        return features.pooler_output
    raise TypeError(f"Expected CLIP features tensor, got {type(features).__name__}")


def load_clip_model(model_name: str, device: str) -> Tuple[CLIPModel, CLIPProcessor]:
    """Load CLIP model and processor from HuggingFace hub, set to eval mode."""
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.eval()
    return model, processor


def encode_images_dataset(
    dataset,
    model: CLIPModel,
    processor: CLIPProcessor,
    device: str,
    batch_size: int,
    out_path: str | None = None,
) -> np.ndarray:
    """
    Encode all images in dataset with CLIP.

    If *out_path* is provided the embeddings are streamed directly into a
    memory-mapped file on disk, keeping RAM usage to one batch at a time.
    Returns an L2-normalised float32 array of shape (N, embedding_dim).
    """
    n = len(dataset)
    n_batches = (n + batch_size - 1) // batch_size

    # Peek at embedding dim from a single image
    sample = dataset[0][Col.IMAGE.value]
    sample_in = processor(images=[sample], return_tensors="pt").to(device)
    with torch.no_grad():
        dim = _feature_tensor(model.get_image_features(**sample_in)).shape[-1]
    del sample, sample_in
    gc.collect()

    # Pre-allocate output: disk-backed memmap when a path is given, else in-RAM
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        out = np.memmap(out_path, dtype="float32", mode="w+", shape=(n, dim))
    else:
        out = np.empty((n, dim), dtype="float32")

    for start in tqdm(range(0, n, batch_size), total=n_batches, desc="Encoding images"):
        end = min(start + batch_size, n)
        images = dataset[start:end][Col.IMAGE.value]
        inputs = processor(images=images, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            feats = _feature_tensor(model.get_image_features(**inputs)).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
        out[start:end] = feats.cpu().numpy()
        del images, inputs, feats
        if start % (batch_size * 50) == 0:
            gc.collect()

    # Flush to disk if memmap, then return a regular array view
    if out_path is not None:
        out.flush()
        # Re-open read-only so callers get a normal array-like without keeping
        # the write handle; numpy will copy lazily on first access.
        return np.memmap(out_path, dtype="float32", mode="r", shape=(n, dim))

    return out


def encode_single_text(
    text: str,
    model: CLIPModel,
    processor: CLIPProcessor,
    device: str,
) -> np.ndarray:
    """Encode a single text query. Returns L2-normalised array of shape (1, embedding_dim)."""
    inputs = processor(
        text=[text], return_tensors="pt", padding=True, truncation=True, max_length=77
    ).to(device)
    with torch.no_grad():
        feat = _feature_tensor(model.get_text_features(**inputs)).float()
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy()


def encode_single_image(
    image: Image.Image,
    model: CLIPModel,
    processor: CLIPProcessor,
    device: str,
) -> np.ndarray:
    """Encode a single PIL image. Returns L2-normalised array of shape (1, embedding_dim)."""
    inputs = processor(images=[image], return_tensors="pt").to(device)
    with torch.no_grad():
        feat = _feature_tensor(model.get_image_features(**inputs)).float()
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy()


def load_or_build_faiss_index(
    train_dataset,
    model: CLIPModel,
    processor: CLIPProcessor,
    device: str,
    batch_size: int,
    embedding_dim: int,
    index_path: str,
    embeddings_path: str,
) -> Tuple[faiss.Index, np.ndarray]:
    """
    Load FAISS index and embeddings from disk if both exist; otherwise encode
    the training set, build an IndexFlatIP, and write both files to disk.
    Returns (faiss_index, train_embeddings).
    """
    idx_p = Path(index_path)
    emb_p = Path(embeddings_path)

    if idx_p.exists() and emb_p.exists():
        index = faiss.read_index(str(idx_p))
        # Load as memmap so we don't duplicate the array in RAM
        embeddings = np.load(str(emb_p), mmap_mode="r")
        print(f"Loaded cached FAISS index: {index.ntotal:,} vectors")
        return index, embeddings

    idx_p.parent.mkdir(parents=True, exist_ok=True)

    # Use a raw .dat file for streaming; convert to .npy afterwards so that
    # np.load() works normally on subsequent runs.
    dat_p = emb_p.with_suffix(".dat")
    # Remove any stale temp file from a previously interrupted run
    dat_p.unlink(missing_ok=True)

    # Stream embeddings directly to disk — avoids accumulating all_feats in RAM
    embeddings = encode_images_dataset(
        train_dataset, model, processor, device, batch_size,
        out_path=str(dat_p),
    )

    # Build FAISS index in-place without an extra full-array copy:
    # work in chunks so peak extra RAM = one chunk (~32 MB), not the whole array.
    n = len(embeddings)
    index = faiss.IndexFlatIP(embedding_dim)
    chunk = 8192
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        block = np.array(embeddings[start:end], dtype="float32")  # copy one chunk
        faiss.normalize_L2(block)
        index.add(block)
        del block
    gc.collect()

    faiss.write_index(index, str(idx_p))
    print(f"  Saved FAISS index → {idx_p}")

    # Convert memmap (.dat) to numpy .npy so np.load works on future runs
    np.save(str(emb_p), np.array(embeddings))
    dat_p.unlink(missing_ok=True)   # clean up temp file
    print(f"  Saved embeddings  → {emb_p}")

    # Reload as proper memmap for the return value
    embeddings = np.load(str(emb_p), mmap_mode="r")
    print(f"Built and cached FAISS index: {index.ntotal:,} vectors")
    return index, embeddings


def build_bm25_index(
    descriptions: List[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> BM25Okapi:
    """Tokenise descriptions (lowercase split) and fit BM25Okapi."""
    tokenised = [desc.lower().split() for desc in tqdm(descriptions, desc="Building BM25")]
    return BM25Okapi(tokenised, k1=k1, b=b)
