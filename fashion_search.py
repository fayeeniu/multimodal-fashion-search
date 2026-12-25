"""
Multimodal Fashion Product Search — end-to-end pipeline script.

Solves the vocabulary gap problem: users cannot always describe what they want
in words. Enables search by image, text, or both using CLIP embeddings.

Dataset : Marqo/fashion200k — 201,624 fashion product images + descriptions
Model   : CLIP ViT-B/32 (openai/clip-vit-base-patch32) via HuggingFace

Usage (from project root):
    python fashion_search.py

Outputs written to outputs/:
    faiss.index / train_embeddings.npy  — CLIP vector index
    valid_idxs.npy / split_idxs.npz    — cached validation + split
    results.json                        — Recall@K for all four methods
    fig_labels.png                      — category distribution chart
    fig_eval.png                        — Recall@K bar chart
    fig_summary.png                     — final summary bar chart
    fig_failures_*.png                  — error analysis pairs
"""

import os
import sys
import warnings
from collections import Counter
from pathlib import Path

# Suppress macOS duplicate libomp warning (faiss + torch both link OpenMP)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Non-interactive backend — must be set before any other matplotlib import
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import torch
import nltk
from dotenv import load_dotenv
from datasets import load_dataset

warnings.filterwarnings("ignore", category=UserWarning)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

sys.path.insert(0, str(Path(".").resolve()))
load_dotenv(Path(".").resolve() / ".env")

from src.constants import Col, Metric, ModelKey, ValidationIssue, RECALL_K_MAP, FATAL_ISSUES
from src.utils import (
    load_config,
    get_invalid_indices,
    show_image_grid,
    plot_metric_bars,
    print_validation_report,
    print_results_table,
    save_json,
    load_json,
)
from src.data import (
    canonicalise_hf_columns,
    validate_dataset,
    build_valid_indices,
    clean_dataset,
    train_test_split,
)
from src.embeddings import load_clip_model, load_or_build_faiss_index, build_bm25_index
from src.search import SearchContext, search_by_text, bm25_search, search_by_image, expand_query, rerank
from src.evaluation import run_evaluation, find_failures

# ── setup ────────────────────────────────────────────────────────────────────

cfg      = load_config()
HF_TOKEN = os.environ.get("HF_TOKEN")
DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUTS  = Path(cfg["paths"]["outputs_dir"])
OUTPUTS.mkdir(parents=True, exist_ok=True)
DEBUG_N  = cfg["data"].get("debug_subset", 0)

print(f"Device     : {DEVICE}")
print(f"HF token   : {'set' if HF_TOKEN else 'not set'}")
print(f"Output dir : {OUTPUTS.resolve()}")
if DEBUG_N:
    print(f"⚠️  DEBUG MODE — {DEBUG_N:,} rows only (caches bypassed)")

# ── load + validate dataset ───────────────────────────────────────────────────

raw_dataset = load_dataset(cfg["data"]["source"], split=cfg["data"]["hf_split"], token=HF_TOKEN)
raw_dataset = canonicalise_hf_columns(raw_dataset, cfg)

if DEBUG_N:
    raw_dataset = raw_dataset.select(range(DEBUG_N))

print(f"\nRaw dataset : {len(raw_dataset):,} rows  |  columns: {raw_dataset.column_names}")

valid_idxs_path = Path(cfg["paths"]["valid_idxs"])

if not DEBUG_N and valid_idxs_path.exists():
    valid_idxs = np.load(str(valid_idxs_path)).tolist()
    print(f"Validation cache found — {len(valid_idxs):,} valid rows loaded")
else:
    issues = validate_dataset(
        raw_dataset,
        min_desc_words=cfg["data"]["min_desc_words"],
        min_image_px=cfg["data"]["min_image_px"],
        image_validation_sample=min(cfg["data"]["image_validation_sample"], len(raw_dataset)),
    )
    print_validation_report(issues, len(raw_dataset))
    valid_idxs = build_valid_indices(issues, FATAL_ISSUES, n_total=len(raw_dataset))
    if not DEBUG_N:
        np.save(str(valid_idxs_path), np.array(valid_idxs))
        print(f"Saved valid indices → {valid_idxs_path}")

# ── clean + split ─────────────────────────────────────────────────────────────

clean_ds = clean_dataset(raw_dataset, valid_idxs, cfg["data"]["max_desc_chars"])
n_dropped = len(raw_dataset) - len(clean_ds)
print(f"\nBefore : {len(raw_dataset):,}")
print(f"After  : {len(clean_ds):,}  (dropped {n_dropped:,} — {100 * n_dropped / len(raw_dataset):.2f}%)")

split_path = Path(cfg["paths"]["split_idxs"])

if not DEBUG_N and split_path.exists():
    loaded     = np.load(str(split_path))
    train_local = loaded["train"].tolist()
    test_local  = loaded["test"].tolist()
    train_data  = clean_ds.select(train_local)
    test_data   = clean_ds.select(test_local)
    print("Split cache found")
else:
    train_data, test_data, train_local, test_local = train_test_split(
        clean_ds, cfg["data"]["train_split"]
    )
    if not DEBUG_N:
        np.savez(str(split_path), train=np.array(train_local), test=np.array(test_local))

print(f"Train  : {len(train_data):,}")
print(f"Test   : {len(test_data):,}")

# ── label distribution chart ──────────────────────────────────────────────────

if Col.LABEL.value in train_data.column_names:
    sample_labels = [train_data[i][Col.LABEL.value] for i in range(min(5000, len(train_data)))]
    flat = [
        lbl for item in sample_labels
        for lbl in (item if isinstance(item, list) else [item])
        if lbl
    ]
    counts = Counter(flat).most_common(15)
    if counts:
        labels, vals = zip(*counts)
        fig, ax = plt.subplots(figsize=(11, 4), dpi=cfg["eval"]["figure_dpi"])
        ax.bar(range(len(labels)), vals)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
        ax.set_title("Top-15 categories — training set (5,000 sample)")
        ax.set_ylabel("Count")
        plt.tight_layout()
        fig.savefig(OUTPUTS / "fig_labels.png")
        plt.close(fig)
        print(f"\nLabel chart → {OUTPUTS / 'fig_labels.png'}")
else:
    print("No label column — distribution chart skipped")

# ── CLIP model + FAISS index ──────────────────────────────────────────────────

print("\nLoading CLIP model ...")
clip_model, clip_processor = load_clip_model(cfg["model"]["name"], DEVICE)

_index_path = "/tmp/debug_faiss.index" if DEBUG_N else cfg["paths"]["faiss_index"]
_embed_path = "/tmp/debug_embeddings.npy" if DEBUG_N else cfg["paths"]["embeddings"]

faiss_index, train_embeddings = load_or_build_faiss_index(
    train_dataset=train_data,
    model=clip_model,
    processor=clip_processor,
    device=DEVICE,
    batch_size=cfg["data"]["batch_size"],
    embedding_dim=cfg["model"]["embedding_dim"],
    index_path=_index_path,
    embeddings_path=_embed_path,
)

train_descriptions = [train_data[i][Col.DESC.value] for i in range(len(train_data))]
print(f"train_descriptions length: {len(train_descriptions):,}")

# ── BM25 index ────────────────────────────────────────────────────────────────

bm25_index = build_bm25_index(
    train_descriptions,
    k1=cfg["search"]["bm25_k1"],
    b=cfg["search"]["bm25_b"],
)
print(f"BM25 index built over {len(train_descriptions):,} documents")

# ── search context ────────────────────────────────────────────────────────────

ctx = SearchContext(
    model=clip_model,
    processor=clip_processor,
    device=DEVICE,
    faiss_index=faiss_index,
    bm25_index=bm25_index,
    rerank_candidate_pool=cfg["search"]["rerank_candidate_pool"],
    rerank_alpha=cfg["search"]["rerank_alpha"],
    expansion_max_synonyms=cfg["search"]["expansion_max_synonyms"],
)
print("SearchContext ready")

# ── text-to-image search demo ─────────────────────────────────────────────────

print("\n── Text-to-image search demo ──")
n_samples = cfg["eval"]["n_visual_samples"]
for i in range(n_samples):
    row   = test_data[i]
    query = row[Col.DESC.value]
    idxs, scores = search_by_text(query, k=5, ctx=ctx)
    images = [train_data[int(j)][Col.IMAGE.value] for j in idxs]
    titles = [f"score {s:.3f}" for s in scores]
    print(f"  Query: {query[:80]}")
    show_image_grid(images, titles, cols=5, figsize=(13, 3), dpi=cfg["eval"]["figure_dpi"])
    plt.gcf().savefig(OUTPUTS / f"fig_text_search_{i}.png")
    plt.close("all")

# ── image-to-image search demo ────────────────────────────────────────────────

print("\n── Image-to-image search demo ──")
for i in range(n_samples):
    row       = test_data[i]
    query_img = row[Col.IMAGE.value]
    idxs, scores = search_by_image(query_img, k=5, ctx=ctx)
    retrieved = [train_data[int(j)][Col.IMAGE.value] for j in idxs]

    fig, axes = plt.subplots(1, 6, figsize=(14, 3), dpi=cfg["eval"]["figure_dpi"])
    axes[0].imshow(query_img)
    axes[0].set_title("Query", fontsize=9, fontweight="bold")
    axes[0].axis("off")
    for ax, img, s in zip(axes[1:], retrieved, scores):
        ax.imshow(img)
        ax.set_title(f"{s:.3f}", fontsize=8)
        ax.axis("off")
    plt.suptitle("Image-to-image retrieval", fontsize=10)
    plt.tight_layout()
    fig.savefig(OUTPUTS / f"fig_img_search_{i}.png")
    plt.close(fig)

print(f"  Saved {n_samples} image-search grids → {OUTPUTS}/fig_img_search_*.png")

# ── query expansion demo ──────────────────────────────────────────────────────

print("\n── Query expansion demo ──")
demo_queries = [test_data[i][Col.DESC.value] for i in range(5)]
print("─" * 70)
for q in demo_queries:
    exp      = expand_query(q, max_synonyms=ctx.expansion_max_synonyms)
    idxs_orig, _ = search_by_text(q, k=5, ctx=ctx)
    idxs_exp, _  = search_by_text(exp, k=5, ctx=ctx)
    overlap  = len(set(idxs_orig.tolist()) & set(idxs_exp.tolist()))
    print(f"  Original : {q}")
    print(f"  Expanded : {exp}")
    print(f"  Top-5 overlap: {overlap}/5\n")

# ── re-ranking demo ───────────────────────────────────────────────────────────

print("── Re-ranking demo ──")
pool   = ctx.rerank_candidate_pool
demo_q = test_data[0][Col.DESC.value]

cand_idxs, cand_scores       = search_by_text(demo_q, k=pool, ctx=ctx)
reranked_idxs, reranked_scores = rerank(demo_q, cand_idxs, cand_scores, k=10, ctx=ctx)

orig_images     = [train_data[int(i)][Col.IMAGE.value] for i in cand_idxs[:5]]
reranked_images = [train_data[int(i)][Col.IMAGE.value] for i in reranked_idxs[:5]]

print(f"  Query: {demo_q[:80]}")
show_image_grid(orig_images, [f"{s:.3f}" for s in cand_scores[:5]],
                cols=5, figsize=(13, 3), dpi=cfg["eval"]["figure_dpi"])
plt.gcf().savefig(OUTPUTS / "fig_rerank_clip.png")
plt.close("all")

show_image_grid(reranked_images, [f"{s:.3f}" for s in reranked_scores[:5]],
                cols=5, figsize=(13, 3), dpi=cfg["eval"]["figure_dpi"])
plt.gcf().savefig(OUTPUTS / "fig_rerank_combined.png")
plt.close("all")

# ── evaluation ────────────────────────────────────────────────────────────────

print("\n── Evaluation — Recall@K ──")
N_EVAL = min(cfg["eval"]["n_eval_queries"], len(train_data))
TOP_K  = cfg["search"]["top_k_values"]
POOL   = ctx.rerank_candidate_pool

rng_eval      = np.random.default_rng(seed=99)
eval_positions = rng_eval.choice(len(train_data), size=N_EVAL, replace=False)
eval_descs     = [train_data[int(p)][Col.DESC.value] for p in eval_positions]

search_fns = {
    ModelKey.BM25:          lambda desc, k: bm25_search(desc, k, ctx),
    ModelKey.CLIP:          lambda desc, k: search_by_text(desc, k, ctx),
    ModelKey.CLIP_RERANK:   lambda desc, k: rerank(desc, *search_by_text(desc, max(POOL, k), ctx), k=k, ctx=ctx),
    ModelKey.CLIP_EXPANDED: lambda desc, k: search_by_text(expand_query(desc, ctx.expansion_max_synonyms), k, ctx),
}

all_results = run_evaluation(eval_descs, eval_positions, TOP_K, search_fns)

save_json(all_results, cfg["paths"]["results"])
print_results_table(all_results)
plot_metric_bars(all_results, dpi=cfg["eval"]["figure_dpi"])
plt.gcf().savefig(OUTPUTS / "fig_eval.png")
plt.close("all")
print(f"Eval chart → {OUTPUTS / 'fig_eval.png'}")

# ── error analysis ────────────────────────────────────────────────────────────

print("\n── Error analysis ──")
N_ERR    = cfg["eval"]["n_error_samples"]
failures = find_failures(
    eval_descs,
    eval_positions,
    search_fn=lambda desc, k: search_by_text(desc, k, ctx),
    top_k_values=TOP_K,
)

print(f"CLIP Recall@1 failures: {len(failures)} / {N_EVAL} ({100 * len(failures) / N_EVAL:.1f}%)")

for idx, f in enumerate(failures[:5]):
    gt_img   = train_data[f["gt_pos"]][Col.IMAGE.value]
    top1_img = train_data[f["top1_pos"]][Col.IMAGE.value]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6, 3), dpi=cfg["eval"]["figure_dpi"])
    ax1.imshow(gt_img)
    ax1.set_title("Ground truth", fontsize=9)
    ax1.axis("off")
    ax2.imshow(top1_img)
    ax2.set_title(f"Top-1 retrieved\n(score {f['top1_score']:.3f})", fontsize=9)
    ax2.axis("off")
    plt.suptitle(f"Query: {f['desc'][:60]}", fontsize=8)
    plt.tight_layout()
    fig.savefig(OUTPUTS / f"fig_failure_{idx}.png")
    plt.close(fig)

failure_df = pd.DataFrame(failures[:N_ERR])[["desc", "top1_score"]]
print("\nSample failure queries:")
print(failure_df.to_string(index=False))
print(f"\nFailure images → {OUTPUTS}/fig_failure_*.png")

# ── run summary ───────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("Run summary")
print("=" * 60)
print(f"  Dataset          : {cfg['data']['source']}")
print(f"  Model            : {cfg['model']['name']}")
print(f"  Train size       : {len(train_data):,}")
print(f"  Test size        : {len(test_data):,}")
print(f"  Eval queries     : {N_EVAL}")
print(f"  FAISS index size : {faiss_index.ntotal:,} vectors")
print(f"  Device           : {DEVICE}")
print(f"  Debug mode       : {'yes (' + str(DEBUG_N) + ' rows)' if DEBUG_N else 'no (full dataset)'}")
print()

saved_results = load_json(cfg["paths"]["results"])
print_results_table(saved_results)
plot_metric_bars(saved_results, title="Final Recall@K — all methods", dpi=cfg["eval"]["figure_dpi"])
plt.gcf().savefig(OUTPUTS / "fig_summary.png")
plt.close("all")

best_method = max(saved_results, key=lambda m: saved_results[m].get(Metric.RECALL_10.value, 0))
best_r10    = saved_results[best_method][Metric.RECALL_10.value]
print(f"Best method at Recall@10 : {best_method}  ({best_r10:.4f})")
print(f"Results saved to         : {cfg['paths']['results']}")
print(f"Summary chart            : {OUTPUTS / 'fig_summary.png'}")
print("\n✓ fashion_search.py completed successfully")
