#!/usr/bin/env python
"""
Bayesian hyperparameter optimisation for the multimodal fashion search system.
Uses Optuna TPE sampler to maximise Recall@10 for the CLIP+rerank method.

Prerequisites — run these first:
    python scripts/download_data.py         # validation cache
    jupyter notebook multimodal_fashion_search.ipynb  # run Cells 1–8
    # Cells 1–8 build outputs/faiss.index and outputs/train_embeddings.npy

Usage (from project root):
    python scripts/optimise.py                     # 8 hours (default)
    python scripts/optimise.py --timeout 3600      # 1 hour test run
    python scripts/optimise.py --trials 50         # fixed trial count
    python scripts/optimise.py                     # auto-resumes if DB exists

Parameters tuned:
    rerank_alpha          CLIP vs BM25 blend weight
    rerank_candidate_pool candidates passed from CLIP to BM25 re-ranker
    bm25_k1               BM25 term-frequency saturation
    bm25_b                BM25 document-length normalisation

Outputs:
    outputs/optuna_study.db      SQLite study (resumable)
    outputs/best_params.json     Best parameters and score
    outputs/optuna_history.png   Optimisation history chart
    outputs/optuna_importances.png  Parameter importance chart
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Suppress macOS duplicate libomp warning (faiss + torch both link OpenMP)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import numpy as np
import faiss
import torch
import optuna
from optuna.samplers import TPESampler
from rank_bm25 import BM25Okapi

from src.utils import load_config, compute_recall_at_k
from src.constants import Col, RECALL_K_MAP
from src.data import canonicalise_hf_columns, clean_dataset
from src.embeddings import load_clip_model
from src.search import SearchContext, search_by_text, rerank

# ── tuning constants ────────────────────────────────────────────────────────
N_OPT_QUERIES = 200      # queries evaluated per trial; balances speed vs precision
OPT_SEED      = 77       # kept separate from final eval seed (99) to avoid leakage
STUDY_NAME    = "fashion-search-hpo"
DEFAULT_TIMEOUT = 8 * 3600  # seconds


# ── helpers ─────────────────────────────────────────────────────────────────

def _check_prerequisites(cfg: dict) -> None:
    required = [cfg["paths"]["faiss_index"], cfg["paths"]["embeddings"],
                cfg["paths"]["valid_idxs"], cfg["paths"]["split_idxs"]]
    missing = [p for p in required if not Path(p).exists()]
    if missing:
        print("\nMissing required cache files (run the notebook Cells 1–8 first):")
        for p in missing:
            print(f"  {p}")
        sys.exit(1)


def _load_artifacts(cfg: dict):
    """Load FAISS index, pre-tokenised BM25 corpus, and training descriptions."""
    token = os.environ.get("HF_TOKEN")

    from datasets import load_dataset

    valid_idxs = np.load(cfg["paths"]["valid_idxs"]).tolist()
    split      = np.load(cfg["paths"]["split_idxs"])
    train_local = split["train"].tolist()

    print("Loading dataset from HuggingFace (uses local cache if available) ...")
    raw = load_dataset(cfg["data"]["source"], split=cfg["data"]["hf_split"], token=token)
    raw = canonicalise_hf_columns(raw, cfg)
    clean_ds   = clean_dataset(raw, valid_idxs, cfg["data"]["max_desc_chars"])
    train_data = clean_ds.select(train_local)
    print(f"  Train set : {len(train_data):,} rows")

    faiss_index = faiss.read_index(cfg["paths"]["faiss_index"])
    print(f"  FAISS     : {faiss_index.ntotal:,} vectors")

    train_descriptions = [train_data[i][Col.DESC.value] for i in range(len(train_data))]
    tokenised_corpus   = [d.lower().split() for d in train_descriptions]

    return faiss_index, train_data, train_descriptions, tokenised_corpus


def _build_eval_set(train_data, n_queries: int):
    """Fixed query subset used across all trials for fair comparison."""
    rng = np.random.default_rng(seed=OPT_SEED)
    positions = rng.choice(len(train_data), size=min(n_queries, len(train_data)), replace=False)
    descs = [train_data[int(p)][Col.DESC.value] for p in positions]
    return descs, positions


# ── objective ───────────────────────────────────────────────────────────────

def objective(trial, *, faiss_index, tokenised_corpus, model, processor,
              device, eval_descs, eval_positions, top_k_values):
    """
    Suggest hyperparameters, rebuild BM25, run CLIP+rerank evaluation.
    Returns Recall@10 on the fixed N_OPT_QUERIES subset.
    """
    rerank_alpha          = trial.suggest_float("rerank_alpha",          0.30, 0.97, step=0.01)
    rerank_candidate_pool = trial.suggest_int(  "rerank_candidate_pool", 20,   150,  step=5)
    bm25_k1               = trial.suggest_float("bm25_k1",               0.5,  3.0,  step=0.05)
    bm25_b                = trial.suggest_float("bm25_b",                 0.0,  1.0,  step=0.05)

    # Rebuild BM25 with trial k1/b (~5–10 s); tokenised corpus is pre-built
    bm25_index = BM25Okapi(tokenised_corpus, k1=bm25_k1, b=bm25_b)

    ctx = SearchContext(
        model=model,
        processor=processor,
        device=device,
        faiss_index=faiss_index,
        bm25_index=bm25_index,
        rerank_candidate_pool=rerank_candidate_pool,
        rerank_alpha=rerank_alpha,
        expansion_max_synonyms=3,
    )

    pool_k = max(rerank_candidate_pool, max(top_k_values))
    hits_at_10 = 0
    for desc, gt_pos in zip(eval_descs, eval_positions):
        cand_idxs, cand_scores = search_by_text(desc, pool_k, ctx)
        top_idxs, _            = rerank(desc, cand_idxs, cand_scores, max(top_k_values), ctx)
        hits_at_10 += compute_recall_at_k(top_idxs, int(gt_pos), 10)

    return hits_at_10 / len(eval_descs)


# ── callback ─────────────────────────────────────────────────────────────────

def _trial_callback(study, trial):
    is_best = trial.value == study.best_value
    tag     = " ◀ NEW BEST" if is_best else ""
    p       = trial.params
    print(
        f"Trial {trial.number:4d} | "
        f"Recall@10={trial.value:.4f}{tag:12s} | "
        f"alpha={p['rerank_alpha']:.2f}  "
        f"pool={p['rerank_candidate_pool']:3d}  "
        f"k1={p['bm25_k1']:.2f}  "
        f"b={p['bm25_b']:.2f}"
    )


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Optuna HPO for multimodal fashion search")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT,
                        help="Wall-clock budget in seconds (default: 28800 = 8 h)")
    parser.add_argument("--trials",  type=int, default=None,
                        help="Fixed trial count instead of timeout")
    parser.add_argument("--queries", type=int, default=N_OPT_QUERIES,
                        help=f"Queries per trial (default: {N_OPT_QUERIES})")
    parser.add_argument("--config",  default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    _check_prerequisites(cfg)

    outputs_dir = Path(cfg["paths"]["outputs_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hours  = args.timeout // 3600
    mins   = (args.timeout % 3600) // 60

    print(f"\n{'='*60}")
    print(f"  Multimodal Fashion Search — Hyperparameter Optimisation")
    print(f"{'='*60}")
    print(f"  Device  : {device}")
    print(f"  Budget  : {hours}h {mins}m  ({args.timeout:,} s)")
    print(f"  Queries : {args.queries} per trial")
    print(f"  Study   : {cfg['paths']['optuna_db']}")
    print(f"{'='*60}\n")

    print("Loading CLIP model ...")
    model, processor = load_clip_model(cfg["model"]["name"], device)

    faiss_index, train_data, _, tokenised_corpus = _load_artifacts(cfg)
    eval_descs, eval_positions = _build_eval_set(train_data, args.queries)

    top_k_values = cfg["search"]["top_k_values"]

    # Print baseline with current config values so we know what we're beating
    print("\nBaseline (current config.yaml values):")
    print(f"  rerank_alpha          = {cfg['search']['rerank_alpha']}")
    print(f"  rerank_candidate_pool = {cfg['search']['rerank_candidate_pool']}")
    print(f"  bm25_k1               = {cfg['search']['bm25_k1']}")
    print(f"  bm25_b                = {cfg['search']['bm25_b']}")
    print()

    # Create / resume study
    storage_url = f"sqlite:///{outputs_dir / 'optuna_study.db'}"
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    study = optuna.create_study(
        study_name=STUDY_NAME,
        direction="maximize",
        sampler=TPESampler(seed=42, n_startup_trials=20),
        storage=storage_url,
        load_if_exists=True,   # always auto-resume if DB exists
    )

    n_existing = len(study.trials)
    if n_existing > 0:
        print(f"Resuming study — {n_existing} trials already completed.")
        print(f"Previous best : Recall@10={study.best_value:.4f}\n")

    print("─" * 70)
    print(f"{'Trial':>6}  {'Recall@10':>10}  {'alpha':>6}  {'pool':>5}  {'k1':>5}  {'b':>5}")
    print("─" * 70)

    study.optimize(
        lambda trial: objective(
            trial,
            faiss_index=faiss_index,
            tokenised_corpus=tokenised_corpus,
            model=model,
            processor=processor,
            device=device,
            eval_descs=eval_descs,
            eval_positions=eval_positions,
            top_k_values=top_k_values,
        ),
        timeout=args.timeout if args.trials is None else None,
        n_trials=args.trials,
        callbacks=[_trial_callback],
        show_progress_bar=False,
        gc_after_trial=True,
    )

    # ── results ──────────────────────────────────────────────────────────────
    best        = study.best_params
    best_recall = study.best_value
    n_trials    = len(study.trials)

    print("─" * 70)
    print(f"\n{'='*60}")
    print(f"  Optimisation complete — {n_trials} trials run")
    print(f"{'='*60}")
    print(f"  Best Recall@10 (CLIP+rerank) : {best_recall:.4f}")
    print(f"\n  Best parameters found:")
    print(f"    rerank_alpha          : {best['rerank_alpha']:.2f}  "
          f"(was {cfg['search']['rerank_alpha']})")
    print(f"    rerank_candidate_pool : {best['rerank_candidate_pool']}  "
          f"(was {cfg['search']['rerank_candidate_pool']})")
    print(f"    bm25_k1               : {best['bm25_k1']:.2f}  "
          f"(was {cfg['search']['bm25_k1']})")
    print(f"    bm25_b                : {best['bm25_b']:.2f}  "
          f"(was {cfg['search']['bm25_b']})")
    print(f"\n  To apply: update config.yaml with these values,")
    print(f"  then run: Kernel → Restart & Run All in the notebook.")

    # Save best params to JSON
    output = {
        "best_recall_at_10": best_recall,
        "n_trials": n_trials,
        "n_queries_per_trial": args.queries,
        "opt_seed": OPT_SEED,
        "params": best,
        "baseline": {
            "rerank_alpha":          cfg["search"]["rerank_alpha"],
            "rerank_candidate_pool": cfg["search"]["rerank_candidate_pool"],
            "bm25_k1":               cfg["search"]["bm25_k1"],
            "bm25_b":                cfg["search"]["bm25_b"],
        },
    }
    out_path = Path(cfg["paths"]["best_params"])
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved → {out_path}")

    # Visualisation (requires plotly + kaleido)
    try:
        fig = optuna.visualization.plot_optimization_history(study)
        fig.update_layout(title="CLIP+rerank Recall@10 optimisation history")
        fig.write_image(str(outputs_dir / "optuna_history.png"))

        if n_trials >= 30:
            fig2 = optuna.visualization.plot_param_importances(study)
            fig2.write_image(str(outputs_dir / "optuna_importances.png"))

        print(f"  Plots saved  → {outputs_dir}/optuna_history.png")
    except Exception as e:
        print(f"  (Plots skipped: {e})")


if __name__ == "__main__":
    main()
