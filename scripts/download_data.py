#!/usr/bin/env python
"""
Download Fashion200K from HuggingFace, run validation, and cache outputs/valid_idxs.npy.

Run from the project root:
    python scripts/download_data.py
    python scripts/download_data.py --force        # re-run even if cache exists
    python scripts/download_data.py --config path/to/config.yaml
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

import numpy as np
from datasets import load_dataset

from src.utils import load_config, print_validation_report
from src.data import canonicalise_hf_columns, validate_dataset, build_valid_indices
from src.constants import FATAL_ISSUES


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and validate Fashion200K")
    parser.add_argument("--force", action="store_true",
                        help="Re-run validation even if cache exists")
    parser.add_argument("--config", default="config.yaml",
                        help="Path to config.yaml (default: config.yaml)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    outputs_dir = Path(cfg["paths"]["outputs_dir"])
    outputs_dir.mkdir(parents=True, exist_ok=True)
    valid_idxs_path = Path(cfg["paths"]["valid_idxs"])

    if valid_idxs_path.exists() and not args.force:
        valid_idxs = np.load(str(valid_idxs_path)).tolist()
        print(f"Cache already exists: {valid_idxs_path}")
        print(f"  {len(valid_idxs):,} valid rows. Use --force to re-run validation.")
        return

    token = os.environ.get("HF_TOKEN")
    print(f"Downloading {cfg['data']['source']} from HuggingFace ...")
    dataset = load_dataset(cfg["data"]["source"], split=cfg["data"]["hf_split"], token=token)
    dataset = canonicalise_hf_columns(dataset, cfg)
    print(f"Downloaded: {len(dataset):,} rows  |  columns: {dataset.column_names}")

    issues = validate_dataset(
        dataset,
        min_desc_words=cfg["data"]["min_desc_words"],
        min_image_px=cfg["data"]["min_image_px"],
        image_validation_sample=cfg["data"]["image_validation_sample"],
    )
    print_validation_report(issues, len(dataset))

    valid_idxs = build_valid_indices(issues, FATAL_ISSUES, n_total=len(dataset))
    np.save(str(valid_idxs_path), np.array(valid_idxs))
    print(f"Saved {len(valid_idxs):,} valid indices → {valid_idxs_path}")


if __name__ == "__main__":
    main()
