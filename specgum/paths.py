"""Portable path resolution for the SpecGUM public release repository.

All directories default to locations inside the repository root and can be
overridden via environment variables for cluster or read-only storage setups:
  - SPECGUM_RAW_DIR      (default: <repo>/data/raw)
  - SPECGUM_DATA_DIR     (default: <repo>/data)
  - SPECGUM_RESULTS_DIR  (default: <repo>/results)
  - SPECGUM_FIGURES_DIR  (default: <repo>/figures)
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def get_raw_dir() -> Path:
    return Path(os.environ.get("SPECGUM_RAW_DIR", REPO_ROOT / "data" / "raw")).resolve()


def get_data_dir() -> Path:
    return Path(os.environ.get("SPECGUM_DATA_DIR", REPO_ROOT / "data")).resolve()


def get_results_dir() -> Path:
    return Path(os.environ.get("SPECGUM_RESULTS_DIR", REPO_ROOT / "results")).resolve()


def get_figures_dir() -> Path:
    return Path(os.environ.get("SPECGUM_FIGURES_DIR", REPO_ROOT / "figures")).resolve()
