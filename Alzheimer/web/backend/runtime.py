"""Where the model system lives and cached access to its fitted models and result files.

The API reuses the `mci_risk` package of the Python system (models, validation of hand-entered data, ADNI import,
patient store), so the web app and the Streamlit app give the same estimates and share one patient store.
MCI_RISK_SYSTEM_DIR points to the system folder (default: ../../system next to this web folder).
"""
from __future__ import annotations

import json
import os
import sys
from functools import cache
from pathlib import Path

import pandas as pd
from fastapi import HTTPException

DEFAULT_SYSTEM_DIR = Path(__file__).resolve().parents[2] / "system"


def system_dir() -> Path:
    return Path(os.environ.get("MCI_RISK_SYSTEM_DIR", DEFAULT_SYSTEM_DIR)).expanduser().resolve()


def ensure_package() -> Path:
    """Put the system folder on sys.path (once); 503 when the mci_risk package is not there."""
    root = system_dir()
    if not (root / "mci_risk").is_dir():
        raise HTTPException(503, "The MCI model package was not found. Set MCI_RISK_SYSTEM_DIR to the folder "
                                 "that contains mci_risk/ and runs/.")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def runs_dir() -> Path:
    return ensure_package() / "runs"


@cache
def run_json(name: str) -> dict:
    path = runs_dir() / name
    if not path.is_file():
        raise HTTPException(503, f"Result file runs/{name} is missing. Run the training scripts first.")
    return json.loads(path.read_text(encoding="utf-8"))


@cache
def run_csv(name: str) -> pd.DataFrame | None:
    """A results table, or None when it has not been produced yet."""
    path = runs_dir() / name
    return pd.read_csv(path) if path.is_file() else None


@cache
def resources() -> dict:
    """Fitted models used for prediction (available-data set) and for the four-model comparison (paired set)."""
    return dict(prep=run_json("preprocessing.json"), available=run_json("secondary_models.json"),
                paired=run_json("models.json"), boot_available=run_json("bootstrap_secondary.json"),
                boot_paired=run_json("bootstrap_paired.json"), cohort=run_json("cohort_risk.json"))


def has_training_cohort() -> bool:
    """Participant-level training tables exist (runs/train_inputs.csv, written by `train.py --inputs-only`)."""
    return (runs_dir() / "train_inputs.csv").is_file()


@cache
def training_inputs() -> pd.DataFrame:
    """Every MCI visit of the 80% training participants (the model inputs used to build the models)."""
    if not has_training_cohort():
        raise HTTPException(404, "The ADNI training data are not available: run `python train.py --inputs-only` "
                                 "in the system folder (needs data/train).")
    frame = pd.read_csv(runs_dir() / "train_inputs.csv", parse_dates=["t0"])
    return frame.sort_values(["RID", "t0"]).reset_index(drop=True)


@cache
def training_landmarks() -> pd.DataFrame | None:
    """Labelled training visits (with the follow-up outcome); None when not available."""
    path = runs_dir() / "train_landmarks.csv"
    return pd.read_csv(path, parse_dates=["t0"]) if path.is_file() else None


def clear_caches() -> None:
    for f in (run_json, run_csv, resources, training_inputs, training_landmarks):
        f.cache_clear()
