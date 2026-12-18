"""src/data.py — ambil data, VALIDASI, lalu split.

Checkpoint pertama pipeline: data rusak dihentikan di sini, bukan setelah model jadi.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import FEATURES, TARGET
from app.logging_config import get_logger

log = get_logger("data")


class DataValidationError(ValueError):
    """Data tidak layak dipakai untuk training."""


def load_data(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} tidak ada.")
    df = pd.read_csv(path)
    log.info("data_loaded", extra={"fields": {"path": str(path), "rows": len(df), "cols": len(df.columns)}})
    return df


def validate(df: pd.DataFrame, min_rows: int = 500) -> pd.DataFrame:
    """Cek skema & isi data. Kalau ada masalah -> DataValidationError (pipeline berhenti)."""
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        log.error("data_validation_failed", extra={"fields": {"missing_columns": missing}})
        raise DataValidationError(f"Kolom wajib tidak ada: {missing}")

    problems = []
    if len(df) < min_rows:
        problems.append(f"baris cuma {len(df)} (< {min_rows})")
    nulls = df[FEATURES + [TARGET]].isna().sum()
    if nulls.any():
        problems.append(f"ada nilai kosong: {nulls[nulls > 0].to_dict()}")
    if (df[["GrLivArea", "1stFlrSF", "LotArea"]] <= 0).any().any():
        problems.append("ada luas <= 0")
    if (df[["GarageArea", "TotalBsmtSF", "FullBath", "TotRmsAbvGrd"]] < 0).any().any():
        problems.append("ada nilai negatif pada fitur non-negatif")
    if (~df["OverallQual"].between(1, 10)).any():
        problems.append("OverallQual harus di antara 1 sampai 10")
    if (df[TARGET] <= 0).any():
        problems.append("ada harga <= 0")
    if problems:
        log.error("data_validation_failed", extra={"fields": {"problems": problems}})
        raise DataValidationError("; ".join(problems))

    log.info("data_validated", extra={"fields": {"rows": len(df), "n_features": len(FEATURES)}})
    return df


def split(df: pd.DataFrame, test_size: float, random_state: int):
    """Train/test split dengan seed tetap -> test set SAMA untuk setiap run (adil dibandingkan)."""
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=test_size, random_state=random_state
    )
    log.info("data_split", extra={"fields": {"train_rows": len(X_train), "test_rows": len(X_test), "test_size": test_size}})
    return X_train, X_test, y_train, y_test


def file_hash(path: str | Path) -> str:
    """Sidik jari file data (12 karakter pertama SHA-256) -> 'dilatih pakai data yang mana?'"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
