"""Data loading. Deterministic; no LLM."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED = {"player", "era", "batting_average", "innings"}


def load(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")
    df["batting_average"] = df["batting_average"].astype(float)
    df["innings"] = df["innings"].astype(int)
    return df
