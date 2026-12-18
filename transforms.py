"""transforms.py — shared series construction & the ONE canonical chronological split.

Every model (RV-based or return-based) must import SPLIT from here so the
assert `train.index.max() < test.index.min()` holds system-wide.
Zero look-ahead: the 80/20 boundary is fixed on the merged daily index
BEFORE any model sees any holdout value.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config

RV_WINDOW = 20  # 20-day realized volatility window


def load_merged() -> pd.DataFrame:
    """Load the cached merged dataset (offline-first; PRD §3 fallback)."""
    df = pd.read_csv(
        config.CACHED_DIR / "merged_daily.csv", index_col=0, parse_dates=True
    )
    df = df.sort_index()
    if not df.index.is_monotonic_increasing:
        raise ValueError("merged index not strictly ascending")
    if (df.isna().sum().sum() > 0) or ((df == ".").any().any()):
        raise ValueError("leftover NaN or '.' string in cached data")
    return df


def build_features(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Return (r100, rv20, var_shocks).

    r100  : DEXINUS daily log returns scaled x100 (GARCH target, %)
    rv20  : 20-day annualized realized volatility of log returns (%)
    shocks: stationary VAR input frame (log returns / first differences)
    """
    fx = df["DEXINUS"]
    r = np.log(fx).diff()
    r100 = 100.0 * r
    rv20 = r.rolling(RV_WINDOW).std() * np.sqrt(config.TRADING_DAYS) * 100.0
    shocks = pd.DataFrame(
        {
            "FX_LR": r100,
            "BRENT_LR": 100.0 * np.log(df["DCOILBRENTEU"]).diff(),
            "DGS10_FD": df["DGS10"].diff(),
            "DTWEXBGS_LR": 100.0 * np.log(df["DTWEXBGS"]).diff(),
            "VIX_FD": df["VIXCLS"].diff(),
        }
    )
    return r100, rv20, shocks


def chronological_split() -> dict:
    """Compute (and cache) the single canonical 80/20 split boundary dates.

    Boundary is computed on the merged daily index; every downstream frame
    (rv20, r100, shocks) slices on these DATES, never re-samples its own.
    """
    df = load_merged()
    n = len(df)
    cut = int(np.floor(config.TRAIN_FRAC * n))
    train_end = df.index[cut - 1]
    test_start = df.index[cut]
    info = {
        "n_total": int(n),
        "train_rows": int(cut),
        "test_rows": int(n - cut),
        "train_end_date": str(train_end.date()),
        "test_start_date": str(test_start.date()),
        "train_frac": config.TRAIN_FRAC,
        "rule": "single chronological cut on merged index; zero shuffling",
    }
    if not train_end < test_start:
        raise ValueError("leakage: train_end >= test_start")
    (config.RESULTS_DIR / "split.json").write_text(json.dumps(info, indent=2))
    return info


SPLIT_INFO = chronological_split()
TRAIN_END = pd.Timestamp(SPLIT_INFO["train_end_date"])
TEST_START = pd.Timestamp(SPLIT_INFO["test_start_date"])


def split_frames() -> tuple[pd.Series, pd.Series, pd.DataFrame, pd.Series]:
    """Return (r100, rv20, shocks, rv20_clean) fully aligned to the canonical split."""
    df = load_merged()
    r100, rv20, shocks = build_features(df)
    return r100, rv20, shocks, rv20.dropna()


def train_test(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Slice any dated series with the canonical split dates."""
    return series[series.index <= TRAIN_END], series[series.index >= TEST_START]


if __name__ == "__main__":
    print(json.dumps(SPLIT_INFO, indent=2))
    r100, rv20, shocks, rv20c = split_frames()
    tr, te = train_test(rv20c)
    print(f"rv20 clean rows={len(rv20c)} train={len(tr)} test={len(te)}")
    print(
        f"train end {tr.index.max().date()} < test start {te.index.min().date()}: "
        f"{tr.index.max() < te.index.min()}"
    )
    print(f"rv20 last value: {rv20c.iloc[-1]:.3f}% on {rv20c.index[-1].date()}")
    print(f"rv20 train p75/p90: {tr.quantile(0.75):.3f} / {tr.quantile(0.90):.3f}")
