"""Central configuration for v1-ftba.

Single source of truth for window, split, thresholds and endpoints.
Values here are scope constants from the PRD; alert thresholds are NOT
hardcoded here — they are computed from the training set (see thresholds.py)
to enforce zero look-ahead bias.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CACHED_DIR = DATA_DIR / "cached"
FIG_DIR = REPO_ROOT / "figures"
RESULTS_DIR = REPO_ROOT / "results"

for _d in (DATA_DIR, RAW_DIR, CACHED_DIR, FIG_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- data window
START_DATE = "2016-01-01"
END_DATE = "2026-12-18"

# FRED series (one series per fredgraph.csv URL — PRD §4)
FRED_SERIES = {
    "DEXINUS": "USD/INR spot rate (target)",
    "DCOILBRENTEU": "Brent crude spot",
    "DGS10": "US 10Y Treasury yield",
    "DTWEXBGS": "Nominal Broad US Dollar Index",
    "VIXCLS": "CBOE VIX index",
}
FRED_CSV_URL = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv"
    "?id={sid}&cosd={cosd}&coed={coed}"
)

# Frankfurter v2 live bridge (no key; cache to respect abuse limits).
# NOTE (What Broke #2): only /v2/rate/usd/inr responds; historical range
# and /v2/latest endpoints return 404 as of 2026-12-17.
FRANKFURTER_URL = "https://api.frankfurter.dev/v2/rate/usd/inr"

# H.10 weekly release lag (business days) beyond which data is "stale"
FRED_STALENESS_LIMIT_DAYS = 7

# ---------------------------------------------------------------- split rule
TRAIN_FRAC = 0.80  # chronological 80/20, zero shuffling (PRD §4)

# ---------------------------------------------------------------- alert tiers
ALERT_PCTS = {"green_max": 75, "amber_max": 90}  # training-set percentiles

# ---------------------------------------------------------------- EWMA link
SES_ALPHA = 0.06          # == RiskMetrics EWMA lambda = 0.94 (1 - lambda)
EWMA_LAMBDA = 0.94

# ---------------------------------------------------------------- risk math
VAR_NOTIONAL_USD = 10_000_000
VAR_HORIZON_DAYS = 21
VAR_Z = 1.645               # 95% one-sided
TRADING_DAYS = 252

# ---------------------------------------------------------------- misc
RANDOM_SEED = 42
