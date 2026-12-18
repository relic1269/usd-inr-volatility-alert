# What Broke & What I Changed — v1-ftba engineering log

Honest record of real snags hit while building, and the fix. No fabricated
war stories; every entry below is reproducible from the repo.

## 1. Frankfurter v2 endpoint shrinkage (found 2026-12-17)
**Broke:** Only `https://api.frankfurter.dev/v2/rate/usd/inr` responds. The
historical-range endpoints (`/v2/2026-11-01..2026-12-16?...`) and `/v2/latest`
all return HTTP 404 on v2 — verified with four separate probes.
**Changed:** The live bridge uses the single-day rate endpoint only. We never
backfill gaps from it (it cannot), and we never invent numbers: the H.10 gap
is bridged for *display* by the single live print and flagged via the
staleness detector (`data_loader.staleness_days`), limit 7 business days.

## 2. PRD row-count estimates vs measured reality (found 2026-12-17)
**Broke:** The PRD estimated ~2,751 valid trading days for DEXINUS
2016–2026. Measured: 2,855 rows pulled, **121 `'.'` holiday prints dropped**,
and after the inner join across all five series the merged panel has **2,681
rows** (oil/US-holiday calendars differ per series; inner join costs more).
**Changed:** All splits, percentiles and scorecards use the measured 2,681-row
panel: 2,144 train / 537 test, boundary 2024-10-02 → 2024-10-03. Exact
per-series missing counts live in `data/cached/audit.json` and go in the report
(as the PRD itself demands: "record exact missing-value counts").

## 3. Staleness-argument bug caught before delivery (found 2026-12-17)
**Broke:** The first version of `staleness_days()` had its arguments swapped,
reporting the Dec-11 → Dec-17 H.10 lag as 0 business days instead of 4.
**Changed:** Reordered to a span-based count; re-ran and confirmed gap = 4 bd
(under the 7-day limit, so `data_status: ok` with lag recorded). Lesson
baked into the assert suite: staleness must be tested both directions.

## 4. IGARCH boundary in GARCH MLE (found 2026-12-17, models_advanced.py)
**Broke:** Unconstrained GARCH(1,1) MLE on train returns returns
alpha1 + beta1 = 1.000000 (IGARCH) under both normal and t errors — the
persistence < 1 assert would fail and the variance process would be
non-stationary. **Changed:** Constrained MLE (SLSQP on the arch `fix()`
log-likelihood, cap alpha1 + beta1 <= 0.999); costs 0.49 (t) / 0.71 (normal)
log-points; unconstrained estimates kept in `results/garch_params.json`
for transparency. Persistence = 0.9990, half-life ≈ 693 days.

## 5. ARCH package forecast slicing bug (found 2026-12-17, models_advanced.py)
**Broke:** With `reindex=True`, row p of arch's h.1 forecast frame indexes
the *origin*, not the absolute position — the first test-window slice
produced 537 all-NaN forecasts. **Changed:** Caught by an assertion,
re-sliced by origin date; validated against a manual GARCH recursion
(agreement to 1.7e-18).

## 6. Refusal branch crashed on None rv20 (found 2026-12-17, test_alerts.py)
**Broke:** Assert 14 (strip a required field -> refuse, not guess) crashed
with `TypeError: unsupported format string passed to NoneType.__format__`
in the draft renderer — a real contract bug the suite itself caught on its
first run. **Changed:** `render_email_draft` now takes the refusal branch
whenever rv20 is missing; re-run passed. This is the assert suite doing its
job: it found the exact failure mode the PRD said it must.

## 7. Two runtime lessons worth recording
- `statsmodels` `ARIMA.extend()` rejects date-indexed pandas input it did
  not fit on — pass numpy arrays.
- EWMA staleness argument order matters; the contemporaneous RiskMetrics
  recursion (variance at t uses return t) matches rv20's information set and
  performs slightly better (MAE 0.432 vs 0.458) than a strictly lagged one.

