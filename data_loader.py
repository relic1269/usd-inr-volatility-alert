"""data_loader.py — FRED + Frankfurter v2 ingestion for v1-ftba.

PRD §4 mandatory parsing rules:
  * one series ID per fredgraph.csv URL
  * hyphenated YYYY-MM-DD dates only (compact YYYYMMDD is ignored by FRED)
  * na_values="." (holiday/missing prints arrive as '.' or empty)
  * validate HTTP Content-Type and row counts; never silent zero-fill
  * record exact missing-value counts for the audit

"What Broke" #2 (verified 2026-12-17): only https://api.frankfurter.dev/v2/rate/usd/inr
responds on v2; historical-range and /latest endpoints 404 -> live bridge is
single-day only, so the H.10 gap is bridged with a flag, not invented numbers.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import pandas as pd
import requests

import config

FRANKFURTER_TIMEOUT = 30
FRED_TIMEOUT = 60
MIN_ROWS = 2000  # sanity floor for 2016..2026 daily window
FRED_SLEEP = 1.0  # politeness between pulls


def _http(url: str, timeout: float) -> requests.Response:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp


def fetch_fred_series(sid: str) -> pd.Series:
    """Download ONE FRED series via public fredgraph.csv (no API key)."""
    url = config.FRED_CSV_URL.format(sid=sid, cosd=config.START_DATE, coed=config.END_DATE)
    resp = _http(url, FRED_TIMEOUT)
    ctype = resp.headers.get("Content-Type", "")
    if "csv" not in ctype.lower():
        raise ValueError(
            f"{sid}: unexpected Content-Type {ctype!r} — refusing to parse"
        )
    from io import StringIO

    raw = pd.read_csv(StringIO(resp.text), na_values=["."])
    if raw.empty or len(raw.columns) < 2:
        raise ValueError(f"{sid}: empty/short CSV — refusing to parse")
    if raw.columns[0] != "observation_date":
        raise ValueError(f"{sid}: unexpected first column {raw.columns[0]!r}")
    if len(raw) < MIN_ROWS:
        raise ValueError(
            f"{sid}: only {len(raw)} rows (< {MIN_ROWS}) — likely a date-format problem"
        )
    s = raw.iloc[:, 1].astype(float)
    s.index = pd.to_datetime(raw.iloc[:, 0], format="%Y-%m-%d")
    s.index.name = "date"
    s.name = sid
    # persist the raw pull so the assert suite can prove no silent
    # zero-fill: every merged value must exist in the raw source
    (config.RAW_DIR / f"{sid}.csv").write_text(resp.text)
    return s


def validate_frankfurter_payload(j: object) -> dict:
    """Validate a Frankfurter v2 rate response. Returns {"ok":...} dict.

    Used both by fetch_frankfurter_live() and by the assert suite, so the
    tested contract IS the production contract (PRD §6 data integrity).
    """
    if not isinstance(j, dict) or not {"date", "base", "quote", "rate"} <= set(j):
        return {"ok": False, "error": "missing required JSON fields"}
    rate = j.get("rate")
    if not (isinstance(rate, (int, float)) and not isinstance(rate, bool) and rate > 0):
        return {"ok": False, "error": f"rate not positive numeric: {rate!r}"}
    try:  # ISO date check
        datetime.strptime(str(j["date"]), "%Y-%m-%d")
    except ValueError:
        return {"ok": False, "error": f"date not ISO YYYY-MM-DD: {j['date']!r}"}
    return {
        "ok": True,
        "date": str(j["date"]),
        "base": str(j["base"]),
        "quote": str(j["quote"]),
        "rate": float(rate),
    }


def fetch_frankfurter_live() -> dict:
    """Live USD/INR spot via Frankfurter v2. Returns dict with explicit
    ok flag; NEVER silently defaults or zero-fills (PRD failure mode)."""
    try:
        resp = _http(config.FRANKFURTER_URL, FRANKFURTER_TIMEOUT)
        ctype = resp.headers.get("Content-Type", "")
        if "json" not in ctype.lower():
            return {"ok": False, "error": f"non-JSON Content-Type {ctype!r}"}
        out = validate_frankfurter_payload(resp.json())
        if out["ok"]:
            out["fetched_at_utc"] = datetime.now(timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        return out
    except Exception as e:  # noqa: BLE001 — explicit refusal, not a guess
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def staleness_days(last_fred_date: pd.Timestamp, ref: pd.Timestamp) -> int:
    """Business-day lag between last FRED print and reference/live date.

    Order-safe: always counts the bdate span between the two dates.
    """
    lo, hi = sorted([last_fred_date, ref])
    return max(len(pd.bdate_range(start=lo, end=hi)) - 1, 0)


def build_dataset() -> tuple[pd.DataFrame, dict]:
    """Pull all 5 FRED series, merge inner-join on common dates, audit.

    Returns (merged_df, audit) where audit has exact missing counts,
    staleness metadata, and the Frankfurter live reading (or refusal).
    """
    audit: dict = {"fetched_at_utc": datetime.now(timezone.utc).isoformat()}
    series: dict[str, pd.Series] = {}
    for i, sid in enumerate(config.FRED_SERIES):
        if i:
            time.sleep(FRED_SLEEP)  # politeness
        s = fetch_fred_series(sid)
        raw_na = int(s.isna().sum())
        # drop the NA holiday prints but record them in the audit
        audit[sid] = {
            "rows_pulled": int(len(s)),
            "na_dropped": raw_na,
            "first_date": str(s.index.min().date()),
            "last_date": str(s.index.max().date()),
        }
        series[sid] = s.dropna()

    df = pd.concat(series, axis=1, join="inner").sort_index()
    if not df.index.is_monotonic_increasing:
        raise ValueError("dates not strictly ascending after merge")

    live = fetch_frankfurter_live()
    audit["frankfurter_live"] = live
    stale_days = None
    if live["ok"]:
        # staleness measured on the TARGET series (DEXINUS H.10 print lag)
        stale_days = staleness_days(
            series["DEXINUS"].index.max(), pd.Timestamp(live["date"])
        )
        audit["live_vs_fred_gap_bd"] = stale_days
        audit["fred_target_last_date"] = str(series["DEXINUS"].index.max().date())
    audit["data_status"] = (
        "ok" if live["ok"] and (stale_days is None or stale_days <= config.FRED_STALENESS_LIMIT_DAYS) else "data unavailable / stale"
    )

    out = config.CACHED_DIR / "merged_daily.csv"
    df.to_csv(out)
    audit["merged_rows"] = int(len(df))
    audit["merged_columns"] = list(df.columns)
    audit["cached_to"] = str(out)
    (config.CACHED_DIR / "audit.json").write_text(json.dumps(audit, indent=2))
    return df, audit


if __name__ == "__main__":
    df, audit = build_dataset()
    print(f"merged shape: {df.shape}; last date {df.index.max().date()}")
    print(json.dumps(audit, indent=2)[:1500])
