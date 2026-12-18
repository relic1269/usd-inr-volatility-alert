"""test_alerts.py — 15-assert deterministic verification suite (v1-ftba).

Usage:
  python test_alerts.py            # runs baseline suite (expects all 15 PASS)
  python test_alerts.py --corrupt  # injects a 2.87 vs 2.86 mismatch to prove
                                   # the regression guard actually catches bugs
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import app
import config
import data_loader
import transforms


def run_baseline() -> None:
    df = transforms.load_merged()

    assert not (df == ".").any().any(), "FAIL 1: leftover '.' in merged_daily.csv"
    print("PASS 1: no leftover '.' strings in merged panel")

    assert df.index.is_monotonic_increasing and df.index.is_unique, "FAIL 2: bad date index"
    print("PASS 2: dates strictly ascending and unique")

    for sid in config.FRED_SERIES:
        raw = pd.read_csv(config.RAW_DIR / f"{sid}.csv", na_values=["."])
        raw.index = pd.to_datetime(raw.iloc[:, 0], format="%Y-%m-%d")
        raw_s = raw.iloc[:, 1].dropna()
        aligned = raw_s.reindex(df.index)
        assert np.allclose(df[sid].values, aligned.values, rtol=0, atol=1e-12), (
            f"FAIL 3: {sid} differs from raw pull"
        )
    print("PASS 3: zero silent zero-fills — merged values verbatim in raw pulls")

    live = data_loader.fetch_frankfurter_live()
    if live.get("ok"):
        print(f"PASS 4: Frankfurter live ok ({live['rate']}, {live['date']})")
    else:
        bad = data_loader.validate_frankfurter_payload({"rate": -1, "date": "bad"})
        good = data_loader.validate_frankfurter_payload(
            {"date": "2026-12-17", "base": "USD", "quote": "INR", "rate": 92.09}
        )
        assert (not bad["ok"]) and good["ok"], "FAIL 4: Frankfurter validator broken"
        print(f"PASS 4: Frankfurter schema validator ok (live offline: {live.get('error')})")

    d1, d2 = pd.Timestamp("2026-12-15"), pd.Timestamp("2026-12-17")
    gap_fwd = data_loader.staleness_days(d1, d2)
    gap_rev = data_loader.staleness_days(d2, d1)
    assert gap_fwd == gap_rev == 2, f"FAIL 5: expected 2 bd, got {gap_fwd}/{gap_rev}"
    print(f"PASS 5: staleness detector symmetric & limit-aware ({gap_fwd} bd ok)")

    sp = json.loads((config.RESULTS_DIR / "split.json").read_text(encoding="utf-8"))
    tr_end = pd.Timestamp(sp["train_end_date"])
    te_start = pd.Timestamp(sp["test_start_date"])
    assert tr_end < te_start, "FAIL 6: chronological leakage"
    print(f"PASS 6: no leakage (train ends {tr_end.date()}, test starts {te_start.date()})")

    bf = pd.read_csv(config.RESULTS_DIR / "baseline_forecasts.csv", index_col=0)
    af = pd.read_csv(config.RESULTS_DIR / "advanced_forecasts.csv", index_col=0)
    assert np.isfinite(bf.values).all() and np.isfinite(af.values).all(), "FAIL 7: NaN/inf in forecasts"
    print("PASS 7: all holdout forecasts finite (no NaN/inf)")

    gp = json.loads((config.RESULTS_DIR / "garch_params.json").read_text(encoding="utf-8"))
    pers = float(gp["alpha1"]) + float(gp["beta1"])
    assert pers < 1.0, f"FAIL 8: GARCH persistence {pers} >= 1"
    print(f"PASS 8: GARCH(1,1) persistence {pers:.4f} < 1")

    ac = json.loads((config.RESULTS_DIR / "alpha_check.json").read_text(encoding="utf-8"))
    diff = float(ac["max_abs_difference"])
    assert diff < 1e-12, f"FAIL 9: alpha/lambda mismatch {diff}"
    print(f"PASS 9: SES alpha=0.06 ≡ EWMA lambda=0.94 (max diff {diff:.1e})")

    fred_spot = float(df["DEXINUS"].iloc[-1])
    var_vals = [app.compute_var_cr(fred_spot, v) for v in (4.0, 6.0, 8.0)]
    assert all(x is not None for x in var_vals) and var_vals[0] < var_vals[1] < var_vals[2], (
        f"FAIL 10: VaR not strictly increasing: {var_vals}"
    )
    print(f"PASS 10: VaR strictly increasing {[f'{x:.2f}' for x in var_vals]} Cr")

    th = json.loads((config.RESULTS_DIR / "thresholds.json").read_text(encoding="utf-8"))
    fc = json.loads((config.RESULTS_DIR / "forecast.json").read_text(encoding="utf-8"))
    _, rv20, _, _ = transforms.split_frames()
    rv20_last = float(rv20.dropna().iloc[-1])
    mock_live = {"ok": True, "date": str(df.index[-1].date()), "base": "USD", "quote": "INR", "rate": 92.09}
    payload = app.build_payload(
        run_date="2026-12-17",
        live=mock_live,
        fred_last_date=str(df.index[-1].date()),
        fred_last_spot=fred_spot,
        rv20_last=rv20_last,
        thresholds=th,
        model_forecast=fc["forecast_vol_ann_pct"],
    )
    missing = [k for k in app.REQUIRED_PAYLOAD_KEYS if k not in payload]
    assert not missing, f"FAIL 11: missing keys {missing}"
    print("PASS 11: payload has all required keys")

    expected_tier = app.classify_regime(rv20_last, th["p75"], th["p90"])
    assert payload["regime"] == expected_tier, f"FAIL 12: {payload['regime']} != {expected_tier}"
    print(f"PASS 12: tier {payload['regime']} matches threshold logic")

    draft = app.render_draft(payload)
    subj, body = draft.split("\n\n", 1)
    for token in (f"{payload['rv20_last']:.4f}", f"{payload['var_inr_cr']:.2f}"):
        assert token in subj and token in body, f"FAIL 13: {token} missing from subject or body"
    for token in (f"{payload['model_forecast']:.4f}", f"{payload['live_rate']:.4f}"):
        assert token in body, f"FAIL 13: {token} missing from body"
    print("PASS 13: draft numbers verbatim from payload")

    stale_payload = app.build_payload(
        run_date="2026-12-17",
        live={"ok": False, "error": "simulated outage"},
        fred_last_date=str(df.index[-1].date()),
        fred_last_spot=fred_spot,
        rv20_last=None,
        thresholds=th,
        model_forecast=None,
    )
    stale_draft = app.render_draft(stale_payload)
    assert (
        stale_payload["data_status"] == "data unavailable / stale"
        and stale_payload["regime"] == "DATA_UNAVAILABLE"
        and "data unavailable / stale" in stale_draft
    ), "FAIL 14: stale fallback failed"
    print("PASS 14: stripped/stale inputs -> 'data unavailable / stale'")

    assert (
        app.HUMAN_APPROVAL_DISCLAIMER in draft
        and app.HUMAN_APPROVAL_DISCLAIMER in stale_draft
    ), "FAIL 15: missing disclaimer"
    print("PASS 15: human-approval disclaimer in every draft")

    print("\nALL 15 ASSERTS PASSED (baseline)")


def run_regression() -> None:
    df = transforms.load_merged()
    th = json.loads((config.RESULTS_DIR / "thresholds.json").read_text(encoding="utf-8"))
    fc = json.loads((config.RESULTS_DIR / "forecast.json").read_text(encoding="utf-8"))
    _, rv20, _, _ = transforms.split_frames()
    mock_live = {"ok": True, "date": str(df.index[-1].date()), "base": "USD", "quote": "INR", "rate": 92.09}
    payload = app.build_payload(
        run_date="2026-12-17",
        live=mock_live,
        fred_last_date=str(df.index[-1].date()),
        fred_last_spot=float(df["DEXINUS"].iloc[-1]),
        rv20_last=float(rv20.dropna().iloc[-1]),
        thresholds=th,
        model_forecast=fc["forecast_vol_ann_pct"],
    )
    good = f"{payload['var_inr_cr']:.2f}"
    bad = f"{payload['var_inr_cr'] + 0.01:.2f}"
    fake_draft = app.render_draft(payload).replace(good, bad)
    assert good in fake_draft, (
        f"REGRESSION CAUGHT AS EXPECTED: draft shows {bad}, payload says {good}"
    )


if __name__ == "__main__":
    if "--corrupt" in sys.argv:
        run_regression()
    else:
        run_baseline()
