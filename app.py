"""app.py — USD/INR Volatility Forecasting & Treasury Alert System (v1-ftba).

Draft-only Streamlit dashboard for Streamlit Community Cloud (Python 3.12).
Pure helper functions at module level are imported directly by test_alerts.py
so the tested alerting, VaR, regime, and draft contracts are identical to
production. Streamlit is imported lazily inside run_app() so test_alerts.py
can run in headless/Colab environments without Streamlit installed.
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config
import data_loader
import transforms
import webhook_sender

HUMAN_APPROVAL_DISCLAIMER = (
    "APPROVAL DISCLAIMER — DRAFT ONLY: Human treasury sign-off is required "
    "before executing any FX hedge or external communication. This system "
    "never auto-trades or auto-sends."
)

REQUIRED_PAYLOAD_KEYS = (
    "run_date",
    "data_status",
    "fred_last_date",
    "staleness_bd",
    "live_rate",
    "regime",
    "thresholds",
    "rv20_last",
    "model_forecast",
    "var_inr_cr",
)

TIER_GUIDANCE = {
    "GREEN": "monitoring note — no action, routine monitoring continues.",
    "AMBER": "hedge review — desk reviews hedge ratios this week.",
    "RED": "escalation — Treasury Head within 24h, documented rationale.",
    "DATA_UNAVAILABLE": "data unavailable / stale — do not act on this alert until feeds recover.",
}


def compute_var_cr(
    spot_inr: float | None,
    vol_ann_pct: float | None,
    notional_usd: float = config.VAR_NOTIONAL_USD,
    horizon_days: int = config.VAR_HORIZON_DAYS,
    z_score: float = config.VAR_Z,
) -> float | None:
    """Parametric one-sided VaR in INR crore (1 Cr = 1e7 INR)."""
    if spot_inr is None or vol_ann_pct is None:
        return None
    if not (math.isfinite(spot_inr) and math.isfinite(vol_ann_pct)):
        return None
    if spot_inr <= 0 or vol_ann_pct < 0 or notional_usd < 0 or horizon_days <= 0:
        return None
    var_inr = (
        notional_usd
        * spot_inr
        * (vol_ann_pct / 100.0)
        * math.sqrt(horizon_days / config.TRADING_DAYS)
        * z_score
    )
    return round(var_inr / 1e7, 2)


def classify_regime(
    rv20_val: float | None,
    p75: float | None,
    p90: float | None,
    data_status: str = "ok",
) -> str:
    """Map annualized volatility (%) to GREEN / AMBER / RED using train cutoffs."""
    if data_status != "ok":
        return "DATA_UNAVAILABLE"
    if rv20_val is None or p75 is None or p90 is None:
        return "DATA_UNAVAILABLE"
    if not (math.isfinite(rv20_val) and math.isfinite(p75) and math.isfinite(p90)):
        return "DATA_UNAVAILABLE"
    if rv20_val < p75:
        return "GREEN"
    if rv20_val <= p90:
        return "AMBER"
    return "RED"


def resolve_data_status(
    live: dict[str, Any] | None,
    fred_last_date: str | None,
    staleness_limit: int = config.FRED_STALENESS_LIMIT_DAYS,
) -> tuple[str, int | None]:
    """Return ('ok' | 'data unavailable / stale', staleness_bd)."""
    if not isinstance(live, dict) or not live.get("ok") or not fred_last_date:
        return "data unavailable / stale", None
    live_date = live.get("date")
    if not live_date:
        return "data unavailable / stale", None
    try:
        gap = data_loader.staleness_days(
            pd.Timestamp(fred_last_date), pd.Timestamp(live_date)
        )
    except Exception:
        return "data unavailable / stale", None
    if gap > staleness_limit:
        return "data unavailable / stale", gap
    return "ok", gap


def build_payload(
    *,
    run_date: str | None = None,
    live: dict[str, Any] | None,
    fred_last_date: str | None,
    fred_last_spot: float | None,
    rv20_last: float | None,
    thresholds: dict[str, Any],
    model_forecast: float | None,
    notional_usd: float = config.VAR_NOTIONAL_USD,
) -> dict[str, Any]:
    """Build schema-v1 webhook JSON matching make_blueprint.md."""
    run_dt = run_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    status, gap_bd = resolve_data_status(live, fred_last_date)
    live_rate = float(live["rate"]) if (isinstance(live, dict) and live.get("ok")) else None

    p75 = float(thresholds["p75"]) if thresholds.get("p75") is not None else None
    p90 = float(thresholds["p90"]) if thresholds.get("p90") is not None else None

    if status != "ok":
        regime = "DATA_UNAVAILABLE"
        var_cr = None
    else:
        regime = classify_regime(rv20_last, p75, p90, data_status=status)
        spot_for_var = fred_last_spot if fred_last_spot is not None else live_rate
        var_cr = compute_var_cr(spot_for_var, rv20_last, notional_usd=notional_usd)

    return {
        "run_date": run_dt,
        "data_status": status,
        "fred_last_date": fred_last_date or "unavailable",
        "staleness_bd": gap_bd,
        "live_rate": round(live_rate, 4) if live_rate is not None else None,
        "regime": regime,
        "thresholds": {
            "green_max_p75": round(p75, 4) if p75 is not None else None,
            "amber_max_p90": round(p90, 4) if p90 is not None else None,
            "source": thresholds.get("source", "train-set rv20 percentiles"),
        },
        "rv20_last": round(float(rv20_last), 4) if (rv20_last is not None and math.isfinite(rv20_last)) else None,
        "model_forecast": round(float(model_forecast), 4) if (model_forecast is not None and math.isfinite(model_forecast)) else None,
        "var_inr_cr": var_cr,
    }


def _fmt(val: Any, decimals: int = 4) -> str:
    if val is None:
        return "data unavailable / stale"
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return str(val)


def render_draft(payload: dict[str, Any]) -> str:
    """Render the exact human-review Gmail draft verbatim from payload values."""
    th = payload.get("thresholds", {})
    regime = payload.get("regime", "DATA_UNAVAILABLE")
    status = payload.get("data_status", "data unavailable / stale")
    guidance = TIER_GUIDANCE.get(regime, TIER_GUIDANCE["DATA_UNAVAILABLE"])
    var_txt = (
        f"{payload['var_inr_cr']:.2f} INR crore"
        if isinstance(payload.get("var_inr_cr"), (int, float))
        else "data unavailable / stale"
    )
    rv20_txt = f"{payload['rv20_last']:.4f}%" if isinstance(payload.get("rv20_last"), (int, float)) else "data unavailable / stale"
    fc_txt = f"{payload['model_forecast']:.4f}%" if isinstance(payload.get("model_forecast"), (int, float)) else "data unavailable / stale"
    live_txt = f"{payload['live_rate']:.4f}" if isinstance(payload.get("live_rate"), (int, float)) else "data unavailable / stale"
    gap_txt = f"{payload['staleness_bd']} business days (limit {config.FRED_STALENESS_LIMIT_DAYS})" if payload.get("staleness_bd") is not None else "data unavailable / stale"

    return (
        f"Subject: [{regime}] USD/INR vol alert {payload.get('run_date')} — "
        f"rv20 {rv20_txt}, VaR {var_txt} (DRAFT)\n\n"
        "Treasury Volatility Alert (DRAFT — auto-generated, human review required)\n\n"
        f"Run date:          {payload.get('run_date')}\n"
        f"Data status:       {status}\n"
        f"FRED last date:    {payload.get('fred_last_date')}\n"
        f"Staleness:         {gap_txt}\n"
        f"Live USD/INR:      {live_txt}\n"
        f"Regime:            {regime} (rv20 {rv20_txt})\n"
        f"Thresholds:        p75 {_fmt(th.get('green_max_p75'))} / p90 {_fmt(th.get('amber_max_p90'))}\n"
        f"Model forecast:    {fc_txt}\n"
        f"VaR (21d, 95%):    {var_txt}\n\n"
        f"Recommended action: {guidance}\n\n"
        f"{HUMAN_APPROVAL_DISCLAIMER}"
    )


def _load_json(path: Path) -> dict[str, Any] | list[Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _get_webhook_secret(st_mod: Any) -> str:
    """Safely fetch webhook URL from Streamlit secrets or env var without exposing it."""
    import os

    try:
        val = st_mod.secrets.get("make_webhook_url", "")
        if val:
            return str(val).strip()
    except Exception:
        pass
    return os.environ.get("MAKE_WEBHOOK_URL", "").strip()


def run_app() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="USD/INR Volatility & Treasury Alert System",
        page_icon="💱",
        layout="wide",
    )

    @st.cache_data(ttl=3600, show_spinner=False)
    def cached_live_spot() -> dict[str, Any]:
        return data_loader.fetch_frankfurter_live()

    @st.cache_data(ttl=3600, show_spinner=False)
    def load_artifacts() -> dict[str, Any]:
        df_m = transforms.load_merged()
        _, rv20, _, _ = transforms.split_frames()
        rv20_clean = rv20.dropna()
        return {
            "merged": df_m,
            "rv20": rv20_clean,
            "scorecard": pd.read_csv(config.RESULTS_DIR / "scorecard.csv"),
            "thresholds": _load_json(config.RESULTS_DIR / "thresholds.json"),
            "forecast": _load_json(config.RESULTS_DIR / "forecast.json"),
            "regime_kpi": _load_json(config.RESULTS_DIR / "regime_kpi.json"),
            "arima_diag": _load_json(config.RESULTS_DIR / "arima_diag.json"),
            "garch_params": _load_json(config.RESULTS_DIR / "garch_params.json"),
            "var_summary": _load_json(config.RESULTS_DIR / "var_summary.json"),
            "var_granger": _load_json(config.RESULTS_DIR / "var_granger.json"),
            "alpha_check": _load_json(config.RESULTS_DIR / "alpha_check.json"),
            "split": _load_json(config.RESULTS_DIR / "split.json"),
            "stationarity": _load_json(config.RESULTS_DIR / "stationarity.json"),
            "decomposition": _load_json(config.RESULTS_DIR / "decomposition.json"),
            "audit": _load_json(config.CACHED_DIR / "audit.json"),
        }

    art = load_artifacts()
    df_m = art["merged"]
    rv20_clean = art["rv20"]
    thresholds = art["thresholds"]
    fc = art["forecast"]

    fred_last_dt = str(df_m.index[-1].date())
    fred_last_spot = float(df_m["DEXINUS"].iloc[-1])
    rv20_last = float(rv20_clean.iloc[-1])
    live = cached_live_spot()

    with st.sidebar:
        st.header("Treasury Controls")
        notional_m = st.number_input(
            "FX Exposure Notional (USD millions)",
            min_value=1.0,
            max_value=500.0,
            value=config.VAR_NOTIONAL_USD / 1e6,
            step=1.0,
        )
        notional_usd = notional_m * 1e6
        if st.button("Refresh live USD/INR spot"):
            cached_live_spot.clear()
            st.rerun()
        st.caption(
            "Draft-only mode: alerts create Gmail drafts via Make.com and never "
            "auto-send or execute trades."
        )

    payload = build_payload(
        run_date=date.today().isoformat(),
        live=live,
        fred_last_date=fred_last_dt,
        fred_last_spot=fred_last_spot,
        rv20_last=rv20_last,
        thresholds=thresholds,
        model_forecast=fc.get("forecast_vol_ann_pct"),
        notional_usd=notional_usd,
    )

    st.title("USD/INR Volatility Forecasting & Treasury Alert System")
    st.caption(
        f"Canonical 80/20 split: train ends {art['split']['train_end_date']} "
        f"({art['split']['train_rows']:,} panel rows), holdout starts {art['split']['test_start_date']} "
        f"({art['split']['test_rows']} test days)."
    )

    if payload["data_status"] != "ok":
        st.warning(
            f"Data feed status: **{payload['data_status']}** — "
            f"live bridge detail: {live.get('error', 'staleness exceeded 7 business days')}."
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Live Dashboard",
            "Model Scorecard & Charts",
            "Alert Preview (Draft-Only)",
            "Data Audit & Engineering Log",
        ]
    )

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Latest Observed rv20",
            f"{rv20_last:.2f}%",
            help=f"20-day annualized realized vol as of {fred_last_dt}",
        )
        fc_for = fc.get("forecast_for_date") or fc.get("as_of")
        c2.metric(
            f"Holdout Champion ({fc.get('model')})",
            f"{fc.get('forecast_vol_ann_pct', 0.0):.2f}%",
            help=f"One-step-ahead forecast for {fc_for} (info up to {fc.get('info_up_to', 't-1')})",
        )
        c3.metric("Alert Regime", payload["regime"])
        var_label = f"₹{payload['var_inr_cr']:.2f} Cr" if payload["var_inr_cr"] is not None else "Unavailable"
        c4.metric(f"21d 95% VaR (${notional_m:.0f}M)", var_label)

        live_str = (
            f"₹{live['rate']:.4f} (as of {live['date']}, {payload['staleness_bd']} bd gap vs FRED {fred_last_dt})"
            if live.get("ok")
            else f"Unavailable ({live.get('error', 'unknown error')})"
        )
        st.info(f"**Live Frankfurter v2 Spot:** {live_str} | **FRED H.10 Spot ({fred_last_dt}):** ₹{fred_last_spot:.2f}")

        st.subheader("21-Day 95% VaR Sensitivity (at FRED spot)")
        sens_vols = [4.0, 6.0, rv20_last, 8.0, 10.0]
        sens_df = pd.DataFrame(
            [
                {
                    "Annualized Vol (%)": round(v, 2),
                    "Regime": classify_regime(v, thresholds["p75"], thresholds["p90"]),
                    "21d 95% VaR (INR Cr)": compute_var_cr(fred_last_spot, v, notional_usd=notional_usd),
                }
                for v in sens_vols
            ]
        )
        st.dataframe(sens_df, hide_index=True)

        st.subheader("Realized Volatility & Train-Set Alert Bands")
        regime_fig = config.FIG_DIR / "fig_rv20_regimes.png"
        if regime_fig.exists():
            st.image(str(regime_fig), caption="rv20 vs. train-set p75 (5.69%) and p90 (7.04%) thresholds")
        else:
            st.line_chart(rv20_clean.tail(537))

    with tab2:
        st.subheader("Unified Holdout Scorecard (537 Test Days)")
        st.dataframe(art["scorecard"], hide_index=True)
        st.download_button(
            "Download scorecard.csv",
            data=(config.RESULTS_DIR / "scorecard.csv").read_bytes(),
            file_name="scorecard.csv",
            mime="text/csv",
        )

        st.subheader("Alert Regime KPI (Actual Stress Days = 137)")
        kpi_rows = [{"model": m, **vals} for m, vals in art["regime_kpi"]["models"].items()]
        st.dataframe(pd.DataFrame(kpi_rows), hide_index=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**ARIMA Selected Order & Diagnostics**")
            st.json(art["arima_diag"])
            st.markdown("**SES α=0.06 ≡ EWMA λ=0.94 Check**")
            st.json(art["alpha_check"])
        with col_b:
            st.markdown("**GARCH(1,1) Key Parameters**")
            gp = art["garch_params"]
            st.json(
                {
                    "distribution": gp.get("dist_selected_by_train_aic"),
                    "aic_normal_vs_t": [gp.get("dist_aic_normal"), gp.get("dist_aic_t")],
                    "omega": gp.get("omega"),
                    "alpha1": gp.get("alpha1"),
                    "beta1": gp.get("beta1"),
                    "persistence": gp.get("persistence"),
                    "half_life_days": gp.get("half_life_days"),
                    "lb_sq_std_resid_p": gp.get("lb_sq_std_resid", {}).get("p"),
                    "corr_test_vs_rv20": gp.get("corr_garch_vol_vs_rv20_test"),
                }
            )
            st.markdown("**VAR(9) Granger Causality → FX_LR**")
            st.json(art["var_granger"])

        st.subheader("Generated Figures Gallery")
        figs = sorted(config.FIG_DIR.glob("*.png"))
        if figs:
            chosen = st.selectbox("Select chart", [f.name for f in figs])
            st.image(str(config.FIG_DIR / chosen))
        else:
            st.warning("No PNG charts found in figures/.")

    with tab3:
        st.subheader("Draft Alert Email (Human Review Mandatory)")
        st.code(render_draft(payload), language="text")

        with st.expander("Inspect exact JSON payload sent to Make.com (schema v1)"):
            st.json(payload)

        webhook_url = _get_webhook_secret(st)
        if not webhook_url:
            st.info(
                "Webhook URL not configured in Streamlit Secrets (`make_webhook_url`). "
                "Sending is disabled until configured — the URL is never shown or logged."
            )
        if st.button("Send Draft Payload to Make.com Webhook", disabled=not bool(webhook_url)):
            res = webhook_sender.send_alert(payload, url=webhook_url)
            if res["ok"]:
                st.success(f"Draft payload delivered (HTTP {res['status_code']}) at {res['sent_at_utc']}. Check Gmail Drafts.")
            else:
                st.error(f"Delivery failed (status={res['status_code']}). Check Make.com scenario & audit log.")

        log_path = webhook_sender.ALERT_LOG_PATH
        if log_path.exists():
            st.markdown("**Recent Alert Delivery Log** (`results/alert_log.json`, webhook URL never stored)")
            try:
                logs = json.loads(log_path.read_text(encoding="utf-8"))
                st.json(logs[-5:] if isinstance(logs, list) else logs)
            except Exception:
                st.warning("Could not parse results/alert_log.json.")

    with tab4:
        st.subheader("Ingestion Audit & Canonical Split")
        c_l, c_r = st.columns(2)
        with c_l:
            st.markdown("**Cached Ingestion Audit (`data/cached/audit.json`)**")
            st.json(art["audit"])
        with c_r:
            st.markdown("**Stationarity Tests (`results/stationarity.json`)**")
            st.json(art["stationarity"])
            st.markdown("**Additive Decomposition (`results/decomposition.json`)**")
            st.json(art["decomposition"])

        wb_path = config.REPO_ROOT / "WHAT_BROKE.md"
        if wb_path.exists():
            st.subheader("Engineering Log — WHAT_BROKE.md")
            st.markdown(wb_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    run_app()
