"""webhook_sender.py — POST the draft alert payload to a Make.com webhook (v1-ftba M5).

Contract (PRD alerting rules):
  * The webhook URL is a SECRET. It is read from the MAKE_WEBHOOK_URL
    environment variable or passed in explicitly by the caller (the Streamlit
    app passes the value it read from st.secrets["make_webhook_url"]).
    It is NEVER hardcoded, NEVER printed, and NEVER written to disk.
  * Every attempt (successful send, HTTP failure, network error, or
    "not configured" refusal) is appended to results/alert_log.json —
    the log stores the delivery result and the payload, never the URL.
  * Sending here only delivers the payload to the Make.com scenario; the
    Gmail step on Make.com creates a DRAFT. Nothing is ever auto-sent
    and no email ever leaves the mailbox without human approval.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

import requests

import config

REQUEST_TIMEOUT_S = 30  # per the M5 contract
ALERT_LOG_PATH = config.RESULTS_DIR / "alert_log.json"


def _append_alert_log(record: dict[str, Any]) -> None:
    """Append one delivery record to results/alert_log.json (create if absent)."""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    if ALERT_LOG_PATH.exists():
        try:
            raw = json.loads(ALERT_LOG_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                entries = raw
            elif isinstance(raw, dict):
                entries = [raw]
        except (json.JSONDecodeError, OSError):
            # A corrupt log must not crash the send; start a fresh list.
            entries = []
    entries.append(record)
    ALERT_LOG_PATH.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def send_alert(payload: dict[str, Any], url: str | None = None) -> dict[str, Any]:
    """POST the JSON payload to the Make.com webhook and report the outcome.

    Args:
        payload: the alert JSON built by app.py (schema v1 — see app.py).
        url:     optional explicit webhook URL. When omitted, the URL is read
                 from the MAKE_WEBHOOK_URL environment variable.

    Returns:
        {
          "ok": bool,                      # True only for HTTP 2xx
          "status_code": int | "error" | "not_configured",
          "sent_at_utc": "<ISO-8601 UTC timestamp>",
          "error": "<exception type only, no URL — secret>"   # present on network error
        }
    The URL never appears in the return value, the log, or any message.
    """
    sent_at = datetime.now(timezone.utc).isoformat()
    target = (url or os.environ.get("MAKE_WEBHOOK_URL") or "").strip()

    if not target:
        result = {
            "ok": False,
            "status_code": "not_configured",
            "sent_at_utc": sent_at,
        }
        _append_alert_log({**result, "payload": payload})
        return result

    try:
        resp = requests.post(target, json=payload, timeout=REQUEST_TIMEOUT_S)
        result = {
            "ok": bool(200 <= resp.status_code < 300),
            "status_code": int(resp.status_code),
            "sent_at_utc": sent_at,
        }
    except Exception as exc:  # noqa: BLE001 — refusal, not a crash; URL stays secret
        # requests exceptions stringify with the URL embedded, so we log only
        # the exception TYPE — the webhook URL must never leak into logs.
        result = {
            "ok": False,
            "status_code": "error",
            "sent_at_utc": sent_at,
            "error": f"{type(exc).__name__} (details suppressed — webhook URL is secret)",
        }

    _append_alert_log({**result, "payload": payload})
    return result


if __name__ == "__main__":
    # Manual CLI probe: never sends unless MAKE_WEBHOOK_URL is exported.
    print(
        json.dumps(
            send_alert({"run_date": "probe", "data_status": "self-test"}),
            indent=2,
        )
    )
