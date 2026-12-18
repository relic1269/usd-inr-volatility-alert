# Make.com Free Setup Blueprint — v1-ftba Alert Automation

Step-by-step instructions for a **non-technical teammate** to wire the Streamlit
"Alert Preview" tab to a Google Sheet + a Gmail **draft**. Written for the
Make.com **Free** plan. Total time: ~20 minutes, one person, zero cost.

The flow this blueprint builds (PRD alerting design):

```
Streamlit app (POST JSON)
        │
        ▼
[1] Webhooks — custom hook          (receives the payload)
        ▼
[2] Google Sheets — Add a Row        (audit log, one row per alert)
        ▼
[3] Gmail — Create a Draft           (never "Send an Email"!)
```

> **Golden rule:** the Gmail module must be **CREATE DRAFT**, never "send".
> The whole system is draft-only: a human reviews, edits and approves every
> alert before anything leaves the mailbox.

---

## 0. What you need before starting

- A Make.com account on the **Free** plan (sign up with Google, no card).
- A Google account that owns: the target Google Sheet and the Gmail mailbox
  where drafts will appear. Make will ask you to connect both once.
- The repo's Streamlit app running (locally or on Community Cloud) with its
  **Alert Preview** tab reachable.
- The webhook URL will be a **secret** — never paste it into GitHub, chat
  screenshots, or the README. Keep it in Streamlit Secrets only (see §7).

---

## 1. Create the scenario

1. Log in at <https://www.make.com> → left sidebar **Scenarios** → **+ Create a new scenario**.
2. You land on an empty canvas with a question-mark module. Click the **+**
   in the center and search for **Webhooks**.
3. (Optional but recommended) Click the scenario name (top-left, "New scenario")
   and rename it to `v1-ftba alert (draft only)`.

---

## 2. Module 1 — Webhooks "Custom webhook"

1. Choose **Webhooks → Custom webhook** ("Custom webhook" app, not the paid
   "Webhook response" variants).
2. Click **Add** — Make generates a unique URL. **Copy it** (`https://hook.eu2.make.com/…`).
   This is the secret you will paste into Streamlit Secrets (§7). It works with
   any region (eu2 / us1 / etc.).
3. Save the module. Leave the data structure on "No structure" (we map fields
   manually in later modules), or click **Define data structure** later once
   you've sent a test payload — easiest is: send one test from the app first,
   then Make auto-detects the JSON keys for the mapping UI.
4. Set **Advanced → Data policy** (if shown): JSON accepted. Leave "Get request
   headers" off.

**Test payload shape** (exactly what the app's Alert Preview tab POSTs —
schema v1):

```json
{
  "run_date": "2026-12-17",
  "data_status": "ok",
  "fred_last_date": "2026-12-11",
  "staleness_bd": 4,
  "live_rate": 92.09,
  "regime": "AMBER",
  "thresholds": {"green_max_p75": 5.6859, "amber_max_p90": 7.0358, "source": "…"},
  "rv20_last": 6.5121,
  "model_forecast": "pending",
  "var_inr_cr": 2.86
}
```

---

## 3. Module 2 — Google Sheets "Add a Row"

1. Add the next module: **Google Sheets → Add a Row**.
2. **Connect your Google account** when prompted (Make shows a Google consent
   screen; grant Sheets + Drive access).
3. **Prepare the spreadsheet first** (in Google Sheets, before mapping):
   create a new spreadsheet named e.g. `v1-ftba alert log`, first sheet named
   `alerts`, and put these EXACT headers in row 1 (order matters — Make maps
   by header name; these names match the JSON schema):

   | A | B | C | D | E | F | G | H |
   |---|---|---|---|---|---|---|---|
   | `run_date` | `data_status` | `regime` | `staleness_bd` | `rv20_last` | `var_inr_cr` | `model_forecast` | `payload_received_at` |

4. Back in Make, map the module:
   - **Spreadsheet / Worksheet**: select your spreadsheet and the `alerts` sheet.
   - **Table contains headers**: `Yes` (first row is the header).
   - **Column A `run_date`** ← map `run_date` from the webhook payload.
   - **Column B `data_status`** ← map `data_status`.
   - **Column C `regime`** ← map `regime`.
   - **Column D `staleness_bd`** ← map `staleness_bd`.
   - **Column E `rv20_last`** ← map `rv20_last`.
   - **Column F `var_inr_cr`** ← map `var_inr_cr`.
   - **Column G `model_forecast`** ← map `model_forecast`.
   - **Column H `payload_received_at`** ← do NOT map a payload field; instead
     click into the field and use the built-in function `now` (Make's date/time
     tab → `now`), or the special token **`{{execution.startTime}}`**. This
     records when Make received the payload — useful for measuring end-to-end
     latency from the Streamlit submit click to the Sheet row.
5. Save.

---

## 4. Module 3 — Gmail "Create a Draft" (never send!)

1. Add the next module: **Google Mail → Create a Draft** (the app is listed as
   "Google Mail" in Make; module name **Create a Draft**).
2. **Connect your Google account** (same mailbox where treasury reviewers work).
3. Fill the fields using mapped payload values (click the field, then the tags):

   - **To**: the treasury reviewer's email (type a real address, e.g. the team
     lead — or leave as the shared ops mailbox).
   - **Subject** (template — paste this exactly):

     ```
     [{{regime}}] USD/INR vol alert {{run_date}} — rv20 {{rv20_last}}%, VaR ₹{{var_inr_cr}} cr (DRAFT)
     ```

   - **Body** (template — paste this exactly; the last line is the mandatory
     human-approval disclaimer):

     ```
     Treasury Volatility Alert (DRAFT — auto-generated, human review required)

     Run date:          {{run_date}}
     Data status:       {{data_status}}
     FRED last date:    {{fred_last_date}}
     Staleness:         {{staleness_bd}} business days (limit 7)
     Live USD/INR:      {{live_rate}}
     Regime:            {{regime}} (rv20 {{rv20_last}}%)
     Thresholds:        p75 {{green_max_p75}} / p90 {{amber_max_p90}}
     Model forecast:    {{model_forecast}}
     VaR (21d, 95%):    {{var_inr_cr}} INR crore

     Per-tier guidance:
     - GREEN: monitoring note — no action, routine monitoring continues.
     - AMBER: hedge review — desk reviews hedge ratios this week.
     - RED:   escalation — Treasury Head within 24h, documented rationale.

     APPROVAL DISCLAIMER — DRAFT ONLY: Human treasury sign-off is required
     before executing any FX hedge or external communication. This system
     never auto-trades or auto-sends.
     ```

4. **Double-check the module is "Create a Draft"** — if you accidentally picked
   "Send an Email", delete it and re-add the draft module. This is the #1
   thing that would break the draft-only promise.
5. Save.

Mapping note: `green_max_p75` / `amber_max_p90` live **inside** the
`thresholds` object in the webhook payload — when mapping, expand
`thresholds` in the payload panel to reach them. `live_rate` may be absent/null
when the app ran in offline mode; Make renders it as empty in the template.

---

## 5. Error handler (0 credits)

1. Right-click the **Webhooks** module → **Add error handler** → choose
   **Ignore** (or **Resume**), which does not consume extra credits. This makes
   the scenario continue/stop cleanly if e.g. Google briefly rejects a write.
2. Alternatively add a **Router** after the webhook with a fallback route that
   only logs the error to the Sheet — optional on Free; the Ignore handler is
   enough for v1-ftba.
3. **Scheduling**: set the scenario to **Off** (manual / "Runs when data
   received" from the webhook trigger only). The app POSTs on demand from the
   Alert Preview tab; no cron needed, no idle credit burn.

---

## 6. Credits math — why this fits Free (1,000 credits/month)

- Make Free = **1,000 operations (credits) per month** and **2 active
  scenarios** maximum.
- Each alert run uses **4 modules** = the webhook trigger (1 op) + Sheets
  Add Row (1 op) + Gmail draft (1 op) + error handler when it fires (0–1 op).
  Count it as 4 ops per alert, to be safe.
- Business-day runs ≈ **22/month** → 4 × 22 ≈ **88 credits/month ≈ 8.8% of the
  1,000-credit quota**. Even a RED-heavy month with extra manual tests stays
  comfortably under 10% of quota.
- Free-plan limits to note: **7-day execution log retention** (older runs
  vanish from the Make history — the Google Sheet IS your durable audit log,
  keep writing every alert there), 2 active scenarios (this blueprint is 1),
  and minimum 15-minute scheduling intervals (irrelevant here — webhook-driven).
- If you ever exceed quota: alerts silently stop running. Watch the Make
  dashboard credit gauge; 88/month leaves huge headroom for demos and tests.

---

## 7. Where to store the webhook URL (secret hygiene)

- **Streamlit Community Cloud** → your app → **Settings → Secrets** → paste:

  ```toml
  make_webhook_url = "https://hook.eu2.make.com/xxxxxxxxxxxxxxxxxxxx"
  ```

  The app reads it via `st.secrets["make_webhook_url"]`. Never echo it in the
  UI; the app never prints it.
- **Local runs** → `.streamlit/secrets.toml` in the repo root (already
  gitignored) with the same key.
- **Colab** → `google.colab.userdata` / Colab Secrets ("🔑" sidebar, name it
  `MAKE_WEBHOOK_URL`) and `os.environ` in the notebook cell.
- **NEVER**: GitHub (even private), README, code comments, screenshots of the
  Make canvas URL bar, or chat messages. If leaked: open the webhook module in
  Make → delete → re-add to regenerate a fresh URL, then update Secrets.
- Note the app also accepts env var `MAKE_WEBHOOK_URL` for non-Streamlit runs
  (tests, CI). Same rule: environment, not code.

---

## 8. Testing with the app's Alert Preview tab

1. Have the Streamlit app open (local `streamlit run app.py` or the deployed
   Community Cloud URL).
2. Open the **Alert Preview** tab. If the webhook is not yet configured, the
   tab shows "Webhook (Make.com): not configured" and the payload preview
   still renders — configure Secrets first (§7) and reload the app.
3. In Make, click **Save** and turn the scenario **ON** (the switch at the
   bottom-left must read ON / "Scheduling off, scenario active").
4. In the app, press **Send Draft Alert to Make.com (Human Approval
   Required)**.
5. Check, in order:
   - The app displays the HTTP status (e.g. `HTTP 200 — delivered`).
   - Make's scenario ran: a green "OK" run appears in the scenario log (and
     stays visible for 7 days on Free).
   - The Google Sheet got a new row with the payload values.
   - A **draft** (not a sent mail) is in the Gmail "Drafts" folder.
6. If the app reports a failure: check the scenario is active, the URL in
   Secrets matches the hook URL exactly (no trailing spaces), and re-run.

## 9. Screenshot checklist (for the README / report)

Capture these five shots while testing (PNG, crop the browser chrome):

1. Make scenario canvas with all 3 modules connected and the ON toggle visible.
2. The webhook module config screen (URL **redacted** — draw a black box over
   the hook URL before committing the screenshot).
3. The Gmail "Create a Draft" module settings (Subject + Body visible) —
   proves "draft", not "send".
4. The Google Sheet with ≥1 real row from a test alert (values filled).
5. The Streamlit Alert Preview tab showing the JSON payload and the
   "DRAFT ONLY" disclaimer, plus the delivery status line after send.

These five make the automation section of the README visually self-evident
and are exactly what the 15-assert suite ("draft never auto-sent") checks.
