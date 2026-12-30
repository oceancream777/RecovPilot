# RecovPilot: calculate the discount for your customers

RecovPilot's causal T-learner, turned into a discount calculator any business that sells online can use. It has two goals:

| Goal | The question it answers | Offers it compares |
| --- | --- | --- |
| Keep customers coming back | This customer could go to a rival. What brings them back? | Nothing, or four discount levels |
| Get paid online | A shopper chose cash on delivery. What is the smallest discount that gets them to pay part or all of it online? | Nothing, a discount for paying 20% now, or a discount for paying in full |

Pick a kind of business to set the starting margin, order values and rival offers. Food delivery, beauty, fashion, gadgets and "any other" are included. To add one, add an entry to `app/discounts/goals.py`; no other code changes.

For any customer it puts three things side by side: what you give today, what rivals show publicly, and what the engine suggests, each with its expected profit.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app
```

Open http://127.0.0.1:8000. Sample data loads by itself. To use your own, choose a goal and a kind of business, download the CSV template, and upload past offers.

### In GitHub Codespaces: free, no payment card, no repository

1. Open https://github.com/codespaces/templates and choose **Blank**.
2. Drag `RecovPilot.zip` into the file list.
3. Run this in the terminal:

```bash
unzip -q RecovPilot.zip && cd "RecovPilot/For Github"
pip install -q uv
uv run --no-project --with-requirements requirements.txt uvicorn app.main:app
```

4. Open port 8000 from the **Ports** tab. Only you can open that address. To open it on a phone or share it, right-click the port and set **Port Visibility** to **Public**. Visitors see a GitHub warning page first and select **Continue**.

A free GitHub account includes 120 core-hours a month, which is 60 hours on the smallest (2-core) machine. Without a card on file, GitHub blocks further use when they run out instead of charging. The codespace stops after 30 minutes without activity by default, which clears uploads and disconnects shops. This suits demos and testing, not a site that must stay up.

Stop the codespace when you finish, because running time counts against your free monthly hours. If these files are in a repository, a codespace made from it installs and starts by itself.

### As a live site on Google Cloud Run, if you have a payment card

Cloud Run is the cheapest host found that fits this app and takes files without a Git repository. It needs a Google account with a payment card. The free monthly allowance covers about 50 hours of active work, so a demo should cost close to nothing. Storing the app image can cost a few rupees a month.

1. In https://console.cloud.google.com, create a project and link billing. Set a small budget alert under **Billing**.
2. Open **Cloud Shell** (the terminal icon at the top) and upload `RecovPilot.zip` from its menu.
3. Run:

```bash
unzip -q RecovPilot.zip && cd "RecovPilot/For Github"
gcloud run deploy recovpilot --source . --region asia-south1 \
  --memory 1Gi --max-instances 1 --allow-unauthenticated
```

4. Answer `y` when asked. The command prints your `https://` address.

If the build is refused for permissions, run this once, wait two minutes and deploy again:

```bash
P=$(gcloud config get-value project)
N=$(gcloud projects describe $P --format='value(projectNumber)')
gcloud projects add-iam-policy-binding $P \
  --member=serviceAccount:$N-compute@developer.gserviceaccount.com --role=roles/run.builder
```

Keep `--max-instances 1`, because uploads and connected shops live in one server's memory. Google stops an idle server, usually within 15 minutes, and that clears them. An open RecovPilot page with a connected shop checks in every few seconds, which keeps it awake.

To delete the site: `gcloud run services delete recovpilot --region asia-south1`.

**Render instead:** the free plan needs no card, but it has 512 MB of memory, sleeps after 15 minutes and deploys from a Git repository. Use the build command `pip install -r requirements.txt` and the start command `uvicorn app.main:app --host 0.0.0.0 --port $PORT`. A plan that never sleeps costs $7 a month.

There is no sign-in. Anyone with the address can open the page, but they cannot see your upload or your shop. Use made-up data and Razorpay test keys only until sign-in is added.

`site/` also works on any static host as a demo, without uploads. Rebuild its data with `python scripts/export_demo.py` after changing the engine.

## Your data

- The CSV goes to the server as a request body and stays in memory. It is not written to disk, the database or the logs.
- The browser keeps no cookies or storage. The key to your session lives in page memory, so a reload ends it.
- Unused columns are dropped. Customer IDs are hashed with a one-time salt, used to exclude customers who repeatedly took an offer and reversed the order, then dropped.
- Each session ends after 60 minutes (12 hours with a shop connected, or when its page closes), on **Delete my data now**, or when the server restarts. The oldest goes first once 20 are open.
- Only public rival offers are used. One business never sees another's data.

There is no sign-in yet. Before real merchants use this, host it over HTTPS and add sign-in. Run one server process, because sessions are held in its memory.

## Win back abandoned carts

1. Under **Win back abandoned carts**, enter your Razorpay **test** key ID and secret. The server checks them with Razorpay and keeps them in memory only. Live keys are refused.
2. Select **Open the test shop**, enter a name and your own number, and leave without paying.
3. The cart appears in the list after the waiting time you set. Pick a discount or keep the suggested one, then approve it. RecovPilot creates a Razorpay link that lasts 24 hours.
4. Send it. **Send on WhatsApp** and **Send by SMS** open your own app with the message written, and you press send. **Approve and let Razorpay text it** asks Razorpay to send the SMS.
5. The list shows **Paid** once Razorpay reports the payment.

To show the discount before the shopper leaves, turn on **Show the discount at checkout** and set the largest discount you allow.

### Add it to a real checkout

Select **Add the plugin to your checkout** for a ready snippet. Your page calls `RecovPilot.cart({...})` when checkout opens and `RecovPilot.done(id)` when the order goes through.

Sign each cart on your own server, as the snippet explains. Without a signature a shopper could change the price in their browser, so unsigned carts are marked in the list and cannot pay from the checkout banner. The signature covers the order ID, value and phone number. Other details, such as past orders, can only change the discount within your limit.

Each phone number gets one discount per connection, so leaving a cart again does not earn another. Only pass numbers of people who agreed to be contacted.

### Limits of this part

- Razorpay allows 30 payment links per business in test mode. Its documentation does not say whether it really sends SMS in test mode, so use the WhatsApp or SMS button if nothing arrives.
- Sending WhatsApp messages without a person pressing send needs a paid WhatsApp Business provider. This project does not include one.
- The model learns from the file you upload. For cart offers, upload past abandoned carts: what each was offered and whether it was then paid. The sample models describe repeat orders and cash orders, so their cart discounts are only an example.

### CSV columns

| Column | Needed | Meaning |
| --- | --- | --- |
| `order_value` | Yes | Order value in rupees before the discount |
| `discount_pct` | Yes | Discount offered, 0 if none |
| `ordered_again` | Yes, to keep customers | 1 if the customer ordered again after the offer. Use one time limit for everyone, such as 30 days |
| `paid_online` | Yes, to get paid online | 1 if the shopper paid part or all of the order online |
| `delivered_and_kept` | Yes, to get paid online | 1 if the parcel was accepted, 0 if it was refused |
| `payment_plan` | If you offer part payment | `part` or `full`. Blank counts as full |
| `offer_used` | Helpful, to keep customers | 1 if the customer used the offer |
| `reversed` | Helpful | 1 if the order was later returned or charged back |
| `offer_was_random` | Helpful | 1 if the discount was given at random |
| `customer_ref` | Helpful | Any customer ID, used only to spot abuse |

The template adds the customer details for each goal, such as past orders or your price against the closest rival. The file needs 300 usable rows, at least 40 with no discount, and at least 40 for each discount level it should judge.

The engine uses the discount levels in your file, up to six for each way of paying. If your discounts are spread over many levels, it groups them into the preset ones.

## How the suggestion is made

Every upload trains its own models from that file alone. Nothing is reused from the original project's training.

1. A T-learner estimates, for this kind of customer, the chance that each offer convinces them and the chance that the order succeeds.
2. The smallest discount that convinces is the lowest one with at least a 50% chance. Between two tested levels it is read off the line joining them.
3. Each offer is priced: margin earned on successful orders, less the discount you fund, less the cost of a refused parcel or a lost customer.
4. The most profitable offer is suggested, but only if it beats giving nothing by at least ₹2. The smallest discount that convinces can earn less than no offer, so the page shows both. Shoppers who refused three or more parcels get no discount.
5. The policy is scored on past rows its model had not seen, with 95% ranges.

If past discounts were not given at random, the result is labelled an estimate. A small random test is the way to prove it.

## Limits

- The sample customers are synthetic, so sample gains show the method, not what a real business would earn. How they react to price is an assumption. For keeping customers, the samples assume price decides only when the customer knows the item and the gap is over 2%. Real data has to confirm it.
- The margins, refused-parcel costs and lost-customer costs for each kind of business are starting guesses. Enter your own when you upload.
- A repeat order is counted once. The value of a customer over several years is only covered by the lost-customer cost you enter.
- Rival offers came from coupon sites on 29 and 30 December 2026 and were not checked on the brands' own sites. Edit them on the page.

## Code

| Path | Purpose |
| --- | --- |
| `app/discounts/goals.py` | The two goals, and the costs and rival offers for each kind of business |
| `app/discounts/sample.py` | Synthetic customers for the demo |
| `app/discounts/engine.py` | T-learner, profit and evidence |
| `app/discounts/history.py` | CSV checks and anonymising |
| `app/discounts/api.py`, `workspace.py` | Upload, quotes and private sessions |
| `app/discounts/shops.py`, `shop_api.py` | Razorpay test account, carts, approval and payment links |
| `site/plugin.js`, `site/shop.html` | The checkout plugin and a test shop |
| `Dockerfile` | Used by Cloud Run |
| `site/` | The calculator page |
| `tests/test_discounts.py`, `tests/test_carts.py` | Tests; run everything with `pytest` |

The original recovery agent still works and is described below.

---

# The original project: Razorpay RecovPilot: Causal Recovery Learning Agent

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Pydantic_v2-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-Vite-61DAFB?logo=react&logoColor=111827)
![Tests](https://img.shields.io/badge/pytest-passing-2EA44F?logo=pytest&logoColor=white)
![Decision Path](https://img.shields.io/badge/LLMs_in_decision_path-none-0F172A)

**An AI Revenue Recovery agent that optimizes for incremental causal revenue, protects its learning loop from reward poisoning, and executes asynchronous Blue/Green policy promotions.**

## Table of Contents

- [Executive Summary](#executive-summary)
- [System Architecture](#system-architecture)
- [Live/Demo Telemetry Routing](#livedemo-telemetry-routing)
- [Core Concepts: Causal Math & The Integrity Gate](#core-concepts-causal-math--the-integrity-gate)
- [Cold-Start Training](#cold-start-training)
- [Blue/Green Batch Orchestration](#bluegreen-batch-orchestration)
- [The 5 Hero Demo Scenarios](#the-5-hero-demo-scenarios)
- [Local Setup & Execution Guide](#local-setup--execution-guide)

## Executive Summary

Revenue recovery is not the same problem as payment prediction. A predictive model estimates which action is associated with the highest probability of payment. In a recovery workflow, that objective can recommend a 10% discount to customers who were already likely to pay, increasing observed conversion while giving away avoidable merchant margin.

RecovPilot instead estimates the incremental effect of each permitted action against a no-action control:

```text
Lift(action) = P(pay | action, context) - P(pay | no_action, context)
```

The decision layer then converts lift into an economic objective:

```text
Expected incremental value
  = amount x lift
  - intervention cost
  - discount cost
  - expected abuse penalty
```

An intervention is useful only when it causes recovery that would otherwise have been lost and remains positive after cost. This distinction is central to the project:

- **Predictive ML asks:** Which action has the highest observed payment probability?
- **Causal ML asks:** Which action creates the most additional net recovery relative to doing nothing?
- **The policy layer asks:** Is that action permitted by merchant configuration, integrity controls, recovery timing, and deterministic payment rules?

The serving path contains no LLM. It uses a multi-treatment T-Learner built with Scikit-Learn, explicit SQLAlchemy state, deterministic Python guardrails, and Pydantic v2 contracts. Real-time online learning is intentionally blocked. Outcomes are attributed and evaluated offline before a Challenger policy can replace the active Champion.

The repository is a test-mode buildathon implementation. It can receive signed Razorpay test webhooks and create Razorpay test payment links when configured with test credentials; it does not claim production certification or move production funds.

## System Architecture

```mermaid
graph TD
    subgraph Frontend [React UI - Edge Case Simulator]
        A[Demo Scenarios] -->|Payload| B(Execution Webhook)
    end
    subgraph Backend [FastAPI - Causal Engine]
        B --> C{Integrity Gate}
        C -->|Botnet| D[Quarantine / Safe Action]
        C -->|Clean| E[Causal T-Learner]
        E --> F[(SQLite: audit_logs)]
    end
    subgraph Orchestrator [n8n - Midnight Batch]
        G[Manual/Cron Trigger] -->|POST /trigger_batch| H{Challenger ROI > Champion ROI?}
        H -->|True| I[Promote v3.6]
        H -->|False| J[Rollback to v3.5]
        I --> F
        J --> F
    end
```

### Request path

1. The React/Vite simulator loads one of five deterministic scenarios in demo mode. Verified live webhooks bypass manual scenario selection.
2. `POST /api/v1/execute/demo_toggle` compares the configured baseline path with the causal-agent path while preserving the same case context.
3. The integrity layer evaluates velocity, identity/IP concentration, reward-farming patterns, and downstream-quality mismatch.
4. Trusted cases reach the T-Learner. Quarantined cases receive a safe action and are excluded from training.
5. Guardrails intersect the recommendation with `allowed_actions`, the offer ladder, budget ceilings, retry limits, and the grace window.
6. The API writes decision traces to SQLite. Link-generating actions are either auto-executed when low risk and explicitly enabled, or held for `POST /api/v1/execute/approve_link`.

### Components

- **FastAPI backend:** Typed intake, decision, execution, approval, policy-administration, webhook, and health endpoints.
- **React/Vite frontend:** Scenario controls, paired OFF/ON execution, HITL approval, causal metrics, and comparative results.
- **Hybrid intent router:** Exact Razorpay failure reasons take a local constant-time path; unseen reasons use a mockable, strictly typed classifier contract.
- **Specialized recovery agents:** `IncentiveAgent` owns causal offer decisions, while `SmartRetryAgent` isolates deterministic zero-cost infrastructure retries.
- **EconML and Scikit-Learn:** An EconML `TLearner` with a `GradientBoostingClassifier(max_depth=4)` probability adapter for each available action arm, including `no_action` as control.
- **SQLite and SQLAlchemy:** Recovery cases, assignments, interventions, outcomes, integrity signals, audit logs, policy versions, and batch-policy runs.
- **Persisted telemetry state:** The latest verified live webhook timestamp and a non-PII event snapshot are stored in SQLite for restart-safe live/demo routing.
- **Razorpay SDK:** Test payment-link execution using credentials loaded from environment variables.
- **n8n:** Independent cron/manual orchestration for the batch Champion-versus-Challenger state transition.

### API boundaries

- `POST /api/v1/intake/webhook` normalizes supported synthetic or partner-style recovery events.
- `POST /api/v1/webhooks/razorpay` validates a Razorpay webhook signature and handles `payment.failed` events.
- `POST /api/v1/decision/evaluate` returns a typed recommendation without requiring execution.
- `POST /api/v1/execute/demo_toggle` runs the baseline or causal path and applies risk routing.
- `POST /api/v1/execute/approve_link` performs the deferred Razorpay side effect after human approval.
- `POST /api/v1/admin/trigger_batch_learning` executes the persisted Blue/Green demo transition.
- `GET /api/v1/admin/policy_state` reports the active policy pointer.
- `GET /api/v1/telemetry/status` reports whether verified live Razorpay telemetry is active or the dashboard has returned to demo mode.
- `GET /api/v1/health` reports API, database, and model availability.

## Live/Demo Telemetry Routing

The dashboard has two input sources, selected automatically by the backend's verified-event state.

```mermaid
flowchart LR
    A[React dashboard polls telemetry status] --> B{Verified payment.failed received recently?}
    B -->|No| C[Demo mode]
    C --> D[Scenario dropdown and editable synthetic inputs]
    B -->|Yes| E[Live mode]
    E --> F[Read-only amount, method, and Razorpay failure telemetry]
    G[Razorpay signed webhook] --> H[POST /api/v1/webhooks/razorpay]
    H --> I[Verify signature and persist non-PII receipt state]
    I --> J{Known error reason?}
    J -->|Exact match| K[Fast deterministic route]
    J -->|Unseen| L[Structured classifier fallback]
    K --> M[Specialized recovery agent]
    L --> M
    M --> B
    B -->|No event for configured timeout| C
```

The signed listener activates live mode only after a valid Razorpay `payment.failed` delivery. It extracts the payment amount from paise into rupees and records the error code, error source, error reason, payment method, case ID, and receipt time. Customer contact and email are not returned to the dashboard.

The default inactivity timeout is 300 seconds. Configure it with `RAZORPAY_LIVE_WEBHOOK_INACTIVITY_SECONDS`. When the timeout expires, `/api/v1/telemetry/status` reports `mode: "demo"`, and the React dashboard restores the five synthetic scenarios and their editable merchant controls. The generic `/api/v1/intake/webhook` route remains available for normalization tests but does not activate live mode because it is not the authenticated Razorpay receiver.

Live merchant constraints are read from backend environment variables. Demo requests send their merchant budget, maximum incentive percentage, recovery window, offer ladder, and allowed actions directly from the React controls. This keeps customer-originated live fields read-only while retaining interactive policy testing in demo mode.

### Autonomous live routing

The live listener routes behavioral reasons such as `payment_cancelled`, `customer_abandoned`, and `general_decline` to `IncentiveAgent`. That agent asks the existing EconML learner for incremental treatment effect, then passes the result through the existing merchant, grace-window, regulatory, and execution-risk controls. Capital deficits, authentication errors, method limits, and infrastructure failures route to `SmartRetryAgent`. This includes `insufficient_funds`, `incorrect_otp`, `otp_expired`, `transaction_limit_exceeded`, `bank_downtime`, `gateway_error`, and `payment_timed_out`. Smart Retry does not invoke EconML and never spends incentive budget.

An unseen reason enters a constrained classification contract. The classifier prepares the context and Pydantic JSON schema once, scores only the permitted `incentive` and `smart_retry` labels, converts those logits to probabilities with softmax, and selects the highest-probability label. Pydantic constructs the response, so the router never asks a model to autoregressively generate JSON. The repository ships a deterministic local logit backend; a transformer decoder can replace that backend later without changing the router or sub-agent contracts.

The classifier's only authority is selecting a sub-agent. It cannot set a discount, generate a payment link, change an allowed action, or bypass guardrails. The design follows the deterministic-first and specialist-routing principles discussed in [Intent Detection in the Age of LLMs](https://arxiv.org/abs/2410.01627) and [Toward Super Agent System with Hybrid AI Routers](https://arxiv.org/abs/2504.10519).

Every autonomous result includes `router_path`, `router_intent`, `router_confidence`, the selected agent, final action, expected lift, and deterministic reason codes. FastAPI persists the financial decision to `audit_logs` and appends a non-PII `autonomous_routing_decision` record to the JSONL telemetry stream.

## Cold-Start Training

Fresh clones do not contain the ignored JSONL log or Joblib binary. Use the dedicated seeder when you want a trained V2 artifact without waiting for real attributed outcomes:

```bash
python scripts/seed_and_train.py
```

The utility creates the `data/` directory when necessary, appends 500 `CLOSED` and `TRUSTED` telemetry records, and trains the existing DuckDB/EconML pipeline. Its controlled signal is 70% treatment recovery versus 20% control recovery for `payment_cancelled`, equal 20% recovery in both arms for `insufficient_funds`, and 0% recovery in both arms for `bank_downtime`. This teaches behavioral lift without treating a capital deficit or an outage as discount-responsive. The resulting artifact is written atomically to `app/artifacts/causal_models.joblib`.

For an isolated demo dataset, avoid mixing synthetic labels with live history:

```bash
python scripts/seed_and_train.py \
  --log-path data/demo_webhooks_log.jsonl \
  --artifact-path app/artifacts/demo_causal_models.joblib
```

The default `data/*.jsonl`, SQLite files, and `app/artifacts/*.joblib` outputs are ignored by Git. They remain on the local machine and are regenerated by the setup commands when another evaluator clones the repository.

## Core Concepts: Causal Math & The Integrity Gate

```mermaid
sequenceDiagram
    participant S as Simulator (Checkout)
    participant I as Integrity Gate
    participant M as Causal ML (v3.5)
    participant R as RBI/Guardrails

    S->>I: Failed Payment Event
    I-->>I: Anomaly Check (Velocity, Signatures)
    I->>M: Clean Event Forwarded
    M-->>M: Calc P(Pay|Action) - P(Pay|Control)
    M->>R: Propose High-Margin Action
    R-->>R: Check AFA Limits & Retry Caps
    R->>S: Execute Bounded Action
```

### Causal attribution

RecovPilot stores randomized treatment and control assignments. An outcome remains `PENDING` until its attribution window closes, then becomes `CLOSED`. This separates delayed customer payment from immediate intervention exposure and prevents the learner from treating every later payment as evidence that the assigned action caused it.

For each action arm, the T-Learner estimates:

```text
P(pay | retry, context)
P(pay | payment_link, context)
P(pay | incentive_link, context)
P(pay | message, context)
P(pay | no_action, context)
```

The no-action arm is the counterfactual baseline. Each treatment's lift is calculated against that control probability rather than compared by absolute conversion alone.

For a case context `x`, the causal quantities are:

```text
p0(x)       = P(pay = 1 | no_action, x)
pa(x)       = P(pay = 1 | action = a, x)
lift_a(x)   = pa(x) - p0(x)
```

`p0(x)` estimates what would happen without an intervention. `pa(x)` estimates the payment probability under a specific intervention. Their difference is the conditional treatment effect: the additional probability of payment attributable to that action for a case with context `x`.

For generic action ranking, the implementation converts causal lift into expected incremental revenue. A caller-supplied abuse penalty takes precedence; otherwise the default penalty is:

```text
expected_abuse_penalty(a, x)
  = amount x anomaly_score x action_exposure(a)

expected_incremental_revenue(a, x)
  = amount x lift_a(x)
  - action_cost(a)
  - expected_abuse_penalty(a, x)
```

The default action-exposure multiplier is larger for incentives than for retries, payment links, or messages. Ladder-specific discount scoring then uses the tier equation documented below, while integrity status, allowed actions, and deterministic guardrails decide whether the incentive is eligible at all.

### Multi-treatment T-Learner

The model uses EconML's `TLearner` with independent Scikit-Learn `GradientBoostingClassifier(max_depth=4)` outcome models for the supported action arms. The probability adapter exposes `P(pay)` to EconML so `effect()` returns a continuous treatment effect rather than hard class labels. Training features include amount, case age, merchant budget, Razorpay failure telemetry, failure class, and customer segment. The implementation trains only on records that are both:

- `CLOSED`, so the outcome is attributable.
- `TRUSTED`, so quarantined reward-poisoning records cannot update the policy.

```mermaid
flowchart TD
    A[(SQLite recovery data)] --> B[Join cases, assignments, outcomes, and integrity signals]
    B --> C{Outcome is CLOSED?}
    C -->|No| X1[Exclude pending outcome]
    C -->|Yes| D{Integrity is TRUSTED?}
    D -->|No| X2[Retain for audit; exclude from training]
    D -->|Yes| E[Encode amount, failure class, and customer segment]
    E --> F[Partition rows by randomized assigned action]
    F --> G0[no_action control arm]
    F --> G1[retry arm]
    F --> G2[payment_link arm]
    F --> G3[incentive_link arm]
    F --> G4[message arm]
    G0 --> H[Fit one GradientBoostingClassifier per available arm]
    G1 --> H
    G2 --> H
    G3 --> H
    G4 --> H
    H --> I[(causal_models.joblib)]
    I --> J[Predict control probability p0 for a new case]
    I --> K[Predict treatment probability pa for each action]
    J --> L[Subtract control from each treatment prediction]
    K --> L
    L --> M[Score permitted actions and approved discount tiers]
    M --> N{Highest net value is positive?}
    N -->|Yes| O[Recommend highest-value permitted action]
    N -->|No| P[Return no_action with zero incremental value]
```

The randomized assignment is what makes the treatment and control outcomes comparable. The learner partitions eligible rows by the action actually assigned, fits one outcome model per available arm, and requires a fitted `no_action` model as the control. At decision time, every treatment prediction is evaluated for the same incoming context and compared with that control prediction. The resulting estimators are persisted together as `app/artifacts/causal_models.joblib`.

If a persisted artifact exists at `app/artifacts/causal_models.joblib`, the FastAPI lifespan loads it. If the artifact is absent and eligible SQLite training records exist, the service trains and stores a baseline artifact. An empty database cannot train a model; the API reports model availability and uses its bounded fallback behavior instead of fabricating predictions.

### Offer-ladder economics

The learner cannot invent arbitrary discounts. `max_incentive` is an input percentage, not a rupee amount and not a hardcoded 10% default. The frontend constructs integer tiers from `0` through `floor(max_incentive)`; the backend also filters any caller-supplied `offer_ladder` against that ceiling. For example, an input of `7.5` permits tiers `0` through `7`, while an input of `15` permits tiers `0` through `15`. For every eligible tier `d`:

```text
discount_cost(d) = amount x (d / 100)

tier_lift(d, x) = P(pay | tier = d, x) - p0(x)

incremental_net_recovery(d, x)
  = amount x tier_lift(d, x)
  - discount_cost(d)
```

The current training data identifies an `incentive_link` action but does not persist a separate treatment arm for every percentage. When explicit `tier_pay_probabilities` are provided, the learner uses them directly. Otherwise, it maps the learned maximum-tier incentive probability across the approved ladder with the implemented saturating calibration:

```text
D = maximum tier in offer_ladder

response_share(d)
  = (1 - exp(-d / 5)) / (1 - exp(-D / 5))

P(pay | tier = d, x)
  = p0(x)
  + [P(pay | incentive_link, x) - p0(x)] x response_share(d)
```

This curve anchors tier `0` at the no-offer probability and tier `D` at the learned incentive-arm probability. It gives diminishing modeled gains as the discount increases, so a larger tier must earn enough additional lift to cover its larger rupee cost.

The selected tier is the constrained positive maximum:

```text
d* = argmax incremental_net_recovery(d, x)

subject to:
  d is in offer_ladder
  d <= max_incentive_percentage
  incentive_link is in allowed_actions
  discount_cost(d) <= remaining merchant budget
  deterministic guardrails permit the action
```

The learner initializes `best_tier = 0` and `max_net = 0`. A ladder tier replaces that default only when its incremental net recovery is strictly positive and the tier is no greater than the percentage ceiling supplied for that request. Merchant budget, grace-window, regulatory, and final action-intersection rules are enforced by the deterministic policy layer before execution. If no permitted tier clears every condition, the result remains tier `0` with `no_action`, zero discount cost, and zero incremental value.

### Integrity gate

The integrity layer is independent of the payment label. A case can pay and still be unsafe training data.

- **TRUSTED:** No material integrity signal was detected; eligible closed outcomes may train the model.
- **WATCH:** Ambiguous velocity, concentration, or anomaly evidence requires a conservative path or review.
- **QUARANTINED:** Reward-farming or synthetic-abandonment evidence blocks the recommendation from influencing learning and forces a safe action.

The attack harness demonstrates the failure mode directly: concentrated device/IP fingerprints accept incentives at a high apparent rate, then receive `downstream_quality = 0.0` to represent cancellation or chargeback. A naive propensity model reads the immediate payment as success. The integrity-aware learner keeps the record for audit but removes it from policy training.

### Deterministic policy boundary

Model output is a proposal, not authority. The guardrail layer applies the following controls before execution:

- **Merchant veto:** The final action must be present in the incoming `allowed_actions`; otherwise it falls back to `no_action`.
- **Grace window:** Cases younger than the configured recovery window cannot receive a discount.
- **Offer ladder:** A recommended discount tier outside the merchant's ladder is suppressed.
- **Incentive ceiling:** The selected tier cannot exceed the incoming `max_incentive` percentage; its rupee cost must also fit the remaining merchant budget and configured contact limits.
- **UPI retry cap:** UPI cases at or above the configured 1+3 attempt boundary are suppressed.
- **High-value retry routing:** A retry above the project's INR 15,000 AFA threshold is changed to a customer-authorized payment link.
- **Integrity quarantine:** Quarantined cases cannot receive an incentive action.

These are explicit project rules that model RBI/NPCI-related payment constraints for the demo. They are not a substitute for legal review, acquiring-bank requirements, Razorpay production approval, or a merchant's own compliance program.

### ON-AUTO circuit breakers and human approval

Decision and side effect are separate states. ON-AUTO can create a Razorpay test link immediately only after the causal recommendation, Integrity Gate, merchant constraints, and deterministic guardrails have all passed. Two circuit breakers specifically prevent risky incentives or suspicious identity activity from executing without review.

#### Circuit breaker 1: merchant-budget concentration

```text
budget_concentration = incentive_amount / merchant_budget

require human review when:
  incentive_amount > 0
  and (
    merchant_budget = 0
    or incentive_amount > 0.25 x merchant_budget
  )
```

The comparison is strict. An incentive equal to 25% of `merchant_budget` can remain eligible for ON-AUTO; an incentive above 25% returns `pending_human_review` with `CIRCUIT_BREAKER_MERCHANT_BUDGET_CONCENTRATION`. `max_incentive` is a separate percentage ceiling used by the learner and guardrails, but it is not the denominator for this concentration check.

Example: for an INR 8,000 case, `max_incentive = 10` permits the learner to consider integer discount tiers from 0% through 10%. If it selects 10%, the discount cost is INR 800. With a merchant budget of INR 2,000, the ON-AUTO threshold is INR 500; INR 800 exceeds that threshold, so the API returns `pending_human_review` and creates no Razorpay link until an operator approves it. The same mechanism works for any submitted percentage, not only 10%.

#### Circuit breaker 2: repeated IP/device activity

The Integrity Gate compares the current case with recent merchant history. More than 10 matching identity attempts in one minute or at least 6 cases sharing an IP/device fingerprint within five minutes produces a WATCH-level signal. More than 20 attempts in one minute, at least 15 fingerprint matches in five minutes, or a high-conversion/zero-downstream-quality mismatch produces a QUARANTINED signal.

- **WATCH or suspicious-but-not-quarantined fingerprint:** return `pending_human_review`; do not create a link.
- **QUARANTINED:** force a safe action such as `no_action` or `suppress`; no approval link is made available.
- **TRUSTED:** continue through the remaining ON-AUTO safety checks.

```mermaid
flowchart TD
    A[Guardrails permit payment_link or incentive_link] --> B{ON-AUTO enabled?}
    B -->|No| H[Return pending_human_review]
    B -->|Yes| C{Incentive exceeds 25% of merchant_budget?}
    C -->|Yes| H
    C -->|No| D{Repeated or suspicious IP/device activity?}
    D -->|WATCH or suspicious marker| H
    D -->|QUARANTINED| S[Suppress action; no link]
    D -->|TRUSTED| E{Cart amount above INR 10,000?}
    E -->|Yes| H
    E -->|No| X[Create Razorpay test link automatically]
    H --> Y[Human clicks Approve and Execute Offer]
    Y --> Z[POST /api/v1/execute/approve_link]
    Z --> X
```

The INR 10,000 high-ticket check and a direct `WATCH` verdict remain additional conservative review conditions. For every review branch, `/api/v1/execute/demo_toggle` stores a pending intervention but does not call Razorpay. The side effect occurs only after the frontend sends the approved case and action to `/api/v1/execute/approve_link`.

## Blue/Green Batch Orchestration

```mermaid
stateDiagram-v2
    [*] --> Champion_v3_5 : Live Production Traffic

    state Champion_v3_5 {
        [*] --> Process_Webhooks
    }

    Champion_v3_5 --> Batch_Job_Triggered : 2:00 AM (n8n Pipeline)
    Batch_Job_Triggered --> Evaluate_Challenger_v3_6 : Offline Sandbox Replay

    Evaluate_Challenger_v3_6 --> ROI_Gate

    ROI_Gate --> Promote_v3_6 : ROI > Incumbent & 100% Quarantine
    ROI_Gate --> Rollback_v3_5 : Canary Failed (Margin Dropped)

    Promote_v3_6 --> [*] : v3.6 is new Champion
    Rollback_v3_5 --> [*] : v3.5 Remains Active
```

In this repository, `Live Production Traffic` in the required state diagram means the active serving pointer in the local/test demonstration. The repository does not deploy production financial traffic.

### Why learning is asynchronous

Online learning is deliberately excluded from the serving path. A fraud ring should not be able to create events, receive incentives, produce misleading short-term labels, and alter the active policy during the same traffic window. RecovPilot instead uses this sequence:

1. Freeze the active Champion policy for request-time decisions.
2. Close attribution windows and label outcomes offline.
3. Remove `QUARANTINED` records from the candidate training set.
4. Evaluate the Challenger on held-out and canary-style evidence.
5. Promote only when the candidate clears the configured lift, sample-support, risk-exposure, and quarantine gates.
6. Persist the result to `batch_policy_runs` and the active version to `policy_versions`.

The general promotion evaluator uses 1,000 bootstrap iterations for a 95% confidence interval, requires at least 200 samples per segment, and rejects a maximum policy delta above 30%. The buildathon's `v3.5` versus `v3.6` admin endpoint is a deterministic state-machine demonstration: its standard and rollback metrics are simulated and persisted so n8n, idempotency handling, audit state, and restart recovery can be exercised without claiming a production experiment.

### n8n handshake

n8n is isolated from the frontend. A cron or manual n8n HTTP node sends:

```http
POST /api/v1/admin/trigger_batch_learning
Content-Type: application/json
Idempotency-Key: <unique-run-key>
```

FastAPI evaluates the requested standard or rollback branch, records one batch run for the idempotency key, updates the active policy pointer when promotion succeeds, and returns the Champion/Challenger metrics. The SQLite-backed active policy is restored by the application lifespan after a server restart.

## The 5 Hero Demo Scenarios

The scenarios are deterministic evidence harnesses with fixed seeds. They exist to expose specific failure modes; they are not production performance claims.

1. **The Discount Wins Trap** (`discount_wins_trap`)

   A discount has the highest raw conversion, but a lower-cost payment link produces better incremental net recovery. This separates conversion optimization from margin-aware causal optimization.

2. **The Recovery Casino** (`recovery_casino`)

   Five hundred synthetic incentive-farming cases are concentrated across a small device/IP pool. They show 98% immediate conversion and zero downstream quality, testing whether the Integrity Gate prevents reward poisoning.

3. **The Learner That Admits It Was Wrong** (`policy_rollback`)

   A hidden response-curve shift causes the Challenger canary to fail. The demo records `REJECTED_ROLLBACK`, returns the incumbent payment-link behavior, and keeps `v3.5` active.

4. **Recovery Agent OFF vs ON** (`off_vs_on_casino`)

   The baseline and causal agent operate on the same immutable 10,000-case stream and common random outcomes. This controls the comparison so the measured difference comes from policy behavior rather than different samples.

5. **Naive ML vs Recovery Learning Agent** (`predictive_vs_causal`)

   The OFF branch intentionally represents a propensity model that chooses an expensive 10% incentive for raw conversion. The ON branch rejects the weak-margin discount and selects a permitted payment link, demonstrating the difference between prediction and incremental lift.

The frontend can warm each scenario, edit amount, case age, merchant budget, maximum incentive, and allowed actions, then execute paired OFF/ON requests. Comparative logs appear only after both paths have completed.

## Local Setup & Execution Guide

### Prerequisites

- Python 3.11 with `pip`
- Node.js and npm compatible with the repository's Vite version
- Git
- Optional: Razorpay test credentials for payment-link execution
- Optional: ngrok for public webhook delivery
- Optional: n8n for scheduled batch-policy calls

### 1. Clone and enter the repository

```bash
git clone <repository-url>
cd recovery-learning-agent
```

### 2. Create the backend environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Set test credentials only in `.env`. The repository ignores `.env`, `rzp_api.env`, SQLite databases and sidecar files, dependency directories, and generated model artifacts.

```dotenv
RAZORPAY_KEY_ID=rzp_test_replace_me
RAZORPAY_KEY_SECRET=replace_me
RAZORPAY_WEBHOOK_SECRET=replace_with_dashboard_webhook_secret
RAZORPAY_WEBHOOK_MERCHANT_BUDGET=0
RAZORPAY_WEBHOOK_MAX_INCENTIVE=0
RAZORPAY_WEBHOOK_RECOVERY_WINDOW_HOURS=48
RAZORPAY_WEBHOOK_OFFER_LADDER=0,3,5,8,10
RAZORPAY_WEBHOOK_ALLOWED_ACTIONS=retry,payment_link,no_action
RAZORPAY_WEBHOOK_POLICY_VERSION=v3.5-live-test
```

`RAZORPAY_WEBHOOK_MAX_INCENTIVE` is the percentage ceiling for live webhook decisions. A value of `0` disables discounts by default; set an explicit percentage for a live demo policy. The dashboard sends its own editable `max_incentive` percentage on each simulator request, so its scenario presets are starting values rather than engine-level limits.

Never commit real key IDs, secrets, webhook secrets, database credentials, or generated artifacts.

Razorpay Test Mode permits up to 30 Payment Links per business. Once that provider-side quota is exhausted, link approvals remain pending and the API returns `429` with the Razorpay reason instead of reporting a generic gateway failure. Request a higher testing limit from Razorpay Support or use another test business before retrying the approval.

### 4. Seed the simulation database

```bash
python scripts/simulate_environment.py --reset
```

This creates `recovery_agent.db` with 5,000 clean randomized cases and 500 labeled attack cases across recovery cases, assignments, interventions, outcomes, and integrity state. The attack cases are retained for audit and benchmark evaluation but excluded from trusted model training.

`recovery_agent.db` is local runtime state and must not be committed. It is ignored by Git; evaluators should generate their own fresh database with the seed command above.

### 5. Start FastAPI

```bash
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

At startup, the lifespan hook creates missing tables, restores the active policy version from SQLite, and loads or trains the causal-model artifact when eligible data is available.

Open:

- API documentation: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/api/v1/health>
- Telemetry source: <http://127.0.0.1:8000/api/v1/telemetry/status>

### 6. Start the React dashboard

```bash
cd frontend
npm install
npm run dev
```

The frontend uses `http://127.0.0.1:8000` by default. To target another backend, set `VITE_API_BASE_URL` before starting Vite:

```bash
VITE_API_BASE_URL=https://your-tunnel.example npm run dev
```

### 7. Run the five-scenario demo

1. Select a scenario in the frontend.
2. Review or edit amount, case age, merchant budget, maximum incentive percentage, and allowed actions.
3. Use paired execution to run the same context with the agent OFF and ON.
4. Inspect final action, amount, discount cost, net expected recovery, integrity status, policy version, and reason codes.
5. If a high-risk action is pending review, use **Approve & Execute Offer** to call the approval endpoint and create the Razorpay test link.
6. If automatic execution is enabled, only low-risk executable actions create a link during evaluation.

### 8. Run the benchmark

```bash
python scripts/run_benchmark.py
```

The benchmark loads the 5,500 simulator cases, performs an 80/20 train/test split over five rounds, and compares:

- Static baseline policy
- Naive `LogisticRegression` propensity policy
- Integrity-filtered multi-treatment T-Learner

It reports incremental recovery lift, incremental recovered revenue, net recovery ROI, and whether the policy avoided promoting incentives to the attacker cohort. The outcomes are generated from the repository's synthetic ground-truth response curves, not live merchant data.

### 9. Connect a Razorpay test webhook through ngrok

Start the API, then expose port 8000:

```bash
ngrok http 8000
```

Configure the Razorpay **Test Mode** webhook URL as:

```text
https://<your-ngrok-domain>/api/v1/webhooks/razorpay
```

Use `/api/v1/webhooks/razorpay` for signed Razorpay `payment.failed` events. `/api/v1/intake/webhook` is the generic normalization route and is not the signed Razorpay listener.

The webhook secret in the Razorpay dashboard must match `RAZORPAY_WEBHOOK_SECRET`. Razorpay amounts arrive in paise and are converted to rupees by the handler.

### 10. Trigger the batch state machine

Standard promotion demonstration:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/admin/trigger_batch_learning \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: local-standard-run-001' \
  -d '{"trigger_source":"manual","force_scenario":"normal"}'
```

Rollback demonstration:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/admin/trigger_batch_learning \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: local-rollback-run-001' \
  -d '{"trigger_source":"manual","force_scenario":"policy_rollback"}'
```

For n8n, point the HTTP Request node at the same path through the ngrok domain. Generate a unique `Idempotency-Key` for each intended run; retries with the same key return the recorded result instead of creating a duplicate batch entry.

### 11. Verify the repository

Backend tests:

```bash
python -m pytest tests/
```

Frontend checks:

```bash
cd frontend
npm run lint
npm run build
```

### Repository layout

```text
recovery-learning-agent/
|-- agents/
|   |-- orchestrator.py          # Route, execute, and emit audit output
|   |-- router.py                # Deterministic-first hybrid intent router
|   `-- subagents.py             # Incentive and zero-cost retry agents
|-- app/
|   |-- baseline_policy.py       # Agent-OFF policy path
|   |-- database.py              # SQLite engine and sessions
|   |-- demo_scenarios.py        # Five deterministic evidence harnesses
|   |-- guardrails.py            # Merchant and payment-policy constraints
|   |-- intake.py                # Event normalization
|   |-- integrity.py             # Abuse detection and quarantine
|   |-- learner.py               # Multi-treatment T-Learner
|   |-- main.py                  # FastAPI lifecycle and routes
|   |-- models.py                # SQLAlchemy persistence models
|   |-- razorpay_client.py       # Razorpay test payment links
|   |-- recovery_simulator.py    # Counterfactual demo outcomes
|   |-- risk_engine.py           # Auto-execution/HITL routing
|   `-- schemas.py               # Pydantic v2 contracts
|-- frontend/                    # React/Vite dashboard
|-- scripts/
|   |-- run_benchmark.py
|   |-- seed_and_train.py        # Cold-start JSONL seeder and artifact trainer
|   |-- simulate_environment.py  # SQLite cases and attack harness
|   `-- test_model.py            # Local model inspection utility
|-- tests/                       # API, policy, persistence, and safety tests
|-- .env.example
|-- requirements.txt
`-- README.md
```

### Scope and limitations

- All supplied benchmark and hero-scenario data is synthetic.
- The current SQLite configuration is appropriate for local demonstration and auditability, not multi-instance production serving.
- Champion/Challenger admin metrics are deterministic demo inputs; production promotion would require real held-out merchant outcomes and an external deployment controller.
- The model uses the features implemented in this repository and should not be interpreted as a general underwriting, fraud, or credit-risk model.
- No wealth, HNI, or sensitive socioeconomic inference is performed.
- Production rollout would require merchant-specific calibration, security review, observability, data retention controls, database migration, and formal RBI/NPCI/Razorpay compliance validation.
