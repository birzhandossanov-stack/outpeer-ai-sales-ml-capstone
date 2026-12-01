# CRM integration evidence — Outpeer Capstone

**Date:** 2026-11-13
**Purpose:** document the TezPharm CRM QA Sandbox as the equivalent deployment/demo interface for the Outpeer Capstone.
**Scope:** read-only architecture and runtime verification; no Production deployment or configuration changes were made in this review.

## 1. Mapping to the Capstone requirement

The Outpeer rubric wording recorded in this project accepts a GitHub/Streamlit **or equivalent** project with example data, source code and a reproducible demonstration. Decision 2026-12-01: Streamlit is the primary live demo. The TezPharm CRM «Песочница» is an optional additional demonstration, shown only after the acceptance checklist below passes. Acceptance has not passed yet.

The academic scope remains unchanged: four-class text classification and separate rule-based priority. This does not expand the Capstone into the commercial TezPharm AI Sales Agent product.

## 2. Runtime path

```text
Main TezPharm CRM UI (/sandbox)
        |
        | same-origin sandbox routes
        v
Server-side QA bridge (HTTPS, pinned QA host, shared-secret authentication)
        |
        v
Isolated QA backend (separate project)
        |
        +--> OUTPEER ML: frozen TF-IDF + Logistic Regression artifact
        +--> existing Rules / Decision Engine / LLM pipeline
        +--> QA-only history and trace
        |
        v
QA database and dedicated persistent volume

No Production ML inference. No Production fallback. QA Outbox delivery disabled.
```

## 3. Verified evidence

- Main CRM repository contains the sandbox routes and server-side proxy. In Production, these routes forward to the pinned QA backend; the bridge rejects unapproved hosts and fails closed.
- The Production CRM service is online and is configured with the QA bridge address and a shared secret (variable names only were checked; secret values were not read).
- A separate, isolated QA project hosts the QA backend with its own persistent volume.
- The latest QA backend deployment succeeded and the service is online.
- Runtime log confirms the frozen model loaded as `outpeer-capstone-classifier-v1` with SHA-256 `7327f142f08df29f0d5e433ea44018ec1eec492712698ea6c96e71e82f9a6eb2`.
- Runtime log confirms ML warmup status `ready` for the same model ID and SHA-256.
- QA backend HTTP logs show authenticated internal send/history requests returning HTTP 200; invalid-secret negative checks return HTTP 401.
- QA telemetry contains `OUTPEER_SHADOW` records with model quality label `synthetic_capstone_artifact_unvalidated_on_live_data`. Observed low-confidence results abstain below threshold 0.72; shadow telemetry records `business_actions_executed: []`.
- QA logs repeatedly state that outbound delivery is disabled and the Outbox is left untouched.
- The CRM sandbox bridge and QA runner hardening changes are merged in the (private) CRM repository; the QA-only ML integration change remains a draft and is deployed only to the isolated QA backend.
- QA CI for the QA-only ML integration change completed successfully, including the hybrid ML/Claude integration workflow and QA Sandbox export workflow.

## 4. Important evidence boundary

The current evidence proves that the QA runtime loaded the hash-pinned model and processed QA Sandbox requests. It does **not** prove model quality on real customer traffic, probability calibration, business impact, or Production inference.

The current QA telemetry includes low-confidence abstentions. This demonstrates safe abstention behavior, not high classification accuracy.

The Production CRM UI route has historical successful requests, but a fresh end-to-end acceptance through the main CRM UI after the latest QA backend deployment is still required. Recent QA Preview requests are not a substitute for that main-CRM acceptance test.

The Capstone Git repository intentionally excludes the binary `models/classifier.joblib`. The local Capstone artifact checksum must be compared with the runtime-pinned SHA-256 above before declaring artifact provenance fully reconciled.

## 5. Acceptance checklist

- [x] Main CRM contains the «Песочница» UI and server-side QA proxy.
- [x] QA backend is online with a separate persistent volume.
- [x] Frozen model loads after SHA-256 verification; warmup reports `ready`.
- [x] QA internal send/history endpoints return HTTP 200; invalid secret returns 401.
- [x] QA outbound delivery is disabled.
- [ ] Run one synthetic test message through the **main Production CRM UI** and confirm the response plus ML technical trace. The request must remain routed to QA.
- [ ] Compare the user's local Capstone `models/classifier.joblib` SHA-256 with `7327f142f08df29f0d5e433ea44018ec1eec492712698ea6c96e71e82f9a6eb2`.
- [ ] Rehearse the 10-minute defense with Streamlit as the primary demo; add the CRM Sandbox only if the items above pass.

## 6. Safety constraints

- Do not merge the QA-only ML integration change or deploy any new Production code as part of this Capstone demo preparation.
- Do not change Production environment variables, databases, model flags, channels or Outbox.
- Do not use real customer data in the defense demo.
- Do not expose shared secrets, API keys, customer identifiers or raw conversation logs.
- Do not describe the model as production-ready or validated on real customers.