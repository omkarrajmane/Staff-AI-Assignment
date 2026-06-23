# VoltEdge — Automated Warranty & Claims Agent

A multimodal autonomous agent that converses about a hardware issue, retrieves
the governing warranty policy (RAG), requires a device photo for every claim
(escalating to a human if none is available), validates "proof of damage" from
the uploaded image, and renders an **auditable, reproducible** claim decision.

> **Status: P0 complete.** The core loop is implemented and tested — a
> conversational agent (with a browser chat UI), RAG (cite-or-abstain), visual
> validator, and deterministic decision engine all run end-to-end via
> `docker compose up --build`. The test suite is designed to run without API keys
> or network access once dependencies are installed.

## What's implemented vs. architecture-only

This prototype deliberately implements the **P0 core loop** from
[`ARCHITECTURE.md`](ARCHITECTURE.md) and treats the rest as architecture-only,
per the phased roadmap (§10). This is a scope judgment, not an omission.

| Subsystem | P0 (built) | Architecture-only (designed, not coded) |
|---|---|---|
| Reasoning engine / state machine | ✅ core stage subset + JSONL event-sourced chat loop | durable production graph/checkpointing, e.g. LangGraph + Postgres, distributed concurrency/CAS |
| RAG (cite-or-abstain) | ✅ Chroma + OpenAI embeddings | pgvector, version-pinned snapshots |
| Visual validator | ✅ `VoltEdgeDamageReport` | diagnostic capture, provenance-before-sanitize |
| Deterministic decision engine | ✅ predicate table + objective-only auto-deny | full rule-table versioning |
| Device registry / entitlement | ✅ fixture-backed lookup or ESCALATE | system-of-record registry (§3) |
| Anti-fraud / artifact integrity | ⛔ stub | provenance/liveness/correlation (§7) |
| Fulfillment ledger | ⛔ stub | two-phase exactly-once ledger (§8) |

**Entitlement scope note.** The P0 demo uses a fixture-backed registry and asks
for order / serial / email because there is no real customer account system in
the take-home environment. In a real deployment, the customer would already be
logged in and would select the registered VoltEdge product/application they need
help with before the chat starts. That selected product would provide the
entitlement proof, warranty clock, prior-claim history, and device flags up
front; the chat would focus on claim-specific evidence such as symptoms, photos,
and diagnostic captures.

## Stack

| Concern | Choice |
|---|---|
| API | FastAPI |
| Reasoning (smart / cheap) | `google/gemini-3.1-pro-preview` / `google/gemini-3.5-flash` via **OpenRouter** |
| Vision | Gemini multimodal via OpenRouter |
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector store | Chroma (in-process; production target is pgvector — see §4) |
| Packaging | Docker + Docker Compose |

Two providers by design: OpenRouter for generation/vision, OpenAI for embeddings
(best-of-each; they are independent concerns — see ARCHITECTURE §2.3).

## Setup

```bash
cp .env.example .env        # then fill in OPENROUTER_API_KEY and OPENAI_API_KEY
docker compose up --build   # one-command setup -> http://localhost:8000
```

Health check:

```bash
curl localhost:8000/healthz
```

Submit a claim:

```bash
curl -s -X POST localhost:8000/claims \
  -H "Content-Type: application/json" \
  -d '{
    "component": "charging_cable_connector",
    "symptom": "connector housing cracked, intermittent charging",
    "claimed_cause": "failed during normal use",
    "message": "My charger connector cracked and now charges intermittently."
  }'
```

Without a registry entitlement the agent fails closed to `ESCALATED` (the safe
default). Supplying a valid entitlement drives full RAG retrieval and returns a
cited decision (`APPROVED` / `DENIED`) with policy excerpts. In production, this
entitlement would normally come from the logged-in account's selected registered
product rather than from the chat user typing identifiers.

### Chat UI

The agent ships a single-page chat UI — open <http://localhost:8000/> in a
browser and describe the issue in plain language. It slot-fills the structured
claim from the conversation, **asks a clarifying question when information is
missing** (e.g. an ambiguous component resolves to `unknown` rather than a
guess), and renders the decision in plain language. The same multi-turn loop is
available programmatically: `POST /claims` (seed with a `message`) then
`POST /claims/{id}/messages` to continue the conversation.

### Local (without Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env        # fill in keys
uvicorn app.main:app --reload
pytest                      # full P0 suite; no keys/network needed
```

## Layout

```
app/
  main.py            FastAPI entrypoint (chat UI at /, claims REST API, /healthz)
  static/            single-page chat UI (index.html)
  config.py          env-driven settings
  schemas/           typed contracts, lifted from ARCHITECTURE §2.2/§3.3/§5/§6
  llm/               OpenRouter (chat/vision) + OpenAI (embeddings) clients
  agent/             orchestrator + conversational intake/clarification (§2)
  rag/               policy indexer + cite-or-abstain retriever (§4)
  vision/            visual validator -> VoltEdgeDamageReport (§6)
  decision/          deterministic decision engine (§5)
data/images/         test images (Damaged / Normal / Invalid)
sample-policy.md     warranty policy corpus (RAG source)
tests/               P0 test suite (no keys/network needed)
```

## Documents

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — production design, model selection, guardrails.
- [`EVALS.md`](EVALS.md) — evaluation framework, observability design, and test-suite coverage.
- [`AI_USAGE.md`](AI_USAGE.md) — AI collaboration log: where AI accelerated, where it needed guardrails.
