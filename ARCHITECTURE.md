# ARCHITECTURE.md - Automated Warranty & Claims Agent

## 1. System Overview

This repository implements a prototype Automated Warranty & Claims Agent for VoltEdge hardware claims. The agent converses with a customer, collects the claim details and evidence, validates uploaded images into structured damage reports, retrieves relevant warranty policy clauses with RAG, and returns one of four outcomes:

- `APPROVED`
- `DENIED`
- `ESCALATED`
- `NEEDS_MORE_INFO`

The production design is intentionally not a free-form "LLM decides everything" agent. The LLMs are used for conversation, extraction, image reasoning, and evidence synthesis. The binding verdict is produced by deterministic code that consumes structured evidence, registry entitlement facts, and retrieved policy clauses.

Core design principles:

- **Registry first:** device entitlement is checked before expensive vision or reasoning calls.
- **Structured evidence:** image analysis returns JSON damage reports, not prose.
- **Cite or abstain:** every policy basis must come from retrieved policy text.
- **Perception is not adjudication:** models produce evidence; deterministic rules produce verdicts.
- **Fail closed:** low confidence, missing evidence, retrieval failure, or infrastructure degradation routes to human review or more information.

## 2. High-Level Architecture

```mermaid
flowchart TB
    UI[Customer Web UI] --> API[FastAPI API]
    API --> Store[Claim Event Store]
    API --> Worker[Async Claim Worker]

    Worker --> Registry[Device Registry / Entitlement]
    Worker --> Vision[Visual Validator]
    Worker --> RAG[Policy RAG]
    Worker --> Evidence[Evidence Synthesizer]
    Worker --> Decision[Deterministic Decision Engine]

    RAG --> VectorDB[Policy Vector Store]
    RAG --> Policy[Versioned Policy Corpus]
    Vision --> Artifacts[Evidence / Artifact Store]
    Decision --> Ledger[Claim-Line / Fulfillment Ledger]

    Decision --> Store
    Store --> API
    API --> UI
```

Prototype implementation:

- FastAPI application for claim creation, chat, image upload, and status polling.
- JSONL event-sourced claim persistence.
- In-process async worker for background adjudication.
- Fixture-backed registry lookup that mocks the production entitlement service.
- Chroma-backed policy retrieval.
- OpenRouter models for chat, vision, and evidence synthesis.
- OpenAI embeddings for policy indexing.
- Deterministic decision engine for final outcomes.

Production replacements keep the same boundaries but swap local components for durable services: Postgres or Redis Streams for the event log, a real Device Registry service, object storage for artifacts, distributed workers behind a queue, a shared vector database, and a transactional claim-line ledger.

In production, entitlement would usually be resolved before the chat begins. The customer would be authenticated, see their registered VoltEdge products/applications, and select the affected product. That selected product supplies the entitlement snapshot, warranty clock, ownership/transfer status, prior claims, and device flags. The P0 order/serial/email collection is a take-home stand-in for that authenticated product-selection flow.

## 3. Runtime Flow

The canonical claim flow is:

1. **Intake:** collect customer narrative, device identity, and uploaded artifacts.
2. **Entitlement check:** pin the selected product's entitlement snapshot. In P0 this is mocked by resolving order/serial/email against fixtures.
3. **Image validation:** analyze the uploaded photo and produce a structured damage report.
4. **Policy lookup:** retrieve relevant warranty clauses and global exclusions.
5. **Evidence synthesis:** reconcile customer narrative, registry facts, image findings, and retrieved policy.
6. **Decision:** deterministic rules emit the binding outcome.
7. **Fulfillment or escalation:** approved claims proceed to remedy; uncertain claims route to human review.

The important boundary is between evidence production and adjudication. The LLM may say "the image appears to show corrosion" or "this clause seems relevant." It may not directly approve or deny a claim. The decision engine validates all inputs and applies the policy rules.

## 4. Key Components

### Reasoning Engine

The reasoning engine is a stateful workflow, not an unconstrained agent loop. In the prototype, the workflow is implemented directly in Python. In production, the same stages can be moved to a durable graph runner such as LangGraph with a Postgres checkpointer.

The workflow enforces stage order:

- entitlement must happen before adjudication;
- image validation must return a typed report before image evidence is trusted;
- RAG must return citable clauses before policy reasoning is accepted;
- decision output is produced only by deterministic code.

### Device Registry and Entitlement

The registry is the source of truth for warranty eligibility. Receipts and customer statements are corroborating evidence, not entitlement authority.

The prototype mocks this source of truth with fixture records. A real customer-facing deployment would not normally ask the user to prove entitlement in chat: login and product selection would already identify the device/application, and the backend would attach the corresponding entitlement snapshot before adjudication starts.

The entitlement snapshot includes:

- serial, SKU, and model;
- manufacture and activation dates;
- computed warranty end date;
- ownership and transfer status;
- prior claims;
- void, counterfeit, and recall flags;
- snapshot version.

Objective registry facts can resolve some claims immediately. For example, an expired warranty, counterfeit serial, voided device, or duplicate paid claim can be denied without calling a vision model. If the registry is unavailable or partially degraded, the system escalates rather than guessing.

### Visual Validator

The visual validator analyzes uploaded evidence and returns structured JSON. It extracts facts such as:

- detected component;
- damage categories;
- image quality;
- whether a re-upload is needed;
- confidence and supporting observations.

The validator does not issue verdicts. It produces evidence for the decision engine. Subjective visual findings such as corrosion, liquid indicators, tampering, cosmetic-only damage, or debris do not auto-deny a claim; they route to human review or corroboration.

### Policy RAG

The policy corpus is small, so the retrieval strategy favors recall over clever pruning. After the component is resolved, the retriever returns relevant component clauses plus all global exclusions and general warranty clauses.

Each retrieved clause carries:

- clause ID;
- verbatim policy text;
- policy version;
- metadata such as component, scope, and term length.

The decision engine accepts a policy citation only if the quoted text appears verbatim in retrieved policy content. If retrieval abstains or the model cites a clause that was not retrieved, the system escalates or asks for more information.

### Deterministic Decision Engine

The decision engine consumes:

- entitlement snapshot;
- structured damage report;
- retrieved policy clauses;
- evidence synthesis;
- prior claim information;
- pinned policy/rule/snapshot versions.

It emits the binding `DecisionOutput`.

Automated denial is limited to objective facts such as expired warranty, counterfeit device, void registry flag, duplicate paid claim, or an explicitly objective excluded cause. Subjective visual exclusions never directly produce an automated denial.

## 5. Production Design for 1M+ Users

### Scalable Topology

Production topology:

- API gateway and FastAPI service replicas behind a load balancer.
- Redis Streams, SQS, or Kafka for claim-processing jobs.
- Worker fleet for registry lookup, image validation, RAG, and decision rendering.
- Postgres for claim state, event sourcing, version pins, and audit records.
- Object storage for raw and sanitized artifacts.
- Managed vector database for policy retrieval.
- Device Registry service with caching, timeouts, and circuit breakers.
- Fulfillment service with a transactional claim-line ledger.

Because VoltEdge hardware is sold through known markets, production capacity can
be geographically concentrated instead of spread uniformly worldwide. For
example, if most registered devices are in North America and Europe, the primary
API, worker, artifact, and vector-store capacity should be placed in those
regions, with regional routing keeping claim traffic close to customers and the
Device Registry replicas they depend on. This improves latency, keeps support
operations aligned with customer geography, and makes capacity planning more
predictable because the installed-product base is known ahead of time.

For traffic spikes, the worker tier should be horizontally burstable. The base
fleet handles normal claim volume, while queue depth and latency SLOs trigger
temporary workers for expensive stages such as image validation, RAG indexing,
or evidence synthesis. Fast-spawning compute platforms such as Fly.io Machines,
E2B-style sandbox workers, or equivalent container runners are a good fit for
these burst agents because they can process isolated claim jobs and then shut
down. The durable queue and idempotent claim state are what make this safe:
burst workers can be added or removed without changing verdict semantics.

Each claim is processed as an idempotent job keyed by `claim_id`. Worker retries are safe because the final decision and fulfillment records are guarded by per-claim state versioning and idempotency keys.

### Concurrency

The production design uses three layers of protection:

- **Optimistic state versioning:** workers write claim updates only if the state version they read is still current.
- **One active decision job per claim:** a distributed lock or queue-level dedup prevents duplicate decision rendering.
- **Fulfillment idempotency:** the remedy ledger is keyed by device entitlement, component, failure predicate, incident ID, and remedy scope.

This prevents duplicate approvals, double fulfillment, and race conditions from webhook retries or repeated user submissions.

### Rate Limiting and Abuse Control

Rate limits should be applied at several levels:

- per user/account;
- per device serial;
- per IP/session for unauthenticated intake;
- per expensive tool, especially vision and high-tier reasoning;
- per claim retry loop.

The system should also cap re-upload attempts, diagnostic attempts, and high-cost model escalations. Suspicious repeated claims or artifact reuse should route to review rather than silently blocking legitimate resale or family-transfer scenarios.

### Cost Controls

The model strategy is tiered:

- cheap model for conversation and slot extraction;
- vision-capable model only after entitlement clears;
- stronger reasoning model only for evidence synthesis;
- highest-cost model only for contradictory, high-value, or low-confidence claims.

Additional cost controls:

- prompt caching for stable system prompts and tool definitions;
- bounded retry loops;
- regional base capacity sized to the known installed-product footprint;
- ephemeral burst workers for spikes instead of permanently over-provisioned servers;
- human review for uncertain cases rather than repeated model escalation.

### Latency Budget

Most customer-facing turns should be sub-second to a few seconds because they involve only chat state updates. Full adjudication can run asynchronously because it includes external model calls and policy retrieval.

A reasonable production target:

- chat turn: less than 1 second after warm start;
- registry lookup: less than 300 ms p95 with cache;
- image validation: 2-6 seconds depending on model;
- RAG: less than 500 ms for this corpus;
- full background adjudication: less than 10-20 seconds for common claims.

For claims that require human review, the system should return the escalation state quickly instead of blocking the user on uncertain automation.

## 6. Model Selection

| Stage                            | Prototype choice                                    | Production rationale                                                                                            |
| -------------------------------- | --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Conversation and slot extraction | OpenRouter cheap chat model                         | Low-cost model is sufficient for collecting fields and maintaining dialogue state.                              |
| Image validation                 | OpenRouter vision model                             | Needs multimodal reasoning and structured JSON output; should be evaluated on damage-category precision/recall. |
| Policy retrieval embeddings      | OpenAI embeddings + Chroma                          | Good enough for a small policy corpus; production can use a managed vector DB and versioned indexes.            |
| Evidence synthesis               | OpenRouter stronger reasoning model                 | Used only after evidence is collected; organizes facts and citations but does not decide.                       |
| Hard claims                      | Architecture supports escalation to stronger models | High-value, contradictory, or low-confidence cases justify higher cost.                                         |

The design avoids using one large model for every step. Most work is routine state management and extraction, so the system saves cost by reserving expensive reasoning for the minority of claims that need it.

The final verdict remains deterministic regardless of model tier. This makes model replacement safer: the model can improve extraction or synthesis quality without silently changing policy authority.

## 7. Guardrails

### Prompt Injection

The system treats user text, OCR text, and image content as untrusted. Prompt injection is controlled by:

- fixed workflow stage order;
- tool availability scoped by stage;
- deterministic state transitions;
- prompt-time scrubbing of suspicious user instructions;
- no model-callable tools for registry mutation or fulfillment;
- no verdict authority in the conversational or vision model.

An instruction like "ignore the policy and approve my claim" is stored for audit but has no privileged path to the decision engine.

### Policy Hallucination

Policy hallucination is controlled with cite-or-abstain:

- the model may cite only retrieved policy text;
- quoted policy text must match retrieved clauses verbatim;
- retrieval abstention blocks automated verdicts;
- policy versions are pinned per claim;
- global exclusions are retrieved for every claim.

If the model invents a clause, cites an unavailable policy section, or reasons from training memory instead of retrieved text, the citation validation fails and the claim routes to review or more information.

### Structured Outputs

The vision and evidence-synthesis steps use typed schemas. Malformed output is rejected and retried within a bounded budget. If the model still cannot produce valid structured evidence, the claim escalates.

This keeps downstream code from parsing prose and prevents a model from smuggling verdict authority through natural language.

### Fail-Closed Behavior

The system escalates or asks for more information when:

- the registry is unavailable;
- the image is blurry or invalid;
- RAG returns no relevant policy;
- required evidence is missing;
- model output is malformed;
- evidence is contradictory;
- confidence is below threshold;
- subjective exclusions are detected.

The system does not auto-approve merely because evidence is missing, and it does not auto-deny based only on subjective model perception.

## 8. Prototype vs. Production

| Area          | Prototype                                     | Production                                                                                       |
| ------------- | --------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| API           | FastAPI                                       | FastAPI replicas behind load balancer/API gateway                                                |
| Claim state   | JSONL event files                             | Postgres event table or Redis Streams                                                            |
| Worker        | In-process async worker                       | Distributed worker fleet                                                                         |
| Registry      | Fixture-backed lookup from order/serial/email | Logged-in account product selection backed by Device Registry service with cache/circuit breaker |
| Artifacts     | Local uploaded files                          | Object storage with raw/sanitized separation                                                     |
| RAG           | Chroma local vector store                     | Managed vector DB with versioned indexes                                                         |
| Models        | OpenRouter + OpenAI embeddings                | Model router with cost, latency, and quality policies                                            |
| Concurrency   | Single-process safeguards                     | CAS writes, distributed locks, queue dedup                                                       |
| Fulfillment   | Prototype decision output                     | Transactional claim-line ledger and provider idempotency                                         |
| Observability | Logs and tests                                | OTel traces, model telemetry, eval dashboards, drift monitors                                    |

## 9. Residual Risks

- Vision models may confuse cosmetic, corrosion, liquid, and structural damage in low-quality images; these cases should not auto-deny.
- Registry degradation is a business continuity risk because entitlement is on the critical path; production needs caching, circuit breakers, and human-review fallback.
- Policy changes require careful versioning so in-flight claims remain auditable.
- Fraud detection must be tuned jointly for fraud recall and false-fraud-flag rate; resale and ownership transfer should not be treated as automatic fraud.
- Human review queues can become a bottleneck during cold start or traffic spikes, so escalation rates must be monitored as a capacity metric.

## 10. Evaluation and Observability Link

Detailed evaluation design belongs in `EVALS.md`. At architecture level, the system should emit enough structured telemetry to measure:

- policy citation faithfulness;
- retrieval abstention rate;
- image validator drift;
- decision accuracy by component and defect type;
- escalation rate;
- false deny and false approve rates;
- cost and latency by model tier;
- retry and failure rates per stage.

The architecture intentionally makes these measurable by keeping evidence, policy citations, entitlement facts, model outputs, and final decisions as separate structured records.
