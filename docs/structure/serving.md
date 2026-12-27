# Serving: server, daemon, scheduling, auth and UIs

> First-pass map, written by automated read-only readers against `deploy/halo` at `85540c320`.
> The readers skimmed large crates rather than reading every line; usage, intent and
> duplication claims are leads to verify, not settled facts. Confidence is given per unit.


## Overview

These 13 units form the serving and control plane around the GPU engine. The hot path is: hipfire-server (axum HTTP, auth, accounting, batching) hands work to hipfire-daemon-adapter, which spawns the hipfire-daemon child process and talks JSONL using the wire types in hipfire-daemon-protocol. The daemon owns the resident model and uses hipfire-serving-core for load, generate and session logic, which is being extracted so the eval harness can run the same code in-process. hipfire-scheduler is a pure policy crate (residency, admission, leases), and hipfire-auth is a storage crate with no server dependency. The UI side is three crates: hipfire-admin-types (shared DTOs for native and wasm), hipfire-web-ui (browser fetch and SSE helpers), and the two Leptos apps (admin-ui, chat-ui), which hipfire-server embeds as prebuilt dist assets. hipfire-operator (filesystem readers for jobs and training) and hipfire-priv-helper (narrow root helper for doctor) sit off the request path.

The boundaries match AGENTS.md: GPU work stays in the daemon, the daemon is a thin JSONL shell over serving-core, and policy and storage crates are kept free of HTTP and runtime code. Most of the duplication is in the batching and scheduling layers, where the server and serving-core each carry their own batch logic while the migration is still in progress.

## Units

- [`crates/hipfire-server`](#crateshipfire-server)
- [`crates/hipfire-serving-core`](#crateshipfire-serving-core)
- [`crates/hipfire-daemon`](#crateshipfire-daemon)
- [`crates/hipfire-daemon-adapter`](#crateshipfire-daemon-adapter)
- [`crates/hipfire-daemon-protocol`](#crateshipfire-daemon-protocol)
- [`crates/hipfire-scheduler`](#crateshipfire-scheduler)
- [`crates/hipfire-auth`](#crateshipfire-auth)
- [`crates/hipfire-admin-types`](#crateshipfire-admin-types)
- [`crates/hipfire-admin-ui`](#crateshipfire-admin-ui)
- [`crates/hipfire-chat-ui`](#crateshipfire-chat-ui)
- [`crates/hipfire-web-ui`](#crateshipfire-web-ui)
- [`crates/hipfire-operator`](#crateshipfire-operator)
- [`crates/hipfire-priv-helper`](#crateshipfire-priv-helper)

## crates/hipfire-server

*confidence: medium*

The HTTP front door: an axum server (~32.8k lines) exposing OpenAI-style /v1 routes (models, batches, embeddings, rerank, responses, videos), an SD-compatible /sdapi/v1 surface, /chat and /admin UIs, /steer and /train endpoints, plus config resolution, API-key auth, access/usage accounting, heatguard and the in-process batch/job runner. It talks to the inference daemon as a client, not by linking the GPU runtime into its own request path.

**Key modules**

- `crates/hipfire-server/src/lib.rs`: Router assembly (route table at ~L80-140), CORS layer builder, startup config diagnostics logging.
- `crates/hipfire-server/src/routes/sdapi.rs`: Largest file (~9k lines): SD-style txt2img/img2img handlers, image job plumbing.
- `crates/hipfire-server/src/routes/chat.rs`: ~5.4k lines: /v1 chat completions and streaming over the batch runner.
- `crates/hipfire-server/src/batch_runner.rs`: ~4.1k lines: continuous batching engine, per-cycle scheduling, preemption, prefix reuse, arch batch eligibility tables.
- `crates/hipfire-server/src/routes/responses.rs`: /v1/responses (Responses API) handler with ownership via hipfire-auth.
- `crates/hipfire-server/src/routes/admin.rs`: /admin/logs, /admin/stats, config and resolved-config views.
- `crates/hipfire-server/src/deferred_jobs.rs`: Background jobs (image, model download via hipfire download subprocess) tracked under /admin/jobs.
- `crates/hipfire-server/src/api_auth.rs, auth.rs`: Bearer API-key auth for /v1/* and admin-secret check for /operator/admin; split per docs/API_ACCESS.md intent.
- `crates/hipfire-server/src/heatguard.rs`: Thermal/memory guard that unloads models under pressure (see docs/HEATGUARD.md).
- `crates/hipfire-server/src/scheduler.rs, state.rs, accounting.rs, access_admin.rs`: Server-side scheduler wiring, shared AppState, per-request usage accounting, access admin endpoints.

**Usage and entry points**

Binary-less library crate consumed by the hipfire CLI/server launch path. HTTP: /v1/models, /v1/batches/{id}, /v1/embeddings, /v1/rerank, /v1/responses, /v1/videos, /sdapi/v1/txt2img|img2img, /chat, /admin/*, /steer/*, /train/*, /health, /load-progress. Config keys come from hipfire-config (CORS allowlist, bind address).

**Depends on:** `hipfire-config`, `hipfire-auth`, `hipfire-scheduler`, `hipfire-daemon-adapter`, `hipfire-daemon-protocol`, `hipfire-admin-types`, `hipfire-operator`, `hipfire-serving-core`

**Used by:** `hipfire-cli (inferred from Cargo.toml grep)`, `hipfire-daemon-adapter, hipfire-serving-core, hipfire-auth, hipfire-scheduler, hipfire-admin-types, hipfire-operator, hipfire-web-ui (as deps)`

**Design intent**

Owns HTTP, auth, accounting and admission; delegates GPU work to the daemon over JSONL (via hipfire-daemon-adapter). Doc comments at lib.rs and access docs indicate the split between /v1 (API key) and /operator (admin secret). Size suggests several responsibilities (batching engine, sdapi, chat) that could later move to serving-core; inferred, not stated.

**Possible duplication**

- Batch scheduling and continuous batching logic; also in crates/hipfire-server/src/batch_runner.rs vs crates/hipfire-serving-core/src/batch_executor.rs and backend_batch.rs
- Server scheduler wiring vs scheduler policy crate; also in crates/hipfire-server/src/scheduler.rs vs crates/hipfire-scheduler/src/lib.rs (inferred overlap, not fully compared)
- Auth/API-key handling; also in crates/hipfire-server/src/auth.rs and api_auth.rs vs crates/hipfire-auth/src/store.rs (hashing/credentials)

**Legacy or possibly dead**

- Not verified: check whether the /operator/* prefix named in comments matches the actual /admin route table.

**Documentation gaps**

- No crate-level README; the lib.rs doc comments are mostly config-diagnostic helpers, not a module map.
- Route-to-handler table is not documented in one place.
- sdapi.rs size makes it hard to see its ownership boundary.

## crates/hipfire-serving-core

*confidence: medium*

Shared model-serving orchestration (load, generate, session, memory and event plumbing) extracted from the daemon binary so the daemon and the hipfire-eval harness run the same paths. It is mid-migration: the crate doc says modules move out of the daemon bottom-up, with no behaviour change per move.

**Key modules**

- `crates/hipfire-serving-core/src/load.rs`: ~4.7k lines: model loading for the resident-model path.
- `crates/hipfire-serving-core/src/generate.rs, generate_arch.rs, generate_vl.rs`: Generation loop; arch-specific variant; vision-language variant.
- `crates/hipfire-serving-core/src/session.rs`: ~3.3k lines: session state across requests.
- `crates/hipfire-serving-core/src/qwen35_prefill.rs, qwen35_decode.rs, qwen35_batch_spec.rs, lfm2_prefill.rs`: Per-architecture prefill/decode/batch-spec paths.
- `crates/hipfire-serving-core/src/backend_batch.rs, batch_executor.rs, embedding_batch.rs`: Batch execution backends.
- `crates/hipfire-serving-core/src/tiny_harness.rs, examples/tiny_quant_probe.rs`: Tiny-fixture harness and a quant probe example.
- `crates/hipfire-serving-core/src/memory.rs, events.rs, evidence.rs, output_filter.rs`: Memory accounting, event plumbing, evidence records, output filtering.

**Usage and entry points**

Library only; consumed by hipfire-daemon (stdin/stdout path) and hipfire-eval (in-process). Cargo features: arch-lfm2moe, deltanet forwarded to hipfire-rdna and archs.

**Depends on:** `hipfire-config`, `hipfire-runtime`, `hipfire-archs`, `hipfire-evidence`, `hipfire-generate`, `hipfire-prompt`, `hipfire-model`, `hipfire-mixer`, `hipfire-rdna (feature deltanet)`

**Used by:** `hipfire-daemon`, `hipfire-eval (per crate doc)`

**Design intent**

Per docs/plans/2026-06-20-serving-core-eval-lock-extraction.md (workstream A), this is the seam that lets the daemon be a thin JSONL shell. The per-arch files (qwen35_*, lfm2_*) show that arch specifics still leak into this layer rather than behind a capability interface.

**Possible duplication**

- Arch-specific prefill/decode split by file; also in crates/hipfire-serving-core/src/qwen35_prefill.rs vs generate_arch.rs (overlapping generation paths, inferred)
- Batch execution; also in crates/hipfire-serving-core/src/batch_executor.rs vs crates/hipfire-server/src/batch_runner.rs

**Legacy or possibly dead**

- Migration shim state is unclear; daemon may still hold copies of moved modules (verify with diff against crates/hipfire-daemon/src).

**Documentation gaps**

- Migration status per module (which moved from the daemon) is not recorded in the crate.
- Examples directory has a single probe with no doc.

## crates/hipfire-daemon

*confidence: medium*

The inference daemon binary: a long-lived process that reads JSON-lines requests on stdin and writes responses on stdout, owning the GPU-resident model. Requests cover load/unload, generate, batch prefill, calibrate, KLD, LoRA, steer, train and diagnostics.

**Key modules**

- `crates/hipfire-daemon/src/lib.rs`: Main loop, protocol doc, single-instance guard, lease acquisition before HIP init.
- `crates/hipfire-daemon/src/handlers/lifecycle.rs`: ~1.7k lines: load, unload, reset, model lifecycle.
- `crates/hipfire-daemon/src/handlers/generate.rs, batch.rs, sessions.rs`: Generation and batch-session request handlers.
- `crates/hipfire-daemon/src/handlers/calibrate.rs, train.rs, hneurons.rs, steer.rs, lora.rs, diag.rs, status.rs`: Specialised request handlers, one file each.
- `crates/hipfire-daemon/src/transport.rs, stream.rs, queue.rs, state.rs`: stdio transport, token streaming, request queue, daemon state.
- `crates/hipfire-daemon/src/moe_trace.rs`: MoE router trace writer (see moe_trace setting).
- `crates/hipfire-daemon/src/generate_batch_prefill_tests.rs`: ~2.2k lines of prefill tests living in the src tree.

**Usage and entry points**

Binary hipfire-daemon (src/bin/hipfire-daemon.rs). JSON request example in lib.rs: {"type":"load","model":"path.hfq","params":{...}}. Spawned by hipfire-daemon-adapter; also by hipfire CLI for chat on qwen35/lfm2.

**Depends on:** `hipfire-runtime`, `hipfire-kld`, `hipfire-steer`, `hipfire-lora-hfq`, `hipfire-hneurons`, `hipfire-arch-qwen35`, `hipfire-serving-core`, `hipfire-daemon-protocol`

**Used by:** `hipfire-daemon-adapter (spawns it as a child process)`, `hipfire-server indirectly via the adapter`

**Design intent**

Process isolation for GPU state: one daemon per machine via flock on a pidfile, one owner of the GPU, and a stable JSONL contract (protocol crate). Matches the project rule of a single flock lock primitive, but the pidfile and /tmp leases described in lib.rs need checking against the one-lock rule in AGENTS.md.

**Possible duplication**

- Request dispatch and load/generate paths; also in crates/hipfire-daemon/src/handlers/generate.rs vs crates/hipfire-serving-core/src/generate.rs (daemon was meant to become a thin shell over serving-core)
- Request/response types; also in crates/hipfire-daemon-protocol/src/lib.rs (DaemonRequest defined there; handlers reference it)

**Legacy or possibly dead**

- Pidfile at ~/.hipfire/daemon.pid plus /tmp leases may conflict with the single-flock-lock rule (verify); flag for review, not confirmed.

**Documentation gaps**

- Handler-to-request-type map not written down.
- Lock and lease behaviour is described only in lib.rs comments.

## crates/hipfire-daemon-adapter

*confidence: medium*

Async Rust client that spawns the daemon as a child process, sends JSONL requests and streams responses back. It is the only in-tree caller that owns the daemon child lifecycle.

**Key modules**

- `crates/hipfire-daemon-adapter/src/lib.rs`: ~2.8k lines: process spawn, stdio framing, stderr drain (raw-bytes, so non-UTF-8 cannot deadlock the child), load-progress tuple, lock status re-export.

**Usage and entry points**

Library. Public types include load progress as (current, total, phase) and lock-status re-exports from hipfire-lock.

**Depends on:** `hipfire-build-info`, `hipfire-daemon-protocol`, `hipfire-env`, `hipfire-generate`, `hipfire-lock`, `hipfire-model`

**Used by:** `hipfire-server`, `hipfire-cli (inferred)`

**Design intent**

Keeps async process handling out of the server and eval code. The stderr drain comment shows a deliberate reason: an unread 64 KB pipe would block the daemon.

**Possible duplication**

- Daemon child-process spawn and JSONL framing; also in crates/hipfire-eval (in-process; not clear if it reuses this adapter, inferred)

**Documentation gaps**

- No documented restart or crash-recovery policy in the crate doc.

## crates/hipfire-daemon-protocol

*confidence: high*

Protocol contracts only: the DaemonRequest and response enums and their sub-structs for the JSONL protocol between the daemon and its clients. Shared by daemon and adapter so the wire types stay in one place.

**Key modules**

- `crates/hipfire-daemon-protocol/src/lib.rs`: ~1.1k lines: DaemonRequest enum (Load, Unload, Reset, Calibrate, Collect, KLD eval, and more), response types, doc comments per variant.

**Usage and entry points**

Library. Serialized as JSON with a "type" tag, e.g. {"type":"calibrate",...} in the doc comments.

**Depends on:** `hipfire-generate`, `hipfire-kld`, `hipfire-model`, `hipfire-prompt`

**Used by:** `hipfire-daemon`, `hipfire-daemon-adapter`

**Design intent**

Data plane stays inside the daemon: requests carry paths and only the resulting artifact path crosses the boundary (see Calibrate doc comment), matching the AGENTS.md rule that the forward-pass engine lives in hipfire-runtime.

**Documentation gaps**

- No versioning or compatibility policy for the JSONL schema.

## crates/hipfire-scheduler

*confidence: medium*

Pure policy crate for priority scheduling and session batching shared by control planes: resource budgets, model residency planning (which workers stay resident), realtime admission costs, workload owners and leases, and a continuous work scheduler. It has no HTTP or GPU code.

**Key modules**

- `crates/hipfire-scheduler/src/lib.rs`: ~3.7k lines in one file: ResourceBudget, plan_model_residency, admit_realtime, WorkloadSpec/Lease types, ContinuousWorkScheduler, SchedulerPriorityPolicy; default lease reclaim timeout of 10 minutes with rationale in doc comment.

**Usage and entry points**

Library. Used by hipfire-server (via its scheduler module) and depends on hipfire-model, hipfire-state, hipfire-auth, hipfire-arch-specs.

**Depends on:** `hipfire-model`, `hipfire-state`, `hipfire-auth`, `hipfire-arch-specs`

**Used by:** `hipfire-server`

**Design intent**

Policy separated from mechanism: the crate computes plans and admissions, callers apply them. Deliberately long lease timeouts because reaping a live lease is worse than a wedge.

**Possible duplication**

- Scheduling concepts (priority, residency, batch admission); also in crates/hipfire-server/src/scheduler.rs and crates/hipfire-server/src/batch_runner.rs (ScheduledJob, PendingRequest) — overlap not fully traced

**Documentation gaps**

- Single 3.7k-line file with no module split; sections are not indexed.
- No doc tying policy knobs to hipfire-config keys.

## crates/hipfire-auth

*confidence: medium*

Durable API identities, credentials, per-key usage and Responses ownership, stored in redb with immutable credential snapshots published to the request hot path. It deliberately has no dependency on the HTTP server or the runtime.

**Key modules**

- `crates/hipfire-auth/src/store.rs`: ~1k lines: redb-backed store, blocking transactions.
- `crates/hipfire-auth/src/rate_limit.rs`: ~0.9k lines: per-principal rate limiting.
- `crates/hipfire-auth/src/usage.rs, types.rs, crypto.rs, cache.rs`: Usage counters, shared types, secret hashing, snapshot cache.

**Usage and entry points**

Library. Used by hipfire-server (auth.rs, api_auth.rs, routes/responses.rs) and hipfire-scheduler. Config and storage paths come from the server.

**Used by:** `hipfire-server`, `hipfire-scheduler`

**Design intent**

Doc comment: blocking DB work is isolated here and callers read immutable snapshots, keeping the request path non-blocking. docs/API_ACCESS.md covers the /v1 vs admin split.

**Possible duplication**

- API key and secret handling; also in crates/hipfire-auth/src/crypto.rs vs hipfire-config::verify_admin_secret used in crates/hipfire-server/src/auth.rs (two hashing or comparison paths, not compared line by line)

**Documentation gaps**

- Storage schema and migration story not documented in-crate.

## crates/hipfire-admin-types

*confidence: high*

Shared serde types for the admin console, used by both the server (native) and the wasm admin UI. This keeps the wire format in one place.

**Key modules**

- `crates/hipfire-admin-types/src/lib.rs`: ~550 lines: access users, tokens, scopes, usage rows, rate policies, audit events, GPU and memory telemetry (MemPool, GpuMetrics, ClientUsage), CursorPage.

**Usage and entry points**

Library types used by hipfire-server routes/admin and hipfire-admin-ui.

**Used by:** `hipfire-server`, `hipfire-admin-ui`

**Design intent**

Single source of truth for admin DTOs across the native/wasm boundary.

**Possible duplication**

- Usage display rows; also in crates/hipfire-admin-ui/src/usage.rs renders AccessUsageRow and rate tables from these types (consumption, not redefinition)

## crates/hipfire-admin-ui

*confidence: medium*

Leptos (WASM) admin console built standalone with trunk and embedded into the server as prebuilt dist assets. Shows access/usage, logs and stats.

**Key modules**

- `crates/hipfire-admin-ui/src/main.rs`: ~630 lines: app shell and routing.
- `crates/hipfire-admin-ui/src/access.rs`: ~460 lines: access user and token management panels.
- `crates/hipfire-admin-ui/src/usage.rs`: Usage chart and tables (UsagePanel).

**Usage and entry points**

Served at /admin/ui by hipfire-server (embedded dist). Build: trunk (Trunk.toml). Has tests/ with playwright.config.js and package.json.

**Depends on:** `hipfire-admin-types`, `hipfire-web-ui`

**Used by:** `hipfire-server (embeds dist via admin_ui.rs)`

**Design intent**

Thin view over admin-types; networking delegated to hipfire-web-ui.

**Possible duplication**

- Client-side fetch helpers; also in crates/hipfire-web-ui/src/lib.rs (get_json, post_json, sse_post) — intentional sharing per the crate doc, but check for leftover local copies

**Legacy or possibly dead**

- Committed dist/ and a target/ dir sit in the crate tree; check whether they are tracked.

**Documentation gaps**

- README.md exists but was not read; build steps for dist regeneration not verified.

## crates/hipfire-chat-ui

*confidence: medium*

Leptos (WASM) browser chat console, built with trunk and embedded at /chat by hipfire-server.

**Key modules**

- `crates/hipfire-chat-ui/src/main.rs`: ~1.1k lines: the whole chat app in one file (conversation state, streaming render, model selection).

**Usage and entry points**

Served at /chat and /chat/{*path} through routes/chat_ui.rs. Built via trunk (Trunk.toml, dist/).

**Depends on:** `hipfire-web-ui`

**Used by:** `hipfire-server (embeds dist)`

**Design intent**

Standalone browser client against the /v1 API; uses hipfire-web-ui for fetch and SSE.

**Possible duplication**

- Chat streaming logic; also in crates/hipfire-web-ui/src/lib.rs sse_post helper and crates/hipfire-server/src/routes/chat.rs (server side SSE)

**Legacy or possibly dead**

- Committed dist/ and target/ present; verify tracking.

**Documentation gaps**

- Single 1.1k-line file with no module split.

## crates/hipfire-web-ui

*confidence: high*

Shared wasm browser helpers for the Leptos UIs: JSON fetch (typed and untyped), POST, and cancellable SSE streaming. It exists so chat and admin do not each carry their own networking code.

**Key modules**

- `crates/hipfire-web-ui/src/lib.rs`: ~280 lines: get_json_typed, post_json_typed, get_json, post_json, sse_post with cancellation.

**Usage and entry points**

Library used by hipfire-admin-ui and hipfire-chat-ui.

**Used by:** `hipfire-admin-ui`, `hipfire-chat-ui`

**Design intent**

Factor out shared browser plumbing, per the crate doc comment.

**Possible duplication**

- Typed and untyped JSON fetch pairs; also in get_json_typed vs get_json, post_json_typed vs post_json in the same file (two API shapes for the same operation)

## crates/hipfire-operator

*confidence: medium*

Shared operator API data models and filesystem readers for UI clients: job summaries and cancellation from the jobs directory, and training run summaries. It reads state from disk rather than through the server.

**Key modules**

- `crates/hipfire-operator/src/jobs.rs`: ~300 lines: jobs_dir, job_status, list_jobs, job_log_tail, cancel_job (CancelOutcome).
- `crates/hipfire-operator/src/training.rs`: ~600 lines: TrainingRunSummary and status/phase labels.

**Usage and entry points**

Library. Dependents include hipfire-server and the CLI or TUI (inferred from the Cargo.toml grep).

**Used by:** `hipfire-server`, `hipfire-tui/hipfire-monitor (inferred)`

**Design intent**

Filesystem-as-API for operator views; separates model reading from HTTP. Lib has only 9 lines of module declarations.

**Possible duplication**

- Job state and listing; also in crates/hipfire-server/src/routes/jobs.rs and crates/hipfire-server/src/deferred_jobs.rs (server-side job tracking; overlap not compared)

**Documentation gaps**

- Job directory layout not documented in-crate.

## crates/hipfire-priv-helper

*confidence: low*

A narrow privileged helper binary for hipfire doctor system remediation. It is meant to do only a small set of root actions, so it stays separate from the unprivileged CLI.

**Key modules**

- `crates/hipfire-priv-helper/src/main.rs`: ~210 lines: single main with the remediation actions.

**Usage and entry points**

Binary hipfire-priv-helper, invoked by hipfire doctor (inferred from crate description).

**Used by:** `hipfire-cli (inferred)`

**Design intent**

Least-privilege split: root actions isolated in a tiny audited binary.

**Documentation gaps**

- No module doc comment; allowed action list not documented. Read main.rs for the list before relying on it.

## Cross-cutting notes

- Batch and scheduling logic appears in three places: crates/hipfire-server/src/batch_runner.rs, crates/hipfire-serving-core/src/batch_executor.rs and backend_batch.rs, and the policy in crates/hipfire-scheduler/src/lib.rs. The overlap has not been traced line by line.
- Generation logic is duplicated across the migration seam: crates/hipfire-daemon/src/handlers/generate.rs vs crates/hipfire-serving-core/src/generate.rs. The daemon is supposed to become a thin shell over serving-core.
- Single-instance and lock mechanics: hipfire-daemon's lib.rs describes a flock on ~/.hipfire/daemon.pid plus /tmp per-resource leases. AGENTS.md says there should be one flock primitive (hipfire-lock) and no pidfile liveness locks. This needs a check against the code.
- Auth and secret checks are split between crates/hipfire-auth (credentials, crypto.rs, rate limits) and crates/hipfire-server/src/auth.rs and api_auth.rs (verify_admin_secret from hipfire-config). Confirm which one owns hashing and comparison.
- Job tracking exists in several places: hipfire-operator/src/jobs.rs (disk readers), hipfire-server/src/routes/jobs.rs and deferred_jobs.rs (server-side). Their state formats may diverge.
- Client networking is shared correctly through hipfire-web-ui, but its typed and untyped fetch pairs (get_json vs get_json_typed) are two APIs for one operation.
- Dist and target directories sit inside the admin-ui and chat-ui crate trees. Tracking status was not checked; flagged for repo hygiene.
- Documentation gaps across the group: no in-crate route table, no protocol versioning policy, and no migration status for serving-core. Intent is best found in docs/plans/2026-06-20-serving-core-eval-lock-extraction.md, docs/API_ACCESS.md and docs/HEATGUARD.md.
