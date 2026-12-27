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

*verified against the code, ~32.8k lines*

The HTTP front door: an axum library crate exposing OpenAI-style `/v1` routes (models, files, batches, chat/completions, embeddings, rerank, responses, videos), an SD-compatible `/sdapi/v1` surface (txt2img, img2img, progress, options and the other A1111 endpoints), the `/chat` and `/admin/ui` browser UIs, and an admin-gated block (`/admin/*`, `/steer/*`, `/train/*`). It also owns config diagnostics, API-key auth, access/usage accounting, the heatguard client and the in-process batch and job runners. It reaches the GPU only through `hipfire_daemon_adapter::DaemonEngine` (a child daemon over JSONL); `hipfire-runtime` is a dependency (default features off) but is used only for `multi_gpu::resolve_primary_device` in `state.rs` and in tests.

**Key modules**

- `crates/hipfire-server/src/lib.rs`: `build_router` (route table at about L60-330), `cors_layer`, and the entry points `serve(HipfireConfig)` and `serve_loaded(LoadedConfig)`. `serve_loaded` validates API-auth config, spawns the daemon, the deferred-job runner, the batch runner (when `server_prefill_batch_enabled`, i.e. `HIPFIRE_SERVER_PREFILL_BATCH` is not 0) and heatguard, then binds.
- `crates/hipfire-server/src/routes/sdapi.rs`: Largest file (~9k lines): SD-style txt2img/img2img handlers and image job plumbing.
- `crates/hipfire-server/src/routes/chat.rs`: ~5.4k lines: `/v1/chat/completions` (also mounted at `/admin/chat/completions` for the console), streaming, legacy per-request path under the engine lock.
- `crates/hipfire-server/src/batch_runner.rs`: ~4.1k lines: server-side continuous-batching orchestrator. It owns the engine and drives reserve, batch prefill, decode-step loop and release over `DaemonEngine`; also request registry, preemption, `batch_eligible` (arch capability via `ArchRegistry`).
- `crates/hipfire-server/src/routes/responses.rs`: `/v1/responses` handler; stores and reads response context through `hipfire_auth::AccessStore`.
- `crates/hipfire-server/src/routes/admin.rs`: `/admin` shell, logs, stats, config schema/resolved/editor, diagnostics, runtime reset and unload-worker.
- `crates/hipfire-server/src/routes/jobs.rs`, `routes/training.rs`: `/admin/jobs*` and `/admin/training/runs*`, served from `hipfire-operator` readers.
- `crates/hipfire-server/src/deferred_jobs.rs`: on-disk job queue runner (queued/running/done/failed/logs dirs); runs chat, responses and sdapi requests as background jobs and `hipfire download` subprocesses.
- `crates/hipfire-server/src/api_auth.rs`: API-token middleware for `/v1/*` and `/sdapi/*` (policy Off/Optional/Required from `api_auth_mode` and bind host), with rate-limit reservation via hipfire-auth.
- `crates/hipfire-server/src/auth.rs`: admin gate for `/admin/*`: local bearer secret (`~/.hipfire/admin.secret`, checked with `hipfire_config::verify_admin_secret`) or an argon2id-password browser session cookie (`/admin/login`, `/admin/logout`), plus same-origin check for mutations.
- `crates/hipfire-server/src/heatguard.rs`: client of the host heatguard daemon; under host memory pressure it releases sessions or unloads the worker through daemon ops (see `docs/HEATGUARD.md`).
- `crates/hipfire-server/src/scheduler.rs`: 95-line adapter that builds a `hipfire_scheduler::PriorityPrefillScheduler` with the engine's accelerator inventory.
- `crates/hipfire-server/src/state.rs, accounting.rs, access_admin.rs`: shared `AppState`, per-request usage accounting (`RequestAccounting`), `/admin/access/*` endpoints (users, tokens, usage, rate-limits, audit).
- `crates/hipfire-server/src/admin_ui.rs`, `routes/chat_ui.rs`: rust-embed serving of the UI dist dirs, behind the `admin-ui-embed` and `chat-ui-embed` features (off by default; otherwise a placeholder response).
- `crates/hipfire-server/src/telemetry.rs`, `bind.rs`, `model/discovery.rs`: GPU telemetry re-export from `hipfire-sysinfo`, authoritative bind info for `/health`, model discovery.

**Usage and entry points**

Library only (no binary). `hipfire serve` in `crates/hipfire-cli/src/commands/serve.rs` calls `hipfire_server::serve_loaded`. Public routes: `/v1/models`, `/v1/files*`, `/v1/batches*`, `/v1/chat/completions`, `/v1/embeddings`, `/v1/rerank`, `/v1/responses`, `/v1/videos*`, `/sdapi/v1/*`, `/chat`, `/health`, `/load-progress`, `/bench/compare`. Admin-gated: `/admin/*`, `/steer/{capture,apply,clear}`, `/train/{drafter,lora}` (the steer and train routes require the batch runner). Config keys come from hipfire-config (`host`, `port`, `cors_allowed_origins`, `api_auth_mode`, `heatguard`).

**Depends on:** `hipfire-config`, `hipfire-auth`, `hipfire-scheduler`, `hipfire-daemon-adapter`, `hipfire-admin-types`, `hipfire-operator`, `hipfire-sysinfo`, `hipfire-lock`, `hipfire-state`, `hipfire-model`, `hipfire-generate`, `hipfire-prompt`, `hipfire-diffusion`, `hipfire-media`, `hipfire-arch-api`, `hipfire-archs`, `hipfire-arch-specs`, `hipfire-runtime` (no default features). It does not depend on `hipfire-serving-core` or `hipfire-daemon-protocol` directly.

**Used by:** `hipfire-cli` (the only Cargo dependent).

**Design intent**

Owns HTTP, auth, accounting and admission; delegates GPU work to the daemon over JSONL via hipfire-daemon-adapter. Auth is split in two on purpose (see `api_auth.rs` module doc): API tokens authorize `/v1` and `/sdapi` only, and admin credentials (cookie or local secret) authorize `/admin`, `/steer` and `/train` only; neither crosses over. There is no `/operator` route prefix; that wording in older comments does not match the route table.

**Possible duplication**

- Batch logic: `crates/hipfire-server/src/batch_runner.rs` vs `crates/hipfire-serving-core/src/batch_executor.rs` and `backend_batch.rs` (checked): not duplicates. The server side is the HTTP-facing orchestrator over `DaemonEngine`; serving-core holds the daemon-side execution seam (`BatchExecutor`) it drives. They sit on opposite sides of the JSONL boundary.
- `crates/hipfire-server/src/scheduler.rs` vs `crates/hipfire-scheduler/src/lib.rs` (checked): not duplication; the server file is a thin wrapper over scheduler types, and `batch_runner.rs` uses scheduler's `WorkloadSpec`.
- `crates/hipfire-server/src/auth.rs` and `api_auth.rs` vs `crates/hipfire-auth/src/crypto.rs` (checked): different mechanisms. hipfire-auth hashes per-user API tokens (HMAC-SHA256 with a pepper); the server's admin secret is a constant-time compare and the admin password is argon2id, both from hipfire-config.

**Legacy or possibly dead**

- The `/operator/*` prefix does not exist; routes are `/admin/*` (checked against `build_router`). `hipfire-operator`'s crate doc still says "HTTP operator routes".

**Documentation gaps**

- No crate-level README; the lib.rs doc comments are mostly config-diagnostic helpers, not a module map.
- Route-to-handler table is not documented in one place (only in `build_router`).
- sdapi.rs size makes it hard to see its ownership boundary.

## crates/hipfire-serving-core

*verified against the code, ~31.7k lines*

Shared model-serving orchestration (load, generate, session, memory and event plumbing) extracted from the daemon binary. The crate doc says modules move out of the daemon bottom-up, with no behaviour change per move, so the daemon and `hipfire-eval` can drive the same paths. In practice the only Cargo dependent is `hipfire-daemon`; `hipfire-eval` does not depend on this crate (it drives the daemon through `hipfire-daemon-adapter`) and only references `tiny_harness` in a doc comment and a build hint.

**Key modules**

- `crates/hipfire-serving-core/src/load.rs`: ~4.7k lines: model loading for the resident-model path.
- `crates/hipfire-serving-core/src/generate.rs`: ~5.4k lines: the qwen35/llama AR text path (prompt framing, prefill, per-token decode; the daemon's default decode).
- `crates/hipfire-serving-core/src/generate_arch.rs`: per-arch text generate paths for non-qwen35 families (DeepSeek V4, Qwen2, MiniMax, LFM2, Nemotron, ZAYA), plus `generate_registered_backend`. `generate_vl.rs` is the vision-language variant.
- `crates/hipfire-serving-core/src/session.rs`: ~3.3k lines: session state across requests.
- `crates/hipfire-serving-core/src/qwen35_prefill.rs, qwen35_decode.rs, qwen35_batch_spec.rs, lfm2_prefill.rs`: per-architecture prefill/decode/batch-spec paths (`lfm2_prefill` is behind feature `arch-lfm2moe`).
- `crates/hipfire-serving-core/src/batch_executor.rs`: the daemon-side `BatchExecutor` seam plus `batch_executor_for(arch_id)`; `backend_batch.rs` is the generic executor for registered backends; `embedding_batch.rs`, `embedding_runtime.rs`, `qwen3_embedding.rs`, `pooling.rs` serve embeddings.
- `crates/hipfire-serving-core/src/tiny_harness.rs, examples/tiny_quant_probe.rs, examples/qwen3_embedding_npu_smoke.rs`: tiny-fixture harness and two examples.
- `crates/hipfire-serving-core/src/model.rs, memory.rs, events.rs, evidence.rs, output_filter.rs, spec_metrics.rs, moe_quality.rs, request.rs, dummy.rs`: `LoadedModel`, memory accounting, event plumbing, evidence records, output filtering, spec-decode metrics, MoE quality, request types, dummy model.

**Usage and entry points**

Library only. The daemon calls it directly, for example `hipfire_serving_core::batch_executor::batch_executor_for` in `crates/hipfire-daemon/src/handlers/batch.rs`, `generate_arch::generate_registered_backend` in `handlers/generate.rs`, and `model::LoadedModel` in `moe_trace.rs`. Cargo features: default `arch-lfm2moe` and `deltanet` (forwarded to `hipfire-rdna`).

**Depends on:** `hipfire-config`, `hipfire-runtime`, `hipfire-archs`, `hipfire-evidence`, `hipfire-generate`, `hipfire-prompt`, `hipfire-model`, `hipfire-mixer`, `hipfire-state`, `hipfire-npu`, `hipfire-media`, `hipfire-vision-cache`, `hipfire-specdecode*`, many `hipfire-arch-*` crates, `hip-bridge`, `hipfire-rdna`, `hipfire-dispatch`, `hipfire-xdna`

**Used by:** `hipfire-daemon` (only Cargo dependent)

**Design intent**

Per `docs/plans/2026-06-20-serving-core-eval-lock-extraction.md` (workstream A), this is the seam that lets the daemon be a thin JSONL shell. The per-arch files (qwen35_*, lfm2_*) show that arch specifics still live in this layer, though `backend_batch.rs` and `generate_registered_backend` route registered backends through a generic interface.

**Possible duplication**

- Arch-specific generation: `crates/hipfire-serving-core/src/generate.rs` (qwen35/llama) vs `generate_arch.rs` (other families) (checked): split by family, not duplicates; the per-arch loops are similar by design.
- `crates/hipfire-serving-core/src/batch_executor.rs` vs `crates/hipfire-server/src/batch_runner.rs` (checked): opposite sides of the JSONL boundary, not duplicates.

**Legacy or possibly dead**

- No leftover copies of moved modules in `crates/hipfire-daemon/src` (checked: the daemon directory holds handlers, transport, queue and state only; it calls into serving-core in about 35 places). The `generate_batch_prefill_tests.rs` in the daemon are tests that stayed behind.

**Documentation gaps**

- Migration status per module (which moved from the daemon) is not recorded in the crate; stale comments in `generate_arch.rs` still say the shared dispatcher stays in `main.rs`.
- The examples have no docs.

## crates/hipfire-daemon

*verified against the code, ~12.9k lines*

The inference daemon: a long-lived process that reads JSON-lines requests on stdin and writes responses on stdout, owning the GPU-resident model. With `--listen [PATH]` it additionally serves a unix socket (default `~/.hipfire/daemon.sock`). Request types are the `DaemonRequest` variants in `hipfire-daemon-protocol`: Load, Unload, UnloadWorker, Reset, Ping, Generate, Embed, Rerank, GenerateBatchPrefill, GenerateBatchDecodeStep, PrefixHashPreflight, Reserve/ReleaseSessions and state ops, Calibrate, Collect, KldEval, Steer*, Lora*, TrainDrafter, TrainLora, HneuronIntervene, Cett*, Diag, Profile, BenchPrefill, status and inventory queries, Abort, ForceAnswer.

**Key modules**

- `crates/hipfire-daemon/src/lib.rs`: ~2.3k lines: `pub fn main()` (flag parsing incl. `--listen` and `--precompile`), `acquire_daemon_lock`, the request dispatch `match` over `DaemonRequest`, resource-lease acquisition before GPU init, VRAM reservation.
- `crates/hipfire-daemon/src/bin/hipfire-daemon.rs`: 13-line shim that calls `hipfire_daemon::main()`.
- `crates/hipfire-daemon/src/handlers/lifecycle.rs`: ~1.7k lines: load, unload, reset, model lifecycle.
- `crates/hipfire-daemon/src/handlers/generate.rs, batch.rs, sessions.rs`: generate/embed/rerank, batch-session and session-state handlers; these delegate into hipfire-serving-core.
- `crates/hipfire-daemon/src/handlers/calibrate.rs, train.rs, hneurons.rs, steer.rs, lora.rs, diag.rs, status.rs`: specialised handlers, one file each.
- `crates/hipfire-daemon/src/transport.rs, stream.rs, queue.rs, state.rs`: stdio and socket transport, token streaming, priority request queue (uses `hipfire_scheduler::scheduler_priority_class`), daemon state.
- `crates/hipfire-daemon/src/moe_trace.rs`: MoE router trace writer.
- `crates/hipfire-daemon/src/generate_batch_prefill_tests.rs`: ~2.2k lines of prefill tests in the src tree.

**Usage and entry points**

Two ways to run it: the `hipfire-daemon` binary, or in-process via `hipfire daemon [--listen [PATH]] [--precompile]` (`crates/hipfire-cli/src/commands/daemon.rs`, `run_worker` runs `hipfire_daemon::main` on a 16 MiB-stack thread; `hipfire-cli` depends on this crate). Example request from lib.rs: `{"type":"load","model":"path.hfq","params":{...}}`. `hipfire-daemon-adapter` spawns it as a child (`DaemonEngine::spawn`, or `spawn_listening` which adds `--listen`).

**Depends on:** `hipfire-runtime`, `hipfire-kld`, `hipfire-steer`, `hipfire-lora-hfq`, `hipfire-hneurons`, `hipfire-train`, `hipfire-scheduler`, `hipfire-lock`, `hipfire-npu`, `hipfire-arch-*` crates, `hipfire-serving-core`, `hipfire-daemon-protocol`, `hipfire-daemon-adapter`

**Used by:** `hipfire-cli` (Cargo dependent; in-process `hipfire daemon`). Other crates spawn the binary through hipfire-daemon-adapter rather than linking it.

**Design intent**

Process isolation for GPU state: one daemon per machine, one owner of the GPU, and a stable JSONL contract (protocol crate). It uses the single lock primitive: `acquire_daemon_lock` takes a `hipfire_lock::FlockGuard` flock on `~/.hipfire/daemon.pid` (the file holds only the holder PID for messages; the flock is the lock), and `hipfire_daemon_adapter::acquire_resource_lease_or_exit` takes per-resource flock leases under `hipfire_lock::resource_lock_root()` (`~/.hipfire/locks` by default, `HIPFIRE_RESOURCE_LOCK_DIR` to override, `HIPFIRE_RESOURCE_LOCK=0` disables). This matches the AGENTS.md rule.

**Possible duplication**

- `crates/hipfire-daemon/src/handlers/generate.rs` vs `crates/hipfire-serving-core/src/generate.rs` (checked): not duplicated; the daemon handler is glue that calls `generate_arch::generate_registered_backend` and other serving-core functions, and the generation loops live in serving-core.
- Request/response types in `crates/hipfire-daemon-protocol/src/lib.rs` (checked): the daemon only matches on `DaemonRequest`; no second definition.

**Legacy or possibly dead**

- The lib.rs module comment still says leases live "in /tmp"; the code uses `~/.hipfire/locks` (`/tmp` is only the fallback when `HOME` is unset). The comment is stale, the behaviour is fine. The pidfile is not a liveness-by-pid lock: the kernel flock is.
- Windows has no flock guarantee for `daemon.pid` (documented in `acquire_daemon_lock`).

**Documentation gaps**

- Handler-to-request-type map exists only as the dispatch `match` in lib.rs.
- Lock and lease behaviour is described only in lib.rs comments.

## crates/hipfire-daemon-adapter

*verified against the code, ~2.8k lines*

Async Rust client that spawns the daemon as a child process (or hands out a lease for it), sends JSONL requests and streams responses back. Its `DaemonEngine` is the common client for `hipfire-server`, `hipfire-eval`, `hipfire-cli`, `hipfire-coexistence`, `hipfire-coherence` and `hipfire-steer-harness`.

**Key modules**

- `crates/hipfire-daemon-adapter/src/lib.rs`: single file. `DaemonEngine` with `spawn(bin)` (private daemon owned by the caller) and `spawn_listening(bin)` (adds `--listen`; used by the server), typed wrappers per request (`load`, `unload`, `generate_*`, `generate_batch_prefill`, `generate_batch_decode_step`, `embed`, `collect`, `kld_eval`, steer, lora, train), `abort` and `abort_and_drain`, `with_serving_deadlines`, `model_load_progress() -> (current, total, phase)`, stderr drain (raw bytes, so non-UTF-8 cannot deadlock the child), `find_daemon_bin`, `default_socket_path`, and the resource-lease helpers (`acquire_resource_lease_or_exit`, `resource_lock_requests`, `resource_lock_report`). Re-exports `LockState` from hipfire-lock and the protocol types.

**Usage and entry points**

Library. Server and eval call `DaemonEngine::spawn`/`spawn_listening`; the daemon itself imports `acquire_resource_lease_or_exit`, `fatal_startup_error` and `default_socket_path` from here.

**Depends on:** `hipfire-build-info`, `hipfire-daemon-protocol`, `hipfire-env`, `hipfire-generate`, `hipfire-lock`, `hipfire-model`

**Used by:** `hipfire-server`, `hipfire-eval`, `hipfire-cli`, `hipfire-coexistence`, `hipfire-coherence`, `hipfire-steer-harness`, `hipfire-daemon`

**Design intent**

Keeps async process handling out of the server and eval code. The stderr drain exists because an unread 64 KB pipe would block the daemon. Crash handling: with serving deadlines (`HIPFIRE_DAEMON_STEP_DEADLINE_S`, default 60; `HIPFIRE_DAEMON_REPLY_DEADLINE_S`, default 1800) a silent worker is killed as wedged and respawned on the next request by the server's dead-worker path; wedge counts are exposed to `/health` via `last_wedge_ms` and `wedge_kills`. A `spawn` while another daemon holds the `daemon.pid` flock fails outright.

**Possible duplication**

- Daemon child spawn and JSONL framing in `crates/hipfire-eval` (checked): eval does not carry its own copy; `crates/hipfire-eval/src/executor_daemon.rs` calls `hipfire_daemon_adapter::DaemonEngine::spawn`.

**Documentation gaps**

- The restart policy lives in doc comments on `with_serving_deadlines`, not in a crate-level doc.
- The crate mixes the engine client with resource-lock helpers the daemon uses; there is no module split.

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

*verified against the code, ~3.7k lines*

Pure policy crate for priority scheduling and session batching shared by control planes: resource budgets, model residency planning, realtime admission costs, workload owners and leases, a continuous work scheduler, and a priority prefill scheduler. No HTTP or GPU code.

**Key modules**

- `crates/hipfire-scheduler/src/lib.rs`: ~3.7k lines in one file. Priorities `SCHED_PRIORITY_REALTIME` (0), `_DEFAULT` (64), `_OPPORTUNISTIC` (255); `ResourceBudget`, `plan_model_residency`, `admit_realtime`, `WorkloadClass`, `WorkloadSpec`, `WorkloadBatchLease`, `ContinuousWorkScheduler`, `SchedulerPriorityPolicy`, `SchedulerPolicyEnv`, `PriorityPrefillScheduler`, `create_request_session_draft`, `server_prefill_batch_enabled` and the `/health` JSON helpers; `DEFAULT_LEASE_TIMEOUT_MS` is 600000 (10 minutes) with rationale in the doc comment.

**Usage and entry points**

Library. `hipfire-server` uses it in `scheduler.rs`, `batch_runner.rs`, `heatguard.rs`, `access_admin.rs` and `lib.rs`; `hipfire-daemon` uses `scheduler_priority_class` in `queue.rs`.

**Depends on:** `hipfire-model`, `hipfire-state`, `hipfire-auth` (for the `WorkloadClass` to billing-class mapping), dev-only `hipfire-arch-specs`

**Used by:** `hipfire-server`, `hipfire-daemon`

**Design intent**

Policy separated from mechanism: the crate computes plans and admissions, callers apply them. Lease timeouts are deliberately long because reaping a live lease is worse than a wedge.

**Possible duplication**

- Scheduling concepts in `crates/hipfire-server/src/scheduler.rs` and `batch_runner.rs` (checked): `scheduler.rs` is a 95-line wrapper that builds a `PriorityPrefillScheduler`; `batch_runner.rs` constructs scheduler's `WorkloadSpec`/`WorkloadClass` rather than redefining them. Its own `ScheduledJob` and `PendingRequest` are request-registry types, not policy.

**Documentation gaps**

- Single 3.7k-line file with no module split; sections are not indexed.
- No doc tying policy knobs to hipfire-config keys; knobs come in through `SchedulerPolicyEnv` (env pairs).

## crates/hipfire-auth

*verified against the code, ~2.7k lines*

Durable API identities, credentials, per-key usage and Responses ownership, stored in redb with immutable credential snapshots published to the request hot path. It has no dependency on the HTTP server or the runtime.

**Key modules**

- `crates/hipfire-auth/src/store.rs`: ~1k lines: `AccessStore` (redb, blocking transactions), `StorePaths`, `AuthError`, `CURRENT_SCHEMA_VERSION`.
- `crates/hipfire-auth/src/rate_limit.rs`: ~0.9k lines: `RatePolicy`, `RateLimiter`, `RateReservation`, `ReservationCost`, `WorkloadClass`.
- `crates/hipfire-auth/src/crypto.rs`: token format (`TOKEN_PREFIX` "hfr"), `Pepper` read-or-create, HMAC-SHA256 token hashing and `parse_token`.
- `crates/hipfire-auth/src/cache.rs, usage.rs, types.rs`: `CredentialSnapshot`/`CredentialError`, `UsageWriter`, shared types (`RequestPrincipal`, `Scope`, `ResponseContextRecord`).

**Usage and entry points**

Library. `hipfire-server` uses it in `api_auth.rs`, `access_admin.rs`, `accounting.rs`, `state.rs` and `routes/responses.rs`; `hipfire-scheduler` uses `WorkloadClass`; `hipfire-config` uses `RatePolicyOverride` for its `local_rate_policy` field.

**Depends on:** third-party only (redb, hmac-sha256, getrandom, serde, base64, uuid, thiserror); no hipfire crates

**Used by:** `hipfire-server`, `hipfire-scheduler`, `hipfire-config`

**Design intent**

Blocking DB work is isolated here and callers read immutable snapshots, keeping the request path non-blocking. `docs/API_ACCESS.md` covers the `/v1` vs admin split.

**Possible duplication**

- `crates/hipfire-auth/src/crypto.rs` vs `hipfire_config::verify_admin_secret` / `verify_admin_password` used in `crates/hipfire-server/src/auth.rs` (checked): not the same job. hipfire-auth hashes per-user API tokens with a pepper; admin auth is a constant-time compare of a local secret file plus an argon2id console password, both in hipfire-config. No shared hashing code is duplicated.

**Documentation gaps**

- Storage schema and migration story are not documented in-crate (only `CURRENT_SCHEMA_VERSION`).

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

*verified against the code, ~1.3k lines*

Leptos (WASM) admin console built standalone with trunk and embedded into the server as prebuilt dist assets. It has three tabs (Overview, Access, Usage) plus a link to the legacy `/admin` page; Overview shows GPU, NPU, host memory and client telemetry from `/admin/stats`. It does not render logs.

**Key modules**

- `crates/hipfire-admin-ui/src/main.rs`: ~630 lines: app shell, login panel, tab switching, Overview dashboard (device, host, NPU cards, sparklines).
- `crates/hipfire-admin-ui/src/access.rs`: ~460 lines: access user and token management against `/admin/access/*`.
- `crates/hipfire-admin-ui/src/usage.rs`: ~200 lines: usage and rate-limit tables (`/admin/access/usage`, `/admin/access/rate-limits`).

**Usage and entry points**

Served at `/admin/ui/` by hipfire-server (`admin_ui.rs`, rust-embed from `crates/hipfire-admin-ui/dist`, only when the server is built with feature `admin-ui-embed`). Build with `trunk build --release` (`Trunk.toml` sets `public_url = "/admin/ui/"`); `make ui` is the repo entry point. It is not a workspace member and has its own `[workspace]`. Browser tests: `tests/admin.spec.js` with `playwright.config.js` and `package.json` (`npm run test:browser`).

**Depends on:** `hipfire-admin-types`, `hipfire-web-ui`

**Used by:** `hipfire-server` (embeds dist; no Cargo dependency)

**Design intent**

Thin view over admin-types; networking delegated to hipfire-web-ui.

**Possible duplication**

- Client-side fetch helpers in `crates/hipfire-web-ui/src/lib.rs` (checked): the admin UI imports them from hipfire-web-ui; no local copy of the fetch helpers.

**Legacy or possibly dead**

- `dist/` and `target/` are gitignored (`crates/hipfire-admin-ui/.gitignore`), so they are build outputs, not tracked files. The legacy `/admin` page still hosts controls not yet moved (per the README).

**Documentation gaps**

- README.md covers the trunk build and playwright run but not how dist is embedded into the server (feature `admin-ui-embed`).

## crates/hipfire-chat-ui

*verified against the code, ~1.1k lines*

Leptos (WASM) browser chat console, built with trunk and embedded at `/chat` by hipfire-server. It calls `/v1/models`, `/v1/chat/completions` (SSE), `/health`, `/load-progress` and `/bench/compare`, and tracks Responses API state (`previous_response_id`).

**Key modules**

- `crates/hipfire-chat-ui/src/main.rs`: ~1.1k lines: the whole chat app in one file (conversation state, streaming render, model selection, markdown via pulldown-cmark).

**Usage and entry points**

Served at `/`, `/chat` and `/chat/{*path}` through `crates/hipfire-server/src/routes/chat_ui.rs`, only when the server is built with feature `chat-ui-embed` (otherwise a placeholder). Build via trunk (`Trunk.toml`, dist/); not a workspace member.

**Depends on:** `hipfire-web-ui` (it does not use `hipfire-admin-types`)

**Used by:** `hipfire-server` (embeds dist; no Cargo dependency)

**Design intent**

Standalone browser client against the `/v1` API; uses hipfire-web-ui (`get_json`, `post_json`, `sse_post`) for fetch and SSE.

**Possible duplication**

- Chat streaming: `crates/hipfire-web-ui/src/lib.rs` `sse_post` (client side) and `crates/hipfire-server/src/routes/chat.rs` (server side SSE) (checked): the two ends of one stream, not duplicates.

**Legacy or possibly dead**

- `dist/` is gitignored (`crates/hipfire-chat-ui/.gitignore`); it is a build output.

**Documentation gaps**

- Single 1.1k-line file with no module split.
- No README.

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

*verified against the code, ~0.9k lines*

Shared operator data models and filesystem readers: job summaries, logs and cancellation from the jobs directory, and training-run summaries and events. It reads state from disk rather than through the server and keeps to serde plus std.

**Key modules**

- `crates/hipfire-operator/src/jobs.rs`: ~300 lines: state dirs (`queued`, `running`, `done`, `failed`, `logs`), `JobSummary`, `jobs_dir`, `job_status`, `list_jobs`, `find_state`, `job_log_tail`, `cancel_job` (`CancelOutcome`).
- `crates/hipfire-operator/src/training.rs`: ~600 lines: `TrainingRunSummary`, `TrainingEvent*`, `list_training_runs`, `load_training_run_detail`, `read_training_run_events`; run layout `training/runs/<id>/{status.json,events.jsonl}`, stale after 15 minutes by default.
- `crates/hipfire-operator/src/lib.rs`: 9 lines of module declarations.

**Usage and entry points**

Library. `hipfire-cli` (`commands/jobs.rs`), `hipfire-tui` (`hipfire/jobs.rs`) and `hipfire-server` (`routes/jobs.rs`, `routes/training.rs`, `deferred_jobs.rs`, `state.rs`) call it.

**Used by:** `hipfire-cli`, `hipfire-tui`, `hipfire-server`

**Design intent**

Filesystem-as-API: the CLI and TUI read the job queue directly, and the server serves the same reads over HTTP at `/admin/jobs*` and `/admin/training/runs*` for the browser. The lib doc says "HTTP operator routes", but the routes are under `/admin`.

**Possible duplication**

- Job state and listing in `crates/hipfire-server/src/routes/jobs.rs` and `deferred_jobs.rs` (checked): `routes/jobs.rs` calls the operator readers and adds nothing of its own; `deferred_jobs.rs` is the writer and runner of the same on-disk queue (it uses the operator state-dir layout names via its own `QUEUED_DIR`/`RUNNING_DIR`/... constants, which duplicate the operator constants and could drift).

**Documentation gaps**

- Job directory layout is only in the constants of `jobs.rs` and `deferred_jobs.rs`.

## crates/hipfire-priv-helper

*verified against the code, ~210 lines*

A narrow privileged helper binary for `hipfire doctor --fix`. It runs one fixed action per invocation and prints a JSON `HelperResponse` (`ok`, `action`, `message`, `details`); exit code 1 on failure.

**Key modules**

- `crates/hipfire-priv-helper/src/main.rs`: single file with the actions.

**Usage and entry points**

Binary `hipfire-priv-helper` with subcommands `probe`, `load-module amd_uncore` (module allowlist is only `amd_uncore`), `mount-resctrl` (mounts `/sys/fs/resctrl`), `set-perf-event-paranoid <-1..4>`, and `--help`. `crates/hipfire-cli/src/commands/doctor.rs` finds it (`find_priv_helper`, next to the hipfire executable or on PATH) and elevates with `pkexec`, else prints a sudo command. Built by `make priv-helper` and installed non-SUID by `install.sh`. No Cargo dependents.

**Used by:** `hipfire-cli` (invokes it as a subprocess; no Cargo dependency)

**Design intent**

Least-privilege split: the root actions are isolated in a tiny helper with a hard-coded allowlist, instead of running the whole CLI as root.

**Documentation gaps**

- No module doc comment beyond the header line; the action list is in `help_response` and `run`.

## Cross-cutting notes

- Batch and scheduling logic appears in three places: crates/hipfire-server/src/batch_runner.rs, crates/hipfire-serving-core/src/batch_executor.rs and backend_batch.rs, and the policy in crates/hipfire-scheduler/src/lib.rs. Checked: the server side orchestrates over the daemon connection, serving-core holds the daemon-side execution seam, and the scheduler crate is shared policy, so these are three layers rather than copies.
- Generation logic is not duplicated across the migration seam (checked): crates/hipfire-daemon/src/handlers/generate.rs is glue that calls into crates/hipfire-serving-core.
- Single-instance and lock mechanics (checked): the daemon takes a `hipfire_lock::FlockGuard` on ~/.hipfire/daemon.pid and flock resource leases under `hipfire_lock::resource_lock_root()` (~/.hipfire/locks), consistent with AGENTS.md. Only the lib.rs comment saying /tmp is stale.
- Auth and secret checks are split between crates/hipfire-auth (credentials, crypto.rs, rate limits) and crates/hipfire-server/src/auth.rs and api_auth.rs (verify_admin_secret from hipfire-config). Checked: hipfire-auth owns API-token hashing (pepper plus HMAC-SHA256); hipfire-config owns the admin secret compare and argon2id console password.
- Job tracking exists in several places: hipfire-operator/src/jobs.rs (disk readers), hipfire-server/src/routes/jobs.rs and deferred_jobs.rs (server-side). The server's deferred_jobs.rs writes the queue and operator reads it; the dir-name constants are duplicated in both.
- Client networking is shared correctly through hipfire-web-ui, but its typed and untyped fetch pairs (get_json vs get_json_typed) are two APIs for one operation.
- Dist and target directories sit inside the admin-ui and chat-ui crate trees. Checked: both are gitignored build outputs, not tracked.
- Documentation gaps across the group: no in-crate route table, no protocol versioning policy, and no migration status for serving-core. Intent is best found in docs/plans/2026-06-20-serving-core-eval-lock-extraction.md, docs/API_ACCESS.md and docs/HEATGUARD.md.
