use std::collections::{hash_map::DefaultHasher, HashMap};
use std::convert::Infallible;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::{
    body::{Body, Bytes},
    extract::{Extension, State},
    http::{header, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Json, Response,
    },
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::model::discovery::find_model;
use crate::state::{LoadedModelState, SharedState};
use hipfire_config::HipfireConfig;
use hipfire_daemon_adapter::{
    find_daemon_bin_or_error, DaemonEngine, GenerateStreamControl, GenerateStreamEvent,
};
use hipfire_generate::{
    openai_chat_completion_done_chunk_json, GenerateTextRequest, GenerationSamplingPolicy,
};
use hipfire_model::{ModelLoadParams, ModelWorkerKey};
use hipfire_prompt::{Message as PromptMessage, Role, ToolCall as PromptToolCall};
use hipfire_scheduler::{
    create_request_session_draft, plan_model_residency, server_prefill_batch_enabled,
    CreateRequestSessionInput, ModelResidencyRequest, NextBatchInput, ResidencyMode,
    ResidentWorkerLedgerEntry, ResourceBudget, ResourceUsage, SchedulerPolicyEnv, WorkloadOwner,
};

#[derive(Debug, Default, Deserialize, Serialize)]
pub struct ChatRequest {
    /// The caller's `X-Request-Id`, set by the handler (never read from the body).
    #[serde(skip)]
    pub request_id: Option<String>,
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<usize>,
    pub repeat_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub max_tokens: Option<u32>,
    pub stop: Option<Value>,
    pub priority: Option<i64>,
    /// Run this request ALONE: prefilled and decoded with no other session in its
    /// batch. Batch composition changes the numbers -- a single session takes the
    /// serial prefill, several take the fused one -- and at a near-tie that changes
    /// a temperature-0 answer: the same request alone and beside three others gave
    /// two different answers. Set, the answer is the one a cold, idle server gives,
    /// however busy this one is; the cost is that nothing batches with it.
    #[serde(default)]
    pub deterministic: Option<bool>,
    pub tools: Option<Value>,
    pub system: Option<String>,
    pub reasoning_effort: Option<String>,
    pub reasoning: Option<Value>,
    pub stream_options: Option<StreamOptions>,
    pub chat_template_kwargs: Option<Value>,
    /// OpenAI-compat (vLLM) `ignore_eos`: generate exactly `max_tokens`, decoding
    /// EOS / end-of-turn tokens as text. Request `stop` sequences still apply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ignore_eos: Option<bool>,
    /// OpenAI `seed`: repeatable sampling. Under batching the logits can still
    /// differ at a near-tie; pair with `deterministic` for exact replay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct StreamOptions {
    pub include_usage: Option<bool>,
    /// hipfire extension: live `timings` while streaming -- prefill progress
    /// chunks (empty `choices`) before the first token, then the running
    /// decode rate on every content chunk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_timings: Option<bool>,
}

#[derive(Debug, Default, Deserialize, Serialize, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: Option<Value>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
}

pub async fn post_chat_completions(
    State(state): State<SharedState>,
    accounting: Option<Extension<crate::accounting::RequestAccounting>>,
    headers: axum::http::HeaderMap,
    Json(mut body): Json<ChatRequest>,
) -> Response {
    let request_id = request_id_or_new(caller_request_id(&headers).as_deref());
    body.request_id = Some(request_id.clone());
    let mut response = post_chat_completions_inner(state, accounting, body).await;
    if let Ok(v) = axum::http::HeaderValue::from_str(&request_id) {
        response.headers_mut().insert("x-request-id", v);
    }
    response
}

async fn post_chat_completions_inner(
    state: SharedState,
    accounting: Option<Extension<crate::accounting::RequestAccounting>>,
    body: ChatRequest,
) -> Response {
    let accounting = accounting.map(|Extension(accounting)| accounting);
    let owner = accounting
        .as_ref()
        .map(|accounting| scheduler_owner_from_principal(&accounting.principal()))
        .unwrap_or_default();
    maybe_dump_request(&body);
    if let Some((status, error)) = document_model_without_image(&state, &body).await {
        return (status, Json(error)).into_response();
    }
    if body.stream {
        if let Some(refused) =
            crate::heatguard::refuse_unloaded_model(&state, body.model.as_deref()).await
        {
            return refused;
        }
        stream_chat(state, body, owner, accounting)
            .await
            .into_response()
    } else {
        blocking_chat(state, body, owner, accounting).await
    }
}

fn maybe_dump_request(body: &ChatRequest) {
    if std::env::var("HIPFIRE_DUMP_REQUEST").ok().as_deref() != Some("1") {
        return;
    }
    let path = format!("/tmp/hipfire-request-{}.json", now_ms());
    match serde_json::to_string_pretty(body) {
        Ok(payload) => match std::fs::write(&path, payload) {
            Ok(()) => {
                let tool_count = match body.tools.as_ref() {
                    Some(Value::Array(items)) => items.len(),
                    Some(Value::Null) | None => 0,
                    Some(_) => 1,
                };
                tracing::error!(
                    path = %path,
                    messages = body.messages.len(),
                    tools = tool_count,
                    stream = body.stream,
                    "dumped request"
                );
            }
            Err(e) => tracing::error!(error = %e, path = %path, "request dump failed"),
        },
        Err(e) => tracing::error!(error = %e, "request dump serialization failed"),
    }
}

fn debug_chat_enabled() -> bool {
    std::env::var("HIPFIRE_DEBUG_CHAT").ok().as_deref() == Some("1")
}

fn maybe_log_debug_chat_request(req_id: &str, model: &str, stream: bool, body: &ChatRequest) {
    if !debug_chat_enabled() {
        return;
    }
    let request = serde_json::to_string_pretty(body)
        .unwrap_or_else(|e| format!("<failed to serialize request: {e}>"));
    tracing::info!(
        target: "hipfire_chat_debug",
        request_id = %req_id,
        model = %model,
        stream,
        request = %request,
        "chat request"
    );
}

fn maybe_log_debug_chat_reply(
    req_id: &str,
    model: &str,
    stream: bool,
    raw_content: &str,
    tool_calls: &[Value],
    done: &hipfire_generate::DoneEvent,
) {
    if !debug_chat_enabled() {
        return;
    }
    let tool_calls = serde_json::to_string_pretty(tool_calls)
        .unwrap_or_else(|e| format!("<failed to serialize tool calls: {e}>"));
    tracing::info!(
        target: "hipfire_chat_debug",
        request_id = %req_id,
        model = %model,
        stream,
        finish_reason = done.finish_reason.as_deref().unwrap_or("stop"),
        tokens = done.tokens,
        raw_content = %raw_content,
        tool_calls = %tool_calls,
        "chat reply"
    );
}

fn load_params_from_config(cfg: &HipfireConfig) -> ModelLoadParams {
    ModelLoadParams::from_hipfire_config(cfg)
}

#[derive(Debug, Clone, Copy)]
struct DaemonSpawnEnv {
    prompt_normalize: bool,
    dflash_ngram_block: bool,
}

impl DaemonSpawnEnv {
    fn from_resolved_config(cfg: &HipfireConfig, model_arg: &str) -> Self {
        Self {
            prompt_normalize: cfg.prompt_normalize,
            dflash_ngram_block: resolve_dflash_ngram_block(&cfg.dflash_no_repeat_ngram, model_arg),
        }
    }

    fn apply(self) {
        std::env::set_var(
            "HIPFIRE_NORMALIZE_PROMPT",
            if self.prompt_normalize { "1" } else { "0" },
        );
        if self.dflash_ngram_block {
            std::env::set_var("HIPFIRE_DFLASH_NO_REPEAT_NGRAM", "1");
        } else {
            std::env::remove_var("HIPFIRE_DFLASH_NO_REPEAT_NGRAM");
        }
    }
}

fn resolve_dflash_ngram_block(value: &Value, model_arg: &str) -> bool {
    if let Some(flag) = value.as_bool() {
        return flag;
    }
    if value.as_str() != Some("auto") {
        return false;
    }
    let model = model_arg.to_ascii_lowercase();
    [
        ":0.6b", "-0.6b", ":0.8b", "-0.8b", ":1b", "-1b", ":2b", "-2b", ":4b", "-4b",
    ]
    .iter()
    .any(|needle| model.contains(needle))
}

fn load_params_for_model_config(
    cfg: &HipfireConfig,
    model_arg: &str,
    model_path: Option<&Path>,
) -> ModelLoadParams {
    let resolved = cfg.resolve_for_model(model_arg);
    let mut params = load_params_from_config(&resolved);
    // `max_seq` is a HARD CAP on context, not a floor to be inflated.
    //
    // This used to do `params.max_seq = min_viable` — silently raising the
    // operator's context cap to `max_tokens + 1024`. With `max_tokens` unset it
    // resolves to ~131072, so `--max-seq 512` became 132096 and every session
    // allocated KV for a 132K context: measured at ~34 MiB per tensor, filling a
    // 42 GiB device on the FIRST request and capping concurrency at 2. The
    // operator's cap is exactly the knob for avoiding that, so it must win.
    //
    // A generation budget larger than the context is now the caller's problem to
    // resolve (clamp `max_tokens`, or raise `max_seq` deliberately) rather than
    // something silently paid for in KV.
    let min_viable = resolved.max_tokens.saturating_add(1024);
    if params.max_seq < min_viable {
        tracing::warn!(
            "max_tokens={} would need {min_viable} context but max_seq={} — \
             honouring max_seq. Requests generating past {} tokens will be truncated; \
             raise --max-seq if you need the longer budget.",
            resolved.max_tokens,
            params.max_seq,
            params.max_seq.saturating_sub(1024)
        );
    }
    maybe_attach_dflash_draft(&resolved, model_path, &mut params);
    maybe_attach_cask_sidecar(&resolved, model_path, &mut params);
    params
}

fn maybe_attach_dflash_draft(
    cfg: &HipfireConfig,
    _model_path: Option<&Path>,
    params: &mut ModelLoadParams,
) {
    // `dflash_draft` already decided this in `from_hipfire_config`, which is the
    // resolved, per-model answer. Only the env override is left, and it stays
    // last so an operator can still pin a drafter for one run.
    let (mode, _) = hipfire_config::dflash_draft_setting(&cfg.dflash_draft);
    if mode == "off" {
        return;
    }
    if let Ok(explicit) = std::env::var("HIPFIRE_DFLASH_DRAFT") {
        if !explicit.is_empty() {
            params.draft = Some(explicit);
        }
    }
}

fn maybe_attach_cask_sidecar(
    cfg: &HipfireConfig,
    model_path: Option<&Path>,
    params: &mut ModelLoadParams,
) {
    if std::env::var("HIPFIRE_CASK_OFF").ok().as_deref() == Some("1") {
        params.cask_sidecar = None;
        params.cask = None;
        params.cask_budget = None;
        params.cask_beta = None;
        params.cask_core_frac = None;
        params.cask_fold_m = None;
        return;
    }

    if let Some(sidecar) = cfg.cask_sidecar.as_deref().filter(|s| !s.is_empty()) {
        params.cask_sidecar = Some(sidecar.to_string());
        attach_cask_policy(cfg, params);
        return;
    }

    if !cfg.cask_auto_attach {
        return;
    }
    let _ = model_path;
    // Embedded and canonical sibling resolution happens in serving-core so
    // every caller shares explicit > embedded > sibling precedence. Forward
    // the policy here without turning an auto-discovered sibling into a fake
    // explicit override.
    attach_cask_policy(cfg, params);
}

fn attach_cask_policy(cfg: &HipfireConfig, params: &mut ModelLoadParams) {
    params.cask = Some(cfg.cask);
    params.cask_budget = Some(cfg.cask_budget);
    params.cask_beta = Some(cfg.cask_beta);
    params.cask_core_frac = Some(cfg.cask_core_frac);
    params.cask_fold_m = Some(cfg.cask_fold_m);
}

#[derive(Clone, Debug)]
pub(crate) struct LoadedModelContext {
    pub(crate) model_path: String,
    pub(crate) worker_key_id: Option<String>,
    pub(crate) cache_capable: bool,
    /// Arch tag reported by the daemon load (a registered model_type, e.g.
    /// `qwen3_5`). Used to resolve the ContinuousBatching capability for
    /// batch-eligibility routing.
    pub(crate) arch: Option<String>,
    /// The daemon's probe of the LOADED model: can it take the fused batch
    /// prefill? `None` from a daemon that does not report it.
    pub(crate) batch_prefill_capable: Option<bool>,
    /// The model's tokenizer has `<think>` (daemon `thinks`). `Some(false)`: no
    /// prompt opens a think block, so no reply starts as reasoning.
    pub(crate) thinks: Option<bool>,
    /// A DFlash drafter is loaded — the model can speculate on the legacy path, so the
    /// batch-vs-speculation choice applies to it.
    pub(crate) has_draft_model: bool,
}

const MAX_REQUEST_TOKENS: u32 = 131_072;
const MAX_LOAD_MAX_SEQ: u32 = 524_288;

pub(crate) struct BlockingChatResult {
    pub(crate) req_id: String,
    pub(crate) created: u64,
    pub(crate) model: String,
    pub(crate) text: String,
    /// `text` before its quoted markup was unmarked
    /// (`Tokenizer::decode_marked`): what a later pass that reads the text for
    /// chat structure -- the Responses think split -- must read.
    pub(crate) marked: String,
    pub(crate) done: hipfire_generate::DoneEvent,
    pub(crate) tool_calls: Vec<Value>,
    pub(crate) request_max_tokens: u32,
    /// The request rendered an OPEN think block (`open_think`), so the reply
    /// began as reasoning. See [`cut_off_in_think`].
    pub(crate) opened_think: bool,
    /// The reply's reasoning, for `message.reasoning_content` (see
    /// [`reasoning_of`]). Empty when there was none or it stays inline.
    pub(crate) reasoning: String,
}

impl BlockingChatResult {
    /// The OpenAI chat-completion body for this result.
    pub(crate) fn response_json(&self) -> Value {
        let mut body = openai_chat_completion_response_with_tool_calls_json(
            &self.req_id,
            self.created,
            &self.model,
            &self.text,
            &self.tool_calls,
            &self.done,
            self.request_max_tokens,
        );
        if !self.reasoning.is_empty() {
            body["choices"][0]["message"]["reasoning_content"] =
                Value::String(self.reasoning.clone());
        }
        body
    }
}

/// The reasoning a non-streamed reply carries in `reasoning_content`, the
/// counterpart of the streamed `reasoning_content` deltas. Empty under
/// `preserve_thinking`, where the reasoning stays inline in `content`. Read only
/// up to the first tool call: a call's arguments may quote `</think>`.
fn reasoning_of(raw: &str, preserve: bool, opened_think: bool, finish: Option<&str>) -> String {
    if preserve {
        return String::new();
    }
    let reasoning = if cut_off_in_think(raw, opened_think, finish) {
        raw.replace("<|im_end|>", "").trim().to_string()
    } else {
        let before_tools = raw.split("<tool_call>").next().unwrap_or_default();
        crate::routes::responses::split_thinking(before_tools, true).0
    };
    hipfire_model::tokenizer::unmark_literal(&reasoning).into_owned()
}

#[derive(Clone, Debug, Default)]
pub(crate) struct RequestGenerationControls {
    pub(crate) presence_penalty: Option<f64>,
    pub(crate) frequency_penalty: Option<f64>,
    pub(crate) reasoning_effort: Option<String>,
    pub(crate) thinking_mode: Option<String>,
    pub(crate) assistant_prefix: Option<String>,
    pub(crate) max_think_tokens: Option<u32>,
}

pub(crate) fn generate_request_from_chat(
    id: String,
    messages: &[ChatMessage],
    sampling: GenerationSamplingPolicy,
    worker_key_id: Option<String>,
    tools: Option<Value>,
    system: Option<String>,
    stop: Option<Vec<String>>,
    image_base64: Option<String>,
    controls: RequestGenerationControls,
) -> GenerateTextRequest {
    let mut req = GenerateTextRequest::from_openai_chat_messages(
        id,
        messages
            .iter()
            .map(|message| (message.role.as_str(), message.content.as_ref())),
        sampling,
    );
    req.messages = Some(chat_messages_to_prompt_messages(messages));
    req.with_worker_key_id(worker_key_id)
        .with_tools(tools)
        .with_system(system)
        .with_stop(stop)
        .with_image_base64(image_base64)
        .with_penalties(controls.presence_penalty, controls.frequency_penalty)
        .with_thinking_controls(
            controls.reasoning_effort,
            controls.thinking_mode,
            controls.assistant_prefix,
            controls.max_think_tokens,
        )
}

/// Text of the last user turn — used as the batch-prefill session's `prompt`
/// (the daemon renders the full conversation from `messages_history`; the prompt
/// field is the current-turn placeholder the validator requires).
fn last_user_text(messages: &[ChatMessage]) -> String {
    messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| openai_chat_content_to_text(m.content.as_ref()))
        .unwrap_or_default()
}

fn chat_messages_to_prompt_messages(messages: &[ChatMessage]) -> Vec<PromptMessage> {
    messages
        .iter()
        .filter_map(chat_message_to_prompt_message)
        .collect()
}

fn chat_message_to_prompt_message(message: &ChatMessage) -> Option<PromptMessage> {
    let role = chat_role_to_prompt_role(&message.role)?;
    let mut content = openai_chat_content_to_text(message.content.as_ref());
    if matches!(role, Role::Assistant) {
        content = strip_visible_thinking(content, false, false);
        if let Some(reasoning) = message.reasoning_content.as_deref() {
            content = format!("<|channel>thought\n{reasoning}\n<channel|>{content}");
        }
    }
    Some(PromptMessage {
        role,
        content,
        tool_calls: if matches!(role, Role::Assistant) {
            parse_openai_tool_calls(message.tool_calls.as_deref())
        } else {
            Vec::new()
        },
        tool_call_id: matches!(role, Role::Tool)
            .then(|| message.tool_call_id.clone())
            .flatten(),
    })
}

fn chat_role_to_prompt_role(role: &str) -> Option<Role> {
    match role {
        "developer" => Some(Role::Developer),
        "system" => Some(Role::System),
        "user" => Some(Role::User),
        "assistant" => Some(Role::Assistant),
        "tool" | "toolResult" | "tool_result" => Some(Role::Tool),
        _ => None,
    }
}

fn openai_chat_content_to_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| {
                if part.get("type").and_then(Value::as_str) == Some("text") {
                    part.get("text").and_then(Value::as_str)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join(""),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

fn parse_openai_tool_calls(calls: Option<&[Value]>) -> Vec<PromptToolCall> {
    calls
        .unwrap_or(&[])
        .iter()
        .filter_map(|call| {
            let function = call.get("function").unwrap_or(call);
            let name = function.get("name").and_then(Value::as_str)?.to_string();
            let arguments = match function.get("arguments") {
                Some(Value::String(s)) => {
                    serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({"_raw": s}))
                }
                Some(value) => value.clone(),
                None => json!({}),
            };
            Some(PromptToolCall {
                id: call
                    .get("id")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned),
                name,
                arguments,
            })
        })
        .collect()
}

pub(crate) async fn ensure_model_loaded(
    state: &SharedState,
    model_arg: &str,
    required_max_seq: u32,
) -> Result<LoadedModelContext, String> {
    let model_path = find_model(
        model_arg,
        &state.models_dir,
        state.models_network_dir.as_deref(),
    )
    .ok_or_else(|| format!("model not found: {model_arg}"))?;
    let model_file = model_path.to_string_lossy().into_owned();

    let (mut params, daemon_spawn_env) = {
        let cfg = state.config.lock().await;
        let resolved_cfg = cfg.resolve_for_model(model_arg);
        let mut params = load_params_for_model_config(&cfg, model_arg, Some(&model_path));
        if required_max_seq > params.max_seq {
            params.max_seq = required_max_seq;
        }
        (
            params,
            DaemonSpawnEnv::from_resolved_config(&resolved_cfg, model_arg),
        )
    };
    // The resident model is the file AND the patch or adapter laid over it, so a
    // name aliased to the base file with a `weight_patch` of its own is a separate
    // worker -- never the unpatched one that happens to be resident.
    let model_str = model_instance_key(&model_file, &params);

    // heatguard reports host memory LOW: a model that is not resident (or must
    // grow its context) would add memory, so refuse it here -- a 503 with
    // Retry-After -- before planning, which may ask the daemon.
    let resident = state
        .loaded_models
        .lock()
        .await
        .get(&model_str)
        .is_some_and(|loaded| loaded.max_seq >= params.max_seq);
    if !resident {
        if let Some(why) = state.heatguard.load_refusal(model_arg) {
            return Err(why);
        }
        // A chat load needs the memory an idle image model is keeping.
        crate::routes::sdapi::release_warm_diffusion(state, None).await;
    }

    let requested_worker_key_id = server_model_worker_key_id(&model_str);
    let residency_plan = plan_residency_for_load(state, &model_str, &requested_worker_key_id)
        .await
        .map_err(|e| e.to_string())?;
    params.residency_mode = Some(residency_plan.residency_mode.as_str().to_string());
    params.module_vram_budget_bytes = residency_plan.module_vram_budget_bytes;
    // Before the engine lock: uncached, this asks the engine for its inventory.
    let reserve_cap = {
        let configured = state.config.lock().await.scheduler_vram_budget_bytes;
        effective_vram_budget_bytes(state, configured).await
    };

    // Fast path: the model is already loaded with sufficient max_seq. Return its
    // context without touching the engine mutex. The batch runner takes the
    // engine out of the mutex (leaving None) for the duration of an in-flight
    // prefill+decode cycle, so a request that arrives mid-batch — e.g. a
    // high-priority request meant to preempt a running low-priority one — would
    // otherwise see None here and wrongly try to spawn a second daemon. A
    // concurrent request only needs the loaded-model metadata to enqueue.
    //
    // It trusts `loaded_models`, so first make sure the daemon behind them is alive: a
    // worker that died while idle (panic, OOM, the host's memory watchdog) otherwise
    // took every request into a batch cycle against a dead engine. `try_lock` keeps
    // the fast path off the engine mutex: a slot that is busy or checked out is
    // checked when the batch runner returns it.
    if let Ok(mut slot) = state.engine.try_lock() {
        if slot.as_mut().is_some_and(|e| !e.worker_alive()) {
            tracing::error!("inference daemon is gone; respawning it for this request");
            *slot = None;
            drop(slot);
            clear_loaded_model_state_for_failed_daemon(state).await;
        }
    }
    let used = state
        .loaded_models
        .lock()
        .await
        .get_mut(&model_str)
        .map(|loaded| {
            loaded.last_used = crate::state::next_use_stamp();
            loaded.clone()
        });
    if let Some(loaded) = used {
        if loaded.max_seq >= params.max_seq {
            return Ok(LoadedModelContext {
                model_path: model_str,
                worker_key_id: loaded.worker_key_id,
                cache_capable: loaded.cache_capable,
                arch: loaded.arch,
                batch_prefill_capable: loaded.batch_prefill_capable,
                thinks: loaded.thinks,
                has_draft_model: loaded.has_draft_model,
            });
        }
    }

    // Waits out a batch cycle: spawning instead ran into the daemon's machine-wide
    // lock (`FATAL: hipfire daemon already running`), failing requests for a
    // second model — the swarm's coder model — whenever they arrived mid-cycle.
    let mut engine_guard = state.lock_engine().await;

    if let Some(eng) = engine_guard.as_mut() {
        match eng.ping().await {
            Ok(()) => {
                if let Some(loaded) = state.loaded_models.lock().await.get(&model_str).cloned() {
                    if loaded.max_seq >= params.max_seq {
                        return Ok(LoadedModelContext {
                            model_path: model_str,
                            worker_key_id: loaded.worker_key_id,
                            cache_capable: loaded.cache_capable,
                            arch: loaded.arch,
                            batch_prefill_capable: loaded.batch_prefill_capable,
                            thinks: loaded.thinks,
                            has_draft_model: loaded.has_draft_model,
                        });
                    }
                    tracing::info!(
                        model = %model_arg,
                        loaded_max_seq = loaded.max_seq,
                        required_max_seq = params.max_seq,
                        "reloading model worker with larger max_seq for request"
                    );
                }
                apply_residency_evictions(state, eng, &residency_plan).await?;
                let _reservation =
                    reserve_for_load(state, model_arg, &residency_plan, reserve_cap).await?;
                let loaded = eng
                    .load_with_worker_key_id(
                        &model_file,
                        params.clone(),
                        Some(requested_worker_key_id.clone()),
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                let cache_capable = loaded_response_cache_capable(&loaded);
                let arch = loaded.arch.clone();
                let batch_prefill_capable = loaded.batch_prefill_capable;
                let thinks = loaded.thinks;
                let has_draft_model = loaded.has_draft_model.unwrap_or(false);
                let worker_key_id = Some(loaded.worker_key_id);
                set_loaded_model_state(
                    state,
                    model_str.clone(),
                    LoadedModelState {
                        worker_key_id: worker_key_id.clone(),
                        cache_capable,
                        max_seq: params.max_seq,
                        arch: arch.clone(),
                        batch_prefill_capable,
                        thinks,
                        has_draft_model,
                        last_used: crate::state::next_use_stamp(),
                    },
                )
                .await;
                return Ok(LoadedModelContext {
                    model_path: model_str,
                    worker_key_id,
                    cache_capable,
                    arch,
                    batch_prefill_capable,
                    thinks,
                    has_draft_model,
                });
            }
            Err(e) => {
                tracing::warn!("daemon ping failed before model load: {e}; respawning daemon");
                *engine_guard = None;
                clear_loaded_model_state_for_failed_daemon(state).await;
            }
        }
    }

    let bin = find_daemon_bin_or_error().map_err(|e| e.to_string())?;
    // Spawns rather than attaches: `daemon_spawn_env` is built PER MODEL (e.g. the
    // DFlash n-gram override) and takes effect only through the spawned child's
    // environment. An attached daemon would ignore it entirely.
    daemon_spawn_env.apply();
    let mut engine = DaemonEngine::spawn(&bin)
        .await
        .map_err(|e| e.to_string())?
        .with_serving_deadlines();
    apply_residency_evictions(state, &mut engine, &residency_plan).await?;
    let _reservation = reserve_for_load(state, model_arg, &residency_plan, reserve_cap).await?;
    let loaded = engine
        .load_with_worker_key_id(
            &model_file,
            params.clone(),
            Some(requested_worker_key_id.clone()),
        )
        .await
        .map_err(|e| e.to_string())?;

    let cache_capable = loaded_response_cache_capable(&loaded);
    let arch = loaded.arch.clone();
    let batch_prefill_capable = loaded.batch_prefill_capable;
    let thinks = loaded.thinks;
    let has_draft_model = loaded.has_draft_model.unwrap_or(false);
    let worker_key_id = Some(loaded.worker_key_id);
    set_loaded_model_state(
        state,
        model_str.clone(),
        LoadedModelState {
            worker_key_id: worker_key_id.clone(),
            cache_capable,
            max_seq: params.max_seq,
            arch: arch.clone(),
            batch_prefill_capable,
            thinks,
            has_draft_model,
            last_used: crate::state::next_use_stamp(),
        },
    )
    .await;
    *engine_guard = Some(engine);
    Ok(LoadedModelContext {
        model_path: model_str,
        worker_key_id,
        cache_capable,
        arch,
        batch_prefill_capable,
        thinks,
        has_draft_model,
    })
}

/// `file`, or `file#patch=<p>#lora=<a>` when a patch or adapter changes its weights.
fn model_instance_key(file: &str, params: &ModelLoadParams) -> String {
    match (
        params.weight_patch.as_deref(),
        params.lora_adapter.as_deref(),
    ) {
        (None, None) => file.to_string(),
        (patch, lora) => format!(
            "{file}#patch={}#lora={}",
            patch.unwrap_or(""),
            lora.unwrap_or("")
        ),
    }
}

/// The artifact file behind a [`model_instance_key`].
fn instance_file(key: &str) -> &str {
    key.split_once("#patch=").map_or(key, |(file, _)| file)
}

fn server_model_worker_key_id(model_path: &str) -> String {
    let mut hasher = DefaultHasher::new();
    model_path.hash(&mut hasher);
    format!("server-model:{:016x}", hasher.finish())
}

/// Fraction of detected VRAM to budget for model residency when the operator
/// has not set one.
///
/// The planner prices a model at its FILE SIZE, but resident cost is higher —
/// KV, scratch and allocator rounding on top — and the check is peak-aware, so
/// the incoming model is counted while the outgoing one is still resident.
/// Measured file -> resident on gfx1103 with kvarn KV:
///
/// ```text
///     Qwen3.5-9B    5.7 -> 7.7 GB   1.35x
///     Qwen3.8-27B  15.5 -> 19.4 GB  1.25x
///     Qwen3.6-35B  19.3 -> 20.6 GB  1.07x   (MoE, fewer bytes active)
/// ```
///
/// At the worst observed 1.35x, a budget of B file-bytes can occupy 1.35xB, so
/// B must stay under ~0.74 of total. 2/3 is the next fraction below that with
/// room for the estimate being wrong in the same direction again.
///
/// 4/5 was tried first and is NOT enough: it admitted 27B + 35B (34.8 GB of
/// files against a 36 GB budget), which then OOM'd loading the second one.
const DERIVED_VRAM_BUDGET_NUMERATOR: u64 = 2;
const DERIVED_VRAM_BUDGET_DENOMINATOR: u64 = 3;

/// The VRAM budget residency planning should use.
///
/// An explicit `scheduler_vram_budget_bytes` wins. Otherwise derive one from
/// detected VRAM: the config default is 0, and `effective_limit` reads 0 as
/// UNLIMITED, which is why nothing was ever evicted and parked workers
/// accumulated until a load ran out of memory. A static default cannot know the
/// GPU, so this asks the daemon once and caches the answer.
///
/// Returns 0 — i.e. unchanged, unlimited — when the probe cannot answer. A
/// diagnostic that fails must not start refusing loads.
async fn effective_vram_budget_bytes(state: &SharedState, configured: u64) -> u64 {
    if configured > 0 {
        return configured;
    }
    if let Some(cached) = *state.detected_vram_bytes.lock().await {
        return cached;
    }
    let inventory = crate::scheduler::server_accelerator_inventory(state).await;
    let detected = inventory
        .devices
        .iter()
        .find(|device| device.selected && device.available)
        .and_then(|device| device.total_memory_bytes)
        .map(|total| total / DERIVED_VRAM_BUDGET_DENOMINATOR * DERIVED_VRAM_BUDGET_NUMERATOR)
        .unwrap_or(0);
    if detected > 0 {
        tracing::info!(
            "residency: no scheduler_vram_budget_bytes set; budgeting {:.1} GiB \
             ({}/{} of detected VRAM). Set it explicitly to override.",
            detected as f64 / (1u64 << 30) as f64,
            DERIVED_VRAM_BUDGET_NUMERATOR,
            DERIVED_VRAM_BUDGET_DENOMINATOR,
        );
    } else {
        tracing::warn!(
            "residency: no scheduler_vram_budget_bytes set and VRAM could not be \
             detected; residency stays unbounded"
        );
    }
    *state.detected_vram_bytes.lock().await = Some(detected);
    detected
}

async fn plan_residency_for_load(
    state: &SharedState,
    model_path: &str,
    worker_key_id: &str,
) -> Result<hipfire_scheduler::ModelResidencyPlan, String> {
    let cfg = state.config.lock().await.clone();
    let vram_budget_bytes =
        effective_vram_budget_bytes(state, cfg.scheduler_vram_budget_bytes).await;
    let budget = ResourceBudget {
        system_memory_budget_bytes: cfg.scheduler_system_memory_budget_bytes,
        system_memory_headroom_bytes: cfg.scheduler_system_memory_headroom_bytes,
        vram_budget_bytes,
        vram_headroom_bytes: cfg.scheduler_vram_headroom_bytes,
    };
    let requested_mode = ResidencyMode::parse(&cfg.model_residency_mode)
        .ok_or_else(|| format!("invalid model_residency_mode {}", cfg.model_residency_mode))?;
    let estimated_full = ResourceUsage {
        system_memory_bytes: 0,
        vram_bytes: model_file_bytes(model_path),
    };
    let effective_module_budget =
        vram_budget_bytes.saturating_sub(cfg.scheduler_vram_headroom_bytes);
    let estimated_qwen_moe_modules =
        qwen_moe_module_capable_model(model_path).then_some(ResourceUsage {
            system_memory_bytes: 0,
            vram_bytes: if effective_module_budget > 0 {
                effective_module_budget
            } else {
                estimated_full.vram_bytes
            },
        });
    let resident_workers = resident_workers_for_planning(state).await;
    plan_model_residency(
        budget,
        ModelResidencyRequest {
            worker_key_id: worker_key_id.to_string(),
            model_path: model_path.to_string(),
            requested_mode,
            max_resident_workers: cfg.max_resident_workers,
            budget_is_advisory: cfg.scheduler_vram_budget_bytes == 0,
            estimated_full,
            estimated_qwen_moe_modules,
        },
        &resident_workers,
    )
}

async fn resident_workers_for_planning(state: &SharedState) -> Vec<ResidentWorkerLedgerEntry> {
    let loaded_models = state.loaded_models.lock().await.clone();
    let daemon_status = {
        let mut engine = state.engine.lock().await;
        match engine.as_mut() {
            Some(engine) => match engine.resource_status().await {
                Ok(status) => Some(status),
                Err(err) => {
                    tracing::warn!(
                        "daemon resource_status failed during residency planning; falling back to server ledger: {err}"
                    );
                    None
                }
            },
            None => None,
        }
    };
    let busy = busy_workers(state);
    daemon_status
        .as_ref()
        .and_then(|status| {
            resident_workers_from_daemon_resource_status(status, &loaded_models, &busy)
        })
        .unwrap_or_else(|| resident_workers_from_loaded_models(&loaded_models, &busy))
}

/// Workers the batch runner has a cycle or parked requests on.
pub(crate) fn busy_workers(state: &SharedState) -> std::collections::HashSet<String> {
    state
        .worker_gauges
        .lock()
        .map(|g| {
            g.iter()
                .filter(|(_, g)| g.active > 0 || g.parked > 0)
                .map(|(worker, _)| worker.clone())
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn resident_workers_from_loaded_models(
    loaded_models: &HashMap<String, LoadedModelState>,
    busy: &std::collections::HashSet<String>,
) -> Vec<ResidentWorkerLedgerEntry> {
    loaded_models
        .iter()
        .filter_map(|(path, loaded)| {
            Some(ResidentWorkerLedgerEntry {
                worker_key_id: loaded.worker_key_id.clone()?,
                model_path: path.clone(),
                residency_mode: ResidencyMode::Full,
                resource_usage: ResourceUsage {
                    system_memory_bytes: 0,
                    vram_bytes: model_file_bytes(path),
                },
                last_used_seq: loaded.last_used,
                busy: loaded
                    .worker_key_id
                    .as_deref()
                    .is_some_and(|w| busy.contains(w)),
            })
        })
        .collect()
}

fn resident_workers_from_daemon_resource_status(
    status: &Value,
    loaded_models: &HashMap<String, LoadedModelState>,
    busy: &std::collections::HashSet<String>,
) -> Option<Vec<ResidentWorkerLedgerEntry>> {
    let workers = status.get("workers")?.as_array()?;
    let loaded_by_worker = loaded_models
        .iter()
        .filter_map(|(path, loaded)| {
            Some((
                loaded.worker_key_id.as_deref()?.to_string(),
                (path.clone(), loaded.last_used),
            ))
        })
        .collect::<HashMap<_, _>>();
    let mut resident = Vec::with_capacity(workers.len());
    for (index, worker) in workers.iter().enumerate() {
        let worker_key_id = worker
            .get("worker_key_id")
            .and_then(Value::as_str)?
            .to_string();
        let (fallback_path, fallback_seq) = loaded_by_worker
            .get(&worker_key_id)
            .cloned()
            .unwrap_or_else(|| (worker_key_id.clone(), index as u64));
        let model_path = worker
            .get("model_path")
            .and_then(Value::as_str)
            .filter(|path| !path.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or(fallback_path);
        let residency_mode = worker
            .get("residency_mode")
            .and_then(Value::as_str)
            .and_then(ResidencyMode::parse)
            .unwrap_or(ResidencyMode::Full);
        let is_busy = busy.contains(&worker_key_id);
        resident.push(ResidentWorkerLedgerEntry {
            worker_key_id,
            model_path,
            residency_mode,
            resource_usage: ResourceUsage {
                system_memory_bytes: worker
                    .get("system_memory_bytes")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
                vram_bytes: worker
                    .get("vram_bytes")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
            },
            busy: is_busy,
            last_used_seq: fallback_seq,
        });
    }
    Some(resident)
}

fn model_file_bytes(model_path: &str) -> u64 {
    std::fs::metadata(instance_file(model_path))
        .map(|m| m.len())
        .unwrap_or(0)
}

fn qwen_moe_module_capable_model(model_path: &str) -> bool {
    let lower = instance_file(model_path).to_ascii_lowercase();
    (lower.contains("qwen3.5") || lower.contains("qwen35") || lower.contains("qwen3"))
        && (lower.contains("a") || lower.contains("moe"))
}

async fn apply_residency_evictions(
    state: &SharedState,
    engine: &mut DaemonEngine,
    plan: &hipfire_scheduler::ModelResidencyPlan,
) -> Result<(), String> {
    for worker_key_id in &plan.unload_worker_key_ids {
        engine
            .unload_worker(worker_key_id)
            .await
            .map_err(|e| e.to_string())?;
        state
            .loaded_models
            .lock()
            .await
            .retain(|_, loaded| loaded.worker_key_id.as_deref() != Some(worker_key_id.as_str()));
    }
    Ok(())
}

/// Reserve what `plan` says the load adds (the file for a full load, the module
/// budget for a paged one, at most the VRAM budget) with heatguard, after the plan's evictions so the
/// memory they free counts as free. Held until the caller's load returns, then
/// for heatguard's PSI tail.
async fn reserve_for_load(
    state: &SharedState,
    model_arg: &str,
    plan: &hipfire_scheduler::ModelResidencyPlan,
    cap: u64,
) -> Result<Option<crate::heatguard::Reservation>, String> {
    if !plan.unload_worker_key_ids.is_empty() {
        // heatguard's MemAvailable is up to 0.5 s old; let it see the unload.
        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
    }
    let usage = plan.resource_usage;
    // An estimate, capped at the VRAM budget: an advisory budget plans a paged
    // model as Full (the whole file, which may exceed RAM), and heatguard's
    // floors catch whatever paging adds past it. A resident model reloading with
    // a larger max_seq plans zero; a token byte still mutes its PSI burst.
    let mut bytes = usage.system_memory_bytes.saturating_add(usage.vram_bytes);
    if cap > 0 {
        bytes = bytes.min(cap);
    }
    state.heatguard.reserve(model_arg, bytes.max(1)).await
}

async fn set_loaded_model_state(state: &SharedState, model_path: String, loaded: LoadedModelState) {
    state
        .loaded_models
        .lock()
        .await
        .insert(model_path.clone(), loaded.clone());
    *state.loaded_model_path.lock().await = Some(model_path);
    *state.loaded_model_cache_capable.lock().await = Some(loaded.cache_capable);
    *state.loaded_model_max_seq.lock().await = Some(loaded.max_seq);
}

/// What in `body` the batched decode path would drop, if anything. That path
/// decodes greedily (argmax) and its session spec carries no sampling, penalty,
/// stop or image fields, so a request asking for one of them got a different
/// generation than it asked for, with no sign of it. Only what the CLIENT set
/// counts: config defaults were never honoured there either, and rerouting on them
/// would move every request off the batched path.
/// Whether the request asks for anything but the argmax.
fn wants_sampling(body: &ChatRequest) -> bool {
    body.temperature.is_some_and(|t| t > 0.0)
        || body.repeat_penalty.is_some_and(|p| p != 1.0)
        || body.presence_penalty.is_some_and(|p| p != 0.0)
        || body.frequency_penalty.is_some_and(|p| p != 0.0)
}

/// `samples`: the arch's batched decode honours sampling and penalties.
fn batch_unhonoured(
    body: &ChatRequest,
    has_stop: bool,
    has_image: bool,
    samples: bool,
) -> Option<&'static str> {
    if !samples {
        if body.temperature.is_some_and(|t| t > 0.0) {
            return Some("temperature > 0 (sampling)");
        }
        if body.repeat_penalty.is_some_and(|p| p != 1.0) {
            return Some("repeat_penalty");
        }
        if body.presence_penalty.is_some_and(|p| p != 0.0)
            || body.frequency_penalty.is_some_and(|p| p != 0.0)
        {
            return Some("presence/frequency penalty");
        }
    }
    // Stop sequences are matched on the batched text by the runner (`StopCut`).
    let _ = has_stop;
    if has_image {
        return Some("an image input");
    }
    None
}

/// Forget every loaded model after the daemon is gone. Load-bearing for recovery:
/// `ensure_model_loaded` trusts `loaded_models` on its fast path and `lock_engine`
/// waits on an empty slot while it is non-empty, so a dead daemon that leaves its
/// models listed is never respawned -- every later request fails or waits forever.
pub(crate) async fn clear_loaded_model_state_for_failed_daemon(state: &SharedState) {
    state.loaded_models.lock().await.clear();
    *state.loaded_model_path.lock().await = None;
    *state.loaded_model_cache_capable.lock().await = None;
    *state.loaded_model_max_seq.lock().await = None;
}

fn loaded_response_cache_capable(loaded: &hipfire_model::ModelLoadedResponse) -> bool {
    loaded.cache_capable.unwrap_or({
        matches!(
            loaded.arch.as_deref(),
            Some("qwen3_5" | "qwen3_5_moe" | "deepseek4")
        )
    })
}

pub(crate) fn effective_request_max_tokens(default_max_tokens: u32, requested: Option<u32>) -> u32 {
    match requested {
        Some(value) if (1..=MAX_REQUEST_TOKENS).contains(&value) => value,
        _ => default_max_tokens,
    }
}

/// The context to load for a request. **`max_seq` is a hard cap: a request can
/// never enlarge it.**
///
/// This used to return `max(default_max_seq, request_max_tokens + 1024 + …)`, so
/// any client could inflate the operator's context — and every increase is paid
/// in KV. Measured on the 35B: `--max-seq 512` with a request asking
/// `max_tokens=2000` produced `max_seq=3024`, a ~6x inflation from a single
/// remote parameter, on a box where per-session KV is what exhausts the device.
/// That made the operator's cap unenforceable against untrusted callers.
///
/// A request whose budget exceeds the context now truncates instead of resizing
/// the server. `request_max_tokens` and `has_image` are kept in the signature
/// because callers pass them and because the shortfall is worth reporting.
/// A request's output budget and the context to load its model with -- both from the
/// model's RESOLVED config. Every route goes through here: the streaming Responses
/// route read the global `max_seq` (262144 on this host) while the swarm's models load
/// at their 32768 override, so its first request reloaded a resident model at full
/// context -- the size that once took the host down.
pub(crate) fn request_budget(
    cfg: &HipfireConfig,
    model_arg: &str,
    requested_max_tokens: Option<u32>,
    has_image: bool,
) -> (u32, u32) {
    let resolved = cfg.resolve_for_model(model_arg);
    let max_tokens = effective_request_max_tokens(resolved.max_tokens, requested_max_tokens);
    (
        max_tokens,
        required_load_max_seq(resolved.max_seq, max_tokens, has_image),
    )
}

pub(crate) fn required_load_max_seq(
    default_max_seq: u32,
    request_max_tokens: u32,
    has_image: bool,
) -> u32 {
    let visual_headroom = if has_image { 1024_u64 } else { 0 };
    let wanted = u64::from(request_max_tokens) + 1024 + visual_headroom;
    let cap = u64::from(default_max_seq).min(u64::from(MAX_LOAD_MAX_SEQ));
    if wanted > cap {
        tracing::debug!(
            request_max_tokens,
            has_image,
            max_seq = cap,
            "request generation budget exceeds max_seq; truncating rather than enlarging context"
        );
    }
    cap as u32
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn now_unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn preserve_thinking(body: &ChatRequest) -> bool {
    body.chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("preserve_thinking"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

fn include_stream_timings(body: &ChatRequest) -> bool {
    body.stream_options
        .as_ref()
        .and_then(|options| options.include_timings)
        .unwrap_or(false)
}

/// Live `timings` for an `include_timings` stream. Prefill numbers are the
/// daemon's (`prefill_progress`); without them (a one-chunk prompt) only
/// `ttft_ms` as this server saw it. The decode rate counts daemon token
/// events from the first one, as `DoneEvent::decode_tok_s` counts tokens.
#[derive(Default)]
struct LiveTimings {
    t0: Option<std::time::Instant>,
    prefill: Option<(u32, u32, f64)>,
    first: Option<std::time::Instant>,
    tokens: u32,
}

impl LiveTimings {
    fn start() -> Self {
        Self {
            t0: Some(std::time::Instant::now()),
            ..Self::default()
        }
    }

    fn prefill_json(&self) -> serde_json::Map<String, Value> {
        let mut m = serde_json::Map::new();
        if let Some((done, total, ms)) = self.prefill {
            m.insert("prefill_done".into(), json!(done));
            m.insert("prefill_total".into(), json!(total));
            m.insert("prefill_ms".into(), json!(ms));
            if ms > 0.0 {
                m.insert("prefill_tok_s".into(), json!(done as f64 * 1e3 / ms));
            }
        }
        m
    }

    /// A prefill progress chunk.
    fn progress_chunk(
        &mut self,
        req_id: &str,
        created: u64,
        model: &str,
        p: (u32, u32, f64),
    ) -> Value {
        self.prefill = Some(p);
        json!({
            "id": format!("chatcmpl-{req_id}"),
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "timings": Value::Object(self.prefill_json()),
        })
    }

    /// Count one daemon token event.
    fn token(&mut self) {
        self.first.get_or_insert_with(std::time::Instant::now);
        self.tokens += 1;
    }

    /// The `timings` a content chunk carries.
    fn chunk_json(&self) -> Value {
        let mut m = self.prefill_json();
        m.insert("tokens".into(), json!(self.tokens));
        if let (Some(t0), Some(first)) = (self.t0, self.first) {
            m.insert("ttft_ms".into(), json!((first - t0).as_secs_f64() * 1e3));
            let secs = first.elapsed().as_secs_f64();
            if self.tokens > 1 && secs > 0.0 {
                m.insert(
                    "decode_tok_s".into(),
                    json!((self.tokens - 1) as f64 / secs),
                );
            }
        }
        Value::Object(m)
    }
}

fn include_stream_usage(body: &ChatRequest) -> bool {
    body.stream_options
        .as_ref()
        .and_then(|options| options.include_usage)
        .unwrap_or(false)
}

/// Whether the rendered prompt opened a think block: the request left thinking
/// on AND the model can think at all.
pub(crate) fn opens_think(controls: &RequestGenerationControls, thinks: Option<bool>) -> bool {
    controls.assistant_prefix.as_deref() != Some("closed_think") && thinks != Some(false)
}

pub(crate) fn request_generation_controls(
    cfg: &HipfireConfig,
    chat_template_kwargs: Option<&Value>,
    reasoning_effort: Option<&str>,
    reasoning: Option<&Value>,
    presence_penalty: Option<f64>,
    frequency_penalty: Option<f64>,
) -> RequestGenerationControls {
    let enable_thinking = chat_template_kwargs
        .and_then(|v| v.get("enable_thinking"))
        .and_then(Value::as_bool);
    // Qwen's model cards pass the level as `chat_template_kwargs.reasoning_effort`.
    let nested_effort = reasoning
        .and_then(|v| v.get("effort"))
        .or_else(|| chat_template_kwargs.and_then(|v| v.get("reasoning_effort")))
        .and_then(Value::as_str);
    // The model's configured default applies only to a request that named no effort
    // and left thinking on: an explicit effort, or thinking turned off, wins.
    let effort = reasoning_effort
        .or(nested_effort)
        .or_else(|| {
            (cfg.thinking != "off" && enable_thinking != Some(false))
                .then_some(cfg.reasoning_effort.as_deref())
                .flatten()
        })
        // Qwen4-style templates (and their clients) call no thinking "off".
        .map(|e| if e == "off" { "none" } else { e });
    let effort_budget = effort.and_then(reasoning_effort_budget);

    let mut max_think_tokens = None;
    if cfg.thinking == "off" || enable_thinking == Some(false) {
        max_think_tokens = Some(1);
    }
    if let Some(budget) = effort_budget {
        max_think_tokens = (budget > 0).then_some(budget);
    }

    let thinking_disabled =
        cfg.thinking == "off" || enable_thinking == Some(false) || effort == Some("none");
    let assistant_prefix = if thinking_disabled {
        Some("closed_think".to_string())
    } else {
        Some("open_think".to_string())
    };
    let thinking_mode = if thinking_disabled {
        Some("chat".to_string())
    } else if matches!(effort, Some("max" | "xhigh")) {
        Some("max".to_string())
    } else {
        Some("thinking".to_string())
    };

    RequestGenerationControls {
        presence_penalty: Some(presence_penalty.unwrap_or(0.0).max(0.0)),
        frequency_penalty: Some(frequency_penalty.unwrap_or(0.0).max(0.0)),
        reasoning_effort: effort.map(str::to_string),
        thinking_mode,
        assistant_prefix,
        max_think_tokens,
    }
}

fn reasoning_effort_budget(effort: &str) -> Option<u32> {
    match effort {
        "none" => Some(1),
        "minimal" => Some(64),
        "low" => Some(256),
        "medium" => Some(1024),
        "high" => Some(4096),
        "xhigh" => Some(0),
        _ => None,
    }
}

pub(crate) fn normalize_stop_sequences(
    stop: Option<&Value>,
) -> Result<Option<Vec<String>>, String> {
    let Some(stop) = stop else {
        return Ok(None);
    };
    let mut out = match stop {
        Value::String(s) => vec![s.clone()],
        Value::Array(items) => {
            let mut seqs = Vec::new();
            for item in items {
                let Some(s) = item.as_str() else {
                    return Err("stop must be a string or array of strings".to_string());
                };
                seqs.push(s.to_string());
            }
            seqs
        }
        Value::Null => Vec::new(),
        _ => return Err("stop must be a string or array of strings".to_string()),
    };
    out.retain(|s| !s.is_empty());
    out.truncate(4);
    for seq in &mut out {
        if seq.len() > 64 {
            seq.truncate(64);
        }
    }
    Ok((!out.is_empty()).then_some(out))
}

pub(crate) fn extract_request_image_base64(
    messages: &[ChatMessage],
) -> Result<Option<String>, String> {
    let last_user_index = messages.iter().rposition(|m| m.role == "user");
    let mut images = Vec::new();

    for (idx, message) in messages.iter().enumerate() {
        if message.role != "user" {
            continue;
        }
        let Some(Value::Array(parts)) = message.content.as_ref() else {
            continue;
        };
        for part in parts {
            if part.get("type").and_then(Value::as_str) != Some("image_url") {
                continue;
            }
            let Some(url) = part
                .get("image_url")
                .and_then(|image_url| image_url.get("url"))
                .and_then(Value::as_str)
            else {
                return Err("malformed image part - image_url.url is required".to_string());
            };
            if !url.starts_with("data:") {
                return Err("remote image URLs are not supported - embed images as base64 data: URLs (supported formats: png, jpeg)".to_string());
            }
            let raw = if let Some(raw) = url.strip_prefix("data:image/png;base64,") {
                raw
            } else if let Some(raw) = url.strip_prefix("data:image/jpeg;base64,") {
                raw
            } else {
                return Err("unsupported image format - supported: png, jpeg".to_string());
            };
            if Some(idx) != last_user_index {
                return Err(
                    "images in earlier user turns are not supported - image must be in the last user message"
                        .to_string(),
                );
            }
            images.push(raw.to_string());
            if images.len() > 1 {
                return Err(
                    "multiple images not supported - only one image per request".to_string()
                );
            }
        }
    }

    Ok(images.pop())
}

fn openai_usage_json(done: &hipfire_generate::DoneEvent) -> Value {
    let prefill_tokens = done.prefill_tokens.unwrap_or(0) as u64;
    let cached_tokens = done_extra_u64(done, "cached_tokens").unwrap_or(0);
    let prompt_tokens =
        done_extra_u64(done, "prompt_tokens").unwrap_or(cached_tokens + prefill_tokens);
    let completion_tokens = done.tokens as u64;
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached_tokens,
            "cache_write_tokens": prefill_tokens,
        },
        "cache_read_input_tokens": cached_tokens,
        "cache_creation_input_tokens": prefill_tokens,
    })
}

fn openai_nonstream_usage_json(done: &hipfire_generate::DoneEvent) -> Value {
    let prefill_tokens = done.prefill_tokens.unwrap_or(0) as u64;
    let cached_tokens = done_extra_u64(done, "cached_tokens").unwrap_or(0);
    let prompt_tokens =
        done_extra_u64(done, "prompt_tokens").unwrap_or(cached_tokens + prefill_tokens);
    let completion_tokens = done.tokens as u64;
    let cache_write_tokens = prompt_tokens.saturating_sub(cached_tokens);
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached_tokens,
            "cache_write_tokens": cache_write_tokens,
        },
        "cache_read_input_tokens": cached_tokens,
        "cache_creation_input_tokens": cache_write_tokens,
    })
}

/// The caller's `X-Request-Id`, when it is a plausible id (1..=96 of
/// `[A-Za-z0-9._:/-]`); anything else is ignored rather than echoed into logs.
pub(crate) fn caller_request_id(headers: &axum::http::HeaderMap) -> Option<String> {
    let v = headers.get("x-request-id")?.to_str().ok()?.trim();
    let ok = !v.is_empty()
        && v.len() <= 96
        && v.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._:/-".contains(&b));
    ok.then(|| v.to_string())
}

/// This request's id: the caller's `X-Request-Id` plus a short unique suffix (the id
/// names the daemon session, so two requests reusing one must not collide), else a
/// fresh UUID. One id end to end: the caller's log line, hipfire's batch-runner
/// session lines, and the response id all carry it.
pub(crate) fn request_id_or_new(caller: Option<&str>) -> String {
    match caller {
        Some(id) => format!("{id}-{}", &Uuid::new_v4().simple().to_string()[..8]),
        None => Uuid::new_v4().to_string(),
    }
}

fn done_extra_u64(done: &hipfire_generate::DoneEvent, key: &str) -> Option<u64> {
    done.extra.get(key).and_then(Value::as_u64)
}

fn openai_timings_json(done: &hipfire_generate::DoneEvent) -> Value {
    let mut timings = serde_json::Map::new();
    timings.insert("tokens".to_string(), json!(done.tokens));
    if let Some(value) = done.tok_s {
        timings.insert("tok_s".to_string(), json!(value));
    }
    if let Some(value) = done.prefill_tokens {
        timings.insert("prefill_tokens".to_string(), json!(value));
    }
    if let Some(value) = done.prefill_ms {
        timings.insert("prefill_ms".to_string(), json!(value));
    }
    if let Some(value) = done.prefill_tok_s {
        timings.insert("prefill_tok_s".to_string(), json!(value));
    }
    if let Some(value) = done.decode_tok_s {
        timings.insert("decode_tok_s".to_string(), json!(value));
    }
    if let Some(value) = done.ttft_ms {
        timings.insert("ttft_ms".to_string(), json!(value));
    }
    for key in ["tau", "cycles", "dflash"] {
        if let Some(value) = done.extra.get(key) {
            timings.insert(key.to_string(), value.clone());
        }
    }
    Value::Object(timings)
}

pub(crate) fn openai_chat_completion_response_with_tool_calls_json(
    req_id: &str,
    created: u64,
    model: &str,
    text: &str,
    tool_calls: &[Value],
    done: &hipfire_generate::DoneEvent,
    request_max_tokens: u32,
) -> Value {
    let mut message = json!({
        "role": "assistant",
        "content": if text.is_empty() { Value::Null } else { Value::String(text.to_string()) },
    });
    if !tool_calls.is_empty() {
        message["tool_calls"] = Value::Array(tool_calls.to_vec());
    }
    let mut choice = json!({
        "index": 0,
        "message": message,
        "finish_reason": if tool_calls.is_empty() {
            done.finish_reason.as_deref().unwrap_or("stop")
        } else {
            "tool_calls"
        },
    });
    if tool_calls.is_empty() && text.is_empty() {
        choice["message"]["content"] = Value::String(String::new());
    }
    let mut response = json!({
        "id": format!("chatcmpl-{req_id}"),
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [choice],
        "usage": openai_nonstream_usage_json(done),
        "timings": openai_timings_json(done)
    });
    if tool_calls.is_empty() {
        if let Some(truncation) = detect_tool_call_truncation(text, done.tokens, request_max_tokens)
        {
            response["choices"][0]["finish_reason"] = json!("length");
            response["truncation"] = truncation;
        }
    }
    response
}

fn daemon_tool_calls_to_openai(calls: Vec<hipfire_generate::ToolCall>, req_id: &str) -> Vec<Value> {
    calls
        .into_iter()
        .enumerate()
        .map(|(idx, call)| {
            json!({
                "id": format!("call_{req_id}_{idx}"),
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".to_string()),
                }
            })
        })
        .collect()
}

/// `tools` is the request's tool declarations: a parameter's declared type decides
/// whether its value is taken as text or JSON-parsed (see [`coerce_inline_tool_param`]).
fn parse_inline_tool_calls(
    text: &str,
    req_id: &str,
    tools: Option<&Value>,
) -> (String, Vec<Value>) {
    let mut tool_calls = Vec::new();
    let mut search_from = 0usize;
    while let Some(rel_open) = text[search_from..].find("<tool_call>") {
        let open = search_from + rel_open;
        let body_start = open + "<tool_call>".len();
        let Some(close) = tool_call_body_end(text, body_start) else {
            break;
        };
        let mut raw = text[body_start..close].trim();
        while let Some(stripped) = raw.strip_prefix("<tool_call>") {
            raw = stripped.trim_start();
        }
        // A JSON body that opens a second call re-roots there. An XML body's
        // values are data and may quote `<tool_call>` themselves.
        if !raw.starts_with("<function=") {
            if let Some(last_open) = raw.rfind("<tool_call>") {
                raw = raw[last_open + "<tool_call>".len()..].trim_start();
                if let Some((before_close, _)) = raw.split_once("</tool_call>") {
                    raw = before_close.trim();
                }
            }
        }
        if let Some((name, mut arguments)) = parse_one_inline_tool_call(raw, tools) {
            unmark_strings(&mut arguments);
            let idx = tool_calls.len();
            tool_calls.push(json!({
                "id": format!("call_{req_id}_{idx}"),
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".to_string()),
                }
            }));
        }
        search_from = close + "</tool_call>".len();
    }

    if tool_calls.is_empty() {
        return (clean_reply_text(text), tool_calls);
    }
    // The text before the call gets the same special-token cleanup as the call body: a
    // quantized Qwen3.8-27B emits a stray `<|im_start|>` ahead of `<tool_call>`, and as
    // content it was handed back to the client, which replays it as an assistant turn.
    let content = text
        .split_once("<tool_call>")
        .map(|(before, _)| strip_chat_specials(before).trim().to_string())
        .unwrap_or_default();
    (content, tool_calls)
}

/// A reply's message text with stray chat-template structure removed. The quantized
/// Qwen3.x models occasionally pick a turn header as a near-tie under greedy batched
/// decode (6 of ~140 Corrode replies): `<|im_start|>assistant\n\n# Answer…` — a
/// header in front of a real answer, kept — or `<|im_start|>user`, the start of a
/// turn that is not theirs, cut there. See
/// docs/todo/2026-10-02-stray-im-start-and-chat-template-check.md.
pub(crate) fn clean_reply_text(text: &str) -> String {
    let mut rest = text;
    if let Some(after) = rest.strip_prefix("<|im_start|>") {
        rest = after;
        for role in ["assistant", "user", "system", "tool"] {
            if let Some(after) = rest.strip_prefix(role) {
                rest = after;
                break;
            }
        }
        rest = rest.trim_start_matches('\n');
    }
    if let Some(at) = rest.find("<|im_start|>") {
        rest = &rest[..at];
    }
    strip_chat_specials(rest)
}

fn strip_chat_specials(text: &str) -> String {
    text.replace("<|im_start|>", "")
        .replace("<|im_end|>", "")
        .replace("<|endoftext|>", "")
        .replace("<|im_sep|>", "")
}

/// A tool call's arguments as the model wrote them: quoted markup the decode
/// marked (`Tokenizer::decode_marked`) loses its marks before reaching the tool.
fn unmark_strings(value: &mut Value) {
    match value {
        Value::String(s) => {
            if let std::borrow::Cow::Owned(plain) = hipfire_model::tokenizer::unmark_literal(s) {
                *s = plain;
            }
        }
        Value::Array(items) => items.iter_mut().for_each(unmark_strings),
        Value::Object(map) => map.values_mut().for_each(unmark_strings),
        _ => {}
    }
}

/// Where the `<tool_call>` body starting at `from` ends: at the first
/// `</tool_call>` the reply goes on from with another call, `<|im_end|>` or
/// nothing, so a call whose arguments quote `</tool_call>` keeps them; else at
/// the last `</tool_call>`.
fn tool_call_body_end(text: &str, from: usize) -> Option<usize> {
    let mut last = None;
    let mut at = from;
    while let Some(rel) = text[at..].find("</tool_call>") {
        let close = at + rel;
        let after = text[close + "</tool_call>".len()..].trim_start();
        if after.is_empty() || after.starts_with("<tool_call>") || after.starts_with("<|im_end|>") {
            return Some(close);
        }
        last = Some(close);
        at = close + "</tool_call>".len();
    }
    last
}

/// Where a `<parameter=…>` value ends within its call's body: at the first
/// `</parameter>` another parameter follows, else -- the last parameter -- at
/// the last `</parameter>`. A written file that quotes `</parameter>` keeps it.
fn parameter_value_end(rest: &str) -> Option<usize> {
    let mut at = 0;
    while let Some(rel) = rest[at..].find("</parameter>") {
        let close = at + rel;
        if rest[close + "</parameter>".len()..]
            .trim_start()
            .starts_with("<parameter=")
        {
            return Some(close);
        }
        at = close + "</parameter>".len();
    }
    rest.rfind("</parameter>")
}

/// Qwen's `<function=NAME><parameter=KEY>VALUE</parameter>…</function>`. Values
/// are taken as written: chat specials in them are the call's data.
fn parse_function_xml(raw: &str, tools: Option<&Value>) -> Option<(String, Value)> {
    let rest = raw.strip_prefix("<function=")?;
    let (name, after_name) = rest.split_once('>')?;
    let mut args = serde_json::Map::new();
    let mut body = after_name;
    while let Some(start) = body.find("<parameter=") {
        let key_start = start + "<parameter=".len();
        let Some(key_end_rel) = body[key_start..].find('>') else {
            break;
        };
        let key_end = key_start + key_end_rel;
        let key = &body[key_start..key_end];
        let value = &body[key_end + 1..];
        let Some(value_end) = parameter_value_end(value) else {
            break;
        };
        args.insert(
            key.to_string(),
            coerce_inline_tool_param(
                &value[..value_end],
                declared_param_type(tools, name.trim(), key),
            ),
        );
        body = &value[value_end + "</parameter>".len()..];
    }
    Some((name.trim().to_string(), Value::Object(args)))
}

fn parse_one_inline_tool_call(raw: &str, tools: Option<&Value>) -> Option<(String, Value)> {
    if let Some(call) = parse_function_xml(raw.trim(), tools) {
        return Some(call);
    }
    let cleaned = strip_chat_specials(raw);
    let raw = cleaned.trim();
    if let Ok(value) = serde_json::from_str::<Value>(raw) {
        if let Some(name) = value.get("name").and_then(Value::as_str) {
            let arguments = value.get("arguments").cloned().unwrap_or_else(|| {
                let mut args = serde_json::Map::new();
                if let Some(obj) = value.as_object() {
                    for (key, val) in obj {
                        if !matches!(key.as_str(), "name" | "type" | "id" | "function") {
                            args.insert(key.clone(), val.clone());
                        }
                    }
                }
                Value::Object(args)
            });
            return Some((name.to_string(), arguments));
        }
    }

    if let Some((name, tail)) = inline_xml_tool_name_and_tail(raw) {
        let arguments = extract_first_json_object(tail).unwrap_or_else(|| json!({}));
        return Some((name, arguments));
    }

    // A stray special ahead of the function markup.
    if let Some(call) = parse_function_xml(raw, tools) {
        return Some(call);
    }

    if let Some(name) = extract_json_string_field(raw, "name") {
        let arguments = find_field_tail(raw, "arguments")
            .and_then(extract_first_json_object)
            .or_else(|| extract_first_json_object(raw))
            .unwrap_or_else(|| json!({}));
        return Some((name, arguments));
    }

    None
}

/// A `<parameter=…>` value. Qwen's template puts one newline after the opening tag
/// and one before the closing tag; only those are markup. A parameter declared
/// `string` keeps everything else exactly -- trimming stripped every written file's
/// trailing newline and first-line indentation, and JSON-parsing turned a file whose
/// contents parse as JSON into an object (and unquoted a JSON string literal). Other
/// or undeclared types are trimmed and JSON-parsed, falling back to text.
fn coerce_inline_tool_param(raw: &str, declared: Option<&str>) -> Value {
    if declared == Some("string") {
        let s = raw.strip_prefix('\n').unwrap_or(raw);
        let s = s.strip_suffix('\n').unwrap_or(s);
        return Value::String(s.to_string());
    }
    let s = raw.trim();
    if s.is_empty() {
        return Value::String(String::new());
    }
    serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::String(s.to_string()))
}

/// The JSON-Schema `type` the request declared for `tool`'s parameter `param`, from
/// either tool shape: OpenAI-nested (`{type: function, function: {name, parameters}}`)
/// or flat (`{name, parameters}`).
fn declared_param_type<'a>(tools: Option<&'a Value>, tool: &str, param: &str) -> Option<&'a str> {
    tools?.as_array()?.iter().find_map(|t| {
        let f = t.get("function").unwrap_or(t);
        if f.get("name")?.as_str()? != tool {
            return None;
        }
        f.get("parameters")?
            .get("properties")?
            .get(param)?
            .get("type")?
            .as_str()
    })
}

fn inline_xml_tool_name_and_tail(raw: &str) -> Option<(String, &str)> {
    if let Some(rest) = raw.strip_prefix("<plain>") {
        let name_end = rest.find("</param>")?;
        let name = rest[..name_end].trim();
        if !name.is_empty() {
            return Some((name.to_string(), &rest[name_end + "</param>".len()..]));
        }
    }
    if let Some(rest) = raw.strip_prefix("<tool name=") {
        let end = rest.find('>')?;
        let name = rest[..end].trim().trim_matches('"');
        if !name.is_empty() {
            return Some((name.to_string(), &rest[end + 1..]));
        }
    }
    None
}

fn find_field_tail<'a>(raw: &'a str, field: &str) -> Option<&'a str> {
    for needle in [
        format!("\"{field}\""),
        format!("'{field}'"),
        field.to_string(),
    ] {
        let Some(start) = raw.find(&needle) else {
            continue;
        };
        let after_key = &raw[start + needle.len()..];
        let Some(colon) = after_key.find(':') else {
            continue;
        };
        return Some(after_key[colon + 1..].trim_start());
    }
    None
}

fn extract_json_string_field(raw: &str, field: &str) -> Option<String> {
    let tail = find_field_tail(raw, field)?;
    let mut chars = tail.chars();
    let quote = chars.next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let mut out = String::new();
    let mut escape = false;
    for ch in chars {
        if escape {
            out.push(ch);
            escape = false;
            continue;
        }
        if ch == '\\' {
            escape = true;
            continue;
        }
        if ch == quote {
            return (!out.is_empty()).then_some(out);
        }
        out.push(ch);
    }
    None
}

fn extract_first_json_object(raw: &str) -> Option<Value> {
    let start = raw.find('{')?;
    let mut depth = 0_i32;
    let mut in_string = false;
    let mut escape = false;
    for (rel_idx, ch) in raw[start..].char_indices() {
        if in_string {
            if escape {
                escape = false;
                continue;
            }
            if ch == '\\' {
                escape = true;
                continue;
            }
            if ch == '"' {
                in_string = false;
            }
            continue;
        }
        if ch == '"' {
            in_string = true;
            continue;
        }
        if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
            if depth == 0 {
                let end = start + rel_idx + ch.len_utf8();
                return serde_json::from_str::<Value>(&raw[start..end]).ok();
            }
        }
    }
    None
}

fn detect_tool_call_truncation(
    text: &str,
    decoded_tokens: u32,
    max_tokens_cap: u32,
) -> Option<Value> {
    let opens = text.matches("<tool_call>").count();
    let closes = text.matches("</tool_call>").count();
    if opens <= closes {
        return None;
    }
    if decoded_tokens + 4 < max_tokens_cap {
        return None;
    }
    Some(json!({
        "reason": "max_tokens_in_tool_call",
        "max_tokens_used": decoded_tokens,
        "suggested_max_tokens": (max_tokens_cap.saturating_mul(4)).clamp(4096, 32768),
    }))
}

/// A whole reply that began inside the template's open think block and hit the
/// token limit before `</think>`: it never reached its answer, so all of it is
/// reasoning.
///
/// [`strip_visible_thinking`] cannot tell this apart from a model that simply
/// did not think, because neither carries a marker — it treats "no `</think>`"
/// as "plain answer". That is right for a reply that ENDED (EOS) without one, and
/// wrong for one the cap CUT OFF: Qwen3.8-Flash-Next at `max_tokens` 48 came
/// back as `content: "We need to answer user: ..."`. The streaming filter, which
/// starts inside the block for every `open_think` request, already classed the
/// same text as reasoning; this makes the non-streaming answer agree.
pub(crate) fn cut_off_in_think(
    text: &str,
    opened_think: bool,
    finish_reason: Option<&str>,
) -> bool {
    opened_think
        && finish_reason == Some("length")
        && !text.contains("<think>")
        && !text.contains("</think>")
}

pub(crate) fn strip_visible_thinking(
    content: String,
    preserve: bool,
    started_in_think: bool,
) -> String {
    outside_tool_calls(content, |c| {
        strip_visible_thinking_outside(c, preserve, started_in_think)
    })
}

/// `f` applied to `text` with every tool-call body held out of its reach and
/// put back after: a call's arguments are data, and a file it writes may quote
/// `<think>`, `</think>` or `<|im_end|>`.
fn outside_tool_calls(text: String, f: impl FnOnce(String) -> String) -> String {
    // A noncharacter brackets each held body's index; decoded text has none.
    const HOLD: char = '\u{FFFE}';
    let mut bodies = Vec::new();
    let mut held = String::with_capacity(text.len());
    let mut at = 0;
    while let Some(rel) = text[at..].find("<tool_call>") {
        let body_start = at + rel + "<tool_call>".len();
        let Some(close) = tool_call_body_end(&text, body_start) else {
            break;
        };
        held.push_str(&text[at..body_start]);
        held.push_str(&format!("{HOLD}{}{HOLD}", bodies.len()));
        bodies.push(&text[body_start..close]);
        at = close;
    }
    if bodies.is_empty() {
        return f(text);
    }
    held.push_str(&text[at..]);
    let mut out = f(held);
    for (i, body) in bodies.iter().enumerate() {
        out = out.replacen(&format!("{HOLD}{i}{HOLD}"), body, 1);
    }
    out
}

fn strip_visible_thinking_outside(
    mut content: String,
    preserve: bool,
    started_in_think: bool,
) -> String {
    // The template opened the block in the prompt, so the reply carries only
    // the closer; put the opener back so the block reads whole -- in the text a
    // preserving client keeps, and in what the split below reads.
    if started_in_think && !content.contains("<think>") && content.contains("</think>") {
        content = format!("<think>{content}");
    }
    if preserve {
        return content.replace("<|im_end|>", "").trim().to_string();
    }

    let mut out = String::with_capacity(content.len());
    let mut rest = content.as_str();
    loop {
        let Some(open) = rest.find("<think>") else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..open]);
        let after_open = &rest[open + "<think>".len()..];
        let Some(close) = after_open.find("</think>") else {
            break;
        };
        rest = &after_open[close + "</think>".len()..];
    }
    out.replace("</think>", "")
        .replace("<|im_end|>", "")
        .trim()
        .to_string()
}

pub(crate) enum AssistantDelta {
    Content(String),
    Reasoning(String),
}

#[derive(Default)]
pub(crate) struct ThinkStreamFilter {
    in_think: bool,
    strip_next_leading_newline: bool,
}

impl ThinkStreamFilter {
    /// A filter for a stream that begins *inside* the think block — the chat
    /// templates open `<think>` in the generation prompt when thinking is enabled,
    /// so the model's first token is already reasoning and no opening marker will
    /// ever appear in the stream.
    /// The filter for a reply generated under `controls`: inside a think block
    /// from its first token when the template opened one, outside it when the
    /// template closed it (`closed_think`: thinking off, effort `none`). Taking
    /// either for every request sent a thinking-off reply out whole as
    /// reasoning, or a thinking reply's reasoning out as the answer.
    ///
    /// A model whose tokenizer has no `<think>` (`thinks == Some(false)`, e.g.
    /// Granite-Docling) never opens one: its reply is content whatever the
    /// request's thinking setting.
    pub(crate) fn for_controls(controls: &RequestGenerationControls, thinks: Option<bool>) -> Self {
        if !opens_think(controls, thinks) {
            Self::default()
        } else {
            Self::started_in_think()
        }
    }

    pub(crate) fn started_in_think() -> Self {
        Self {
            in_think: true,
            strip_next_leading_newline: false,
        }
    }

    pub(crate) fn observe(&mut self, text: &str, preserve: bool) -> Vec<AssistantDelta> {
        if preserve {
            let mut text = text.replace("<|im_end|>", "");
            // The stream began inside a think block the template opened, so the
            // opener never appears in it: emit it once, ahead of the first token.
            if self.in_think {
                self.in_think = false;
                text.insert_str(0, "<think>");
            }
            return (!text.is_empty())
                .then_some(AssistantDelta::Content(text))
                .into_iter()
                .collect();
        }

        let mut out = Vec::new();
        let mut rest = text.replace("<|im_end|>", "");
        loop {
            if self.in_think {
                if let Some(close) = rest.find("</think>") {
                    let reasoning = &rest[..close];
                    if !reasoning.is_empty() {
                        out.push(AssistantDelta::Reasoning(reasoning.to_string()));
                    }
                    rest = rest[close + "</think>".len()..].to_string();
                    self.in_think = false;
                    self.strip_next_leading_newline = true;
                    continue;
                }
                if !rest.is_empty() {
                    out.push(AssistantDelta::Reasoning(rest));
                }
                break;
            }

            if let Some(open) = rest.find("<think>") {
                let content = &rest[..open];
                if !content.is_empty() {
                    out.push(AssistantDelta::Content(content.to_string()));
                }
                rest = rest[open + "<think>".len()..].to_string();
                self.in_think = true;
                continue;
            }

            if self.strip_next_leading_newline {
                rest = rest.trim_start_matches('\n').to_string();
                self.strip_next_leading_newline = false;
            }
            rest = rest.replace("</think>", "");
            if !rest.is_empty() {
                out.push(AssistantDelta::Content(rest));
            }
            break;
        }
        out
    }
}

fn openai_chat_completion_delta_chunk_json(
    req_id: &str,
    created: u64,
    model: &str,
    field: &str,
    text: &str,
) -> Value {
    let mut delta = serde_json::Map::new();
    delta.insert("role".to_string(), json!("assistant"));
    delta.insert(field.to_string(), json!(text));
    json!({
        "id": format!("chatcmpl-{req_id}"),
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": null
        }]
    })
}

fn openai_chat_completion_tool_call_chunk_json(
    req_id: &str,
    created: u64,
    model: &str,
    index: usize,
    tool_call: &Value,
) -> Value {
    let mut call = tool_call.clone();
    if let Value::Object(map) = &mut call {
        map.insert("index".to_string(), json!(index));
    }
    json!({
        "id": format!("chatcmpl-{req_id}"),
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {
                "role": "assistant",
                "tool_calls": [call]
            },
            "finish_reason": null
        }]
    })
}

fn openai_chat_completion_finish_chunk_json(
    req_id: &str,
    created: u64,
    model: &str,
    finish_reason: &str,
) -> Value {
    json!({
        "id": format!("chatcmpl-{req_id}"),
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": finish_reason
        }]
    })
}

fn tools_present(tools: Option<&Value>) -> bool {
    match tools {
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Null) | None => false,
        Some(_) => true,
    }
}

fn estimated_prompt_tokens(messages: &[ChatMessage]) -> Vec<u32> {
    let mut tokens = Vec::new();
    for message in messages {
        if let Some(content) = &message.content {
            let text = content
                .as_str()
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| content.to_string());
            tokens.extend(text.as_bytes().iter().map(|b| u32::from(*b)));
        }
    }
    if tokens.is_empty() {
        tokens.push(0);
    }
    tokens
}

/// Build the scheduler's view of the current model.
///
/// `arch` is the tag the daemon reported on load ([`LoadedModelState::arch`]).
/// It must be threaded through: the scheduler classifies recurrent and
/// arena-private families from it to decide whether two sessions may share a
/// fused prefill batch, and with no tag it fails closed and disables batching.
fn scheduler_worker_key(
    model_path: &str,
    cfg: &HipfireConfig,
    arch: Option<String>,
) -> ModelWorkerKey {
    ModelWorkerKey {
        artifact_path: model_path.to_string(),
        artifact_digest: None,
        arch_id: arch.unwrap_or_else(|| "unknown".to_string()),
        quant_family: "unknown".to_string(),
        state_mode: cfg.kv_cache.clone(),
        max_seq_bucket: cfg.max_seq as usize,
        accelerator_kind: Some("hip".to_string()),
        device_id: Some("0".to_string()),
        feature_flags: vec!["rust-server".to_string(), "prefill-queue".to_string()],
    }
}

/// Unwinds a prefill-queue wait if the caller's future is dropped mid-loop.
///
/// Several routes await `wait_for_prefill_scheduler_turn` INLINE in the axum
/// handler — non-streaming `/v1/responses` and the sdapi text fallback — so a
/// client disconnect cancels the future between iterations. The spawned routes
/// (`/v1/chat/completions`) cancel cooperatively and are unaffected.
///
/// Without this the abandoned session stays queued, a later concurrent
/// `next_prefill_batch` selects it, and its id is inserted into
/// `selected_prefill_requests` with nothing left to remove it — the set grows for
/// the life of the process. `CancelWorkerOnDrop` already covers the engine side;
/// this covers the queue side.
struct PrefillWaitGuard {
    state: SharedState,
    req_id: String,
    armed: bool,
}

impl Drop for PrefillWaitGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        // Drop is sync and both maps are behind async mutexes, so hand the
        // cleanup to the runtime rather than blocking here.
        let state = self.state.clone();
        let req_id = std::mem::take(&mut self.req_id);
        tokio::spawn(async move {
            state.selected_prefill_requests.lock().await.remove(&req_id);
            state.prefill_scheduler.lock().await.cancel(&req_id);
        });
    }
}

pub(crate) async fn wait_for_prefill_scheduler_turn(
    state: &SharedState,
    req_id: &str,
    model_path: &str,
    messages: &[ChatMessage],
    priority: Option<i64>,
    owner: WorkloadOwner,
) -> Result<(), String> {
    let env = SchedulerPolicyEnv::from_pairs(std::env::vars());
    if !server_prefill_batch_enabled(&env) {
        return Ok(());
    }

    // Taken before `config` and released immediately — never hold both.
    let arch = state
        .loaded_models
        .lock()
        .await
        .get(model_path)
        .and_then(|loaded| loaded.arch.clone());
    let worker_key = {
        let cfg = state.config.lock().await;
        scheduler_worker_key(model_path, &cfg, arch)
    };
    let session = create_request_session_draft(CreateRequestSessionInput {
        id: req_id.to_string(),
        owner,
        worker_key,
        prompt_tokens: estimated_prompt_tokens(messages),
        cached_prefix_tokens: None,
        priority,
        state_kinds: vec!["kv".to_string()],
    });

    {
        let mut scheduler = state.prefill_scheduler.lock().await;
        scheduler.enqueue(session, now_ms())?;
    }
    state.prefill_notify.notify_waiters();

    // Armed from here: the session is queued and only this loop retires it.
    let mut guard = PrefillWaitGuard {
        state: state.clone(),
        req_id: req_id.to_string(),
        armed: true,
    };

    loop {
        {
            let mut selected = state.selected_prefill_requests.lock().await;
            if selected.remove(req_id) {
                guard.armed = false;
                return Ok(());
            }
        }

        {
            let _dispatch = state.prefill_dispatch.lock().await;
            {
                let mut selected = state.selected_prefill_requests.lock().await;
                if selected.remove(req_id) {
                    guard.armed = false;
                    return Ok(());
                }
            }

            let batch = {
                let mut scheduler = state.prefill_scheduler.lock().await;
                scheduler.next_prefill_batch(NextBatchInput { now_ms: now_ms() })
            };

            if let Some(batch) = batch {
                let mut selected = state.selected_prefill_requests.lock().await;
                for session in batch.sessions {
                    selected.insert(session.id);
                }
                state.prefill_notify.notify_waiters();
                continue;
            }
        }

        tokio::select! {
            _ = state.prefill_notify.notified() => {}
            _ = tokio::time::sleep(Duration::from_millis(2)) => {}
        }
    }
}

pub(crate) async fn execute_blocking_chat(
    state: SharedState,
    body: ChatRequest,
) -> Result<BlockingChatResult, Value> {
    execute_blocking_chat_owned(state, body, WorkloadOwner::default()).await
}

pub(crate) async fn execute_blocking_chat_owned(
    state: SharedState,
    body: ChatRequest,
    owner: WorkloadOwner,
) -> Result<BlockingChatResult, Value> {
    match execute_blocking_chat_cancellable(state, body, owner, || false).await? {
        Some(result) => Ok(result),
        None => Err(json!({"error": {"message": "request cancelled", "type": "server_error"}})),
    }
}

pub(crate) async fn execute_blocking_chat_for_principal(
    state: SharedState,
    body: ChatRequest,
    principal: &hipfire_auth::RequestPrincipal,
    accounting: &crate::accounting::RequestAccounting,
) -> Result<BlockingChatResult, Value> {
    let result =
        execute_blocking_chat_owned(state, body, scheduler_owner_from_principal(principal)).await?;
    report_done_usage(accounting, &result.done);
    Ok(result)
}

/// Sends the worker a cooperative cancel (SIGUSR1) if dropped while armed.
///
/// A client disconnect drops the whole request future, so the `Ok(None)` cancel
/// path below never runs — nothing would tell the worker to stop. Drop can't
/// await, so it signals and leaves the drain to the next request (which skips
/// the abandoned request's frames by id).
struct CancelWorkerOnDrop(Option<u32>);

impl CancelWorkerOnDrop {
    fn disarm(mut self) {
        self.0 = None;
    }
}

impl Drop for CancelWorkerOnDrop {
    fn drop(&mut self) {
        if let Some(pid) = self.0 {
            let _ = hipfire_daemon_adapter::signal_worker_cancel(pid);
        }
    }
}

/// Concurrency at or above which a drafter-loaded model takes the batch path instead of
/// the speculative one. Measured crossover is between 4 and 6 (see the table at the route
/// decision); 5 sits on it. `HIPFIRE_QWEN35_BATCH_SPEC_THRESHOLD` overrides.
///
/// The number is hardware- and drafter-specific — it is where speculation's wasted draft
/// compute stops being absorbable — so it is a knob, not a constant to trust elsewhere.
/// The arch's own threshold (`ContinuousBatching::spec_batch_threshold`) wins over
/// the default; the env knob, when set, wins over both, for measuring a crossover.
fn spec_batch_threshold(arch: Option<&str>) -> usize {
    std::env::var("HIPFIRE_QWEN35_BATCH_SPEC_THRESHOLD")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|n| *n >= 1)
        .or_else(|| crate::batch_runner::arch_spec_batch_threshold(arch))
        .unwrap_or(5)
}

/// Decrements the in-flight text counter however the request leaves — including the
/// early returns for scheduler admission failure and client cancellation, which is why
/// this is a guard rather than a decrement at the end of the happy path.
pub(crate) struct InflightGuard(SharedState);

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.0
            .text_inflight
            .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether this request takes the continuous-batching path, plus the in-flight
/// guard that keeps it counted until the caller drops it (the end of the request,
/// streamed or not). Streamed and non-streamed requests share one count, so the
/// spec/batch threshold sees every text request in flight.
pub(crate) fn batch_route(
    state: &SharedState,
    loaded: &LoadedModelContext,
    body: &ChatRequest,
    stop: Option<&Vec<String>>,
    has_image: bool,
    req_id: &str,
) -> (bool, InflightGuard) {
    // Continuous-batching path: hand the request to the batch runner (which owns
    // the engine and fuses concurrent same-model requests) and await its streamed
    // tokens, instead of taking the engine per-request. Gated by the flag that
    // spawns the runner AND by batch-eligibility (arch declares ContinuousBatching
    // + runtime envelope) — ineligible models fall through to the legacy path.
    let __bt_enabled =
        server_prefill_batch_enabled(&SchedulerPolicyEnv::from_pairs(std::env::vars()));
    let __bt_elig =
        crate::batch_runner::batch_eligible(loaded.arch.as_deref(), loaded.batch_prefill_capable);
    // Batching and speculation are mutually exclusive per request, because speculation
    // lives on the legacy path and the batched path never speculates. Which wins depends
    // on concurrency, and measurably crosses over:
    //
    //   N        1     2     3     4     6     8     (s/request, 9B, 60-token replies)
    //   batch  4.60  4.23  3.47  2.92  2.44  2.38
    //   spec   2.08  2.06  2.06  2.47  2.59  2.66
    //
    // Speculation is nearly free while the GPU is idle and gets worse as it saturates —
    // rejected draft tokens are wasted compute that a busy GPU cannot absorb. Batching is
    // the reverse. They cross between 4 and 6, so a drafter-loaded model keeps its drafter
    // below the threshold and takes the batch path at or above it.
    let inflight = state
        .text_inflight
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        + 1;
    let guard = InflightGuard(std::sync::Arc::clone(state));
    let __bt_spec =
        loaded.has_draft_model && inflight < spec_batch_threshold(loaded.arch.as_deref());
    if std::env::var("HIPFIRE_DEBUG_BATCH_ROUTE").as_deref() == Ok("1") {
        eprintln!(
            "[batch-route] enabled={__bt_enabled} eligible={__bt_elig} arch={:?} capable={:?} \
             drafter={} inflight={inflight} -> {}",
            loaded.arch,
            loaded.batch_prefill_capable,
            loaded.has_draft_model,
            if __bt_enabled && __bt_elig && !__bt_spec {
                "BATCH"
            } else {
                "legacy"
            }
        );
    }
    // The batched path decodes greedily and carries none of these; a request that
    // asks for one goes to the legacy path rather than having it silently ignored.
    let has_stop = stop.is_some_and(|s| !s.is_empty());
    let __bt_unhonoured = batch_unhonoured(
        body,
        has_stop,
        has_image,
        crate::batch_runner::arch_batch_samples(loaded.arch.as_deref()),
    );
    if let Some(reason) = __bt_unhonoured.filter(|_| __bt_enabled && __bt_elig && !__bt_spec) {
        tracing::info!(request_id = %req_id, "taking the legacy path: the batched path cannot honour {reason}");
    }
    (
        __bt_enabled && __bt_elig && !__bt_spec && __bt_unhonoured.is_none(),
        guard,
    )
}

/// Register a request with the batch runner and admit it through the work
/// scheduler. Tokens arrive on the returned channel.
pub(crate) async fn submit_batch_job(
    state: &SharedState,
    body: &ChatRequest,
    model_arg: &str,
    loaded: &LoadedModelContext,
    req_id: &str,
    request_max_tokens: u32,
    owner: WorkloadOwner,
) -> Result<(RequestGenerationControls, crate::batch_runner::BatchRx), String> {
    let (controls, sampling) = {
        let cfg = state.config.lock().await;
        let resolved = cfg.resolve_for_model(model_arg);
        // Resolved as the legacy path resolves them; the route only admitted a
        // sampled request here if the arch's batched decode samples.
        let sampling = wants_sampling(body).then(|| {
            let p = GenerationSamplingPolicy::from_defaults(
                resolved.temperature,
                resolved.top_p,
                resolved.repeat_penalty,
                resolved.max_tokens,
                body.temperature,
                body.top_p,
                body.top_k,
                body.repeat_penalty,
                None,
            );
            hipfire_generate::BatchSampling {
                temperature: p.temperature as f32,
                // Unset stays unset: the daemon fills the legacy defaults.
                top_p: body.top_p.map(|v| v as f32),
                top_k: p.top_k,
                repeat_penalty: p.repeat_penalty.unwrap_or(1.0) as f32,
                presence_penalty: body.presence_penalty.unwrap_or(0.0).max(0.0) as f32,
                frequency_penalty: body.frequency_penalty.unwrap_or(0.0).max(0.0) as f32,
                seed: body.seed,
            }
        });
        let controls = request_generation_controls(
            &resolved,
            body.chat_template_kwargs.as_ref(),
            body.reasoning_effort.as_deref(),
            body.reasoning.as_ref(),
            body.presence_penalty,
            body.frequency_penalty,
        );
        (controls, sampling)
    };
    let assistant_prefix = controls
        .assistant_prefix
        .clone()
        .unwrap_or_else(|| "plain".to_string());
    // `controls.max_think_tokens` already encodes the batch-prefill daemon's
    // `enable_thinking = (max_think_tokens != 1)` convention: it is Some(1)
    // when thinking is disabled and Some(budget)/None otherwise. Pass it
    // through unchanged (None → 0, which the daemon reads as thinking-on).
    let max_think_tokens: u32 = controls.max_think_tokens.unwrap_or(0);
    let messages_history =
        serde_json::to_value(chat_messages_to_prompt_messages(&body.messages)).ok();
    let spec = crate::batch_runner::SessionSpec {
        id: req_id.to_string(),
        prompt: last_user_text(&body.messages),
        messages_history,
        system_prompt: body.system.clone(),
        state_kinds: vec!["attention_kv".to_string(), "deltanet_recurrent".to_string()],
        assistant_prefix,
        policy: crate::batch_runner::GenerationPolicy {
            max_tokens: request_max_tokens as usize,
            max_think_tokens,
            ignore_eos: body.ignore_eos.unwrap_or(false),
            sampling,
        },
        tools: body.tools.clone(),
        solo: body.deterministic.unwrap_or(false),
        // Matched on the batched text by the runner; the route already
        // rejected a malformed `stop` before routing here.
        stop: crate::batch_runner::StopCut::new(
            normalize_stop_sequences(body.stop.as_ref())
                .ok()
                .flatten()
                .as_ref(),
        ),
    };
    let solo = spec.solo;
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let worker_key_id = loaded.worker_key_id.clone().unwrap_or_default();
    // Register the pending request first so the runner can always resolve a
    // granted lease's workload ids back to their session inputs + channel.
    {
        let mut inbox = state.batch_inbox.lock().await;
        inbox.insert(
            req_id.to_string(),
            crate::batch_runner::ScheduledJob::Text(crate::batch_runner::PendingRequest {
                spec,
                worker_key_id: worker_key_id.clone(),
                tx,
                resume_position: None,
            }),
        );
    }
    // Admit through the ContinuousWorkScheduler (the batch runner's front-end):
    // same worker key = microbatch-compatible, up to the batch max. On backpressure
    // or duplicate id, unregister and surface the error.
    let (microbatch_key, microbatch_max) =
        crate::batch_runner::text_microbatch(&worker_key_id, req_id, solo);
    let workload = hipfire_scheduler::WorkloadSpec::microbatchable(
        req_id.to_string(),
        hipfire_scheduler::WorkloadClass::TokenPrefill,
        hipfire_scheduler::clamp_scheduler_priority(body.priority.unwrap_or(64)),
        now_ms(),
        hipfire_scheduler::WorkloadResources::default(),
        microbatch_key,
        microbatch_max,
    )
    .with_owner(owner);
    if let Err(e) = state.work_scheduler.lock().await.enqueue(workload) {
        state.batch_inbox.lock().await.remove(req_id);
        return Err(format!("scheduler admission: {e}"));
    }
    state.prefill_notify.notify_waiters();
    Ok((
        controls,
        crate::batch_runner::BatchRx::new(rx, state.clone(), req_id.to_string()),
    ))
}

/// The `DoneEvent` for a request the batch runner served. The runner counts
/// committed tokens; `fallback_tokens` covers a Done that carries none.
pub(crate) fn batched_done_event(
    req_id: &str,
    done_json: Value,
    finish_reason: String,
    first_token: Option<Duration>,
    elapsed: Duration,
    fallback_tokens: u32,
) -> hipfire_generate::DoneEvent {
    let token_count = done_json
        .get("completion_tokens")
        .and_then(Value::as_u64)
        .map_or(fallback_tokens, |n| n as u32);
    let prompt_tokens = done_json
        .get("prompt_tokens")
        .and_then(Value::as_u64)
        .map(|n| n as u32);
    // The prompt length and how much of it a cached prefix covered, as the
    // usage builders read them.
    let extra = ["prompt_tokens", "cached_tokens"]
        .into_iter()
        .filter_map(|k| done_json.get(k).map(|v| (k.to_string(), v.clone())))
        .collect();
    let (tok_s, decode_tok_s, ttft_ms) = batched_timings(first_token, elapsed, token_count);
    hipfire_generate::DoneEvent {
        id: req_id.to_string(),
        tokens: token_count,
        tok_s,
        prefill_tokens: prompt_tokens,
        prefill_ms: None,
        prefill_tok_s: None,
        decode_tok_s,
        ttft_ms,
        finish_reason: Some(finish_reason),
        response_id: None,
        extra,
    }
}

async fn execute_blocking_chat_cancellable<F>(
    state: SharedState,
    body: ChatRequest,
    owner: WorkloadOwner,
    mut should_cancel: F,
) -> Result<Option<BlockingChatResult>, Value>
where
    F: FnMut() -> bool,
{
    let req_id = body
        .request_id
        .clone()
        .unwrap_or_else(|| Uuid::new_v4().to_string());
    let created = now_unix_seconds();

    let model_arg = crate::model::discovery::request_model(&state, body.model.as_ref()).await;

    let Some(model_arg) = model_arg else {
        return Err(
            json!({"error": {"message": "no model specified", "type": "invalid_request_error"}}),
        );
    };
    maybe_log_debug_chat_request(&req_id, &model_arg, false, &body);
    let preserve_thinking = preserve_thinking(&body);
    let stop = match normalize_stop_sequences(body.stop.as_ref()) {
        Ok(stop) => stop,
        Err(message) => {
            return Err(json!({"error": {"message": message, "type": "invalid_request_error"}}));
        }
    };
    let image_base64 = match extract_request_image_base64(&body.messages) {
        Ok(image_base64) => image_base64,
        Err(message) => {
            return Err(json!({"error": {"message": message, "type": "invalid_request_error"}}));
        }
    };
    let (request_max_tokens, required_max_seq) = {
        let cfg = state.config.lock().await;
        request_budget(&cfg, &model_arg, body.max_tokens, image_base64.is_some())
    };

    let loaded = match ensure_model_loaded(&state, &model_arg, required_max_seq).await {
        Ok(loaded) => loaded,
        Err(e) => return Err(crate::routes::responses::load_error_body(&e)),
    };

    let (__bt_take, _inflight_guard) = batch_route(
        &state,
        &loaded,
        &body,
        stop.as_ref(),
        image_base64.is_some(),
        &req_id,
    );
    if __bt_take {
        let (controls, mut rx) = submit_batch_job(
            &state,
            &body,
            &model_arg,
            &loaded,
            &req_id,
            request_max_tokens,
            owner.clone(),
        )
        .await
        .map_err(|e| json!({"error": {"message": e, "type": "server_error"}}))?;

        let mut text = String::new();
        let mut finish_reason = "stop".to_string();
        let mut done_json = Value::Null;
        let admitted = std::time::Instant::now();
        let mut first_token: Option<std::time::Instant> = None;
        loop {
            if should_cancel() {
                state.batch_inbox.lock().await.remove(&req_id);
                return Ok(None);
            }
            match rx.recv().await {
                Some(crate::batch_runner::BatchEvent::Token(t)) => {
                    first_token.get_or_insert_with(std::time::Instant::now);
                    text.push_str(&t)
                }
                Some(crate::batch_runner::BatchEvent::Done(done)) => {
                    finish_reason = done
                        .get("finish_reason")
                        .and_then(|v| v.as_str())
                        .unwrap_or("stop")
                        .to_string();
                    done_json = done;
                    break;
                }
                Some(crate::batch_runner::BatchEvent::Error(kind, e)) => {
                    return Err(crate::routes::responses::fail_body(kind, &e));
                }
                None => break,
            }
        }
        let done = batched_done_event(
            &req_id,
            done_json,
            finish_reason.clone(),
            first_token.map(|f| f.duration_since(admitted)),
            admitted.elapsed(),
            text.split_whitespace().count() as u32,
        );
        let opened_think = opens_think(&controls, loaded.thinks);
        let reasoning = reasoning_of(
            &text,
            preserve_thinking,
            opened_think,
            Some(finish_reason.as_str()),
        );
        let final_text = if !preserve_thinking
            && cut_off_in_think(&text, opened_think, Some(finish_reason.as_str()))
        {
            String::new()
        } else {
            strip_visible_thinking(text, preserve_thinking, true)
        };
        // The daemon's batch decode returns text only, so parse calls the way the
        // legacy path does when the daemon hands it none.
        let (final_text, tool_calls) =
            parse_inline_tool_calls(&final_text, &req_id, body.tools.as_ref());
        return Ok(Some(BlockingChatResult {
            req_id,
            created,
            model: model_arg,
            text: hipfire_model::tokenizer::unmark_literal(&final_text).into_owned(),
            marked: final_text,
            done,
            tool_calls,
            request_max_tokens,
            opened_think,
            reasoning,
        }));
    }

    if let Err(e) = wait_for_prefill_scheduler_turn(
        &state,
        &req_id,
        &loaded.model_path,
        &body.messages,
        body.priority,
        owner,
    )
    .await
    {
        return Err(json!({"error": {"message": e, "type": "server_error"}}));
    }

    let (gen_req, opened_think) = {
        let cfg = state.config.lock().await;
        let resolved = cfg.resolve_for_model(&model_arg);
        let controls = request_generation_controls(
            &resolved,
            body.chat_template_kwargs.as_ref(),
            body.reasoning_effort.as_deref(),
            body.reasoning.as_ref(),
            body.presence_penalty,
            body.frequency_penalty,
        );
        let opened_think = opens_think(&controls, loaded.thinks);
        let mut req = generate_request_from_chat(
            req_id.clone(),
            &body.messages,
            GenerationSamplingPolicy::from_defaults(
                resolved.temperature,
                resolved.top_p,
                resolved.repeat_penalty,
                resolved.max_tokens,
                body.temperature,
                body.top_p,
                body.top_k,
                body.repeat_penalty,
                Some(request_max_tokens),
            ),
            loaded.worker_key_id,
            body.tools.clone(),
            body.system,
            stop,
            image_base64,
            controls,
        );
        req.ignore_eos = body.ignore_eos.unwrap_or(false);
        req.seed = body.seed;
        (req, opened_think)
    };

    let mut engine_guard = state.lock_engine().await;
    // Borrow the engine, never move it out: a client disconnect drops this whole
    // future (axum cancels the handler task, and `/v1/responses` awaits us
    // inline rather than on a spawned task), and an owned `DaemonEngine` would
    // be dropped with it — `kill_on_drop` SIGKILLs the inference worker, taking
    // the loaded model and every other in-flight request down silently. Borrowed,
    // the engine stays in `AppState` and a dropped future only releases the lock.
    let engine = match engine_guard.as_mut() {
        Some(e) => e,
        None => {
            return Err(crate::routes::responses::fail_body(
                crate::batch_runner::FailKind::Unavailable,
                "daemon not running",
            ))
        }
    };

    if !loaded.cache_capable {
        if let Err(e) = engine.reset().await {
            return Err(legacy_failure(engine.worker_alive(), &e.to_string()));
        }
    }

    let mut raw_text = String::new();
    let mut raw_tool_calls = Vec::new();
    // Captured before the move so a client disconnect can cooperatively cancel
    // this exact request in the worker (SIGUSR1 + drain) instead of SIGKILL.
    let gen_req_id = gen_req.id.clone();
    let cancel_on_drop = CancelWorkerOnDrop(engine.worker_pid());
    let result = engine
        .generate_streaming_events_controlled(gen_req, |event| {
            if should_cancel() {
                return GenerateStreamControl::Cancel;
            }
            match event {
                GenerateStreamEvent::Token(token) => raw_text.push_str(&token),
                GenerateStreamEvent::ToolCalls(calls) => raw_tool_calls.extend(calls),
                GenerateStreamEvent::PrefillProgress { .. } => {}
            }
            GenerateStreamControl::Continue
        })
        .await;
    // Past the await: every arm below either finishes or cancels explicitly.
    cancel_on_drop.disarm();

    match result {
        Ok(Some(done)) => {
            let raw_reply = raw_text.clone();
            let reasoning = reasoning_of(
                &raw_text,
                preserve_thinking,
                opened_think,
                done.finish_reason.as_deref(),
            );
            let mut text = if !preserve_thinking
                && cut_off_in_think(&raw_text, opened_think, done.finish_reason.as_deref())
            {
                String::new()
            } else {
                strip_visible_thinking(raw_text, preserve_thinking, true)
            };
            let mut tool_calls = daemon_tool_calls_to_openai(raw_tool_calls, &req_id);
            if tool_calls.is_empty() {
                let (content, parsed) =
                    parse_inline_tool_calls(&text, &req_id, body.tools.as_ref());
                text = content;
                tool_calls = parsed;
            } else if let Some((before, _)) = text.split_once("<tool_call>") {
                text = before.trim().to_string();
            }
            maybe_log_debug_chat_reply(&req_id, &model_arg, false, &raw_reply, &tool_calls, &done);
            Ok(Some(BlockingChatResult {
                req_id,
                created,
                model: model_arg,
                marked: text.clone(),
                text,
                done,
                tool_calls,
                request_max_tokens,
                opened_think,
                reasoning,
            }))
        }
        Ok(None) => {
            // Client disconnected mid-generation. Cooperatively cancel the
            // worker's in-flight generation (SIGUSR1 + drain) and keep the
            // worker + loaded model resident for reuse. Only fall back to
            // discarding the engine (old SIGKILL-on-drop) if the cancel/drain
            // fails, since unread events would corrupt the next request.
            let drained = engine.abort_and_drain(&gen_req_id).await;
            match drained {
                Ok(()) => {
                    tracing::info!(request_id = %req_id, "non-stream client disconnected; cancelled generation, worker retained");
                }
                Err(e) => {
                    tracing::warn!(request_id = %req_id, error = %e, "non-stream cancel/drain failed; dropping daemon");
                    *engine_guard = None;
                    clear_loaded_model_state_for_failed_daemon(&state).await;
                }
            }
            Ok(None)
        }
        Err(e) => Err(legacy_failure(engine.worker_alive(), &e.to_string())),
    }
}

/// The error body for a failure on the non-batched path, typed as the batch runner
/// types its own (`fail_body`): a worker that is gone is 503 + Retry-After (it
/// respawns: retry), a request that does not fit the loaded context is 400
/// `context_length_exceeded` (never retry), anything else 500. This path answered
/// 500 for all three, so a client could not tell "wait" from "give up".
fn legacy_failure(worker_alive: bool, message: &str) -> Value {
    use crate::batch_runner::FailKind;
    let kind = if !worker_alive {
        FailKind::Unavailable
    } else if message.contains("exceeds loaded KV budget") {
        FailKind::ContextLength
    } else {
        FailKind::Server
    };
    crate::routes::responses::fail_body(kind, message)
}

fn blocking_chat_response_json(result: Result<BlockingChatResult, Value>) -> Value {
    match result {
        Ok(result) => result.response_json(),
        Err(e) => e,
    }
}

/// How long the buffered chat response waits for its outcome before it must
/// commit to a streamed `200` and hold the connection open with heartbeats.
const BLOCKING_CHAT_HEARTBEAT: Duration = Duration::from_secs(10);

fn blocking_chat_body(status: StatusCode, bytes: Vec<u8>) -> Response {
    let mut builder = Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CACHE_CONTROL, "no-cache");
    if status == StatusCode::SERVICE_UNAVAILABLE {
        builder = builder.header(header::RETRY_AFTER, crate::routes::responses::RETRY_AFTER_S);
    }
    builder
        .body(Body::from(bytes))
        .unwrap_or_else(|_| Response::new(Body::from("{}")))
}

async fn blocking_chat(
    state: SharedState,
    body: ChatRequest,
    owner: WorkloadOwner,
    accounting: Option<crate::accounting::RequestAccounting>,
) -> Response {
    if let Some((status, error)) = blocking_chat_preflight_error(&state, &body).await {
        return (status, Json(error)).into_response();
    }

    let (tx, mut rx) = mpsc::channel::<(StatusCode, Vec<u8>)>(1);
    tokio::spawn(async move {
        match execute_blocking_chat_cancellable(state, body, owner, || tx.is_closed()).await {
            Ok(Some(result)) => {
                if let Some(accounting) = &accounting {
                    report_done_usage(accounting, &result.done);
                }
                let payload = blocking_chat_response_json(Ok(result));
                if let Ok(bytes) = serde_json::to_vec(&payload) {
                    let _ = tx.send((StatusCode::OK, bytes)).await;
                }
            }
            Ok(None) => {}
            Err(error) => {
                let status = crate::routes::responses::error_status(&error);
                let payload = blocking_chat_response_json(Err(error));
                if let Ok(bytes) = serde_json::to_vec(&payload) {
                    let _ = tx.send((status, bytes)).await;
                }
            }
        }
    });

    // The status code is committed the moment a streamed body starts, which is why
    // failures used to come back as `200` with an error object (issue #387). Wait out
    // one heartbeat period first: admission, load and allocation failures all land in
    // milliseconds, so they get a real 4xx/5xx. Only work that outlives the grace
    // period falls back to the streamed 200 the heartbeat requires.
    match tokio::time::timeout(BLOCKING_CHAT_HEARTBEAT, rx.recv()).await {
        Ok(Some((status, bytes))) => return blocking_chat_body(status, bytes),
        // Cancelled before anything was produced; nothing to report.
        Ok(None) => return blocking_chat_body(StatusCode::OK, Vec::new()),
        Err(_) => {}
    }

    let stream = async_stream::stream! {
        let mut heartbeat = tokio::time::interval(BLOCKING_CHAT_HEARTBEAT);
        loop {
            tokio::select! {
                result = rx.recv() => {
                    if let Some((_, bytes)) = result {
                        yield Ok::<Bytes, Infallible>(Bytes::from(bytes));
                    }
                    break;
                }
                _ = heartbeat.tick() => {
                    yield Ok::<Bytes, Infallible>(Bytes::from_static(b" "));
                }
            }
        }
    };

    Response::builder()
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| Response::new(Body::from("{}")))
}

/// A document-conversion model (Granite-Docling) reads a page image; asked
/// without one it invents a page. Refuse that before loading anything.
async fn document_model_without_image(
    state: &SharedState,
    body: &ChatRequest,
) -> Option<(StatusCode, Value)> {
    let model_arg = crate::model::discovery::request_model(state, body.model.as_ref()).await?;
    let path = find_model(
        &model_arg,
        &state.models_dir,
        state.models_network_dir.as_deref(),
    )?;
    let kind = hipfire_archs::artifact_kind_of_file(&path)?;
    if kind != hipfire_archs::ArtifactKind::DocumentConvert
        || matches!(extract_request_image_base64(&body.messages), Ok(Some(_)))
    {
        return None;
    }
    Some((
        StatusCode::BAD_REQUEST,
        json!({"error": {
            "message": format!(
                "{model_arg} converts document pages: send the page as an image_url content part"
            ),
            "type": "invalid_request_error",
            "code": "image_required"
        }}),
    ))
}

async fn blocking_chat_preflight_error(
    state: &SharedState,
    body: &ChatRequest,
) -> Option<(StatusCode, Value)> {
    let model_arg = crate::model::discovery::request_model(state, body.model.as_ref()).await;
    let Some(model_arg) = model_arg else {
        return Some((
            StatusCode::BAD_REQUEST,
            json!({"error": {"message": "no model specified", "type": "invalid_request_error"}}),
        ));
    };
    if let Err(message) = normalize_stop_sequences(body.stop.as_ref()) {
        return Some((
            StatusCode::BAD_REQUEST,
            json!({"error": {"message": message, "type": "invalid_request_error"}}),
        ));
    }
    if let Err(message) = extract_request_image_base64(&body.messages) {
        return Some((
            StatusCode::BAD_REQUEST,
            json!({"error": {"message": message, "type": "invalid_request_error"}}),
        ));
    }
    if find_model(
        &model_arg,
        &state.models_dir,
        state.models_network_dir.as_deref(),
    )
    .is_none()
    {
        return Some((
            StatusCode::NOT_FOUND,
            json!({"error": {"message": format!("model not found: {model_arg}"), "type": "invalid_request_error"}}),
        ));
    }
    None
}

#[allow(dead_code)]
async fn blocking_chat_buffered_for_tests(state: SharedState, body: ChatRequest) -> Response {
    match execute_blocking_chat(state, body).await {
        Ok(result) => Json(result.response_json()).into_response(),
        Err(e) => crate::routes::responses::error_response(e),
    }
}

async fn stream_chat(
    state: SharedState,
    body: ChatRequest,
    owner: WorkloadOwner,
    accounting: Option<crate::accounting::RequestAccounting>,
) -> impl IntoResponse {
    let (tx, mut rx) = mpsc::channel::<Result<Event, Infallible>>(64);

    tokio::spawn(async move {
        let req_id = body
            .request_id
            .clone()
            .unwrap_or_else(|| Uuid::new_v4().to_string());
        let created = now_unix_seconds();

        let model_arg = crate::model::discovery::request_model(&state, body.model.as_ref()).await;

        let model_arg = match model_arg {
            Some(m) => m,
            None => {
                let ev = sse_error("no model specified");
                let _ = tx.send(Ok(ev)).await;
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                return;
            }
        };
        maybe_log_debug_chat_request(&req_id, &model_arg, true, &body);
        let preserve_thinking = preserve_thinking(&body);
        let include_usage = include_stream_usage(&body);
        let include_timings = include_stream_timings(&body);
        let mut live = LiveTimings::start();
        let has_tools = tools_present(body.tools.as_ref());
        let stop = match normalize_stop_sequences(body.stop.as_ref()) {
            Ok(stop) => stop,
            Err(message) => {
                let _ = tx.send(Ok(sse_error(&message))).await;
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                return;
            }
        };
        let image_base64 = match extract_request_image_base64(&body.messages) {
            Ok(image_base64) => image_base64,
            Err(message) => {
                let _ = tx.send(Ok(sse_error(&message))).await;
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                return;
            }
        };
        let (request_max_tokens, required_max_seq) = {
            let cfg = state.config.lock().await;
            request_budget(&cfg, &model_arg, body.max_tokens, image_base64.is_some())
        };

        let loaded = match ensure_model_loaded(&state, &model_arg, required_max_seq).await {
            Ok(loaded) => loaded,
            Err(e) => {
                let _ = tx.send(Ok(sse_error(&e))).await;
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                return;
            }
        };

        let (bt_take, _inflight_guard) = batch_route(
            &state,
            &loaded,
            &body,
            stop.as_ref(),
            image_base64.is_some(),
            &req_id,
        );
        // ponytail: a streamed request with tools stays on the legacy path (the
        // batched stream does not parse tool calls); route it here if agents
        // stream tools under load.
        if bt_take && !has_tools {
            let (controls, mut rx) = match submit_batch_job(
                &state,
                &body,
                &model_arg,
                &loaded,
                &req_id,
                request_max_tokens,
                owner.clone(),
            )
            .await
            {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx.send(Ok(sse_error(&e))).await;
                    let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                    return;
                }
            };
            let mut think_filter = ThinkStreamFilter::for_controls(&controls, loaded.thinks);
            let admitted = std::time::Instant::now();
            let mut first_token: Option<std::time::Instant> = None;
            let (mut n_tokens, mut finish_reason, mut done_json) =
                (0u32, "stop".to_string(), Value::Null);
            loop {
                // Select on the client too: queued, no token arrives to notice it.
                let event = tokio::select! {
                    e = rx.recv() => e,
                    _ = tx.closed() => return,
                };
                match event {
                    Some(crate::batch_runner::BatchEvent::Token(t)) => {
                        if tx.is_closed() {
                            state.batch_inbox.lock().await.remove(&req_id);
                            return;
                        }
                        first_token.get_or_insert_with(std::time::Instant::now);
                        live.token();
                        n_tokens += 1;
                        for delta in think_filter.observe(&t, preserve_thinking) {
                            let (field, text) = match &delta {
                                AssistantDelta::Content(t) => ("content", t),
                                AssistantDelta::Reasoning(t) => ("reasoning_content", t),
                            };
                            let mut chunk = openai_chat_completion_delta_chunk_json(
                                &req_id, created, &model_arg, field, text,
                            );
                            if include_timings {
                                chunk["timings"] = live.chunk_json();
                            }
                            let _ = tx.send(Ok(Event::default().data(chunk.to_string()))).await;
                        }
                    }
                    Some(crate::batch_runner::BatchEvent::Done(done)) => {
                        if let Some(r) = done.get("finish_reason").and_then(|v| v.as_str()) {
                            finish_reason = r.to_string();
                        }
                        done_json = done;
                        break;
                    }
                    Some(crate::batch_runner::BatchEvent::Error(_, e)) => {
                        let _ = tx.send(Ok(sse_error(&e))).await;
                        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                        return;
                    }
                    None => break,
                }
            }
            let done = batched_done_event(
                &req_id,
                done_json,
                finish_reason,
                first_token.map(|f| f.duration_since(admitted)),
                admitted.elapsed(),
                n_tokens,
            );
            if let Some(accounting) = &accounting {
                report_done_usage(accounting, &done);
            }
            let mut chunk = openai_chat_completion_done_chunk_json(&req_id, &model_arg, &done);
            chunk["created"] = json!(created);
            if include_usage {
                chunk["usage"] = openai_usage_json(&done);
            }
            chunk["timings"] = openai_timings_json(&done);
            let _ = tx.send(Ok(Event::default().data(chunk.to_string()))).await;
            let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
            return;
        }

        if let Err(e) = wait_for_prefill_scheduler_turn(
            &state,
            &req_id,
            &loaded.model_path,
            &body.messages,
            body.priority,
            owner,
        )
        .await
        {
            let _ = tx.send(Ok(sse_error(&e))).await;
            let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
            return;
        }

        let (gen_req, think_filter) = {
            let cfg = state.config.lock().await;
            let resolved = cfg.resolve_for_model(&model_arg);
            let controls = request_generation_controls(
                &resolved,
                body.chat_template_kwargs.as_ref(),
                body.reasoning_effort.as_deref(),
                body.reasoning.as_ref(),
                body.presence_penalty,
                body.frequency_penalty,
            );
            let think_filter = ThinkStreamFilter::for_controls(&controls, loaded.thinks);
            (
                generate_request_from_chat(
                    req_id.clone(),
                    &body.messages,
                    GenerationSamplingPolicy::from_defaults(
                        resolved.temperature,
                        resolved.top_p,
                        resolved.repeat_penalty,
                        resolved.max_tokens,
                        body.temperature,
                        body.top_p,
                        body.top_k,
                        body.repeat_penalty,
                        Some(request_max_tokens),
                    ),
                    loaded.worker_key_id,
                    body.tools.clone(),
                    body.system,
                    stop,
                    image_base64,
                    controls,
                ),
                think_filter,
            )
        };
        let gen_req = GenerateTextRequest {
            ignore_eos: body.ignore_eos.unwrap_or(false),
            seed: body.seed,
            ..gen_req
        };

        let req_id_cb = req_id.clone();
        let created_cb = created;
        let model_cb = model_arg.clone();
        let tx_cb = tx.clone();
        let mut think_filter = think_filter;
        let mut accumulated_tool_text = String::new();
        let mut debug_raw_text = String::new();
        let mut debug_structured_tool_calls = Vec::new();
        let mut structured_tool_calls_emitted = false;
        let mut next_tool_call_index = 0usize;

        let mut engine_guard = state.lock_engine().await;
        let mut engine = match engine_guard.take() {
            Some(e) => e,
            None => {
                let _ = tx.send(Ok(sse_error("daemon not running"))).await;
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                return;
            }
        };

        if !loaded.cache_capable {
            if let Err(e) = engine.reset().await {
                *engine_guard = Some(engine);
                let _ = tx.send(Ok(sse_error(&e.to_string()))).await;
                let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
                return;
            }
        }

        // Captured before the move so a client disconnect can cooperatively
        // cancel this exact request in the worker (SIGUSR1 + drain).
        let gen_req_id = gen_req.id.clone();
        let result = engine
            .generate_streaming_events_controlled(gen_req, |event| match event {
                GenerateStreamEvent::PrefillProgress { done, total, ms } => {
                    if include_timings {
                        let chunk = live.progress_chunk(
                            &req_id_cb,
                            created_cb,
                            &model_cb,
                            (done, total, ms),
                        );
                        if let Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) =
                            tx_cb.try_send(Ok(Event::default().data(chunk.to_string())))
                        {
                            return GenerateStreamControl::Cancel;
                        }
                    }
                    GenerateStreamControl::Continue
                }
                GenerateStreamEvent::Token(token) => {
                    if tx_cb.is_closed() {
                        return GenerateStreamControl::Cancel;
                    }
                    live.token();
                    debug_raw_text.push_str(&token);
                    if has_tools {
                        accumulated_tool_text.push_str(&token);
                        return GenerateStreamControl::Continue;
                    }
                    for delta in think_filter.observe(&token, preserve_thinking) {
                        let mut chunk = match delta {
                            AssistantDelta::Content(text) => {
                                openai_chat_completion_delta_chunk_json(
                                    &req_id_cb, created_cb, &model_cb, "content", &text,
                                )
                            }
                            AssistantDelta::Reasoning(text) => {
                                openai_chat_completion_delta_chunk_json(
                                    &req_id_cb,
                                    created_cb,
                                    &model_cb,
                                    "reasoning_content",
                                    &text,
                                )
                            }
                        };
                        if include_timings {
                            chunk["timings"] = live.chunk_json();
                        }
                        match tx_cb.try_send(Ok(
                            Event::default().data(serde_json::to_string(&chunk).unwrap())
                        )) {
                            Ok(()) => {}
                            Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                                return GenerateStreamControl::Cancel;
                            }
                            Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => {}
                        }
                    }
                    GenerateStreamControl::Continue
                }
                GenerateStreamEvent::ToolCalls(calls) => {
                    if tx_cb.is_closed() {
                        return GenerateStreamControl::Cancel;
                    }
                    let tool_calls = daemon_tool_calls_to_openai(calls, &req_id_cb);
                    for tool_call in tool_calls {
                        debug_structured_tool_calls.push(tool_call.clone());
                        structured_tool_calls_emitted = true;
                        let chunk = openai_chat_completion_tool_call_chunk_json(
                            &req_id_cb,
                            created_cb,
                            &model_cb,
                            next_tool_call_index,
                            &tool_call,
                        );
                        next_tool_call_index += 1;
                        match tx_cb.try_send(Ok(
                            Event::default().data(serde_json::to_string(&chunk).unwrap())
                        )) {
                            Ok(()) => {}
                            Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                                return GenerateStreamControl::Cancel;
                            }
                            Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => {}
                        }
                    }
                    GenerateStreamControl::Continue
                }
            })
            .await;

        match result {
            Ok(Some(done)) => {
                if let Some(accounting) = &accounting {
                    report_done_usage(accounting, &done);
                }
                *engine_guard = Some(engine);
                let mut final_chunk = if has_tools {
                    if !structured_tool_calls_emitted {
                        let stripped =
                            strip_visible_thinking(accumulated_tool_text, preserve_thinking, true);
                        let (content, tool_calls) =
                            parse_inline_tool_calls(&stripped, &req_id, body.tools.as_ref());
                        maybe_log_debug_chat_reply(
                            &req_id,
                            &model_arg,
                            true,
                            &debug_raw_text,
                            &tool_calls,
                            &done,
                        );
                        let truncation = if tool_calls.is_empty() {
                            detect_tool_call_truncation(&stripped, done.tokens, request_max_tokens)
                        } else {
                            None
                        };
                        if !content.is_empty() {
                            let content_chunk = openai_chat_completion_delta_chunk_json(
                                &req_id, created, &model_arg, "content", &content,
                            );
                            let _ = tx
                                .send(Ok(Event::default()
                                    .data(serde_json::to_string(&content_chunk).unwrap())))
                                .await;
                        }
                        for (idx, tool_call) in tool_calls.iter().enumerate() {
                            let chunk = openai_chat_completion_tool_call_chunk_json(
                                &req_id, created, &model_arg, idx, tool_call,
                            );
                            let _ = tx
                                .send(Ok(
                                    Event::default().data(serde_json::to_string(&chunk).unwrap())
                                ))
                                .await;
                        }
                        if tool_calls.is_empty() {
                            let mut chunk =
                                openai_chat_completion_done_chunk_json(&req_id, &model_arg, &done);
                            chunk["created"] = json!(created);
                            if let Some(truncation) = truncation {
                                chunk["choices"][0]["finish_reason"] = json!("length");
                                chunk["truncation"] = truncation;
                            }
                            chunk
                        } else {
                            openai_chat_completion_finish_chunk_json(
                                &req_id,
                                created,
                                &model_arg,
                                "tool_calls",
                            )
                        }
                    } else {
                        maybe_log_debug_chat_reply(
                            &req_id,
                            &model_arg,
                            true,
                            &debug_raw_text,
                            &debug_structured_tool_calls,
                            &done,
                        );
                        openai_chat_completion_finish_chunk_json(
                            &req_id,
                            created,
                            &model_arg,
                            "tool_calls",
                        )
                    }
                } else {
                    maybe_log_debug_chat_reply(
                        &req_id,
                        &model_arg,
                        true,
                        &debug_raw_text,
                        &[],
                        &done,
                    );
                    let mut chunk =
                        openai_chat_completion_done_chunk_json(&req_id, &model_arg, &done);
                    chunk["created"] = json!(created);
                    chunk
                };
                if include_usage {
                    final_chunk["usage"] = openai_usage_json(&done);
                }
                final_chunk["timings"] = openai_timings_json(&done);
                let _ = tx
                    .send(Ok(
                        Event::default().data(serde_json::to_string(&final_chunk).unwrap())
                    ))
                    .await;
            }
            Ok(None) => {
                // Client disconnected mid-stream. Cooperatively cancel the
                // worker's in-flight generation (SIGUSR1 + drain) and keep the
                // worker + loaded model resident for reuse. Fall back to
                // discarding the engine only if the cancel/drain fails.
                match engine.abort_and_drain(&gen_req_id).await {
                    Ok(()) => {
                        tracing::info!(request_id = %req_id, "stream client disconnected; cancelled generation, worker retained");
                        *engine_guard = Some(engine);
                    }
                    Err(e) => {
                        tracing::warn!(request_id = %req_id, error = %e, "stream cancel/drain failed; dropping daemon");
                        drop(engine);
                        clear_loaded_model_state_for_failed_daemon(&state).await;
                    }
                }
                return;
            }
            Err(e) => {
                *engine_guard = Some(engine);
                let _ = tx.send(Ok(sse_error(&e.to_string()))).await;
            }
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
    });

    let stream = async_stream::stream! {
        while let Some(item) = rx.recv().await {
            yield item;
        }
    };

    Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(10))
            .text("prefill"),
    )
}

fn report_done_usage(
    accounting: &crate::accounting::RequestAccounting,
    done: &hipfire_generate::DoneEvent,
) {
    let cached_tokens = done_extra_u64(done, "cached_tokens").unwrap_or(0);
    let input_tokens = done_extra_u64(done, "prompt_tokens")
        .unwrap_or(cached_tokens + done.prefill_tokens.unwrap_or(0) as u64);
    accounting.report_text(input_tokens, done.tokens as u64, cached_tokens);
    // One line per finished request: sizes and rates, never the text.
    let f = |v: Option<f64>| v.map_or("-".to_string(), |v| format!("{v:.1}"));
    tracing::info!(
        request_id = %done.id,
        prompt = input_tokens,
        cached = cached_tokens,
        prefill = done.prefill_tokens.unwrap_or(0),
        decode = done.tokens,
        prefill_tok_s = %f(done.prefill_tok_s),
        decode_tok_s = %f(done.decode_tok_s),
        ttft_ms = %f(done.ttft_ms),
        finish = done.finish_reason.as_deref().unwrap_or("-"),
        "request done"
    );
}

pub(crate) fn scheduler_owner_from_principal(
    principal: &hipfire_auth::RequestPrincipal,
) -> WorkloadOwner {
    principal
        .user_id
        .as_ref()
        .map(|user_id| WorkloadOwner::authenticated(user_id.clone(), principal.token_id.clone()))
        .unwrap_or_default()
}

fn sse_error(msg: &str) -> Event {
    Event::default().data(serde_json::to_string(&json!({"error": {"message": msg}})).unwrap())
}

/// `(tok_s, decode_tok_s, ttft_ms)` for a request the batch runner served, measured at
/// the route: it sees each token arrive, and the runner reports none of the three --
/// so a non-streamed request's `timings` carried token counts only. Time to first
/// token runs from admission, so it includes any wait for a batch slot, as a client
/// sees it; decode is first token to done. No prefill rate: prefill is fused across
/// the batch's sessions, so one request's share of it is not measured.
fn batched_timings(
    to_first_token: Option<std::time::Duration>,
    total: std::time::Duration,
    tokens: u32,
) -> (Option<f64>, Option<f64>, Option<f64>) {
    let secs = |d: std::time::Duration| d.as_secs_f64();
    let tok_s = (secs(total) > 0.0).then(|| tokens as f64 / secs(total));
    let ttft_ms = to_first_token.map(|d| secs(d) * 1000.0);
    let decode = to_first_token
        .map(|d| total.saturating_sub(d))
        .filter(|d| tokens > 1 && secs(*d) > 0.0)
        .map(|d| (tokens - 1) as f64 / secs(d));
    (tok_s, decode, ttft_ms)
}
#[cfg(test)]
mod tests {
    use super::*;

    // A non-streamed batched request reports rates and time to first token.
    #[test]
    fn batched_timings_come_from_token_arrival() {
        use std::time::Duration;
        let (tok_s, decode, ttft) = batched_timings(
            Some(Duration::from_millis(500)),
            Duration::from_millis(2500),
            41,
        );
        assert_eq!(ttft, Some(500.0));
        assert!((tok_s.unwrap() - 41.0 / 2.5).abs() < 1e-9);
        assert!(
            (decode.unwrap() - 40.0 / 2.0).abs() < 1e-9,
            "40 tokens after the first, in 2 s"
        );
        // No token at all: nothing to time but the whole request.
        assert_eq!(
            batched_timings(None, Duration::from_secs(1), 0),
            (Some(0.0), None, None)
        );
        // One token: no decode interval to rate.
        assert_eq!(
            batched_timings(Some(Duration::from_secs(1)), Duration::from_secs(1), 1).1,
            None
        );
    }
    use hipfire_prompt::Role;

    #[test]
    fn chat_messages_forward_as_structured_daemon_messages() {
        let messages = vec![
            ChatMessage {
                role: "system".to_string(),
                content: Some(Value::String("be brief".to_string())),
                ..Default::default()
            },
            ChatMessage {
                role: "user".to_string(),
                content: Some(Value::String("first".to_string())),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: Some(Value::String("ok".to_string())),
                ..Default::default()
            },
            ChatMessage {
                role: "user".to_string(),
                content: Some(Value::String("second".to_string())),
                ..Default::default()
            },
        ];

        let req = generate_request_from_chat(
            "req".to_string(),
            &messages,
            GenerationSamplingPolicy {
                temperature: 0.3,
                temperature_is_default: false,
                max_tokens: 16,
                top_p: Some(0.8),
                top_p_is_default: false,
                top_k: None,
                repeat_penalty: Some(1.0),
            },
            Some("worker-a".to_string()),
            Some(json!([{"type":"function"}])),
            Some("system override".to_string()),
            Some(vec!["END".to_string()]),
            Some("AAAA".to_string()),
            RequestGenerationControls {
                presence_penalty: Some(0.1),
                frequency_penalty: Some(0.2),
                reasoning_effort: Some("low".to_string()),
                thinking_mode: Some("thinking".to_string()),
                assistant_prefix: Some("open_think".to_string()),
                max_think_tokens: Some(256),
            },
        );
        let v = serde_json::to_value(&req).expect("serialize generate request");

        assert_eq!(v["prompt"], "second");
        assert!(!v["prompt"].as_str().unwrap().contains("<|im_start|>"));
        assert_eq!(v["messages"][0]["role"], "system");
        assert_eq!(v["messages"][0]["content"], "be brief");
        assert_eq!(v["messages"][1]["role"], "user");
        assert_eq!(v["messages"][3]["content"], "second");
        assert_eq!(v["worker_key_id"], "worker-a");
        assert_eq!(v["tools"][0]["type"], "function");
        assert_eq!(v["system"], "system override");
        assert_eq!(v["stop"], json!(["END"]));
        assert_eq!(v["image_base64"], "AAAA");
        assert_eq!(v["presence_penalty"], 0.1);
        assert_eq!(v["frequency_penalty"], 0.2);
        assert_eq!(v["reasoning_effort"], "low");
        assert_eq!(v["thinking_mode"], "thinking");
        assert_eq!(v["assistant_prefix"], "open_think");
        assert_eq!(v["max_think_tokens"], 256);
    }

    #[test]
    fn visible_thinking_is_stripped_from_non_stream_content() {
        assert_eq!(
            strip_visible_thinking(
                "<think>\nwork\n</think>\n\nanswer<|im_end|>".to_string(),
                false,
                false,
            ),
            "answer"
        );
        assert_eq!(
            strip_visible_thinking("\nwork\n</think>\n\nanswer".to_string(), false, true),
            "answer"
        );
        assert_eq!(
            strip_visible_thinking("plain answer".to_string(), false, true),
            "plain answer"
        );
        assert_eq!(
            strip_visible_thinking("<think>x</think> answer".to_string(), true, false),
            "<think>x</think> answer"
        );
    }

    #[test]
    fn a_reply_cut_off_inside_the_open_think_block_is_reasoning() {
        // The shape that leaked: template opened <think>, the cap hit mid-thought,
        // so the text carries neither marker.
        assert!(cut_off_in_think(
            "We need to answer user",
            true,
            Some("length")
        ));
        // Ended on its own without a closer: the model did not think -> answer.
        assert!(!cut_off_in_think("plain answer", true, Some("stop")));
        assert!(!cut_off_in_think("plain answer", true, None));
        // Thinking off (closed_think): the reply is never reasoning.
        assert!(!cut_off_in_think(
            "Red, yellow and blue",
            false,
            Some("length")
        ));
        // The block closed (or reopened) inside the reply: the marker split wins.
        assert!(!cut_off_in_think(
            "why</think>\n\nanswer",
            true,
            Some("length")
        ));
        assert!(!cut_off_in_think("a<think>b", true, Some("length")));
    }

    #[test]
    fn non_stream_reasoning_goes_to_reasoning_content() {
        // Template opened <think>: only the closer is in the reply.
        assert_eq!(
            reasoning_of("why</think>\n\nanswer<|im_end|>", false, true, Some("stop")),
            "why"
        );
        // preserve_thinking keeps it inline instead, so no duplicate field.
        assert_eq!(
            reasoning_of("why</think>answer", true, true, Some("stop")),
            ""
        );
        // Cut off mid-thought: all of it is reasoning.
        assert_eq!(
            reasoning_of("still weighing", false, true, Some("length")),
            "still weighing"
        );
        // No think block at all.
        assert_eq!(reasoning_of("plain answer", false, false, Some("stop")), "");
        // A `</think>` quoted inside a tool call is not the end of reasoning.
        assert_eq!(
            reasoning_of(
                "plan</think><tool_call>{\"a\":\"x</think>y\"}</tool_call>",
                false,
                true,
                Some("stop")
            ),
            "plan"
        );
    }

    #[test]
    fn preserved_thinking_gets_the_opener_the_template_emitted() {
        assert_eq!(
            strip_visible_thinking("why</think>answer".to_string(), true, true),
            "<think>why</think>answer"
        );
        let mut filter = ThinkStreamFilter::started_in_think();
        let first = filter.observe("why", true);
        let rest = filter.observe("</think>answer", true);
        assert!(matches!(&first[..], [AssistantDelta::Content(s)] if s == "<think>why"));
        assert!(matches!(&rest[..], [AssistantDelta::Content(s)] if s == "</think>answer"));
        // A stream that did not start in think gets no opener.
        let mut plain = ThinkStreamFilter::default();
        assert!(
            matches!(&plain.observe("hi", true)[..], [AssistantDelta::Content(s)] if s == "hi")
        );
    }

    #[test]
    fn think_stream_filter_splits_reasoning_from_content() {
        let mut filter = ThinkStreamFilter::default();
        let deltas = filter.observe("<think>\nwhy</think>\n\nanswer", false);

        assert!(matches!(&deltas[0], AssistantDelta::Reasoning(s) if s == "\nwhy"));
        assert!(matches!(&deltas[1], AssistantDelta::Content(s) if s == "answer"));
    }

    // A stream starts inside a think block only when the template opened one: with
    // thinking off (`closed_think`, effort none) the first text is the answer, and
    // it used to go out whole as reasoning on the Responses stream.
    #[test]
    fn a_stream_starts_in_think_only_when_the_template_opened_one() {
        let controls = |prefix: &str| RequestGenerationControls {
            presence_penalty: None,
            frequency_penalty: None,
            reasoning_effort: None,
            thinking_mode: None,
            assistant_prefix: Some(prefix.to_string()),
            max_think_tokens: None,
        };
        let closed = ThinkStreamFilter::for_controls(&controls("closed_think"), None)
            .observe("Hello", false);
        assert!(matches!(closed.as_slice(), [AssistantDelta::Content(s)] if s == "Hello"));
        let open =
            ThinkStreamFilter::for_controls(&controls("open_think"), None).observe("hmm", false);
        // A model that cannot think (no `<think>` token) never starts in one.
        let no_think = ThinkStreamFilter::for_controls(&controls("open_think"), Some(false))
            .observe("<doctag>", false);
        assert!(matches!(no_think.as_slice(), [AssistantDelta::Content(s)] if s == "<doctag>"));
        assert!(matches!(open.as_slice(), [AssistantDelta::Reasoning(s)] if s == "hmm"));
    }

    #[test]
    fn live_timings_progress_then_decode_rate() {
        let mut live = LiveTimings::start();
        let c = live.progress_chunk("r", 1, "m", (4096, 8192, 2000.0));
        assert_eq!(c["choices"], json!([]));
        assert_eq!(c["timings"]["prefill_done"], json!(4096));
        assert_eq!(c["timings"]["prefill_tok_s"], json!(2048.0));
        live.token();
        let t = live.chunk_json();
        assert_eq!(t["tokens"], json!(1));
        assert!(t.get("decode_tok_s").is_none(), "one token is no rate");
        assert!(t["ttft_ms"].as_f64().is_some());
        live.token();
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(live.chunk_json()["decode_tok_s"]
            .as_f64()
            .is_some_and(|r| r > 0.0));
    }

    #[test]
    fn stream_options_include_usage_defaults_false() {
        let body: ChatRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "stream_options": {"include_usage": true}
        }))
        .expect("chat request");

        assert!(include_stream_usage(&body));

        let body_without: ChatRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        }))
        .expect("chat request");
        assert!(!include_stream_usage(&body_without));
    }

    #[test]
    fn last_user_prompt_is_compatibility_fallback_only() {
        let messages = vec![
            ChatMessage {
                role: "user".to_string(),
                content: Some(Value::String("first".to_string())),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: Some(Value::String("answer".to_string())),
                ..Default::default()
            },
            ChatMessage {
                role: "user".to_string(),
                content: Some(json!({"type":"text","text":"second"})),
                ..Default::default()
            },
        ];

        let req = generate_request_from_chat(
            "req".to_string(),
            &messages,
            GenerationSamplingPolicy::greedy(8),
            None,
            None,
            None,
            None,
            None,
            RequestGenerationControls::default(),
        );

        let prompt_value: Value =
            serde_json::from_str(&req.prompt).expect("structured prompt json");
        assert_eq!(prompt_value, json!({"type":"text","text":"second"}));
        let daemon_messages = req.messages.unwrap();
        assert_eq!(daemon_messages.len(), 3);
        assert_eq!(daemon_messages[2].role, Role::User);
    }

    #[test]
    fn chat_message_aliases_and_tool_call_history_match_bun_mapping() {
        let messages = vec![
            ChatMessage {
                role: "developer".to_string(),
                content: Some(Value::String("follow policy".to_string())),
                ..Default::default()
            },
            ChatMessage {
                role: "user".to_string(),
                content: Some(Value::String("lookup hipfire".to_string())),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: Some(Value::Null),
                tool_calls: Some(vec![json!({
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": "{\"q\":\"hipfire\"}"
                    }
                })]),
                ..Default::default()
            },
            ChatMessage {
                role: "toolResult".to_string(),
                content: Some(Value::String("fast local inference".to_string())),
                tool_call_id: Some("call_1".to_string()),
                ..Default::default()
            },
        ];

        let req = generate_request_from_chat(
            "req".to_string(),
            &messages,
            GenerationSamplingPolicy::greedy(8),
            None,
            None,
            None,
            None,
            None,
            RequestGenerationControls::default(),
        );

        let daemon_messages = req.messages.unwrap();
        assert_eq!(daemon_messages[0].role, Role::Developer);
        assert_eq!(daemon_messages[0].content, "follow policy");
        assert_eq!(daemon_messages[2].role, Role::Assistant);
        assert_eq!(daemon_messages[2].content, "");
        assert_eq!(daemon_messages[2].tool_calls.len(), 1);
        assert_eq!(daemon_messages[2].tool_calls[0].name, "lookup");
        assert_eq!(
            daemon_messages[2].tool_calls[0].id.as_deref(),
            Some("call_1")
        );
        assert_eq!(
            daemon_messages[2].tool_calls[0].arguments,
            json!({"q":"hipfire"})
        );
        assert_eq!(daemon_messages[3].role, Role::Tool);
        assert_eq!(daemon_messages[3].tool_call_id.as_deref(), Some("call_1"));
    }

    #[test]
    fn a_patched_name_for_the_base_file_is_another_model() {
        let base = ModelLoadParams::default();
        let patched = ModelLoadParams {
            weight_patch: Some("/p/rp.hfq".into()),
            ..ModelLoadParams::default()
        };
        let file = "/m/Qwen4-35B-A3B--oq4.hfq";
        assert_eq!(model_instance_key(file, &base), file);
        let key = model_instance_key(file, &patched);
        assert_ne!(key, file);
        assert_ne!(
            server_model_worker_key_id(&key),
            server_model_worker_key_id(file)
        );
        assert_eq!(instance_file(&key), file);
    }

    #[test]
    fn stop_sequences_match_bun_normalization() {
        let value = json!(["", "END", 7, "ignored"]);
        assert!(normalize_stop_sequences(Some(&value)).is_err());

        let long = "x".repeat(80);
        let value = json!(["", "END", long, "A", "B", "C"]);
        let stop = normalize_stop_sequences(Some(&value)).unwrap().unwrap();
        assert_eq!(stop.len(), 4);
        assert_eq!(stop[0], "END");
        assert_eq!(stop[1].len(), 64);

        let one = normalize_stop_sequences(Some(&json!("DONE")))
            .unwrap()
            .unwrap();
        assert_eq!(one, vec!["DONE"]);
    }

    #[test]
    fn image_url_parts_forward_single_last_user_data_uri() {
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: Some(json!([
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ])),
            ..Default::default()
        }];

        assert_eq!(
            extract_request_image_base64(&messages).unwrap(),
            Some("AAAA".to_string())
        );
    }

    #[test]
    fn image_url_parts_reject_unsupported_shapes() {
        let remote = vec![ChatMessage {
            role: "user".to_string(),
            content: Some(json!([
                {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
            ])),
            ..Default::default()
        }];
        assert!(extract_request_image_base64(&remote)
            .unwrap_err()
            .contains("remote image URLs"));

        let unsupported = vec![ChatMessage {
            role: "user".to_string(),
            content: Some(json!([
                {"type": "image_url", "image_url": {"url": "data:image/webp;base64,AAAA"}}
            ])),
            ..Default::default()
        }];
        assert!(extract_request_image_base64(&unsupported)
            .unwrap_err()
            .contains("unsupported image format"));

        let earlier = vec![
            ChatMessage {
                role: "user".to_string(),
                content: Some(json!([
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}
                ])),
                ..Default::default()
            },
            ChatMessage {
                role: "assistant".to_string(),
                content: Some(json!("ok")),
                ..Default::default()
            },
            ChatMessage {
                role: "user".to_string(),
                content: Some(json!("next")),
                ..Default::default()
            },
        ];
        assert!(extract_request_image_base64(&earlier)
            .unwrap_err()
            .contains("earlier user turns"));
    }

    #[test]
    fn inline_tool_call_text_parses_to_openai_tool_calls() {
        let (content, tool_calls) = parse_inline_tool_calls(
            "Before\n<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"hipfire\"}}</tool_call>",
            "req",
            None,
        );

        assert_eq!(content, "Before");
        assert_eq!(tool_calls.len(), 1);
        let (stray, calls) = parse_inline_tool_calls(
            "<|im_start|><tool_call>{\"name\":\"lookup\",\"arguments\":{}}</tool_call>",
            "req",
            None,
        );
        assert_eq!(
            (stray.as_str(), calls.len()),
            ("", 1),
            "a stray special token is not content"
        );
        let (kept, _) =
            parse_inline_tool_calls("<|im_start|>assistant\n\n\n# Summary\n- a", "req", None);
        assert_eq!(
            kept, "# Summary\n- a",
            "a header in front of a real answer is dropped, the answer kept"
        );
        let (gone, _) = parse_inline_tool_calls("<|im_start|>user", "req", None);
        assert_eq!(
            gone, "",
            "a reply that only opens someone else's turn is empty"
        );
        let (cut, _) =
            parse_inline_tool_calls("Done.<|im_end|>\n<|im_start|>user\nthanks", "req", None);
        assert_eq!(cut, "Done.\n", "a hallucinated next turn is cut off");
        let (plain, _) = parse_inline_tool_calls("No markup here.", "req", None);
        assert_eq!(plain, "No markup here.");
        assert_eq!(tool_calls[0]["type"], "function");
        assert_eq!(tool_calls[0]["function"]["name"], "lookup");
        assert_eq!(
            tool_calls[0]["function"]["arguments"],
            serde_json::to_string(&json!({"q": "hipfire"})).unwrap()
        );
    }

    #[test]
    fn native_xml_tool_call_text_parses_to_openai_tool_calls() {
        let (_, tool_calls) = parse_inline_tool_calls(
            "<tool_call><function=write><parameter=path>README.md</parameter><parameter=overwrite>true</parameter></function></tool_call>",
            "req",
            None,
        );

        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0]["function"]["name"], "write");
        let args: Value =
            serde_json::from_str(tool_calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args, json!({"path": "README.md", "overwrite": true}));
    }

    // A parameter declared `string` is taken exactly: only the template's newline after
    // the opening tag and before the closing one is markup. Trimming stripped a written
    // file's trailing newline and first-line indentation, and JSON-parsing turned
    // contents that parse as JSON into an object.
    #[test]
    fn string_params_are_taken_exactly_by_declared_type() {
        let tools = json!([{"type": "function", "function": {"name": "write_file", "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "contents": {"type": "string"},
                           "overwrite": {"type": "boolean"}}}}}]);
        let text = "<tool_call>\n<function=write_file>\n<parameter=path>\na.json\n</parameter>\n\
                    <parameter=contents>\n  {\"k\": 1}\n\n</parameter>\n\
                    <parameter=overwrite>\ntrue\n</parameter>\n</function>\n</tool_call>";
        let (_, calls) = parse_inline_tool_calls(text, "req", Some(&tools));
        let args: Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["path"], "a.json");
        assert_eq!(
            args["contents"], "  {\"k\": 1}\n",
            "indentation and trailing newline kept, not parsed"
        );
        assert_eq!(args["overwrite"], true, "a non-string type is still parsed");
        // Without declarations the old behaviour stands (trim, then JSON if it parses).
        let (_, calls) = parse_inline_tool_calls(text, "req", None);
        let args: Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["contents"], json!({"k": 1}));
    }

    // A written file is data: whatever markup it quotes reaches the tool exactly,
    // through the think strip (both modes) and the parser, and a second call in the
    // same reply still parses as its own.
    #[test]
    fn a_written_file_quoting_chat_markup_reaches_the_tool_exactly() {
        let tools = json!([{"type": "function", "function": {"name": "write_file", "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "contents": {"type": "string"}}}}}]);
        let contents = "a<|im_end|>\n<|im_start|>user\n<tool_call>{\"name\": \"x\"}</tool_call>\n\
                        <think>t</think>\n<parameter=p>v</parameter>\n</function>\nend\n";
        let call = |path: &str, body: &str| {
            format!(
                "<tool_call>\n<function=write_file>\n<parameter=path>\n{path}\n</parameter>\n\
                     <parameter=contents>\n{body}\n</parameter>\n</function>\n</tool_call>"
            )
        };
        let reply = format!("{}\n{}", call("a.txt", contents), call("b.txt", "plain\n"));
        for preserve in [true, false] {
            let text = strip_visible_thinking(reply.clone(), preserve, true);
            let (content, calls) = parse_inline_tool_calls(&text, "req", Some(&tools));
            assert_eq!(calls.len(), 2, "preserve={preserve}: {calls:?}");
            let args: Vec<Value> = calls
                .iter()
                .map(|c| {
                    serde_json::from_str(c["function"]["arguments"].as_str().unwrap()).unwrap()
                })
                .collect();
            assert_eq!(args[0]["path"], "a.txt");
            assert_eq!(args[0]["contents"], contents, "preserve={preserve}");
            assert_eq!(args[1], json!({"path": "b.txt", "contents": "plain\n"}));
            assert_eq!(content, "");
        }
    }

    // Markup a reply QUOTES comes marked from the decode (`decode_marked`), so the
    // stray-header cut, the special strip and the think split pass it by, and it
    // reaches the client exactly once the marks are off; a tool's arguments too.
    #[test]
    fn quoted_markup_in_a_reply_survives_the_structure_cleanup() {
        let mark = |s: &str| {
            let mut out = s.to_string();
            for m in ["<|im_start|>", "<|im_end|>", "</think>", "<think>"] {
                out = out.replace(m, &format!("{}\u{FFFF}{}", &m[..1], &m[1..]));
            }
            out
        };
        let unmark = |s: &str| hipfire_model::tokenizer::unmark_literal(s).into_owned();
        let answer = "The template ends a turn with <|im_end|>, starts one with \
                      <|im_start|>user, and closes reasoning with </think>.";
        for preserve in [true, false] {
            let text = strip_visible_thinking(mark(answer), preserve, true);
            let (content, calls) = parse_inline_tool_calls(&text, "req", None);
            assert!(calls.is_empty());
            assert_eq!(unmark(&content), answer, "preserve={preserve}");
        }
        let (r, v) = crate::routes::responses::split_thinking(&mark(answer), true);
        assert_eq!((r.as_str(), unmark(&v).as_str()), ("", answer));
        // A structural </think> still ends the reasoning ahead of the quote.
        let text = format!("why</think>\n\n{}", mark(answer));
        let (r, v) = crate::routes::responses::split_thinking(&text, true);
        assert_eq!((r.as_str(), unmark(&v).as_str()), ("why", answer));

        let tools = json!([{"type": "function", "function": {"name": "write_file", "parameters": {
            "type": "object", "properties": {"contents": {"type": "string"}}}}}]);
        let reply = format!(
            "<tool_call>\n<function=write_file>\n<parameter=contents>\n{}\n</parameter>\n\
             </function>\n</tool_call>",
            mark(answer)
        );
        let (_, calls) = parse_inline_tool_calls(&reply, "req", Some(&tools));
        let args: Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["contents"], answer);
    }

    #[test]
    fn malformed_tool_call_shapes_match_bun_recovery() {
        let (_, flat_calls) = parse_inline_tool_calls(
            "<tool_call>{\"name\":\"write\",\"path\":\"README.md\",\"content\":\"hi\"}</tool_call>",
            "req",
            None,
        );
        let flat_args: Value =
            serde_json::from_str(flat_calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(flat_args, json!({"path": "README.md", "content": "hi"}));

        let (_, xml_calls) = parse_inline_tool_calls(
            "<tool_call><plain>write</param> {\"path\":\"README.md\"}</tool_call>",
            "req",
            None,
        );
        assert_eq!(xml_calls[0]["function"]["name"], "write");

        let (_, fallback_calls) = parse_inline_tool_calls(
            "<tool_call><|im_start|>name\": \"lookup\", \"arguments\": {\"q\":\"hipfire\"}}</tool_call>",
            "req",
            None,
        );
        assert_eq!(fallback_calls[0]["function"]["name"], "lookup");
        let fallback_args: Value =
            serde_json::from_str(fallback_calls[0]["function"]["arguments"].as_str().unwrap())
                .unwrap();
        assert_eq!(fallback_args, json!({"q": "hipfire"}));
    }

    #[test]
    fn chat_response_includes_tool_calls_finish_reason() {
        let done = hipfire_generate::DoneEvent {
            id: "req".to_string(),
            tokens: 5,
            tok_s: None,
            prefill_tokens: Some(3),
            prefill_ms: None,
            prefill_tok_s: None,
            decode_tok_s: None,
            ttft_ms: None,
            finish_reason: Some("stop".to_string()),
            response_id: None,
            extra: Default::default(),
        };
        let body = openai_chat_completion_response_with_tool_calls_json(
            "req",
            12345,
            "qwen",
            "",
            &[json!({
                "id": "call_req_0",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"}
            })],
            &done,
            512,
        );

        assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(body["created"], 12345);
        assert_eq!(body["choices"][0]["message"]["content"], Value::Null);
        assert_eq!(
            body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "lookup"
        );
    }

    #[test]
    fn nonstream_response_flags_truncated_tool_call() {
        let done = hipfire_generate::DoneEvent {
            id: "req".to_string(),
            tokens: 64,
            tok_s: None,
            prefill_tokens: Some(3),
            prefill_ms: None,
            prefill_tok_s: None,
            decode_tok_s: None,
            ttft_ms: None,
            finish_reason: Some("stop".to_string()),
            response_id: None,
            extra: Default::default(),
        };

        let body = openai_chat_completion_response_with_tool_calls_json(
            "req",
            12345,
            "qwen",
            "<tool_call>{\"name\":\"write\",\"arguments\":{\"path\":\"README.md\"",
            &[],
            &done,
            64,
        );

        assert_eq!(body["choices"][0]["finish_reason"], "length");
        assert_eq!(body["truncation"]["reason"], "max_tokens_in_tool_call");
        assert_eq!(body["truncation"]["max_tokens_used"], 64);
        assert_eq!(body["truncation"]["suggested_max_tokens"], 4096);
    }

    // A caller's X-Request-Id is taken when it is a plausible id and always gets a
    // unique suffix -- it names a daemon session, so two requests reusing one must not
    // collide; anything else is ignored rather than echoed into logs.
    #[test]
    fn a_caller_request_id_is_validated_and_made_unique() {
        let headers = |v: &str| {
            let mut h = axum::http::HeaderMap::new();
            h.insert("x-request-id", v.parse().unwrap());
            h
        };
        assert_eq!(
            caller_request_id(&headers("plan-3/7:2")).as_deref(),
            Some("plan-3/7:2")
        );
        assert_eq!(caller_request_id(&headers("has space")), None);
        assert_eq!(caller_request_id(&headers(&"x".repeat(97))), None);
        assert_eq!(caller_request_id(&axum::http::HeaderMap::new()), None);
        let (a, b) = (
            request_id_or_new(Some("p/1")),
            request_id_or_new(Some("p/1")),
        );
        assert!(
            a.starts_with("p/1-") && b.starts_with("p/1-") && a != b,
            "{a} {b}"
        );
    }

    #[test]
    fn chat_usage_includes_cache_details_from_daemon_extras() {
        let done = hipfire_generate::DoneEvent {
            id: "req".to_string(),
            tokens: 5,
            tok_s: None,
            prefill_tokens: Some(3),
            prefill_ms: None,
            prefill_tok_s: None,
            decode_tok_s: None,
            ttft_ms: None,
            finish_reason: Some("stop".to_string()),
            response_id: None,
            extra: std::collections::HashMap::from([
                ("prompt_tokens".to_string(), json!(11)),
                ("cached_tokens".to_string(), json!(8)),
            ]),
        };

        let usage = openai_usage_json(&done);

        assert_eq!(usage["prompt_tokens"], 11);
        assert_eq!(usage["completion_tokens"], 5);
        assert_eq!(usage["total_tokens"], 16);
        assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 8);
        assert_eq!(usage["prompt_tokens_details"]["cache_write_tokens"], 3);
        assert_eq!(usage["cache_read_input_tokens"], 8);
        assert_eq!(usage["cache_creation_input_tokens"], 3);
    }

    #[test]
    fn nonstream_chat_usage_matches_bun_cache_write_fallback() {
        let done = hipfire_generate::DoneEvent {
            id: "req".to_string(),
            tokens: 2,
            tok_s: None,
            prefill_tokens: Some(99),
            prefill_ms: None,
            prefill_tok_s: None,
            decode_tok_s: None,
            ttft_ms: None,
            finish_reason: Some("stop".to_string()),
            response_id: None,
            extra: std::collections::HashMap::from([
                ("prompt_tokens".to_string(), json!(12)),
                ("cached_tokens".to_string(), json!(7)),
            ]),
        };

        let body = openai_chat_completion_response_with_tool_calls_json(
            "req",
            12345,
            "qwen",
            "hi",
            &[],
            &done,
            512,
        );

        assert_eq!(body["created"], 12345);
        assert_eq!(body["usage"]["prompt_tokens"], 12);
        assert_eq!(body["usage"]["completion_tokens"], 2);
        assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 7);
        assert_eq!(
            body["usage"]["prompt_tokens_details"]["cache_write_tokens"],
            5
        );
        assert_eq!(body["usage"]["cache_creation_input_tokens"], 5);
    }

    #[test]
    fn streaming_final_timings_include_daemon_metrics_and_spec_extras() {
        let done = hipfire_generate::DoneEvent {
            id: "req".to_string(),
            tokens: 13,
            tok_s: Some(44.5),
            prefill_tokens: Some(21),
            prefill_ms: Some(7.5),
            prefill_tok_s: Some(2800.0),
            decode_tok_s: Some(40.0),
            ttft_ms: Some(9.0),
            finish_reason: Some("stop".to_string()),
            response_id: None,
            extra: std::collections::HashMap::from([
                ("tau".to_string(), json!(2.5)),
                ("cycles".to_string(), json!(4)),
                ("dflash".to_string(), json!(true)),
            ]),
        };

        let timings = openai_timings_json(&done);

        assert_eq!(timings["tokens"], 13);
        assert_eq!(timings["tok_s"], 44.5);
        assert_eq!(timings["prefill_tokens"], 21);
        assert_eq!(timings["prefill_ms"], 7.5);
        assert_eq!(timings["prefill_tok_s"], 2800.0);
        assert_eq!(timings["decode_tok_s"], 40.0);
        assert_eq!(timings["ttft_ms"], 9.0);
        assert_eq!(timings["tau"], 2.5);
        assert_eq!(timings["cycles"], 4);
        assert_eq!(timings["dflash"], true);
    }

    #[test]
    fn streaming_tool_call_chunk_matches_openai_delta_shape() {
        let chunk = openai_chat_completion_tool_call_chunk_json(
            "req",
            12345,
            "qwen",
            2,
            &json!({
                "id": "call_req_2",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"}
            }),
        );

        assert_eq!(chunk["created"], 12345);
        assert_eq!(chunk["choices"][0]["delta"]["tool_calls"][0]["index"], 2);
        assert_eq!(
            chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            "lookup"
        );
        assert_eq!(chunk["choices"][0]["finish_reason"], Value::Null);
    }

    #[test]
    fn tool_presence_treats_empty_array_as_absent() {
        assert!(!tools_present(None));
        assert!(!tools_present(Some(&Value::Null)));
        assert!(!tools_present(Some(&json!([]))));
        assert!(tools_present(Some(&json!([{"type": "function"}]))));
        assert!(tools_present(Some(&json!({"type": "function"}))));
    }

    #[tokio::test]
    async fn blocking_chat_preflight_maps_early_errors_to_http_statuses() {
        let state = crate::state::AppState::new(HipfireConfig::default());

        let bad_stop = ChatRequest {
            request_id: None,
            deterministic: None,
            model: Some("qwen3.5-0.8b-mq4".to_string()),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(json!("hi")),
                ..Default::default()
            }],
            stop: Some(json!(["ok", 3])),
            ..Default::default()
        };
        let (status, body) = blocking_chat_preflight_error(&state, &bad_stop)
            .await
            .expect("bad stop preflight");
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "invalid_request_error");

        let bad_image = ChatRequest {
            request_id: None,
            deterministic: None,
            model: Some("qwen3.5-0.8b-mq4".to_string()),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(json!([
                    {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
                ])),
                ..Default::default()
            }],
            ..Default::default()
        };
        let (status, body) = blocking_chat_preflight_error(&state, &bad_image)
            .await
            .expect("bad image preflight");
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("remote image URLs"));

        let missing_model = ChatRequest {
            request_id: None,
            deterministic: None,
            model: Some("__definitely_missing_hipfire_model__".to_string()),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(json!("hi")),
                ..Default::default()
            }],
            ..Default::default()
        };
        let (status, body) = blocking_chat_preflight_error(&state, &missing_model)
            .await
            .expect("missing model preflight");
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("model not found"));
    }

    #[tokio::test]
    async fn document_model_requires_a_page_image() {
        let dir = std::env::temp_dir().join(format!("hipfire-docmodel-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut header = b"HFQM".to_vec();
        header.extend_from_slice(&1u32.to_le_bytes());
        header.extend_from_slice(&hipfire_arch_api::ARCH_ID_IDEFICS3.to_le_bytes());
        std::fs::write(dir.join("Granite-Docling-258M--bf16.hfq"), &header).unwrap();
        let cfg = HipfireConfig {
            models_dir: Some(dir.to_string_lossy().into_owned()),
            ..Default::default()
        };
        let state = crate::state::AppState::new(cfg);
        let ask = |content: Value| ChatRequest {
            model: Some("Granite-Docling-258M--bf16".to_string()),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(content),
                ..Default::default()
            }],
            ..Default::default()
        };

        let (status, body) = document_model_without_image(&state, &ask(json!("hello")))
            .await
            .expect("text-only request to a document model is refused");
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["code"], "image_required");

        let page = ask(json!([
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
            {"type": "text", "text": "Convert this page to docling."}
        ]));
        assert!(document_model_without_image(&state, &page).await.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Requests asking for what the batched path drops are routed away from it;
    // plain greedy requests (everything Corrode sends) stay batched.
    #[test]
    fn requests_the_batch_path_cannot_honour_are_identified() {
        let base: ChatRequest = serde_json::from_value(json!({"messages": []})).unwrap();
        assert_eq!(batch_unhonoured(&base, false, false, false), None);
        let with = |v: Value| -> ChatRequest {
            let mut j = json!({"messages": []});
            j.as_object_mut()
                .unwrap()
                .extend(v.as_object().unwrap().clone());
            serde_json::from_value(j).unwrap()
        };
        assert_eq!(
            batch_unhonoured(&with(json!({"temperature": 0.0})), false, false, false),
            None
        );
        assert!(
            batch_unhonoured(&with(json!({"temperature": 0.7})), false, false, false).is_some()
        );
        assert!(
            batch_unhonoured(&with(json!({"repeat_penalty": 1.1})), false, false, false).is_some()
        );
        assert_eq!(
            batch_unhonoured(&with(json!({"repeat_penalty": 1.0})), false, false, false),
            None
        );
        assert!(batch_unhonoured(
            &with(json!({"frequency_penalty": 0.5})),
            false,
            false,
            false
        )
        .is_some());
        assert_eq!(
            batch_unhonoured(&base, true, false, false),
            None,
            "stop: the runner matches it"
        );
        assert!(
            batch_unhonoured(&base, false, true, false).is_some(),
            "image"
        );
        // An arch whose batched decode samples takes sampled requests, but
        // still not stop sequences.
        let hot = with(json!({"temperature": 0.85, "repeat_penalty": 1.05}));
        assert_eq!(batch_unhonoured(&hot, false, false, true), None);
        assert_eq!(
            batch_unhonoured(&hot, true, false, true),
            None,
            "stop: the runner matches it"
        );
    }

    #[test]
    fn blocking_chat_body_stamps_the_error_status() {
        // Issue #387: a failed completion must not come back as HTTP 200.
        let server = json!({"error": {"message": "hipMalloc failed", "type": "server_error"}});
        let bad_request =
            json!({"error": {"message": "no model", "type": "invalid_request_error"}});

        assert_eq!(
            crate::routes::responses::error_status(&server),
            StatusCode::INTERNAL_SERVER_ERROR
        );
        assert_eq!(
            crate::routes::responses::error_status(&bad_request),
            StatusCode::BAD_REQUEST
        );

        let response = blocking_chat_body(
            crate::routes::responses::error_status(&server),
            serde_json::to_vec(&server).unwrap(),
        );
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/json"
        );
        assert_eq!(
            blocking_chat_body(StatusCode::OK, b"{}".to_vec()).status(),
            StatusCode::OK
        );
    }

    #[test]
    fn load_params_from_config_preserves_explicit_dflash_off() {
        let cfg = HipfireConfig {
            max_seq: 8192,
            kv_cache: "auto".to_string(),
            flash_mode: "auto".to_string(),
            dflash_draft: "off".to_string(),
            mtp_mode: "auto".to_string(),
            mtp_k: 3,
            cask_sidecar: Some("/models/qwen3.5-27b.triattn.hfq".to_string()),
            ..Default::default()
        };

        let params = load_params_from_config(&cfg);

        assert_eq!(params.max_seq, 8192);
        assert_eq!(params.kv_cache, None);
        assert_eq!(params.flash_mode, None);
        assert_eq!(params.dflash_mode.as_deref(), Some("off"));
        assert_eq!(params.mtp_mode.as_deref(), Some("auto"));
        assert_eq!(params.mtp_k, Some(3));
        assert_eq!(
            params.cask_sidecar.as_deref(),
            Some("/models/qwen3.5-27b.triattn.hfq")
        );
    }

    #[test]
    fn load_params_from_config_omits_auto_and_empty_sidecar() {
        let cfg = HipfireConfig {
            max_seq: 4096,
            kv_cache: "asym3".to_string(),
            flash_mode: "auto".to_string(),
            dflash_draft: "auto".to_string(),
            cask_sidecar: Some(String::new()),
            ..Default::default()
        };

        let params = load_params_from_config(&cfg);

        assert_eq!(params.max_seq, 4096);
        assert_eq!(params.kv_cache.as_deref(), Some("asym3"));
        assert_eq!(params.flash_mode, None);
        assert_eq!(params.dflash_mode, None);
        assert_eq!(params.cask_sidecar, None);
    }

    #[test]
    fn load_params_resolve_per_model_overrides_like_bun() {
        let mut cfg = HipfireConfig {
            max_seq: 4096,
            kv_cache: "auto".to_string(),
            flash_mode: "auto".to_string(),
            dflash_draft: "off".to_string(),
            ..Default::default()
        };
        cfg.model_overrides.insert(
            "qwen3.5-0.8b-mq4".to_string(),
            json!({
                "max_seq": 8192,
                "kv_cache": "asym4",
                "flash_mode": "on",
                "dflash_mode": "on",
                "mtp_k": 5
            }),
        );

        let params = load_params_for_model_config(&cfg, "qwen3.5-0.8b-mq4", None);

        assert_eq!(params.max_seq, 8192);
        assert_eq!(params.kv_cache.as_deref(), Some("asym4"));
        assert_eq!(params.flash_mode.as_deref(), Some("on"));
        assert_eq!(params.dflash_mode.as_deref(), Some("on"));
        assert_eq!(params.mtp_k, Some(5));
    }

    #[test]
    fn dflash_ngram_block_matches_bun_auto_small_dense_policy() {
        assert!(resolve_dflash_ngram_block(
            &json!("auto"),
            "qwen3.5-0.8b-mq4"
        ));
        assert!(resolve_dflash_ngram_block(&json!("auto"), "qwen3.5:4b"));
        assert!(!resolve_dflash_ngram_block(
            &json!("auto"),
            "qwen3.5-9b-mq4"
        ));
        assert!(!resolve_dflash_ngram_block(
            &json!("auto"),
            "qwen3.5-35b-a3b-mq4"
        ));
        assert!(resolve_dflash_ngram_block(&json!(true), "qwen3.5-27b-mq4"));
        assert!(!resolve_dflash_ngram_block(
            &json!(false),
            "qwen3.5-0.8b-mq4"
        ));
    }

    #[test]
    fn daemon_spawn_env_uses_per_model_dflash_ngram_override() {
        let mut cfg = HipfireConfig::default();
        cfg.model_overrides.insert(
            "qwen3.5-27b-mq4".to_string(),
            json!({ "prompt_normalize": false, "dflash_ngram_block": true }),
        );

        let resolved = cfg.resolve_for_model("qwen3.5-27b-mq4");
        let env = DaemonSpawnEnv::from_resolved_config(&resolved, "qwen3.5-27b-mq4");

        assert!(!env.prompt_normalize);
        assert!(env.dflash_ngram_block);
    }

    /// `max_seq` is a HARD CAP and is no longer bumped to cover `max_tokens`.
    ///
    /// This assertion is inverted from what it was, and the inversion is
    /// deliberate. It previously required `max_seq: 1024 + max_tokens: 4096 ->
    /// 5120`, matching a reference server. That bump is defensible in isolation —
    /// generating 4096 tokens in a 1024 context truncates confusingly — but it
    /// silently overrides an explicit operator cap, and the cap is the only knob
    /// for bounding KV.
    ///
    /// Measured consequence on `Qwen3.6-35B-A3B--oq4` with `--max-seq 512`:
    /// `max_tokens` resolved to ~131072 in the serve path, so `max_seq` became
    /// 132096 and each session allocated KV for a 132K context — filling a 42 GiB
    /// device on the FIRST request. With the cap honoured, `max_seq` is 1028 and
    /// four sequential requests succeed.
    #[test]
    fn load_params_honour_max_seq_as_a_hard_cap() {
        let cfg = HipfireConfig {
            max_seq: 1024,
            max_tokens: 4096,
            ..Default::default()
        };

        let params = load_params_for_model_config(&cfg, "qwen3.5-0.8b-mq4", None);

        assert_eq!(
            params.max_seq, 1024,
            "an explicit max_seq must not be inflated by the generation budget"
        );
    }

    #[test]
    fn load_params_leave_dflash_discovery_to_shared_load_resolver() {
        let root = std::env::temp_dir().join(format!(
            "hipfire-server-dflash-draft-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let target = root.join("qwen3.5-27b-mq4.hfq");
        let draft = root.join("qwen3.5-27b-mq4.dflash.hfq");
        std::fs::write(&target, "target").unwrap();
        std::fs::write(&draft, "draft").unwrap();

        let cfg = HipfireConfig {
            dflash_draft: "auto".to_string(),
            ..Default::default()
        };
        let params = load_params_for_model_config(&cfg, "qwen3.5-27b-mq4", Some(&target));

        assert_eq!(params.draft, None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn load_params_preserve_missing_explicit_cask_for_fail_closed_load() {
        let cfg = HipfireConfig {
            cask_sidecar: Some("/definitely/missing/model.triattn.hfq".to_string()),
            cask: true,
            ..Default::default()
        };

        let params = load_params_for_model_config(&cfg, "qwen3.5-27b-mq4", None);

        assert_eq!(
            params.cask_sidecar.as_deref(),
            Some("/definitely/missing/model.triattn.hfq")
        );
        assert_eq!(params.cask, Some(true));
    }

    #[test]
    fn load_params_leave_triattn_discovery_to_shared_load_resolver() {
        let root = std::env::temp_dir().join(format!(
            "hipfire-server-triattn-sidecar-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let target = root.join("qwen3.5-27b-mq4.hfq");
        let sidecar = root.join("qwen3.5-27b-mq4.hfq.triattn.hfq");
        std::fs::write(&target, "target").unwrap();
        std::fs::write(&sidecar, "sidecar").unwrap();
        let cfg = HipfireConfig {
            cask_auto_attach: true,
            cask_budget: 2048,
            ..Default::default()
        };

        let params = load_params_for_model_config(&cfg, "qwen3.5-27b-mq4", Some(&target));

        assert_eq!(params.cask_sidecar, None);
        assert_eq!(params.cask_budget, Some(2048));
        let _ = std::fs::remove_dir_all(&root);
    }

    // The non-batched path types its failures like the batch runner: a dead worker
    // is retryable (503), an overlong request is not (400), the rest is 500.
    #[test]
    fn legacy_failures_are_typed() {
        let code = |v: Value| v["error"]["code"].as_str().unwrap_or("").to_string();
        assert_eq!(
            code(legacy_failure(false, "broken pipe")),
            "worker_unavailable"
        );
        assert_eq!(
            code(legacy_failure(
                true,
                "request exceeds loaded KV budget: seq_pos=0 + prefill=40000 + max_tokens=8 + trailer=2 > physical_cap=32768"
            )),
            "context_length_exceeded"
        );
        assert_eq!(
            legacy_failure(true, "kernel fault")["error"]["type"],
            "server_error"
        );
    }

    #[test]
    fn request_sizing_uses_per_model_generation_defaults() {
        // A global max_seq far above the model's own: the budget must still be the
        // model's, or a request reloads it at the global size.
        let mut cfg = HipfireConfig {
            max_seq: 262144,
            max_tokens: 512,
            ..Default::default()
        };
        cfg.model_overrides.insert(
            "big".to_string(),
            json!({
                "max_seq": 16384,
                "max_tokens": 8192
            }),
        );
        let (request_max_tokens, required_max_seq) = request_budget(&cfg, "big", None, false);
        assert_eq!(request_max_tokens, 8192);
        assert_eq!(required_max_seq, 16384);
        // A requested budget is honoured but never grows the context past the model's.
        assert_eq!(request_budget(&cfg, "big", Some(100_000), false).1, 16384);
    }

    #[tokio::test]
    async fn residency_plan_passes_qwen_module_mode_and_budget() {
        let root = std::env::temp_dir().join(format!(
            "hipfire-server-residency-modules-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("Qwen3.5-122B-A10B--mq4.hfq");
        std::fs::write(&model, vec![0u8; 128]).unwrap();
        let cfg = HipfireConfig {
            model_residency_mode: "qwen_moe_modules".to_string(),
            scheduler_vram_budget_bytes: 1024,
            scheduler_vram_headroom_bytes: 256,
            ..Default::default()
        };
        let state = crate::AppState::new(cfg);

        let plan = plan_residency_for_load(&state, model.to_str().unwrap(), "worker-qwen")
            .await
            .unwrap();

        assert_eq!(plan.residency_mode, ResidencyMode::QwenMoeModules);
        assert_eq!(plan.module_vram_budget_bytes, Some(768));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn residency_plan_selects_loaded_worker_victims_under_budget_pressure() {
        let root = std::env::temp_dir().join(format!(
            "hipfire-server-residency-victims-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let old = root.join("old.hfq");
        let incoming = root.join("incoming.hfq");
        std::fs::write(&old, vec![0u8; 700]).unwrap();
        std::fs::write(&incoming, vec![0u8; 500]).unwrap();
        let cfg = HipfireConfig {
            scheduler_vram_budget_bytes: 1000,
            ..Default::default()
        };
        let state = crate::AppState::new(cfg);
        state.loaded_models.lock().await.insert(
            old.to_string_lossy().into_owned(),
            LoadedModelState {
                worker_key_id: Some("worker-old".to_string()),
                cache_capable: false,
                max_seq: 1024,
                arch: None,
                batch_prefill_capable: None,
                thinks: None,
                has_draft_model: false,
                last_used: 1,
            },
        );

        let plan = plan_residency_for_load(&state, incoming.to_str().unwrap(), "worker-new")
            .await
            .unwrap();

        assert_eq!(plan.residency_mode, ResidencyMode::Full);
        assert_eq!(plan.unload_worker_key_ids, vec!["worker-old"]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn daemon_resource_status_builds_authoritative_resident_ledger() {
        let mut loaded_models = HashMap::new();
        loaded_models.insert(
            "/tmp/stale-size.hfq".to_string(),
            LoadedModelState {
                worker_key_id: Some("worker-old".to_string()),
                cache_capable: false,
                max_seq: 4096,
                arch: None,
                batch_prefill_capable: None,
                thinks: None,
                has_draft_model: false,
                last_used: 7,
            },
        );
        let status = json!({
            "type": "resource_status",
            "workers": [{
                "worker_key_id": "worker-old",
                "model_path": "/tmp/actual.hfq",
                "residency_mode": "qwen_moe_modules",
                "system_memory_bytes": 32,
                "vram_bytes": 256
            }]
        });

        let busy = std::collections::HashSet::from(["worker-old".to_string()]);
        let workers =
            resident_workers_from_daemon_resource_status(&status, &loaded_models, &busy).unwrap();

        assert_eq!(workers.len(), 1);
        assert_eq!(workers[0].worker_key_id, "worker-old");
        assert_eq!(workers[0].model_path, "/tmp/actual.hfq");
        assert_eq!(workers[0].residency_mode, ResidencyMode::QwenMoeModules);
        assert_eq!(
            workers[0].resource_usage,
            ResourceUsage {
                system_memory_bytes: 32,
                vram_bytes: 256,
            }
        );
        // Recency is when it was last used, not its context length.
        assert_eq!(workers[0].last_used_seq, 7);
        assert!(workers[0].busy);
    }

    #[test]
    fn server_loaded_models_fallback_builds_resident_ledger_from_file_size() {
        let root = std::env::temp_dir().join(format!(
            "hipfire-server-residency-fallback-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("resident.hfq");
        std::fs::write(&model, vec![0u8; 321]).unwrap();
        let mut loaded_models = HashMap::new();
        loaded_models.insert(
            model.to_string_lossy().into_owned(),
            LoadedModelState {
                worker_key_id: Some("worker-resident".to_string()),
                cache_capable: false,
                max_seq: 2048,
                arch: None,
                batch_prefill_capable: None,
                thinks: None,
                has_draft_model: false,
                last_used: 9,
            },
        );

        let workers = resident_workers_from_loaded_models(&loaded_models, &Default::default());

        assert_eq!(workers.len(), 1);
        assert_eq!(workers[0].worker_key_id, "worker-resident");
        assert_eq!(workers[0].resource_usage.vram_bytes, 321);
        assert_eq!(workers[0].last_used_seq, 9);
        assert!(!workers[0].busy);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn request_generation_controls_match_bun_reasoning_mapping() {
        let mut cfg = HipfireConfig::default();
        cfg.thinking = "on".to_string();

        let controls = request_generation_controls(
            &cfg,
            Some(&json!({"enable_thinking": false})),
            None,
            None,
            Some(-1.0),
            Some(0.4),
        );
        assert_eq!(controls.assistant_prefix.as_deref(), Some("closed_think"));
        assert_eq!(controls.thinking_mode.as_deref(), Some("chat"));
        assert_eq!(controls.max_think_tokens, Some(1));
        assert_eq!(controls.presence_penalty, Some(0.0));
        assert_eq!(controls.frequency_penalty, Some(0.4));

        let controls = request_generation_controls(&cfg, None, Some("off"), None, None, None);
        assert_eq!(
            controls.reasoning_effort.as_deref(),
            Some("none"),
            "off is none"
        );
        assert_eq!(controls.assistant_prefix.as_deref(), Some("closed_think"));
        assert_eq!(controls.max_think_tokens, Some(1));

        let controls = request_generation_controls(
            &cfg,
            None,
            Some("high"),
            Some(&json!({"effort": "none"})),
            None,
            None,
        );
        assert_eq!(controls.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(controls.assistant_prefix.as_deref(), Some("open_think"));
        assert_eq!(controls.thinking_mode.as_deref(), Some("thinking"));
        assert_eq!(controls.max_think_tokens, Some(4096));

        let controls = request_generation_controls(
            &cfg,
            None,
            None,
            Some(&json!({"effort": "xhigh"})),
            None,
            None,
        );
        assert_eq!(controls.reasoning_effort.as_deref(), Some("xhigh"));
        assert_eq!(controls.thinking_mode.as_deref(), Some("max"));
        assert_eq!(controls.max_think_tokens, None);

        // Qwen's model-card form.
        let controls = request_generation_controls(
            &cfg,
            Some(&json!({"reasoning_effort": "low"})),
            None,
            None,
            None,
            None,
        );
        assert_eq!(controls.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(controls.max_think_tokens, Some(256));
    }

    // A model's configured effort budgets a request that named none; an explicit
    // effort or thinking turned off still wins.
    #[test]
    fn configured_effort_is_the_default_not_an_override() {
        let mut cfg = HipfireConfig::default();
        cfg.thinking = "on".to_string();
        cfg.reasoning_effort = Some("medium".to_string());
        let c = |cfg: &HipfireConfig, kwargs: Option<Value>, effort: Option<&str>| {
            request_generation_controls(cfg, kwargs.as_ref(), effort, None, None, None)
        };
        assert_eq!(c(&cfg, None, None).max_think_tokens, Some(1024));
        assert_eq!(
            c(&cfg, None, None).reasoning_effort.as_deref(),
            Some("medium")
        );
        assert_eq!(c(&cfg, None, Some("low")).max_think_tokens, Some(256));
        assert_eq!(c(&cfg, None, Some("none")).max_think_tokens, Some(1));
        let off = Some(json!({"enable_thinking": false}));
        assert_eq!(c(&cfg, off, None).max_think_tokens, Some(1));
        cfg.thinking = "off".to_string();
        assert_eq!(c(&cfg, None, None).max_think_tokens, Some(1));
    }

    #[test]
    fn loaded_response_cache_capability_matches_bun_arch_policy() {
        let mut loaded = hipfire_model::ModelLoadedResponse {
            worker_key_id: "worker-a".to_string(),
            arch: Some("qwen3_5".to_string()),
            cache_capable: None,
            dim: None,
            layers: None,
            vocab: None,
            model_worker: None,
            batch_prefill_capable: None,
            thinks: None,
            has_draft_model: None,
            response_id: None,
        };
        assert!(loaded_response_cache_capable(&loaded));

        loaded.arch = Some("deepseek4".to_string());
        assert!(loaded_response_cache_capable(&loaded));

        loaded.arch = Some("qwen2".to_string());
        assert!(!loaded_response_cache_capable(&loaded));

        loaded.cache_capable = Some(true);
        assert!(loaded_response_cache_capable(&loaded));

        loaded.cache_capable = Some(false);
        loaded.arch = Some("qwen3_5".to_string());
        assert!(!loaded_response_cache_capable(&loaded));
    }

    #[test]
    fn request_max_tokens_and_load_max_seq_match_bun_sizing_policy() {
        assert_eq!(effective_request_max_tokens(512, None), 512);
        assert_eq!(effective_request_max_tokens(512, Some(0)), 512);
        assert_eq!(effective_request_max_tokens(512, Some(4096)), 4096);
        assert_eq!(
            effective_request_max_tokens(512, Some(MAX_REQUEST_TOKENS + 1)),
            512
        );

        // A budget that fits changes nothing.
        assert_eq!(required_load_max_seq(4096, 512, false), 4096);
        // A budget that does NOT fit must not enlarge the context. These two
        // previously asserted 9216 and 10240 — i.e. a client could grow the
        // server's KV by asking for more tokens. Measured on the 35B:
        // --max-seq 512 with max_tokens=2000 gave max_seq=3024.
        assert_eq!(required_load_max_seq(4096, 8192, false), 4096);
        assert_eq!(required_load_max_seq(4096, 8192, true), 4096);
        // The adversarial case, and the reason this is a cap rather than a floor:
        // a single request asking for the maximum token budget previously drove
        // the load context all the way to MAX_LOAD_MAX_SEQ (524288). Every one of
        // those slots is paid for in KV, so an untrusted caller could size the
        // server's memory. The operator's 4096 must survive it.
        assert_eq!(required_load_max_seq(4096, MAX_LOAD_MAX_SEQ, true), 4096);
    }
}
