use axum::{
    extract::{Extension, State},
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Json, Response,
    },
};
use hipfire_prompt::{Message, Role, ToolCall};
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::routes::chat::{
    ensure_model_loaded, execute_blocking_chat_owned, extract_request_image_base64,
    generate_request_from_chat, normalize_stop_sequences, request_budget,
    request_generation_controls, scheduler_owner_from_principal, wait_for_prefill_scheduler_turn,
    AssistantDelta, ChatMessage, ChatRequest, ThinkStreamFilter,
};
use crate::state::{SharedState, StoredResponsesContext};
use hipfire_auth::{RequestPrincipal, ResponseContextRecord};
use hipfire_daemon_adapter::{GenerateStreamControl, GenerateStreamEvent};
use hipfire_generate::GenerationSamplingPolicy;

const AUTHENTICATED_RESPONSE_TTL_SECS: u64 = 30 * 24 * 60 * 60;
const AUTHENTICATED_RESPONSE_MAX: usize = 128;
const RESPONSE_CHAIN_MAX_DEPTH: usize = 128;

#[derive(Debug, Clone)]
enum ResponsesOwner {
    AnonymousLocal,
    User(String),
}

impl ResponsesOwner {
    fn from_principal(principal: Option<Extension<RequestPrincipal>>) -> Self {
        principal
            .and_then(|Extension(principal)| principal.user_id)
            .map(Self::User)
            .unwrap_or(Self::AnonymousLocal)
    }
}

#[derive(Debug, Deserialize)]
pub struct ResponsesRequest {
    /// The request's id (see `post_responses`), set by the handler, never read
    /// from the body.
    #[serde(skip)]
    pub request_id: Option<String>,
    pub model: Option<String>,
    pub input: Value,
    pub previous_response_id: Option<String>,
    /// OpenAI `instructions`: this request's system message. As in OpenAI it
    /// replaces, not accumulates: a chained turn's earlier leading system
    /// message gives way to it.
    pub instructions: Option<String>,
    /// OpenAI `seed`, as on chat completions.
    pub seed: Option<u64>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<usize>,
    pub repeat_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub max_output_tokens: Option<u32>,
    pub max_tokens: Option<u32>,
    pub stop: Option<Value>,
    #[serde(default)]
    pub stream: bool,
    pub reasoning_effort: Option<String>,
    pub reasoning: Option<Value>,
    pub chat_template_kwargs: Option<Value>,
    /// Tool declarations. Forwarded to the chat path so the model's chat template
    /// renders its tool block — without this the template's `{% if tools %}` branch
    /// never fires and the model is never told any tools exist.
    pub tools: Option<Value>,
    /// Scheduler priority band, same top-level field the chat route reads.
    pub priority: Option<i64>,
    /// Run alone for a batch-independent answer (see `ChatRequest::deterministic`).
    #[serde(default)]
    pub deterministic: Option<bool>,
    /// Client metadata. `hipfire_priority` and `hipfire_deterministic` are read (see
    /// `request_priority`) -- Corrode carries them here.
    pub metadata: Option<Value>,
}

/// Scheduler priority for this request. The top-level `priority` field (the chat
/// route's convention) wins; `metadata.hipfire_priority` is accepted as a fallback
/// carrier. Absent or malformed -> None, and the scheduler applies its default —
/// clamping happens downstream, exactly as on the chat path.
fn request_priority(body: &ResponsesRequest) -> Option<i64> {
    body.priority
        .or_else(|| body.metadata.as_ref()?.get("hipfire_priority")?.as_i64())
}

/// Whether to run alone: the top-level `deterministic` field, else
/// `metadata.hipfire_deterministic`.
fn request_deterministic(body: &ResponsesRequest) -> Option<bool> {
    body.deterministic.or_else(|| {
        body.metadata
            .as_ref()?
            .get("hipfire_deterministic")?
            .as_bool()
    })
}

/// Whether the client asked to keep reasoning inline in the visible text. Mirrors the
/// chat route's `preserve_thinking` kwarg so both routes read the same switch.
fn preserve_thinking_kwarg(kwargs: Option<&Value>) -> bool {
    kwargs
        .and_then(|v| v.get("preserve_thinking"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// Split a raw generation into (reasoning, visible answer).
///
/// Mirrors `strip_visible_thinking`'s scan exactly, but keeps the reasoning instead of
/// discarding it, so the route can return it as its own field rather than forcing the
/// caller to choose between "gone" and "inline". `started_in_think` covers the usual
/// case where the template opened `<think>` in the generation prompt, so the stream has
/// a closing marker but no opening one.
pub(crate) fn split_thinking(text: &str, started_in_think: bool) -> (String, String) {
    let mut content = text.to_string();
    if started_in_think && !content.contains("<think>") && content.contains("</think>") {
        content = format!("<think>{content}");
    }
    let (mut reasoning, mut visible) = (String::new(), String::new());
    let mut rest = content.as_str();
    loop {
        let Some(open) = rest.find("<think>") else {
            visible.push_str(rest);
            break;
        };
        visible.push_str(&rest[..open]);
        let after_open = &rest[open + "<think>".len()..];
        let Some(close) = after_open.find("</think>") else {
            // Unterminated block: everything after the opener is reasoning.
            reasoning.push_str(after_open);
            break;
        };
        reasoning.push_str(&after_open[..close]);
        rest = &after_open[close + "</think>".len()..];
    }
    (
        reasoning.trim().to_string(),
        visible.replace("<|im_end|>", "").trim().to_string(),
    )
}

/// Normalize Responses-API tool declarations to the Chat-Completions shape chat
/// templates expect. The Responses API hoists the function fields to the top of the
/// tool object (`{"type":"function","name":…,"parameters":…}`); HF templates emit
/// `tool | tojson` verbatim and models are trained on the nested
/// `{"type":"function","function":{…}}` form. Already-nested entries, non-function
/// tool types (`web_search`, `mcp`, …) and non-array values pass through untouched.
fn normalize_tools(tools: Option<Value>) -> Option<Value> {
    let Some(Value::Array(items)) = tools else {
        return tools;
    };
    let normalized = items
        .into_iter()
        .map(|tool| {
            let flat = tool.get("type").and_then(Value::as_str) == Some("function")
                && tool.get("function").is_none();
            match (flat, tool) {
                (true, Value::Object(mut inner)) => {
                    inner.remove("type");
                    json!({ "type": "function", "function": Value::Object(inner) })
                }
                (_, tool) => tool,
            }
        })
        .collect();
    Some(Value::Array(normalized))
}

pub async fn post_responses(
    State(state): State<SharedState>,
    principal: Option<Extension<RequestPrincipal>>,
    accounting: Option<Extension<crate::accounting::RequestAccounting>>,
    headers: axum::http::HeaderMap,
    Json(mut body): Json<ResponsesRequest>,
) -> Response {
    // One id end to end: the caller's X-Request-Id (plus a unique suffix) names the
    // daemon session, the batch runner's log lines and the response, and comes back
    // in the response header.
    let request_id = crate::routes::chat::request_id_or_new(
        crate::routes::chat::caller_request_id(&headers).as_deref(),
    );
    body.request_id = Some(request_id.clone());
    let mut response = post_responses_inner(state, principal, accounting, body).await;
    if let Ok(v) = axum::http::HeaderValue::from_str(&request_id) {
        response.headers_mut().insert("x-request-id", v);
    }
    response
}

async fn post_responses_inner(
    state: SharedState,
    principal: Option<Extension<RequestPrincipal>>,
    accounting: Option<Extension<crate::accounting::RequestAccounting>>,
    body: ResponsesRequest,
) -> Response {
    let accounting = accounting.map(|Extension(accounting)| accounting);
    let scheduler_owner = principal
        .as_ref()
        .map(|Extension(principal)| scheduler_owner_from_principal(principal))
        .unwrap_or_default();
    let owner = ResponsesOwner::from_principal(principal);
    if body.stream {
        if let Some(refused) =
            crate::heatguard::refuse_unloaded_model(&state, body.model.as_deref()).await
        {
            return refused;
        }
        return stream_responses(state, body, owner, scheduler_owner, accounting)
            .await
            .into_response();
    }
    match execute_responses_owned(state, body, owner, scheduler_owner).await {
        Ok(body) => {
            if let Some(accounting) = &accounting {
                report_response_usage(accounting, &body);
            }
            Json(body).into_response()
        }
        Err(error) => error_response(error),
    }
}

/// Seconds a client is told to wait before retrying a 503: about what a
/// respawned worker takes to come back with its model.
pub(crate) const RETRY_AFTER_S: &str = "10";

/// The HTTP status an error body maps to. Typed by `type` and `code`, so a
/// client can tell a request that can never succeed (400, 404) from a server
/// that is coming back (503) from a failure (500) -- every one of them used to be
/// a 500, which clients retried blindly.
pub(crate) fn error_status(error: &Value) -> StatusCode {
    let inner = error.get("error");
    let field = |k: &str| inner.and_then(|e| e.get(k)).and_then(Value::as_str);
    match (field("type"), field("code")) {
        (_, Some("model_not_found")) => StatusCode::NOT_FOUND,
        (Some("invalid_request_error"), _) => StatusCode::BAD_REQUEST,
        (Some("service_unavailable"), _) => StatusCode::SERVICE_UNAVAILABLE,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

/// An error body as a response, with `Retry-After` on a 503.
pub(crate) fn error_response(error: Value) -> axum::response::Response {
    let status = error_status(&error);
    let mut response = (status, Json(error)).into_response();
    if status == StatusCode::SERVICE_UNAVAILABLE {
        response.headers_mut().insert(
            axum::http::header::RETRY_AFTER,
            axum::http::HeaderValue::from_static(RETRY_AFTER_S),
        );
    }
    response
}

/// The error body for a request the batch runner failed, by kind.
pub(crate) fn fail_body(kind: crate::batch_runner::FailKind, message: &str) -> Value {
    use crate::batch_runner::FailKind;
    match kind {
        FailKind::ContextLength => json!({"error": {
            "message": message, "type": "invalid_request_error", "code": "context_length_exceeded"}}),
        FailKind::Unavailable => json!({"error": {
            "message": message, "type": "service_unavailable", "code": "worker_unavailable"}}),
        FailKind::Server => json!({"error": {"message": message, "type": "server_error"}}),
    }
}

/// The error body for a failed `ensure_model_loaded`: a model that does not
/// exist is the caller's mistake (404); a load that failed -- the worker would not
/// start, ran out of memory, died -- or that heatguard's memory level refused is
/// worth retrying (503).
pub(crate) fn load_error_body(message: &str) -> Value {
    if message.starts_with("model not found") {
        json!({"error": {"message": message, "type": "invalid_request_error", "code": "model_not_found"}})
    } else if message.starts_with("memory pressure") {
        json!({"error": {"message": message, "type": "service_unavailable", "code": "memory_pressure"}})
    } else {
        json!({"error": {"message": message, "type": "service_unavailable", "code": "model_load_failed"}})
    }
}

pub(crate) async fn execute_responses(
    state: SharedState,
    body: ResponsesRequest,
) -> Result<Value, Value> {
    execute_responses_owned(
        state,
        body,
        ResponsesOwner::AnonymousLocal,
        hipfire_scheduler::WorkloadOwner::default(),
    )
    .await
}

pub(crate) async fn execute_responses_for_principal(
    state: SharedState,
    body: ResponsesRequest,
    principal: &RequestPrincipal,
    accounting: &crate::accounting::RequestAccounting,
) -> Result<Value, Value> {
    let owner = principal
        .user_id
        .clone()
        .map(ResponsesOwner::User)
        .unwrap_or(ResponsesOwner::AnonymousLocal);
    let result = execute_responses_owned(
        state,
        body,
        owner,
        scheduler_owner_from_principal(principal),
    )
    .await?;
    report_response_usage(accounting, &result);
    Ok(result)
}

/// The chat request a Responses request runs as.
fn chat_request(
    body: &ResponsesRequest,
    req_id: &str,
    messages: Vec<crate::routes::chat::ChatMessage>,
    stream: bool,
) -> ChatRequest {
    ChatRequest {
        request_id: Some(req_id.to_string()),
        model: body.model.clone(),
        messages,
        stream,
        temperature: body.temperature,
        top_p: body.top_p,
        top_k: body.top_k,
        repeat_penalty: body.repeat_penalty,
        presence_penalty: body.presence_penalty,
        frequency_penalty: body.frequency_penalty,
        max_tokens: body.max_output_tokens.or(body.max_tokens),
        stop: body.stop.clone(),
        priority: request_priority(body),
        deterministic: request_deterministic(body),
        tools: normalize_tools(body.tools.clone()),
        system: None,
        reasoning_effort: body.reasoning_effort.clone(),
        reasoning: body.reasoning.clone(),
        stream_options: None,
        chat_template_kwargs: body.chat_template_kwargs.clone(),
        ignore_eos: None,
        seed: body.seed,
    }
}

async fn execute_responses_owned(
    state: SharedState,
    body: ResponsesRequest,
    owner: ResponsesOwner,
    scheduler_owner: hipfire_scheduler::WorkloadOwner,
) -> Result<Value, Value> {
    let messages = prepare_response_messages(&state, &body, &owner).await?;

    let req_id = body
        .request_id
        .clone()
        .unwrap_or_else(|| Uuid::new_v4().to_string());
    let mut chat_body = chat_request(
        &body,
        &req_id,
        messages
            .iter()
            .map(prompt_message_to_chat_message)
            .collect(),
        false,
    );
    // Forward the current turn's image (if any) so the chat vision path and its
    // embedding cache pick it up; non-stream extraction happens inside
    // execute_blocking_chat.
    apply_vision_content(&mut chat_body.messages, &body.input);

    // Take the raw generation (reasoning included) from the chat path, then split it
    // here. What the client asked for decides *presentation*; it no longer decides
    // whether the reasoning is recoverable at all.
    let client_preserve = preserve_thinking_kwarg(body.chat_template_kwargs.as_ref());
    let mut internal_kwargs = body
        .chat_template_kwargs
        .clone()
        .unwrap_or_else(|| json!({}));
    if let Some(map) = internal_kwargs.as_object_mut() {
        map.insert("preserve_thinking".to_string(), Value::Bool(true));
    }
    chat_body.chat_template_kwargs = Some(internal_kwargs);

    let generated =
        match execute_blocking_chat_owned(state.clone(), chat_body, scheduler_owner).await {
            Ok(generated) => generated,
            Err(error) => return Err(error),
        };
    // Split the marked text: a `</think>` the answer quotes is not the end of
    // the reasoning. Then the marks come off.
    // A reply the token cap cut off inside the template's open think block has
    // no marker at all; `split_thinking` would read it as the answer.
    let (reasoning, visible) = if super::chat::cut_off_in_think(
        &generated.marked,
        generated.opened_think,
        generated.done.finish_reason.as_deref(),
    ) {
        (generated.marked.trim().to_string(), String::new())
    } else {
        split_thinking(&generated.marked, true)
    };
    let unmark = |s: String| hipfire_model::tokenizer::unmark_literal(&s).into_owned();
    let (reasoning, visible) = (unmark(reasoning), unmark(visible));
    let text = if client_preserve {
        generated.text.clone()
    } else {
        visible.clone()
    };

    let response_id = format!("resp_{req_id}");
    let mut stored = messages;
    // History carries the answer only — these models are trained not to re-see their
    // own prior reasoning (the templates drop it too).
    stored.push(Message {
        role: Role::Assistant,
        content: visible,
        tool_calls: Vec::new(),
        tool_call_id: None,
    });
    store_responses_context(
        &state,
        &owner,
        response_id.clone(),
        body.previous_response_id.clone(),
        stored,
    )
    .await?;

    Ok(response_json(
        &response_id,
        &generated.model,
        &text,
        &reasoning,
        &generated.done,
        &generated.tool_calls,
    ))
}

async fn prepare_response_messages(
    state: &SharedState,
    body: &ResponsesRequest,
    owner: &ResponsesOwner,
) -> Result<Vec<Message>, Value> {
    let mut messages = match responses_input_to_chat_messages(&body.input) {
        Ok(messages) => messages,
        Err(message) => {
            return Err(json!({"error": {"message": message, "type": "invalid_request_error"}}));
        }
    };

    if let Some(previous_id) = &body.previous_response_id {
        match load_responses_context(state, owner, previous_id).await {
            Ok(Some(mut previous)) => {
                previous.extend(messages);
                messages = previous;
            }
            Ok(None) => {
                return Err(json!({
                    "error": {
                        "message": format!("previous_response_id not found: {previous_id}"),
                        "type": "invalid_request_error"
                    }
                }));
            }
            Err(error) => return Err(server_context_error(error)),
        }
    }
    Ok(with_instructions(messages, body.instructions.as_deref()))
}

/// Put `instructions` first as the system message, replacing a leading one (a
/// chained turn's stored context carries the previous turn's).
fn with_instructions(mut messages: Vec<Message>, instructions: Option<&str>) -> Vec<Message> {
    let Some(text) = instructions.filter(|t| !t.is_empty()) else {
        return messages;
    };
    if messages.first().is_some_and(|m| m.role == Role::System) {
        messages.remove(0);
    }
    messages.insert(
        0,
        Message {
            role: Role::System,
            content: text.to_string(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        },
    );
    messages
}

/// Convert OpenAI *chat* tool calls into Responses `function_call` output items.
///
/// The two APIs carry the same call in different shapes: chat nests it under
/// `function: {name, arguments}` inside an assistant message, Responses makes each call a
/// top-level output item. `call_id` is what a caller echoes back on the follow-up turn,
/// so it is preserved from the chat id rather than minted fresh.
fn function_call_items(tool_calls: &[Value]) -> Vec<Value> {
    tool_calls
        .iter()
        .enumerate()
        .map(|(idx, call)| {
            let f = call.get("function");
            let name = f
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or_default();
            // Arguments stay a JSON *string*, as both APIs specify — parsing and
            // re-serialising here would silently reformat what the model emitted.
            let arguments = f
                .and_then(|f| f.get("arguments"))
                .and_then(Value::as_str)
                .unwrap_or("{}");
            let call_id = call
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("call_{idx}"));
            json!({
                "type": "function_call",
                "id": format!("fc_{call_id}"),
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
                "status": "completed",
            })
        })
        .collect()
}

fn response_json(
    response_id: &str,
    model: &str,
    text: &str,
    reasoning: &str,
    done: &hipfire_generate::DoneEvent,
    tool_calls: &[Value],
) -> Value {
    let prompt_tokens = done.prefill_tokens.unwrap_or(0);
    let completion_tokens = done.tokens;
    // A reply cut off by the token budget (or the session's KV capacity) is not a
    // finished answer. Reporting it `completed` let a client act on half a reply.
    let truncated = done.finish_reason.as_deref() == Some("length");
    let status = if truncated { "incomplete" } else { "completed" };
    let mut message = json!({
        "id": format!("msg_{response_id}"),
        "type": "message",
        "status": status,
        "role": "assistant",
        "content": [{
            "type": "output_text",
            "text": text,
            "annotations": []
        }]
    });
    // Reasoning rides alongside the answer rather than being folded into it, so a
    // caller can keep it (provenance, debugging) or ignore it without re-parsing
    // `<think>` back out of the prose. Omitted entirely when the model didn't think.
    if !reasoning.is_empty() {
        message["reasoning_content"] = Value::String(reasoning.to_string());
    }
    // Tool calls are output ITEMS beside the message, not fields on it. Dropping them
    // (as this did) leaves a caller unable to tell "the model chose not to call a tool"
    // from "the model called one and it was discarded" — both arrive as an empty
    // assistant message, and the generation cost is identical.
    let calls = function_call_items(tool_calls);
    let mut output = Vec::with_capacity(1 + calls.len());
    // The message leads only when it carries something; a pure tool-call turn has empty
    // text and would otherwise open with a blank message.
    if !text.is_empty() || calls.is_empty() {
        output.push(message);
    }
    output.extend(calls);
    let mut response = json!({
        "id": response_id,
        "object": "response",
        "model": model,
        "status": status,
        "output": output,
        "output_text": text,
        "usage": {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            // The part of the prompt a cached prefix covered: whether prefix reuse is
            // actually happening, per request.
            "input_tokens_details": {
                "cached_tokens": done.extra.get("cached_tokens").and_then(Value::as_u64).unwrap_or(0),
            },
        }
    });
    if truncated {
        response["incomplete_details"] = json!({ "reason": "max_output_tokens" });
    }
    // The same `timings` chat completions carry (a hipfire extension; OpenAI clients
    // ignore it): a client profiling its own requests -- Corrode's per-call
    // telemetry -- had token counts and nothing about where a request's time went.
    let timings: serde_json::Map<String, Value> = [
        ("ttft_ms", done.ttft_ms),
        ("decode_tok_s", done.decode_tok_s),
        ("tok_s", done.tok_s),
        ("prefill_ms", done.prefill_ms),
        ("prefill_tok_s", done.prefill_tok_s),
    ]
    .into_iter()
    .filter_map(|(k, v)| v.map(|v| (k.to_string(), json!(v))))
    .collect();
    if !timings.is_empty() {
        response["timings"] = Value::Object(timings);
    }
    response
}

async fn stream_responses(
    state: SharedState,
    body: ResponsesRequest,
    owner: ResponsesOwner,
    scheduler_owner: hipfire_scheduler::WorkloadOwner,
    accounting: Option<crate::accounting::RequestAccounting>,
) -> impl IntoResponse {
    let (tx, mut rx) = mpsc::channel::<Result<Event, Infallible>>(64);

    tokio::spawn(async move {
        let response_id = format!(
            "resp_{}",
            body.request_id
                .clone()
                .unwrap_or_else(|| Uuid::new_v4().simple().to_string())
        );
        let message_id = format!("msg_{response_id}");
        let req_id = response_id.clone();

        let messages = match prepare_response_messages(&state, &body, &owner).await {
            Ok(messages) => messages,
            Err(error) => {
                let _ = tx.send(Ok(sse_json_event("error", error))).await;
                return;
            }
        };

        let model_arg = crate::model::discovery::request_model(&state, body.model.as_ref()).await;
        let Some(model_arg) = model_arg else {
            let _ = tx
                .send(Ok(sse_json_event(
                    "error",
                    json!({"error": {"message": "no model specified", "type": "invalid_request_error"}}),
                )))
                .await;
            return;
        };

        let stop = match normalize_stop_sequences(body.stop.as_ref()) {
            Ok(stop) => stop,
            Err(message) => {
                let _ = tx
                    .send(Ok(sse_json_event(
                        "error",
                        json!({"error": {"message": message, "type": "invalid_request_error"}}),
                    )))
                    .await;
                return;
            }
        };

        let mut chat_messages = messages
            .iter()
            .map(prompt_message_to_chat_message)
            .collect::<Vec<_>>();
        apply_vision_content(&mut chat_messages, &body.input);
        let image_base64 = match extract_request_image_base64(&chat_messages) {
            Ok(image) => image,
            Err(message) => {
                let _ = tx
                    .send(Ok(sse_json_event(
                        "error",
                        json!({"error": {"message": message, "type": "invalid_request_error"}}),
                    )))
                    .await;
                return;
            }
        };

        let (request_max_tokens, required_max_seq) = {
            let cfg = state.config.lock().await;
            let requested = body.max_output_tokens.or(body.max_tokens);
            request_budget(&cfg, &model_arg, requested, image_base64.is_some())
        };

        let loaded = match ensure_model_loaded(&state, &model_arg, required_max_seq).await {
            Ok(loaded) => loaded,
            Err(e) => {
                let _ = tx
                    .send(Ok(sse_json_event(
                        "error",
                        json!({"error": {"message": e, "type": "server_error"}}),
                    )))
                    .await;
                return;
            }
        };

        // The batch path, as for a streamed chat completion: the runner batches
        // it with concurrent requests and reuses cached prompt prefixes. A request
        // with tools stays on the legacy path, as there.
        let chat_body = chat_request(&body, &req_id, chat_messages.clone(), true);
        let (bt_take, _inflight_guard) = crate::routes::chat::batch_route(
            &state,
            &loaded,
            &chat_body,
            stop.as_ref(),
            image_base64.is_some(),
            &req_id,
        );
        if bt_take && chat_body.tools.is_none() {
            let (controls, mut batch_rx) = match crate::routes::chat::submit_batch_job(
                &state,
                &chat_body,
                &model_arg,
                &loaded,
                &req_id,
                request_max_tokens,
                scheduler_owner.clone(),
            )
            .await
            {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx
                        .send(Ok(sse_json_event(
                            "error",
                            json!({"error": {"message": e, "type": "server_error"}}),
                        )))
                        .await;
                    return;
                }
            };
            let _ = tx
                .send(Ok(sse_json_event(
                    "response.created",
                    response_created_json(&response_id, &model_arg),
                )))
                .await;
            let _ = tx
                .send(Ok(sse_json_event(
                    "response.output_item.added",
                    response_output_item_added_json(&response_id, &message_id),
                )))
                .await;
            let client_preserve = preserve_thinking_kwarg(body.chat_template_kwargs.as_ref());
            let mut think_filter = ThinkStreamFilter::for_controls(&controls, loaded.thinks);
            let (mut output_text, mut reasoning_text) = (String::new(), String::new());
            let admitted = std::time::Instant::now();
            let mut first_token: Option<std::time::Instant> = None;
            let (mut n_tokens, mut finish_reason, mut done_json) =
                (0u32, "stop".to_string(), Value::Null);
            loop {
                // Select on the client too: queued, no token arrives to notice it.
                let event = tokio::select! {
                    e = batch_rx.recv() => e,
                    _ = tx.closed() => return,
                };
                match event {
                    Some(crate::batch_runner::BatchEvent::Token(t)) => {
                        if tx.is_closed() {
                            // Dropping the receiver ends the session in the runner.
                            state.batch_inbox.lock().await.remove(&req_id);
                            return;
                        }
                        first_token.get_or_insert_with(std::time::Instant::now);
                        n_tokens += 1;
                        for delta in think_filter.observe(&t, client_preserve) {
                            let (text, event_name) = match delta {
                                AssistantDelta::Content(text) => {
                                    output_text.push_str(&text);
                                    (text, "response.output_text.delta")
                                }
                                AssistantDelta::Reasoning(text) => {
                                    reasoning_text.push_str(&text);
                                    (text, "response.reasoning.delta")
                                }
                            };
                            let event =
                                response_output_text_delta_json(&response_id, &message_id, &text);
                            let _ = tx.send(Ok(sse_json_event(event_name, event))).await;
                        }
                    }
                    Some(crate::batch_runner::BatchEvent::Done(done)) => {
                        if let Some(r) = done.get("finish_reason").and_then(|v| v.as_str()) {
                            finish_reason = r.to_string();
                        }
                        done_json = done;
                        break;
                    }
                    Some(crate::batch_runner::BatchEvent::Error(kind, e)) => {
                        let _ = tx
                            .send(Ok(sse_json_event("error", fail_body(kind, &e))))
                            .await;
                        return;
                    }
                    None => break,
                }
            }
            let done = crate::routes::chat::batched_done_event(
                &req_id,
                done_json,
                finish_reason,
                first_token.map(|f| f.duration_since(admitted)),
                admitted.elapsed(),
                n_tokens,
            );
            finish_stream(
                &tx,
                &state,
                &owner,
                &body,
                messages,
                &response_id,
                &message_id,
                &model_arg,
                &output_text,
                &reasoning_text,
                &done,
                accounting.as_ref(),
            )
            .await;
            return;
        }

        if let Err(e) = wait_for_prefill_scheduler_turn(
            &state,
            &req_id,
            &loaded.model_path,
            &chat_messages,
            request_priority(&body),
            scheduler_owner,
        )
        .await
        {
            let _ = tx
                .send(Ok(sse_json_event(
                    "error",
                    json!({"error": {"message": e, "type": "server_error"}}),
                )))
                .await;
            return;
        }

        let (mut gen_req, think_filter) = {
            let cfg = state.config.lock().await;
            // Per-model overrides (thinking, reasoning_effort) apply here as on the
            // chat route; the global config alone ignored them on this path.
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
                    &chat_messages,
                    GenerationSamplingPolicy::from_defaults(
                        cfg.temperature,
                        cfg.top_p,
                        cfg.repeat_penalty,
                        cfg.max_tokens,
                        body.temperature,
                        body.top_p,
                        body.top_k,
                        body.repeat_penalty,
                        Some(request_max_tokens),
                    ),
                    loaded.worker_key_id,
                    normalize_tools(body.tools.clone()),
                    None,
                    stop,
                    image_base64,
                    controls,
                ),
                think_filter,
            )
        };

        gen_req.seed = body.seed;
        let _ = tx
            .send(Ok(sse_json_event(
                "response.created",
                response_created_json(&response_id, &model_arg),
            )))
            .await;
        let _ = tx
            .send(Ok(sse_json_event(
                "response.output_item.added",
                response_output_item_added_json(&response_id, &message_id),
            )))
            .await;

        let mut engine_guard = state.lock_engine().await;
        // Borrowed, never moved out — an owned `DaemonEngine` dropped on any
        // early exit would `kill_on_drop` (SIGKILL) the inference worker.
        let engine = match engine_guard.as_mut() {
            Some(engine) => engine,
            None => {
                let _ = tx
                    .send(Ok(sse_json_event(
                        "error",
                        json!({"error": {"message": "daemon not running", "type": "server_error"}}),
                    )))
                    .await;
                return;
            }
        };

        if !loaded.cache_capable {
            if let Err(e) = engine.reset().await {
                let _ = tx
                    .send(Ok(sse_json_event(
                        "error",
                        json!({"error": {"message": e.to_string(), "type": "server_error"}}),
                    )))
                    .await;
                return;
            }
        }

        let mut output_text = String::new();
        let client_preserve = preserve_thinking_kwarg(body.chat_template_kwargs.as_ref());
        // The template opens `<think>` in the generation prompt, so the stream starts
        // mid-reasoning and no opening marker ever arrives — default() would misread
        // the whole reasoning block as answer text.
        let mut think_filter = think_filter;
        let mut reasoning_text = String::new();
        // Captured before the move so a client disconnect can cooperatively
        // cancel this exact request in the worker (SIGUSR1 + drain).
        let gen_req_id = gen_req.id.clone();
        let result = engine
            .generate_streaming_events_controlled(gen_req, |event| {
                if tx.is_closed() {
                    return GenerateStreamControl::Cancel;
                }
                if let GenerateStreamEvent::Token(token) = event {
                    for delta in think_filter.observe(&token, client_preserve) {
                        // Reasoning streams on its own event so a client can render or
                        // drop it; previously these deltas were discarded outright.
                        let (text, event_name) = match delta {
                            AssistantDelta::Content(text) => {
                                output_text.push_str(&text);
                                (text, "response.output_text.delta")
                            }
                            AssistantDelta::Reasoning(text) => {
                                reasoning_text.push_str(&text);
                                (text, "response.reasoning.delta")
                            }
                        };
                        let event =
                            response_output_text_delta_json(&response_id, &message_id, &text);
                        match tx.try_send(Ok(sse_json_event(event_name, event))) {
                            Ok(()) => {}
                            Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                                return GenerateStreamControl::Cancel;
                            }
                            Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => {}
                        }
                    }
                }
                GenerateStreamControl::Continue
            })
            .await;

        match result {
            Ok(Some(done)) => {
                finish_stream(
                    &tx,
                    &state,
                    &owner,
                    &body,
                    messages,
                    &response_id,
                    &message_id,
                    &model_arg,
                    &output_text,
                    &reasoning_text,
                    &done,
                    accounting.as_ref(),
                )
                .await;
            }
            Ok(None) => {
                // Cooperatively cancel and keep the worker + loaded model
                // resident, as the chat routes do; only discard the engine
                // (SIGKILL-on-drop) if the drain fails, since unread events
                // would corrupt the next request.
                let drained = engine.abort_and_drain(&gen_req_id).await;
                match drained {
                    Ok(()) => {
                        tracing::info!(
                            response_id = %response_id,
                            "responses stream client disconnected; cancelled generation, worker retained"
                        );
                    }
                    Err(e) => {
                        tracing::warn!(
                            response_id = %response_id, error = %e,
                            "responses stream cancel/drain failed; dropping daemon"
                        );
                        *engine_guard = None;
                        crate::routes::chat::clear_loaded_model_state_for_failed_daemon(&state)
                            .await;
                    }
                }
            }
            Err(e) => {
                let _ = tx
                    .send(Ok(sse_json_event(
                        "error",
                        json!({"error": {"message": e.to_string(), "type": "server_error"}}),
                    )))
                    .await;
            }
        }
    });

    let stream = async_stream::stream! {
        while let Some(item) = rx.recv().await {
            yield item;
        }
    };
    Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(std::time::Duration::from_secs(10))
            .text("prefill"),
    )
}

/// The end of a streamed response, on either path: store the turn, then send the
/// done events with the cleaned answer.
#[allow(clippy::too_many_arguments)]
async fn finish_stream(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    state: &SharedState,
    owner: &ResponsesOwner,
    body: &ResponsesRequest,
    messages: Vec<Message>,
    response_id: &str,
    message_id: &str,
    model_arg: &str,
    output_text: &str,
    reasoning_text: &str,
    done: &hipfire_generate::DoneEvent,
    accounting: Option<&crate::accounting::RequestAccounting>,
) {
    if let Some(accounting) = accounting {
        accounting.report_text(
            done.prefill_tokens.unwrap_or(0) as u64,
            done.tokens as u64,
            0,
        );
    }
    // Already split by the stream filter — reasoning went out on its own
    // event. What is left gets the cleanup a non-streamed reply gets: a
    // stray turn header the model picked as a near-tie (`<|im_start|>
    // assistant` ahead of the answer, or `<|im_start|>user` after it)
    // was streamed, and then returned as the answer and stored as the
    // assistant turn. The deltas already sent cannot be taken back; the
    // `done` events, which a client takes as the answer, can.
    let output_text = crate::routes::chat::clean_reply_text(output_text);
    let mut stored = messages;
    stored.push(Message {
        role: Role::Assistant,
        content: output_text.clone(),
        tool_calls: Vec::new(),
        tool_call_id: None,
    });
    if let Err(error) = store_responses_context(
        state,
        owner,
        response_id.to_string(),
        body.previous_response_id.clone(),
        stored,
    )
    .await
    {
        let _ = tx.send(Ok(sse_json_event("error", error))).await;
        return;
    }

    let _ = tx
        .send(Ok(sse_json_event(
            "response.output_text.done",
            response_output_text_done_json(response_id, message_id, &output_text),
        )))
        .await;
    let _ = tx
        .send(Ok(sse_json_event(
            "response.output_item.done",
            response_output_item_done_json(response_id, message_id, &output_text),
        )))
        .await;
    let final_event = if done.finish_reason.as_deref() == Some("length") {
        "response.incomplete"
    } else {
        "response.completed"
    };
    let _ = tx
        .send(Ok(sse_json_event(
            final_event,
            response_json(
                response_id,
                model_arg,
                &output_text,
                reasoning_text,
                done,
                // Streaming does not gather tool calls: this path accumulates
                // text deltas, and a call would have to arrive as its own
                // event sequence (`response.output_item.added` for a
                // `function_call`, then argument deltas). Not wired here, so
                // the non-streaming path is fixed and this one is unchanged
                // rather than half-emitting.
                &[],
            ),
        )))
        .await;
}

fn report_response_usage(accounting: &crate::accounting::RequestAccounting, body: &Value) {
    let usage = &body["usage"];
    accounting.report_text(
        usage["input_tokens"].as_u64().unwrap_or(0),
        usage["output_tokens"].as_u64().unwrap_or(0),
        0,
    );
}

fn sse_json_event(event: &str, data: Value) -> Event {
    Event::default()
        .event(event)
        .data(serde_json::to_string(&data).unwrap())
}

fn response_created_json(response_id: &str, model: &str) -> Value {
    json!({
        "type": "response.created",
        "response": {
            "id": response_id,
            "object": "response",
            "model": model,
            "status": "in_progress",
            "output": [],
        }
    })
}

fn response_output_item_added_json(response_id: &str, message_id: &str) -> Value {
    json!({
        "type": "response.output_item.added",
        "response_id": response_id,
        "output_index": 0,
        "item": {
            "id": message_id,
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [],
        }
    })
}

fn response_output_text_delta_json(response_id: &str, message_id: &str, delta: &str) -> Value {
    json!({
        "type": "response.output_text.delta",
        "response_id": response_id,
        "item_id": message_id,
        "output_index": 0,
        "content_index": 0,
        "delta": delta,
    })
}

fn response_output_text_done_json(response_id: &str, message_id: &str, text: &str) -> Value {
    json!({
        "type": "response.output_text.done",
        "response_id": response_id,
        "item_id": message_id,
        "output_index": 0,
        "content_index": 0,
        "text": text,
    })
}

fn response_output_item_done_json(response_id: &str, message_id: &str, text: &str) -> Value {
    json!({
        "type": "response.output_item.done",
        "response_id": response_id,
        "output_index": 0,
        "item": {
            "id": message_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": text,
                "annotations": []
            }],
        }
    })
}

/// The raw content of the last user item in `input`, returned only when it
/// carries an image part. Forwarding this (rather than the flattened text) to
/// the chat path is what gives the Responses API vision — and, downstream, the
/// shared vision-embedding cache.
fn last_user_image_content(input: &Value) -> Option<Value> {
    let items = match input {
        Value::Array(items) => items.as_slice(),
        Value::Object(obj) => obj.get("messages").and_then(Value::as_array)?.as_slice(),
        _ => return None,
    };
    let last_user = items
        .iter()
        .rev()
        .find(|it| it.get("role").and_then(Value::as_str) == Some("user"))?;
    let content = last_user.get("content")?;
    let has_image = content
        .as_array()
        .map(|parts| {
            parts
                .iter()
                .any(|p| p.get("type").and_then(Value::as_str) == Some("image_url"))
        })
        .unwrap_or(false);
    has_image.then(|| content.clone())
}

/// Override the last user message's content with the original multimodal input
/// (text + image parts) so the chat vision path can extract the image. Image
/// constraints match chat: a single png/jpeg data URL in the last user turn.
fn apply_vision_content(messages: &mut [ChatMessage], input: &Value) {
    if let Some(content) = last_user_image_content(input) {
        if let Some(message) = messages.iter_mut().rev().find(|m| m.role == "user") {
            message.content = Some(content);
        }
    }
}

fn responses_input_to_chat_messages(input: &Value) -> Result<Vec<Message>, String> {
    match input {
        Value::String(text) => Ok(vec![user_message(text.clone())]),
        Value::Array(items) => {
            let mut out = Vec::new();
            for item in items {
                push_response_item(&mut out, item)?;
            }
            if out.is_empty() {
                return Err("responses input must contain at least one item".to_string());
            }
            Ok(out)
        }
        Value::Object(obj) => {
            let Some(Value::Array(messages)) = obj.get("messages") else {
                return Err("responses object input must include messages array".to_string());
            };
            let mut out = Vec::new();
            for item in messages {
                push_response_item(&mut out, item)?;
            }
            if out.is_empty() {
                return Err("responses input.messages must contain at least one item".to_string());
            }
            Ok(out)
        }
        _ => Err("responses input must be a string, array, or messages object".to_string()),
    }
}

/// Append one Responses input item. `function_call` and `function_call_output`
/// are typed items with no `role`; read as role messages they became empty USER
/// turns, so a replayed tool conversation reached the template as nonsense and
/// every step re-prefilled its whole transcript inside one message.
///
/// A `function_call` joins the assistant message it follows, as the Responses API
/// splits one assistant turn into a message item plus its call items.
fn push_response_item(out: &mut Vec<Message>, item: &Value) -> Result<(), String> {
    match item.get("type").and_then(Value::as_str) {
        Some("function_call") => {
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| "function_call item needs a name".to_string())?;
            let arguments = match item.get("arguments") {
                Some(Value::String(raw)) => {
                    serde_json::from_str(raw).unwrap_or_else(|_| json!({"_raw": raw}))
                }
                Some(value) => value.clone(),
                None => json!({}),
            };
            let call = ToolCall {
                id: item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                name: name.to_string(),
                arguments,
            };
            match out.last_mut() {
                Some(last) if last.role == Role::Assistant => last.tool_calls.push(call),
                _ => out.push(Message {
                    role: Role::Assistant,
                    content: String::new(),
                    tool_calls: vec![call],
                    tool_call_id: None,
                }),
            }
        }
        Some("function_call_output") => out.push(Message {
            role: Role::Tool,
            content: item
                .get("output")
                .map(response_content_to_text)
                .transpose()?
                .unwrap_or_default(),
            tool_calls: Vec::new(),
            tool_call_id: item
                .get("call_id")
                .and_then(Value::as_str)
                .map(str::to_string),
        }),
        _ => out.push(response_item_to_message(item)?),
    }
    Ok(())
}

fn response_item_to_message(item: &Value) -> Result<Message, String> {
    let Some(obj) = item.as_object() else {
        return Err("responses input array items must be objects".to_string());
    };
    let role = obj.get("role").and_then(Value::as_str).unwrap_or("user");
    let content = obj
        .get("content")
        .map(response_content_to_text)
        .transpose()?
        .unwrap_or_default();
    let role = match role {
        "system" => Role::System,
        "developer" => Role::Developer,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => return Err(format!("unsupported responses role: {other}")),
    };
    Ok(Message {
        role,
        content,
        tool_calls: Vec::new(),
        tool_call_id: None,
    })
}

fn response_content_to_text(content: &Value) -> Result<String, String> {
    match content {
        Value::String(text) => Ok(text.clone()),
        Value::Array(parts) => {
            let mut text = String::new();
            for part in parts {
                if let Some(s) = part.as_str() {
                    text.push_str(s);
                    continue;
                }
                let Some(obj) = part.as_object() else {
                    continue;
                };
                let part_type = obj.get("type").and_then(Value::as_str);
                if matches!(
                    part_type,
                    Some("input_text" | "output_text" | "text") | None
                ) {
                    if let Some(s) = obj
                        .get("text")
                        .or_else(|| obj.get("content"))
                        .and_then(Value::as_str)
                    {
                        text.push_str(s);
                    }
                }
            }
            Ok(text)
        }
        Value::Null => Ok(String::new()),
        other => Err(format!("unsupported responses content shape: {}", other)),
    }
}

fn user_message(content: String) -> Message {
    Message {
        role: Role::User,
        content,
        tool_calls: Vec::new(),
        tool_call_id: None,
    }
}

fn prompt_message_to_chat_message(message: &Message) -> ChatMessage {
    let role = match message.role {
        Role::System => "system",
        Role::Developer => "developer",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    // Carried in the OpenAI shape the chat path parses back
    // (`parse_openai_tool_calls`); dropped here, the calls never reached the template.
    let tool_calls = (!message.tool_calls.is_empty()).then(|| {
        message
            .tool_calls
            .iter()
            .map(|call| {
                json!({
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments.to_string()},
                })
            })
            .collect()
    });
    ChatMessage {
        role: role.to_string(),
        content: Some(Value::String(message.content.clone())),
        tool_calls,
        tool_call_id: message.tool_call_id.clone(),
        ..Default::default()
    }
}

async fn load_responses_context(
    state: &SharedState,
    owner: &ResponsesOwner,
    response_id: &str,
) -> Result<Option<Vec<Message>>, String> {
    match owner {
        ResponsesOwner::AnonymousLocal => Ok(state
            .responses_contexts
            .lock()
            .await
            .get(response_id)
            .map(|ctx| ctx.messages.clone())),
        ResponsesOwner::User(user_id) => {
            let store = state.access.store()?;
            let user_id = user_id.clone();
            let response_id = response_id.to_string();
            let record = tokio::task::spawn_blocking(move || {
                let now = response_now_secs();
                store.prune_responses_expired(now)?;
                load_owned_record_with_chain(&store, &user_id, &response_id, now)
            })
            .await
            .map_err(|error| format!("Responses storage task failed: {error}"))?
            .map_err(|error| error.to_string())?;
            record
                .map(|record| {
                    serde_json::from_slice::<Vec<Message>>(&record.payload)
                        .map_err(|error| format!("persisted Responses context is invalid: {error}"))
                })
                .transpose()
        }
    }
}

async fn store_responses_context(
    state: &SharedState,
    owner: &ResponsesOwner,
    response_id: String,
    parent_response_id: Option<String>,
    messages: Vec<Message>,
) -> Result<(), Value> {
    match owner {
        ResponsesOwner::AnonymousLocal => {
            let max = responses_state_max();
            if max == 0 {
                return Ok(());
            }
            {
                let mut contexts = state.responses_contexts.lock().await;
                contexts.insert(response_id.clone(), StoredResponsesContext { messages });
            }
            let mut order = state.responses_order.lock().await;
            order.retain(|id| id != &response_id);
            order.push_back(response_id);
            while order.len() > max {
                if let Some(evicted) = order.pop_front() {
                    state.responses_contexts.lock().await.remove(&evicted);
                }
            }
            Ok(())
        }
        ResponsesOwner::User(user_id) => {
            let payload = serde_json::to_vec(&messages).map_err(|error| {
                server_context_error(format!("failed to serialize Responses context: {error}"))
            })?;
            let store = state.access.store().map_err(server_context_error)?;
            let user_id = user_id.clone();
            let now = response_now_secs();
            tokio::task::spawn_blocking(move || {
                if let Some(parent) = &parent_response_id {
                    ensure_chain_can_extend(&store, &user_id, parent, now)?;
                }
                store.put_response_bounded(
                    &ResponseContextRecord {
                        user_id,
                        response_id,
                        parent_response_id,
                        created_at: now,
                        updated_at: now,
                        expires_at: now.saturating_add(AUTHENTICATED_RESPONSE_TTL_SECS),
                        payload,
                    },
                    AUTHENTICATED_RESPONSE_MAX,
                )
            })
            .await
            .map_err(|error| {
                server_context_error(format!("Responses storage task failed: {error}"))
            })?
            .map_err(context_store_error)
        }
    }
}

fn load_owned_record_with_chain(
    store: &hipfire_auth::AccessStore,
    user_id: &str,
    response_id: &str,
    now: u64,
) -> Result<Option<ResponseContextRecord>, hipfire_auth::AuthError> {
    let Some(root) = store.get_response(user_id, response_id)? else {
        return Ok(None);
    };
    if root.expires_at <= now {
        return Ok(None);
    }
    let mut parent = root.parent_response_id.clone();
    let mut depth = 1usize;
    while let Some(parent_id) = parent {
        depth += 1;
        if depth > RESPONSE_CHAIN_MAX_DEPTH {
            return Ok(None);
        }
        let Some(record) = store.get_response(user_id, &parent_id)? else {
            return Ok(None);
        };
        if record.expires_at <= now {
            return Ok(None);
        }
        parent = record.parent_response_id;
    }
    Ok(Some(root))
}

fn ensure_chain_can_extend(
    store: &hipfire_auth::AccessStore,
    user_id: &str,
    parent_id: &str,
    now: u64,
) -> Result<(), hipfire_auth::AuthError> {
    let Some(parent) = load_owned_record_with_chain(store, user_id, parent_id, now)? else {
        return Err(hipfire_auth::AuthError::Invalid(
            "previous_response_id not found".into(),
        ));
    };
    let mut depth = 1usize;
    let mut cursor = parent.parent_response_id;
    while let Some(parent_id) = cursor {
        depth += 1;
        if depth >= RESPONSE_CHAIN_MAX_DEPTH {
            return Err(hipfire_auth::AuthError::Invalid(format!(
                "Responses chain depth exceeds {RESPONSE_CHAIN_MAX_DEPTH}"
            )));
        }
        let Some(record) = store.get_response(user_id, &parent_id)? else {
            return Err(hipfire_auth::AuthError::Invalid(
                "previous_response_id not found".into(),
            ));
        };
        cursor = record.parent_response_id;
    }
    Ok(())
}

fn context_store_error(error: hipfire_auth::AuthError) -> Value {
    match error {
        hipfire_auth::AuthError::Invalid(message) => json!({
            "error": {"message": message, "type": "invalid_request_error"}
        }),
        other => server_context_error(other.to_string()),
    }
}

fn server_context_error(message: impl Into<String>) -> Value {
    json!({"error": {"message": message.into(), "type": "server_error"}})
}

fn response_now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn responses_state_max() -> usize {
    std::env::var("HIPFIRE_RESPONSES_STATE_MAX")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        // Contexts are the message text only; a few MB at this cap. 128 was
        // smaller than one RPG scene's slots times their turns.
        .unwrap_or(2048)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The DoneEvent the response-shape tests share.
    fn done_event() -> hipfire_generate::DoneEvent {
        hipfire_generate::DoneEvent {
            id: "req".to_string(),
            tokens: 3,
            tok_s: None,
            prefill_tokens: Some(7),
            prefill_ms: None,
            prefill_tok_s: None,
            decode_tok_s: None,
            ttft_ms: None,
            finish_reason: Some("stop".to_string()),
            response_id: None,
            extra: Default::default(),
        }
    }

    // Responses usage says how much of the prompt a cached prefix covered.
    #[test]
    fn instructions_replace_the_leading_system_message() {
        let msg = |role, c: &str| Message {
            role,
            content: c.to_string(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        };
        let chained = vec![msg(Role::System, "old"), msg(Role::User, "hi")];
        let out = with_instructions(chained, Some("new"));
        assert_eq!(out.len(), 2);
        assert_eq!(
            (out[0].role == Role::System, out[0].content.as_str()),
            (true, "new")
        );
        let out = with_instructions(vec![msg(Role::User, "hi")], Some("sys"));
        assert_eq!(out[0].content, "sys");
        assert_eq!(out[1].content, "hi");
        assert_eq!(
            with_instructions(vec![msg(Role::User, "hi")], None).len(),
            1
        );
    }

    #[test]
    fn response_usage_reports_cached_tokens() {
        let mut done = done_event();
        done.extra
            .insert("cached_tokens".into(), serde_json::json!(5));
        let body = response_json("resp_1", "qwen", "hi", "", &done, &[]);
        assert_eq!(body["usage"]["input_tokens_details"]["cached_tokens"], 5);
        let body = response_json("resp_1", "qwen", "hi", "", &done_event(), &[]);
        assert_eq!(body["usage"]["input_tokens_details"]["cached_tokens"], 0);
    }

    // only the split test needs this — the route itself no longer strips
    use crate::routes::chat::strip_visible_thinking;
    use std::collections::BTreeSet;

    use hipfire_auth::{AuthKind, NewUser, RatePolicyOverride, Scope};
    use hipfire_config::{HipfireConfig, LoadedConfig};

    fn test_state(directory: &std::path::Path) -> SharedState {
        crate::AppState::new_loaded_with_directories(
            LoadedConfig::from_config(HipfireConfig::default()),
            directory.join("training"),
            directory.join("access"),
        )
    }

    fn create_user(state: &SharedState, name: &str) -> String {
        state
            .access
            .store()
            .unwrap()
            .create_user(
                NewUser {
                    name: name.into(),
                    rate_policy: RatePolicyOverride::default(),
                },
                1,
            )
            .unwrap()
            .id
    }

    // Reasoning must come back as its own value, not be destroyed or left inline for the
    // caller to re-parse. The split has to agree with `strip_visible_thinking` on the
    // visible half, or the two routes would disagree about what the answer is.
    #[test]
    fn split_thinking_separates_reasoning_from_the_answer() {
        // the usual shape: template opened <think>, so only the closer is in the stream
        let (r, v) = split_thinking("weighing it up\n</think>\n\nThe answer is 391.", true);
        assert_eq!(r, "weighing it up");
        assert_eq!(v, "The answer is 391.");
        assert_eq!(
            v,
            strip_visible_thinking(
                "weighing it up\n</think>\n\nThe answer is 391.".into(),
                false,
                true
            )
        );

        // explicit block mid-stream
        let (r, v) = split_thinking("a<think>hmm</think>b", false);
        assert_eq!((r.as_str(), v.as_str()), ("hmm", "ab"));

        // no thinking at all -> empty reasoning, answer untouched
        let (r, v) = split_thinking("just an answer", true);
        assert!(r.is_empty());
        assert_eq!(v, "just an answer");

        // No closer and no opener: `split_thinking` alone cannot tell a cut-off
        // thought from a model that did not think, so it keeps the text as the
        // answer. The route decides the cut-off case first, from the finish
        // reason (`chat::cut_off_in_think`).
        let (r, v) = split_thinking("still reasoning when the cap hit", true);
        assert!(r.is_empty(), "no closer and no opener -> not reasoning");
        assert_eq!(v, "still reasoning when the cap hit");
        let (r, v) = split_thinking("<think>cut off mid thought", false);
        assert_eq!(r, "cut off mid thought");
        assert!(v.is_empty());
    }

    #[test]
    fn preserve_thinking_kwarg_reads_the_same_switch_as_the_chat_route() {
        assert!(preserve_thinking_kwarg(Some(
            &json!({"preserve_thinking": true})
        )));
        assert!(!preserve_thinking_kwarg(Some(
            &json!({"preserve_thinking": false})
        )));
        assert!(!preserve_thinking_kwarg(Some(
            &json!({"enable_thinking": true})
        )));
        assert!(!preserve_thinking_kwarg(None));
    }

    // Responses-API tools arrive flat; chat templates render `tool | tojson` verbatim and
    // models are trained on the nested form, so the flat shape must be lifted. Built-in
    // tool types and already-nested entries must survive untouched.
    #[test]
    fn responses_tools_are_normalized_to_the_nested_chat_shape() {
        let flat = json!([{"type": "function", "name": "read_file",
                           "parameters": {"type": "object", "properties": {}}}]);
        let out = normalize_tools(Some(flat)).unwrap();
        assert_eq!(out[0]["type"], "function");
        assert_eq!(out[0]["function"]["name"], "read_file");
        // the hoisted `type` must not be duplicated inside the nested object
        assert!(out[0]["function"].get("type").is_none());

        // already nested -> unchanged
        let nested = json!([{"type": "function", "function": {"name": "list_dir"}}]);
        assert_eq!(normalize_tools(Some(nested.clone())).unwrap(), nested);

        // non-function tool types and absent tools pass through
        let builtin = json!([{"type": "web_search"}]);
        assert_eq!(normalize_tools(Some(builtin.clone())).unwrap(), builtin);
        assert!(normalize_tools(None).is_none());
    }

    // The scheduler band must survive the wire: top-level `priority` (chat convention)
    // wins, Corrode's `metadata.hipfire_priority` is honored as the fallback, and
    // anything absent or malformed falls through to None so the scheduler's default
    // applies — never an error.
    #[test]
    fn request_priority_reads_body_field_then_metadata_then_defaults() {
        let request = |body: Value| serde_json::from_value::<ResponsesRequest>(body).unwrap();

        // metadata carrier, exactly as Corrode sends it
        let body = request(json!({"input": "hi", "metadata": {"hipfire_priority": 255}}));
        assert_eq!(request_priority(&body), Some(255));

        // top-level field wins over metadata
        let body =
            request(json!({"input": "hi", "priority": 0, "metadata": {"hipfire_priority": 255}}));
        assert_eq!(request_priority(&body), Some(0));

        // absent -> None -> scheduler default downstream
        assert_eq!(request_priority(&request(json!({"input": "hi"}))), None);

        // garbage -> None, not an error
        let body = request(json!({"input": "hi", "metadata": {"hipfire_priority": "high"}}));
        assert_eq!(request_priority(&body), None);
        let body = request(json!({"input": "hi", "metadata": "not-an-object"}));
        assert_eq!(request_priority(&body), None);
    }

    #[test]
    fn responses_string_input_becomes_user_message() {
        let messages = responses_input_to_chat_messages(&json!("hello")).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, Role::User);
        assert_eq!(messages[0].content, "hello");
    }

    #[test]
    fn invalid_responses_errors_return_bad_request_status() {
        let error = json!({"error": {"message": "bad", "type": "invalid_request_error"}});
        assert_eq!(error_status(&error), StatusCode::BAD_REQUEST);

        let error = json!({"error": {"message": "bad", "type": "server_error"}});
        assert_eq!(error_status(&error), StatusCode::INTERNAL_SERVER_ERROR);
    }

    // Each failure kind maps to the status a client acts on: never retry a 400 or
    // 404, retry a 503 after Retry-After, and a 500 is a real fault.
    #[test]
    fn failures_map_to_typed_statuses() {
        use crate::batch_runner::FailKind;
        let status = |v: &Value| error_status(v);
        assert_eq!(
            status(&fail_body(FailKind::ContextLength, "x")),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            fail_body(FailKind::ContextLength, "x")["error"]["code"],
            "context_length_exceeded"
        );
        assert_eq!(
            status(&fail_body(FailKind::Unavailable, "x")),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            status(&fail_body(FailKind::Server, "x")),
            StatusCode::INTERNAL_SERVER_ERROR
        );
        assert_eq!(
            status(&load_error_body("model not found: nope")),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            status(&load_error_body("hipMalloc failed")),
            StatusCode::SERVICE_UNAVAILABLE
        );

        let r = error_response(fail_body(FailKind::Unavailable, "respawning"));
        assert_eq!(r.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(r.headers()[axum::http::header::RETRY_AFTER], RETRY_AFTER_S);
        let r = error_response(fail_body(FailKind::ContextLength, "too long"));
        assert!(r.headers().get(axum::http::header::RETRY_AFTER).is_none());
    }

    #[test]
    fn responses_array_input_extracts_text_parts() {
        let messages = responses_input_to_chat_messages(&json!([
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "hello"},
                    {"type": "input_text", "text": " world"}
                ]
            }
        ]))
        .unwrap();
        assert_eq!(messages[0].content, "hello world");
    }

    #[test]
    fn responses_object_input_reads_messages() {
        let messages = responses_input_to_chat_messages(&json!({
            "messages": [{
                "role": "user",
                "content": "hello"
            }]
        }))
        .unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content, "hello");
    }

    #[test]
    fn a_replayed_tool_conversation_keeps_its_calls_and_results() {
        let input = json!([
            {"role": "system", "content": "shared prefix"},
            {"role": "user", "content": "read lib.rs"},
            {"type": "message", "role": "assistant", "content": "let me look"},
            {"type": "function_call", "call_id": "c1", "name": "read_file",
             "arguments": "{\"path\":\"src/lib.rs\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": "fn add() {}"},
        ]);
        let messages = responses_input_to_chat_messages(&input).unwrap();
        let roles: Vec<Role> = messages.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            [Role::System, Role::User, Role::Assistant, Role::Tool]
        );
        // The call joins the assistant turn it follows rather than opening a new one.
        assert_eq!(messages[2].content, "let me look");
        assert_eq!(messages[2].tool_calls[0].name, "read_file");
        assert_eq!(messages[2].tool_calls[0].arguments["path"], "src/lib.rs");
        assert_eq!(messages[3].tool_call_id.as_deref(), Some("c1"));
        assert_eq!(messages[3].content, "fn add() {}");
        // And survives the hop to the chat path's message shape.
        let chat = prompt_message_to_chat_message(&messages[2]);
        assert_eq!(chat.tool_calls.unwrap()[0]["function"]["name"], "read_file");
        assert_eq!(
            prompt_message_to_chat_message(&messages[3])
                .tool_call_id
                .as_deref(),
            Some("c1")
        );
    }

    #[test]
    fn a_reply_cut_off_at_the_token_budget_is_incomplete() {
        let mut done = done_event();
        done.finish_reason = Some("length".to_string());
        let body = response_json("resp_1", "qwen", "half an ans", "", &done, &[]);
        assert_eq!(body["status"], "incomplete");
        assert_eq!(body["incomplete_details"]["reason"], "max_output_tokens");
        assert_eq!(body["output"][0]["status"], "incomplete");

        let body = response_json("resp_2", "qwen", "done.", "", &done_event(), &[]);
        assert_eq!(body["status"], "completed");
        assert!(body.get("incomplete_details").is_none());
    }

    #[test]
    fn response_json_matches_openai_responses_shape() {
        let done = hipfire_generate::DoneEvent {
            id: "req".to_string(),
            tokens: 3,
            tok_s: None,
            prefill_tokens: Some(7),
            prefill_ms: None,
            prefill_tok_s: None,
            decode_tok_s: None,
            ttft_ms: None,
            finish_reason: Some("stop".to_string()),
            response_id: None,
            extra: Default::default(),
        };
        let body = response_json("resp_1", "qwen", "hi", "", &done, &[]);
        assert!(
            body.get("timings").is_none(),
            "no timings known, none reported"
        );
        let timed = hipfire_generate::DoneEvent {
            ttft_ms: Some(231.0),
            decode_tok_s: Some(42.7),
            ..done.clone()
        };
        let t = &response_json("resp_1", "qwen", "hi", "", &timed, &[])["timings"];
        assert_eq!(
            (t["ttft_ms"].as_f64(), t["decode_tok_s"].as_f64()),
            (Some(231.0), Some(42.7))
        );
        assert!(t.get("prefill_ms").is_none());
        assert_eq!(body["id"], "resp_1");
        assert_eq!(body["object"], "response");
        assert_eq!(body["output_text"], "hi");
        // no reasoning -> the field is absent entirely, not an empty string
        assert!(body["output"][0].get("reasoning_content").is_none());
        // with reasoning -> carried alongside the answer, answer unchanged
        let body = response_json("resp_1", "qwen", "hi", "because 2+2=4", &done, &[]);
        assert_eq!(body["output_text"], "hi");
        assert_eq!(body["output"][0]["reasoning_content"], "because 2+2=4");
        assert_eq!(body["usage"]["input_tokens"], 7);
        assert_eq!(body["usage"]["output_tokens"], 3);
    }

    #[test]
    fn a_tool_call_becomes_a_function_call_output_item() {
        let done = done_event();
        let calls = vec![json!({
            "id": "call_abc",
            "type": "function",
            "function": {"name": "read_file", "arguments": "{\"path\":\"src/lib.rs\"}"}
        })];
        let body = response_json("resp_1", "qwen", "", "", &done, &calls);
        let output = body["output"].as_array().unwrap();
        // A pure tool-call turn carries the call and no empty leading message.
        assert_eq!(output.len(), 1, "{output:?}");
        assert_eq!(output[0]["type"], "function_call");
        assert_eq!(output[0]["name"], "read_file");
        // Arguments stay a JSON string, as both APIs specify.
        assert_eq!(output[0]["arguments"], "{\"path\":\"src/lib.rs\"}");
        // `call_id` is what a caller echoes back, so it is preserved, not minted.
        assert_eq!(output[0]["call_id"], "call_abc");
    }

    #[test]
    fn text_and_a_tool_call_both_appear() {
        let done = done_event();
        let calls = vec![json!({
            "id": "call_1",
            "function": {"name": "list_dir", "arguments": "{}"}
        })];
        let body = response_json("resp_2", "qwen", "let me look", "", &done, &calls);
        let output = body["output"].as_array().unwrap();
        assert_eq!(output.len(), 2);
        assert_eq!(output[0]["type"], "message");
        assert_eq!(output[1]["type"], "function_call");
        assert_eq!(body["output_text"], "let me look");
    }

    #[test]
    fn no_tool_calls_leaves_the_shape_untouched() {
        // The regression guard: every existing caller sees exactly what it saw before.
        let done = done_event();
        let body = response_json("resp_3", "qwen", "hi", "", &done, &[]);
        let output = body["output"].as_array().unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!(output[0]["type"], "message");
        assert_eq!(body["output_text"], "hi");
    }

    #[test]
    fn response_stream_events_match_responses_shape() {
        let created = response_created_json("resp_1", "qwen");
        assert_eq!(created["type"], "response.created");
        assert_eq!(created["response"]["status"], "in_progress");

        let delta = response_output_text_delta_json("resp_1", "msg_1", "hi");
        assert_eq!(delta["type"], "response.output_text.delta");
        assert_eq!(delta["response_id"], "resp_1");
        assert_eq!(delta["item_id"], "msg_1");
        assert_eq!(delta["delta"], "hi");

        let done = response_output_item_done_json("resp_1", "msg_1", "hello");
        assert_eq!(done["type"], "response.output_item.done");
        assert_eq!(done["item"]["status"], "completed");
        assert_eq!(done["item"]["content"][0]["text"], "hello");
    }

    #[tokio::test]
    async fn authenticated_contexts_are_user_scoped_and_survive_restart() {
        let directory = tempfile::tempdir().unwrap();
        let state = test_state(directory.path());
        let alice = create_user(&state, "alice");
        let bob = create_user(&state, "bob");
        let messages = vec![Message {
            role: Role::User,
            content: "private".into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }];
        store_responses_context(
            &state,
            &ResponsesOwner::User(alice.clone()),
            "resp_private".into(),
            None,
            messages.clone(),
        )
        .await
        .unwrap();
        let loaded =
            load_responses_context(&state, &ResponsesOwner::User(alice.clone()), "resp_private")
                .await
                .unwrap()
                .unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].content, "private");
        assert!(
            load_responses_context(&state, &ResponsesOwner::User(bob), "resp_private")
                .await
                .unwrap()
                .is_none()
        );

        drop(state);
        let restarted = test_state(directory.path());
        let loaded =
            load_responses_context(&restarted, &ResponsesOwner::User(alice), "resp_private")
                .await
                .unwrap()
                .unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].content, "private");
    }

    #[tokio::test]
    async fn anonymous_contexts_remain_memory_only_and_missing_parents_fail_closed() {
        let directory = tempfile::tempdir().unwrap();
        let state = test_state(directory.path());
        store_responses_context(
            &state,
            &ResponsesOwner::AnonymousLocal,
            "resp_local".into(),
            None,
            vec![Message {
                role: Role::User,
                content: "local".into(),
                tool_calls: Vec::new(),
                tool_call_id: None,
            }],
        )
        .await
        .unwrap();
        assert!(state
            .access
            .store()
            .unwrap()
            .list_user_responses("anonymous-local")
            .unwrap()
            .is_empty());
        drop(state);
        let restarted = test_state(directory.path());
        assert!(
            load_responses_context(&restarted, &ResponsesOwner::AnonymousLocal, "resp_local")
                .await
                .unwrap()
                .is_none()
        );

        let user = create_user(&restarted, "owner");
        let now = response_now_secs();
        restarted
            .access
            .store()
            .unwrap()
            .put_response(&ResponseContextRecord {
                user_id: user.clone(),
                response_id: "resp_orphan".into(),
                parent_response_id: Some("resp_missing".into()),
                created_at: now,
                updated_at: now,
                expires_at: now + 60,
                payload: serde_json::to_vec(&Vec::<Message>::new()).unwrap(),
            })
            .unwrap();
        assert!(
            load_responses_context(&restarted, &ResponsesOwner::User(user), "resp_orphan")
                .await
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn token_rotation_keeps_the_same_response_owner() {
        let principal = |token: &str| RequestPrincipal {
            user_id: Some("user-1".into()),
            token_id: Some(token.into()),
            scopes: BTreeSet::from([Scope::Text]),
            auth_kind: AuthKind::ApiToken,
        };
        assert!(matches!(
            ResponsesOwner::from_principal(Some(Extension(principal("old")))),
            ResponsesOwner::User(ref id) if id == "user-1"
        ));
        assert!(matches!(
            ResponsesOwner::from_principal(Some(Extension(principal("new")))),
            ResponsesOwner::User(ref id) if id == "user-1"
        ));
    }

    #[tokio::test]
    async fn cross_user_and_unknown_parent_return_the_same_error_shape() {
        fn request(previous_response_id: &str) -> ResponsesRequest {
            serde_json::from_value(json!({
                "input": "next",
                "previous_response_id": previous_response_id
            }))
            .unwrap()
        }

        let with_record = tempfile::tempdir().unwrap();
        let state = test_state(with_record.path());
        let alice = create_user(&state, "alice");
        store_responses_context(
            &state,
            &ResponsesOwner::User(alice),
            "resp_same".into(),
            None,
            Vec::new(),
        )
        .await
        .unwrap();
        let cross_user = prepare_response_messages(
            &state,
            &request("resp_same"),
            &ResponsesOwner::User("bob".into()),
        )
        .await
        .unwrap_err();

        let without_record = tempfile::tempdir().unwrap();
        let empty_state = test_state(without_record.path());
        let unknown = prepare_response_messages(
            &empty_state,
            &request("resp_same"),
            &ResponsesOwner::User("bob".into()),
        )
        .await
        .unwrap_err();
        assert_eq!(cross_user, unknown);
        assert_eq!(cross_user["error"]["type"], "invalid_request_error");
    }

    #[test]
    fn authenticated_chain_depth_is_bounded() {
        let directory = tempfile::tempdir().unwrap();
        let store = hipfire_auth::AccessStore::open_in(directory.path()).unwrap();
        let user = "owner";
        let now = response_now_secs();
        let mut parent = None;
        for index in 0..RESPONSE_CHAIN_MAX_DEPTH {
            let id = format!("resp_{index}");
            store
                .put_response(&ResponseContextRecord {
                    user_id: user.into(),
                    response_id: id.clone(),
                    parent_response_id: parent,
                    created_at: now,
                    updated_at: now,
                    expires_at: now + 60,
                    payload: Vec::new(),
                })
                .unwrap();
            parent = Some(id);
        }
        let error =
            ensure_chain_can_extend(&store, user, parent.as_deref().unwrap(), now).unwrap_err();
        assert!(matches!(error, hipfire_auth::AuthError::Invalid(_)));
    }
}
