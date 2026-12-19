// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Shared model artifact identity helpers and model-source contracts.

pub mod embedding;
/// Generated model-support tables (`ARCH_ROWS`/`QUANT_TABLE`/`GATE_TABLE`).
/// Source of truth: `docs/model-support.toml`; regenerate with
/// `cargo run -p hipfire-cli -- gen-model-support`.
pub mod model_support_generated;
pub mod tokenizer;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::borrow::Cow;
use std::fmt::Display;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use hipfire_hash::{file_hash, stable_hash_bytes};

/// Placeholder speed/quality order for fuzzy model discovery.
///
/// This is intentionally a policy guess until the benchmark matrix lands. The
/// resolver uses it only after exact path/alias/name matches fail, for shorthand
/// tags such as `lfm2.5:350m`.
pub const QUANT_PREFERENCE: &[&str] = &[
    "oq4++", "mq4++", "oq4+", "mq4+", "oq4", "mq4", "mq4l", "oq8++", "mq8++", "oq8+", "mq8+",
    "oq8", "mq8", "mq3++", "mq3+", "mq3", "mq3l", "mq2l", "mq6++", "mq6+", "mq6", "q8f16", "q8",
    "bf16", "f16",
];

/// Metadata about a single tensor in a model source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// Safetensors dtype string: "F16", "F32", "I32", "I16", "BF16", etc.
    pub dtype: String,
    pub shape: Vec<usize>,
    /// For HFQ: the quant_type byte. For safetensors: 0xFF (use dtype instead).
    pub quant_type: u8,
    /// Byte offset into the backing store.
    pub data_offset: usize,
    /// Byte size of the tensor data.
    pub data_size: usize,
}

/// Physical byte range backing a tensor in a [`ModelSource`].
///
/// Offline streaming tools use this to plan shard ownership without reading
/// tensor payloads. `data_offset` remains source-relative metadata; this type
/// makes the backing file explicit for multi-shard sources.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorStorageLocation {
    pub path: PathBuf,
    pub byte_offset: u64,
    pub byte_len: u64,
}

/// Quantization config parsed from HFQ metadata or HF config.json.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QuantConfig {
    pub method: String,
    pub bits: u8,
    pub group_size: u32,
    pub krot: u8,
    /// Regex patterns for layers excluded from quantization (kept FP16).
    pub dynamic_excludes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifestEntry {
    pub role: String,
    pub identifier: String,
    pub path_exists: bool,
    pub file_size: Option<u64>,
    pub file_hash: Option<String>,
    pub tag_hash: Option<String>,
    pub hfq_arch_id: Option<u32>,
    pub hfq_metadata_hash: Option<String>,
    pub quantization_hash: Option<Value>,
    pub metadata_status: String,
    pub metadata_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfqMetadata {
    pub arch_id: u32,
    pub metadata_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct HfqIndexTensor {
    name: String,
    quant_type: u8,
    shape: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum HfqTokenizerMetadata {
    HfJson(String),
    GgufMeta(Value),
}

/// Stable identity for routing requests to a compatible loaded model worker.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelWorkerKey {
    pub artifact_path: String,
    pub artifact_digest: Option<String>,
    pub arch_id: String,
    pub quant_family: String,
    pub state_mode: String,
    pub max_seq_bucket: usize,
    pub accelerator_kind: Option<String>,
    pub device_id: Option<String>,
    pub feature_flags: Vec<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelWorkerId {
    pub value: String,
}

impl ModelWorkerId {
    pub fn from_runtime_parts(arch_id: u32, pp: usize, kv_mode: Option<&str>) -> Self {
        Self {
            value: format!(
                "worker:arch{}:pp{}:{}",
                arch_id,
                pp,
                kv_mode.unwrap_or("unknown")
            ),
        }
    }
}

pub fn parse_model_worker_id(msg: &Value, default_worker_id: &str) -> ModelWorkerId {
    let value = msg
        .get("worker_id")
        .or_else(|| msg.get("worker_key_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_worker_id)
        .to_string();
    ModelWorkerId { value }
}

pub fn has_worker_or_model_identity(msg: &Value) -> bool {
    msg.get("worker_key_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .is_some()
        || msg
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .is_some()
}

// Canonical arch-family ids now live in the capability layer (`hipfire-arch-api`).
// Re-exported here so existing `hipfire_model::ARCH_ID_*` callers are unchanged.
// See `docs/architecture-ids.md` for the id table and where the constants live.
pub use hipfire_arch_api::{
    ARCH_ID_COHERE2_MOE, ARCH_ID_DEEPSEEK4_FLASH, ARCH_ID_DOTS_OCR, ARCH_ID_EMBEDDINGGEMMA,
    ARCH_ID_FLUX2, ARCH_ID_GEMMA3_TEXT, ARCH_ID_GEMMA3_VL, ARCH_ID_GEMMA4, ARCH_ID_IDEFICS3,
    ARCH_ID_KREA2, ARCH_ID_LFM2_MOE, ARCH_ID_LLAMA_MISTRAL, ARCH_ID_MAMBA2, ARCH_ID_MINIMAX_M2,
    ARCH_ID_NEMOTRON_H, ARCH_ID_QWEN2, ARCH_ID_QWEN35_DENSE, ARCH_ID_QWEN35_MOE,
    ARCH_ID_QWEN3_QWEN2_LEGACY, ARCH_ID_QWEN4EXP, ARCH_ID_QWEN_IMAGE, ARCH_ID_ZAYA,
};

/// Runtime model arch IDs that must appear in `docs/model-support.toml`.
pub const KNOWN_RUNTIME_ARCH_IDS: &[(u32, &str)] = &[
    (ARCH_ID_LLAMA_MISTRAL, "llama"),
    (ARCH_ID_QWEN3_QWEN2_LEGACY, "qwen3-legacy"),
    (ARCH_ID_QWEN35_DENSE, "qwen3.5-dense"),
    (ARCH_ID_QWEN35_MOE, "qwen3.5-moe"),
    (ARCH_ID_QWEN2, "qwen2"),
    (ARCH_ID_DOTS_OCR, "dots-ocr"),
    (ARCH_ID_DEEPSEEK4_FLASH, "deepseek4"),
    (ARCH_ID_MINIMAX_M2, "minimax"),
    (ARCH_ID_LFM2_MOE, "lfm2-moe"),
    (ARCH_ID_GEMMA3_TEXT, "gemma3"),
    (ARCH_ID_GEMMA3_VL, "gemma3-vl"),
    (ARCH_ID_NEMOTRON_H, "nemotron_h"),
    (ARCH_ID_MAMBA2, "mamba2"),
    (ARCH_ID_ZAYA, "zaya"),
    (ARCH_ID_EMBEDDINGGEMMA, "embeddinggemma"),
    (ARCH_ID_GEMMA4, "gemma4"),
    (ARCH_ID_COHERE2_MOE, "cohere2-moe"),
    (ARCH_ID_QWEN4EXP, "qwen4-exp"),
    (ARCH_ID_IDEFICS3, "idefics3"),
];

/// Diffusion (image/video denoiser) arch IDs that must appear in the separate
/// `[[diffusion]]` matrix of `docs/model-support.toml`. Kept distinct from
/// [`KNOWN_RUNTIME_ARCH_IDS`] because diffusion families are graded on a
/// different capability spine (text-encoder / denoise / sampler / VAE / t2i)
/// than autoregressive language models — see `gen-model-support`.
pub const KNOWN_DIFFUSION_ARCH_IDS: &[(u32, &str)] = &[
    (ARCH_ID_KREA2, "krea2"),
    (ARCH_ID_QWEN_IMAGE, "qwen-image"),
    (ARCH_ID_FLUX2, "flux2"),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModelArchFamily {
    LlamaMistral,
    Qwen3Qwen2Legacy,
    Qwen35Dense,
    Qwen35Moe,
    Qwen2,
    DotsOcr,
    DeepSeek4Flash,
    MiniMaxM2,
    Lfm2Moe,
    Gemma3Text,
    Gemma3Vl,
    NemotronH,
    Mamba2,
    Zaya,
    EmbeddingGemma,
    Gemma4,
    Cohere2Moe,
    /// Qwen3.8-Flash-Next (`qwen4_exp`). Identity only so far — deliberately NOT in
    /// [`KNOWN_RUNTIME_ARCH_IDS`], which asserts a `docs/model-support.toml` row and
    /// therefore a serving claim. Add it there when the serving crate lands.
    Qwen4Exp,
    Idefics3,
    Unknown,
}

pub fn model_arch_family(arch_id: u32) -> ModelArchFamily {
    match arch_id {
        ARCH_ID_LLAMA_MISTRAL => ModelArchFamily::LlamaMistral,
        ARCH_ID_QWEN3_QWEN2_LEGACY => ModelArchFamily::Qwen3Qwen2Legacy,
        ARCH_ID_QWEN35_DENSE => ModelArchFamily::Qwen35Dense,
        ARCH_ID_QWEN35_MOE => ModelArchFamily::Qwen35Moe,
        ARCH_ID_QWEN2 => ModelArchFamily::Qwen2,
        ARCH_ID_DOTS_OCR => ModelArchFamily::DotsOcr,
        ARCH_ID_DEEPSEEK4_FLASH => ModelArchFamily::DeepSeek4Flash,
        ARCH_ID_MINIMAX_M2 => ModelArchFamily::MiniMaxM2,
        ARCH_ID_LFM2_MOE => ModelArchFamily::Lfm2Moe,
        ARCH_ID_GEMMA3_TEXT => ModelArchFamily::Gemma3Text,
        ARCH_ID_GEMMA3_VL => ModelArchFamily::Gemma3Vl,
        ARCH_ID_NEMOTRON_H => ModelArchFamily::NemotronH,
        ARCH_ID_MAMBA2 => ModelArchFamily::Mamba2,
        ARCH_ID_ZAYA => ModelArchFamily::Zaya,
        ARCH_ID_EMBEDDINGGEMMA => ModelArchFamily::EmbeddingGemma,
        ARCH_ID_GEMMA4 => ModelArchFamily::Gemma4,
        ARCH_ID_COHERE2_MOE => ModelArchFamily::Cohere2Moe,
        ARCH_ID_QWEN4EXP => ModelArchFamily::Qwen4Exp,
        ARCH_ID_IDEFICS3 => ModelArchFamily::Idefics3,
        _ => ModelArchFamily::Unknown,
    }
}

pub fn is_qwen35_dense_arch_id(arch_id: u32) -> bool {
    model_arch_family(arch_id) == ModelArchFamily::Qwen35Dense
}

pub fn is_qwen35_moe_arch_id(arch_id: u32) -> bool {
    model_arch_family(arch_id) == ModelArchFamily::Qwen35Moe
}

pub fn is_qwen35_family_arch_id(arch_id: u32) -> bool {
    matches!(
        model_arch_family(arch_id),
        ModelArchFamily::Qwen35Dense | ModelArchFamily::Qwen35Moe
    )
}

/// How a model's chat prompt is framed: render the model's own Jinja
/// `chat_template`, or emit `prompt_frame::ChatFrame`'s hand-rolled ChatML
/// scaffold.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChatPromptPolicy {
    /// Render the model's `chat_template`.
    Jinja,
    /// Hand-rolled `<|im_start|>` scaffold.
    PlainScaffold,
}

impl ModelArchFamily {
    /// The family's own framing default, before any operator setting.
    ///
    /// Qwen3.5 is the outlier: its serving paths opt **in** to Jinja
    /// (`templates/eval/DURABILITY-2026-06-09.md` records the flip as not
    /// ready), while every other family renders the template it ships and opts
    /// **out**. That difference used to be spelled as two opposite environment
    /// comparisons at eleven separate render sites, which is why a Qwen-only
    /// defect read as "chat templates do not render" for every model.
    pub fn default_chat_prompt(self) -> ChatPromptPolicy {
        match self {
            ModelArchFamily::Qwen35Dense | ModelArchFamily::Qwen35Moe => {
                ChatPromptPolicy::PlainScaffold
            }
            _ => ChatPromptPolicy::Jinja,
        }
    }
}

/// Resolve the framing one loaded model actually uses — the single place the
/// answer is decided.
///
/// `configured` is the operator's explicit answer (`jinja_chat = on|off`);
/// `None` is `auto`, which leaves the family default standing. A model that
/// ships no chat template has nothing to render, so it always gets the
/// scaffold — which is what lets a call site treat [`ChatPromptPolicy::Jinja`]
/// as proof that `chat_template` is `Some`.
pub fn chat_prompt_policy(
    arch_id: u32,
    has_chat_template: bool,
    configured: Option<bool>,
) -> ChatPromptPolicy {
    if !has_chat_template {
        return ChatPromptPolicy::PlainScaffold;
    }
    match configured {
        Some(true) => ChatPromptPolicy::Jinja,
        Some(false) => ChatPromptPolicy::PlainScaffold,
        None => model_arch_family(arch_id).default_chat_prompt(),
    }
}

/// Resolve an `arch_id` *string* to its canonical [`ModelArchFamily`].
///
/// Accepts either form the control plane actually carries:
///
/// - a numeric arch_id stringified from the HFQ header (`hfq.arch_id: u32`),
/// - an arch **tag** — a canonical HF `model_type`, or a family name for the
///   specs that declare no `model_types` (`nemotron-h`, `mamba2`) — which is
///   what the daemon reports on load.
///
/// Tags resolve through [`hipfire_arch_api::registry`], so family identity
/// stays in the arch specs rather than in a second name table here. A tag no
/// linked arch claims returns [`ModelArchFamily::Unknown`]; callers must treat
/// that as "cannot classify" and fail closed, not as a benign default.
pub fn model_arch_family_from_str(arch_id: &str) -> ModelArchFamily {
    let tag = arch_id.trim();
    // Legacy: a stringified numeric header id.
    if let Ok(id) = tag.parse::<u32>() {
        return model_arch_family(id);
    }
    // Current: an arch tag — a canonical `model_type` or a family name — as
    // reported by the daemon on load. Resolved through the arch registry so
    // this stays a single source of truth rather than a second name table.
    hipfire_arch_api::registry()
        .resolve(tag)
        .map(|arch| model_arch_family(u32::from(arch.id.0)))
        .unwrap_or(ModelArchFamily::Unknown)
}

pub fn normalize_feature_flags(flags: &[String]) -> Vec<String> {
    let mut flags = flags.to_vec();
    flags.sort();
    flags.dedup();
    flags
}

pub fn normalize_model_worker_key(key: &ModelWorkerKey) -> ModelWorkerKey {
    ModelWorkerKey {
        artifact_path: key.artifact_path.clone(),
        artifact_digest: key.artifact_digest.clone(),
        arch_id: key.arch_id.clone(),
        quant_family: key.quant_family.clone(),
        state_mode: key.state_mode.clone(),
        max_seq_bucket: key.max_seq_bucket,
        accelerator_kind: Some(
            key.accelerator_kind
                .clone()
                .unwrap_or_else(|| "hip".to_string()),
        ),
        device_id: Some(key.device_id.clone().unwrap_or_else(|| "0".to_string())),
        feature_flags: normalize_feature_flags(&key.feature_flags),
    }
}

pub fn model_worker_key_id(key: &ModelWorkerKey) -> String {
    let normalized = normalize_model_worker_key(key);
    [
        normalized
            .artifact_digest
            .unwrap_or(normalized.artifact_path),
        normalized.arch_id,
        normalized.quant_family,
        normalized.state_mode,
        normalized.max_seq_bucket.to_string(),
        normalized
            .accelerator_kind
            .unwrap_or_else(|| "hip".to_string()),
        normalized.device_id.unwrap_or_else(|| "0".to_string()),
        normalized.feature_flags.join("+"),
    ]
    .join("|")
}

pub fn same_model_worker_key(a: &ModelWorkerKey, b: &ModelWorkerKey) -> bool {
    model_worker_key_id(a) == model_worker_key_id(b)
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct AcceleratorInventory {
    pub source: String,
    pub devices: Vec<AcceleratorDeviceInfo>,
}

impl AcceleratorInventory {
    pub fn not_probed() -> Self {
        Self {
            source: "not_probed".to_string(),
            devices: Vec::new(),
        }
    }

    pub fn from_devices(source: impl Into<String>, devices: Vec<AcceleratorDeviceInfo>) -> Self {
        Self {
            source: source.into(),
            devices,
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct AcceleratorDeviceInfo {
    pub kind: String,
    pub device_id: String,
    pub ordinal: Option<usize>,
    pub arch: Option<String>,
    pub name: Option<String>,
    pub total_memory_bytes: Option<u64>,
    pub integrated: Option<bool>,
    pub runtime: Option<String>,
    pub available: bool,
    pub selected: bool,
    pub reason: Option<String>,
}

impl AcceleratorDeviceInfo {
    pub fn hip(
        device_id: impl Into<String>,
        ordinal: usize,
        arch: Option<String>,
        total_memory_bytes: Option<u64>,
        integrated: Option<bool>,
        runtime: Option<String>,
    ) -> Self {
        Self {
            kind: "hip".to_string(),
            device_id: device_id.into(),
            ordinal: Some(ordinal),
            arch,
            total_memory_bytes,
            integrated,
            runtime,
            available: true,
            ..Default::default()
        }
    }

    pub fn npu_xdna(
        device_id: impl Into<String>,
        ordinal: Option<usize>,
        runtime: Option<String>,
        available: bool,
        reason: Option<String>,
    ) -> Self {
        Self {
            kind: "npu".to_string(),
            device_id: device_id.into(),
            ordinal,
            arch: Some("xdna".to_string()),
            name: Some("XDNA NPU".to_string()),
            runtime,
            available,
            reason,
            ..Default::default()
        }
    }

    pub fn device_class(&self) -> &'static str {
        match self.integrated {
            Some(true) => "integrated",
            Some(false) => "discrete",
            None => "unknown",
        }
    }
}

pub fn accelerator_inventory_json(inventory: &AcceleratorInventory) -> serde_json::Value {
    let devices = inventory
        .devices
        .iter()
        .map(accelerator_device_info_json)
        .collect::<Vec<_>>();
    serde_json::json!({
        "source": inventory.source,
        "device_count": inventory.devices.len(),
        "devices": devices,
    })
}

pub fn accelerator_device_info_json(device: &AcceleratorDeviceInfo) -> serde_json::Value {
    serde_json::json!({
        "kind": device.kind,
        "device_id": device.device_id,
        "ordinal": device.ordinal,
        "arch": device.arch,
        "name": device.name,
        "total_memory_bytes": device.total_memory_bytes,
        "integrated": device.integrated,
        "device_class": device.device_class(),
        "runtime": device.runtime,
        "available": device.available,
        "selected": device.selected,
        "reason": device.reason,
    })
}

/// Unified interface for reading model data from HFQ files or safetensors
/// directories. Concrete loaders live in backend/runtime crates.
pub trait ModelSource {
    /// JSON metadata blob. For HFQ: the embedded metadata. For safetensors:
    /// the contents of config.json formatted as HFQ-compatible metadata.
    fn metadata_json(&self) -> &str;

    /// Architecture ID for dispatch.
    /// 0 = LLaMA/Mistral, 1 = Qwen3/Qwen2, 5 = Qwen3.5 dense, 6 = MoE.
    fn arch_id(&self) -> u32;

    /// Quantization config (if detected from metadata).
    fn quant_config(&self) -> Option<&QuantConfig>;

    /// Look up a tensor by name. Returns metadata + byte slice.
    ///
    /// BORROWED-ONLY, and that is a real restriction: a source whose stored
    /// bytes are not the logical tensor — an HFQ file with a lossless bf16
    /// recoding (`Bf16Huff` is the default), or any quantized payload — has
    /// nowhere to put the decoded buffer and must return `None` here. Prefer
    /// [`ModelSource::tensor`], which can express both.
    fn tensor_data(&self, name: &str) -> Option<(&TensorInfo, &[u8])>;

    /// Look up a tensor by name, yielding its LOGICAL payload.
    ///
    /// This is the method consumers should reach for. Sources whose stored
    /// bytes already ARE the logical bytes — safetensors, or an HFQ tensor
    /// stored verbatim — return `Cow::Borrowed` and copy nothing; sources that
    /// must decode return `Cow::Owned`. The default delegates to
    /// [`ModelSource::tensor_data`], so a borrowed-only source needs no change.
    ///
    /// Implementors backed by mmap MUST keep returning `Cow::Borrowed`. Silently
    /// switching to `Cow::Owned` turns a zero-copy read of a 244 GB checkpoint
    /// into a 244 GB copy, and nothing in the type system will complain.
    fn tensor(&self, name: &str) -> Option<(&TensorInfo, Cow<'_, [u8]>)> {
        let (info, data) = self.tensor_data(name)?;
        Some((info, Cow::Borrowed(data)))
    }

    /// Advise the source that a tensor payload is no longer needed by the
    /// current streaming consumer. File-backed implementations should release
    /// page-cache residency without invalidating the mapped address range.
    /// The default is a no-op for resident/in-memory sources.
    fn release_tensor_pages(&self, _name: &str) {}

    /// Advise that a byte range within a tensor payload is no longer needed by
    /// the current streaming consumer. File-backed sources may discard each
    /// completed synchronous upload chunk instead of retaining the whole
    /// multi-gigabyte tensor until the final copy returns. `byte_offset` is
    /// relative to the tensor payload. The default is a no-op; callers still
    /// invoke [`ModelSource::release_tensor_pages`] when the view is dropped.
    fn release_tensor_range_pages(
        &self,
        _name: &str,
        _byte_offset: usize,
        _byte_len: usize,
    ) -> bool {
        false
    }

    /// Look up tensor metadata without data (for pre-screening).
    fn tensor_info(&self, name: &str) -> Option<&TensorInfo>;

    /// All tensor names in the source.
    fn tensor_names(&self) -> Vec<&str>;

    /// Path to the model directory or file (for weight pager, logging).
    fn path(&self) -> &Path;

    /// Physical byte range for a tensor, when the source can expose one.
    /// Single-file sources get a useful default; multi-shard sources must
    /// override this method with the actual shard path.
    fn tensor_storage(&self, name: &str) -> Option<TensorStorageLocation> {
        let info = self.tensor_info(name)?;
        Some(TensorStorageLocation {
            path: self.path().to_path_buf(),
            byte_offset: info.data_offset as u64,
            byte_len: info.data_size as u64,
        })
    }

    /// Path to tokenizer.json (if available in the model directory).
    /// HFQ embeds the tokenizer in metadata; safetensors models ship it
    /// as a separate file.
    fn tokenizer_json_path(&self) -> Option<PathBuf> {
        None
    }

    /// Chat template string (Jinja) if available.
    fn chat_template(&self) -> Option<String> {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArtifactFormat {
    Hfq,
    SafetensorsDirectory,
    Unknown,
}

pub fn detect_model_artifact_format(path: &Path) -> ModelArtifactFormat {
    if path.is_dir() {
        if path.join("config.json").exists() {
            ModelArtifactFormat::SafetensorsDirectory
        } else {
            ModelArtifactFormat::Unknown
        }
    } else {
        match path
            .extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.to_ascii_lowercase())
            .as_deref()
        {
            Some("hfq") => ModelArtifactFormat::Hfq,
            _ => ModelArtifactFormat::Unknown,
        }
    }
}

/// Apply the shared model-source opening policy while concrete loader crates
/// provide the actual HFQ and safetensors constructors.
pub fn open_model_source_with<T, HfqErr, SafetensorsErr>(
    path: &Path,
    open_hfq: impl FnOnce(&Path) -> Result<T, HfqErr>,
    open_safetensors: impl FnOnce(&Path) -> Result<T, SafetensorsErr>,
) -> Result<T, String>
where
    HfqErr: Display,
    SafetensorsErr: Display,
{
    if path.is_dir() {
        let config_path = path.join("config.json");
        if config_path.exists() {
            open_safetensors(path).map_err(|e| format!("safetensors open failed: {e}"))
        } else {
            Err(format!("{}: directory has no config.json", path.display()))
        }
    } else {
        open_hfq(path).map_err(|e| format!("{e}"))
    }
}

/// Stable tokenizer fingerprint used for compatibility checks between target
/// and draft tokenizers. The caller supplies vocabulary in token-id order and
/// special tokens in the tokenizer's canonical matching order.
pub fn tokenizer_signature(
    vocab: &[String],
    special_tokens: &[(String, u32)],
    bos_id: u32,
    eos_id: u32,
    eot_id: Option<u32>,
) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    };

    for tok in vocab {
        mix(tok.as_bytes());
    }
    for (token, id) in special_tokens {
        mix(token.as_bytes());
        mix(&id.to_le_bytes());
    }
    mix(&bos_id.to_le_bytes());
    mix(&eos_id.to_le_bytes());
    mix(&eot_id.unwrap_or(u32::MAX).to_le_bytes());
    h
}

/// Extract the tokenizer payload embedded in HFQ metadata.
///
/// Safetensors-origin HFQ files store a HuggingFace `tokenizer.json` blob in
/// `tokenizer`; GGUF-origin HFQ files preserve the original GGUF tokenizer
/// metadata under `gguf_meta`. Runtime still owns the actual encoder, but the
/// model crate owns this artifact metadata selection policy.
pub fn hfq_tokenizer_metadata(
    metadata_json: &str,
) -> Result<Option<HfqTokenizerMetadata>, serde_json::Error> {
    let meta: Value = serde_json::from_str(metadata_json)?;
    if let Some(tok_str) = meta.get("tokenizer").and_then(Value::as_str) {
        return Ok(Some(HfqTokenizerMetadata::HfJson(tok_str.to_string())));
    }
    if let Some(gguf_meta) = meta.get("gguf_meta") {
        return Ok(Some(HfqTokenizerMetadata::GgufMeta(gguf_meta.clone())));
    }
    Ok(None)
}

/// Extract the upstream HuggingFace Jinja chat template from HFQ metadata.
pub fn hfq_chat_template(metadata_json: &str) -> Option<String> {
    let meta: Value = serde_json::from_str(metadata_json).ok()?;
    meta.get("tokenizer_config")?
        .get("chat_template")?
        .as_str()
        .map(ToString::to_string)
}

/// Read an optional HuggingFace `tokenizer.json` file from a model directory.
///
/// Safetensors directories carry tokenizer configuration as a sidecar file.
/// Existing runtime behavior treats a missing or unreadable sidecar as absent
/// and reserves hard errors for successfully-read but malformed tokenizer
/// content.
pub fn read_optional_tokenizer_json(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok()
}

/// Normalize a user-facing model tag into the fuzzy filename search stem.
pub fn normalize_tag_stem(tag: &str) -> String {
    tag.replace(':', "-").to_lowercase()
}

/// Return whether a filename is a role sidecar rather than a primary model.
pub fn is_role_sidecar_name(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    // Canonical `Model--<role>.<quant>.hfq`: a role followed directly by the
    // quant. `+mtp` (embedded) names a model that CARRIES the role, and a role
    // followed by another feature (`--mtp.vl.mq2l`, the pre-`+` spelling of
    // embedded features) is a model too.
    let canonical_role = name.split_once("--").is_some_and(|(_, machine)| {
        let mut groups = machine.split('.');
        let role = groups.next().unwrap_or_default();
        let next = groups.next().unwrap_or_default();
        matches!(
            role.trim_end_matches(|c: char| c.is_ascii_digit()),
            "mtp" | "dflash" | "triattn"
        ) && !next.starts_with('+')
            && !matches!(
                next,
                "mtp" | "vl" | "dflash" | "triattn" | "jinja" | "hessian" | "npu"
            )
    });
    canonical_role
        || name.ends_with(".triattn.hfq")
        || name.ends_with(".dflash.hfq")
        || name.ends_with(".mtp.hfq")
        || name.ends_with(".hfqm2.hfq")
        || name.ends_with(".hfqm2.hfq.tmp")
}

/// Rank a model filename by the repo's preferred quant fallback order.
pub fn quant_preference_rank(path: &Path) -> usize {
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_lowercase();
    QUANT_PREFERENCE
        .iter()
        .position(|q| filename_has_quant_token(&name, q))
        .unwrap_or(QUANT_PREFERENCE.len())
}

fn filename_has_quant_token(name: &str, quant: &str) -> bool {
    let stem = name.strip_suffix(".hfq").unwrap_or(name);
    let mut start = 0;
    while let Some(rel) = stem[start..].find(quant) {
        let idx = start + rel;
        let before = idx == 0
            || stem[..idx]
                .chars()
                .next_back()
                .is_some_and(|c| matches!(c, '-' | '.'));
        let after_idx = idx + quant.len();
        let after = after_idx == stem.len()
            || stem[after_idx..]
                .chars()
                .next()
                .is_some_and(|c| matches!(c, '-' | '.'));
        if before && after {
            return true;
        }
        start = after_idx;
    }
    false
}

/// Derive a display name (tag) from a model file path.
pub fn model_display_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .trim_end_matches(".hfq")
        .trim_end_matches(".tmp")
        .to_string()
}

// ---------------------------------------------------------------------------
// Model card: shared, GPU-free capability + artifact description
//
// Single source of truth for "what can this model do / what ships with it",
// consumed by `hipfire list` (display) and serving admission (gating). The
// arch-feature matrix mirrors MODEL-SUPPORT.md; keep the two in sync.
// ---------------------------------------------------------------------------

/// Tri-state support level for an arch capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FeatureSupport {
    /// Implemented and exercised on this arch.
    Full,
    /// Partial / limited / single-token-only path.
    Partial,
    /// Not implemented or not applicable.
    None,
    /// Arch id was unreadable / unrecognized.
    Unknown,
}

impl FeatureSupport {
    /// Compact ASCII mark: `y`/`~`/`-`/`?`.
    pub fn mark(self) -> &'static str {
        match self {
            FeatureSupport::Full => "y",
            FeatureSupport::Partial => "~",
            FeatureSupport::None => "-",
            FeatureSupport::Unknown => "?",
        }
    }
    /// True only for a fully-supported capability — the conservative answer for
    /// admission gating (Partial/Unknown do not pass).
    pub fn is_full(self) -> bool {
        matches!(self, FeatureSupport::Full)
    }
}

/// Per-arch capability summary, keyed by HFQ arch_id. Mirrors the feature
/// matrix in MODEL-SUPPORT.md.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ArchFeatures {
    pub label: &'static str,
    /// Batched (multi-token) prefill.
    pub prefill: FeatureSupport,
    /// DFlash speculative decode.
    pub dflash: FeatureSupport,
    /// MTP speculative decode.
    pub mtp: FeatureSupport,
    /// KV-quant menu, e.g. "full" / "fp32+q8" / "fp32".
    pub kv: &'static str,
    /// Vision / multimodal input.
    pub vision: FeatureSupport,
}

/// Look up the capability summary for an HFQ arch_id. Backed by the generated
/// `ARCH_ROWS` table (source of truth: `docs/model-support.toml`, kept in sync
/// by `hipfire gen-model-support` + the no-gpu-ci `--check` drift gate).
pub fn arch_features(arch_id: u32) -> ArchFeatures {
    for row in model_support_generated::ARCH_ROWS {
        if row.ids.contains(&arch_id) {
            return row.features;
        }
    }
    ArchFeatures {
        label: "unknown",
        prefill: FeatureSupport::Unknown,
        dflash: FeatureSupport::Unknown,
        mtp: FeatureSupport::Unknown,
        kv: "?",
        vision: FeatureSupport::Unknown,
    }
}

/// Per-diffusion-family capability summary, keyed by HFQ diffusion arch_id.
/// Diffusion denoisers are graded on the image-generation pipeline spine rather
/// than the autoregressive `ArchFeatures` spine. Mirrors the `[[diffusion]]`
/// table in `docs/model-support.toml` (kept in sync by `hipfire
/// gen-model-support`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DiffusionFeatures {
    pub label: &'static str,
    /// Stable denoiser family tag, e.g. `"flux2-mmdit"` (matches `Diffusion::denoiser_family`).
    pub family: &'static str,
    /// Offline HFQ import + quant precision policy (the `Ingest` capability).
    pub ingest: FeatureSupport,
    /// Prompt conditioning / text-encoder pass.
    pub text_enc: FeatureSupport,
    /// MMDiT / UNet denoiser forward pass on GPU.
    pub denoise: FeatureSupport,
    /// Scheduler / sampling-loop (denoise step schedule).
    pub sampler: FeatureSupport,
    /// VAE decode (latent → RGB).
    pub vae: FeatureSupport,
    /// End-to-end text-to-image serving.
    pub t2i: FeatureSupport,
    /// Diffusion weight-quant menu, e.g. "q4f16g64+f16" / "f16".
    pub quant: &'static str,
}

/// Look up the capability summary for a diffusion HFQ arch_id. Backed by the
/// generated `DIFFUSION_ROWS` table (source of truth: `docs/model-support.toml`,
/// kept in sync by `hipfire gen-model-support` + the no-gpu-ci `--check` gate).
pub fn diffusion_features(arch_id: u32) -> DiffusionFeatures {
    for row in model_support_generated::DIFFUSION_ROWS {
        if row.ids.contains(&arch_id) {
            return row.features;
        }
    }
    DiffusionFeatures {
        label: "unknown",
        family: "?",
        ingest: FeatureSupport::Unknown,
        text_enc: FeatureSupport::Unknown,
        denoise: FeatureSupport::Unknown,
        sampler: FeatureSupport::Unknown,
        vae: FeatureSupport::Unknown,
        t2i: FeatureSupport::Unknown,
        quant: "?",
    }
}

/// On-disk companion artifacts bundled with or sitting beside a model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sidecars {
    /// Chat template present in the HFQ metadata header.
    pub template: bool,
    /// MTP draft: `<base>.mtp.hfq` sidecar or bundled (`+mtp`).
    pub mtp: bool,
    /// DFlash draft: `<base>.dflash.hfq` sidecar or bundled (`+dflash`).
    pub dflash: bool,
    /// TriAttention sidecar: `<base>.triattn.hfq`.
    pub triattn: bool,
    /// Hessian / calibration sidecar: `<base>.calib.hfq`.
    pub hessian: bool,
}

/// Quant/format token of a model display name. Scans `-`-delimited segments for
/// a known format prefix (mq4, oq4, mq4l, q8, bf16, ...) so calibration
/// modifiers that trail the format do not mask it; falls back to the last
/// segment. A bundled `+feature` suffix is stripped.
pub fn quant_token(display: &str) -> String {
    const FORMATS: &[&str] = &[
        "bf16", "fp16", "f16", "q8", "mq2l", "mq3l", "mq4l", "mq2", "mq3", "mq4", "mq4+", "mq4++",
        "mq6", "mq6+", "mq6++", "mq8", "mq8+", "mq8++", "op4", "op4-4", "op4-8+", "op8", "op8-16",
        "op4+", "op8+", "oq4", "oq4+", "oq4++", "oq8", "oq8+", "oq8++", "qtip2", "qtip3", "iu8",
        "w4a8", "w8a8",
    ];
    let mut best: Option<&str> = None;
    for seg in display.split(['-', '.']) {
        let low = seg.to_ascii_lowercase();
        if let Some(fmt) = FORMATS
            .iter()
            .find(|fmt| low == **fmt || low.starts_with(&format!("{fmt}-")))
        {
            best = Some(&seg[..fmt.len()]);
            continue;
        }
        let head = seg.split('+').next().unwrap_or(seg);
        let low = head.to_ascii_lowercase();
        if FORMATS.iter().any(|fmt| low == **fmt) {
            best = Some(head);
        }
    }
    let token = best
        .map(str::to_string)
        .unwrap_or_else(|| {
            display
                .rsplit('-')
                .next()
                .unwrap_or(display)
                .split('+')
                .next()
                .unwrap_or(display)
                .to_string()
        })
        .to_ascii_lowercase();
    if display.to_ascii_lowercase().starts_with("lfm2.") && matches!(token.as_str(), "op4" | "op4+")
    {
        return token.trim_end_matches('+').to_string();
    }
    match token.as_str() {
        "op4" => "op4-4".to_string(),
        "op8" => "op8-16".to_string(),
        "op4+" => "op4-4+".to_string(),
        "op8+" => "op8-16+".to_string(),
        other => other.to_string(),
    }
}

/// Detect template + sidecar artifacts for a primary model file (GPU-free:
/// reads only the metadata header and stats sibling files).
pub fn detect_sidecars(path: &Path) -> Sidecars {
    let full = path.to_string_lossy();
    let base = full.strip_suffix(".hfq").unwrap_or(&full);
    let sib = |role: &str| Path::new(&format!("{base}.{role}.hfq")).exists();

    // Legacy bundled features used `+feature` filename tokens (mq4+mtp, ...).
    let display = model_display_name(path);
    let bundled: Vec<&str> = display.split('+').skip(1).collect();
    let has_bundled = |needle: &str| bundled.iter().any(|b| b.contains(needle));

    // Chat template lives in tokenizer_config.chat_template (HF convention);
    // some artifacts stash it top-level. Present + non-empty in either place.
    let metadata = read_hfq_metadata(path)
        .ok()
        .and_then(|m| serde_json::from_str::<Value>(&m.metadata_json).ok());
    let template = metadata
        .as_ref()
        .map(|v| {
            let nonempty = |t: Option<&Value>| {
                t.and_then(|x| x.as_str())
                    .map(|s| !s.trim().is_empty())
                    .unwrap_or(false)
            };
            nonempty(v.get("chat_template"))
                || nonempty(
                    v.get("tokenizer_config")
                        .and_then(|tc| tc.get("chat_template")),
                )
        })
        .unwrap_or(false);
    let has_embedded = |role: &str| {
        metadata
            .as_ref()
            .and_then(|value| value.get("hipfire_compose"))
            .and_then(|manifest| manifest.get("components"))
            .and_then(Value::as_array)
            .is_some_and(|components| {
                components
                    .iter()
                    .any(|component| component.get("tag").and_then(Value::as_str) == Some(role))
            })
    };

    Sidecars {
        template,
        mtp: sib("mtp") || has_bundled("mtp"),
        dflash: sib("dflash") || has_bundled("dflash") || has_embedded("dflash"),
        triattn: sib("triattn") || has_embedded("triattn"),
        hessian: sib("calib") || matching_origin_calib_sidecar_exists(path),
    }
}

fn matching_origin_calib_sidecar_exists(model_path: &Path) -> bool {
    let model_hashes = origin_weight_hashes(model_path);
    if model_hashes.is_empty() {
        return false;
    }
    let Some(dir) = model_path.parent() else {
        return false;
    };
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.filter_map(Result::ok).any(|entry| {
        let path = entry.path();
        if path == model_path || !path.is_file() {
            return false;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            return false;
        };
        if !name.to_ascii_lowercase().ends_with(".calib.hfq") {
            return false;
        }
        let calib_hashes = origin_weight_hashes(&path);
        calib_hashes.iter().any(|h| model_hashes.contains(h))
    })
}

fn origin_weight_hashes(path: &Path) -> std::collections::HashSet<String> {
    let Some(meta) = read_hfq_metadata(path)
        .ok()
        .and_then(|m| serde_json::from_str::<Value>(&m.metadata_json).ok())
    else {
        return std::collections::HashSet::new();
    };
    let mut hashes = std::collections::HashSet::new();
    collect_origin_weight_hashes(&meta, "", &mut hashes);
    hashes
}

fn collect_origin_weight_hashes(
    value: &Value,
    key_path: &str,
    hashes: &mut std::collections::HashSet<String>,
) {
    match value {
        Value::Object(obj) => {
            for (key, child) in obj {
                let next = if key_path.is_empty() {
                    key.to_ascii_lowercase()
                } else {
                    format!("{key_path}.{}", key.to_ascii_lowercase())
                };
                collect_origin_weight_hashes(child, &next, hashes);
            }
        }
        Value::Array(items) => {
            for child in items {
                collect_origin_weight_hashes(child, key_path, hashes);
            }
        }
        Value::String(s) if key_path_names_origin_weights_hash(key_path) => {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                hashes.insert(trimmed.to_ascii_lowercase());
            }
        }
        _ => {}
    }
}

fn key_path_names_origin_weights_hash(key_path: &str) -> bool {
    let names_origin =
        key_path.contains("source") || key_path.contains("origin") || key_path.contains("original");
    let names_weights = key_path.contains("model") || key_path.contains("weight");
    let names_hash = key_path.contains("sha256") || key_path.contains("hash");
    names_origin && names_weights && names_hash
}

/// Full GPU-free description of a local model: identity, quant, arch capability,
/// and bundled/sidecar artifacts. The shared card consumed by `hipfire list`
/// (display) and serving admission (gating).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelCard {
    pub name: String,
    pub quant: String,
    /// HFQ arch_id, or `None` if the metadata header was unreadable.
    pub arch_id: Option<u32>,
    pub features: ArchFeatures,
    pub sidecars: Sidecars,
}

/// Build a [`ModelCard`] for a primary model file.
pub fn model_card(path: &Path) -> ModelCard {
    let name = model_display_name(path);
    let inventory = read_hfq_inventory(path).ok();
    let arch_id = inventory.as_ref().map(|(m, _)| m.arch_id);
    let quant = inventory
        .as_ref()
        .and_then(|(m, _)| {
            serde_json::from_str::<Value>(&m.metadata_json)
                .ok()
                .and_then(|v| metadata_quant_token(&v))
        })
        .unwrap_or_else(|| "unknown".to_string());
    ModelCard {
        quant,
        features: arch_features(arch_id.unwrap_or(u32::MAX)),
        sidecars: detect_sidecars(path),
        arch_id,
        name,
    }
}

pub fn openai_model_list_json<I, P>(models: I) -> Value
where
    I: IntoIterator<Item = P>,
    P: AsRef<Path>,
{
    let data: Vec<Value> = models
        .into_iter()
        .map(|path| {
            serde_json::json!({
                "id": model_display_name(path.as_ref()),
                "object": "model",
            })
        })
        .collect();

    serde_json::json!({ "object": "list", "data": data })
}

/// Derive a filesystem-safe identity stem from a model path or tag.
pub fn model_artifact_stem(model: &str) -> String {
    let name = Path::new(model)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or(model);
    let sanitized: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '-'
            }
        })
        .collect();
    sanitized.trim_matches('-').to_string()
}

pub fn model_manifest_entry(role: &str, identifier: &str) -> ModelManifestEntry {
    let path = Path::new(identifier);
    let path_exists = path.exists();
    let file_size = if path_exists {
        fs::metadata(path).ok().map(|m| m.len())
    } else {
        None
    };
    let file_hash = if path_exists {
        model_hash(identifier)
    } else {
        None
    };
    let tag_hash = if path_exists {
        None
    } else {
        Some(format!("tag:{}", stable_hash_bytes(identifier.as_bytes())))
    };
    let (hfq_arch_id, hfq_metadata_hash, quantization_hash, metadata_status, metadata_reason) =
        if path_exists {
            match read_hfq_metadata(path) {
                Ok(meta) => {
                    let parsed: Value =
                        serde_json::from_str(&meta.metadata_json).unwrap_or(Value::Null);
                    (
                        Some(meta.arch_id),
                        Some(stable_hash_bytes(meta.metadata_json.as_bytes())),
                        parsed.get("quantization_hash").cloned(),
                        "pass".to_string(),
                        None,
                    )
                }
                Err(reason) => (None, None, None, "skip".to_string(), Some(reason)),
            }
        } else {
            (
                None,
                None,
                None,
                "skip".to_string(),
                Some("identifier is not a local file path; treating as model tag".to_string()),
            )
        };

    ModelManifestEntry {
        role: role.to_string(),
        identifier: identifier.to_string(),
        path_exists,
        file_size,
        file_hash,
        tag_hash,
        hfq_arch_id,
        hfq_metadata_hash,
        quantization_hash,
        metadata_status,
        metadata_reason,
    }
}

#[allow(clippy::type_complexity)]
fn model_hash_cache(
) -> &'static std::sync::Mutex<std::collections::HashMap<(String, u64, u64), Option<String>>> {
    static C: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<(String, u64, u64), Option<String>>>,
    > = std::sync::OnceLock::new();
    C.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// Pull the producer-stamped content hash out of an HFQ container's metadata
/// (`quantization_hash`, an xxh64 over the tensor index + payload). This reads
/// only the metadata span, not the multi-GB payload, so it is effectively free
/// vs `file_hash`. `None` for non-HFQ files or older artifacts lacking the field.
fn hfq_embedded_hash(path: &Path) -> Option<String> {
    let meta = read_hfq_metadata(path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&meta.metadata_json).ok()?;
    let qh = v.get("quantization_hash")?;
    let value = qh.get("value")?.as_str()?;
    let algo = qh
        .get("algorithm")
        .and_then(|a| a.as_str())
        .unwrap_or("hash");
    // Namespaced so it never collides with a raw file_hash hex or a tag: id.
    Some(format!("hfq:{algo}:{value}"))
}

pub fn model_hash(model: &str) -> Option<String> {
    let p = Path::new(model);
    if !p.exists() {
        return Some(format!("tag:{}", stable_hash_bytes(model.as_bytes())));
    }
    // Prefer the content hash the producer already stamped into the HFQ metadata
    // (cheap: metadata-span read only). Falls back to a full file hash for
    // non-HFQ files or older artifacts without the field.
    if let Some(h) = hfq_embedded_hash(p) {
        return Some(h);
    }
    // `file_hash` reads the whole (multi-GB) model; callers hash the same model
    // repeatedly within one process (per-battery cache keys, model sweeps), so
    // memoize by (path, mtime, size) — recompute only if the file changes.
    let meta = std::fs::metadata(p).ok();
    let mtime = meta
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
    let key = (model.to_string(), mtime, size);
    if let Some(cached) = model_hash_cache().lock().unwrap().get(&key) {
        return cached.clone();
    }
    let hash = file_hash(p);
    model_hash_cache().lock().unwrap().insert(key, hash.clone());
    hash
}

pub fn read_hfq_metadata(path: &Path) -> Result<HfqMetadata, String> {
    let mut f = File::open(path).map_err(|e| format!("open model: {e}"))?;
    let mut header = [0u8; 32];
    f.read_exact(&mut header)
        .map_err(|e| format!("read HFQ header: {e}"))?;
    if &header[0..4] != b"HFQM" {
        return Err("not an HFQ container".to_string());
    }
    let version = u32::from_le_bytes(header[4..8].try_into().unwrap());
    let arch_id = u32::from_le_bytes(header[8..12].try_into().unwrap());
    let metadata_offset = u64::from_le_bytes(header[16..24].try_into().unwrap()) as usize;
    let data_offset = u64::from_le_bytes(header[24..32].try_into().unwrap()) as usize;
    let span_len = data_offset.saturating_sub(metadata_offset);
    if span_len == 0 || span_len > 256 * 1024 * 1024 {
        return Err(format!(
            "invalid or too-large metadata span: {metadata_offset}..{data_offset}"
        ));
    }
    f.seek(SeekFrom::Start(metadata_offset as u64))
        .map_err(|e| format!("seek HFQ metadata span: {e}"))?;
    let mut span = vec![0u8; span_len];
    f.read_exact(&mut span)
        .map_err(|e| format!("read HFQ metadata span: {e}"))?;
    let json_end = find_json_object_end(&span)
        .ok_or_else(|| "HFQ metadata JSON object was not terminated".to_string())?;
    let mut metadata_json = String::from_utf8(span[..json_end].to_vec())
        .map_err(|e| format!("HFQ metadata is not UTF-8: {e}"))?;
    if version >= 2 {
        metadata_json = merge_hfq_tail_metadata(&mut f, metadata_json)?;
    }
    Ok(HfqMetadata {
        arch_id,
        metadata_json,
    })
}

fn merge_hfq_tail_metadata(f: &mut File, front_json: String) -> Result<String, String> {
    let mut front: Value = serde_json::from_str(&front_json)
        .map_err(|e| format!("HFQ v2 front metadata is not valid JSON: {e}"))?;
    let Some(tail_meta) = front.get("tail_metadata").cloned() else {
        return Ok(front_json);
    };
    let offset = tail_meta
        .get("offset")
        .and_then(Value::as_u64)
        .ok_or_else(|| "HFQ v2 tail offset missing".to_string())?;
    let size = tail_meta
        .get("size")
        .and_then(Value::as_u64)
        .ok_or_else(|| "HFQ v2 tail size missing".to_string())? as usize;
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("seek HFQ v2 tail metadata: {e}"))?;
    let mut bytes = vec![0u8; size];
    f.read_exact(&mut bytes)
        .map_err(|e| format!("read HFQ v2 tail metadata: {e}"))?;
    let tail: Value = serde_json::from_slice(&bytes)
        .map_err(|e| format!("HFQ v2 tail metadata is not valid JSON: {e}"))?;
    if let Some(full) = tail.get("metadata").and_then(Value::as_object) {
        if let Some(front_map) = front.as_object_mut() {
            for (k, v) in full {
                front_map.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
    }
    serde_json::to_string(&front).map_err(|e| format!("serialize merged HFQ metadata: {e}"))
}

fn read_hfq_inventory(path: &Path) -> Result<(HfqMetadata, Vec<HfqIndexTensor>), String> {
    let mut f = File::open(path).map_err(|e| format!("open model: {e}"))?;
    let mut header = [0u8; 32];
    f.read_exact(&mut header)
        .map_err(|e| format!("read HFQ header: {e}"))?;
    if &header[0..4] != b"HFQM" {
        return Err("not an HFQ container".to_string());
    }
    let version = u32::from_le_bytes(header[4..8].try_into().unwrap());
    let arch_id = u32::from_le_bytes(header[8..12].try_into().unwrap());
    let n_tensors = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
    let metadata_offset = u64::from_le_bytes(header[16..24].try_into().unwrap()) as usize;
    let data_offset = u64::from_le_bytes(header[24..32].try_into().unwrap()) as usize;
    let span_len = data_offset.saturating_sub(metadata_offset);
    if span_len == 0 || span_len > 256 * 1024 * 1024 {
        return Err(format!(
            "invalid or too-large metadata span: {metadata_offset}..{data_offset}"
        ));
    }
    f.seek(SeekFrom::Start(metadata_offset as u64))
        .map_err(|e| format!("seek HFQ metadata span: {e}"))?;
    let mut span = vec![0u8; span_len];
    f.read_exact(&mut span)
        .map_err(|e| format!("read HFQ metadata span: {e}"))?;
    let json_end = find_json_object_end(&span)
        .ok_or_else(|| "HFQ metadata JSON object was not terminated".to_string())?;
    let mut metadata_json = String::from_utf8(span[..json_end].to_vec())
        .map_err(|e| format!("HFQ metadata is not UTF-8: {e}"))?;
    if version >= 2 {
        metadata_json = merge_hfq_tail_metadata(&mut f, metadata_json)?;
    }

    if n_tensors == 0 && json_end == span.len() {
        return Ok((
            HfqMetadata {
                arch_id,
                metadata_json,
            },
            Vec::new(),
        ));
    }

    let mut pos = json_end;
    if pos + 4 > span.len() {
        return Err("HFQ index missing tensor count".to_string());
    }
    let idx_n = u32::from_le_bytes(span[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    if idx_n != n_tensors {
        return Err(format!(
            "HFQ index count {idx_n} != header tensor count {n_tensors}"
        ));
    }

    let mut tensors = Vec::with_capacity(idx_n);
    for _ in 0..idx_n {
        if pos + 2 > span.len() {
            return Err("HFQ index truncated at name length".to_string());
        }
        let name_len = u16::from_le_bytes(span[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;
        if pos + name_len + 2 > span.len() {
            return Err("HFQ index truncated at name/shape header".to_string());
        }
        let name = String::from_utf8(span[pos..pos + name_len].to_vec())
            .map_err(|e| format!("HFQ tensor name is not UTF-8: {e}"))?;
        pos += name_len;
        let quant_type = span[pos];
        pos += 1;
        let n_dims = span[pos] as usize;
        pos += 1;
        let per_entry_tail = if version >= 2 { 20 } else { 12 };
        if pos + n_dims * 4 + per_entry_tail > span.len() {
            return Err("HFQ index truncated at shape/data size".to_string());
        }
        let mut shape = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            shape.push(u32::from_le_bytes(span[pos..pos + 4].try_into().unwrap()));
            pos += 4;
        }
        pos += 4; // group_size
        pos += 8; // data_size
        if version >= 2 {
            pos += 8; // offset_div32
        }
        tensors.push(HfqIndexTensor {
            name,
            quant_type,
            shape,
        });
    }

    Ok((
        HfqMetadata {
            arch_id,
            metadata_json,
        },
        tensors,
    ))
}

/// Resolve a model identifier to a file path using the standard Hipfire local
/// lookup order.
/// The path `arg` is aliased to in a models.json. Schema 2 keeps aliases under
/// `aliases`; a bare top-level `name: path` is still honoured.
fn alias_target<'a>(map: &'a serde_json::Value, arg: &str) -> Option<&'a str> {
    map.get("aliases")
        .and_then(|aliases| aliases.get(arg))
        .or_else(|| map.get(arg))
        .and_then(|value| value.as_str())
}

pub fn find_model_in(arg: &str, models_dir: &Path, aliases_path: Option<&Path>) -> Option<PathBuf> {
    let direct = PathBuf::from(arg);
    if direct.exists() {
        return Some(direct);
    }

    let in_models = models_dir.join(arg);
    if in_models.exists() {
        return Some(in_models);
    }

    let with_ext = models_dir.join(format!("{arg}.hfq"));
    if with_ext.exists() {
        return Some(with_ext);
    }

    let query = ModelLookupQuery::parse(arg);
    if query.normalized != arg.to_ascii_lowercase() {
        let normalized = models_dir.join(&query.normalized);
        if normalized.exists() {
            return Some(normalized);
        }
        let normalized_with_ext = models_dir.join(format!("{}.hfq", query.normalized));
        if normalized_with_ext.exists() {
            return Some(normalized_with_ext);
        }
    }

    if let Some(aliases_path) = aliases_path {
        if let Ok(s) = std::fs::read_to_string(aliases_path) {
            if let Ok(map) = serde_json::from_str::<serde_json::Value>(&s) {
                if let Some(path_str) = alias_target(&map, arg) {
                    let p = PathBuf::from(path_str);
                    if p.exists() {
                        return Some(p);
                    }
                }
            }
        }
    }

    let mut candidates = scan_models_dir(models_dir, &query);
    candidates.sort_by_key(|p| model_candidate_rank(p, &query));
    candidates.into_iter().next()
}

/// True if a model identifier is safe to resolve *within* a fixed set of
/// roots — i.e. it cannot escape a root via an absolute path or a `..`
/// component. Bare names (`qwen3.5`), `name.hfq`, and `subdir/name` are fine;
/// `/etc/passwd`, `../secret`, and `a/../../secret` are rejected.
fn model_identifier_is_confined(arg: &str) -> bool {
    use std::path::Component;
    let path = Path::new(arg);
    if path.is_absolute() {
        return false;
    }
    !path.components().any(|component| {
        matches!(
            component,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    })
}

/// True once `candidate` exists and canonicalizes to a path inside `root`.
/// Canonicalizing both defeats symlinks that would otherwise escape the root.
fn path_confined_to_root(candidate: &Path, root: &Path) -> bool {
    match (candidate.canonicalize(), root.canonicalize()) {
        (Ok(candidate), Ok(root)) => candidate.starts_with(&root),
        _ => false,
    }
}

/// Resolve a model identifier to a file path, restricted to a fixed set of
/// read-only `roots`.
///
/// Unlike [`find_model_in`], this NEVER honors an arbitrary absolute path or a
/// `..`-escaping identifier, and every returned path is canonicalized and
/// confirmed to live inside one of `roots`. It is the resolver for **untrusted
/// (network) callers**, which must only reach models under the configured local
/// model root and any admin-configured extra root — not arbitrary filesystem
/// locations.
/// Local CLI/eval callers keep using [`find_model_in`], where naming an
/// explicit `./path` or absolute path is expected UX.
///
/// `aliases_path`, when given, is the admin-authored `models.json`; an alias is
/// only honored when its target also resolves inside one of `roots`, so an
/// alias cannot become a second escape vector.
pub fn find_model_in_roots(
    arg: &str,
    roots: &[PathBuf],
    aliases_path: Option<&Path>,
) -> Option<PathBuf> {
    if !model_identifier_is_confined(arg) {
        return None;
    }
    let query = ModelLookupQuery::parse(arg);
    for root in roots {
        let mut candidates = vec![root.join(arg), root.join(format!("{arg}.hfq"))];
        if query.normalized != arg.to_ascii_lowercase() {
            candidates.push(root.join(&query.normalized));
            candidates.push(root.join(format!("{}.hfq", query.normalized)));
        }
        for candidate in candidates {
            if candidate.exists() && path_confined_to_root(&candidate, root) {
                return Some(candidate);
            }
        }
        let mut scanned = scan_models_dir(root, &query);
        scanned.sort_by_key(|path| model_candidate_rank(path, &query));
        if let Some(path) = scanned
            .into_iter()
            .find(|path| path_confined_to_root(path, root))
        {
            return Some(path);
        }
    }

    // Admin-authored aliases: honor only when the target stays inside a root.
    if let Some(aliases_path) = aliases_path {
        if let Ok(contents) = std::fs::read_to_string(aliases_path) {
            if let Ok(map) = serde_json::from_str::<serde_json::Value>(&contents) {
                if let Some(target) = alias_target(&map, arg) {
                    let target = PathBuf::from(target);
                    if target.exists()
                        && roots
                            .iter()
                            .any(|root| path_confined_to_root(&target, root))
                    {
                        return Some(target);
                    }
                }
            }
        }
    }
    None
}

/// List all non-sidecar `.hfq` files directly under a models directory.
pub fn list_local_models_in(models_dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(models_dir) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let n = p
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_lowercase();
            if !n.ends_with(".hfq") || is_role_sidecar_name(&n) {
                return false;
            }
            // Canonical quantized role sidecars such as
            // `<identity>.dflash.oq4+.hfq` cannot be distinguished from a
            // feature-bearing primary by filename alone. Their dedicated HFQ
            // arch ids are authoritative; composed primaries retain the base
            // arch id and therefore remain listable.
            !read_hfq_arch_id(p).is_some_and(|arch_id| matches!(arch_id, 20..=22))
        })
        .collect();
    out.sort();
    out
}

/// The arch id from the 32-byte HFQ header alone. Listing needs nothing more,
/// and the full inventory read it replaced parsed every model's metadata span
/// and tensor index (104 MB over 50 models on halo): `/v1/models` took 5.5 s.
/// The front metadata JSON only: no tensor index, no v2 tail, at most
/// `max_bytes` read. Cheap enough to run over every model in a listing; role
/// blocks such as `embedding` live here. `None` if it does not end in
/// `max_bytes` or is not an HFQ container.
pub fn read_hfq_front_metadata(path: &Path, max_bytes: usize) -> Option<Value> {
    let mut f = File::open(path).ok()?;
    let mut header = [0u8; 32];
    f.read_exact(&mut header).ok()?;
    if &header[0..4] != b"HFQM" {
        return None;
    }
    let metadata_offset = u64::from_le_bytes(header[16..24].try_into().unwrap());
    let data_offset = u64::from_le_bytes(header[24..32].try_into().unwrap());
    let len = data_offset
        .checked_sub(metadata_offset)?
        .min(max_bytes as u64) as usize;
    f.seek(SeekFrom::Start(metadata_offset)).ok()?;
    let mut span = vec![0u8; len];
    f.read_exact(&mut span).ok()?;
    serde_json::from_slice(&span[..find_json_object_end(&span)?]).ok()
}

pub fn read_hfq_arch_id(path: &Path) -> Option<u32> {
    let mut header = [0u8; 12];
    File::open(path).ok()?.read_exact(&mut header).ok()?;
    (&header[0..4] == b"HFQM").then(|| u32::from_le_bytes(header[8..12].try_into().unwrap()))
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ModelRegistryAsset {
    pub id: String,
    pub file: String,
    pub path: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ModelArtifactName {
    pub id: String,
    pub model: String,
    pub size: Option<String>,
    pub tags: Vec<String>,
    pub features: Vec<String>,
    pub quant: String,
    pub arch: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct ModelParameterCounts {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_params: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_total_params: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_params: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_params: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantized_params: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped_params: Option<u64>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct LlmModelRegistryEntry {
    pub id: String,
    pub file: String,
    pub path: String,
    pub bytes: u64,
    pub model: String,
    pub size: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameter_counts: Option<ModelParameterCounts>,
    pub tags: Vec<String>,
    pub features: Vec<String>,
    pub quant: String,
    pub arch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hfq_arch_id: Option<u32>,
    pub triattn: Vec<ModelRegistryAsset>,
    pub drafts: Vec<ModelRegistryAsset>,
    pub chat_templates: Vec<ModelRegistryAsset>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct LlmModelRegistry {
    pub models_dir: String,
    pub triattn_dir: String,
    pub drafts_dir: String,
    pub templates_dir: String,
    pub models: Vec<LlmModelRegistryEntry>,
    pub triattn: Vec<ModelRegistryAsset>,
    pub drafts: Vec<ModelRegistryAsset>,
    pub chat_templates: Vec<ModelRegistryAsset>,
}

impl LlmModelRegistry {
    pub fn model_count(&self) -> usize {
        self.models.len()
    }

    pub fn sidecar_count(&self) -> usize {
        self.triattn.len() + self.drafts.len() + self.chat_templates.len()
    }
}

fn metadata_u64(value: Option<&Value>) -> Option<u64> {
    match value? {
        Value::Number(n) => n.as_u64(),
        Value::String(s) => s.trim().parse::<u64>().ok(),
        _ => None,
    }
}

fn metadata_string(value: Option<&Value>) -> Option<String> {
    value?
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn metadata_string_array(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|v| metadata_string(Some(v)))
        .collect()
}

fn config_u64_any(config: &Value, keys: &[&str]) -> Option<u64> {
    fn get_from_scope(scope: &Value, keys: &[&str]) -> Option<u64> {
        keys.iter().find_map(|key| metadata_u64(scope.get(*key)))
    }

    get_from_scope(config, keys)
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|scope| get_from_scope(scope, keys))
        })
        .or_else(|| {
            config
                .get("moe")
                .and_then(|scope| get_from_scope(scope, keys))
        })
        .or_else(|| {
            config
                .get("ffn_config")
                .and_then(|scope| get_from_scope(scope, keys))
        })
}

fn routed_moe_config_from_metadata(metadata: &Value) -> Option<(u64, u64)> {
    let config = metadata.get("config").unwrap_or(metadata);
    let num_experts = config_u64_any(
        config,
        &[
            "num_experts",
            "n_routed_experts",
            "num_local_experts",
            "n_experts",
        ],
    )?;
    let top_k = config_u64_any(
        config,
        &[
            "num_experts_per_tok",
            "num_experts_per_token",
            "n_experts_per_tok",
            "moe_top_k",
            "top_k",
            "num_selected_experts",
        ],
    )?;
    (num_experts > 0 && top_k > 0).then_some((num_experts, top_k))
}

fn is_routed_expert_tensor_name(name: &str) -> bool {
    if name.contains(".shared_expert") || name.contains(".shared_experts.") {
        return false;
    }
    name.contains(".mlp.experts.")
        || name.contains(".ffn.experts.")
        || name.contains(".block_sparse_moe.experts.")
        || name.contains(".feed_forward.experts.")
        || name.contains(".mixer.experts.")
}

fn index_tensor_param_count(tensor: &HfqIndexTensor) -> u64 {
    tensor
        .shape
        .iter()
        .fold(1u64, |acc, &dim| acc.saturating_mul(dim as u64))
}

pub fn hfq_parameter_counts(metadata: &Value) -> Option<ModelParameterCounts> {
    let counts = metadata.get("parameter_counts")?;
    let parsed = ModelParameterCounts {
        total_params: metadata_u64(counts.get("total_params")),
        source_total_params: metadata_u64(counts.get("source_total_params")),
        active_params: metadata_u64(counts.get("active_params")),
        effective_params: metadata_u64(counts.get("effective_params")),
        quantized_params: metadata_u64(counts.get("quantized_params")),
        skipped_params: metadata_u64(counts.get("skipped_params")),
    };
    (parsed.total_params.is_some()
        || parsed.source_total_params.is_some()
        || parsed.active_params.is_some()
        || parsed.effective_params.is_some()
        || parsed.quantized_params.is_some()
        || parsed.skipped_params.is_some())
    .then_some(parsed)
}

fn parameter_counts_from_hfq_index(
    metadata: &Value,
    tensors: &[HfqIndexTensor],
) -> Option<ModelParameterCounts> {
    let total_params = tensors
        .iter()
        .map(index_tensor_param_count)
        .fold(0u64, u64::saturating_add);
    if total_params == 0 {
        return None;
    }
    let routed_expert_params = tensors
        .iter()
        .filter(|tensor| is_routed_expert_tensor_name(&tensor.name))
        .map(index_tensor_param_count)
        .fold(0u64, u64::saturating_add);
    let effective_params = if routed_expert_params > 0 {
        if let Some((num_experts, top_k)) = routed_moe_config_from_metadata(metadata) {
            total_params
                .saturating_sub(routed_expert_params)
                .saturating_add(routed_expert_params.saturating_mul(top_k) / num_experts)
        } else {
            total_params
        }
    } else {
        total_params
    };

    Some(ModelParameterCounts {
        total_params: Some(total_params),
        source_total_params: Some(total_params),
        active_params: Some(effective_params),
        effective_params: Some(effective_params),
        quantized_params: None,
        skipped_params: None,
    })
}

fn compact_param_count(count: u64) -> String {
    const UNITS: &[(&str, u64)] = &[
        ("T", 1_000_000_000_000),
        ("B", 1_000_000_000),
        ("M", 1_000_000),
        ("K", 1_000),
    ];
    for &(suffix, base) in UNITS {
        if count >= base {
            let whole = count / base;
            let rem = count % base;
            if rem == 0 || whole >= 100 {
                return format!("{whole}{suffix}");
            }
            let tenth = (rem * 10 + base / 2) / base;
            return if tenth == 10 {
                format!("{}{}", whole + 1, suffix)
            } else if tenth == 0 {
                format!("{whole}{suffix}")
            } else {
                format!("{whole}.{tenth}{suffix}")
            };
        }
    }
    count.to_string()
}

fn parameter_count_size_label(counts: &ModelParameterCounts) -> Option<String> {
    let total = counts.source_total_params.or(counts.total_params);
    let effective = counts.effective_params.or(counts.active_params);
    let active = counts.active_params;
    match total {
        Some(total) => {
            let total_label = compact_param_count(total);
            if let Some(effective) = effective.filter(|&n| n != total) {
                Some(format!("{total_label}-E{}", compact_param_count(effective)))
            } else if let Some(active) = active.filter(|&n| n != total) {
                Some(format!("{total_label}-A{}", compact_param_count(active)))
            } else {
                Some(total_label)
            }
        }
        None => effective
            .map(|n| format!("E{}", compact_param_count(n)))
            .or_else(|| active.map(|n| format!("A{}", compact_param_count(n)))),
    }
}

fn metadata_model_name(metadata: &Value, fallback_path: &Path) -> String {
    let config = metadata.get("config").unwrap_or(metadata);
    let candidates = [
        metadata.get("model_name"),
        metadata.get("model_id"),
        metadata.get("name"),
        config.get("_name_or_path"),
        config.get("name_or_path"),
    ];
    candidates
        .into_iter()
        .filter_map(metadata_string)
        .filter_map(|name| {
            let trimmed = name.trim().trim_end_matches(['/', '\\']);
            let leaf = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed).trim();
            (!leaf.is_empty() && leaf != ".").then(|| leaf.to_string())
        })
        .next()
        .unwrap_or_else(|| model_display_name(fallback_path))
}

fn metadata_quant_token(metadata: &Value) -> Option<String> {
    [
        metadata.get("quant_format"),
        metadata.get("output_quant_format"),
        metadata.get("quant"),
        metadata.get("quantization").and_then(|q| q.get("format")),
        metadata
            .get("hipfire_quantization")
            .and_then(|q| q.get("format")),
    ]
    .into_iter()
    .filter_map(metadata_string)
    .next()
    .map(|s| s.to_ascii_lowercase())
}

fn metadata_artifact_arch(metadata: &Value) -> Option<String> {
    [
        metadata.get("artifact_arch"),
        metadata.get("gpu_arch"),
        metadata.get("target_arch"),
    ]
    .into_iter()
    .filter_map(metadata_string)
    .next()
}

pub fn build_local_llm_registry() -> LlmModelRegistry {
    let hipfire = hipfire_config::hipfire_dir();
    let loaded = hipfire_config::load_config_bundle();
    let models_dir = hipfire_config::configured_models_dir(&loaded.config);
    build_llm_registry_in(
        &models_dir,
        &hipfire.join("triattn"),
        &hipfire.join("drafts"),
        &hipfire.join("templates"),
    )
}

pub fn build_llm_registry_in(
    models_dir: &Path,
    triattn_dir: &Path,
    drafts_dir: &Path,
    templates_dir: &Path,
) -> LlmModelRegistry {
    let triattn = scan_registry_assets(triattn_dir, is_triattn_file_name);
    let drafts = scan_registry_assets(drafts_dir, is_draft_file_name);
    let chat_templates = scan_registry_assets(templates_dir, is_chat_template_file_name);
    let models = scan_primary_models(models_dir)
        .into_iter()
        .filter_map(|model| {
            let file = model
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string();
            let (metadata, tensors) = read_hfq_inventory(&model).ok()?;
            let metadata_value: Value =
                serde_json::from_str(&metadata.metadata_json).unwrap_or(Value::Null);
            let parameter_counts = hfq_parameter_counts(&metadata_value)
                .or_else(|| parameter_counts_from_hfq_index(&metadata_value, &tensors));
            let size = parameter_counts
                .as_ref()
                .and_then(parameter_count_size_label);
            let model_name = metadata_model_name(&metadata_value, &model);
            let tags = metadata_string_array(metadata_value.get("tags"));
            let features = metadata_string_array(metadata_value.get("features"));
            let quant =
                metadata_quant_token(&metadata_value).unwrap_or_else(|| "unknown".to_string());
            let arch = metadata_artifact_arch(&metadata_value);
            let mut model_triattn =
                matching_assets(&triattn, |asset| triattn_matches_model(&asset.file, &file));
            model_triattn.sort_by(|a, b| a.file.cmp(&b.file).then_with(|| a.path.cmp(&b.path)));
            model_triattn.dedup_by(|a, b| a.path == b.path);

            let mut model_drafts =
                matching_assets(&drafts, |asset| draft_matches_model(&asset.file, &file));
            model_drafts.sort_by(|a, b| a.file.cmp(&b.file).then_with(|| a.path.cmp(&b.path)));
            model_drafts.dedup_by(|a, b| a.path == b.path);

            let model_templates = matching_assets(&chat_templates, |asset| {
                template_matches_model(&asset.file, &file)
            });

            Some(LlmModelRegistryEntry {
                id: model_display_name(&model),
                file,
                path: model.to_string_lossy().to_string(),
                bytes: file_len(&model),
                model: model_name,
                size,
                parameter_counts,
                tags,
                features,
                quant,
                arch,
                hfq_arch_id: Some(metadata.arch_id),
                triattn: model_triattn,
                drafts: model_drafts,
                chat_templates: model_templates,
            })
        })
        .collect::<Vec<_>>();

    LlmModelRegistry {
        models_dir: models_dir.to_string_lossy().to_string(),
        triattn_dir: triattn_dir.to_string_lossy().to_string(),
        drafts_dir: drafts_dir.to_string_lossy().to_string(),
        templates_dir: templates_dir.to_string_lossy().to_string(),
        models,
        triattn,
        drafts,
        chat_templates,
    }
}

fn scan_primary_models(models_dir: &Path) -> Vec<PathBuf> {
    let mut out = list_local_models_in(models_dir);
    out.sort();
    out
}

fn scan_registry_assets(dir: &Path, predicate: impl Fn(&str) -> bool) -> Vec<ModelRegistryAsset> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_file())
        .filter_map(|path| {
            let file = path.file_name()?.to_string_lossy().to_string();
            predicate(&file).then(|| registry_asset(path))
        })
        .collect::<Vec<_>>();
    out.sort_by(|a, b| a.file.cmp(&b.file).then_with(|| a.path.cmp(&b.path)));
    out
}

fn registry_asset(path: PathBuf) -> ModelRegistryAsset {
    let file = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    ModelRegistryAsset {
        id: file
            .trim_end_matches(".jinja")
            .trim_end_matches(".j2")
            .trim_end_matches(".hfq")
            .to_string(),
        file,
        bytes: file_len(&path),
        path: path.to_string_lossy().to_string(),
    }
}

fn matching_assets(
    assets: &[ModelRegistryAsset],
    predicate: impl Fn(&ModelRegistryAsset) -> bool,
) -> Vec<ModelRegistryAsset> {
    assets
        .iter()
        .filter(|asset| predicate(asset))
        .cloned()
        .collect()
}

fn file_len(path: &Path) -> u64 {
    fs::metadata(path).map(|meta| meta.len()).unwrap_or(0)
}

fn is_triattn_file_name(file: &str) -> bool {
    file.to_ascii_lowercase().ends_with(".triattn.hfq")
}

fn is_draft_file_name(file: &str) -> bool {
    let file = file.to_ascii_lowercase();
    file.ends_with(".hfq") && file.split('.').any(|group| group == "dflash")
}

fn is_chat_template_file_name(file: &str) -> bool {
    let file = file.to_ascii_lowercase();
    file.ends_with(".jinja")
}

fn triattn_matches_model(sidecar_file: &str, model_file: &str) -> bool {
    model_sidecar_identity(model_file)
        .is_some_and(|identity| sidecar_file == format!("{identity}.triattn.hfq"))
}

fn draft_matches_model(draft_file: &str, model_file: &str) -> bool {
    dflash_draft_candidates(model_file)
        .iter()
        .any(|candidate| candidate == draft_file)
}

fn model_sidecar_identity(model_file: &str) -> Option<String> {
    let stem = model_file.strip_suffix(".hfq")?;
    // New convention: `--` separates the model name from the machine section.
    if let Some((identity, _machine)) = stem.split_once("--") {
        return (!identity.is_empty()).then(|| identity.to_string());
    }
    // Legacy dotted form: the name ends where the quant group begins.
    let groups = stem.split('.').collect::<Vec<_>>();
    let quant_start = find_canonical_quant_group(&groups)
        .map(|(start, _)| start)
        .unwrap_or(groups.len());
    let identity = groups[..quant_start]
        .iter()
        .filter(|group| !is_feature_group(&group.to_ascii_lowercase()))
        .copied()
        .collect::<Vec<_>>()
        .join(".");
    (!identity.is_empty()).then_some(identity)
}

fn template_matches_model(template_file: &str, model_file: &str) -> bool {
    Path::new(model_file)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .map(|stem| template_file == format!("{stem}.jinja"))
        .unwrap_or(false)
}

pub fn parse_canonical_model_artifact_name(name: &str) -> Option<ModelArtifactName> {
    let id = name
        .strip_suffix(".hfq")
        .or_else(|| name.strip_suffix(".hfq.tmp"))?;
    if id.contains(':') || is_role_sidecar_name(name) {
        return None;
    }

    // New convention: `--` separates the human-readable model name from the
    // machine-readable dotted section (features, quant, arch). Model names use
    // only single hyphens, so `--` is an unambiguous boundary. Old artifacts
    // have no `--` and fall through to the all-dotted heuristic below.
    if let Some((identity, machine)) = id.split_once("--") {
        return parse_from_machine_section(id, identity, machine);
    }

    let mut groups = id.split('.').collect::<Vec<_>>();
    if groups.is_empty() {
        return None;
    }

    let arch = groups
        .last()
        .copied()
        .filter(|group| is_arch_group(group))
        .map(str::to_string);
    if arch.is_some() {
        groups.pop();
    }

    let (quant_start, quant) = find_canonical_quant_group(&groups)?;
    let mut prefix_groups = groups[..quant_start].to_vec();
    let mut features = Vec::new();
    while prefix_groups
        .last()
        .is_some_and(|group| is_feature_group(group))
    {
        features.push(prefix_groups.pop().unwrap().to_string());
    }
    features.reverse();

    let identity = prefix_groups.join(".");
    if identity.is_empty() {
        return None;
    }
    let (model, size, tags) = parse_model_identity(&identity)?;
    Some(ModelArtifactName {
        id: id.to_string(),
        model,
        size,
        tags,
        features,
        quant,
        arch,
    })
}

/// Parse the new `--`-delimited form: `identity` is the human-readable model
/// name; `machine` is the dotted `[feature...].<quant>[.arch]` section.
fn parse_from_machine_section(
    id: &str,
    identity: &str,
    machine: &str,
) -> Option<ModelArtifactName> {
    let mut groups = machine
        .split('.')
        .filter(|g| !g.is_empty())
        .collect::<Vec<_>>();
    if groups.is_empty() {
        return None;
    }

    let arch = groups
        .last()
        .copied()
        .filter(|group| is_arch_group(group))
        .map(str::to_string);
    if arch.is_some() {
        groups.pop();
    }

    let (quant_start, quant) = find_canonical_quant_group(&groups)?;
    let features = groups[..quant_start]
        .iter()
        .map(|s| s.to_string())
        .collect::<Vec<_>>();
    // Everything left of the quant in the machine section must be a known
    // feature group; anything else means this is not a canonical name.
    if !features.iter().all(|f| is_feature_group(f)) {
        return None;
    }

    let (model, size, tags) = parse_model_identity(identity)?;
    Some(ModelArtifactName {
        id: id.to_string(),
        model,
        size,
        tags,
        features,
        quant,
        arch,
    })
}

fn find_canonical_quant_group(groups: &[&str]) -> Option<(usize, String)> {
    if groups.len() >= 2 {
        let start = groups.len() - 2;
        let candidate = groups[start..].join(".");
        if is_canonical_mixed_quant_group(&candidate) {
            return Some((start, candidate.to_ascii_lowercase()));
        }
    }
    if let Some(group) = groups.last() {
        if is_canonical_quant_group(group) {
            return Some((groups.len() - 1, group.to_ascii_lowercase()));
        }
    }
    None
}

fn is_canonical_quant_group(group: &str) -> bool {
    let parts = group.split('-').collect::<Vec<_>>();
    let token = parts.last().copied().unwrap_or(group).to_ascii_lowercase();
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"^(?:(?:mq\d+(?:\.\d+)?l?)|(?:oq\d+(?:\.\d+)?))\+{0,2}$|^(?:bf16|f16|fp16)$")
            .unwrap()
    });
    re.is_match(&token)
        && parts[..parts.len().saturating_sub(1)]
            .iter()
            .all(|modifier| is_quant_modifier_segment(modifier))
}

fn is_quant_modifier_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_lowercase())
        && segment
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
}

fn is_canonical_mixed_quant_group(group: &str) -> bool {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^(?:m[q]|o[q])\d+\.\d+\+{0,2}$").unwrap());
    re.is_match(&group.to_ascii_lowercase())
}

fn is_arch_group(group: &str) -> bool {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^gfx\d{3,4}$").unwrap());
    re.is_match(group)
}

fn is_feature_group(group: &str) -> bool {
    // A group may carry the embedded marker (`+dflash`) when the role lives
    // inside a bundle rather than naming the artifact; either spelling is a
    // feature group and neither belongs to the model identity.
    let bare = group.strip_prefix('+').unwrap_or(group);
    matches!(
        bare,
        "mtp" | "vl" | "dflash" | "triattn" | "jinja" | "hessian" | "npu"
    )
}

fn parse_model_identity(identity: &str) -> Option<(String, Option<String>, Vec<String>)> {
    let parts = identity.split('-').collect::<Vec<_>>();
    let size_idx = parts.iter().position(|part| is_size_token(part))?;
    let model = parts[..size_idx].join("-");
    if model.is_empty() {
        return None;
    }
    let mut size = parts[size_idx].to_string();
    let mut tag_start = size_idx + 1;
    if parts
        .get(tag_start)
        .is_some_and(|part| is_active_size_token(part))
    {
        size.push('-');
        size.push_str(parts[tag_start]);
        tag_start += 1;
    }
    let tags = parts[tag_start..]
        .iter()
        .filter(|tag| !tag.is_empty())
        .map(|tag| (*tag).to_string())
        .collect::<Vec<_>>();
    Some((model, Some(size), tags))
}

fn is_size_token(token: &str) -> bool {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^\d+(?:\.\d+)?[kKmMbBtT]$").unwrap());
    re.is_match(token)
}

fn is_active_size_token(token: &str) -> bool {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^[aAeE]\d+(?:\.\d+)?[kKmMbBtT]$").unwrap());
    re.is_match(token)
}

/// Discover a DFlash draft sidecar next to a target model artifact.
pub fn discover_dflash_draft_for_model(model: &Path) -> Option<PathBuf> {
    if !model.is_file() {
        return None;
    }
    let dir = model.parent().unwrap_or_else(|| Path::new("."));
    let filename = model.file_name().and_then(|name| name.to_str())?;
    dflash_draft_search_dirs(dir)
        .into_iter()
        .flat_map(|search_dir| {
            dflash_draft_candidates(filename)
                .into_iter()
                .map(move |candidate| search_dir.join(candidate))
        })
        .find(|candidate| candidate.is_file())
}

/// Discover the canonical loose TriAttention/CASK sidecar for a model. The
/// model identity excludes role and quant dot-groups, so a bundled name and an
/// unbundled base resolve the same `<identity>.triattn.hfq` sibling.
pub fn discover_triattn_for_model(model: &Path) -> Option<PathBuf> {
    if !model.is_file() {
        return None;
    }
    let model_dir = model.parent().unwrap_or_else(|| Path::new("."));
    let filename = model.file_name().and_then(|name| name.to_str())?;
    let identity = model_sidecar_identity(filename)?;
    let candidate = format!("{identity}.triattn.hfq");
    let mut dirs = vec![
        model_dir.to_path_buf(),
        hipfire_config::hipfire_dir().join("triattn"),
    ];
    dirs.dedup();
    dirs.into_iter()
        .map(|dir| dir.join(&candidate))
        .find(|path| path.is_file())
}

fn dflash_draft_search_dirs(model_dir: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![model_dir.to_path_buf()];
    let hipfire = hipfire_config::hipfire_dir();
    let loaded = hipfire_config::load_config_bundle();
    dirs.push(hipfire.join("drafts"));
    dirs.push(hipfire_config::configured_models_dir(&loaded.config));
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd.join("models"));
        dirs.push(cwd.join("../../models"));
    }
    dirs
}

/// Return candidate DFlash draft sidecar filenames for a target model filename.
pub fn dflash_draft_candidates(filename: &str) -> Vec<String> {
    let Some(identity) = model_sidecar_identity(filename) else {
        return Vec::new();
    };
    // Canonical: `<identity>--dflash.<quant>.hfq`. A DFlash sidecar carries a
    // quant token, so it has a machine section and takes the `--` name/machine
    // boundary like any other quant-bearing artifact (AGENTS.md "Artifact
    // Names"). Role sidecars WITHOUT a quant (`.triattn.hfq`, `.jinja.`) keep
    // their plain dotted role suffix.
    let canonical = DFLASH_SIDECAR_QUANTS
        .iter()
        .map(|quant| format!("{identity}--dflash.{quant}.hfq"));
    // Transition fallbacks, probed after the canonical names so a rename always
    // wins. Both spellings predate the boundary and still exist on disk:
    //   * `Model.dflash.oq4+.hfq` — dotted, no boundary;
    //   * `Model-BF16.dflash.hfq` — quant as a dash tag before the role, which
    //     `scripts/induct_model.py` emitted.
    // Same dual-mode transition #183 used when it introduced `--`. Delete these
    // once no `~/.hipfire/drafts` artifact uses them.
    let legacy_dotted = DFLASH_SIDECAR_QUANTS
        .iter()
        .map(|quant| format!("{identity}.dflash.{quant}.hfq"));
    let legacy_tagged = ["BF16", "F16", "MQ6", "MQ4", "MQ3"]
        .into_iter()
        .map(|quant| format!("{identity}-{quant}.dflash.hfq"));
    canonical
        .chain(legacy_dotted)
        .chain(legacy_tagged)
        .collect()
}

/// Drafter quant tokens probed for a DFlash sidecar, best precision first.
/// Lowercase because they are machine-section groups, like any quant token.
const DFLASH_SIDECAR_QUANTS: [&str; 4] = ["oq4+", "oq8+", "bf16", "f16"];

/// Discover a DSpark drafter sidecar next to a target model artifact.
///
/// Mirrors [`discover_dflash_draft_for_model`] exactly but keys off the
/// `.dspark.hfq` filename role instead of `.dflash.hfq` / `.draft.hfq`. The
/// DSpark drafter carries its own arch id ([`ARCH_ID_DSPARK_DRAFT`] = 22) in
/// the sidecar header, but — like DFlash — discovery is filename-driven, not
/// header-driven, so a dense (arch 0/1) target can find its sidecar without
/// opening every neighbouring `.hfq`.
pub fn discover_dspark_draft_for_model(model: &Path) -> Option<PathBuf> {
    if !model.is_file() {
        return None;
    }
    let dir = model.parent().unwrap_or_else(|| Path::new("."));
    let filename = model.file_name().and_then(|name| name.to_str())?;
    dflash_draft_search_dirs(dir)
        .into_iter()
        .flat_map(|search_dir| {
            dspark_draft_candidates(filename)
                .into_iter()
                .map(move |candidate| search_dir.join(candidate))
        })
        .find(|candidate| candidate.is_file())
}

/// Return candidate DSpark drafter sidecar filenames for a target filename.
/// Same stem/quant parse as the DFlash candidates, but only the `dspark` role.
pub fn dspark_draft_candidates(filename: &str) -> Vec<String> {
    let mut out = Vec::new();
    // Direct sibling `<target-stem>.dspark.hfq` — the natural name emitted by
    // dspark_export / dspark_convert. Works for ANY target, including the dense
    // llama/qwen3 (arch 0/1) DSpark path, which the qwen3.5-family stem/quant
    // grammar below does not parse.
    if let Some(stem) = filename.strip_suffix(".hfq") {
        out.push(format!("{stem}.dspark.hfq"));
    }
    // Family-specific cross-quant fallbacks (e.g. qwen3.5 mq3↔mq4).
    if let Some(target) = parse_dspark_target(filename) {
        let mut quants = vec![target.quant.clone()];
        if target.family == "qwen3" && target.quant == "mq3" {
            quants.push("mq4".to_string());
        } else if target.family == "qwen3" && target.quant == "mq4" {
            quants.push("mq3".to_string());
        }
        out.extend(
            quants
                .into_iter()
                .map(|q| target.format_candidate(&q, "dspark")),
        );
    }
    out
}

/// Parse a target filename into its stem/quant/separator for DSpark sidecar
/// naming. The stem+quant grammar is identical to DFlash's, so this delegates
/// to [`parse_dflash_target`]; only the emitted role (`dspark`) differs.
fn parse_dspark_target(filename: &str) -> Option<DflashDraftTarget> {
    parse_dflash_target(filename)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DflashDraftTarget {
    family: &'static str,
    stem: String,
    quant: String,
    separator: char,
}

impl DflashDraftTarget {
    fn format_candidate(&self, quant: &str, role: &str) -> String {
        format!("{}{}{}.{}.hfq", self.stem, self.separator, quant, role)
    }
}

fn parse_dflash_target(filename: &str) -> Option<DflashDraftTarget> {
    let stem = filename.strip_suffix(".hfq").unwrap_or(filename);
    parse_qwen_dflash_target(stem).or_else(|| parse_lfm2_dflash_target(stem))
}

fn parse_qwen_dflash_target(stem: &str) -> Option<DflashDraftTarget> {
    let parts: Vec<_> = stem.split('-').collect();
    if parts.len() < 2 || !parts[0].starts_with("qwen3.") {
        return None;
    }
    let quant = parts
        .iter()
        .rev()
        .find(|part| matches!(**part, "mq3" | "mq4" | "mq6" | "mq8"))
        .map(|part| (*part).to_string())?;
    let quant_idx = parts
        .iter()
        .rposition(|part| *part == quant)
        .unwrap_or(parts.len());
    if quant_idx < 2 {
        return None;
    }
    Some(DflashDraftTarget {
        family: "qwen3",
        stem: parts[..quant_idx].join("-"),
        quant,
        separator: '-',
    })
}

fn parse_lfm2_dflash_target(stem: &str) -> Option<DflashDraftTarget> {
    let lower = stem.to_ascii_lowercase();
    if !(lower.starts_with("lfm2") || lower.starts_with("liquidai-lfm2")) {
        return None;
    }
    const QUANTS: &[&str] = &[
        "oq4+", "q8f16", "mq3", "mq4", "mq6", "mq8", "oq4", "oq8", "q8",
    ];
    for quant in QUANTS {
        for separator in ['-', '.'] {
            let suffix = format!("{separator}{quant}");
            if lower.ends_with(&suffix) {
                let stem_end = stem.len().saturating_sub(suffix.len());
                if stem_end == 0 {
                    return None;
                }
                return Some(DflashDraftTarget {
                    family: "lfm2",
                    stem: stem[..stem_end].to_string(),
                    quant: (*quant).to_string(),
                    separator,
                });
            }
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ModelLookupQuery {
    normalized: String,
    base: String,
    quant: Option<String>,
}

impl ModelLookupQuery {
    fn parse(arg: &str) -> Self {
        let normalized_tag = normalize_tag_stem(arg);
        let normalized = normalized_tag
            .strip_suffix(".hfq")
            .unwrap_or(&normalized_tag)
            .to_string();
        let (base, quant) = split_quant_suffix(&normalized)
            .map(|(base, quant)| (base.to_string(), Some(quant.to_string())))
            .unwrap_or_else(|| (normalized.clone(), None));
        Self {
            normalized,
            base,
            quant,
        }
    }
}

fn split_quant_suffix(stem: &str) -> Option<(&str, &str)> {
    let mut quants: Vec<&str> = QUANT_PREFERENCE.to_vec();
    quants.sort_by_key(|q| std::cmp::Reverse(q.len()));
    quants.into_iter().find_map(|quant| {
        if stem == quant {
            return None;
        }
        for sep in ['-', '.'] {
            let suffix = format!("{sep}{quant}");
            if let Some(base) = stem.strip_suffix(&suffix) {
                if !base.is_empty() {
                    return Some((base, quant));
                }
            }
        }
        None
    })
}

fn scan_models_dir(dir: &Path, query: &ModelLookupQuery) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        maybe_push_model_candidate(&mut out, &path, query);
        if path.is_dir() {
            if let Ok(sub) = std::fs::read_dir(&path) {
                for se in sub.flatten() {
                    maybe_push_model_candidate(&mut out, &se.path(), query);
                }
            }
        }
    }
    out
}

fn maybe_push_model_candidate(out: &mut Vec<PathBuf>, path: &Path, query: &ModelLookupQuery) {
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_lowercase();
    if name.ends_with(".hfq")
        && !is_role_sidecar_name(&name)
        && model_name_matches_query(&name, query)
    {
        out.push(path.to_path_buf());
    }
}

fn model_name_matches_query(name: &str, query: &ModelLookupQuery) -> bool {
    let stem = name.strip_suffix(".hfq").unwrap_or(name);
    if stem == query.normalized {
        return true;
    }
    if let Some(want_quant) = &query.quant {
        let Some((base, quant)) = split_model_quant(stem) else {
            return false;
        };
        return quant == want_quant && base == query.base;
    }
    stem == query.base
        || stem.strip_prefix(&query.base).is_some_and(|rest| {
            rest.starts_with('-') || rest.starts_with('.') || rest.starts_with('+')
        })
}

fn split_model_quant(stem: &str) -> Option<(&str, &str)> {
    let mut quants: Vec<&str> = QUANT_PREFERENCE.to_vec();
    quants.sort_by_key(|q| std::cmp::Reverse(q.len()));
    quants.into_iter().find_map(|quant| {
        let mut start = 0;
        while let Some(rel) = stem[start..].find(quant) {
            let idx = start + rel;
            let before = idx > 0
                && stem[..idx]
                    .chars()
                    .next_back()
                    .is_some_and(|c| matches!(c, '-' | '.'));
            let after_idx = idx + quant.len();
            let after = after_idx == stem.len()
                || stem[after_idx..]
                    .chars()
                    .next()
                    .is_some_and(|c| matches!(c, '-' | '.'));
            if before && after {
                let base = &stem[..idx - 1];
                if !base.is_empty() {
                    return Some((base, quant));
                }
            }
            start = after_idx;
        }
        None
    })
}

fn model_candidate_rank(path: &Path, query: &ModelLookupQuery) -> (usize, usize, String) {
    let sort_name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_lowercase();
    let stem = sort_name.strip_suffix(".hfq").unwrap_or(&sort_name);
    let base_rank = split_model_quant(stem)
        .map(|(base, _)| usize::from(base != query.base))
        .unwrap_or_else(|| usize::from(stem != query.base));
    (quant_preference_rank(path), base_rank, sort_name)
}

fn find_json_object_end(bytes: &[u8]) -> Option<usize> {
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate() {
        if escape {
            escape = false;
            continue;
        }
        if b == b'\\' && in_string {
            escape = true;
            continue;
        }
        if b == b'"' {
            in_string = !in_string;
            continue;
        }
        if in_string {
            continue;
        }
        if b == b'{' {
            depth += 1;
        } else if b == b'}' {
            depth -= 1;
            if depth == 0 {
                return Some(i + 1);
            }
        }
    }
    None
}

/// Shared typed contract for loading a model into a runtime worker.
#[derive(Debug, Deserialize, Serialize)]
pub struct ModelLoadRequest {
    pub model: String,
    pub params: ModelLoadParams,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worker_key_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
}

/// Common load parameters shared by daemon protocol clients and future direct
/// library adapters. Daemon-only tuning fields remain in the daemon raw JSON
/// path until they have stable library ownership.
#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct ModelLoadParams {
    pub max_seq: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub physical_cap: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_cache: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_adaptive: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flash_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dflash_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spec_adaptive_block: Option<bool>,
    /// Fixed speculative verify block; `None`/0 = auto. See `spec_block`.
    pub spec_block: Option<u32>,
    /// Per-request MoE routing trace. See `moe_trace`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moe_trace: Option<bool>,
    /// Page routed experts in while idle. See `expert_warmup`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_warmup: Option<bool>,
    /// Keep prefill-layout weight copies. See `prefill_weight_copies`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_weight_copies: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft: Option<String>,
    /// Render prompts through the model's Jinja chat template. `None` is `auto` —
    /// the arch's own default stands (see [`chat_prompt_policy`]) — which is also what
    /// an older caller that sends no params gets.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jinja_chat: Option<bool>,
    /// Chat template overriding the artifact's embedded one. Only consulted while
    /// `jinja_chat` is on — that is the sole path where a template renders the prompt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat_template_file: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cask_sidecar: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cask: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cask_budget: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cask_beta: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cask_core_frac: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cask_fold_m: Option<u32>,
    /// Load-time GPU slab policy (`auto` | `off` | `on`), forwarded from
    /// `HipfireConfig::gpu_slab_load`. The daemon installs it as
    /// `HIPFIRE_GPU_SLAB_LOAD` for the duration of the load, which is how the
    /// arch loader already consumes it — see `qwen35::loading::gpu_slab_load_enabled`.
    /// `None` means "auto", i.e. leave the loader's UMA auto-detect alone.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_slab_load: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmq_screen: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmq_screen_threshold: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_compression: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_threshold: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_keep_ratio: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_alpha: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_min_keep: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_sink: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_recent: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_block: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_drafter: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_drafter_device: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_profile: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_sparse_threshold: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp_k: Option<u32>,
    /// `lmhead_twostage` as resolved for this model, sent even when empty so a
    /// `model_overrides` entry can turn a global value off.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lmhead_twostage: Option<String>,
    /// `lora_adapter` as resolved for this model (absent: none).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora_adapter: Option<String>,
    /// `weight_patch` as resolved for this model (absent: none).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight_patch: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub residency_mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub module_vram_budget_bytes: Option<u64>,
    // n-gram speculative decode. These travel as load params like every other
    // resolved setting; without them the daemon's load handler fell back to
    // re-reading config.json from disk, which resolves with no CLI layer and no
    // model tag — so `--flag` overrides and model_overrides were invisible to
    // this whole family.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ngram_spec: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ngram_spec_store_root: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ngram_spec_scope: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ngram_spec_store_mb: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ngram_spec_orders: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ngram_spec_chain_floor: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ngram_spec_max_spine: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ngram_spec_promote_count: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ngram_spec_write_target: Option<String>,
}

impl ModelLoadParams {
    pub fn from_hipfire_config(config: &hipfire_config::HipfireConfig) -> Self {
        // One setting, two wire params: the daemon still receives a mode and an
        // optional drafter path, so the protocol is unchanged.
        let (dflash_mode, dflash_draft) =
            hipfire_config::dflash_draft_setting(&config.dflash_draft);
        let mut params = Self::from_common_config_values(
            config.max_seq,
            &config.kv_cache,
            &config.flash_mode,
            dflash_mode,
            config.cask_sidecar.as_deref(),
        );
        params.draft = dflash_draft.map(str::to_string);
        params.ngram_spec = Some(config.ngram_spec);
        params.ngram_spec_store_root = Some(config.ngram_spec_store_root.clone());
        params.ngram_spec_scope = Some(config.ngram_spec_scope.clone());
        params.ngram_spec_store_mb = Some(config.ngram_spec_store_mb);
        params.ngram_spec_orders = Some(config.ngram_spec_orders.clone());
        params.ngram_spec_chain_floor = Some(config.ngram_spec_chain_floor);
        params.ngram_spec_max_spine = Some(config.ngram_spec_max_spine);
        params.ngram_spec_promote_count = Some(config.ngram_spec_promote_count);
        params.ngram_spec_write_target = Some(config.ngram_spec_write_target.clone());
        // `auto` stays `None` so the arch default survives the trip; only an
        // explicit `on`/`off` overrides it.
        params.jinja_chat = match config.jinja_chat.as_str() {
            "on" => Some(true),
            "off" => Some(false),
            _ => None,
        };
        params.chat_template_file = config.chat_template_file.clone();
        params.kv_adaptive = non_off_value(&config.kv_adaptive);
        params.spec_adaptive_block = Some(config.spec_adaptive_block);
        params.spec_block = Some(config.spec_block);
        params.moe_trace = Some(config.moe_trace);
        params.expert_warmup = Some(config.expert_warmup);
        params.prefill_weight_copies = Some(config.prefill_weight_copies);
        params.gpu_slab_load = non_auto_value(&config.gpu_slab_load);
        params.mmq_screen = Some(config.mmq_screen != "off");
        params.mmq_screen_threshold = Some(config.mmq_screen_threshold);
        if params.cask_sidecar.is_some() {
            params.cask = Some(config.cask);
            params.cask_budget = Some(config.cask_budget);
            params.cask_beta = Some(config.cask_beta);
            params.cask_core_frac = Some(config.cask_core_frac);
            params.cask_fold_m = Some(config.cask_fold_m);
        }
        if config.prefill_compression != "off" {
            if let Some(drafter) = config.prefill_drafter.as_deref().and_then(non_empty_value) {
                params.prefill_compression = Some(config.prefill_compression.clone());
                params.prefill_threshold = Some(config.prefill_threshold);
                params.prefill_keep_ratio = Some(config.prefill_keep_ratio);
                params.prefill_alpha = Some(config.prefill_alpha);
                params.prefill_min_keep = Some(config.prefill_min_keep);
                params.prefill_sink = Some(config.prefill_sink);
                params.prefill_recent = Some(config.prefill_recent);
                params.prefill_block = Some(config.prefill_block);
                params.prefill_drafter = Some(drafter);
                params.prefill_drafter_device = Some(config.prefill_drafter_device);
                params.prefill_profile = Some(config.prefill_profile);
                params.prefill_sparse_threshold = Some(config.prefill_sparse_threshold);
            }
        }
        params.mtp_mode = non_empty_value(&config.mtp_mode);
        params.mtp_k = Some(config.mtp_k);
        params.lmhead_twostage = Some(config.lmhead_twostage.clone());
        params.lora_adapter = non_empty_value(&config.lora_adapter);
        params.weight_patch = non_empty_value(&config.weight_patch);
        params.residency_mode = non_empty_value(&config.model_residency_mode);
        params.module_vram_budget_bytes =
            (config.scheduler_vram_budget_bytes > 0).then_some(config.scheduler_vram_budget_bytes);
        params
    }

    pub fn from_common_config_values(
        max_seq: u32,
        kv_cache: &str,
        flash_mode: &str,
        dflash_mode: &str,
        cask_sidecar: Option<&str>,
    ) -> Self {
        Self {
            max_seq,
            kv_cache: non_auto_value(kv_cache),
            flash_mode: non_auto_value(flash_mode),
            dflash_mode: non_auto_value(dflash_mode),
            cask_sidecar: cask_sidecar.and_then(non_empty_value),
            ..Default::default()
        }
    }
}

fn non_auto_value(value: &str) -> Option<String> {
    (value != "auto").then(|| value.to_string())
}

fn non_off_value(value: &str) -> Option<String> {
    (value != "off").then(|| value.to_string())
}

fn non_empty_value(value: &str) -> Option<String> {
    (!value.is_empty()).then(|| value.to_string())
}

/// Shared typed contract for the daemon's `loaded` response payload.
#[derive(Debug, Deserialize, Serialize)]
pub struct ModelLoadedResponse {
    pub worker_key_id: String,
    pub arch: Option<String>,
    #[serde(default)]
    pub cache_capable: Option<bool>,
    pub dim: Option<u32>,
    pub layers: Option<u32>,
    pub vocab: Option<u32>,
    pub model_worker: Option<serde_json::Value>,
    /// Whether this loaded model can take the fused batch-prefill path.
    ///
    /// The daemon answers with the batch executor's own probe, so the server
    /// routes on what the operation will actually accept instead of guessing
    /// from env vars. `None` from an older daemon means "unknown" and the
    /// server keeps its previous behaviour.
    #[serde(default)]
    pub batch_prefill_capable: Option<bool>,
    /// Whether the model's tokenizer has a `<think>` special token, i.e. whether
    /// a prompt can open a think block at all. `None` from an older daemon.
    #[serde(default)]
    pub thinks: Option<bool>,
    /// Whether a DFlash DRAFTER model is loaded — not merely whether a `DflashState`
    /// exists, which is also true of drafter-free n-gram speculation. The server needs
    /// it to choose between the speculative legacy path and the batch path by
    /// concurrency; `None` from an older daemon reads as "no drafter", which keeps the
    /// previous routing.
    #[serde(default)]
    pub has_draft_model: Option<bool>,
    #[serde(default)]
    pub response_id: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(name: &str) -> PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("{name}-{}-{stamp}", std::process::id()))
    }

    #[test]
    fn normalizes_tag_stems_for_fuzzy_lookup() {
        assert_eq!(normalize_tag_stem("qwen3.6:35b-a3b"), "qwen3.6-35b-a3b");
        assert_eq!(normalize_tag_stem("QWEN3.5:9B"), "qwen3.5-9b");
    }

    #[test]
    fn diffusion_features_cover_every_known_diffusion_id() {
        // Every diffusion arch id that the coverage gate enforces must resolve to
        // a concrete `[[diffusion]]` row (never the Unknown fallback), and its
        // ingest axis is `full` — the offline `Ingest` policy is the one
        // capability all three families already ship.
        for &(arch_id, label) in KNOWN_DIFFUSION_ARCH_IDS {
            let f = diffusion_features(arch_id);
            assert_ne!(
                f.ingest,
                FeatureSupport::Unknown,
                "{label}({arch_id}) should resolve to a concrete DiffusionFeatures row"
            );
            assert_eq!(
                f.ingest,
                FeatureSupport::Full,
                "{label}({arch_id}) declares the Ingest capability, so ingest is full"
            );
            assert!(
                f.family.ends_with("-mmdit"),
                "{label}({arch_id}) family tag {:?} should match denoiser_family()",
                f.family
            );
        }
        // An unknown id falls back to Unknown, mirroring `arch_features`.
        assert_eq!(diffusion_features(999).ingest, FeatureSupport::Unknown);
    }

    #[test]
    fn model_worker_key_id_normalizes_feature_flags_and_default_placement() {
        let base = ModelWorkerKey {
            artifact_path: "/models/qwen3.5-9b-mq4.hfq".to_string(),
            artifact_digest: Some("model-digest".to_string()),
            arch_id: "5".to_string(),
            quant_family: "mq4".to_string(),
            state_mode: "attention_kv+deltanet_recurrent".to_string(),
            max_seq_bucket: 8192,
            accelerator_kind: None,
            device_id: None,
            feature_flags: vec!["prefill_batch".to_string(), "qwen35".to_string()],
        };
        let shuffled = ModelWorkerKey {
            feature_flags: vec!["qwen35".to_string(), "prefill_batch".to_string()],
            accelerator_kind: Some("hip".to_string()),
            device_id: Some("0".to_string()),
            ..base.clone()
        };

        assert_eq!(
            normalize_feature_flags(&base.feature_flags),
            vec!["prefill_batch".to_string(), "qwen35".to_string()]
        );
        assert_eq!(model_worker_key_id(&base), model_worker_key_id(&shuffled));
        assert!(same_model_worker_key(&base, &shuffled));
    }

    #[test]
    fn accelerator_inventory_json_reports_empty_contract_state() {
        let json = accelerator_inventory_json(&AcceleratorInventory::not_probed());

        assert_eq!(json["source"], "not_probed");
        assert_eq!(json["device_count"], 0);
        assert_eq!(json["devices"], serde_json::json!([]));
    }

    #[test]
    fn accelerator_inventory_json_reports_hip_device_metadata() {
        let mut device = AcceleratorDeviceInfo::hip(
            "0",
            0,
            Some("gfx1201".to_string()),
            Some(24_000_000_000),
            Some(false),
            Some("HIP 6.4".to_string()),
        );
        device.selected = true;
        let inventory = AcceleratorInventory::from_devices("daemon", vec![device]);
        let json = accelerator_inventory_json(&inventory);

        assert_eq!(json["source"], "daemon");
        assert_eq!(json["device_count"], 1);
        assert_eq!(json["devices"][0]["kind"], "hip");
        assert_eq!(json["devices"][0]["device_id"], "0");
        assert_eq!(json["devices"][0]["ordinal"], 0);
        assert_eq!(json["devices"][0]["arch"], "gfx1201");
        assert_eq!(json["devices"][0]["total_memory_bytes"], 24_000_000_000u64);
        assert_eq!(json["devices"][0]["integrated"], false);
        assert_eq!(json["devices"][0]["device_class"], "discrete");
        assert_eq!(json["devices"][0]["runtime"], "HIP 6.4");
        assert_eq!(json["devices"][0]["available"], true);
        assert_eq!(json["devices"][0]["selected"], true);
    }

    #[test]
    fn chat_prompt_policy_keeps_each_family_default_until_told_otherwise() {
        use ChatPromptPolicy::{Jinja, PlainScaffold};
        // auto: qwen35 opts in to Jinja, everyone else opts out.
        assert_eq!(
            chat_prompt_policy(ARCH_ID_QWEN35_MOE, true, None),
            PlainScaffold
        );
        assert_eq!(chat_prompt_policy(ARCH_ID_LLAMA_MISTRAL, true, None), Jinja);
        assert_eq!(chat_prompt_policy(ARCH_ID_ZAYA, true, None), Jinja);
        // An explicit setting overrides the family default in both directions.
        assert_eq!(
            chat_prompt_policy(ARCH_ID_QWEN35_MOE, true, Some(true)),
            Jinja
        );
        assert_eq!(
            chat_prompt_policy(ARCH_ID_LLAMA_MISTRAL, true, Some(false)),
            PlainScaffold
        );
        // No template to render: scaffold regardless, so `Jinja` at a call site
        // proves `chat_template` is Some.
        assert_eq!(
            chat_prompt_policy(ARCH_ID_LLAMA_MISTRAL, false, Some(true)),
            PlainScaffold
        );
    }

    #[test]
    fn arch_id_classification_identifies_qwen35_variants() {
        assert_eq!(
            model_arch_family(ARCH_ID_QWEN35_DENSE),
            ModelArchFamily::Qwen35Dense
        );
        assert_eq!(
            model_arch_family(ARCH_ID_QWEN35_MOE),
            ModelArchFamily::Qwen35Moe
        );
        assert!(is_qwen35_dense_arch_id(ARCH_ID_QWEN35_DENSE));
        assert!(is_qwen35_moe_arch_id(ARCH_ID_QWEN35_MOE));
        assert!(is_qwen35_family_arch_id(ARCH_ID_QWEN35_DENSE));
        assert!(is_qwen35_family_arch_id(ARCH_ID_QWEN35_MOE));
        assert!(!is_qwen35_family_arch_id(ARCH_ID_QWEN2));
        assert_eq!(
            model_arch_family(ARCH_ID_GEMMA3_TEXT),
            ModelArchFamily::Gemma3Text
        );
        assert_eq!(
            model_arch_family(ARCH_ID_GEMMA3_VL),
            ModelArchFamily::Gemma3Vl
        );
        assert_eq!(
            model_arch_family(ARCH_ID_NEMOTRON_H),
            ModelArchFamily::NemotronH
        );
        assert_eq!(model_arch_family(ARCH_ID_MAMBA2), ModelArchFamily::Mamba2);
        assert_eq!(model_arch_family(ARCH_ID_GEMMA4), ModelArchFamily::Gemma4);
        assert_eq!(
            model_arch_family(ARCH_ID_COHERE2_MOE),
            ModelArchFamily::Cohere2Moe
        );
        for &(arch_id, label) in KNOWN_RUNTIME_ARCH_IDS {
            assert_ne!(
                model_arch_family(arch_id),
                ModelArchFamily::Unknown,
                "{label}({arch_id}) should classify to a concrete ModelArchFamily"
            );
        }
        assert_eq!(model_arch_family(999), ModelArchFamily::Unknown);
    }

    #[test]
    fn model_arch_family_from_str_resolves_numeric_arch_ids() {
        // Production form: the numeric arch_id stringified from the HFQ header.
        assert_eq!(
            model_arch_family_from_str("5"),
            ModelArchFamily::Qwen35Dense
        );
        assert_eq!(model_arch_family_from_str("6"), ModelArchFamily::Qwen35Moe);
        assert_eq!(model_arch_family_from_str("10"), ModelArchFamily::MiniMaxM2);
        assert_eq!(model_arch_family_from_str("11"), ModelArchFamily::Lfm2Moe);
        assert_eq!(model_arch_family_from_str("14"), ModelArchFamily::NemotronH);
        assert_eq!(
            model_arch_family_from_str(" 6 "),
            ModelArchFamily::Qwen35Moe
        );
        // Every canonical numeric arch_id round-trips through the string form.
        for &(arch_id, label) in KNOWN_RUNTIME_ARCH_IDS {
            assert_eq!(
                model_arch_family_from_str(&arch_id.to_string()),
                model_arch_family(arch_id),
                "{label}({arch_id}) string form must match the numeric table"
            );
        }
        // Non-numeric legacy names are not resolved here (callers fall back).
        assert_eq!(
            model_arch_family_from_str("nemotron3"),
            ModelArchFamily::Unknown
        );
        assert_eq!(model_arch_family_from_str(""), ModelArchFamily::Unknown);
    }

    #[test]
    fn role_sidecars_are_not_primary_models() {
        assert!(is_role_sidecar_name("qwen3.5-9b-mq4.mtp.hfq"));
        assert!(is_role_sidecar_name("qwen3.5-9b-mq4.triattn.hfq"));
        assert!(is_role_sidecar_name("Qwen3.5-397B-A17B.dflash.hfq"));
        assert!(!is_role_sidecar_name("qwen3.5-9b-mq4.hfq"));
        assert!(is_role_sidecar_name("Qwen3.8-Flash-Next-180B--mtp.oq8.hfq"));
        assert!(is_role_sidecar_name("Qwen3.8-27B--dflash2.oq4+.hfq"));
        assert!(is_role_sidecar_name("Qwen3.5-9B--dflash.bf16.hfq"));
        assert!(!is_role_sidecar_name(
            "Qwen3.5-122B-A10B--+mtp.+vl.mq2l.hfq"
        ));
        assert!(!is_role_sidecar_name("Qwen3.8-Flash-Next-180B--oq4.hfq"));
        assert!(!is_role_sidecar_name(
            "Qwen3.8-Flash-Next-180B-probe-gateup8--oq6.7.hfq"
        ));
        assert!(!draft_matches_model(
            "Qwen3.5-397B-A17B.dflash.hfq",
            "Qwen3.5-397B-A17B.oq4++.hfq"
        ));
        assert!(draft_matches_model(
            "Qwen3.5-397B-A17B.dflash.oq4+.hfq",
            "Qwen3.5-397B-A17B.oq4++.hfq"
        ));
        assert!(triattn_matches_model(
            "Qwen3.5-397B-A17B.triattn.hfq",
            "Qwen3.5-397B-A17B.oq4++.hfq"
        ));
    }

    #[test]
    fn canonical_model_artifact_name_breaks_down_identity_features_quant_and_arch() {
        let parsed =
            parse_canonical_model_artifact_name("Qwen3.5-122B-A10B-it.mtp.vl.mq2l.gfx1201.hfq")
                .unwrap();

        assert_eq!(parsed.id, "Qwen3.5-122B-A10B-it.mtp.vl.mq2l.gfx1201");
        assert_eq!(parsed.model, "Qwen3.5");
        assert_eq!(parsed.size.as_deref(), Some("122B-A10B"));
        assert_eq!(parsed.tags, vec!["it"]);
        assert_eq!(parsed.features, vec!["mtp", "vl"]);
        assert_eq!(parsed.quant, "mq2l");
        assert_eq!(parsed.arch.as_deref(), Some("gfx1201"));

        let gemma = parse_canonical_model_artifact_name(
            "Gemma-4-8B-E4B-it-heretic-QAT.dflash.triattn.oq4++.gfx1151.hfq",
        )
        .unwrap();
        assert_eq!(gemma.model, "Gemma-4");
        assert_eq!(gemma.size.as_deref(), Some("8B-E4B"));
        assert_eq!(gemma.tags, vec!["it", "heretic", "QAT"]);
        assert_eq!(gemma.features, vec!["dflash", "triattn"]);
        assert_eq!(gemma.quant, "oq4++");
        assert_eq!(gemma.arch.as_deref(), Some("gfx1151"));

        let mixed = parse_canonical_model_artifact_name("Gemma-4-8B.oq4.25++.hfq").unwrap();
        assert_eq!(mixed.model, "Gemma-4");
        assert_eq!(mixed.size.as_deref(), Some("8B"));
        assert_eq!(mixed.quant, "oq4.25++");

        let qwen = parse_canonical_model_artifact_name("Qwen3.5-9B.mq4.hfq").unwrap();
        assert_eq!(qwen.model, "Qwen3.5");
        assert_eq!(qwen.size.as_deref(), Some("9B"));
        assert_eq!(qwen.quant, "mq4");

        let qwen_embedding =
            parse_canonical_model_artifact_name("Qwen3-Embedding-0.6B.npu.oq8+.gfx1151.hfq")
                .unwrap();
        assert_eq!(qwen_embedding.model, "Qwen3-Embedding");
        assert_eq!(qwen_embedding.size.as_deref(), Some("0.6B"));
        assert_eq!(qwen_embedding.features, vec!["npu"]);
        assert_eq!(qwen_embedding.quant, "oq8+");
        assert_eq!(qwen_embedding.arch.as_deref(), Some("gfx1151"));
    }

    #[test]
    fn canonical_model_artifact_name_parses_double_hyphen_boundary() {
        // New `--` convention parses to the same fields as the legacy dotted form.
        let parsed =
            parse_canonical_model_artifact_name("Qwen3.5-122B-A10B-it--mtp.vl.mq2l.gfx1201.hfq")
                .unwrap();
        assert_eq!(parsed.model, "Qwen3.5");
        assert_eq!(parsed.size.as_deref(), Some("122B-A10B"));
        assert_eq!(parsed.tags, vec!["it"]);
        assert_eq!(parsed.features, vec!["mtp", "vl"]);
        assert_eq!(parsed.quant, "mq2l");
        assert_eq!(parsed.arch.as_deref(), Some("gfx1201"));

        let gemma = parse_canonical_model_artifact_name(
            "Gemma-4-8B-E4B-it-heretic-QAT--dflash.triattn.oq4++.gfx1151.hfq",
        )
        .unwrap();
        assert_eq!(gemma.features, vec!["dflash", "triattn"]);
        assert_eq!(gemma.quant, "oq4++");
        assert_eq!(gemma.arch.as_deref(), Some("gfx1151"));

        let mixed = parse_canonical_model_artifact_name("Gemma-4-8B--oq4.25++.hfq").unwrap();
        assert_eq!(mixed.quant, "oq4.25++");
        assert!(mixed.features.is_empty());

        let mini = parse_canonical_model_artifact_name("MiniCPM5-1B--mq4.hfq").unwrap();
        assert_eq!(mini.model, "MiniCPM5");
        assert_eq!(mini.size.as_deref(), Some("1B"));
        assert_eq!(mini.quant, "mq4");
        assert!(mini.features.is_empty());
        assert!(mini.arch.is_none());

        // Sidecar identity strips the machine section at the `--` boundary.
        assert_eq!(
            model_sidecar_identity("MiniCPM5-1B--mq4.hfq").as_deref(),
            Some("MiniCPM5-1B")
        );
        // A `--` with no valid quant is not a canonical model artifact.
        assert!(parse_canonical_model_artifact_name("MiniCPM5-1B--nonsense.hfq").is_none());
    }

    #[test]
    fn canonical_model_artifact_name_rejects_old_quant_and_role_sidecar_names() {
        assert!(parse_canonical_model_artifact_name("qwen35-9b-hf4.hfq").is_none());
        assert!(parse_canonical_model_artifact_name("qwen3.5-9B-mq4.hfq").is_none());
        assert!(parse_canonical_model_artifact_name("qwen3.5-9B-op4.hfq").is_none());
        assert!(parse_canonical_model_artifact_name("qwen3.5-9B-q8f16.hfq").is_none());
        assert!(parse_canonical_model_artifact_name("qwen3.5-9B.mq4.mtp.hfq").is_none());
        assert!(parse_canonical_model_artifact_name("qwen3.5-9B.mtp-vl.mq4.hfq").is_none());
        assert!(
            parse_canonical_model_artifact_name("Gemma-4-8B.dflash-triattn.oq4++.hfq").is_none()
        );
    }

    #[test]
    fn quant_rank_prefers_mq4_before_other_variants() {
        let mut names = [
            PathBuf::from("qwen3.5-9b-q8.hfq"),
            PathBuf::from("qwen3.5-9b-mq6.hfq"),
            PathBuf::from("qwen3.5-9b-mq4.hfq"),
            PathBuf::from("qwen3.5-9b-oq4++.hfq"),
        ];
        names.sort_by_key(|path| quant_preference_rank(path));
        assert_eq!(names[0], PathBuf::from("qwen3.5-9b-oq4++.hfq"));
        assert_eq!(names[1], PathBuf::from("qwen3.5-9b-mq4.hfq"));
    }

    #[test]
    fn display_name_strips_hfq_and_tmp_suffixes() {
        assert_eq!(
            model_display_name(Path::new("qwen3.5-9b-mq4.hfq")),
            "qwen3.5-9b-mq4"
        );
        assert_eq!(
            model_display_name(Path::new("qwen3.5-9b-mq4.hfq.tmp")),
            "qwen3.5-9b-mq4.hfq"
        );
    }

    #[test]
    fn detect_sidecars_finds_calib_by_origin_weight_hash() {
        let root = temp_dir("hipfire-model-calib-origin-hash");
        fs::create_dir_all(&root).unwrap();
        let model = root.join("Qwen3.5-9B.mq4.hfq");
        let calib = root.join("Qwen3.5-9B.bf16.calib.hfq");
        write_minimal_hfq(
            &model,
            &json!({
                "origin": {
                    "weights": {
                        "sha256": "AbC123"
                    }
                }
            }),
        );
        write_minimal_hfq(
            &calib,
            &json!({
                "artifact_kind": "calibration",
                "source_model_sha256": "abc123"
            }),
        );

        assert!(detect_sidecars(&model).hessian);

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn detect_sidecars_ignores_mismatched_calib_origin_hash() {
        let root = temp_dir("hipfire-model-calib-origin-hash-mismatch");
        fs::create_dir_all(&root).unwrap();
        let model = root.join("Qwen3.5-9B.mq4.hfq");
        let calib = root.join("Qwen3.5-9B.bf16.calib.hfq");
        write_minimal_hfq(
            &model,
            &json!({
                "origin_weights_sha256": "abc123"
            }),
        );
        write_minimal_hfq(
            &calib,
            &json!({
                "artifact_kind": "calibration",
                "source_model_sha256": "def456"
            }),
        );

        assert!(!detect_sidecars(&model).hessian);

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn openai_model_list_json_matches_server_shape() {
        let models = [
            PathBuf::from("/models/qwen3.5-9b-mq4.hfq"),
            PathBuf::from("/models/qwen3.5-9b-q8.hfq"),
        ];

        assert_eq!(
            openai_model_list_json(models.iter()),
            serde_json::json!({
                "object": "list",
                "data": [
                    { "id": "qwen3.5-9b-mq4", "object": "model" },
                    { "id": "qwen3.5-9b-q8", "object": "model" }
                ]
            })
        );
    }

    #[test]
    fn llm_registry_scans_models_sidecars_drafts_and_templates() {
        let root = temp_dir("hipfire-model-registry");
        let models = root.join("models");
        let triattn = root.join("triattn");
        let drafts = root.join("drafts");
        let templates = root.join("templates");
        fs::create_dir_all(&models).unwrap();
        fs::create_dir_all(&triattn).unwrap();
        fs::create_dir_all(&drafts).unwrap();
        fs::create_dir_all(&templates).unwrap();
        let metadata = json!({
            "architecture": "deepseek4_flash",
            "quant_format": "mq4",
            "config": {
                "_name_or_path": "deepseek-ai/Deepseek-v4-Flash",
                "model_type": "deepseek_v4",
            },
            "parameter_counts": {
                "schema": "hipfire.parameter_counts.v1",
                "total_params": 671_000_000_000u64,
                "active_params": 37_000_000_000u64,
                "effective_params": 37_000_000_000u64,
                "quantized_params": 620_000_000_000u64,
            },
            "features": ["mtp-vl"],
            "tags": ["flash"],
        });
        write_minimal_hfq(&models.join("Deepseek-v4-Flash.hfq"), &metadata);
        fs::write(models.join("qwen35-9b-hf4.hfq"), "old model").unwrap();
        fs::write(models.join("Deepseek-v4-Flash.mtp.hfq"), "mtp").unwrap();
        fs::write(models.join("Deepseek-v4-Flash.hfq.triattn.hfq"), "old tri").unwrap();
        fs::write(triattn.join("Deepseek-v4-Flash.triattn.hfq"), "tri").unwrap();
        fs::write(drafts.join("Deepseek-v4-Flash.dflash.oq4+.hfq"), "draft").unwrap();
        fs::write(drafts.join("Deepseek-v4-Flash.draft.hfq"), "old draft").unwrap();
        fs::write(templates.join("Deepseek-v4-Flash.jinja"), "template").unwrap();
        fs::write(templates.join("Deepseek-v4-Flash.hfq.j2"), "old template").unwrap();

        let registry = build_llm_registry_in(&models, &triattn, &drafts, &templates);

        assert_eq!(registry.model_count(), 1);
        assert_eq!(registry.sidecar_count(), 3);
        let model = &registry.models[0];
        assert_eq!(model.id, "Deepseek-v4-Flash");
        assert_eq!(model.model, "Deepseek-v4-Flash");
        assert_eq!(model.size.as_deref(), Some("671B-E37B"));
        assert_eq!(
            model
                .parameter_counts
                .as_ref()
                .and_then(|counts| counts.effective_params),
            Some(37_000_000_000)
        );
        assert_eq!(model.tags, vec!["flash"]);
        assert_eq!(model.features, vec!["mtp-vl"]);
        assert_eq!(model.quant, "mq4");
        assert_eq!(model.hfq_arch_id, Some(1));
        assert_eq!(model.triattn[0].file, "Deepseek-v4-Flash.triattn.hfq");
        assert_eq!(model.drafts[0].file, "Deepseek-v4-Flash.dflash.oq4+.hfq");
        assert_eq!(model.chat_templates[0].file, "Deepseek-v4-Flash.jinja");

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn llm_registry_reads_identity_from_hfq_metadata_not_filename() {
        let root = temp_dir("hipfire-model-registry-metadata");
        let models = root.join("models");
        let triattn = root.join("triattn");
        let drafts = root.join("drafts");
        let templates = root.join("templates");
        fs::create_dir_all(&models).unwrap();
        fs::create_dir_all(&triattn).unwrap();
        fs::create_dir_all(&drafts).unwrap();
        fs::create_dir_all(&templates).unwrap();
        let metadata = json!({
            "model_name": "Deepseek-v4-Flash",
            "quant_format": "oq4++",
            "artifact_arch": "gfx1201",
            "parameter_counts": {
                "schema": "hipfire.parameter_counts.v1",
                "total_params": 671_000_000_000u64,
                "active_params": 37_000_000_000u64,
                "effective_params": 37_000_000_000u64,
            },
            "features": ["dflash", "triattn"],
            "tags": ["flash"],
        });
        write_minimal_hfq(&models.join("misleading-qwen3.5-9B.mq4.hfq"), &metadata);

        let registry = build_llm_registry_in(&models, &triattn, &drafts, &templates);

        assert_eq!(registry.model_count(), 1);
        let model = &registry.models[0];
        assert_eq!(model.id, "misleading-qwen3.5-9B.mq4");
        assert_eq!(model.model, "Deepseek-v4-Flash");
        assert_eq!(model.size.as_deref(), Some("671B-E37B"));
        assert_eq!(model.quant, "oq4++");
        assert_eq!(model.arch.as_deref(), Some("gfx1201"));
        assert_eq!(model.tags, vec!["flash"]);
        assert_eq!(model.features, vec!["dflash", "triattn"]);

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn llm_registry_marks_missing_quant_metadata_unknown() {
        let root = temp_dir("hipfire-model-registry-index");
        let models = root.join("models");
        let triattn = root.join("triattn");
        let drafts = root.join("drafts");
        let templates = root.join("templates");
        fs::create_dir_all(&models).unwrap();
        fs::create_dir_all(&triattn).unwrap();
        fs::create_dir_all(&drafts).unwrap();
        fs::create_dir_all(&templates).unwrap();
        let metadata = json!({
            "architecture": "deepseek4_flash",
            "config": {
                "num_experts": 16,
                "num_experts_per_tok": 1,
            },
        });
        let model_path = models.join("DeepSeek-V4-671M-E71M.mq4.hfq");
        write_index_hfq(
            &model_path,
            &metadata,
            &[
                (
                    "model.layers.0.mlp.experts.0.gate_proj.weight",
                    13,
                    &[640_000_000, 1],
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    16,
                    &[31_000_000, 1],
                ),
            ],
        );
        read_hfq_inventory(&model_path).expect("fixture inventory must be readable");

        let registry = build_llm_registry_in(&models, &triattn, &drafts, &templates);

        assert_eq!(registry.model_count(), 1);
        let model = &registry.models[0];
        assert_eq!(model.id, "DeepSeek-V4-671M-E71M.mq4");
        assert_eq!(model.model, "DeepSeek-V4-671M-E71M.mq4");
        assert_eq!(model.size.as_deref(), Some("671M-E71M"));
        assert_eq!(model.quant, "unknown");
        assert_eq!(
            model
                .parameter_counts
                .as_ref()
                .and_then(|counts| counts.total_params),
            Some(671_000_000)
        );
        assert_eq!(
            model
                .parameter_counts
                .as_ref()
                .and_then(|counts| counts.effective_params),
            Some(71_000_000)
        );

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn model_artifact_stem_sanitizes_paths_and_tags() {
        assert_eq!(
            model_artifact_stem("/tmp/qwen3.5-9b-awq-mq4.hfq"),
            "qwen3.5-9b-awq-mq4"
        );
        assert_eq!(model_artifact_stem("qwen3.5:9b"), "qwen3");
        assert_eq!(model_artifact_stem("***"), "");
    }

    #[test]
    fn detects_file_formats_by_extension() {
        assert_eq!(
            detect_model_artifact_format(Path::new("model.hfq")),
            ModelArtifactFormat::Hfq
        );
        assert_eq!(
            detect_model_artifact_format(Path::new("model.bin")),
            ModelArtifactFormat::Unknown
        );
    }

    #[test]
    fn open_model_source_policy_routes_files_to_hfq_loader() {
        let path = Path::new("model.hfq");
        let opened = open_model_source_with(
            path,
            |path| Ok::<_, String>(format!("hfq:{}", path.display())),
            |_| Err::<String, _>("unexpected safetensors loader".to_string()),
        )
        .unwrap();
        assert_eq!(opened, "hfq:model.hfq");
    }

    #[test]
    fn open_model_source_policy_routes_config_dirs_to_safetensors_loader() {
        let root = temp_dir("hipfire-model-open-policy");
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("config.json"), "{}").unwrap();

        let opened = open_model_source_with(
            &root,
            |_| Err::<String, _>("unexpected hfq loader".to_string()),
            |path| Ok::<_, String>(format!("safetensors:{}", path.display())),
        )
        .unwrap();

        assert!(opened.starts_with("safetensors:"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn open_model_source_policy_rejects_non_model_dirs() {
        let root = temp_dir("hipfire-model-open-policy-no-config");
        fs::create_dir_all(&root).unwrap();

        let err = open_model_source_with(
            &root,
            |_| Ok::<_, String>("unexpected hfq loader".to_string()),
            |_| Ok::<_, String>("unexpected safetensors loader".to_string()),
        )
        .unwrap_err();

        assert!(err.ends_with("directory has no config.json"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn open_model_source_policy_preserves_loader_error_shape() {
        let file_err = open_model_source_with(
            Path::new("bad.hfq"),
            |_| Err::<String, _>("hfq failed".to_string()),
            |_| Ok::<_, String>("unexpected safetensors loader".to_string()),
        )
        .unwrap_err();
        assert_eq!(file_err, "hfq failed");

        let root = temp_dir("hipfire-model-open-policy-loader-error");
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("config.json"), "{}").unwrap();
        let dir_err = open_model_source_with(
            &root,
            |_| Ok::<_, String>("unexpected hfq loader".to_string()),
            |_| Err::<String, _>("safetensors failed".to_string()),
        )
        .unwrap_err();
        assert_eq!(dir_err, "safetensors open failed: safetensors failed");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn tokenizer_signature_is_stable_for_vocab_specials_and_sentinel_ids() {
        let vocab = vec!["a".to_string(), "b".to_string(), "<eos>".to_string()];
        let specials = vec![("<eos>".to_string(), 2)];

        assert_eq!(
            tokenizer_signature(&vocab, &specials, 0, 2, None),
            tokenizer_signature(&vocab, &specials, 0, 2, None)
        );
        assert_ne!(
            tokenizer_signature(&vocab, &specials, 0, 2, None),
            tokenizer_signature(&vocab, &specials, 0, 2, Some(3))
        );
    }

    #[test]
    fn tokenizer_signature_preserves_vocab_and_special_token_order() {
        let vocab = vec!["a".to_string(), "b".to_string()];
        let reversed_vocab = vec!["b".to_string(), "a".to_string()];
        let specials = vec![("<a>".to_string(), 10), ("<aa>".to_string(), 11)];
        let reversed_specials = vec![("<aa>".to_string(), 11), ("<a>".to_string(), 10)];

        assert_ne!(
            tokenizer_signature(&vocab, &specials, 0, 1, None),
            tokenizer_signature(&reversed_vocab, &specials, 0, 1, None)
        );
        assert_ne!(
            tokenizer_signature(&vocab, &specials, 0, 1, None),
            tokenizer_signature(&vocab, &reversed_specials, 0, 1, None)
        );
    }

    #[test]
    fn model_worker_id_follows_runtime_shape() {
        assert_eq!(
            ModelWorkerId::from_runtime_parts(6, 1, Some("q8")).value,
            "worker:arch6:pp1:q8"
        );
        assert_eq!(
            ModelWorkerId::from_runtime_parts(5, 2, None).value,
            "worker:arch5:pp2:unknown"
        );
    }

    #[test]
    fn parse_model_worker_id_preserves_daemon_alias_priority() {
        let worker_id = parse_model_worker_id(
            &json!({
                "worker_id": "worker-a",
                "worker_key_id": "worker-b"
            }),
            "__default__",
        );
        assert_eq!(worker_id.value, "worker-a");

        let worker_key_id = parse_model_worker_id(
            &json!({
                "worker_key_id": "worker-b"
            }),
            "__default__",
        );
        assert_eq!(worker_key_id.value, "worker-b");
    }

    #[test]
    fn parse_model_worker_id_falls_back_to_default_worker() {
        let missing = parse_model_worker_id(&json!({}), "__default__");
        assert_eq!(missing.value, "__default__");

        let empty = parse_model_worker_id(
            &json!({
                "worker_id": "",
                "worker_key_id": ""
            }),
            "__default__",
        );
        assert_eq!(empty.value, "__default__");
    }

    #[test]
    fn worker_or_model_identity_requires_non_empty_worker_key_or_model() {
        assert!(has_worker_or_model_identity(&json!({
            "worker_key_id": "worker-a"
        })));
        assert!(has_worker_or_model_identity(&json!({
            "model": "qwen3.5-9b-mq4"
        })));
        assert!(!has_worker_or_model_identity(&json!({
            "worker_key_id": "",
            "model": ""
        })));
        assert!(!has_worker_or_model_identity(&json!({
            "worker_id": "legacy-worker"
        })));
    }

    #[test]
    fn hfq_tokenizer_metadata_prefers_hf_tokenizer_json() {
        let metadata = json!({
            "tokenizer": "{\"model\":{\"vocab\":{},\"merges\":[]}}",
            "gguf_meta": {
                "tokenizer.ggml.tokens": ["<s>", "</s>"]
            }
        });

        let extracted = hfq_tokenizer_metadata(&metadata.to_string()).unwrap();
        assert_eq!(
            extracted,
            Some(HfqTokenizerMetadata::HfJson(
                "{\"model\":{\"vocab\":{},\"merges\":[]}}".to_string()
            ))
        );
    }

    #[test]
    fn hfq_tokenizer_metadata_falls_back_to_gguf_metadata() {
        let gguf_meta = json!({
            "tokenizer.ggml.tokens": ["<s>", "</s>"],
            "tokenizer.ggml.model": "llama"
        });
        let metadata = json!({ "gguf_meta": gguf_meta.clone() });

        let extracted = hfq_tokenizer_metadata(&metadata.to_string()).unwrap();
        assert_eq!(extracted, Some(HfqTokenizerMetadata::GgufMeta(gguf_meta)));
    }

    #[test]
    fn hfq_tokenizer_metadata_reports_missing_payload() {
        let metadata = json!({ "architecture": "qwen3" });

        assert_eq!(hfq_tokenizer_metadata(&metadata.to_string()).unwrap(), None);
    }

    #[test]
    fn hfq_chat_template_reads_tokenizer_config_template() {
        let metadata = json!({
            "tokenizer_config": {
                "chat_template": "{% for message in messages %}{{ message.content }}{% endfor %}"
            }
        });

        assert_eq!(
            hfq_chat_template(&metadata.to_string()).as_deref(),
            Some("{% for message in messages %}{{ message.content }}{% endfor %}")
        );
        assert_eq!(hfq_chat_template("{\"tokenizer_config\":{}}"), None);
    }

    #[test]
    fn read_optional_tokenizer_json_treats_missing_sidecar_as_absent() {
        let root = temp_dir("hipfire-model-tokenizer-json-missing");
        fs::create_dir_all(&root).unwrap();
        let path = root.join("tokenizer.json");

        assert_eq!(read_optional_tokenizer_json(&path), None);

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn read_optional_tokenizer_json_returns_existing_sidecar_content() {
        let root = temp_dir("hipfire-model-tokenizer-json-existing");
        fs::create_dir_all(&root).unwrap();
        let path = root.join("tokenizer.json");
        fs::write(&path, "{\"model\":{\"vocab\":{}}}").unwrap();

        assert_eq!(
            read_optional_tokenizer_json(&path).as_deref(),
            Some("{\"model\":{\"vocab\":{}}}")
        );

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn model_load_request_serializes_common_daemon_wire_shape() {
        let req = ModelLoadRequest {
            model: "model.hfq".to_string(),
            params: ModelLoadParams {
                max_seq: 4096,
                physical_cap: Some(2048),
                kv_cache: Some("asym3".to_string()),
                flash_mode: None,
                dflash_mode: Some("off".to_string()),
                draft: Some("draft.hfq".to_string()),
                cask_sidecar: Some("model.triattn.hfq".to_string()),
                mtp_mode: Some("auto".to_string()),
                mtp_k: Some(3),
                ..Default::default()
            },
            worker_key_id: Some("worker-a".to_string()),
            request_id: Some("load-1".to_string()),
        };

        let value = serde_json::to_value(req).unwrap();
        assert_eq!(value["model"], "model.hfq");
        assert_eq!(value["params"]["max_seq"], 4096);
        assert_eq!(value["params"]["physical_cap"], 2048);
        assert_eq!(value["params"]["kv_cache"], "asym3");
        assert_eq!(value["params"]["dflash_mode"], "off");
        assert_eq!(value["params"]["draft"], "draft.hfq");
        assert_eq!(value["params"]["cask_sidecar"], "model.triattn.hfq");
        assert_eq!(value["params"]["mtp_mode"], "auto");
        assert_eq!(value["params"]["mtp_k"], 3);
        assert!(value["params"].get("flash_mode").is_none());
        assert_eq!(value["worker_key_id"], "worker-a");
        assert_eq!(value["request_id"], "load-1");
    }

    #[test]
    fn model_load_params_from_common_config_preserves_explicit_dflash_off() {
        let params = ModelLoadParams::from_common_config_values(
            8192,
            "auto",
            "auto",
            "off",
            Some("/models/qwen3.5-27b.triattn.hfq"),
        );

        assert_eq!(params.max_seq, 8192);
        assert_eq!(params.kv_cache, None);
        assert_eq!(params.flash_mode, None);
        assert_eq!(params.dflash_mode.as_deref(), Some("off"));
        assert_eq!(
            params.cask_sidecar.as_deref(),
            Some("/models/qwen3.5-27b.triattn.hfq")
        );
    }

    #[test]
    fn model_load_params_from_hipfire_config_preserves_load_policy() {
        let config = hipfire_config::HipfireConfig {
            max_seq: 8192,
            kv_cache: "asym3".to_string(),
            kv_adaptive: "balanced".to_string(),
            flash_mode: "auto".to_string(),
            dflash_draft: "off".to_string(),
            spec_adaptive_block: false,
            spec_block: 0,
            mtp_mode: "auto".to_string(),
            mtp_k: 3,
            cask_sidecar: Some("/models/qwen3.5-27b.triattn.hfq".to_string()),
            cask: true,
            cask_budget: 1024,
            cask_beta: 256,
            cask_core_frac: 0.25,
            cask_fold_m: 4,
            mmq_screen: "off".to_string(),
            prefill_compression: "auto".to_string(),
            prefill_drafter: Some("/models/drafter.hfq".to_string()),
            prefill_drafter_device: 1,
            prefill_profile: true,
            ..Default::default()
        };

        let params = ModelLoadParams::from_hipfire_config(&config);

        assert_eq!(params.max_seq, 8192);
        assert_eq!(params.kv_cache.as_deref(), Some("asym3"));
        assert_eq!(params.kv_adaptive.as_deref(), Some("balanced"));
        assert_eq!(params.flash_mode, None);
        assert_eq!(params.dflash_mode.as_deref(), Some("off"));
        assert_eq!(params.spec_adaptive_block, Some(false));
        assert_eq!(params.spec_block, Some(0));
        assert_eq!(params.mtp_mode.as_deref(), Some("auto"));
        assert_eq!(params.mtp_k, Some(3));
        assert_eq!(
            params.cask_sidecar.as_deref(),
            Some("/models/qwen3.5-27b.triattn.hfq")
        );
        assert_eq!(params.cask, Some(true));
        assert_eq!(params.cask_budget, Some(1024));
        assert_eq!(params.cask_beta, Some(256));
        assert_eq!(params.cask_core_frac, Some(0.25));
        assert_eq!(params.cask_fold_m, Some(4));
        assert_eq!(params.mmq_screen, Some(false));
        assert_eq!(params.prefill_compression.as_deref(), Some("auto"));
        assert_eq!(
            params.prefill_drafter.as_deref(),
            Some("/models/drafter.hfq")
        );
        assert_eq!(params.prefill_drafter_device, Some(1));
        assert_eq!(params.prefill_profile, Some(true));
    }

    #[test]
    fn model_load_params_from_common_config_omits_auto_and_empty_sidecar() {
        let params =
            ModelLoadParams::from_common_config_values(4096, "asym3", "auto", "auto", Some(""));

        assert_eq!(params.max_seq, 4096);
        assert_eq!(params.kv_cache.as_deref(), Some("asym3"));
        assert_eq!(params.flash_mode, None);
        assert_eq!(params.dflash_mode, None);
        assert_eq!(params.cask_sidecar, None);
    }

    #[test]
    fn local_model_discovery_uses_direct_alias_and_fuzzy_lookup() {
        let root = temp_dir("hipfire-model-discovery");
        let models = root.join("models");
        let nested = models.join("nested");
        fs::create_dir_all(&nested).unwrap();
        let direct = root.join("direct.hfq");
        let alias_target = root.join("alias-target.hfq");
        let mq6 = models.join("qwen3.5-9b-mq6.hfq");
        let mq4 = nested.join("qwen3.5-9b-mq4.hfq");
        let lfm_mq6 = models.join("lfm2.5-350m-mq6.hfq");
        let lfm_oq4pp = models.join("lfm2.5-350m.oq4++.hfq");
        let lfm_mq4pp = models.join("lfm2.5-350m-mq4++.hfq");
        let sidecar = models.join("qwen3.5-9b-mq4.mtp.hfq");
        fs::write(&direct, "").unwrap();
        fs::write(&alias_target, "").unwrap();
        fs::write(&mq6, "").unwrap();
        fs::write(&mq4, "").unwrap();
        fs::write(&lfm_mq6, "").unwrap();
        fs::write(&lfm_oq4pp, "").unwrap();
        fs::write(&lfm_mq4pp, "").unwrap();
        fs::write(&sidecar, "").unwrap();
        let aliases = root.join("models.json");
        fs::write(
            &aliases,
            serde_json::to_string(&json!({"alias": alias_target.display().to_string()})).unwrap(),
        )
        .unwrap();

        assert_eq!(
            find_model_in(direct.to_str().unwrap(), &models, Some(&aliases)),
            Some(direct.clone())
        );
        assert_eq!(
            find_model_in("alias", &models, Some(&aliases)),
            Some(alias_target.clone())
        );
        // models.json schema 2 keeps aliases in their own section.
        let sectioned = root.join("models-v2.json");
        fs::write(
            &sectioned,
            serde_json::to_string(
                &json!({"schema_version": 2, "aliases": {"alias": alias_target.display().to_string()}}),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            find_model_in("alias", &models, Some(&sectioned)),
            Some(alias_target)
        );
        assert_eq!(
            find_model_in("qwen3.5:9b", &models, Some(&aliases)),
            Some(mq4)
        );
        assert_eq!(
            find_model_in("lfm2.5-350m.oq4++.hfq", &models, Some(&aliases)),
            Some(lfm_oq4pp.clone())
        );
        assert_eq!(
            find_model_in("lfm2.5-350m.oq4++", &models, Some(&aliases)),
            Some(lfm_oq4pp.clone())
        );
        assert_eq!(
            find_model_in("lfm2.5:350m.oq4++", &models, Some(&aliases)),
            Some(lfm_oq4pp.clone())
        );
        assert_eq!(
            find_model_in("lfm2.5-350m-mq4++", &models, Some(&aliases)),
            Some(lfm_mq4pp.clone())
        );
        assert_eq!(
            find_model_in("lfm2.5-350m", &models, Some(&aliases)),
            Some(lfm_oq4pp.clone())
        );

        let listed = list_local_models_in(&models);
        assert_eq!(listed, vec![lfm_mq4pp, lfm_mq6, lfm_oq4pp, mq6]);
        assert!(!listed.contains(&sidecar));

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn network_model_resolution_is_confined_to_roots() {
        let root = temp_dir("hipfire-model-roots");
        let models = root.join("models");
        let network = root.join("srv-hipfire");
        fs::create_dir_all(&models).unwrap();
        fs::create_dir_all(&network).unwrap();
        // A secret the network caller must never reach.
        let secret = root.join("secret.hfq");
        fs::write(&secret, "").unwrap();
        let local = models.join("qwen3.5-9b-mq4.hfq");
        let remote = network.join("gemma-4-8b.oq4.hfq");
        fs::write(&local, "").unwrap();
        fs::write(&remote, "").unwrap();

        let roots = vec![models.clone(), network.clone()];

        // Bare names resolve within each allowed root.
        assert_eq!(
            find_model_in_roots("qwen3.5-9b-mq4.hfq", &roots, None),
            Some(local.clone())
        );
        assert_eq!(
            find_model_in_roots("gemma-4-8b.oq4.hfq", &roots, None),
            Some(remote)
        );

        // Absolute paths are refused even though the file exists.
        assert_eq!(
            find_model_in_roots(secret.to_str().unwrap(), &roots, None),
            None
        );
        // `..` traversal out of a root is refused.
        assert_eq!(find_model_in_roots("../secret.hfq", &roots, None), None);
        assert_eq!(
            find_model_in_roots("nested/../../secret.hfq", &roots, None),
            None
        );

        // An alias whose target escapes every root is refused; one that stays
        // inside a root is honored.
        let aliases = root.join("models.json");
        fs::write(
            &aliases,
            serde_json::to_string(&json!({
                "escape": secret.display().to_string(),
                "ok": local.display().to_string(),
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(find_model_in_roots("escape", &roots, Some(&aliases)), None);
        assert_eq!(
            find_model_in_roots("ok", &roots, Some(&aliases)),
            Some(local)
        );

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn dflash_draft_discovery_uses_canonical_independent_sidecar_names() {
        // Canonical `<identity>--dflash.<quant>.hfq` first — the sidecar carries a
        // quant, so it takes the `--` boundary — then the two older spellings
        // that still exist on disk, so a rename always wins over them.
        assert_eq!(
            dflash_draft_candidates("Qwen3.5-27B--mq4.hfq"),
            vec![
                "Qwen3.5-27B--dflash.oq4+.hfq".to_string(),
                "Qwen3.5-27B--dflash.oq8+.hfq".to_string(),
                "Qwen3.5-27B--dflash.bf16.hfq".to_string(),
                "Qwen3.5-27B--dflash.f16.hfq".to_string(),
                "Qwen3.5-27B.dflash.oq4+.hfq".to_string(),
                "Qwen3.5-27B.dflash.oq8+.hfq".to_string(),
                "Qwen3.5-27B.dflash.bf16.hfq".to_string(),
                "Qwen3.5-27B.dflash.f16.hfq".to_string(),
                "Qwen3.5-27B-BF16.dflash.hfq".to_string(),
                "Qwen3.5-27B-F16.dflash.hfq".to_string(),
                "Qwen3.5-27B-MQ6.dflash.hfq".to_string(),
                "Qwen3.5-27B-MQ4.dflash.hfq".to_string(),
                "Qwen3.5-27B-MQ3.dflash.hfq".to_string(),
            ]
        );
        // Legacy all-dotted target names still parse to the same identity, and
        // still yield the canonical sidecar name first.
        assert_eq!(
            dflash_draft_candidates("Qwen3.5-27B.mq4.hfq").first(),
            Some(&"Qwen3.5-27B--dflash.oq4+.hfq".to_string())
        );
        assert!(dflash_draft_candidates("Qwen3.5-35B-A3B.mq4.hfq")
            .contains(&"Qwen3.5-35B-A3B--dflash.oq4+.hfq".to_string()));

        let root = temp_dir("hipfire-dflash-draft-discovery");
        fs::create_dir_all(&root).unwrap();
        let target = root.join("Qwen3.5-27B.mq4.hfq");
        let draft = root.join("Qwen3.5-27B.dflash.oq4+.hfq");
        fs::write(&target, "target").unwrap();
        fs::write(&draft, "draft").unwrap();

        assert_eq!(discover_dflash_draft_for_model(&target), Some(draft));
        assert_eq!(
            discover_dflash_draft_for_model(&root.join("missing.hfq")),
            None
        );

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn dflash_draft_discovery_is_family_agnostic() {
        let oq4 = dflash_draft_candidates("LFM2.5-350M.oq4.hfq");
        assert!(oq4.contains(&"LFM2.5-350M.dflash.oq4+.hfq".to_string()));

        let oq4_plus = dflash_draft_candidates("LFM2.5-1.2B-Thinking.oq4+.hfq");
        assert!(oq4_plus.contains(&"LFM2.5-1.2B-Thinking.dflash.f16.hfq".to_string()));

        let root = temp_dir("hipfire-lfm2-dflash-draft-discovery");
        fs::create_dir_all(&root).unwrap();
        let target = root.join("LFM2.5-350M.oq4.hfq");
        let draft = root.join("LFM2.5-350M.dflash.oq4+.hfq");
        fs::write(&target, "target").unwrap();
        fs::write(&draft, "draft").unwrap();

        assert_eq!(discover_dflash_draft_for_model(&target), Some(draft));

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn triattn_discovery_uses_quant_independent_canonical_name() {
        let root = temp_dir("hipfire-triattn-discovery");
        fs::create_dir_all(&root).unwrap();
        let target = root.join("Qwen3.5-27B.dflash.oq4.25++.hfq");
        let sidecar = root.join("Qwen3.5-27B.triattn.hfq");
        fs::write(&target, "target").unwrap();
        fs::write(&sidecar, "tria").unwrap();
        assert_eq!(discover_triattn_for_model(&target), Some(sidecar));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn quant_token_recognizes_lfm2_opus_dotted_quant_names() {
        assert_eq!(quant_token("LFM2.5-1.2B-Thinking.oq4+"), "oq4+");
        assert_eq!(quant_token("LFM2.5-1.2B-Thinking.oq4++.hfq"), "oq4++");
        assert_eq!(quant_token("LFM2.5-1.2B-Thinking.oq8"), "oq8");
        assert_eq!(quant_token("LFM2.5-1.2B-Thinking.oq8+"), "oq8+");
        assert_eq!(quant_token("qwen3.5-0.8b-mq4+mtp"), "mq4");
    }

    #[test]
    fn model_manifest_entry_extracts_embedded_hfq_quantization_hash() {
        let root = temp_dir("hipfire-model-manifest-hfq");
        fs::create_dir_all(&root).unwrap();
        let path = root.join("candidate.hfq");
        let metadata = json!({
            "architecture": "qwen3",
            "quantization_hash": {
                "algorithm": "xxh64",
                "seed": 0,
                "scope": "hfq_tensor_index_and_payload_v1",
                "value": "0123456789abcdef",
            }
        });
        write_minimal_hfq(&path, &metadata);

        let entry = model_manifest_entry("candidate", path.to_str().unwrap());
        assert_eq!(entry.role, "candidate");
        assert!(entry.path_exists);
        assert_eq!(entry.hfq_arch_id, Some(1));
        assert_eq!(entry.metadata_status, "pass");
        assert_eq!(
            entry
                .quantization_hash
                .as_ref()
                .and_then(|v| v.get("value"))
                .and_then(Value::as_str),
            Some("0123456789abcdef")
        );

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn model_manifest_entry_records_tags_without_hfq_metadata() {
        let entry = model_manifest_entry("candidate", "qwen3.5:9b");
        assert!(!entry.path_exists);
        assert!(entry.file_hash.is_none());
        assert!(entry.tag_hash.as_deref().unwrap_or("").starts_with("tag:"));
        assert_eq!(entry.metadata_status, "skip");
        assert!(entry.quantization_hash.is_none());
    }

    fn write_minimal_hfq(path: &Path, metadata: &serde_json::Value) {
        let metadata_bytes = serde_json::to_vec(metadata).unwrap();
        let metadata_offset = 32u64;
        let data_offset = metadata_offset + metadata_bytes.len() as u64;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"HFQM");
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&metadata_offset.to_le_bytes());
        bytes.extend_from_slice(&data_offset.to_le_bytes());
        bytes.extend_from_slice(&metadata_bytes);
        fs::write(path, bytes).unwrap();
    }

    fn write_index_hfq(path: &Path, metadata: &serde_json::Value, tensors: &[(&str, u8, &[u32])]) {
        let metadata_bytes = serde_json::to_vec(metadata).unwrap();
        let mut index = Vec::new();
        index.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
        for &(name, quant_type, shape) in tensors {
            let name_bytes = name.as_bytes();
            index.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            index.extend_from_slice(name_bytes);
            index.push(quant_type);
            index.push(shape.len() as u8);
            for &dim in shape {
                index.extend_from_slice(&dim.to_le_bytes());
            }
            index.extend_from_slice(&0u32.to_le_bytes());
            index.extend_from_slice(&0u64.to_le_bytes());
            index.extend_from_slice(&0u64.to_le_bytes());
        }
        let metadata_offset = 32u64;
        let data_offset = metadata_offset + metadata_bytes.len() as u64 + index.len() as u64;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"HFQM");
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&metadata_offset.to_le_bytes());
        bytes.extend_from_slice(&data_offset.to_le_bytes());
        bytes.extend_from_slice(&metadata_bytes);
        bytes.extend_from_slice(&index);
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn model_loaded_response_deserializes_daemon_wire_shape() {
        let loaded: ModelLoadedResponse = serde_json::from_value(json!({
            "worker_key_id": "worker:arch5:pp1:mq4",
            "arch": "qwen35",
            "cache_capable": true,
            "dim": 4096,
            "layers": 32,
            "vocab": 248320,
            "model_worker": {
                "worker_id": {
                    "value": "worker:arch5:pp1:mq4",
                    "model": "qwen3.5-9b-mq4.hfq",
                    "arch_id": 5
                }
            },
            "response_id": "load-1"
        }))
        .unwrap();

        assert_eq!(loaded.worker_key_id, "worker:arch5:pp1:mq4");
        assert_eq!(loaded.arch.as_deref(), Some("qwen35"));
        assert_eq!(loaded.cache_capable, Some(true));
        assert_eq!(loaded.dim, Some(4096));
        assert_eq!(loaded.layers, Some(32));
        assert_eq!(loaded.vocab, Some(248320));
        assert_eq!(
            loaded.model_worker.unwrap()["worker_id"]["model"],
            "qwen3.5-9b-mq4.hfq"
        );
        assert_eq!(loaded.response_id.as_deref(), Some("load-1"));
    }
}
