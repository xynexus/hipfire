// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! Offline diffusion import/conversion tooling.
//!
//! `import_diffusers_to_hfq` + single-file checkpoint import, the safetensors /
//! PyTorch state-dict parsers, the hand-rolled PyTorch **pickle interpreter**,
//! and a from-scratch **zip reader**. Extracted out of `hipfire-diffusion`
//! (which `hipfire-server` links) so this untrusted-format parsing no longer
//! ships in the serving binary — AGENTS.md mandates conversion tooling live
//! outside the inference/serving crates. Mirrors the `hipfire-gguf` split.
//!
//! Shared HFQ metadata types and `inspect_hfq` stay in `hipfire-diffusion`
//! (the pipeline reads them); this crate consumes them to emit `.hfq` artifacts.

use hipfire_diffusion::{
    diffusion_arch_id_for_metadata, inspect_hfq, DiffusionBatchMetadata,
    DiffusionComponentMetadata, DiffusionHfqMetadata, DiffusionModelSummary,
    DiffusionPipelineMetadata, DiffusionQuantizationMetadata, DiffusionTensorRole,
    DiffusionTokenizerMetadata, DIFFUSION_ARTIFACT_KIND, DIFFUSION_SCHEMA_VERSION,
    QT_DIFFUSION_JSON, QT_DIFFUSION_SOURCE_WEIGHTS, QT_DIFFUSION_TENSOR_BF16,
    QT_DIFFUSION_TENSOR_F16, QT_DIFFUSION_TENSOR_F32, QT_DIFFUSION_TOKENIZER,
};
use hipfire_primitives::conv::{bf16_bits_to_f32, f16_to_f32, f32_to_bf16_bits, f32_to_f16_bits};
use hipfire_runtime::hfq::{write_hfqm_package_streaming, HfqStreamEntry};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct DiffusersImportOptions {
    pub source: PathBuf,
    pub output: PathBuf,
    pub model_name: Option<String>,
    pub max_batch: u32,
    pub metadata_only: bool,
    /// Text encoder the checkpoint ships without: LTX-2.3's Gemma 3 directory,
    /// or LTX-2.5's Gemma 4 safetensors (with its text projection and tokenizer).
    pub text_encoder: Option<PathBuf>,
    /// Further files of a checkpoint split across several (LTX-2.5's video and
    /// audio VAEs).
    pub parts: Vec<PathBuf>,
    /// LoRA safetensors to merge into the transformer, for good.
    pub lora: Option<PathBuf>,
    /// Takes the place of the scheduler's config: a distilled LoRA wants its own.
    pub scheduler_config: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct RealesrganImportOptions {
    pub source: PathBuf,
    pub output: PathBuf,
    pub model_name: Option<String>,
}

/// RRDBNet topology inferred from a RealESRGAN checkpoint, written into the
/// output `.hfq` metadata and returned to the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RealesrganImportSummary {
    pub scale: u32,
    pub num_block: u32,
    pub num_feat: u32,
    pub num_grow_ch: u32,
    pub num_in_ch: u32,
    pub num_out_ch: u32,
}

/// Import a RealESRGAN / basicsr **RRDBNet** super-resolution checkpoint
/// (`.pth`) to a hipfire `.hfq` sidecar for the MrFlow staged-sampling
/// super-resolution stage. The basicsr key names (`conv_first`,
/// `body.{i}.rdb{1,2,3}.conv{1..5}`, `conv_body`, `conv_up1/2`, `conv_hr`,
/// `conv_last`) are already what `SuperResRrdbNet::from_hfq` consumes, so tensors
/// pass through under their own names; only the topology metadata is inferred.
///
/// The output scale is `4 / r`, where `r` is the input pixel-unshuffle factor
/// recovered from `conv_first`'s input channels (`num_in_ch * r*r`): the two
/// fixed upsample stages give x4, and scale-2/scale-1 nets pre-unshuffle by 2/4.
pub fn import_realesrgan_to_hfq(
    options: RealesrganImportOptions,
) -> anyhow::Result<RealesrganImportSummary> {
    let source = options.source.canonicalize()?;
    let tensors = parse_pytorch_state_dict(&source)?;
    if tensors.is_empty() {
        anyhow::bail!("RealESRGAN checkpoint {source:?} has no tensors");
    }

    let find = |name: &str| {
        tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| anyhow::anyhow!("checkpoint missing {name:?}; not a RRDBNet checkpoint"))
    };
    let conv_first = find("conv_first.weight")?;
    let conv_last = find("conv_last.weight")?;
    let rdb_conv1 = find("body.0.rdb1.conv1.weight")?;
    if conv_first.shape.len() != 4 || conv_last.shape.len() != 4 {
        anyhow::bail!("RRDBNet conv weights must be 4-D NCHW");
    }
    let num_feat = conv_first.shape[0];
    let conv_first_in = conv_first.shape[1];
    let num_out_ch = conv_last.shape[0];
    // RealESRGAN is symmetric RGB; use out channels as the pre-unshuffle input
    // channel count to recover the unshuffle factor.
    let num_in_ch = num_out_ch;
    if num_in_ch == 0 || conv_first_in % num_in_ch != 0 {
        anyhow::bail!(
            "conv_first input channels {conv_first_in} not a multiple of num_in_ch {num_in_ch}"
        );
    }
    let r_squared = conv_first_in / num_in_ch;
    let r = (r_squared as f64).sqrt().round() as u32;
    if r == 0 || r * r != r_squared || !matches!(r, 1 | 2 | 4) {
        anyhow::bail!(
            "conv_first input channels {conv_first_in} imply an unsupported unshuffle factor"
        );
    }
    let scale = 4 / r; // r=2 -> scale 2, r=4 -> scale 1, r=1 -> scale 4
    let num_grow_ch = rdb_conv1.shape[0];
    let num_block = tensors
        .iter()
        .filter_map(|t| {
            t.name
                .strip_prefix("body.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|idx| idx.parse::<u32>().ok())
        })
        .max()
        .map(|max_idx| max_idx + 1)
        .ok_or_else(|| anyhow::anyhow!("checkpoint has no body.N RRDB blocks"))?;

    let summary = RealesrganImportSummary {
        scale,
        num_block,
        num_feat,
        num_grow_ch,
        num_in_ch,
        num_out_ch,
    };

    let model_name = options.model_name.clone().unwrap_or_else(|| {
        source
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("RealESRGAN")
            .to_string()
    });
    let metadata = json!({
        "kind": "realesrgan_rrdbnet",
        "model_name": model_name,
        "scale": scale,
        "num_block": num_block,
        "num_feat": num_feat,
        "num_grow_ch": num_grow_ch,
        "num_in_ch": num_in_ch,
        "num_out_ch": num_out_ch,
        "tensor_count": tensors.len(),
    });

    let mut entries = Vec::with_capacity(tensors.len());
    for tensor in &tensors {
        let source_entry = if pytorch_tensor_is_contiguous(&tensor.shape, &tensor.stride) {
            DiffusionImportSource::ZipMember {
                archive_path: source.clone(),
                member_name: tensor.member_name.clone(),
            }
        } else {
            let archive = MiniZipArchive::open(&source)?;
            let storage = archive.read_entry(&tensor.member_name)?;
            let data = reorder_pytorch_storage_to_contiguous(
                &storage,
                &tensor.shape,
                &tensor.stride,
                tensor.storage_offset,
                pytorch_dtype_elem_size(&tensor.dtype),
            )?;
            DiffusionImportSource::Inline(data)
        };
        entries.push(DiffusionImportEntry {
            name: tensor.name.clone(),
            quant_type: tensor.quant_type,
            shape: tensor.shape.clone(),
            group_size: 0,
            source: source_entry,
        });
    }

    write_import_entries_to_hfq(&options.output, &metadata.to_string(), &entries)?;
    Ok(summary)
}

pub fn import_diffusers_to_hfq(
    options: DiffusersImportOptions,
) -> anyhow::Result<DiffusionModelSummary> {
    // Preserve a checkpoint leaf symlink. Hugging Face snapshots symlink each
    // named file to a content-addressed blob; resolving the leaf loses both the
    // `.safetensors` extension and the sibling component directories needed by
    // native FLUX.2 imports. Canonicalizing only the parent still gives an
    // absolute, normalized path without discarding that snapshot context.
    let source = if options.source.is_file() {
        let file_name = options.source.file_name().ok_or_else(|| {
            anyhow::anyhow!("checkpoint path {:?} has no file name", options.source)
        })?;
        let parent = options.source.parent().unwrap_or_else(|| Path::new("."));
        parent.canonicalize()?.join(file_name)
    } else {
        options.source.canonicalize()?
    };
    if source.is_file() {
        // ponytail: archives are not read in place yet; restore them first.
        if source.extension().is_some_and(|ext| ext == "hfa") {
            anyhow::bail!(
                "{source:?} is a .hfa archive; restore it with `hipfire repack --input <archive.hfa> --output <dir>` and import the directory"
            );
        }
        if options.lora.is_some() {
            anyhow::bail!("--lora needs a Diffusers snapshot directory");
        }
        if options.metadata_only {
            anyhow::bail!("--metadata-only is only supported for Diffusers snapshot directories");
        }
        if source
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("safetensors"))
        {
            let tensors = parse_safetensors_state_dict(&source)?;
            if tensors
                .iter()
                .any(|tensor| tensor.name == "model.diffusion_model.audio_patchify_proj.weight")
            {
                return import_ltx_to_hfq(
                    source,
                    options.output,
                    options.model_name,
                    options.text_encoder,
                    &options.parts,
                    tensors,
                );
            }
            if tensors.iter().any(|tensor| {
                tensor.name == "img_in.weight"
                    && tensors
                        .iter()
                        .any(|other| other.name.starts_with("double_blocks."))
            }) {
                return import_flux2_native_single_file_to_hfq(
                    source,
                    options.output,
                    options.model_name,
                    options.max_batch,
                    tensors,
                );
            }
        }
        return import_single_file_checkpoint_to_hfq(
            source,
            options.output,
            options.model_name,
            options.max_batch,
            options.scheduler_config.as_deref(),
        );
    }
    let output = options.output;
    // Modular Diffusers pipelines (FLUX.3) ship `modular_model_index.json` instead.
    let model_index_path = ["model_index.json", "modular_model_index.json"]
        .map(|name| source.join(name))
        .into_iter()
        .find(|path| path.is_file())
        .unwrap_or_else(|| source.join("model_index.json"));
    let model_index = read_json(&model_index_path)?;
    let class_name = model_index
        .get("_class_name")
        .and_then(Value::as_str)
        .unwrap_or("DiffusionPipeline")
        .to_string();
    let is_flux2 = matches!(
        class_name.as_str(),
        "Flux2KleinPipeline" | "SEFIInferencePipeline"
    );
    let is_sefi = class_name == "SEFIInferencePipeline";
    let is_flux3 = class_name == "Flux3DistilledModularPipeline";
    let is_qwen_image = class_name.starts_with("QwenImage");
    let sefi = if is_sefi {
        Some(read_sefi_import_config(&source.join("sefi_config.yaml"))?)
    } else {
        None
    };
    let text_encoder_dir = model_component_dir(&source, &model_index, "text_encoder");
    let tokenizer_dir = if is_sefi || is_flux3 {
        text_encoder_dir.clone()
    } else if !source.join("tokenizer").is_dir() && source.join("processor").is_dir() {
        // Qwen-Image-2.1 ships its tokenizer inside the VL processor.
        source.join("processor")
    } else {
        source.join("tokenizer")
    };
    let mut transformer_config =
        read_json(source.join("transformer/config.json")).unwrap_or_else(|_| json!({}));
    if let Some(sefi) = sefi.as_ref() {
        apply_sefi_transformer_overrides(&mut transformer_config, sefi)?;
    }

    let mut entries = Vec::new();
    let mut components = BTreeMap::new();
    let mut tokenizer_entries = Vec::new();
    let mut tokenizer_2_entries = Vec::new();
    let weight_files_enabled = !options.metadata_only;

    push_import_file_entry(
        &mut entries,
        "diffusers/model_index.json",
        QT_DIFFUSION_JSON,
        model_index_path.clone(),
    )?;
    if is_flux3 && source.join("config.json").is_file() {
        // The BFL package config: the runtime reads its `sampler.alpha`.
        push_import_file_entry(
            &mut entries,
            "diffusers/config.json",
            QT_DIFFUSION_JSON,
            source.join("config.json"),
        )?;
    }
    if is_sefi {
        push_import_file_entry(
            &mut entries,
            "diffusers/sefi_config.yaml",
            QT_DIFFUSION_JSON,
            source.join("sefi_config.yaml"),
        )?;
    }
    add_component_from_dir(
        &text_encoder_dir,
        &mut entries,
        &mut components,
        "text_encoder",
        if weight_files_enabled {
            &[
                "model.safetensors",
                "pytorch_model.safetensors",
                "pytorch_model.bin",
            ]
        } else {
            &[]
        },
        if is_flux2 || is_flux3 {
            qwen3_text_tensor_name
        } else if is_qwen_image {
            qwen25_vl_tensor_name
        } else {
            identity_tensor_name
        },
        None,
    )?;
    add_component(
        &source,
        &mut entries,
        &mut components,
        "text_encoder_2",
        if weight_files_enabled {
            &[
                "model.safetensors",
                "pytorch_model.safetensors",
                "pytorch_model.bin",
            ]
        } else {
            &[]
        },
    )?;
    add_component(
        &source,
        &mut entries,
        &mut components,
        "unet",
        if weight_files_enabled {
            &[
                "diffusion_pytorch_model.safetensors",
                "model.safetensors",
                "diffusion_pytorch_model.bin",
            ]
        } else {
            &[]
        },
    )?;
    add_component_from_dir(
        &source.join("transformer"),
        &mut entries,
        &mut components,
        "transformer",
        if weight_files_enabled {
            &[
                "diffusion_pytorch_model.safetensors",
                "model.safetensors",
                "diffusion_pytorch_model.bin",
            ]
        } else {
            &[]
        },
        if is_flux2 {
            flux2_transformer_tensor_name
        } else if is_flux3 {
            flux3_transformer_tensor_name
        } else {
            identity_tensor_name
        },
        is_sefi.then_some(&transformer_config),
    )?;
    if is_flux3 {
        // FLUX.3 keeps its VAE weights as the BFL `ae.safetensors` beside
        // `vae/` (which holds only the config).
        add_component_from_dir(
            &source.join("vae"),
            &mut entries,
            &mut components,
            "vae",
            if weight_files_enabled {
                &["../ae.safetensors"]
            } else {
                &[]
            },
            bfl_vae_tensor_name,
            None,
        )?;
        flatten_vae_attention_convs(&mut entries);
    } else {
        add_component(
            &source,
            &mut entries,
            &mut components,
            "vae",
            if weight_files_enabled {
                &[
                    "diffusion_pytorch_model.safetensors",
                    "model.safetensors",
                    "diffusion_pytorch_model.bin",
                ]
            } else {
                &[]
            },
        )?;
    }
    add_component(&source, &mut entries, &mut components, "scheduler", &[])?;

    // `vocab.json`/`merges.txt` are the CLIP-BPE layout; `tokenizer.json` is the
    // HF fast-tokenizer bundle (Qwen2 and friends pack vocab+merges into it);
    // `chat_template.jinja` carries the prompt wrapping some text encoders need.
    const TOKENIZER_FILES: [&str; 6] = [
        "vocab.json",
        "merges.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ];
    for name in TOKENIZER_FILES {
        let path = tokenizer_dir.join(name);
        if path.is_file() {
            let entry_name = format!("tokenizer/{name}");
            push_import_file_entry(&mut entries, &entry_name, QT_DIFFUSION_TOKENIZER, path)?;
            tokenizer_entries.push(entry_name);
        }
    }
    if is_qwen_image
        && !tokenizer_dir.join("tokenizer.json").is_file()
        && tokenizer_dir.join("merges.txt").is_file()
    {
        let entry_name = "tokenizer/tokenizer.json".to_string();
        push_import_inline_entry(
            &mut entries,
            &entry_name,
            QT_DIFFUSION_TOKENIZER,
            bpe_tokenizer_json(&tokenizer_dir)?,
        );
        tokenizer_entries.push(entry_name);
    }
    for name in TOKENIZER_FILES {
        let path = source.join("tokenizer_2").join(name);
        if path.is_file() {
            let entry_name = format!("tokenizer_2/{name}");
            push_import_file_entry(&mut entries, &entry_name, QT_DIFFUSION_TOKENIZER, path)?;
            tokenizer_2_entries.push(entry_name);
        }
    }
    let (tokenizer_kind, discovered_tokenizer_max_length) = tokenizer_descriptor(&tokenizer_dir);
    // Qwen tokenizer configs advertise the language model's generic context
    // window (131k/262k), not the image pipeline's fixed conditioning length.
    // Persist the model-family contract so stale artifacts cannot accidentally
    // allocate enormous padded text tensors at runtime.
    let tokenizer_max_length = if is_sefi {
        Some(1024)
    } else if is_flux2 {
        Some(512)
    } else if is_flux3 {
        Some(8192)
    } else {
        discovered_tokenizer_max_length
    };
    let (tokenizer_2_kind, tokenizer_2_max_length) =
        tokenizer_descriptor(&source.join("tokenizer_2"));

    let unet_config = read_json(source.join("unet/config.json")).unwrap_or_else(|_| json!({}));
    let vae_config = read_json(source.join("vae/config.json")).unwrap_or_else(|_| json!({}));
    // Latent channels = the VAE latent space (what the scheduler denoises).
    // Prefer the VAE's own channel count: for patchified DiTs the transformer
    // `in_channels` is the patch-flattened width (e.g. Krea2 64 = z_dim 16 x a
    // 2x2 patch), and for inpaint UNets `in_channels` folds in mask/masked-latent
    // concat, so the denoiser input width is not the latent width. Fall back to
    // the denoiser channels only when the VAE config lacks a latent-channel field.
    let latent_channels = ((is_flux2 || is_flux3)
        .then(|| {
            transformer_config
                .get("in_channels")
                .and_then(Value::as_u64)
        })
        .flatten())
    .or_else(|| vae_config.get("latent_channels").and_then(Value::as_u64))
    .or_else(|| vae_config.get("z_dim").and_then(Value::as_u64))
    .or_else(|| unet_config.get("in_channels").and_then(Value::as_u64))
    .or_else(|| {
        transformer_config
            .get("out_channels")
            .and_then(Value::as_u64)
    })
    .or_else(|| {
        transformer_config
            .get("in_channels")
            .and_then(Value::as_u64)
    })
    .map(|value| value as u32);
    let latent_size = unet_config
        .get("sample_size")
        .and_then(Value::as_u64)
        .map(|value| value as u32);
    let model_name = options
        .model_name
        .or_else(|| {
            source
                .file_name()
                .and_then(|name| name.to_str())
                .map(str::to_string)
        })
        .unwrap_or_else(|| "diffusion".to_string());
    let max_batch = options.max_batch.max(1);
    let metadata = DiffusionHfqMetadata {
        artifact_kind: DIFFUSION_ARTIFACT_KIND.to_string(),
        schema_version: DIFFUSION_SCHEMA_VERSION,
        pipeline: DiffusionPipelineMetadata {
            class_name,
            source: source.to_string_lossy().into_owned(),
            source_revision: huggingface_snapshot_revision(&source),
            model_name,
            latent_channels,
            latent_height: latent_size,
            latent_width: latent_size,
            supported_widths: Vec::new(),
            supported_heights: Vec::new(),
            sefi: is_sefi,
            semantic_channels: sefi.as_ref().map(|value| value.semantic_channels),
            texture_channels: sefi.as_ref().map(|value| value.texture_channels),
            delta_t: sefi.as_ref().map(|value| value.delta_t),
            ..DiffusionPipelineMetadata::default()
        },
        tokenizer: DiffusionTokenizerMetadata {
            kind: tokenizer_kind,
            max_length: tokenizer_max_length,
            entries: tokenizer_entries,
        },
        tokenizer_2: (!tokenizer_2_entries.is_empty()).then_some(DiffusionTokenizerMetadata {
            kind: tokenizer_2_kind,
            max_length: tokenizer_2_max_length,
            entries: tokenizer_2_entries,
        }),
        batch: DiffusionBatchMetadata {
            max_batch,
            batched_runtime: true,
        },
        quantization: if options.metadata_only {
            DiffusionQuantizationMetadata {
                weight_format: "metadata-only".to_string(),
                ..DiffusionQuantizationMetadata::default()
            }
        } else {
            DiffusionQuantizationMetadata::default()
        },
        components,
    };
    let metadata_json = serde_json::to_string_pretty(&metadata)?;
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    if let Some(config) = &options.scheduler_config {
        read_json(config)?;
        let entry = entries
            .iter_mut()
            .find(|entry| entry.name == "scheduler/scheduler_config.json")
            .ok_or_else(|| anyhow::anyhow!("the source has no scheduler config to replace"))?;
        entry.source = DiffusionImportSource::File(config.clone());
    }
    if let Some(lora) = &options.lora {
        merge_lora(&mut entries, lora)?;
    }
    write_import_entries_to_hfq(&output, &metadata_json, &entries)?;
    inspect_hfq(output).map_err(anyhow::Error::from)
}

fn import_flux2_native_single_file_to_hfq(
    source: PathBuf,
    output: PathBuf,
    model_name: Option<String>,
    max_batch: u32,
    tensors: Vec<SafetensorsTensorEntry>,
) -> anyhow::Result<DiffusionModelSummary> {
    let root = source
        .parent()
        .ok_or_else(|| anyhow::anyhow!("FLUX.2 single file has no parent directory"))?;
    let model_index = read_json(root.join("model_index.json"))?;
    let mut entries = Vec::new();
    let mut components = BTreeMap::new();
    let mut tokenizer_entries = Vec::new();

    push_import_file_entry(
        &mut entries,
        "diffusers/model_index.json",
        QT_DIFFUSION_JSON,
        root.join("model_index.json"),
    )?;
    add_component_from_dir(
        &root.join("text_encoder"),
        &mut entries,
        &mut components,
        "text_encoder",
        &["model.safetensors", "pytorch_model.safetensors"],
        qwen3_text_tensor_name,
        None,
    )?;
    add_component(
        root,
        &mut entries,
        &mut components,
        "vae",
        &["diffusion_pytorch_model.safetensors"],
    )?;
    add_component(root, &mut entries, &mut components, "scheduler", &[])?;

    let transformer_config = read_json(root.join("transformer/config.json"))?;
    let transformer_config_entry = "transformer/config.json".to_string();
    push_import_file_entry(
        &mut entries,
        &transformer_config_entry,
        QT_DIFFUSION_JSON,
        root.join("transformer/config.json"),
    )?;
    let canonical_tensors = canonicalize_flux2_native_tensors(tensors)?;
    let mut transformer = DiffusionComponentMetadata {
        class_name: Some("Flux2Transformer2DModel".to_string()),
        config_entry: Some(transformer_config_entry),
        ..DiffusionComponentMetadata::default()
    };
    append_safetensors_component_entries(
        &mut entries,
        &mut transformer,
        "transformer",
        canonical_tensors,
    );
    components.insert("transformer".to_string(), transformer);

    add_tokenizer_dir(
        &root.join("tokenizer"),
        "tokenizer",
        &mut entries,
        &mut tokenizer_entries,
    )?;
    let (tokenizer_kind, tokenizer_max_length) = tokenizer_descriptor(&root.join("tokenizer"));
    let latent_channels = transformer_config
        .get("in_channels")
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok());
    let model_name = model_name
        .or_else(|| {
            source
                .file_stem()
                .and_then(|name| name.to_str())
                .map(str::to_string)
        })
        .unwrap_or_else(|| "FLUX.2".to_string());
    let class_name = model_index
        .get("_class_name")
        .and_then(Value::as_str)
        .unwrap_or("Flux2KleinPipeline")
        .to_string();
    let metadata = DiffusionHfqMetadata {
        artifact_kind: DIFFUSION_ARTIFACT_KIND.to_string(),
        schema_version: DIFFUSION_SCHEMA_VERSION,
        pipeline: DiffusionPipelineMetadata {
            class_name,
            source: source.to_string_lossy().into_owned(),
            source_revision: huggingface_snapshot_revision(&source),
            model_name,
            latent_channels,
            ..DiffusionPipelineMetadata::default()
        },
        tokenizer: DiffusionTokenizerMetadata {
            kind: tokenizer_kind,
            max_length: tokenizer_max_length,
            entries: tokenizer_entries,
        },
        tokenizer_2: None,
        batch: DiffusionBatchMetadata {
            max_batch: max_batch.max(1),
            batched_runtime: true,
        },
        quantization: DiffusionQuantizationMetadata::default(),
        components,
    };
    let metadata_json = serde_json::to_string_pretty(&metadata)?;
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    write_import_entries_to_hfq(&output, &metadata_json, &entries)?;
    inspect_hfq(output).map_err(anyhow::Error::from)
}

/// LTX-2 keeps everything but its text encoder in one file (2.3) or a few
/// (2.5: the VAEs apart), and its configuration in the files' headers.
fn import_ltx_to_hfq(
    source: PathBuf,
    output: PathBuf,
    model_name: Option<String>,
    text_encoder: Option<PathBuf>,
    parts: &[PathBuf],
    mut tensors: Vec<SafetensorsTensorEntry>,
) -> anyhow::Result<DiffusionModelSummary> {
    let text_encoder = text_encoder.ok_or_else(|| {
        anyhow::anyhow!("LTX ships without its Gemma text encoder: pass --text-encoder")
    })?;
    const COMPONENTS: [(&str, &str, &str); 5] = [
        (
            "model.diffusion_model.",
            "transformer",
            "AVTransformer3DModel",
        ),
        ("text_embedding_projection.", "text_projection", "Linear"),
        ("vae.", "vae", "CausalVideoAutoencoder"),
        ("audio_vae.", "audio_vae", "AudioAutoencoder"),
        ("vocoder.", "vocoder", "Vocoder"),
    ];
    // One config of all the files' top-level sections, as 2.3 has in one header.
    let mut config: serde_json::Map<String, Value> =
        serde_json::from_str(&safetensors_metadata(&source, "config")?)?;
    // 2.5 samples differently; the version says so.
    if let Ok(version) = safetensors_metadata(&source, "model_version") {
        config.insert("model_version".to_string(), Value::String(version));
    }
    for part in parts {
        let part_config: serde_json::Map<String, Value> =
            serde_json::from_str(&safetensors_metadata(part, "config")?)?;
        // A part with one section may name its tensors without its prefix
        // (2.5's video VAE: `decoder.*`, not `vae.decoder.*`).
        let only = (part_config.len() == 1)
            .then(|| part_config.keys().next().cloned())
            .flatten();
        for (key, value) in part_config {
            if config.insert(key.clone(), value).is_some() {
                anyhow::bail!("{part:?} repeats the config section {key:?}");
            }
        }
        for mut tensor in parse_safetensors_state_dict(part)? {
            if let Some(section) = &only {
                if !COMPONENTS
                    .iter()
                    .any(|(prefix, ..)| tensor.name.starts_with(prefix))
                {
                    tensor.name = format!("{section}.{}", tensor.name);
                }
            }
            tensors.push(tensor);
        }
    }
    // Gemma 4 as one file: the language model, LTX's text projection, the
    // tokenizer; its vision and audio towers are not used for prompts.
    let gemma4 = text_encoder.is_file();
    let mut language_model = Vec::new();
    let mut tokenizer_assets = Vec::new();
    if gemma4 {
        for mut tensor in parse_safetensors_state_dict(&text_encoder)? {
            if tensor.name.starts_with("text_embedding_projection.") {
                tensors.push(tensor);
            } else if let Some(rest) = tensor.name.strip_prefix("model.") {
                tensor.name = format!("language_model.{rest}");
                language_model.push(tensor);
            } else if tensor.name == "tokenizer_json" {
                tokenizer_assets.push(("tokenizer.json", tensor));
            } else if tensor.name == "hf_asset__tokenizer_config.json" {
                tokenizer_assets.push(("tokenizer_config.json", tensor));
            }
        }
    }
    let mut by_component: BTreeMap<&str, Vec<SafetensorsTensorEntry>> = BTreeMap::new();
    for mut tensor in tensors {
        let (prefix, component, _) = COMPONENTS
            .iter()
            .find(|(prefix, ..)| tensor.name.starts_with(prefix))
            .ok_or_else(|| anyhow::anyhow!("unexpected LTX tensor {:?}", tensor.name))?;
        tensor.name = tensor.name[prefix.len()..].to_string();
        by_component.entry(component).or_default().push(tensor);
    }
    let mut entries = Vec::new();
    let mut components = BTreeMap::new();
    let mut tokenizer_entries = Vec::new();
    push_import_inline_entry(
        &mut entries,
        "ltx/config.json",
        QT_DIFFUSION_JSON,
        serde_json::to_vec(&config)?,
    );
    for (_, component, class_name) in COMPONENTS {
        let mut metadata = DiffusionComponentMetadata {
            class_name: Some(class_name.to_string()),
            config_entry: Some("ltx/config.json".to_string()),
            ..DiffusionComponentMetadata::default()
        };
        append_resolved_component_entries(
            &mut entries,
            &mut metadata,
            component,
            by_component.remove(component).unwrap_or_default(),
        )?;
        components.insert(component.to_string(), metadata);
    }
    let kind = if !gemma4 {
        add_component_from_dir(
            &text_encoder,
            &mut entries,
            &mut components,
            "text_encoder",
            &["model.safetensors"],
            |name| {
                let rest = name.strip_prefix("language_model.model.")?;
                Some(format!("language_model.{rest}"))
            },
            None,
        )?;
        add_tokenizer_dir(
            &text_encoder,
            "tokenizer",
            &mut entries,
            &mut tokenizer_entries,
        )?;
        let (kind, _) = tokenizer_descriptor(&text_encoder);
        kind
    } else {
        let gemma_config: Value =
            serde_json::from_str(&safetensors_metadata(&text_encoder, "gemma_config")?)?;
        let mut metadata = DiffusionComponentMetadata {
            class_name: gemma_config["architectures"][0]
                .as_str()
                .map(str::to_string),
            config_entry: Some("text_encoder/config.json".to_string()),
            ..DiffusionComponentMetadata::default()
        };
        push_import_inline_entry(
            &mut entries,
            "text_encoder/config.json",
            QT_DIFFUSION_JSON,
            serde_json::to_vec_pretty(&gemma_config)?,
        );
        append_resolved_component_entries(
            &mut entries,
            &mut metadata,
            "text_encoder",
            language_model,
        )?;
        components.insert("text_encoder".to_string(), metadata);
        for (name, tensor) in tokenizer_assets {
            let entry_name = format!("tokenizer/{name}");
            entries.push(DiffusionImportEntry {
                name: entry_name.clone(),
                quant_type: QT_DIFFUSION_TOKENIZER,
                shape: vec![tensor.data_len as u32],
                group_size: 0,
                source: DiffusionImportSource::FileSlice {
                    path: tensor.source_path,
                    offset: tensor.data_offset,
                    len: tensor.data_len,
                },
            });
            tokenizer_entries.push(entry_name);
        }
        "bpe".to_string()
    };
    let metadata = DiffusionHfqMetadata {
        artifact_kind: DIFFUSION_ARTIFACT_KIND.to_string(),
        schema_version: DIFFUSION_SCHEMA_VERSION,
        pipeline: DiffusionPipelineMetadata {
            class_name: "LTX2Pipeline".to_string(),
            source: source.to_string_lossy().into_owned(),
            model_name: model_name.unwrap_or_else(|| "LTX-2".to_string()),
            latent_channels: Some(128),
            ..DiffusionPipelineMetadata::default()
        },
        tokenizer: DiffusionTokenizerMetadata {
            kind,
            max_length: Some(1024),
            entries: tokenizer_entries,
        },
        tokenizer_2: None,
        batch: DiffusionBatchMetadata {
            max_batch: 1,
            batched_runtime: false,
        },
        quantization: DiffusionQuantizationMetadata::default(),
        components,
    };
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    write_import_entries_to_hfq(&output, &serde_json::to_string_pretty(&metadata)?, &entries)?;
    inspect_hfq(output).map_err(anyhow::Error::from)
}

/// A string from a safetensors header's `__metadata__`.
fn safetensors_metadata(path: &Path, key: &str) -> anyhow::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len)?;
    let mut header = vec![0u8; usize::try_from(u64::from_le_bytes(len))?];
    file.read_exact(&mut header)?;
    let header: Value = serde_json::from_slice(&header)?;
    header["__metadata__"][key]
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| anyhow::anyhow!("{path:?} has no {key:?} in its header"))
}

/// [`append_safetensors_component_entries`] after [`resolve_comfy_quant`]: a
/// ComfyUI-quantized weight is written as bf16 in its original basis.
fn append_resolved_component_entries(
    entries: &mut Vec<DiffusionImportEntry>,
    metadata: &mut DiffusionComponentMetadata,
    component: &str,
    tensors: Vec<SafetensorsTensorEntry>,
) -> anyhow::Result<()> {
    let (tensors, mut convrot) = resolve_comfy_quant(tensors)?;
    let first = entries.len();
    append_safetensors_component_entries(entries, metadata, component, tensors);
    for entry in &mut entries[first..] {
        let name = entry
            .name
            .strip_prefix(&format!("{component}/tensors/"))
            .unwrap_or_default();
        if let Some(weight) = convrot.remove(name) {
            entry.quant_type = QT_DIFFUSION_TENSOR_BF16;
            entry.source = DiffusionImportSource::ConvRot(Box::new(weight));
        }
    }
    anyhow::ensure!(
        convrot.is_empty(),
        "{component}: convrot weights without an entry"
    );
    Ok(())
}

fn append_safetensors_component_entries(
    entries: &mut Vec<DiffusionImportEntry>,
    metadata: &mut DiffusionComponentMetadata,
    component: &str,
    tensors: Vec<SafetensorsTensorEntry>,
) {
    for tensor in tensors {
        let entry_name = format!("{component}/tensors/{}", tensor.name);
        metadata.tensor_roles.push(DiffusionTensorRole {
            role: tensor.name,
            entry: entry_name.clone(),
            dtype: tensor.dtype,
            quant_format: None,
        });
        metadata.weight_entries.push(entry_name.clone());
        entries.push(DiffusionImportEntry {
            name: entry_name,
            quant_type: tensor.quant_type,
            shape: tensor.shape,
            group_size: 0,
            source: DiffusionImportSource::FileSlice {
                path: tensor.source_path,
                offset: tensor.data_offset,
                len: tensor.data_len,
            },
        });
    }
}

fn add_tokenizer_dir(
    tokenizer_dir: &Path,
    component: &str,
    entries: &mut Vec<DiffusionImportEntry>,
    tokenizer_entries: &mut Vec<String>,
) -> anyhow::Result<()> {
    const TOKENIZER_FILES: [&str; 6] = [
        "vocab.json",
        "merges.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ];
    for name in TOKENIZER_FILES {
        let path = tokenizer_dir.join(name);
        if path.is_file() {
            let entry_name = format!("{component}/{name}");
            push_import_file_entry(entries, &entry_name, QT_DIFFUSION_TOKENIZER, path)?;
            tokenizer_entries.push(entry_name);
        }
    }
    Ok(())
}

fn split_flux2_qkv(
    tensor: SafetensorsTensorEntry,
    names: [String; 3],
) -> anyhow::Result<Vec<SafetensorsTensorEntry>> {
    if tensor.shape.len() != 2 || tensor.shape[0] % 3 != 0 || tensor.data_len % 3 != 0 {
        anyhow::bail!(
            "FLUX.2 fused QKV tensor {:?} has invalid shape {:?} or byte length {}",
            tensor.name,
            tensor.shape,
            tensor.data_len
        );
    }
    let rows = tensor.shape[0] / 3;
    let chunk_len = tensor.data_len / 3;
    Ok(names
        .into_iter()
        .enumerate()
        .map(|(index, name)| {
            let mut split = tensor.clone();
            split.name = name;
            split.shape[0] = rows;
            split.data_offset += chunk_len * index as u64;
            split.data_len = chunk_len;
            split
        })
        .collect())
}

fn split_flux2_final_norm(
    tensor: SafetensorsTensorEntry,
    first_name: String,
    second_name: String,
) -> anyhow::Result<Vec<SafetensorsTensorEntry>> {
    if tensor.shape.len() != 2 || tensor.shape[0] % 2 != 0 || tensor.data_len % 2 != 0 {
        anyhow::bail!(
            "FLUX.2 final adaLN tensor {:?} has invalid shape {:?} or byte length {}",
            tensor.name,
            tensor.shape,
            tensor.data_len
        );
    }
    let rows = tensor.shape[0] / 2;
    let chunk_len = tensor.data_len / 2;
    Ok([first_name, second_name]
        .into_iter()
        .enumerate()
        .map(|(index, name)| {
            let mut split = tensor.clone();
            split.name = name;
            split.shape[0] = rows;
            split.data_offset += chunk_len * index as u64;
            split.data_len = chunk_len;
            split
        })
        .collect())
}

fn canonicalize_flux2_native_tensors(
    tensors: Vec<SafetensorsTensorEntry>,
) -> anyhow::Result<Vec<SafetensorsTensorEntry>> {
    let mut canonical = Vec::with_capacity(tensors.len() + 64);
    for mut tensor in tensors {
        let name = tensor.name.as_str();
        let mapped = match name {
            "img_in.weight" => "x_embedder.weight".to_string(),
            "txt_in.weight" => "context_embedder.weight".to_string(),
            "time_in.in_layer.weight" => {
                "time_guidance_embed.timestep_embedder.linear_1.weight".to_string()
            }
            "time_in.out_layer.weight" => {
                "time_guidance_embed.timestep_embedder.linear_2.weight".to_string()
            }
            "double_stream_modulation_img.lin.weight" => {
                "double_stream_modulation_img.linear.weight".to_string()
            }
            "double_stream_modulation_txt.lin.weight" => {
                "double_stream_modulation_txt.linear.weight".to_string()
            }
            "single_stream_modulation.lin.weight" => {
                "single_stream_modulation.linear.weight".to_string()
            }
            "final_layer.adaLN_modulation.1.weight" => {
                // BFL native publishes [shift, scale]. Canonical HFQ names the
                // two semantics explicitly so Diffusers' opposite row order
                // cannot silently change the forward.
                canonical.extend(split_flux2_final_norm(
                    tensor,
                    "norm_out.shift.weight".to_string(),
                    "norm_out.scale.weight".to_string(),
                )?);
                continue;
            }
            "final_layer.linear.weight" => "proj_out.weight".to_string(),
            _ => {
                if let Some((index, suffix)) = flux2_native_block_suffix(name, "double_blocks.") {
                    let prefix = format!("transformer_blocks.{index}");
                    match suffix {
                        "img_attn.qkv.weight" => {
                            canonical.extend(split_flux2_qkv(
                                tensor,
                                [
                                    format!("{prefix}.attn.to_q.weight"),
                                    format!("{prefix}.attn.to_k.weight"),
                                    format!("{prefix}.attn.to_v.weight"),
                                ],
                            )?);
                            continue;
                        }
                        "txt_attn.qkv.weight" => {
                            canonical.extend(split_flux2_qkv(
                                tensor,
                                [
                                    format!("{prefix}.attn.add_q_proj.weight"),
                                    format!("{prefix}.attn.add_k_proj.weight"),
                                    format!("{prefix}.attn.add_v_proj.weight"),
                                ],
                            )?);
                            continue;
                        }
                        "img_attn.proj.weight" => format!("{prefix}.attn.to_out.0.weight"),
                        "txt_attn.proj.weight" => format!("{prefix}.attn.to_add_out.weight"),
                        "img_attn.norm.query_norm.scale" => {
                            format!("{prefix}.attn.norm_q.weight")
                        }
                        "img_attn.norm.key_norm.scale" => {
                            format!("{prefix}.attn.norm_k.weight")
                        }
                        "txt_attn.norm.query_norm.scale" => {
                            format!("{prefix}.attn.norm_added_q.weight")
                        }
                        "txt_attn.norm.key_norm.scale" => {
                            format!("{prefix}.attn.norm_added_k.weight")
                        }
                        "img_mlp.0.weight" => format!("{prefix}.ff.linear_in.weight"),
                        "img_mlp.2.weight" => format!("{prefix}.ff.linear_out.weight"),
                        "txt_mlp.0.weight" => format!("{prefix}.ff_context.linear_in.weight"),
                        "txt_mlp.2.weight" => format!("{prefix}.ff_context.linear_out.weight"),
                        _ => anyhow::bail!("unsupported FLUX.2 native tensor {name:?}"),
                    }
                } else if let Some((index, suffix)) =
                    flux2_native_block_suffix(name, "single_blocks.")
                {
                    let prefix = format!("single_transformer_blocks.{index}.attn");
                    match suffix {
                        "linear1.weight" => format!("{prefix}.to_qkv_mlp_proj.weight"),
                        "linear2.weight" => format!("{prefix}.to_out.weight"),
                        "norm.query_norm.scale" => format!("{prefix}.norm_q.weight"),
                        "norm.key_norm.scale" => format!("{prefix}.norm_k.weight"),
                        _ => anyhow::bail!("unsupported FLUX.2 native tensor {name:?}"),
                    }
                } else {
                    anyhow::bail!("unsupported FLUX.2 native tensor {name:?}")
                }
            }
        };
        tensor.name = mapped;
        canonical.push(tensor);
    }
    canonical.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(canonical)
}

fn flux2_native_block_suffix<'a>(name: &'a str, prefix: &str) -> Option<(&'a str, &'a str)> {
    let rest = name.strip_prefix(prefix)?;
    let (index, suffix) = rest.split_once('.')?;
    index.parse::<u32>().ok()?;
    Some((index, suffix))
}

fn huggingface_snapshot_revision(path: &Path) -> Option<String> {
    let mut components = path.components();
    while let Some(component) = components.next() {
        if component.as_os_str() == "snapshots" {
            return components
                .next()
                .and_then(|revision| revision.as_os_str().to_str())
                .map(str::to_string);
        }
    }
    None
}

fn import_single_file_checkpoint_to_hfq(
    source: PathBuf,
    output: PathBuf,
    model_name: Option<String>,
    max_batch: u32,
    scheduler_config: Option<&Path>,
) -> anyhow::Result<DiffusionModelSummary> {
    let parsed_safetensors = source
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("safetensors"));
    let tensors = if parsed_safetensors {
        parse_safetensors_state_dict(&source).unwrap_or_default()
    } else {
        Vec::new()
    };
    let mut entries = Vec::new();
    let mut components = BTreeMap::<String, DiffusionComponentMetadata>::new();
    let mut tokenizer_entries = Vec::new();
    let mut tokenizer_2_entries = Vec::new();
    let pipeline_class = infer_single_file_pipeline_class(&tensors);
    let latent_channels = infer_single_file_latent_channels(&tensors);

    if tensors.is_empty() {
        push_import_file_entry(
            &mut entries,
            "checkpoint/source_weights",
            QT_DIFFUSION_SOURCE_WEIGHTS,
            source.clone(),
        )?;
        components.insert(
            "checkpoint".to_string(),
            DiffusionComponentMetadata {
                class_name: Some("SingleFileCheckpoint".to_string()),
                config_entry: None,
                weight_entries: vec!["checkpoint/source_weights".to_string()],
                tensor_roles: Vec::new(),
            },
        );
    } else {
        for tensor in tensors {
            let component = single_file_tensor_component(&tensor.name);
            if let Some(converted) = openclip_text_entries(&tensor)? {
                let metadata = components.entry(component.to_string()).or_insert_with(|| {
                    DiffusionComponentMetadata {
                        class_name: Some(single_file_component_class_name(component).to_string()),
                        config_entry: None,
                        weight_entries: Vec::new(),
                        tensor_roles: Vec::new(),
                    }
                });
                for entry in converted {
                    metadata.tensor_roles.push(DiffusionTensorRole {
                        role: tensor.name.clone(),
                        entry: entry.name.clone(),
                        dtype: tensor.dtype.clone(),
                        quant_format: None,
                    });
                    metadata.weight_entries.push(entry.name.clone());
                    entries.push(entry);
                }
                continue;
            }
            // A tensor with a native name is stored once, under it; only the
            // unmapped ones keep their checkpoint name (a second copy doubled
            // the artifact).
            let entry_name = native_entry_for_single_file_tensor(&tensor.name)
                .unwrap_or_else(|| format!("{component}/checkpoint_tensors/{}", tensor.name));
            let metadata = components.entry(component.to_string()).or_insert_with(|| {
                DiffusionComponentMetadata {
                    class_name: Some(single_file_component_class_name(component).to_string()),
                    config_entry: None,
                    weight_entries: Vec::new(),
                    tensor_roles: Vec::new(),
                }
            });
            metadata.tensor_roles.push(DiffusionTensorRole {
                role: tensor.name.clone(),
                entry: entry_name.clone(),
                dtype: tensor.dtype.clone(),
                quant_format: None,
            });
            metadata.weight_entries.push(entry_name.clone());
            entries.push(DiffusionImportEntry {
                name: entry_name,
                quant_type: tensor.quant_type,
                shape: tensor.shape,
                group_size: 0,
                source: DiffusionImportSource::FileSlice {
                    path: tensor.source_path,
                    offset: tensor.data_offset,
                    len: tensor.data_len,
                },
            });
        }
        flatten_vae_attention_convs(&mut entries);
    }

    let scheduler_config = scheduler_config.map(read_json).transpose()?;
    add_single_file_generated_configs(
        &mut entries,
        &mut components,
        &pipeline_class,
        scheduler_config,
    )?;
    add_single_file_tokenizer_sidecars(
        &source,
        &mut entries,
        &mut tokenizer_entries,
        &mut tokenizer_2_entries,
    )?;

    let model_name = model_name
        .or_else(|| {
            source
                .file_stem()
                .and_then(|name| name.to_str())
                .map(str::to_string)
        })
        .unwrap_or_else(|| "diffusion-checkpoint".to_string());
    let metadata = DiffusionHfqMetadata {
        artifact_kind: DIFFUSION_ARTIFACT_KIND.to_string(),
        schema_version: DIFFUSION_SCHEMA_VERSION,
        pipeline: DiffusionPipelineMetadata {
            class_name: pipeline_class,
            source: source.to_string_lossy().into_owned(),
            model_name,
            latent_channels,
            latent_height: None,
            latent_width: None,
            supported_widths: Vec::new(),
            supported_heights: Vec::new(),
            ..DiffusionPipelineMetadata::default()
        },
        tokenizer: DiffusionTokenizerMetadata {
            kind: "clip-bpe".to_string(),
            max_length: Some(77),
            entries: tokenizer_entries,
        },
        tokenizer_2: (!tokenizer_2_entries.is_empty()).then_some(DiffusionTokenizerMetadata {
            kind: "clip-bpe".to_string(),
            max_length: Some(77),
            entries: tokenizer_2_entries,
        }),
        batch: DiffusionBatchMetadata {
            max_batch: max_batch.max(1),
            batched_runtime: true,
        },
        quantization: DiffusionQuantizationMetadata::default(),
        components,
    };
    let metadata_json = serde_json::to_string_pretty(&metadata)?;
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    write_import_entries_to_hfq(&output, &metadata_json, &entries)?;
    inspect_hfq(output).map_err(anyhow::Error::from)
}

fn add_single_file_generated_configs(
    entries: &mut Vec<DiffusionImportEntry>,
    components: &mut BTreeMap<String, DiffusionComponentMetadata>,
    pipeline_class: &str,
    // A single file does not say how it was trained (v-prediction fine-tunes
    // keep SDXL's epsilon metadata), so the operator can name the scheduler.
    scheduler_config: Option<serde_json::Value>,
) -> anyhow::Result<()> {
    let is_sdxl = pipeline_class == "StableDiffusionXLPipeline";
    if components.contains_key("unet") {
        push_single_file_component_config(
            entries,
            components,
            "unet",
            "config.json",
            if is_sdxl {
                json!({
                    "_class_name": "UNet2DConditionModel",
                    "sample_size": 128,
                    "in_channels": 4,
                    "out_channels": 4,
                    "cross_attention_dim": 2048,
                    "attention_head_dim": [5, 10, 20],
                    "block_out_channels": [320, 640, 1280],
                    "down_block_types": ["DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"],
                    "up_block_types": ["CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"],
                    "layers_per_block": 2,
                    "norm_num_groups": 32,
                    "norm_eps": 1e-5,
                    "center_input_sample": false,
                    "flip_sin_to_cos": true,
                    "freq_shift": 0,
                    "addition_embed_type": "text_time",
                    "addition_time_embed_dim": 256,
                    "projection_class_embeddings_input_dim": 2816
                })
            } else {
                json!({
                    "_class_name": "UNet2DConditionModel",
                    "sample_size": 64,
                    "in_channels": 4,
                    "out_channels": 4,
                    "cross_attention_dim": 768,
                    "attention_head_dim": 8,
                    "block_out_channels": [320, 640, 1280, 1280],
                    "down_block_types": ["CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "DownBlock2D"],
                    "up_block_types": ["UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D"],
                    "layers_per_block": 2,
                    "norm_num_groups": 32,
                    "norm_eps": 1e-5,
                    "center_input_sample": false,
                    "flip_sin_to_cos": true,
                    "freq_shift": 0
                })
            },
        )?;
    }
    if components.contains_key("vae") {
        push_single_file_component_config(
            entries,
            components,
            "vae",
            "config.json",
            json!({
                "_class_name": "AutoencoderKL",
                "latent_channels": 4,
                "scaling_factor": if is_sdxl { 0.13025 } else { 0.18215 },
                "block_out_channels": [128, 256, 512, 512],
                "down_block_types": ["DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D"],
                "up_block_types": ["UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D"],
                "norm_num_groups": 32,
                "norm_eps": 1e-6
            }),
        )?;
    }
    if components.contains_key("text_encoder") {
        push_single_file_component_config(
            entries,
            components,
            "text_encoder",
            "config.json",
            json!({
                "_class_name": "CLIPTextModel",
                "hidden_size": 768,
                "intermediate_size": 3072,
                "num_hidden_layers": 12,
                "num_attention_heads": 12,
                "max_position_embeddings": 77,
                "vocab_size": 49408
            }),
        )?;
    }
    if components.contains_key("text_encoder_2") {
        push_single_file_component_config(
            entries,
            components,
            "text_encoder_2",
            "config.json",
            json!({
                "_class_name": "CLIPTextModelWithProjection",
                "hidden_size": 1280,
                "intermediate_size": 5120,
                "num_hidden_layers": 32,
                "num_attention_heads": 20,
                "hidden_act": "gelu",
                "max_position_embeddings": 77,
                "vocab_size": 49408
            }),
        )?;
    }
    push_single_file_component_config(
        entries,
        components,
        "scheduler",
        "scheduler_config.json",
        scheduler_config.unwrap_or_else(|| {
            json!({
                "_class_name": "EulerDiscreteScheduler",
                "beta_start": 0.00085,
                "beta_end": 0.012,
                "beta_schedule": "scaled_linear",
                "num_train_timesteps": 1000,
                "prediction_type": "epsilon",
                "timestep_spacing": "linspace",
                "steps_offset": 1
            })
        }),
    )?;
    Ok(())
}

fn push_single_file_component_config(
    entries: &mut Vec<DiffusionImportEntry>,
    components: &mut BTreeMap<String, DiffusionComponentMetadata>,
    component: &str,
    config_name: &str,
    config: Value,
) -> anyhow::Result<()> {
    let entry_name = format!("{component}/{config_name}");
    let data = serde_json::to_vec_pretty(&config)?;
    push_import_inline_entry(entries, &entry_name, QT_DIFFUSION_JSON, data);
    let metadata = components.entry(component.to_string()).or_default();
    metadata.class_name = config
        .get("_class_name")
        .and_then(Value::as_str)
        .map(str::to_string);
    metadata.config_entry = Some(entry_name);
    Ok(())
}

fn add_single_file_tokenizer_sidecars(
    source: &Path,
    entries: &mut Vec<DiffusionImportEntry>,
    tokenizer_entries: &mut Vec<String>,
    tokenizer_2_entries: &mut Vec<String>,
) -> anyhow::Result<()> {
    let Some(parent) = source.parent() else {
        return Ok(());
    };
    add_single_file_tokenizer_sidecar(parent, "tokenizer", entries, tokenizer_entries)?;
    add_single_file_tokenizer_sidecar(parent, "tokenizer_2", entries, tokenizer_2_entries)?;
    Ok(())
}

fn add_single_file_tokenizer_sidecar(
    parent: &Path,
    sidecar_dir: &str,
    entries: &mut Vec<DiffusionImportEntry>,
    tokenizer_entries: &mut Vec<String>,
) -> anyhow::Result<()> {
    for name in [
        "vocab.json",
        "merges.txt",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ] {
        let path = parent.join(sidecar_dir).join(name);
        if path.is_file() {
            let entry_name = format!("{sidecar_dir}/{name}");
            push_import_file_entry(entries, &entry_name, QT_DIFFUSION_TOKENIZER, path)?;
            tokenizer_entries.push(entry_name);
        }
    }
    Ok(())
}

fn infer_single_file_pipeline_class(tensors: &[SafetensorsTensorEntry]) -> String {
    if tensors.iter().any(|tensor| {
        tensor.name.starts_with("conditioner.embedders.1.")
            || tensor.name.starts_with("conditioner.embedders.0.model.")
    }) {
        "StableDiffusionXLPipeline".to_string()
    } else {
        "StableDiffusionPipeline".to_string()
    }
}

fn infer_single_file_latent_channels(tensors: &[SafetensorsTensorEntry]) -> Option<u32> {
    tensors
        .iter()
        .find(|tensor| {
            (tensor.name == "model.diffusion_model.input_blocks.0.0.weight"
                || tensor.name == "diffusion_model.input_blocks.0.0.weight"
                || tensor.name == "conv_in.weight")
                && tensor.shape.len() == 4
                && tensor.shape[1] > 0
        })
        .map(|tensor| tensor.shape[1])
}

fn single_file_tensor_component(name: &str) -> &'static str {
    if name.starts_with("model.diffusion_model.") || name.starts_with("diffusion_model.") {
        "unet"
    } else if name.starts_with("first_stage_model.") {
        "vae"
    } else if name.starts_with("cond_stage_model.") || name.starts_with("conditioner.embedders.0.")
    {
        "text_encoder"
    } else if name.starts_with("conditioner.embedders.1.") {
        "text_encoder_2"
    } else {
        "checkpoint"
    }
}

fn single_file_component_class_name(component: &str) -> &'static str {
    match component {
        "unet" => "UNet2DConditionModel",
        "vae" => "AutoencoderKL",
        "text_encoder" => "CLIPTextModel",
        "text_encoder_2" => "CLIPTextModelWithProjection",
        _ => "SingleFileCheckpoint",
    }
}

/// LDM VAE attention projections are 1x1 convs; the runtime wants matrices.
fn flatten_vae_attention_convs(entries: &mut [DiffusionImportEntry]) {
    for entry in entries {
        if entry.name.starts_with("vae/tensors/")
            && entry.name.contains(".attentions.")
            && entry.shape.len() == 4
            && entry.shape.ends_with(&[1, 1])
        {
            entry.shape.truncate(2);
        }
    }
}

/// SDXL's second text encoder stored in OpenCLIP layout (`transformer.resblocks`,
/// fused `in_proj`), as HF `CLIPTextModelWithProjection` entries. `None` for any
/// other tensor. The fused q/k/v rows are byte sub-ranges; `text_projection`
/// (`x @ P` in OpenCLIP, a Linear weight `P^T` in HF) is transposed.
fn openclip_text_entries(
    tensor: &SafetensorsTensorEntry,
) -> anyhow::Result<Option<Vec<DiffusionImportEntry>>> {
    let Some(rest) = tensor.name.strip_prefix("conditioner.embedders.1.model.") else {
        return Ok(None);
    };
    let entry = |name: String, shape: Vec<u32>, skip: u64, len: u64| DiffusionImportEntry {
        name: format!("text_encoder_2/tensors/{name}"),
        quant_type: tensor.quant_type,
        shape,
        group_size: 0,
        source: DiffusionImportSource::FileSlice {
            path: tensor.source_path.clone(),
            offset: tensor.data_offset + skip,
            len,
        },
    };
    let whole = |name: &str| {
        Ok(Some(vec![entry(
            name.to_string(),
            tensor.shape.clone(),
            0,
            tensor.data_len,
        )]))
    };
    match rest {
        "token_embedding.weight" => return whole("text_model.embeddings.token_embedding.weight"),
        "positional_embedding" => return whole("text_model.embeddings.position_embedding.weight"),
        "ln_final.weight" => return whole("text_model.final_layer_norm.weight"),
        "ln_final.bias" => return whole("text_model.final_layer_norm.bias"),
        "text_projection" => {
            let [rows, cols] = tensor.shape[..] else {
                anyhow::bail!("OpenCLIP text_projection shape {:?}", tensor.shape);
            };
            let (rows, cols) = (rows as usize, cols as usize);
            let width = (tensor.data_len as usize) / (rows * cols).max(1);
            let mut source = vec![0u8; tensor.data_len as usize];
            let mut file = std::fs::File::open(&tensor.source_path)?;
            std::io::Seek::seek(&mut file, std::io::SeekFrom::Start(tensor.data_offset))?;
            std::io::Read::read_exact(&mut file, &mut source)?;
            let mut transposed = vec![0u8; source.len()];
            for r in 0..rows {
                for c in 0..cols {
                    let (from, to) = ((r * cols + c) * width, (c * rows + r) * width);
                    transposed[to..to + width].copy_from_slice(&source[from..from + width]);
                }
            }
            return Ok(Some(vec![DiffusionImportEntry {
                name: "text_encoder_2/tensors/text_projection.weight".to_string(),
                quant_type: tensor.quant_type,
                shape: vec![cols as u32, rows as u32],
                group_size: 0,
                source: DiffusionImportSource::Inline(transposed),
            }]));
        }
        _ => {}
    }
    let Some(block) = rest.strip_prefix("transformer.resblocks.") else {
        return Ok(None);
    };
    let Some((layer, part)) = block.split_once('.') else {
        return Ok(None);
    };
    let layer = format!("text_model.encoder.layers.{layer}");
    let mapped = match part {
        "ln_1.weight" => "layer_norm1.weight",
        "ln_1.bias" => "layer_norm1.bias",
        "ln_2.weight" => "layer_norm2.weight",
        "ln_2.bias" => "layer_norm2.bias",
        "attn.out_proj.weight" => "self_attn.out_proj.weight",
        "attn.out_proj.bias" => "self_attn.out_proj.bias",
        "mlp.c_fc.weight" => "mlp.fc1.weight",
        "mlp.c_fc.bias" => "mlp.fc1.bias",
        "mlp.c_proj.weight" => "mlp.fc2.weight",
        "mlp.c_proj.bias" => "mlp.fc2.bias",
        "attn.in_proj_weight" | "attn.in_proj_bias" => {
            let suffix = if part.ends_with("weight") {
                "weight"
            } else {
                "bias"
            };
            let mut shape = tensor.shape.clone();
            if shape.first().is_none_or(|rows| rows % 3 != 0) {
                anyhow::bail!("OpenCLIP {} shape {:?}", tensor.name, tensor.shape);
            }
            shape[0] /= 3;
            let third = tensor.data_len / 3;
            return Ok(Some(
                ["q_proj", "k_proj", "v_proj"]
                    .iter()
                    .enumerate()
                    .map(|(i, proj)| {
                        entry(
                            format!("{layer}.self_attn.{proj}.{suffix}"),
                            shape.clone(),
                            i as u64 * third,
                            third,
                        )
                    })
                    .collect(),
            ));
        }
        _ => return Ok(None),
    };
    whole(&format!("{layer}.{mapped}"))
}

fn native_entry_for_single_file_tensor(name: &str) -> Option<String> {
    if let Some(rest) = name.strip_prefix("first_stage_model.") {
        let mapped = ldm_vae_native_tensor_name(rest).unwrap_or_else(|| rest.to_string());
        return Some(format!("vae/tensors/{mapped}"));
    }
    if let Some(rest) = name.strip_prefix("cond_stage_model.transformer.") {
        return Some(format!("text_encoder/tensors/{rest}"));
    }
    if let Some(rest) = name.strip_prefix("conditioner.embedders.0.transformer.") {
        return Some(format!("text_encoder/tensors/{rest}"));
    }
    if let Some(rest) = name.strip_prefix("conditioner.embedders.1.model.") {
        return Some(format!("text_encoder_2/tensors/{rest}"));
    }
    let unet_name = name
        .strip_prefix("model.diffusion_model.")
        .or_else(|| name.strip_prefix("diffusion_model."))?;
    ldm_unet_native_tensor_name(unet_name).map(|mapped| format!("unet/tensors/{mapped}"))
}

pub fn ldm_vae_native_tensor_name(name: &str) -> Option<String> {
    if let Some(rest) = name.strip_prefix("encoder.down.") {
        return ldm_vae_encoder_down_tensor_name(rest);
    }
    if let Some(rest) = name.strip_prefix("encoder.mid.") {
        return ldm_vae_mid_tensor_name("encoder", rest);
    }
    if let Some(rest) = name.strip_prefix("decoder.mid.") {
        return ldm_vae_mid_tensor_name("decoder", rest);
    }
    if let Some(rest) = name.strip_prefix("decoder.up.") {
        return ldm_vae_decoder_up_tensor_name(rest);
    }
    let mapped = match name {
        "encoder.norm_out.weight" => "encoder.conv_norm_out.weight",
        "encoder.norm_out.bias" => "encoder.conv_norm_out.bias",
        "decoder.norm_out.weight" => "decoder.conv_norm_out.weight",
        "decoder.norm_out.bias" => "decoder.conv_norm_out.bias",
        _ => return None,
    };
    Some(mapped.to_string())
}

fn ldm_vae_encoder_down_tensor_name(rest: &str) -> Option<String> {
    let (block_idx, rest) = split_usize_prefix(rest)?;
    if let Some(rest) = rest.strip_prefix("block.") {
        let (layer_idx, rest) = split_usize_prefix(rest)?;
        return map_ldm_vae_resnet_suffix(rest)
            .map(|suffix| format!("encoder.down_blocks.{block_idx}.resnets.{layer_idx}.{suffix}"));
    }
    rest.strip_prefix("downsample.conv.")
        .map(|suffix| format!("encoder.down_blocks.{block_idx}.downsamplers.0.conv.{suffix}"))
}

fn ldm_vae_decoder_up_tensor_name(rest: &str) -> Option<String> {
    const STANDARD_LDM_VAE_MAX_LEVEL: usize = 3;
    let (ldm_block_idx, rest) = split_usize_prefix(rest)?;
    let block_idx = STANDARD_LDM_VAE_MAX_LEVEL.checked_sub(ldm_block_idx)?;
    if let Some(rest) = rest.strip_prefix("block.") {
        let (layer_idx, rest) = split_usize_prefix(rest)?;
        return map_ldm_vae_resnet_suffix(rest)
            .map(|suffix| format!("decoder.up_blocks.{block_idx}.resnets.{layer_idx}.{suffix}"));
    }
    rest.strip_prefix("upsample.conv.")
        .map(|suffix| format!("decoder.up_blocks.{block_idx}.upsamplers.0.conv.{suffix}"))
}

fn ldm_vae_mid_tensor_name(side: &str, rest: &str) -> Option<String> {
    if let Some(rest) = rest.strip_prefix("block_1.") {
        return map_ldm_vae_resnet_suffix(rest)
            .map(|suffix| format!("{side}.mid_block.resnets.0.{suffix}"));
    }
    if let Some(rest) = rest.strip_prefix("attn_1.") {
        return map_ldm_vae_attention_suffix(rest)
            .map(|suffix| format!("{side}.mid_block.attentions.0.{suffix}"));
    }
    if let Some(rest) = rest.strip_prefix("block_2.") {
        return map_ldm_vae_resnet_suffix(rest)
            .map(|suffix| format!("{side}.mid_block.resnets.1.{suffix}"));
    }
    None
}

fn map_ldm_vae_resnet_suffix(rest: &str) -> Option<String> {
    let mapped = match rest {
        "norm1.weight" => "norm1.weight",
        "norm1.bias" => "norm1.bias",
        "conv1.weight" => "conv1.weight",
        "conv1.bias" => "conv1.bias",
        "norm2.weight" => "norm2.weight",
        "norm2.bias" => "norm2.bias",
        "conv2.weight" => "conv2.weight",
        "conv2.bias" => "conv2.bias",
        "nin_shortcut.weight" => "conv_shortcut.weight",
        "nin_shortcut.bias" => "conv_shortcut.bias",
        _ => return None,
    };
    Some(mapped.to_string())
}

fn map_ldm_vae_attention_suffix(rest: &str) -> Option<String> {
    let mapped = match rest {
        "norm.weight" => "group_norm.weight",
        "norm.bias" => "group_norm.bias",
        "q.weight" => "to_q.weight",
        "q.bias" => "to_q.bias",
        "k.weight" => "to_k.weight",
        "k.bias" => "to_k.bias",
        "v.weight" => "to_v.weight",
        "v.bias" => "to_v.bias",
        "proj_out.weight" => "to_out.0.weight",
        "proj_out.bias" => "to_out.0.bias",
        _ => return None,
    };
    Some(mapped.to_string())
}

pub fn ldm_unet_native_tensor_name(name: &str) -> Option<String> {
    let mapped = match name {
        "input_blocks.0.0.weight" => return Some("conv_in.weight".to_string()),
        "input_blocks.0.0.bias" => return Some("conv_in.bias".to_string()),
        "time_embed.0.weight" => return Some("time_embedding.linear_1.weight".to_string()),
        "time_embed.0.bias" => return Some("time_embedding.linear_1.bias".to_string()),
        "time_embed.2.weight" => return Some("time_embedding.linear_2.weight".to_string()),
        "time_embed.2.bias" => return Some("time_embedding.linear_2.bias".to_string()),
        // SDXL's text_time addition embedding.
        "label_emb.0.0.weight" => return Some("add_embedding.linear_1.weight".to_string()),
        "label_emb.0.0.bias" => return Some("add_embedding.linear_1.bias".to_string()),
        "label_emb.0.2.weight" => return Some("add_embedding.linear_2.weight".to_string()),
        "label_emb.0.2.bias" => return Some("add_embedding.linear_2.bias".to_string()),
        "out.0.weight" => return Some("conv_norm_out.weight".to_string()),
        "out.0.bias" => return Some("conv_norm_out.bias".to_string()),
        "out.2.weight" => return Some("conv_out.weight".to_string()),
        "out.2.bias" => return Some("conv_out.bias".to_string()),
        _ => name,
    };
    ldm_input_block_native_tensor_name(mapped)
        .or_else(|| ldm_middle_block_native_tensor_name(mapped))
        .or_else(|| ldm_output_block_native_tensor_name(mapped))
}

fn ldm_input_block_native_tensor_name(name: &str) -> Option<String> {
    let rest = name.strip_prefix("input_blocks.")?;
    let (block_idx, rest) = split_usize_prefix(rest)?;
    if block_idx == 0 {
        return None;
    }
    if [3, 6, 9].contains(&block_idx) {
        let down_block = (block_idx / 3).saturating_sub(1);
        let sampler_rest = rest
            .strip_prefix("0.op.")
            .or_else(|| rest.strip_prefix("0.conv."))?;
        return Some(format!(
            "down_blocks.{down_block}.downsamplers.0.conv.{sampler_rest}"
        ));
    }
    let down_block = (block_idx - 1) / 3;
    let layer_idx = (block_idx - 1) % 3;
    if layer_idx >= 2 {
        return None;
    }
    let (submodule_idx, rest) = split_usize_prefix(rest)?;
    match submodule_idx {
        0 => map_ldm_resnet_suffix(rest)
            .map(|suffix| format!("down_blocks.{down_block}.resnets.{layer_idx}.{suffix}")),
        1 => Some(format!(
            "down_blocks.{down_block}.attentions.{layer_idx}.{rest}"
        )),
        _ => None,
    }
}

fn ldm_middle_block_native_tensor_name(name: &str) -> Option<String> {
    let rest = name.strip_prefix("middle_block.")?;
    let (block_idx, rest) = split_usize_prefix(rest)?;
    match block_idx {
        0 => map_ldm_resnet_suffix(rest).map(|suffix| format!("mid_block.resnets.0.{suffix}")),
        1 => Some(format!("mid_block.attentions.0.{rest}")),
        2 => map_ldm_resnet_suffix(rest).map(|suffix| format!("mid_block.resnets.1.{suffix}")),
        _ => None,
    }
}

fn ldm_output_block_native_tensor_name(name: &str) -> Option<String> {
    let rest = name.strip_prefix("output_blocks.")?;
    let (block_idx, rest) = split_usize_prefix(rest)?;
    let up_block = block_idx / 3;
    let layer_idx = block_idx % 3;
    let (submodule_idx, rest) = split_usize_prefix(rest)?;
    if layer_idx == 2 {
        if let Some(sampler_rest) = rest
            .strip_prefix("op.")
            .or_else(|| rest.strip_prefix("conv."))
        {
            return Some(format!(
                "up_blocks.{up_block}.upsamplers.0.conv.{sampler_rest}"
            ));
        }
    }
    match submodule_idx {
        0 => map_ldm_resnet_suffix(rest)
            .map(|suffix| format!("up_blocks.{up_block}.resnets.{layer_idx}.{suffix}")),
        1 => Some(format!(
            "up_blocks.{up_block}.attentions.{layer_idx}.{rest}"
        )),
        2 if layer_idx == 2 => rest
            .strip_prefix("op.")
            .or_else(|| rest.strip_prefix("conv."))
            .map(|sampler_rest| format!("up_blocks.{up_block}.upsamplers.0.conv.{sampler_rest}")),
        _ => None,
    }
}

fn map_ldm_resnet_suffix(rest: &str) -> Option<String> {
    let mapped = match rest {
        "in_layers.0.weight" => "norm1.weight",
        "in_layers.0.bias" => "norm1.bias",
        "in_layers.2.weight" => "conv1.weight",
        "in_layers.2.bias" => "conv1.bias",
        "emb_layers.1.weight" => "time_emb_proj.weight",
        "emb_layers.1.bias" => "time_emb_proj.bias",
        "out_layers.0.weight" => "norm2.weight",
        "out_layers.0.bias" => "norm2.bias",
        "out_layers.3.weight" => "conv2.weight",
        "out_layers.3.bias" => "conv2.bias",
        "skip_connection.weight" => "conv_shortcut.weight",
        "skip_connection.bias" => "conv_shortcut.bias",
        _ => return None,
    };
    Some(mapped.to_string())
}

fn split_usize_prefix(value: &str) -> Option<(usize, &str)> {
    let (head, tail) = value.split_once('.')?;
    Some((head.parse().ok()?, tail))
}

/// Describe a Diffusers tokenizer directory: `(kind, max_length)`.
///
/// `kind` is a coarse family tag the runtime uses to pick a tokenizer backend
/// (`clip-bpe` for CLIP, `qwen2-bpe` for the Qwen2 fast tokenizer that packs its
/// vocab/merges into `tokenizer.json`). `max_length` is the tokenizer's declared
/// `model_max_length` (the conditioning path may cap lower). Missing or
/// unreadable configs fall back to the CLIP defaults (`clip-bpe`, 77).
fn tokenizer_descriptor(dir: &Path) -> (String, Option<u32>) {
    let config = read_json(dir.join("tokenizer_config.json")).unwrap_or_else(|_| json!({}));
    let class = config
        .get("tokenizer_class")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let kind = if class.contains("Qwen") {
        "qwen2-bpe"
    } else if class.contains("CLIP") || class.is_empty() {
        "clip-bpe"
    } else if class.contains("Llama") || class.contains("T5") {
        "sentencepiece"
    } else {
        "bpe"
    }
    .to_string();
    let max_length = config
        .get("model_max_length")
        .and_then(Value::as_u64)
        .filter(|&value| value > 0 && value <= 10_000_000)
        .map(|value| value as u32)
        .or(Some(77));
    (kind, max_length)
}

fn model_component_dir(source: &Path, model_index: &Value, component: &str) -> PathBuf {
    model_index
        .get(component)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .map(|value| source.join(value))
        .unwrap_or_else(|| source.join(component))
}

/// FLUX.3 minus the reference-image (`image_cond`) stream, used only for edits.
fn flux3_transformer_tensor_name(name: &str) -> Option<String> {
    (!name.contains(".image_cond.")).then(|| name.to_string())
}

/// A BFL autoencoder (`ae.safetensors`): LDM names, the quant convs inside the
/// encoder/decoder, and the latent BatchNorm statistics.
fn bfl_vae_tensor_name(name: &str) -> Option<String> {
    let mapped = match name {
        "encoder.quant_conv.weight" => "quant_conv.weight",
        "encoder.quant_conv.bias" => "quant_conv.bias",
        "decoder.post_quant_conv.weight" => "post_quant_conv.weight",
        "decoder.post_quant_conv.bias" => "post_quant_conv.bias",
        "bn.num_batches_tracked" => return None,
        _ => return Some(ldm_vae_native_tensor_name(name).unwrap_or_else(|| name.to_string())),
    };
    Some(mapped.to_string())
}

fn flux2_transformer_tensor_name(name: &str) -> Option<String> {
    Some(name.strip_prefix("backbone.").unwrap_or(name).to_string())
}

/// Qwen2.5-VL / Qwen3-VL: the text tower plus the vision tower an edit (or
/// Qwen-Image-2.1 reference) pipeline encodes its pictures with. Only the
/// generation head is dropped.
fn qwen25_vl_tensor_name(name: &str) -> Option<String> {
    if name.starts_with("visual.") {
        return Some(name.to_string());
    }
    if let Some(rest) = name.strip_prefix("model.visual.") {
        return Some(format!("visual.{rest}"));
    }
    qwen3_text_tensor_name(name)
}

/// A `tokenizer.json` for a byte-level BPE tokenizer shipped only as
/// `vocab.json` + `merges.txt` (Qwen-Image), which is all the runtime reads.
fn bpe_tokenizer_json(dir: &Path) -> anyhow::Result<Vec<u8>> {
    let vocab = read_json(dir.join("vocab.json"))?;
    let merges: Vec<String> = fs::read_to_string(dir.join("merges.txt"))?
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with("#version"))
        .map(str::to_string)
        .collect();
    let config = read_json(dir.join("tokenizer_config.json")).unwrap_or_else(|_| json!({}));
    let added: Vec<Value> = config
        .get("added_tokens_decoder")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .map(|(id, token)| {
            Ok(json!({
                "id": id.parse::<u32>()?,
                "content": token["content"],
                "special": token["special"],
            }))
        })
        .collect::<anyhow::Result<_>>()?;
    Ok(serde_json::to_vec(&json!({
        "added_tokens": added,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false},
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
    }))?)
}

fn qwen3_text_tensor_name(name: &str) -> Option<String> {
    if let Some(name) = name.strip_prefix("model.language_model.") {
        return Some(format!("language_model.{name}"));
    }
    if let Some(name) = name.strip_prefix("language_model.") {
        return Some(format!("language_model.{name}"));
    }
    if let Some(name) = name.strip_prefix("model.") {
        if name.starts_with("embed_tokens.")
            || name.starts_with("layers.")
            || name.starts_with("norm.")
        {
            return Some(format!("language_model.{name}"));
        }
    }
    // The image pipeline only needs the causal text tower. In particular, omit
    // Qwen3-VL visual weights and the tied generation head from the HFQ artifact.
    None
}

#[derive(Debug, Clone, PartialEq)]
struct SeFiImportConfig {
    transformer_scale: String,
    semantic_channels: u32,
    texture_channels: u32,
    delta_t: f32,
}

fn read_sefi_import_config(path: &Path) -> anyhow::Result<SeFiImportConfig> {
    let text = fs::read_to_string(path)?;
    let scalar = |key: &str| -> Option<String> {
        text.lines().find_map(|line| {
            let line = line.trim();
            let (found, value) = line.split_once(':')?;
            (found.trim() == key).then(|| value.trim().trim_matches('"').to_string())
        })
    };
    let transformer_scale = scalar("transformer_scale")
        .ok_or_else(|| anyhow::anyhow!("SeFi config is missing model.transformer_scale"))?;
    let semantic_channels = scalar("semantic_channels")
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| anyhow::anyhow!("SeFi config is missing model.semantic_channels"))?;
    let delta_t_min: f32 = scalar("delta_t_min")
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| anyhow::anyhow!("SeFi config is missing training.sefi.delta_t_min"))?;
    let delta_t: f32 = scalar("delta_t_max")
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| anyhow::anyhow!("SeFi config is missing training.sefi.delta_t_max"))?;
    if (delta_t_min - delta_t).abs() > f32::EPSILON {
        anyhow::bail!(
            "SeFi inference requires a fixed delta_t for canonical metadata; training range is [{delta_t_min}, {delta_t}]"
        );
    }
    let vae = read_json(
        path.parent()
            .unwrap_or_else(|| Path::new("."))
            .join("vae/config.json"),
    )?;
    let latent_channels = vae
        .get("latent_channels")
        .and_then(Value::as_u64)
        .ok_or_else(|| anyhow::anyhow!("SeFi VAE config is missing latent_channels"))?;
    let patch_size = vae
        .get("patch_size")
        .and_then(Value::as_array)
        .map(|values| values.iter().filter_map(Value::as_u64).product::<u64>())
        .filter(|value| *value > 0)
        .unwrap_or(1);
    let texture_channels = latent_channels
        .checked_mul(patch_size)
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| anyhow::anyhow!("SeFi texture channel count overflows u32"))?;
    Ok(SeFiImportConfig {
        transformer_scale,
        semantic_channels,
        texture_channels,
        delta_t,
    })
}

fn apply_sefi_transformer_overrides(
    config: &mut Value,
    sefi: &SeFiImportConfig,
) -> anyhow::Result<()> {
    let (heads, double_layers, single_layers, joint_attention_dim) =
        match sefi.transformer_scale.as_str() {
            "2b" => (20, 4, 16, 6144),
            other => anyhow::bail!("unsupported SeFi transformer_scale {other:?}"),
        };
    let total_channels = sefi
        .semantic_channels
        .checked_add(sefi.texture_channels)
        .ok_or_else(|| anyhow::anyhow!("SeFi total channel count overflows u32"))?;
    let object = config
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("SeFi transformer config is not a JSON object"))?;
    object.insert("in_channels".into(), json!(total_channels));
    object.insert("out_channels".into(), json!(total_channels));
    object.insert("num_attention_heads".into(), json!(heads));
    object.insert("num_layers".into(), json!(double_layers));
    object.insert("num_single_layers".into(), json!(single_layers));
    object.insert("joint_attention_dim".into(), json!(joint_attention_dim));
    object.insert("guidance_embeds".into(), json!(false));
    Ok(())
}

fn add_component(
    source: &Path,
    entries: &mut Vec<DiffusionImportEntry>,
    components: &mut BTreeMap<String, DiffusionComponentMetadata>,
    component: &str,
    weight_files: &[&str],
) -> anyhow::Result<()> {
    add_component_from_dir(
        &source.join(component),
        entries,
        components,
        component,
        weight_files,
        identity_tensor_name,
        None,
    )
}

type TensorNameFilter = fn(&str) -> Option<String>;

fn identity_tensor_name(name: &str) -> Option<String> {
    Some(name.to_string())
}

fn canonicalize_filtered_safetensors(
    tensors: Vec<SafetensorsTensorEntry>,
    tensor_name_filter: TensorNameFilter,
    split_flux2_norm_out: bool,
) -> anyhow::Result<Vec<SafetensorsTensorEntry>> {
    let mut canonical = Vec::with_capacity(tensors.len() + usize::from(split_flux2_norm_out));
    for mut tensor in tensors {
        let Some(name) = tensor_name_filter(&tensor.name) else {
            continue;
        };
        tensor.name = name;
        if split_flux2_norm_out && tensor.name == "norm_out.linear.weight" {
            // Diffusers/SeFi publishes [scale, shift], the inverse of BFL
            // native. Split by meaning while the file slices are still cheap.
            canonical.extend(split_flux2_final_norm(
                tensor,
                "norm_out.scale.weight".to_string(),
                "norm_out.shift.weight".to_string(),
            )?);
        } else {
            canonical.push(tensor);
        }
    }
    Ok(canonical)
}

/// A LoRA update `scale * up * down` for one weight, read when that is written.
#[derive(Debug, Clone)]
struct LoraUpdate {
    base: SafetensorsTensorEntry,
    down: SafetensorsTensorEntry,
    up: SafetensorsTensorEntry,
    alpha: Option<SafetensorsTensorEntry>,
}

/// Point every transformer weight the LoRA names at its merged form. Fails if any part
/// of the LoRA has no home, rather than apply it in part.
fn merge_lora(entries: &mut [DiffusionImportEntry], path: &Path) -> anyhow::Result<()> {
    let mut modules: BTreeMap<String, [Option<SafetensorsTensorEntry>; 3]> = BTreeMap::new();
    for tensor in parse_safetensors_state_dict(path)? {
        let name = tensor.name.replace(".default.", ".");
        let (module, slot) = [
            (".lora_down.weight", 0),
            (".lora_A.weight", 0),
            (".lora_up.weight", 1),
            (".lora_B.weight", 1),
            (".alpha", 2),
        ]
        .into_iter()
        .find_map(|(suffix, slot)| Some((name.strip_suffix(suffix)?, slot)))
        .ok_or_else(|| anyhow::anyhow!("{name:?} is not part of a plain LoRA"))?;
        let module = ["transformer.", "diffusion_model."]
            .iter()
            .find_map(|prefix| module.strip_prefix(prefix))
            .unwrap_or(module);
        modules.entry(module.to_string()).or_default()[slot] = Some(tensor);
    }
    if modules.is_empty() {
        anyhow::bail!("{path:?} holds no LoRA");
    }
    for (module, parts) in modules {
        let [Some(down), Some(up), alpha] = parts else {
            anyhow::bail!("LoRA module {module:?} lacks one of its two halves");
        };
        let name = format!("transformer/tensors/{module}.weight");
        let entry = entries
            .iter_mut()
            .find(|entry| entry.name == name)
            .ok_or_else(|| anyhow::anyhow!("the model has no {name:?} for the LoRA"))?;
        let fits = matches!(
            (&entry.shape[..], &down.shape[..], &up.shape[..]),
            ([rows, cols], [rank, down_cols], [up_rows, up_rank])
                if rows == up_rows && cols == down_cols && rank == up_rank && *rank > 0
        );
        let DiffusionImportSource::FileSlice { path, offset, len } = &entry.source else {
            anyhow::bail!("{name:?} is not a plain tensor");
        };
        if !fits {
            anyhow::bail!(
                "LoRA {module:?} shapes {:?}/{:?} do not fit {:?}",
                down.shape,
                up.shape,
                entry.shape
            );
        }
        let base = SafetensorsTensorEntry {
            name,
            dtype: String::new(),
            quant_type: entry.quant_type,
            shape: entry.shape.clone(),
            source_path: path.clone(),
            data_offset: *offset,
            data_len: *len,
        };
        entry.source = DiffusionImportSource::Lora(Box::new(LoraUpdate {
            base,
            down,
            up,
            alpha,
        }));
    }
    Ok(())
}

fn read_f32(tensor: &SafetensorsTensorEntry) -> std::io::Result<Vec<f32>> {
    let mut file = fs::File::open(&tensor.source_path)?;
    file.seek(SeekFrom::Start(tensor.data_offset))?;
    let mut bytes = vec![0; tensor.data_len as usize];
    file.read_exact(&mut bytes)?;
    let half = bytes
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]));
    Ok(match tensor.quant_type {
        QT_DIFFUSION_TENSOR_F16 => half.map(|b| f16_to_f32(b)).collect(),
        QT_DIFFUSION_TENSOR_BF16 => half.map(|b| bf16_bits_to_f32(b)).collect(),
        _ => bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
    })
}

impl LoraUpdate {
    /// The merged weight, in the base's own number format.
    fn merged(&self) -> std::io::Result<Vec<u8>> {
        let (mut base, down, up) = (
            read_f32(&self.base)?,
            read_f32(&self.down)?,
            read_f32(&self.up)?,
        );
        let (cols, rank) = (self.down.shape[1] as usize, self.down.shape[0] as usize);
        let alpha = match &self.alpha {
            Some(alpha) => read_f32(alpha)?.first().copied().unwrap_or(rank as f32),
            None => rank as f32,
        };
        let scale = alpha / rank as f32;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let share = (base.len() / cols).div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            for (base, up) in base.chunks_mut(share * cols).zip(up.chunks(share * rank)) {
                let down = &down;
                scope.spawn(move || {
                    for (row, up) in base.chunks_mut(cols).zip(up.chunks(rank)) {
                        for (u, down) in up.iter().zip(down.chunks(cols)) {
                            let u = u * scale;
                            row.iter_mut().zip(down).for_each(|(w, d)| *w += u * d);
                        }
                    }
                });
            }
        });
        Ok(match self.base.quant_type {
            QT_DIFFUSION_TENSOR_F16 => base
                .iter()
                .flat_map(|w| f32_to_f16_bits(*w).to_le_bytes())
                .collect(),
            QT_DIFFUSION_TENSOR_BF16 => base
                .iter()
                .flat_map(|w| f32_to_bf16_bits(*w).to_le_bytes())
                .collect(),
            _ => base.iter().flat_map(|w| w.to_le_bytes()).collect(),
        })
    }
}

fn add_component_from_dir(
    component_dir: &Path,
    entries: &mut Vec<DiffusionImportEntry>,
    components: &mut BTreeMap<String, DiffusionComponentMetadata>,
    component: &str,
    weight_files: &[&str],
    tensor_name_filter: TensorNameFilter,
    config_override: Option<&Value>,
) -> anyhow::Result<()> {
    let config_name =
        if component == "scheduler" && component_dir.join("scheduler_config.json").is_file() {
            "scheduler_config.json"
        } else {
            "config.json"
        };
    let config_path = component_dir.join(config_name);
    let mut metadata = DiffusionComponentMetadata::default();
    if config_path.is_file() {
        let entry_name = format!("{component}/{config_name}");
        let config = config_override
            .cloned()
            .unwrap_or_else(|| read_json(&config_path).unwrap_or_else(|_| json!({})));
        // Diffusers components use `_class_name`; transformers text encoders
        // (e.g. Qwen3VLModel) declare `architectures: [..]` instead.
        metadata.class_name = config
            .get("_class_name")
            .and_then(Value::as_str)
            .or_else(|| {
                config
                    .get("architectures")
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.first())
                    .and_then(Value::as_str)
            })
            .map(str::to_string);
        metadata.config_entry = Some(entry_name.clone());
        if config_override.is_some() {
            push_import_inline_entry(
                entries,
                &entry_name,
                QT_DIFFUSION_JSON,
                serde_json::to_vec_pretty(&config)?,
            );
        } else {
            push_import_file_entry(entries, &entry_name, QT_DIFFUSION_JSON, config_path)?;
        }
    }
    if let Some(weight_file) = weight_files
        .iter()
        .filter(|candidate| candidate.ends_with(".safetensors"))
        .map(|candidate| format!("{candidate}.index.json"))
        .find(|candidate| component_dir.join(candidate).is_file())
    {
        let index_path = component_dir.join(&weight_file);
        match parse_sharded_safetensors_state_dict(&component_dir, &index_path) {
            Ok(tensors) if !tensors.is_empty() => {
                let split_flux2_norm_out = component == "transformer"
                    && metadata.class_name.as_deref() == Some("Flux2Transformer2DModel");
                for tensor in canonicalize_filtered_safetensors(
                    tensors,
                    tensor_name_filter,
                    split_flux2_norm_out,
                )? {
                    let canonical_name = tensor.name.clone();
                    let entry_name = format!("{component}/tensors/{canonical_name}");
                    metadata.tensor_roles.push(DiffusionTensorRole {
                        role: canonical_name,
                        entry: entry_name.clone(),
                        dtype: tensor.dtype.clone(),
                        quant_format: None,
                    });
                    metadata.weight_entries.push(entry_name.clone());
                    entries.push(DiffusionImportEntry {
                        name: entry_name,
                        quant_type: tensor.quant_type,
                        shape: tensor.shape,
                        group_size: 0,
                        source: DiffusionImportSource::FileSlice {
                            path: tensor.source_path,
                            offset: tensor.data_offset,
                            len: tensor.data_len,
                        },
                    });
                }
            }
            _ => {
                let entry_name = format!("{component}/{weight_file}");
                metadata.weight_entries.push(entry_name.clone());
                push_import_file_entry(
                    entries,
                    &entry_name,
                    QT_DIFFUSION_SOURCE_WEIGHTS,
                    index_path,
                )?;
            }
        }
    } else if let Some(weight_file) = weight_files
        .iter()
        .find(|candidate| component_dir.join(candidate).is_file())
    {
        let weight_path = component_dir.join(weight_file);
        if weight_path.is_file() {
            if weight_file.ends_with(".safetensors") {
                match parse_safetensors_state_dict(&weight_path) {
                    Ok(tensors) if !tensors.is_empty() => {
                        let split_flux2_norm_out = component == "transformer"
                            && metadata.class_name.as_deref() == Some("Flux2Transformer2DModel");
                        for tensor in canonicalize_filtered_safetensors(
                            tensors,
                            tensor_name_filter,
                            split_flux2_norm_out,
                        )? {
                            let canonical_name = tensor.name.clone();
                            let entry_name = format!("{component}/tensors/{canonical_name}");
                            metadata.tensor_roles.push(DiffusionTensorRole {
                                role: canonical_name,
                                entry: entry_name.clone(),
                                dtype: tensor.dtype.clone(),
                                quant_format: None,
                            });
                            metadata.weight_entries.push(entry_name.clone());
                            entries.push(DiffusionImportEntry {
                                name: entry_name,
                                quant_type: tensor.quant_type,
                                shape: tensor.shape,
                                group_size: 0,
                                source: DiffusionImportSource::FileSlice {
                                    path: tensor.source_path,
                                    offset: tensor.data_offset,
                                    len: tensor.data_len,
                                },
                            });
                        }
                    }
                    _ => {
                        let entry_name = format!("{component}/{weight_file}");
                        metadata.weight_entries.push(entry_name.clone());
                        push_import_file_entry(
                            entries,
                            &entry_name,
                            QT_DIFFUSION_SOURCE_WEIGHTS,
                            weight_path,
                        )?;
                    }
                }
            } else {
                match parse_pytorch_state_dict(&weight_path) {
                    Ok(tensors) if !tensors.is_empty() => {
                        for tensor in tensors {
                            let Some(canonical_name) = tensor_name_filter(&tensor.name) else {
                                continue;
                            };
                            let entry_name = format!("{component}/tensors/{canonical_name}");
                            metadata.tensor_roles.push(DiffusionTensorRole {
                                role: canonical_name,
                                entry: entry_name.clone(),
                                dtype: tensor.dtype.clone(),
                                quant_format: None,
                            });
                            metadata.weight_entries.push(entry_name.clone());
                            let source =
                                if pytorch_tensor_is_contiguous(&tensor.shape, &tensor.stride) {
                                    DiffusionImportSource::ZipMember {
                                        archive_path: weight_path.clone(),
                                        member_name: tensor.member_name,
                                    }
                                } else {
                                    // Non-contiguous storage (e.g. channels_last conv
                                    // weights). Materialize the tensor in contiguous
                                    // row-major order so downstream layout matches the
                                    // logical shape.
                                    let archive = MiniZipArchive::open(&weight_path)?;
                                    let storage = archive.read_entry(&tensor.member_name)?;
                                    let data = reorder_pytorch_storage_to_contiguous(
                                        &storage,
                                        &tensor.shape,
                                        &tensor.stride,
                                        tensor.storage_offset,
                                        pytorch_dtype_elem_size(&tensor.dtype),
                                    )?;
                                    DiffusionImportSource::Inline(data)
                                };
                            entries.push(DiffusionImportEntry {
                                name: entry_name,
                                quant_type: tensor.quant_type,
                                shape: tensor.shape,
                                group_size: 0,
                                source,
                            });
                        }
                    }
                    _ => {
                        let entry_name = format!("{component}/{weight_file}");
                        metadata.weight_entries.push(entry_name.clone());
                        push_import_file_entry(
                            entries,
                            &entry_name,
                            QT_DIFFUSION_SOURCE_WEIGHTS,
                            weight_path,
                        )?;
                    }
                }
            }
        }
    }
    if metadata.config_entry.is_some() || !metadata.weight_entries.is_empty() {
        components.insert(component.to_string(), metadata);
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct DiffusionImportEntry {
    name: String,
    quant_type: u8,
    shape: Vec<u32>,
    group_size: u32,
    source: DiffusionImportSource,
}

#[derive(Debug, Clone)]
enum DiffusionImportSource {
    Inline(Vec<u8>),
    File(PathBuf),
    FileSlice {
        path: PathBuf,
        offset: u64,
        len: u64,
    },
    Lora(Box<LoraUpdate>),
    ConvRot(Box<ConvRotWeight>),
    ZipMember {
        archive_path: PathBuf,
        member_name: String,
    },
}

fn push_import_file_entry(
    entries: &mut Vec<DiffusionImportEntry>,
    name: &str,
    quant_type: u8,
    source_path: PathBuf,
) -> anyhow::Result<()> {
    let data_size = fs::metadata(&source_path)?.len();
    entries.push(DiffusionImportEntry {
        name: name.to_string(),
        quant_type,
        shape: vec![data_size.min(u32::MAX as u64) as u32],
        group_size: 0,
        source: DiffusionImportSource::File(source_path),
    });
    Ok(())
}

fn push_import_inline_entry(
    entries: &mut Vec<DiffusionImportEntry>,
    name: &str,
    quant_type: u8,
    data: Vec<u8>,
) {
    entries.push(DiffusionImportEntry {
        name: name.to_string(),
        quant_type,
        shape: vec![data.len().min(u32::MAX as usize) as u32],
        group_size: 0,
        source: DiffusionImportSource::Inline(data),
    });
}

fn write_import_entries_to_hfq(
    output: &Path,
    metadata_json: &str,
    entries: &[DiffusionImportEntry],
) -> anyhow::Result<()> {
    if let Some(entry) = entries.iter().find(|e| e.quant_type == QT_SOURCE_BYTES) {
        anyhow::bail!(
            "{}: int8/uint8 source bytes no import step consumed",
            entry.name
        );
    }
    let stream_entries = entries
        .iter()
        .map(|entry| {
            let data_len = match &entry.source {
                DiffusionImportSource::Inline(data) => data.len() as u64,
                DiffusionImportSource::File(path) => fs::metadata(path)?.len(),
                DiffusionImportSource::FileSlice { len, .. } => *len,
                DiffusionImportSource::Lora(update) => update.base.data_len,
                DiffusionImportSource::ConvRot(weight) => weight.codes.data_len * 2,
                DiffusionImportSource::ZipMember {
                    archive_path,
                    member_name,
                } => {
                    MiniZipArchive::open(archive_path)?
                        .entry(member_name)?
                        .uncompressed_size
                }
            };
            Ok(HfqStreamEntry {
                name: entry.name.clone(),
                quant_type: entry.quant_type,
                shape: entry.shape.clone(),
                group_size: entry.group_size,
                data_len,
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    write_hfqm_package_streaming(
        output,
        // Stamp the first-class per-family diffusion arch id (falls back to the
        // legacy generic id for families without a dedicated id).
        diffusion_arch_id_for_metadata(metadata_json),
        metadata_json,
        &stream_entries,
        |i, writer| write_import_entry_payload(&entries[i], writer),
    )?;
    Ok(())
}

fn write_import_entry_payload(
    entry: &DiffusionImportEntry,
    writer: &mut dyn Write,
) -> std::io::Result<()> {
    match &entry.source {
        DiffusionImportSource::Inline(data) => {
            writer.write_all(data)?;
        }
        DiffusionImportSource::File(path) => {
            let mut file = fs::File::open(path)?;
            std::io::copy(&mut file, writer)?;
        }
        DiffusionImportSource::FileSlice { path, offset, len } => {
            let mut file = fs::File::open(path)?;
            file.seek(SeekFrom::Start(*offset))?;
            std::io::copy(&mut file.take(*len), writer)?;
        }
        DiffusionImportSource::Lora(update) => writer.write_all(&update.merged()?)?,
        DiffusionImportSource::ConvRot(weight) => writer.write_all(&weight.bf16()?)?,
        DiffusionImportSource::ZipMember {
            archive_path,
            member_name,
        } => {
            let archive = MiniZipArchive::open(archive_path).map_err(anyhow_to_io)?;
            archive.copy_entry_to(member_name, writer)?;
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
/// A tensor entry parsed from a PyTorch `.bin` state dict. Public so the
/// importer's parser can be exercised directly by tests.
pub struct PytorchTensorEntry {
    pub name: String,
    pub member_name: String,
    pub dtype: String,
    pub quant_type: u8,
    pub shape: Vec<u32>,
    pub stride: Vec<i64>,
    pub storage_offset: i64,
}

#[derive(Debug, Clone)]
struct SafetensorsTensorEntry {
    name: String,
    dtype: String,
    quant_type: u8,
    shape: Vec<u32>,
    source_path: PathBuf,
    data_offset: u64,
    data_len: u64,
}

fn parse_sharded_safetensors_state_dict(
    component_dir: &Path,
    index_path: &Path,
) -> anyhow::Result<Vec<SafetensorsTensorEntry>> {
    let index = read_json(index_path)?;
    let weight_map = index
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow::anyhow!("safetensors index missing weight_map"))?;
    let mut shard_to_tensors: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (tensor, shard) in weight_map {
        let shard = shard
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("safetensors shard for {tensor:?} is not a string"))?;
        shard_to_tensors
            .entry(shard.to_string())
            .or_default()
            .push(tensor.clone());
    }
    let mut tensors = Vec::new();
    for (shard, wanted) in shard_to_tensors {
        let shard_path = component_dir.join(&shard);
        let parsed = parse_safetensors_state_dict(&shard_path)?;
        let parsed_by_name = parsed
            .into_iter()
            .map(|tensor| (tensor.name.clone(), tensor))
            .collect::<BTreeMap<_, _>>();
        for name in wanted {
            let tensor = parsed_by_name.get(&name).ok_or_else(|| {
                anyhow::anyhow!("safetensors index references missing tensor {name:?} in {shard:?}")
            })?;
            tensors.push(tensor.clone());
        }
    }
    Ok(tensors)
}

fn parse_safetensors_state_dict(path: &Path) -> anyhow::Result<Vec<SafetensorsTensorEntry>> {
    let mut file = fs::File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut header_len_bytes = [0u8; 8];
    file.read_exact(&mut header_len_bytes)?;
    let header_len = u64::from_le_bytes(header_len_bytes);
    let data_start = 8u64
        .checked_add(header_len)
        .ok_or_else(|| anyhow::anyhow!("safetensors header length overflow"))?;
    if data_start > file_len {
        anyhow::bail!(
            "safetensors header extends past end of file: header bytes {header_len}, file bytes {file_len}"
        );
    }
    let mut header = vec![0u8; header_len as usize];
    file.read_exact(&mut header)?;
    let header: Value = serde_json::from_slice(&header)?;
    let object = header
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("safetensors header must be a JSON object"))?;
    let mut tensors = Vec::new();
    for (name, value) in object {
        if name == "__metadata__" {
            continue;
        }
        let tensor = value.as_object().ok_or_else(|| {
            anyhow::anyhow!("safetensors tensor {name:?} metadata is not an object")
        })?;
        let dtype = tensor
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("safetensors tensor {name:?} missing dtype"))?;
        // PyTorch BatchNorm serializes this bookkeeping counter alongside its
        // floating-point state. It is not consumed by inference and HFQ has no
        // integer weight encoding; skip only this named non-weight buffer so an
        // otherwise valid VAE is not demoted to an opaque source blob.
        if dtype == "I64" && name.ends_with("num_batches_tracked") {
            continue;
        }
        let (dtype, quant_type, byte_width) = safetensors_dtype_info(dtype)
            .ok_or_else(|| anyhow::anyhow!("unsupported safetensors dtype {dtype:?}"))?;
        let shape_values = tensor
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow::anyhow!("safetensors tensor {name:?} missing shape"))?;
        let shape = shape_values
            .iter()
            .map(|dim| {
                let dim = dim.as_u64().ok_or_else(|| {
                    anyhow::anyhow!("safetensors tensor {name:?} has non-u64 shape dim")
                })?;
                u32::try_from(dim).map_err(|_| {
                    anyhow::anyhow!("safetensors tensor {name:?} shape dim {dim} exceeds u32")
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let offsets = tensor
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow::anyhow!("safetensors tensor {name:?} missing data_offsets"))?;
        if offsets.len() != 2 {
            anyhow::bail!("safetensors tensor {name:?} data_offsets must have two entries");
        }
        let start = offsets[0].as_u64().ok_or_else(|| {
            anyhow::anyhow!("safetensors tensor {name:?} start offset is not u64")
        })?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("safetensors tensor {name:?} end offset is not u64"))?;
        if end < start {
            anyhow::bail!("safetensors tensor {name:?} end offset precedes start offset");
        }
        let data_len = end - start;
        let absolute_start = data_start.checked_add(start).ok_or_else(|| {
            anyhow::anyhow!("safetensors tensor {name:?} absolute offset overflow")
        })?;
        let absolute_end = data_start
            .checked_add(end)
            .ok_or_else(|| anyhow::anyhow!("safetensors tensor {name:?} absolute end overflow"))?;
        if absolute_end > file_len {
            anyhow::bail!(
                "safetensors tensor {name:?} extends past end of file: end {absolute_end}, file {file_len}"
            );
        }
        let elem_count = shape.iter().try_fold(1u64, |acc, &dim| {
            acc.checked_mul(dim as u64)
                .ok_or_else(|| anyhow::anyhow!("safetensors tensor {name:?} shape overflows"))
        })?;
        let expected_len = elem_count
            .checked_mul(byte_width)
            .ok_or_else(|| anyhow::anyhow!("safetensors tensor {name:?} byte length overflows"))?;
        if data_len != expected_len {
            anyhow::bail!(
                "safetensors tensor {name:?} has {data_len} data bytes but shape/dtype expect {expected_len}"
            );
        }
        tensors.push(SafetensorsTensorEntry {
            name: name.clone(),
            dtype: dtype.to_string(),
            quant_type,
            shape,
            source_path: path.to_path_buf(),
            data_offset: absolute_start,
            data_len,
        });
    }
    Ok(tensors)
}

fn safetensors_dtype_info(dtype: &str) -> Option<(&'static str, u8, u64)> {
    match dtype {
        "F16" => Some(("F16", QT_DIFFUSION_TENSOR_F16, 2)),
        "BF16" => Some(("BF16", QT_DIFFUSION_TENSOR_BF16, 2)),
        "F32" => Some(("F32", QT_DIFFUSION_TENSOR_F32, 4)),
        "I8" => Some(("I8", QT_SOURCE_BYTES, 1)),
        "U8" => Some(("U8", QT_SOURCE_BYTES, 1)),
        _ => None,
    }
}

/// Bytes a checkpoint stores that hipfire does not keep as they are: int8 codes
/// and packed configs of ComfyUI-quantized weights, an embedded tokenizer. The
/// import that reads them consumes them; writing one is an error.
const QT_SOURCE_BYTES: u8 = u8::MAX;

/// A ComfyUI `int8_tensorwise` weight with `convrot`: int8 codes, one f32 scale
/// per row, and each `group` of input columns turned by the normalized regular
/// Hadamard ([`regular_hadamard`]). Written as bf16 in the original basis.
#[derive(Debug, Clone)]
struct ConvRotWeight {
    codes: SafetensorsTensorEntry,
    scales: SafetensorsTensorEntry,
    group: usize,
}

impl ConvRotWeight {
    fn bf16(&self) -> std::io::Result<Vec<u8>> {
        let mut codes = vec![0u8; self.codes.data_len as usize];
        let mut file = fs::File::open(&self.codes.source_path)?;
        file.seek(SeekFrom::Start(self.codes.data_offset))?;
        file.read_exact(&mut codes)?;
        let scales = read_f32(&self.scales)?;
        let cols = self.codes.shape[1] as usize;
        let mut out = vec![0u8; codes.len() * 2];
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let share = scales.len().div_ceil(threads).max(1);
        let group = self.group;
        std::thread::scope(|scope| {
            let parts = out
                .chunks_mut(share * cols * 2)
                .zip(codes.chunks(share * cols))
                .zip(scales.chunks(share));
            for ((out, codes), scales) in parts {
                scope.spawn(move || {
                    let mut row = vec![0f32; cols];
                    let rows = out.chunks_mut(cols * 2).zip(codes.chunks(cols)).zip(scales);
                    for ((out, codes), scale) in rows {
                        for (w, &q) in row.iter_mut().zip(codes) {
                            *w = q as i8 as f32 * scale;
                        }
                        row.chunks_mut(group).for_each(regular_hadamard);
                        for (o, w) in out.chunks_exact_mut(2).zip(&row) {
                            o.copy_from_slice(&f32_to_bf16_bits(*w).to_le_bytes());
                        }
                    }
                });
            }
        });
        Ok(out)
    }
}

/// `x <- H x`, H the Kronecker power of the regular Hadamard
/// `[[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]` over `sqrt(len)`, `len` a power
/// of 4. Symmetric and orthogonal: it is its own inverse, so it both rotates and
/// un-rotates. Not the Sylvester (Walsh) Hadamard of the FWHT kernels.
fn regular_hadamard(x: &mut [f32]) {
    let n = x.len();
    let mut stride = 1;
    while stride < n {
        for base in (0..n).step_by(4 * stride) {
            for j in base..base + stride {
                let (a, b, c, d) = (x[j], x[j + stride], x[j + 2 * stride], x[j + 3 * stride]);
                x[j] = a + b + c - d;
                x[j + stride] = a + b - c + d;
                x[j + 2 * stride] = a - b + c + d;
                x[j + 3 * stride] = -a + b + c + d;
            }
        }
        stride *= 4;
    }
    let scale = 1.0 / (n as f32).sqrt();
    x.iter_mut().for_each(|v| *v *= scale);
}

/// Replace each ComfyUI-quantized weight (`X.weight` int8, `X.weight_scale`,
/// `X.comfy_quant`) by one bf16 `X.weight`, returned with how to make it.
/// Everything else passes through. Any other ComfyUI format is refused.
fn resolve_comfy_quant(
    tensors: Vec<SafetensorsTensorEntry>,
) -> anyhow::Result<(Vec<SafetensorsTensorEntry>, BTreeMap<String, ConvRotWeight>)> {
    let mut by_name: BTreeMap<String, SafetensorsTensorEntry> =
        tensors.into_iter().map(|t| (t.name.clone(), t)).collect();
    let configs: Vec<String> = by_name
        .keys()
        .filter_map(|name| name.strip_suffix(".comfy_quant").map(str::to_string))
        .collect();
    let mut convrot = BTreeMap::new();
    for module in configs {
        let config = by_name
            .remove(&format!("{module}.comfy_quant"))
            .expect("listed");
        let mut bytes = vec![0u8; config.data_len as usize];
        let mut file = fs::File::open(&config.source_path)?;
        file.seek(SeekFrom::Start(config.data_offset))?;
        file.read_exact(&mut bytes)?;
        let config: Value = serde_json::from_slice(&bytes)
            .map_err(|e| anyhow::anyhow!("{module}.comfy_quant is not JSON: {e}"))?;
        let group = config["convrot_groupsize"].as_u64().unwrap_or(256) as usize;
        if config["format"] != "int8_tensorwise" || config["convrot"] != true {
            anyhow::bail!("{module}: ComfyUI quantization {config} is not supported (int8_tensorwise with convrot is)");
        }
        let (Some(codes), Some(scales)) = (
            by_name.remove(&format!("{module}.weight")),
            by_name.remove(&format!("{module}.weight_scale")),
        ) else {
            anyhow::bail!("{module}: a ComfyUI-quantized weight needs .weight and .weight_scale");
        };
        let (rows, cols) = (codes.shape[0] as usize, codes.shape[1] as usize);
        if codes.dtype != "I8"
            || codes.shape.len() != 2
            || scales.data_len != rows as u64 * 4
            || !group.is_power_of_two()
            || group.trailing_zeros() % 2 != 0
            || cols % group != 0
        {
            anyhow::bail!(
                "{module}: unexpected convrot layout {:?} / {:?}, group {group}",
                codes.shape,
                scales.shape
            );
        }
        let mut weight = codes.clone();
        weight.dtype = "BF16".to_string();
        weight.quant_type = QT_DIFFUSION_TENSOR_BF16;
        weight.data_len = (rows * cols * 2) as u64;
        convrot.insert(
            weight.name.clone(),
            ConvRotWeight {
                codes,
                scales,
                group,
            },
        );
        by_name.insert(weight.name.clone(), weight);
    }
    Ok((by_name.into_values().collect(), convrot))
}

fn pytorch_dtype_elem_size(dtype: &str) -> usize {
    match dtype {
        "F32" => 4,
        "F16" | "BF16" => 2,
        _ => 4,
    }
}

/// Mirrors PyTorch's `is_contiguous`: a tensor is contiguous when, walking the
/// dims from innermost to outermost, each stride equals the running product of
/// the inner sizes. Size-1 (and empty) dims carry arbitrary strides and are
/// skipped, exactly as PyTorch does.
pub fn pytorch_tensor_is_contiguous(shape: &[u32], stride: &[i64]) -> bool {
    if stride.is_empty() {
        return true;
    }
    if stride.len() != shape.len() {
        return true;
    }
    let mut expected: i64 = 1;
    for dim in (0..shape.len()).rev() {
        let size = shape[dim] as i64;
        if size <= 1 {
            continue;
        }
        if stride[dim] != expected {
            return false;
        }
        expected *= size;
    }
    true
}

/// Gather a strided PyTorch storage into a contiguous row-major byte buffer for
/// `shape`. Handles any stride layout (channels_last conv weights in practice).
pub fn reorder_pytorch_storage_to_contiguous(
    storage: &[u8],
    shape: &[u32],
    stride: &[i64],
    storage_offset: i64,
    elem_size: usize,
) -> anyhow::Result<Vec<u8>> {
    let ndim = shape.len();
    if stride.len() != ndim {
        anyhow::bail!(
            "pytorch tensor stride rank {} != shape rank {ndim}",
            stride.len()
        );
    }
    let count: usize = shape.iter().map(|&dim| dim as usize).product();
    let mut out = vec![0u8; count * elem_size];
    let mut index = vec![0usize; ndim];
    for linear in 0..count {
        let mut physical = storage_offset;
        for dim in 0..ndim {
            physical += index[dim] as i64 * stride[dim];
        }
        if physical < 0 {
            anyhow::bail!("pytorch tensor negative element offset");
        }
        let src = physical as usize * elem_size;
        let dst = linear * elem_size;
        let src_end = src
            .checked_add(elem_size)
            .filter(|end| *end <= storage.len())
            .ok_or_else(|| anyhow::anyhow!("pytorch tensor element out of storage bounds"))?;
        out[dst..dst + elem_size].copy_from_slice(&storage[src..src_end]);
        for dim in (0..ndim).rev() {
            index[dim] += 1;
            if index[dim] < shape[dim] as usize {
                break;
            }
            index[dim] = 0;
        }
    }
    Ok(out)
}

pub fn parse_pytorch_state_dict(path: &Path) -> anyhow::Result<Vec<PytorchTensorEntry>> {
    let archive = MiniZipArchive::open(path)?;
    let data_pkl_name = archive
        .entries
        .keys()
        .find(|name| name.ends_with("/data.pkl") || name.as_str() == "data.pkl")
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("PyTorch archive missing data.pkl"))?;
    let root = data_pkl_name
        .strip_suffix("data.pkl")
        .unwrap_or("")
        .trim_end_matches('/');
    let pickle = archive.read_entry(&data_pkl_name)?;
    let mut tensors = parse_pytorch_pickle_tensor_index(&pickle)?;
    tensors.retain(|tensor| {
        archive
            .entry(&format!("{root}/data/{}", tensor.storage_key))
            .is_ok()
    });
    Ok(tensors
        .into_iter()
        .map(|tensor| PytorchTensorEntry {
            name: tensor.name,
            member_name: format!("{root}/data/{}", tensor.storage_key),
            dtype: tensor.dtype,
            quant_type: tensor.quant_type,
            shape: tensor.shape,
            stride: tensor.stride,
            storage_offset: tensor.storage_offset,
        })
        .collect())
}

#[derive(Debug, Clone)]
struct ParsedPytorchTensor {
    name: String,
    storage_key: String,
    dtype: String,
    quant_type: u8,
    shape: Vec<u32>,
    stride: Vec<i64>,
    storage_offset: i64,
}

#[derive(Debug, Clone)]
enum PickleValue {
    Mark,
    Str(String),
    Int(i64),
    Bool(()),
    Tuple(Vec<PickleValue>),
    Global {
        module: String,
        name: String,
    },
    StorageRef {
        key: String,
        dtype: String,
        quant_type: u8,
    },
    Tensor(ParsedPytorchTensor),
    Other,
}

fn parse_pytorch_pickle_tensor_index(data: &[u8]) -> anyhow::Result<Vec<ParsedPytorchTensor>> {
    let mut pos = 0usize;
    let mut stack: Vec<PickleValue> = Vec::new();
    let mut memo: BTreeMap<u32, PickleValue> = BTreeMap::new();
    let mut tensors = Vec::new();
    while pos < data.len() {
        let op = data[pos];
        pos += 1;
        match op {
            0x80 => pos += 1, // PROTO
            b'c' => {
                let module = read_pickle_line(data, &mut pos)?;
                let name = read_pickle_line(data, &mut pos)?;
                stack.push(PickleValue::Global { module, name });
            }
            b'q' => {
                let idx = read_u8(data, &mut pos)? as u32;
                if let Some(value) = stack.last().cloned() {
                    memo.insert(idx, value);
                }
            }
            b'r' => {
                let idx = read_u32(data, &mut pos)?;
                if let Some(value) = stack.last().cloned() {
                    memo.insert(idx, value);
                }
            }
            b'h' => {
                let idx = read_u8(data, &mut pos)? as u32;
                stack.push(memo.get(&idx).cloned().unwrap_or(PickleValue::Other));
            }
            b'j' => {
                let idx = read_u32(data, &mut pos)?;
                stack.push(memo.get(&idx).cloned().unwrap_or(PickleValue::Other));
            }
            b'(' => stack.push(PickleValue::Mark),
            b')' => stack.push(PickleValue::Tuple(Vec::new())),
            b'X' => {
                let len = read_u32(data, &mut pos)? as usize;
                let bytes = read_bytes(data, &mut pos, len)?;
                stack.push(PickleValue::Str(String::from_utf8_lossy(bytes).to_string()));
            }
            b'U' => {
                let len = read_u8(data, &mut pos)? as usize;
                let bytes = read_bytes(data, &mut pos, len)?;
                stack.push(PickleValue::Str(String::from_utf8_lossy(bytes).to_string()));
            }
            b'K' => stack.push(PickleValue::Int(read_u8(data, &mut pos)? as i64)),
            b'M' => stack.push(PickleValue::Int(read_u16(data, &mut pos)? as i64)),
            b'J' => stack.push(PickleValue::Int(read_i32(data, &mut pos)? as i64)),
            0x88 => stack.push(PickleValue::Bool(())),
            0x89 => stack.push(PickleValue::Bool(())),
            b'N' => stack.push(PickleValue::Other),
            b'}' | b']' => stack.push(PickleValue::Other),
            b't' => {
                let values = pop_to_mark(&mut stack);
                stack.push(PickleValue::Tuple(values));
            }
            0x85 => {
                let Some(value) = stack.pop() else {
                    anyhow::bail!("pickle TUPLE1 stack underflow");
                };
                stack.push(PickleValue::Tuple(vec![value]));
            }
            0x86 => {
                let b = stack
                    .pop()
                    .ok_or_else(|| anyhow::anyhow!("pickle TUPLE2 stack underflow"))?;
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow::anyhow!("pickle TUPLE2 stack underflow"))?;
                stack.push(PickleValue::Tuple(vec![a, b]));
            }
            0x87 => {
                let c = stack
                    .pop()
                    .ok_or_else(|| anyhow::anyhow!("pickle TUPLE3 stack underflow"))?;
                let b = stack
                    .pop()
                    .ok_or_else(|| anyhow::anyhow!("pickle TUPLE3 stack underflow"))?;
                let a = stack
                    .pop()
                    .ok_or_else(|| anyhow::anyhow!("pickle TUPLE3 stack underflow"))?;
                stack.push(PickleValue::Tuple(vec![a, b, c]));
            }
            b'Q' => {
                let value = stack
                    .pop()
                    .ok_or_else(|| anyhow::anyhow!("pickle BINPERSID stack underflow"))?;
                stack.push(storage_ref_from_pickle_value(value));
            }
            b'R' => {
                let args = stack.pop().unwrap_or(PickleValue::Other);
                let callable = stack.pop().unwrap_or(PickleValue::Other);
                let reduced = reduce_pickle_value(callable, args);
                if let PickleValue::Tensor(mut tensor) = reduced.clone() {
                    if let Some(name) = previous_stack_string(&stack) {
                        tensor.name = name;
                        tensors.push(tensor.clone());
                    }
                    stack.push(PickleValue::Tensor(tensor));
                } else {
                    stack.push(reduced);
                }
            }
            b'b' => {
                let _ = stack.pop();
            }
            b's' => {
                let _ = stack.pop();
                let _ = stack.pop();
            }
            b'u' | b'e' => {
                let _ = pop_to_mark(&mut stack);
            }
            b'.' => break,
            _ => {
                anyhow::bail!("unsupported pickle opcode 0x{op:02x} at {}", pos - 1);
            }
        }
    }
    Ok(tensors)
}

fn reduce_pickle_value(callable: PickleValue, args: PickleValue) -> PickleValue {
    match callable {
        PickleValue::Global { module, name }
            if module == "torch._utils" && name == "_rebuild_tensor_v2" =>
        {
            tensor_from_rebuild_args(args)
                .map(PickleValue::Tensor)
                .unwrap_or(PickleValue::Other)
        }
        _ => PickleValue::Other,
    }
}

fn tensor_from_rebuild_args(args: PickleValue) -> Option<ParsedPytorchTensor> {
    let PickleValue::Tuple(items) = args else {
        return None;
    };
    let storage = match items.first()? {
        PickleValue::StorageRef {
            key,
            dtype,
            quant_type,
        } => (key.clone(), dtype.clone(), *quant_type),
        _ => return None,
    };
    let shape = tuple_ints(items.get(2)?)?
        .into_iter()
        .map(|dim| dim as u32)
        .collect();
    // `_rebuild_tensor_v2(storage, storage_offset, size, stride, ...)`. We must
    // honor `storage_offset` and `stride`: tensors saved in a non-contiguous
    // memory format (e.g. channels_last conv weights) keep a logical OIHW `size`
    // while the underlying storage is physically reordered. Ignoring the stride
    // loads such weights transposed.
    let storage_offset = match items.get(1) {
        Some(PickleValue::Int(value)) => *value,
        _ => 0,
    };
    let stride = items.get(3).and_then(tuple_ints).unwrap_or_default();
    Some(ParsedPytorchTensor {
        name: String::new(),
        storage_key: storage.0,
        dtype: storage.1,
        quant_type: storage.2,
        shape,
        stride,
        storage_offset,
    })
}

fn storage_ref_from_pickle_value(value: PickleValue) -> PickleValue {
    let PickleValue::Tuple(items) = value else {
        return PickleValue::Other;
    };
    if items.len() < 5 {
        return PickleValue::Other;
    }
    let PickleValue::Global { module, name } = &items[1] else {
        return PickleValue::Other;
    };
    if module != "torch" {
        return PickleValue::Other;
    }
    let Some((dtype, quant_type)) = torch_storage_dtype(name) else {
        return PickleValue::Other;
    };
    let PickleValue::Str(key) = &items[2] else {
        return PickleValue::Other;
    };
    PickleValue::StorageRef {
        key: key.clone(),
        dtype: dtype.to_string(),
        quant_type,
    }
}

fn torch_storage_dtype(storage: &str) -> Option<(&'static str, u8)> {
    match storage {
        "HalfStorage" => Some(("F16", QT_DIFFUSION_TENSOR_F16)),
        "FloatStorage" => Some(("F32", QT_DIFFUSION_TENSOR_F32)),
        "BFloat16Storage" => Some(("BF16", QT_DIFFUSION_TENSOR_BF16)),
        _ => None,
    }
}

fn previous_stack_string(stack: &[PickleValue]) -> Option<String> {
    stack.iter().rev().find_map(|value| match value {
        PickleValue::Str(value) => Some(value.clone()),
        _ => None,
    })
}

fn tuple_ints(value: &PickleValue) -> Option<Vec<i64>> {
    let PickleValue::Tuple(items) = value else {
        return None;
    };
    items
        .iter()
        .map(|item| match item {
            PickleValue::Int(value) => Some(*value),
            _ => None,
        })
        .collect()
}

fn pop_to_mark(stack: &mut Vec<PickleValue>) -> Vec<PickleValue> {
    let mut values = Vec::new();
    while let Some(value) = stack.pop() {
        if matches!(value, PickleValue::Mark) {
            values.reverse();
            return values;
        }
        values.push(value);
    }
    values.reverse();
    values
}

fn read_pickle_line(data: &[u8], pos: &mut usize) -> anyhow::Result<String> {
    let start = *pos;
    while *pos < data.len() && data[*pos] != b'\n' {
        *pos += 1;
    }
    if *pos >= data.len() {
        anyhow::bail!("pickle line extends past end of data");
    }
    let line = String::from_utf8_lossy(&data[start..*pos]).to_string();
    *pos += 1;
    Ok(line)
}

fn read_bytes<'a>(data: &'a [u8], pos: &mut usize, len: usize) -> anyhow::Result<&'a [u8]> {
    if *pos + len > data.len() {
        anyhow::bail!("read past end");
    }
    let out = &data[*pos..*pos + len];
    *pos += len;
    Ok(out)
}

fn read_u8(data: &[u8], pos: &mut usize) -> anyhow::Result<u8> {
    Ok(read_bytes(data, pos, 1)?[0])
}

fn read_u16(data: &[u8], pos: &mut usize) -> anyhow::Result<u16> {
    Ok(u16::from_le_bytes(read_bytes(data, pos, 2)?.try_into()?))
}

fn read_u32(data: &[u8], pos: &mut usize) -> anyhow::Result<u32> {
    Ok(u32::from_le_bytes(read_bytes(data, pos, 4)?.try_into()?))
}

fn read_i32(data: &[u8], pos: &mut usize) -> anyhow::Result<i32> {
    Ok(i32::from_le_bytes(read_bytes(data, pos, 4)?.try_into()?))
}

#[derive(Debug, Clone)]
struct MiniZipEntry {
    compressed_size: u64,
    uncompressed_size: u64,
    data_offset: u64,
    compression_method: u16,
}

#[derive(Debug, Clone)]
struct MiniZipArchive {
    path: PathBuf,
    entries: BTreeMap<String, MiniZipEntry>,
}

impl MiniZipArchive {
    fn open(path: &Path) -> anyhow::Result<Self> {
        let mut file = fs::File::open(path)?;
        let len = file.metadata()?.len();
        let tail_len = len.min(66_000) as usize;
        file.seek(SeekFrom::End(-(tail_len as i64)))?;
        let mut tail = vec![0u8; tail_len];
        file.read_exact(&mut tail)?;
        let eocd_pos = tail
            .windows(4)
            .rposition(|window| window == b"PK\x05\x06")
            .ok_or_else(|| anyhow::anyhow!("zip EOCD not found in {}", path.display()))?;
        let eocd = &tail[eocd_pos..];
        if eocd.len() < 22 {
            anyhow::bail!("truncated zip EOCD");
        }
        let central_size = u32::from_le_bytes(eocd[12..16].try_into()?) as u64;
        let central_offset = u32::from_le_bytes(eocd[16..20].try_into()?) as u64;
        let mut central = vec![0u8; central_size as usize];
        file.seek(SeekFrom::Start(central_offset))?;
        file.read_exact(&mut central)?;
        let mut pos = 0usize;
        let mut entries = BTreeMap::new();
        while pos + 46 <= central.len() {
            if &central[pos..pos + 4] != b"PK\x01\x02" {
                break;
            }
            let compression_method = u16::from_le_bytes(central[pos + 10..pos + 12].try_into()?);
            let compressed_size =
                u32::from_le_bytes(central[pos + 20..pos + 24].try_into()?) as u64;
            let uncompressed_size =
                u32::from_le_bytes(central[pos + 24..pos + 28].try_into()?) as u64;
            let name_len = u16::from_le_bytes(central[pos + 28..pos + 30].try_into()?) as usize;
            let extra_len = u16::from_le_bytes(central[pos + 30..pos + 32].try_into()?) as usize;
            let comment_len = u16::from_le_bytes(central[pos + 32..pos + 34].try_into()?) as usize;
            let local_offset = u32::from_le_bytes(central[pos + 42..pos + 46].try_into()?) as u64;
            let name_start = pos + 46;
            let name_end = name_start + name_len;
            if name_end > central.len() {
                anyhow::bail!("truncated zip central directory name");
            }
            let name = String::from_utf8_lossy(&central[name_start..name_end]).to_string();
            let data_offset = local_data_offset(&mut file, local_offset)?;
            entries.insert(
                name,
                MiniZipEntry {
                    compressed_size,
                    uncompressed_size,
                    data_offset,
                    compression_method,
                },
            );
            pos = name_end + extra_len + comment_len;
        }
        Ok(Self {
            path: path.to_path_buf(),
            entries,
        })
    }

    fn entry(&self, name: &str) -> anyhow::Result<&MiniZipEntry> {
        self.entries
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("zip entry {name:?} not found"))
    }

    fn read_entry(&self, name: &str) -> anyhow::Result<Vec<u8>> {
        let entry = self.entry(name)?;
        if entry.compression_method != 0 {
            anyhow::bail!("zip entry {name:?} is compressed; only stored entries are supported");
        }
        let mut file = fs::File::open(&self.path)?;
        file.seek(SeekFrom::Start(entry.data_offset))?;
        let mut data = vec![0u8; entry.uncompressed_size as usize];
        file.read_exact(&mut data)?;
        Ok(data)
    }

    fn copy_entry_to(&self, name: &str, writer: &mut dyn Write) -> std::io::Result<()> {
        let entry = self.entry(name).map_err(anyhow_to_io)?;
        if entry.compression_method != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("zip entry {name:?} is compressed"),
            ));
        }
        let mut file = fs::File::open(&self.path)?;
        file.seek(SeekFrom::Start(entry.data_offset))?;
        let mut limited = file.take(entry.compressed_size);
        std::io::copy(&mut limited, writer)?;
        Ok(())
    }
}

fn local_data_offset(file: &mut fs::File, local_offset: u64) -> anyhow::Result<u64> {
    let mut header = [0u8; 30];
    file.seek(SeekFrom::Start(local_offset))?;
    file.read_exact(&mut header)?;
    if &header[0..4] != b"PK\x03\x04" {
        anyhow::bail!("invalid zip local header");
    }
    let name_len = u16::from_le_bytes(header[26..28].try_into()?) as u64;
    let extra_len = u16::from_le_bytes(header[28..30].try_into()?) as u64;
    Ok(local_offset + 30 + name_len + extra_len)
}

fn anyhow_to_io(error: anyhow::Error) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, error.to_string())
}

fn read_json(path: impl AsRef<Path>) -> anyhow::Result<Value> {
    let text = fs::read_to_string(path)?;
    Ok(serde_json::from_str(&text)?)
}

#[cfg(test)]
#[test]
fn a_lora_is_added_to_the_weight_it_names() {
    let dir = std::env::temp_dir().join(format!("hipfire-lora-merge-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let bytes =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let lora = dir.join("lora.safetensors");
    let header = json!({
        "transformer.a.lora_A.weight": {"dtype": "F32", "shape": [1, 3], "data_offsets": [0, 12]},
        "transformer.a.lora_B.weight": {"dtype": "F32", "shape": [2, 1], "data_offsets": [12, 20]},
        "transformer.a.alpha": {"dtype": "F32", "shape": [], "data_offsets": [20, 24]},
    })
    .to_string();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.as_bytes());
    file.extend(bytes(&[1.0, 2.0, 3.0, 1.0, 10.0, 0.5]));
    fs::write(&lora, file).unwrap();
    let base = dir.join("base");
    fs::write(&base, bytes(&[1.0; 6])).unwrap();
    let entry = |name: &str| DiffusionImportEntry {
        name: name.to_string(),
        quant_type: hipfire_diffusion::QT_DIFFUSION_TENSOR_F32,
        shape: vec![2, 3],
        group_size: 0,
        source: DiffusionImportSource::FileSlice {
            path: base.clone(),
            offset: 0,
            len: 24,
        },
    };
    let mut entries = [entry("transformer/tensors/a.weight")];
    merge_lora(&mut entries, &lora).unwrap();
    let mut merged = Vec::new();
    write_import_entry_payload(&entries[0], &mut merged).unwrap();
    assert_eq!(merged, bytes(&[1.5, 2.0, 2.5, 6.0, 11.0, 16.0]));
    assert!(merge_lora(&mut [entry("transformer/tensors/b.weight")], &lora).is_err());
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(test)]
mod convrot_tests {
    use super::*;

    /// The regular Hadamard as ComfyUI builds it: Kronecker powers of H4.
    fn explicit(n: usize) -> Vec<Vec<f32>> {
        let h4 = [
            [1., 1., 1., -1.],
            [1., 1., -1., 1.],
            [1., -1., 1., 1.],
            [-1., 1., 1., 1.],
        ];
        let mut h = vec![vec![1f32]];
        while h.len() < n {
            let m = h.len();
            let mut k = vec![vec![0f32; 4 * m]; 4 * m];
            for (i, row) in h.iter().enumerate() {
                for (j, v) in row.iter().enumerate() {
                    for (a, h4a) in h4.iter().enumerate() {
                        for (b, h4ab) in h4a.iter().enumerate() {
                            k[i * 4 + a][j * 4 + b] = v * h4ab;
                        }
                    }
                }
            }
            h = k;
        }
        let s = 1.0 / (n as f32).sqrt();
        h.into_iter()
            .map(|r| r.into_iter().map(|v| v * s).collect())
            .collect()
    }

    #[test]
    fn regular_hadamard_matches_kronecker_matrix_and_inverts() {
        for n in [4, 16, 256] {
            let x: Vec<f32> = (0..n).map(|i| ((i * 37 % 11) as f32 - 5.0) / 3.0).collect();
            let h = explicit(n);
            let want: Vec<f32> = h
                .iter()
                .map(|r| r.iter().zip(&x).map(|(a, b)| a * b).sum())
                .collect();
            let mut got = x.clone();
            regular_hadamard(&mut got);
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-4, "n {n}: {g} vs {w}");
            }
            regular_hadamard(&mut got);
            for (g, w) in got.iter().zip(&x) {
                assert!((g - w).abs() < 1e-4, "n {n} twice: {g} vs {w}");
            }
        }
    }
}

#[cfg(test)]
#[test]
fn flux3_names_map_to_the_native_layout() {
    for (bfl, native) in [
        ("encoder.quant_conv.weight", Some("quant_conv.weight")),
        ("decoder.post_quant_conv.bias", Some("post_quant_conv.bias")),
        ("bn.running_var", Some("bn.running_var")),
        ("bn.num_batches_tracked", None),
        ("decoder.conv_in.weight", Some("decoder.conv_in.weight")),
        (
            "decoder.mid.attn_1.q.weight",
            Some("decoder.mid_block.attentions.0.to_q.weight"),
        ),
        (
            "decoder.up.0.block.0.nin_shortcut.weight",
            Some("decoder.up_blocks.3.resnets.0.conv_shortcut.weight"),
        ),
    ] {
        assert_eq!(bfl_vae_tensor_name(bfl).as_deref(), native, "{bfl}");
    }
    assert!(
        flux3_transformer_tensor_name("mode_blocks.image_cond.0.ff.linear_in.weight").is_none()
    );
    assert!(flux3_transformer_tensor_name("x_embedders.image_cond.weight").is_none());
    // Qwen3-VL keeps its vision tower under model.visual (Qwen-Image-2.1).
    assert_eq!(
        qwen25_vl_tensor_name("model.visual.blocks.0.attn.qkv.weight").as_deref(),
        Some("visual.blocks.0.attn.qkv.weight")
    );
    assert!(qwen25_vl_tensor_name("lm_head.weight").is_none());
    assert!(flux3_transformer_tensor_name("mode_blocks.image.0.ff.linear_in.weight").is_some());
}
