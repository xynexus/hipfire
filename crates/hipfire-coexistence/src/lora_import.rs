// SPDX-License-Identifier: Apache-2.0
//! Import external weight adapters into hipfire's `.lora.hfq` container.
//!
//! Sources:
//! - llama.cpp GGUF LoRA (`general.type = adapter`, `adapter.type = lora`), incl.
//!   3-D routed-expert factors (`blk.N.ffn_*_exps.weight.lora_{a,b}`).
//! - PEFT safetensors (`adapter_config.json` + `adapter_model.safetensors`), incl.
//!   `target_parameters` routed-expert factors (A grouped by expert, B rank-major).
//! - projection edits (`<tensor>.B` basis `[d_out, k]` + `<tensor>.s` strength,
//!   meaning `W' = W - s·B Bᵀ W`).
//!
//! Every factor is resolved against the base `.hfq` by name and shape, so the
//! source's naming prefix (`model.`, `model.language_model.`, `blk.N.`) does not
//! matter and a shape mismatch is an error rather than a silent mis-apply.
//! Scales (`alpha/r`, rsLoRA, rank/alpha patterns) are folded into `B`, so the
//! written adapter's `scale = 1` is the source's nominal strength.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use hipfire_runtime::hfq::{is_packed_bf16, HfqFile};
use hipfire_steer::lora::{LoraAdapter, LoraDelta, LoraMeta, LoraTarget};

type Res<T> = Result<T, String>;

/// A source tensor, row-major (outermost dimension first).
struct Src {
    shape: Vec<usize>,
    data: Vec<f32>,
}

/// The base model's weight index: name -> (row-major shape, quant type).
pub struct BaseIndex {
    tensors: HashMap<String, (Vec<usize>, u8)>,
    hidden: usize,
}

impl BaseIndex {
    pub fn open(path: &Path) -> Res<Self> {
        let f = HfqFile::open_index_only(path)
            .map_err(|e| format!("open base {}: {e}", path.display()))?;
        let tensors = f
            .tensors()
            .iter()
            .map(|t| {
                let shape = t.shape.iter().map(|&d| d as usize).collect();
                (t.name.clone(), (shape, t.quant_type))
            })
            .collect();
        let hidden = serde_json::from_str::<serde_json::Value>(&f.metadata_json)
            .ok()
            .and_then(|m| {
                let c = m.get("config")?;
                c.get("hidden_size")
                    .or_else(|| c.get("text_config")?.get("hidden_size"))?
                    .as_u64()
            })
            .unwrap_or(0) as usize;
        Ok(BaseIndex { tensors, hidden })
    }

    fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|(s, _)| s.as_slice())
    }

    /// Whether the loader can fold a delta into this weight exactly (it is stored
    /// as a float), as opposed to needing a runtime hook on a quantized weight.
    pub fn is_float(&self, name: &str) -> bool {
        self.tensors
            .get(name)
            .map(|&(_, qt)| matches!(qt, 1 | 2 | 16) || is_packed_bf16(qt))
            .unwrap_or(false)
    }

    pub fn quant_type(&self, name: &str) -> Option<u8> {
        self.tensors.get(name).map(|&(_, qt)| qt)
    }

    /// Resolve a source module name (`model.layers.3.self_attn.o_proj`, with or
    /// without `.weight`) to the base tensor with the same `layers.N.<rest>`
    /// tail. Exact names win; otherwise the tail must be unique in the base.
    fn resolve(&self, module: &str) -> Option<String> {
        let w = if module.ends_with(".weight") {
            module.to_string()
        } else {
            format!("{module}.weight")
        };
        if self.tensors.contains_key(&w) {
            return Some(w);
        }
        let tail = match w.find("layers.") {
            Some(i) => &w[i..],
            None => w.rsplit_once("model.").map(|(_, t)| t).unwrap_or(&w),
        };
        let hits: Vec<&String> = self
            .tensors
            .keys()
            .filter(|n| {
                n.as_str() == tail
                    || (n.ends_with(tail) && n[..n.len() - tail.len()].ends_with('.'))
            })
            .collect();
        // A bundled MTP/drafter head can repeat a trunk tail (`layers.0...`):
        // prefer the one trunk (`model.`) candidate.
        let trunk: Vec<&&String> = hits.iter().filter(|n| n.starts_with("model.")).collect();
        match (&hits[..], &trunk[..]) {
            ([one], _) => Some((*one).clone()),
            (_, [one]) => Some((**one).clone()),
            _ => None,
        }
    }

    /// Base tensors of layer `n` whose shape is `[d_out, d_in]`.
    fn by_shape_in_layer(&self, n: usize, d_out: usize, d_in: usize) -> Vec<String> {
        let tag = format!("layers.{n}.");
        let mut v: Vec<String> = self
            .tensors
            .iter()
            .filter(|(k, (s, _))| {
                k.contains(&tag) && !k.contains(".experts.") && s[..] == [d_out, d_in]
            })
            .map(|(k, _)| k.clone())
            .collect();
        v.sort();
        v
    }

    /// Per-expert tensors `<prefix>.experts.{e}.<proj>.weight` of layer `n` with
    /// shape `[d_out, d_in]`: returns (`<prefix>.experts`, proj, n_experts).
    fn expert_param(&self, n: usize, d_out: usize, d_in: usize) -> Res<(String, String, usize)> {
        let tag = format!("layers.{n}.");
        let mut cands: BTreeMap<(String, String), usize> = BTreeMap::new();
        for (k, (s, _)) in &self.tensors {
            if !k.contains(&tag) || s[..] != [d_out, d_in] {
                continue;
            }
            let Some((pre, rest)) = k.split_once(".experts.") else {
                continue;
            };
            let Some((e, proj)) = rest.split_once('.') else {
                continue;
            };
            if e.parse::<usize>().is_ok() {
                let proj = proj.trim_end_matches(".weight").to_string();
                *cands.entry((format!("{pre}.experts"), proj)).or_default() += 1;
            }
        }
        match cands.len() {
            1 => {
                let ((p, j), n_e) = cands.into_iter().next().unwrap();
                Ok((p, j, n_e))
            }
            0 => Err(format!(
                "layer {n}: no routed-expert weight of shape [{d_out}, {d_in}] in the base"
            )),
            _ => Err(format!(
                "layer {n}: several routed-expert weights have shape [{d_out}, {d_in}]: {:?}",
                cands.keys().collect::<Vec<_>>()
            )),
        }
    }
}

fn layer_of(name: &str) -> Option<usize> {
    let i = name
        .find("layers.")
        .map(|i| i + 7)
        .or_else(|| name.find("blk.").map(|i| i + 4))?;
    name[i..].split('.').next()?.parse().ok()
}

fn rows(data: &[f32], width: usize) -> Vec<Vec<f32>> {
    data.chunks_exact(width).map(<[f32]>::to_vec).collect()
}

/// Columns of a row-major `[d_out, r]` matrix, each scaled.
fn cols(data: &[f32], d_out: usize, r: usize, scale: f32) -> Vec<Vec<f32>> {
    (0..r)
        .map(|j| (0..d_out).map(|i| data[i * r + j] * scale).collect())
        .collect()
}

// ── source readers ───────────────────────────────────────────────────────────

/// Read every tensor of a single `.safetensors` file (pread, no mmap).
fn read_safetensors(path: &Path) -> Res<(BTreeMap<String, Src>, serde_json::Value)> {
    let err = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut f = File::open(path).map_err(err)?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n).map_err(err)?;
    let n = u64::from_le_bytes(n) as usize;
    let mut head = vec![0u8; n];
    f.read_exact(&mut head).map_err(err)?;
    let mut h: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&head).map_err(|e| format!("{}: header: {e}", path.display()))?;
    let meta = h.remove("__metadata__").unwrap_or_default();
    let base = 8 + n as u64;
    let mut out = BTreeMap::new();
    for (name, v) in h {
        let dtype = v["dtype"].as_str().unwrap_or("");
        let shape: Vec<usize> = v["shape"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64())
                    .map(|x| x as usize)
                    .collect()
            })
            .unwrap_or_default();
        let off = &v["data_offsets"];
        let (s, e) = (off[0].as_u64().unwrap_or(0), off[1].as_u64().unwrap_or(0));
        let mut bytes = vec![0u8; (e - s) as usize];
        f.seek(SeekFrom::Start(base + s)).map_err(err)?;
        f.read_exact(&mut bytes).map_err(err)?;
        use hipfire_primitives::conv::{bf16_bits_to_f32, f16_bits_to_f32};
        let data: Vec<f32> = match dtype {
            "F32" => bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            "BF16" => bytes
                .chunks_exact(2)
                .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            "F16" => bytes
                .chunks_exact(2)
                .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            other => {
                return Err(format!(
                    "{}: {name} has unsupported dtype {other}",
                    path.display()
                ))
            }
        };
        if data.len() != shape.iter().product::<usize>() {
            return Err(format!(
                "{}: {name} size does not match its shape",
                path.display()
            ));
        }
        out.insert(name, Src { shape, data });
    }
    Ok((out, meta))
}

/// What the input path holds.
enum Source {
    Gguf(PathBuf),
    Peft {
        weights: PathBuf,
        config: serde_json::Value,
    },
    Edit(PathBuf),
}

fn detect(input: &Path) -> Res<Source> {
    let ext = input.extension().and_then(|e| e.to_str()).unwrap_or("");
    if ext == "gguf" {
        return Ok(Source::Gguf(input.to_path_buf()));
    }
    let (dir, weights) = if input.is_dir() {
        (input.to_path_buf(), input.join("adapter_model.safetensors"))
    } else {
        (
            input.parent().unwrap_or(Path::new(".")).to_path_buf(),
            input.to_path_buf(),
        )
    };
    let cfg = dir.join("adapter_config.json");
    if cfg.is_file() && weights.is_file() {
        let config = serde_json::from_slice(&std::fs::read(&cfg).map_err(|e| e.to_string())?)
            .map_err(|e| format!("{}: {e}", cfg.display()))?;
        if weights.file_name() == Some("adapter_model.safetensors".as_ref()) {
            return Ok(Source::Peft { weights, config });
        }
    }
    if weights.is_file() && ext == "safetensors" {
        return Ok(Source::Edit(weights));
    }
    Err(format!(
        "{}: not a GGUF LoRA, a PEFT adapter (adapter_config.json + \
         adapter_model.safetensors) or a projection-edit safetensors",
        input.display()
    ))
}

// ── llama.cpp GGUF ───────────────────────────────────────────────────────────

/// llama.cpp per-layer slot → HF module tail. Unknown slots fall back to a
/// shape-unique match within the layer.
fn gguf_slot(slot: &str) -> Option<&'static str> {
    Some(match slot {
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_output" => "self_attn.o_proj",
        "attn_qkv" => "linear_attn.in_proj_qkv",
        "attn_gate" => "linear_attn.in_proj_z",
        "ssm_alpha" => "linear_attn.in_proj_a",
        "ssm_beta" => "linear_attn.in_proj_b",
        "ssm_out" => "linear_attn.out_proj",
        "ffn_gate" => "mlp.gate_proj",
        "ffn_up" => "mlp.up_proj",
        "ffn_down" => "mlp.down_proj",
        "ffn_gate_shexp" => "mlp.shared_expert.gate_proj",
        "ffn_up_shexp" => "mlp.shared_expert.up_proj",
        "ffn_down_shexp" => "mlp.shared_expert.down_proj",
        "ffn_gate_inp" => "mlp.gate",
        "ple_key" => "ple.key_proj",
        "ple_value" => "ple.value_proj",
        _ => return None,
    })
}

fn gguf_global(name: &str) -> Option<&'static str> {
    Some(match name {
        "token_embd" => "embed_tokens",
        "output" => "lm_head",
        _ => return None,
    })
}

fn import_gguf(path: &Path, base: &BaseIndex, out: &mut Vec<LoraDelta>) -> Res<String> {
    use hipfire_gguf::{tensor_to_f32, GgufFile, MetaValue};
    let g = GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let kind = g.meta_str("general.type").unwrap_or("");
    let ad = g.meta_str("adapter.type").unwrap_or("");
    if g.meta_str("general.architecture") == Some("controlvector") || ad == "control_vector" {
        return Err(
            "this GGUF is a llama.cpp control vector (residual steering), not a \
                    LoRA; it is not imported by `lora convert`"
                .into(),
        );
    }
    if kind != "adapter" || ad != "lora" {
        return Err(format!(
            "{}: not a GGUF LoRA (general.type={kind:?}, adapter.type={ad:?})",
            path.display()
        ));
    }
    let alpha = match g.meta("adapter.lora.alpha") {
        Some(MetaValue::F32(a)) => *a,
        Some(MetaValue::F64(a)) => *a as f32,
        _ => 0.0,
    };
    let mut pairs: BTreeMap<String, (Option<Src>, Option<Src>)> = BTreeMap::new();
    for t in &g.tensors {
        let (stem, ab) = match t.name.rsplit_once('.') {
            Some((s, "lora_a")) => (s, 0),
            Some((s, "lora_b")) => (s, 1),
            _ => continue,
        };
        let mut shape = t.shape.clone();
        shape.reverse(); // ggml ne0-first → row-major
        let src = Src {
            shape,
            data: tensor_to_f32(t, g.tensor_data(t)),
        };
        let e = pairs.entry(stem.to_string()).or_default();
        if ab == 0 {
            e.0 = Some(src)
        } else {
            e.1 = Some(src)
        }
    }
    for (stem, (a, b)) in pairs {
        let (Some(a), Some(b)) = (a, b) else {
            return Err(format!("{stem}: lora_a/lora_b pair incomplete"));
        };
        let module = stem.trim_end_matches(".weight");
        // Rank is the dimension A and B share: A [r, d_in] / B [d_out, r] usually,
        // A [vocab, r] / B [hidden, r] for an embedding, [E, r, d_in] for experts.
        let r = match a.shape[..] {
            [_, r, _] => r,
            [r0, r1] if b.shape.get(1) == Some(&r0) => {
                let _ = r1;
                r0
            }
            [_, r1] => r1,
            _ => return Err(format!("{stem}: lora_a has rank-{} shape", a.shape.len())),
        };
        // llama.cpp: scale = alpha / rank, alpha 0 meaning 1.
        let scale = if alpha == 0.0 { 1.0 } else { alpha / r as f32 };
        if a.shape.len() == 3 {
            // [E, r, d_in] / [E, d_out, r]
            let (n_e, d_in, d_out) = (a.shape[0], a.shape[2], b.shape[1]);
            let n = layer_of(module).ok_or_else(|| format!("{stem}: no layer index"))?;
            let (pre, proj, base_e) = base.expert_param(n, d_out, d_in)?;
            if base_e != n_e {
                return Err(format!("{stem}: {n_e} experts vs {base_e} in the base"));
            }
            for e in 0..n_e {
                let ae = &a.data[e * r * d_in..(e + 1) * r * d_in];
                let be = &b.data[e * d_out * r..(e + 1) * d_out * r];
                out.push(LoraDelta {
                    target: LoraTarget::Weight {
                        tensor: format!("{pre}.{e}.{proj}.weight"),
                    },
                    a: rows(ae, d_in),
                    b: cols(be, d_out, r, scale),
                });
            }
            continue;
        }
        let (d_in, d_out) = (a.shape[1], b.shape[0]);
        let tensor = if let Some(t) = gguf_global(module) {
            base.resolve(&format!("model.{t}"))
                .or_else(|| base.resolve(t))
                .ok_or_else(|| format!("{stem}: base has no {t}"))?
        } else {
            let n = layer_of(module).ok_or_else(|| format!("{stem}: unrecognised tensor"))?;
            let slot = module.splitn(3, '.').nth(2).unwrap_or("");
            match gguf_slot(slot).and_then(|t| base.resolve(&format!("layers.{n}.{t}"))) {
                Some(t) => t,
                None => {
                    let c = base.by_shape_in_layer(n, d_out, d_in);
                    match &c[..] {
                        [one] => one.clone(),
                        _ => {
                            return Err(format!(
                                "{stem}: can't map slot {slot:?}; {} base tensors in layer {n} \
                                 have shape [{d_out}, {d_in}]: {c:?}",
                                c.len()
                            ))
                        }
                    }
                }
            }
        };
        out.push(weight_delta(base, &tensor, &a, &b, scale, &stem)?);
    }
    Ok(g.meta_str("general.name")
        .unwrap_or("gguf-lora")
        .to_string())
}

/// A 2-D LoRA pair on base `tensor` (`W [d_out, d_in]`), normalised to
/// `ΔW = B A`. Usual layout: `A [r, d_in]`, `B [d_out, r]`. llama.cpp stores
/// embedding factors the other way round (`A [vocab, r]`, `B [hidden, r]`, so
/// `ΔW[v, h] = Σ_j A[v, j]·B[h, j]`); the shapes tell the two apart.
fn weight_delta(
    base: &BaseIndex,
    tensor: &str,
    a: &Src,
    b: &Src,
    scale: f32,
    src: &str,
) -> Res<LoraDelta> {
    let ws = base
        .shape(tensor)
        .ok_or_else(|| format!("{src}: {tensor} not in base"))?;
    let (ra, ca) = (a.shape[0], a.shape[1]);
    let (rb, cb) = (b.shape[0], b.shape[1]);
    let (am, bm) = if ws == [rb, ca] && ra == cb {
        (rows(&a.data, ca), cols(&b.data, rb, cb, scale))
    } else if ws == [ra, rb] && ca == cb {
        (cols(&b.data, rb, cb, 1.0), cols(&a.data, ra, ca, scale))
    } else {
        return Err(format!(
            "{src}: factors A{:?} B{:?} don't fit base {tensor} {ws:?}",
            a.shape, b.shape
        ));
    };
    Ok(LoraDelta {
        target: LoraTarget::Weight {
            tensor: tensor.to_string(),
        },
        a: am,
        b: bm,
    })
}

// ── PEFT ─────────────────────────────────────────────────────────────────────

/// rank/alpha pattern lookup: PEFT keys match a module by exact name or name
/// suffix (`...layers.3.self_attn.o_proj` matches key `self_attn.o_proj`).
fn pattern<'a>(
    cfg: &'a serde_json::Value,
    key: &str,
    module: &str,
) -> Option<&'a serde_json::Value> {
    let m = cfg.get(key)?.as_object()?;
    m.iter()
        .find(|(k, _)| module == k.as_str() || module.ends_with(&format!(".{k}")))
        .map(|(_, v)| v)
}

fn import_peft(
    weights: &Path,
    cfg: &serde_json::Value,
    base: &BaseIndex,
    out: &mut Vec<LoraDelta>,
) -> Res<String> {
    if cfg.get("peft_type").and_then(|v| v.as_str()) != Some("LORA") {
        return Err(format!("unsupported peft_type {:?}", cfg.get("peft_type")));
    }
    for flag in ["use_dora", "fan_in_fan_out"] {
        if cfg.get(flag).and_then(|v| v.as_bool()) == Some(true) {
            return Err(format!("PEFT `{flag}` adapters are not supported"));
        }
    }
    if let Some(l) = cfg.get("lora_B_layout").and_then(|v| v.as_str()) {
        if l != "rank_major" {
            return Err(format!("PEFT expert lora_B_layout {l:?} is not supported"));
        }
    }
    let r0 = cfg.get("r").and_then(|v| v.as_f64()).unwrap_or(8.0);
    let a0 = cfg.get("lora_alpha").and_then(|v| v.as_f64()).unwrap_or(r0);
    let rs = cfg.get("use_rslora").and_then(|v| v.as_bool()) == Some(true);
    let (tensors, _) = read_safetensors(weights)?;

    // module path (wrapper prefixes stripped) → (A, B)
    let mut pairs: BTreeMap<String, (Option<Src>, Option<Src>)> = BTreeMap::new();
    let mut embeds: BTreeMap<String, (Option<Src>, Option<Src>)> = BTreeMap::new();
    for (name, src) in tensors {
        let (stem, ab) = if let Some(s) = name.strip_suffix(".lora_A.weight") {
            (s, 0)
        } else if let Some(s) = name.strip_suffix(".lora_B.weight") {
            (s, 1)
        } else if let Some(s) = name
            .strip_suffix(".lora_embedding_A")
            .or_else(|| name.strip_suffix(".lora_embedding_A.weight"))
        {
            (s, 2)
        } else if let Some(s) = name
            .strip_suffix(".lora_embedding_B")
            .or_else(|| name.strip_suffix(".lora_embedding_B.weight"))
        {
            (s, 3)
        } else {
            continue; // modules_to_save copies etc. are reported by the caller's count
        };
        let module = stem
            .strip_prefix("base_model.model.")
            .unwrap_or(stem)
            .replace(".base_layer", "");
        // Nested ParamWrappers on one module (`experts` + `experts.base_layer`)
        // collide after stripping; keep them apart by the original stem.
        let key = if stem.ends_with(".base_layer") {
            format!("{module}#inner")
        } else {
            module
        };
        if ab >= 2 {
            let e = embeds.entry(key).or_default();
            if ab == 2 {
                e.0 = Some(src)
            } else {
                e.1 = Some(src)
            }
            continue;
        }
        let e = pairs.entry(key).or_default();
        if ab == 0 {
            e.0 = Some(src)
        } else {
            e.1 = Some(src)
        }
    }
    // PEFT embedding LoRA: A [r, vocab], B [hidden, r], ΔW[v, h] = Σ_j A[j, v]·B[h, j].
    for (module, (a, b)) in embeds {
        let (Some(a), Some(b)) = (a, b) else {
            return Err(format!("{module}: lora_embedding_A/B pair incomplete"));
        };
        let t = base
            .resolve(&module)
            .ok_or_else(|| format!("{module}: not in the base"))?;
        let (r, vocab, hidden) = (a.shape[0], a.shape[1], b.shape[0]);
        if base.shape(&t) != Some(&[vocab, hidden]) || b.shape[1] != r {
            return Err(format!(
                "{module}: embedding factors A{:?} B{:?} don't fit {t}",
                a.shape, b.shape
            ));
        }
        let rk = pattern(cfg, "rank_pattern", &module)
            .and_then(|v| v.as_f64())
            .unwrap_or(r0);
        let al = pattern(cfg, "alpha_pattern", &module)
            .and_then(|v| v.as_f64())
            .unwrap_or(a0);
        let scale = if rs { al / rk.sqrt() } else { al / rk } as f32;
        out.push(LoraDelta {
            target: LoraTarget::Weight { tensor: t },
            a: cols(&b.data, hidden, r, 1.0),
            b: rows(&a.data, vocab)
                .into_iter()
                .map(|v| v.into_iter().map(|x| x * scale).collect())
                .collect(),
        });
    }
    for (key, (a, b)) in pairs {
        let module = key.trim_end_matches("#inner").to_string();
        let (Some(a), Some(b)) = (a, b) else {
            return Err(format!("{module}: lora_A/lora_B pair incomplete"));
        };
        if a.shape.len() != 2 || b.shape.len() != 2 {
            return Err(format!("{module}: expected 2-D PEFT factors"));
        }
        let (ar, d_in) = (a.shape[0], a.shape[1]);
        let (d_out, bc) = (b.shape[0], b.shape[1]);
        if ar != bc {
            return Err(format!("{module}: A rows {ar} != B cols {bc}"));
        }
        let r = pattern(cfg, "rank_pattern", &module)
            .and_then(|v| v.as_f64())
            .unwrap_or(r0);
        let alpha = pattern(cfg, "alpha_pattern", &module)
            .and_then(|v| v.as_f64())
            .unwrap_or(a0);
        let scale = if rs { alpha / r.sqrt() } else { alpha / r } as f32;

        if let Some(t) = base
            .resolve(&module)
            .filter(|t| base.shape(t) == Some(&[d_out, d_in]))
        {
            if ar as f64 != r {
                return Err(format!("{module}: factor rank {ar} != configured r {r}"));
            }
            out.push(weight_delta(base, &t, &a, &b, scale, &module)?);
            continue;
        }
        // target_parameters on stacked routed experts: A [E·r, d_in] grouped by
        // expert, B [d_out, E·r] rank-major (column j·E + e).
        let n = layer_of(&module).ok_or_else(|| format!("{module}: not in the base"))?;
        let (pre, proj, n_e) = base
            .expert_param(n, d_out, d_in)
            .map_err(|e| format!("{module}: no base tensor {d_out}x{d_in}; {e}"))?;
        if ar % n_e != 0 || (ar / n_e) as f64 != r {
            return Err(format!(
                "{module}: {ar} factor rows don't split into {n_e} experts of rank {r}"
            ));
        }
        let r = ar / n_e;
        for e in 0..n_e {
            let ae = &a.data[e * r * d_in..(e + 1) * r * d_in];
            let be: Vec<Vec<f32>> = (0..r)
                .map(|j| {
                    (0..d_out)
                        .map(|i| b.data[i * bc + j * n_e + e] * scale)
                        .collect()
                })
                .collect();
            out.push(LoraDelta {
                target: LoraTarget::Weight {
                    tensor: format!("{pre}.{e}.{proj}.weight"),
                },
                a: rows(ae, d_in),
                b: be,
            });
        }
    }
    Ok(cfg
        .get("base_model_name_or_path")
        .and_then(|v| v.as_str())
        .map(|b| format!("peft-lora on {b}"))
        .unwrap_or_else(|| "peft-lora".into()))
}

// ── projection edits ─────────────────────────────────────────────────────────

fn import_edit(path: &Path, base: &BaseIndex, out: &mut Vec<LoraDelta>) -> Res<String> {
    let (tensors, _) = read_safetensors(path)?;
    let mut n = 0;
    for (name, basis) in &tensors {
        let Some(stem) = name.strip_suffix(".B") else {
            continue;
        };
        let s = tensors
            .get(&format!("{stem}.s"))
            .and_then(|t| t.data.first().copied())
            .ok_or_else(|| format!("{stem}: basis without a .s strength"))?;
        let [d_out, k] = basis.shape[..] else {
            return Err(format!("{name}: basis must be 2-D [d_out, k]"));
        };
        // W' = W - s·U Uᵀ W  ⇒  WeightOut with A = Uᵀ, B = -s·U
        let a: Vec<Vec<f32>> = (0..k)
            .map(|j| (0..d_out).map(|i| basis.data[i * k + j]).collect())
            .collect();
        let b: Vec<Vec<f32>> = a
            .iter()
            .map(|c| c.iter().map(|x| -s * x).collect())
            .collect();
        let targets: Vec<String> = match base.resolve(stem) {
            Some(t) if base.shape(&t).map(|s| s[0]) == Some(d_out) => vec![t],
            _ => {
                // stacked routed experts `...experts.<proj>`: the edit applies to
                // every expert's output.
                let (pre, proj) = stem
                    .rsplit_once(".experts.")
                    .ok_or_else(|| format!("{stem}: not in the base"))?;
                let pre = base
                    .resolve(&format!("{pre}.experts.0.{proj}"))
                    .ok_or_else(|| format!("{stem}: not in the base"))?;
                let pre = pre
                    .trim_end_matches(&format!(".0.{proj}.weight"))
                    .to_string();
                (0..)
                    .map(|e| format!("{pre}.{e}.{proj}.weight"))
                    .take_while(|t| base.shape(t).is_some())
                    .collect()
            }
        };
        for t in targets {
            if base.shape(&t).map(|s| s[0]) != Some(d_out) {
                return Err(format!("{stem}: basis rows {d_out} != {t} output rows"));
            }
            out.push(LoraDelta {
                target: LoraTarget::WeightOut { tensor: t },
                a: a.clone(),
                b: b.clone(),
            });
        }
        n += 1;
    }
    if n == 0 {
        return Err(format!("{}: no `<tensor>.B` bases found", path.display()));
    }
    Ok("projection-edit".into())
}

// ── entry point ──────────────────────────────────────────────────────────────

/// Import `input` (GGUF LoRA, PEFT dir/file or projection edit) against `base`.
pub fn import_adapter(
    input: &Path,
    base_path: &Path,
    id: Option<&str>,
) -> Res<(LoraAdapter, BaseIndex)> {
    let base = BaseIndex::open(base_path)?;
    let mut deltas = Vec::new();
    let name = match detect(input)? {
        Source::Gguf(p) => import_gguf(&p, &base, &mut deltas)?,
        Source::Peft { weights, config } => import_peft(&weights, &config, &base, &mut deltas)?,
        Source::Edit(p) => import_edit(&p, &base, &mut deltas)?,
    };
    let layers: Vec<usize> = deltas
        .iter()
        .filter_map(|d| match &d.target {
            LoraTarget::Weight { tensor } | LoraTarget::WeightOut { tensor } => layer_of(tensor),
            LoraTarget::Residual { layer } => Some(*layer),
        })
        .collect();
    let adapter = LoraAdapter {
        id: id.map(String::from).unwrap_or(name),
        scale: 1.0,
        meta: LoraMeta {
            mode: "lora".into(),
            strength: 1.0,
            layer_start: layers.iter().copied().min().unwrap_or(0),
            layer_end: layers.iter().copied().max().map_or(0, |m| m + 1),
            hidden: base.hidden,
            base_model_sha256: None,
        },
        deltas,
    };
    Ok((adapter, base))
}

/// One line per (tensor family, apply mode): how the runtime would take it.
pub fn report(adapter: &LoraAdapter, base: &BaseIndex) -> String {
    let mut fam: BTreeMap<(String, &str, String, usize), usize> = BTreeMap::new();
    for d in &adapter.deltas {
        let (t, kind) = match &d.target {
            LoraTarget::Weight { tensor } => (tensor.as_str(), "lora"),
            LoraTarget::WeightOut { tensor } => (tensor.as_str(), "out-edit"),
            LoraTarget::Residual { .. } => ("residual", "residual"),
        };
        let mode = if base.is_float(t) {
            "merge at load".to_string()
        } else {
            format!("runtime (qt {})", base.quant_type(t).unwrap_or(0))
        };
        let family = t
            .split('.')
            .map(|p| if p.parse::<usize>().is_ok() { "N" } else { p })
            .collect::<Vec<_>>()
            .join(".");
        *fam.entry((family, kind, mode, d.rank())).or_default() += 1;
    }
    let mut s = format!(
        "{}: {} deltas, layers {}..{}\n",
        adapter.id,
        adapter.deltas.len(),
        adapter.meta.layer_start,
        adapter.meta.layer_end
    );
    for ((f, kind, mode, r), n) in fam {
        s += &format!("  {n:6} × {f}  {kind} r{r}  {mode}\n");
    }
    s
}
