// SPDX-License-Identifier: Apache-2.0
//! Weight-site LoRA on the trunk's projections.
//!
//! An imported adapter (`hipfire lora convert`) names base weights by tensor
//! name. The ones this arch applies at run time sit on the quantized
//! projections whose output feeds the residual stream (attention `o_proj`,
//! DeltaNet `out_proj`, the shared expert's `down`): each carries a
//! [`SiteLoras`] that adds `scale · B(A·x)` (or `B(A·y)` for an output-side
//! edit) right after the projection, on every forward path. Targets stored as
//! floats on the host (the embedding) are merged in place instead.

use hipfire_rdna::{DType, Gpu, GpuTensor, HipResult};
use hipfire_steer::lora::{LoraAdapter, LoraTarget};

/// One delta at one projection: bf16 `a [r, d_in]`, bf16 `b [d_out, r]`.
pub struct LoraSite {
    pub id: String,
    a: GpuTensor,
    b: GpuTensor,
    r: usize,
    d_in: usize,
    d_out: usize,
    /// `B(A·y)` on the projection's output rather than its input.
    out_side: bool,
    pub scale: f32,
    /// False for a view into an [`ExpertLoras`] pool (freed with the pool).
    owned: bool,
}

impl LoraSite {
    fn free(self, gpu: &mut Gpu) {
        if self.owned {
            let _ = gpu.free_tensor(self.a);
            let _ = gpu.free_tensor(self.b);
        }
    }
}

/// The deltas stacked on one projection, plus a view of the trunk-wide `[rows,
/// r]` scratch they share (ops on one stream run in order, so one buffer serves
/// every site).
#[derive(Default)]
pub struct SiteLoras {
    sites: Vec<LoraSite>,
    t: Option<GpuTensor>,
    t_cap: usize,
}

impl SiteLoras {
    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    /// `y[row] += Σ scale · B(A·x[row])` over `n` rows. `x` is the projection's
    /// (unrotated, f32) input, `y` its f32 output, before anything consumes it.
    /// Rows are contiguous: `x [n, d_in]`, `y [n, d_out]`.
    pub fn apply(&self, gpu: &mut Gpu, x: &GpuTensor, y: &GpuTensor, n: usize) -> HipResult<()> {
        let Some(t) = self.t.as_ref() else {
            return Ok(());
        };
        for s in self.sites.iter().filter(|s| s.scale != 0.0) {
            if n * s.r > self.t_cap {
                return Err(hipfire_rdna::HipError::new(
                    0,
                    &format!(
                        "lora: {n} rows x rank {} exceed the {}-float scratch",
                        s.r, self.t_cap
                    ),
                ));
            }
            let src = if s.out_side { y } else { x };
            gpu.lora_rows(
                &s.a,
                &s.b,
                src,
                y,
                t,
                [s.r, s.d_in, s.d_out],
                n,
                [s.d_in, s.d_out],
                s.scale,
            )?;
        }
        Ok(())
    }

    pub fn set_scale(&mut self, id: &str, scale: f32) -> bool {
        let mut hit = false;
        for s in self.sites.iter_mut().filter(|s| s.id == id) {
            s.scale = scale;
            hit = true;
        }
        hit
    }

    /// Drop every site of adapter `id`; true when one was there.
    pub fn remove(&mut self, gpu: &mut Gpu, id: &str) -> bool {
        let before = self.sites.len();
        let (gone, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut self.sites)
            .into_iter()
            .partition(|s| s.id == id);
        self.sites = keep;
        for s in gone {
            s.free(gpu);
        }
        self.sites.len() != before
    }

    pub fn free(self, gpu: &mut Gpu) {
        for s in self.sites {
            s.free(gpu);
        }
    }

    pub fn scales(&self) -> Vec<(String, f32)> {
        self.sites.iter().map(|s| (s.id.clone(), s.scale)).collect()
    }

    pub fn ids(&self) -> impl Iterator<Item = &str> {
        self.sites.iter().map(|s| s.id.as_str())
    }
}

/// Which trunk projection a tensor name is, if a runtime site exists for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    AttnOut,
    GdnOut,
    SharedDown,
    /// Routed expert `e`'s `down_proj` / fused `gate_up_proj`.
    ExpertDown(usize),
    ExpertGateUp(usize),
    PleKey,
    PleValue,
}

/// `model.language_model.layers.{L}.<proj>.weight` → `(L, site)`.
pub fn site_of(tensor: &str) -> Option<(usize, Site)> {
    let rest = &tensor[tensor.find("layers.")? + 7..];
    let (l, proj) = rest.split_once('.')?;
    let site = match proj {
        "self_attn.o_proj.weight" => Site::AttnOut,
        "linear_attn.out_proj.weight" => Site::GdnOut,
        "mlp.shared_expert.down_proj.weight" => Site::SharedDown,
        "ple.key_proj.weight" => Site::PleKey,
        "ple.value_proj.weight" => Site::PleValue,
        p => {
            let (e, w) = p.strip_prefix("mlp.experts.")?.split_once('.')?;
            let e = e.parse().ok()?;
            match w {
                "down_proj.weight" => Site::ExpertDown(e),
                "gate_up_proj.weight" => Site::ExpertGateUp(e),
                _ => return None,
            }
        }
    };
    // `mtp.layers.0...` is the MTP head's, not the trunk's.
    if tensor.starts_with("mtp") {
        return None;
    }
    Some((l.parse().ok()?, site))
}

fn bf16(v: impl Iterator<Item = f32>) -> Vec<u8> {
    v.flat_map(|x| hipfire_primitives::conv::f32_to_bf16_bits(x).to_le_bytes())
        .collect()
}

/// Upload one delta. `b` arrives as columns (`b[j]` has `d_out` entries); the
/// kernel wants `[d_out, r]` row-major.
pub fn upload_site(
    gpu: &mut Gpu,
    id: &str,
    scale: f32,
    a_rows: &[Vec<f32>],
    b_cols: &[Vec<f32>],
    out_side: bool,
) -> HipResult<LoraSite> {
    let (r, d_in, d_out) = (a_rows.len(), a_rows[0].len(), b_cols[0].len());
    let a = gpu.upload_raw(&bf16(a_rows.iter().flatten().copied()), &[r * d_in * 2])?;
    let b = gpu.upload_raw(
        &bf16((0..d_out).flat_map(|o| b_cols.iter().map(move |c| c[o]))),
        &[d_out * r * 2],
    )?;
    Ok(LoraSite {
        id: id.to_string(),
        a,
        b,
        r,
        d_in,
        d_out,
        out_side,
        scale,
        owned: true,
    })
}

/// Routed-expert deltas of one layer. Each adapter's experts share ONE device
/// buffer: thousands of rank-1 factors as separate allocations would each pay
/// the GTT allocator's 2 MiB rounding.
#[derive(Default)]
pub struct ExpertLoras {
    down: std::collections::HashMap<usize, SiteLoras>,
    gate_up: std::collections::HashMap<usize, SiteLoras>,
    pools: Vec<(String, GpuTensor)>,
}

/// One routed-expert delta to pack: `(expert, gate_up?, a_rows, b_cols, out_side)`.
pub type ExpertDelta<'a> = (usize, bool, &'a [Vec<f32>], &'a [Vec<f32>], bool);

impl ExpertLoras {
    pub fn is_empty(&self) -> bool {
        self.pools.is_empty()
    }

    /// Upload one adapter's deltas for this layer as one pool.
    pub fn attach(
        &mut self,
        gpu: &mut Gpu,
        id: &str,
        scale: f32,
        deltas: &[ExpertDelta],
    ) -> HipResult<()> {
        let mut bytes = Vec::new();
        let mut at = Vec::with_capacity(deltas.len());
        for &(_, _, a, b, _) in deltas {
            let (r, d_out) = (a.len(), b[0].len());
            let a_off = bytes.len();
            bytes.extend(bf16(a.iter().flatten().copied()));
            let b_off = bytes.len();
            bytes.extend(bf16((0..d_out).flat_map(|o| b.iter().map(move |c| c[o]))));
            at.push((a_off, b_off, r));
        }
        let pool = gpu.upload_raw(&bytes, &[bytes.len()])?;
        for (&(e, gu, a, b, out_side), (a_off, b_off, r)) in deltas.iter().zip(at) {
            let (d_in, d_out) = (a[0].len(), b[0].len());
            let site = LoraSite {
                id: id.to_string(),
                a: pool.sub_offset(a_off, r * d_in * 2),
                b: pool.sub_offset(b_off, d_out * r * 2),
                r,
                d_in,
                d_out,
                out_side,
                scale,
                owned: false,
            };
            let map = if gu {
                &mut self.gate_up
            } else {
                &mut self.down
            };
            map.entry(e).or_default().push(site);
        }
        self.pools.push((id.to_string(), pool));
        Ok(())
    }

    /// Expert `e`'s `down` deltas onto its rows: `inter [n, mi]` → `eo [n, hidden]`.
    pub fn apply_down(
        &self,
        gpu: &mut Gpu,
        e: usize,
        inter: &GpuTensor,
        eo: &GpuTensor,
        n: usize,
    ) -> HipResult<()> {
        match self.down.get(&e) {
            Some(s) => s.apply(gpu, inter, eo, n),
            None => Ok(()),
        }
    }

    /// Expert `e`'s `gate_up` deltas: `x [n, hidden]` → `gu [n, 2·mi]`.
    pub fn apply_gate_up(
        &self,
        gpu: &mut Gpu,
        e: usize,
        x: &GpuTensor,
        gu: &GpuTensor,
        n: usize,
    ) -> HipResult<()> {
        match self.gate_up.get(&e) {
            Some(s) => s.apply(gpu, x, gu, n),
            None => Ok(()),
        }
    }

    pub fn all_mut(&mut self) -> impl Iterator<Item = &mut SiteLoras> {
        self.down.values_mut().chain(self.gate_up.values_mut())
    }

    pub fn set_scale(&mut self, id: &str, scale: f32) -> bool {
        let mut hit = false;
        for s in self.all_mut() {
            hit |= s.set_scale(id, scale);
        }
        hit
    }

    pub fn remove(&mut self, gpu: &mut Gpu, id: &str) -> bool {
        for s in self.all_mut() {
            s.remove(gpu, id);
        }
        self.down.retain(|_, s| !s.is_empty());
        self.gate_up.retain(|_, s| !s.is_empty());
        let (gone, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pools)
            .into_iter()
            .partition(|(p, _)| p == id);
        self.pools = keep;
        let hit = !gone.is_empty();
        for (_, t) in gone {
            let _ = gpu.free_tensor(t);
        }
        hit
    }

    pub fn free(self, gpu: &mut Gpu) {
        for (_, t) in self.pools {
            let _ = gpu.free_tensor(t);
        }
    }

    pub fn max_rank(&self) -> usize {
        self.down
            .values()
            .chain(self.gate_up.values())
            .map(|s| s.max_rank())
            .max()
            .unwrap_or(0)
    }

    pub fn bind_scratch(&mut self, t: &GpuTensor, cap: usize) {
        for s in self.all_mut() {
            s.bind_scratch(t, cap);
        }
    }
}

impl SiteLoras {
    pub fn push(&mut self, site: LoraSite) {
        self.sites.push(site);
    }

    pub fn max_rank(&self) -> usize {
        self.sites.iter().map(|s| s.r).max().unwrap_or(0)
    }

    pub fn bind_scratch(&mut self, t: &GpuTensor, cap: usize) {
        self.t = Some(t.sub_offset(0, cap));
        self.t_cap = cap;
    }
}

/// Split an adapter's deltas into the ones this arch can take, grouped by
/// `(layer, site)`, and a list of the targets it cannot (refused as a whole).
#[allow(clippy::type_complexity)]
pub fn plan(
    adapter: &LoraAdapter,
    embed_name: &str,
) -> Result<(Vec<(usize, Site, usize)>, Vec<usize>), String> {
    let mut sites = Vec::new();
    let mut embed = Vec::new();
    let mut unsupported: std::collections::BTreeMap<String, usize> = Default::default();
    for (i, d) in adapter.deltas.iter().enumerate() {
        let (tensor, out_side) = match &d.target {
            LoraTarget::Weight { tensor } => (tensor, false),
            LoraTarget::WeightOut { tensor } => (tensor, true),
            LoraTarget::Residual { .. } => {
                *unsupported
                    .entry("residual (steer) targets".into())
                    .or_default() += 1;
                continue;
            }
        };
        if tensor == embed_name && !out_side {
            embed.push(i);
        } else if let Some((l, s)) = site_of(tensor) {
            sites.push((l, s, i));
        } else {
            let fam = tensor
                .split('.')
                .map(|p| if p.parse::<usize>().is_ok() { "N" } else { p })
                .collect::<Vec<_>>()
                .join(".");
            *unsupported.entry(fam).or_default() += 1;
        }
    }
    if !unsupported.is_empty() {
        let list: Vec<String> = unsupported
            .iter()
            .map(|(k, n)| format!("{n} × {k}"))
            .collect();
        return Err(format!(
            "adapter {:?} targets weights qwen4_exp cannot apply yet: {}",
            adapter.id,
            list.join(", ")
        ));
    }
    Ok((sites, embed))
}

/// Allocate the shared `[rows, r]` scratch for the deltas just attached.
pub fn scratch(gpu: &mut Gpu, rows: usize, rank: usize) -> HipResult<(GpuTensor, usize)> {
    let cap = rows * rank.max(1);
    Ok((gpu.zeros(&[cap], DType::F32)?, cap))
}
