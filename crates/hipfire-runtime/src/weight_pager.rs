// SPDX-License-Identifier: MIT
// Copyright (c) 2026 mad-lab-kbando
// hipfire — see LICENSE and NOTICE in the project root.

//! Weight pager — runtime residency management for MoE/dense weights (MAD-93 v0.1).
//!
//! Hipfire today loads all weights to VRAM at startup. For models that exceed
//! VRAM (Qwen3.5-REAP-97B-A10B is the v0.1 target), we need to keep most experts
//! on host (read from the HFQ file) and page them in to VRAM on demand based on
//! routing decisions made by [`crate::cpu_router::CpuRouter`].
//!
//! ## Architecture (foundational)
//!
//! - **CPU is the scheduler authority.** [`CpuRouter`](crate::cpu_router::CpuRouter)
//!   replicates the per-layer router GEMV on CPU so we know top-k expert indices
//!   without a GPU→CPU sync inside the forward path. The pager consumes those
//!   indices and decides what to fetch / evict.
//! - **Transport is abstracted.** Today it's pread + `hipMemcpyAsync`
//!   ([`PreadH2DTransport`]). In a future commit we drop in
//!   `IoUringP2PTransport` for true NVMe→VRAM DMA without changing anything
//!   above this layer.
//! - **Stable per-weight identity.** [`WeightId`] is a small, hashable enum so
//!   the residency map and the (file_offset, byte_len) lookup table can be
//!   keyed identically. This is what an io_uring submission queue would consume
//!   directly.
//! - **Pager owns its VRAM.** All paged weight allocations route through the
//!   pager (not ad-hoc `gpu.alloc_tensor`), so we can later export the slabs as
//!   `dma_buf` for P2P DMA without reorganizing call sites.
//!
//! ## v0.1 scope
//!
//! - [`Transport`] trait + [`PreadH2DTransport`] impl
//! - [`WeightPager`] with residency map and `ensure_resident` (synchronous, no
//!   real eviction yet — assumes VRAM is large enough)
//! - [`WeightId`] schema covering MoE experts, dense attention, norms, embeds
//!
//! Real eviction, async transfer overlap, and predictive prefetch land in
//! follow-up commits — the trait shapes here are the seams those commits plug
//! into without changing the forward path.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::path::Path;

use hip_bridge::HipResult;
use hipfire_quant_format::QuantType;
use hipfire_rdna::{DType, Gpu, GpuTensor};

use crate::hfq::HfqFile;
use crate::hfq_modules::{HfqModuleKind, HfqModuleRecord, HfqModuleTensor};
use crate::oq_moe::{
    oq4_canonical_to_moe_blocks, oq4_moe_packed_len, oq8_canonical_to_moe_blocks,
    oq8_moe_packed_len, oqplus_compact_to_moe_oq8_blocks,
};

const DIRECT_IO_ALIGN: usize = 4096;

// ---------------------------------------------------------------------------
// Identity: WeightId
// ---------------------------------------------------------------------------

/// Stable identity for a weight that the pager can move between host and VRAM.
///
/// The variants enumerate every kind of weight that participates in paging.
/// For v0.1 only [`WeightId::Expert`] actually pages — the others are listed
/// so the residency map can track them as "always resident" without a special
/// case at the call sites.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightId {
    /// Routed expert weight (one of the 256 experts in Qwen3.5-MoE-A3B).
    /// `role` distinguishes the fused gate_up matrix from the down matrix.
    Expert {
        layer: u16,
        expert: u16,
        role: ExpertRole,
    },
    /// Always-on shared expert (one per layer).
    SharedExpert { layer: u16, role: SharedRole },
    /// Per-layer router weight (small, always-resident in v0.1, but tracked
    /// here so future commits can page it for very large MoE configs).
    Router { layer: u16 },
    /// Dense attention weight (q/k/v/o).
    DenseAttn { layer: u16, role: AttnRole },
    /// RMSNorm gain vector. Tiny but per-layer.
    Norm { layer: u16, kind: NormKind },
    /// Token embedding table (always resident in v0.1).
    Embed,
    /// LM head (often shares storage with Embed; pager tracks separately).
    LmHead,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertRole {
    /// Fused gate || up: shape `[2 * moe_intermediate, hidden]`.
    GateUp,
    /// Down projection: shape `[hidden, moe_intermediate]`.
    Down,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SharedRole {
    Gate,
    Up,
    Down,
    /// Scalar sigmoid gate on the shared-expert add: `[1, hidden]` row vector.
    SigmoidGate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttnRole {
    Q,
    K,
    V,
    O,
    /// Fused QKV when the model stores them as one tensor.
    Qkv,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NormKind {
    /// Pre-attention norm.
    Attn,
    /// Pre-MoE / pre-FFN norm.
    Ffn,
    /// Final norm before LM head.
    Final,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertModuleKey {
    pub layer: u16,
    pub expert: u16,
}

// ---------------------------------------------------------------------------
// Transport: how bytes get from HFQ file to VRAM
// ---------------------------------------------------------------------------

/// Opaque handle for an in-flight or completed transfer. Submit returns one,
/// `wait` consumes a slice of them. v0.1 uses a simple counter; future
/// async-overlap impls will back this with a `hipEvent` or io_uring CQE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransferHandle(u64);

/// Abstraction over how the pager moves bytes from host storage to VRAM.
///
/// **This is the migration seam for the NVMe→VRAM DMA future.** Today's impl
/// ([`PreadH2DTransport`]) does `pread` into a host staging buffer then
/// `hipMemcpyAsync` to VRAM. A future `IoUringP2PTransport` reads directly
/// into VRAM via `dma_buf` + io_uring with no host hop. The pager never sees
/// the difference.
///
/// `fetch` is responsible for both the allocation (so io_uring can use a
/// `dma_buf`-exportable slab when needed) and the transfer. `wait` exists for
/// future async overlap; today's pread path completes synchronously inside
/// `fetch` and `wait` is a no-op.
pub trait Transport: Send {
    /// Allocate a `GpuTensor` (with `DType::Raw`, shape `[len]`) and populate
    /// it with `len` bytes from `hfq_offset` in the HFQ file. Returns the
    /// fresh tensor and a handle that can be waited on.
    ///
    /// In v0.1 the transfer is synchronous (handle is informational); in
    /// follow-ups the transport may submit async and have callers `wait`.
    fn fetch(
        &mut self,
        hfq_offset: usize,
        len: usize,
        gpu: &mut Gpu,
    ) -> HipResult<(GpuTensor, TransferHandle)>;

    /// Read a byte range into host memory for formats whose portable HFQ bytes
    /// must be converted before upload. This is deliberately separate from
    /// `fetch`: pure formats retain direct/pinned transfer behavior, while a
    /// canonical routed OQ module takes the explicit host-repack path.
    fn read_host(&mut self, hfq_offset: usize, len: usize, gpu: &mut Gpu) -> HipResult<Vec<u8>>;

    /// Hint that `[hfq_offset, hfq_offset + len)` will be read soon, so the
    /// kernel can start fetching it while earlier reads are processed. Default:
    /// nothing (a transport that bypasses the page cache gains nothing).
    fn prefetch(&self, _hfq_offset: usize, _len: usize) {}

    /// Hint that `[hfq_offset, hfq_offset + len)` will not be read again, so its
    /// page cache can go. Default: nothing.
    fn drop_cache(&self, _hfq_offset: usize, _len: usize) {}

    /// Block until every handle in `handles` has completed. v0.1 no-op
    /// because `fetch` is synchronous; defined for forward compatibility.
    fn wait(&mut self, handles: &[TransferHandle]) -> HipResult<()>;

    /// Hint: does this transport need pager-allocated VRAM slabs to be
    /// exported as `dma_buf` for P2P DMA? Pager checks this at allocation
    /// time. Default false (host-staged path doesn't care).
    fn requires_dma_buf_alloc(&self) -> bool {
        false
    }

    /// Hint: required alignment for `hfq_offset` in bytes. `O_DIRECT` paths
    /// need 4 KB; pread doesn't care. Pager validates on submit.
    fn alignment(&self) -> usize {
        1
    }
}

/// v0.1 transport: pread the requested byte range from the HFQ file into a
/// reusable host buffer, then upload to VRAM via [`Gpu::upload_raw`]
/// (which internally does `hipMalloc` + `hipMemcpy(H2D)`).
///
/// Synchronous in this commit. A follow-up commit replaces the staging with a
/// pool of pinned (`hipHostMalloc`'d) buffers and uses `hipMemcpyAsync` on a
/// dedicated stream so the next-layer prefetch can overlap with current-layer
/// compute.
pub struct PreadH2DTransport {
    /// Owned file handle for the HFQ file. We open our own (rather than
    /// borrowing `HfqFile`'s) so a future `IoUringP2PTransport` can register
    /// its fd with io_uring + `dma_buf` independently. Path is held alongside
    /// for diagnostics.
    file: File,
    path: std::path::PathBuf,
    /// Reusable host staging buffer. Grows monotonically to the largest
    /// tensor size we've seen.
    staging: Vec<u8>,
    /// Monotonic handle ID. v0.1 fetches complete synchronously, so this is
    /// purely informational; future async impls will key real completion
    /// state on this id.
    next_handle: u64,
}

/// Experimental transport: pread directly into HIP page-locked host memory,
/// then copy to device memory with `hipMemcpyAsync` on the default stream.
///
/// This removes Rust heap staging from the pager path and is the first A/B
/// step before attempting io_uring + dma-buf direct-to-VRAM reads.
pub struct PinnedH2DTransport {
    file: File,
    path: std::path::PathBuf,
    staging: Option<hip_bridge::HostBuffer>,
    staging_len: usize,
    next_handle: u64,
}

/// Experimental direct-I/O transport: read aligned ranges with `O_DIRECT`
/// into a reusable aligned host buffer, then copy the requested subrange to
/// device memory. This bypasses page cache behavior while still staging
/// through host memory.
pub struct DirectH2DTransport {
    file: File,
    path: std::path::PathBuf,
    file_len: usize,
    staging: Option<AlignedHostBuffer>,
    staging_len: usize,
    next_handle: u64,
}

impl PreadH2DTransport {
    /// Open the HFQ file at `path` for paged reads.
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        // Hint sequential-ish access for the page-cache layer. Tensors don't
        // overlap so reads are effectively sequential within a tensor and
        // random across tensors; the kernel's readahead handles the within
        // case correctly with this advice.
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            unsafe {
                libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL);
            }
        }
        Ok(Self {
            file,
            path: path.to_path_buf(),
            staging: Vec::new(),
            next_handle: 0,
        })
    }

    /// Path the transport was opened with. Useful for diagnostics + the
    /// future io_uring impl which needs to register the same path with
    /// io_uring SQE buffers.
    pub fn path(&self) -> &Path {
        &self.path
    }

    fn next_handle(&mut self) -> TransferHandle {
        let h = TransferHandle(self.next_handle);
        self.next_handle += 1;
        h
    }

    /// Read `len` bytes at `offset` into `self.staging[..len]`. Linux uses
    /// `pread` (positional read, no seek state); other platforms fall back
    /// to `seek + read_exact` (correct but loses thread-safety on the file
    /// — a non-issue today since the pager is single-threaded).
    fn pread_into_staging(&mut self, offset: usize, len: usize) -> std::io::Result<()> {
        if self.staging.len() < len {
            self.staging.resize(len, 0);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file
                .read_exact_at(&mut self.staging[..len], offset as u64)?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            self.file.seek(SeekFrom::Start(offset as u64))?;
            self.file.read_exact(&mut self.staging[..len])?;
        }
        Ok(())
    }
}

impl PinnedH2DTransport {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            unsafe {
                libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL);
            }
        }
        Ok(Self {
            file,
            path: path.to_path_buf(),
            staging: None,
            staging_len: 0,
            next_handle: 0,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn next_handle(&mut self) -> TransferHandle {
        let h = TransferHandle(self.next_handle);
        self.next_handle += 1;
        h
    }

    fn ensure_staging(&mut self, len: usize, gpu: &mut Gpu) -> HipResult<()> {
        if self.staging_len >= len {
            return Ok(());
        }
        let buf = gpu.hip.host_malloc(len, 0)?;
        self.staging = Some(buf);
        self.staging_len = len;
        Ok(())
    }

    fn pread_into_staging(&mut self, offset: usize, len: usize) -> std::io::Result<()> {
        let staging = self
            .staging
            .as_mut()
            .expect("PinnedH2DTransport staging must be allocated before pread");
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let dst = unsafe { &mut staging.as_mut_slice()[..len] };
            self.file.read_exact_at(dst, offset as u64)?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let dst = unsafe { &mut staging.as_mut_slice()[..len] };
            self.file.seek(SeekFrom::Start(offset as u64))?;
            self.file.read_exact(dst)?;
        }
        Ok(())
    }
}

impl DirectH2DTransport {
    pub fn open(path: &Path) -> std::io::Result<Self> {
        #[cfg(unix)]
        let file = {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(path)?
        };
        #[cfg(not(unix))]
        let file = {
            let _ = path;
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "DirectH2DTransport requires unix O_DIRECT",
            ));
        };
        let file_len = file.metadata()?.len() as usize;
        Ok(Self {
            file,
            path: path.to_path_buf(),
            file_len,
            staging: None,
            staging_len: 0,
            next_handle: 0,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn next_handle(&mut self) -> TransferHandle {
        let h = TransferHandle(self.next_handle);
        self.next_handle += 1;
        h
    }

    fn ensure_staging(&mut self, len: usize) -> std::io::Result<()> {
        if self.staging_len >= len {
            return Ok(());
        }
        self.staging = Some(AlignedHostBuffer::new(
            len.max(DIRECT_IO_ALIGN),
            DIRECT_IO_ALIGN,
        )?);
        self.staging_len = len.max(DIRECT_IO_ALIGN);
        Ok(())
    }

    fn read_into_staging(&mut self, offset: usize, len: usize) -> std::io::Result<(usize, usize)> {
        let start = align_down(offset, DIRECT_IO_ALIGN);
        let end = offset.checked_add(len).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "range overflow")
        })?;
        let direct_len = align_up(end, DIRECT_IO_ALIGN) - start;
        let rel = offset - start;
        self.ensure_staging(direct_len)?;
        let staging = self
            .staging
            .as_mut()
            .expect("DirectH2DTransport staging must be allocated before read");
        let got =
            read_direct_allow_eof(&self.file, staging.as_mut_slice(direct_len), start as u64)?;
        if got < rel + len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!(
                    "short O_DIRECT read at offset {offset} len {len}: got {got}, need {}",
                    rel + len
                ),
            ));
        }
        Ok((rel, len))
    }
}

impl Transport for DirectH2DTransport {
    fn fetch(
        &mut self,
        hfq_offset: usize,
        len: usize,
        gpu: &mut Gpu,
    ) -> HipResult<(GpuTensor, TransferHandle)> {
        let (rel, copy_len) = self.read_into_staging(hfq_offset, len).map_err(|e| {
            hip_bridge::HipError::new(
                0,
                &format!(
                    "direct read {} bytes at offset {} from {:?} (file_len={}): {}",
                    len, hfq_offset, self.path, self.file_len, e
                ),
            )
        })?;
        let staging = self.staging.as_ref().expect("direct staging");
        let src = &staging.as_slice()[rel..rel + copy_len];
        // Pooled, not `hip.malloc`: eviction returns this buffer to `GpuPool`
        // via `free_tensor`, so allocating outside the pool would make every
        // page-in a fresh HIP allocation while every page-out accumulated in a
        // free-list nothing could reach. See `Gpu::upload_raw_pooled`.
        let buf = gpu.pool_alloc(len)?;
        gpu.hip.memcpy_htod(&buf, src)?;
        Ok((
            GpuTensor {
                buf,
                shape: vec![len],
                dtype: DType::Raw,
            },
            self.next_handle(),
        ))
    }

    fn read_host(&mut self, hfq_offset: usize, len: usize, _gpu: &mut Gpu) -> HipResult<Vec<u8>> {
        let (rel, copy_len) = self.read_into_staging(hfq_offset, len).map_err(|e| {
            hip_bridge::HipError::new(
                0,
                &format!(
                    "direct host read {} bytes at offset {} from {:?}: {}",
                    len, hfq_offset, self.path, e
                ),
            )
        })?;
        let staging = self.staging.as_ref().expect("direct staging");
        Ok(staging.as_slice()[rel..rel + copy_len].to_vec())
    }

    fn wait(&mut self, _handles: &[TransferHandle]) -> HipResult<()> {
        Ok(())
    }
}

impl Transport for PreadH2DTransport {
    fn prefetch(&self, hfq_offset: usize, len: usize) {
        fadvise_willneed(&self.file, hfq_offset, len);
    }

    fn drop_cache(&self, hfq_offset: usize, len: usize) {
        fadvise_dontneed(&self.file, hfq_offset, len);
    }

    fn fetch(
        &mut self,
        hfq_offset: usize,
        len: usize,
        gpu: &mut Gpu,
    ) -> HipResult<(GpuTensor, TransferHandle)> {
        // 1. Host: pread the bytes into our staging buffer.
        self.pread_into_staging(hfq_offset, len).map_err(|e| {
            hip_bridge::HipError::new(
                0,
                &format!("pread {} bytes at offset {}: {}", len, hfq_offset, e),
            )
        })?;
        // 2. GPU: alloc + memcpy_htod via the existing hipfire-rdna helper.
        //    `dtype: Raw` because the pager doesn't care about element layout
        //    — that interpretation belongs to `WeightTensor` at the call site.
        // Pooled — see the note in `DirectH2DTransport::fetch`.
        let tensor = gpu.upload_raw_pooled(&self.staging[..len], &[len])?;
        Ok((tensor, self.next_handle()))
    }

    fn read_host(&mut self, hfq_offset: usize, len: usize, _gpu: &mut Gpu) -> HipResult<Vec<u8>> {
        self.pread_into_staging(hfq_offset, len).map_err(|e| {
            hip_bridge::HipError::new(
                0,
                &format!("pread {} bytes at offset {}: {}", len, hfq_offset, e),
            )
        })?;
        Ok(self.staging[..len].to_vec())
    }

    fn wait(&mut self, _handles: &[TransferHandle]) -> HipResult<()> {
        // Transfers complete synchronously inside `fetch` in v0.1.
        Ok(())
    }
}

impl Transport for PinnedH2DTransport {
    fn prefetch(&self, hfq_offset: usize, len: usize) {
        fadvise_willneed(&self.file, hfq_offset, len);
    }

    fn drop_cache(&self, hfq_offset: usize, len: usize) {
        fadvise_dontneed(&self.file, hfq_offset, len);
    }

    fn fetch(
        &mut self,
        hfq_offset: usize,
        len: usize,
        gpu: &mut Gpu,
    ) -> HipResult<(GpuTensor, TransferHandle)> {
        self.ensure_staging(len, gpu)?;
        self.pread_into_staging(hfq_offset, len).map_err(|e| {
            hip_bridge::HipError::new(
                0,
                &format!("pinned pread {} bytes at offset {}: {}", len, hfq_offset, e),
            )
        })?;
        // Pooled — see the note in `DirectH2DTransport::fetch`.
        let buf = gpu.pool_alloc(len)?;
        let src = &self
            .staging
            .as_ref()
            .ok_or_else(|| hip_bridge::HipError::new(0, "pinned staging buffer missing"))?
            .as_slice()[..len];
        let stream = hip_bridge::Stream::null();
        gpu.hip.memcpy_htod_async(&buf, src, &stream)?;
        gpu.hip.stream_synchronize(&stream)?;
        Ok((
            GpuTensor {
                buf,
                shape: vec![len],
                dtype: DType::Raw,
            },
            self.next_handle(),
        ))
    }

    fn read_host(&mut self, hfq_offset: usize, len: usize, gpu: &mut Gpu) -> HipResult<Vec<u8>> {
        self.ensure_staging(len, gpu)?;
        self.pread_into_staging(hfq_offset, len).map_err(|e| {
            hip_bridge::HipError::new(
                0,
                &format!("pinned pread {} bytes at offset {}: {}", len, hfq_offset, e),
            )
        })?;
        Ok(self
            .staging
            .as_ref()
            .ok_or_else(|| hip_bridge::HipError::new(0, "pinned staging buffer missing"))?
            .as_slice()[..len]
            .to_vec())
    }

    fn wait(&mut self, _handles: &[TransferHandle]) -> HipResult<()> {
        Ok(())
    }
}

fn align_down(v: usize, align: usize) -> usize {
    v & !(align - 1)
}

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

const MODULE_TENSOR_ALIGN: usize = 32;

#[derive(Debug)]
struct PreparedExpertModule {
    bytes: Vec<u8>,
    gate_up_rel: usize,
    down_rel: usize,
    /// Byte length of each role's OWN region, not "the rest of the module".
    /// A consumer that derives a block stride from the view length (the compact
    /// Opus GEMV does: `block_stride = byte_size / blocks`) reads a wrong stride
    /// from an over-long view, and a wrong stride reads the same bytes as a
    /// different format -- silent garbage, not an error.
    gate_up_len: usize,
    down_len: usize,
}

fn module_tensor_shape(tensor: &HfqModuleTensor) -> Result<(usize, usize), WeightPagerError> {
    let [m, k] = tensor.shape.as_slice() else {
        return Err(WeightPagerError::InvalidModule(format!(
            "routed tensor {} must be rank two, got {:?}",
            tensor.name, tensor.shape
        )));
    };
    Ok((*m as usize, *k as usize))
}

/// The device form a PER-EXPERT consumer reads, produced by exactly the calls the
/// resident loader makes.
///
/// This exists as ONE function because the pager previously re-derived it in its
/// own `match`, and the two drifted twice: the compact arms dropped the overlay
/// normalisation, and `Oq8G256` was missing altogether, so a paged oq8 expert was
/// served raw on-disk bytes and produced non-finite logits. A parallel match
/// cannot be kept in step by review; a shared call cannot drift at all.
///
/// `None` means "no per-expert device form for this quant type" — the caller
/// should load resident, not fail.
pub fn per_expert_native_form(
    qt: u8,
    source: &[u8],
    m: usize,
    k: usize,
) -> Option<(Vec<u8>, DType)> {
    // BF16 (a KLD teacher) is its own device form; any lossless BF16 codec is
    // already decoded by the reader.
    if qt == QuantType::BF16.code() && source.len() == m * k * 2 {
        return Some((source.to_vec(), DType::BF16));
    }
    // Compact stays compact; Opus W8 forms take the combined layout.
    if let Some(out) = crate::oq8_arch::oq8_arch_load_allow_compact(qt, source, m, k) {
        return Some(out);
    }
    // ⚠️ `oq4_pack_arch_combined` ASSERTS on a ragged K, and an assert here aborts
    // the process rather than declining one tensor. qwen4_exp's routed `down_proj`
    // is K=640, so this is load-bearing, not defensive.
    if crate::oq4_arch::oq4_arch_unsupported_reason(m, k).is_some() {
        return None;
    }
    // Canonical OQ4 keeps only the SPLIT prefix of the arch combined layout.
    // The per-expert consumers (`weight_gemv` / `weight_gemm` on one expert:
    // qwen4_exp, the only `PerExpertNative` user) read nothing else; the
    // interleaved tail is the `hipfire-dispatch` fused-decode pipeline's, which
    // no paged expert reaches. Uploading it doubled every routed gate_up
    // (1.66 → 3.38 MB) and made Flash-Next's expert table 97 GiB instead of 59.
    crate::oq4_arch::oq4_arch_load(qt, source, m, k).map(|(b, d)| {
        let mut b = b.into_owned();
        if qt == QuantType::Oq4G256.code() {
            b.truncate(crate::oq4_arch::oq4_arch_split_len(m, k));
        }
        (b, d)
    })
}

/// Byte length [`per_expert_native_form`] produces, without producing it.
///
/// Needed because the pager reserves and budgets BEFORE it reads any bytes. It is
/// the one thing that still restates the layout, so `prepare_expert_module`
/// checks the two against each other and errors on a mismatch — drift here is
/// loud rather than a quietly wrong eviction budget.
fn per_expert_native_len(qt: QuantType, m: usize, k: usize) -> Option<usize> {
    // Combined Opus W8: one int8 per weight plus an f32 scale per group.
    let combined = |group: usize| m * k + m * (k / group) * 4;
    match qt {
        // Byte-preserving: `split_compact_planes` only reorders.
        QuantType::OqPlusCompact | QuantType::OqPlusCompactG128 => None,
        QuantType::Oq8G256 | QuantType::OqPlusG256 | QuantType::Oq3G256 => Some(combined(256)),
        QuantType::Oq8G128 => Some(combined(128)),
        QuantType::Oq4G256 => Some(crate::oq4_arch::oq4_arch_split_len(m, k)),
        QuantType::BF16 => Some(m * k * 2),
        _ => None,
    }
}

fn module_tensor_resident_len(
    tensor: &HfqModuleTensor,
    layout: ExpertResidentLayout,
) -> Result<usize, WeightPagerError> {
    // PerExpertNative keeps every Opus form at its own width: canonical OQ4 goes
    // to the arch combined layout, and compact STAYS COMPACT because
    // `split_compact_planes` only reorders bytes. Neither expands, so the sole
    // length that differs from disk is the combined one.
    if layout == ExpertResidentLayout::PerExpertNative {
        let (m, k) = module_tensor_shape(tensor)?;
        return Ok(QuantType::from_code(tensor.quant_type)
            .and_then(|qt| per_expert_native_len(qt, m, k))
            // Compact (either group) and anything with no device form: the disk
            // length. Compact only ever has its planes reordered, and a type with
            // no form is never paged, so neither grows.
            .unwrap_or(tensor.data_size));
    }
    let Some(quant_type) = QuantType::from_code(tensor.quant_type) else {
        return Err(WeightPagerError::InvalidModule(format!(
            "routed tensor {} has unknown quant_type {}",
            tensor.name, tensor.quant_type
        )));
    };
    match quant_type {
        // Both resolve to the same resident length; they differ only in whether
        // the bytes on disk are already in it. `Oq4G256` is canonical (130 B/group,
        // f16 scale) and is transformed on page-in; `Oq4G256MoeBlocks` is stored
        // pre-transformed (132 B/group, f32 scale) and is fetched verbatim —
        // `module_requires_host_repack` deliberately does not list it, which is
        // what removes the per-page-in CPU transform.
        QuantType::Oq4G256 | QuantType::Oq4G256MoeBlocks => {
            let (m, k) = module_tensor_shape(tensor)?;
            oq4_moe_packed_len(m, k).map_err(WeightPagerError::InvalidModule)
        }
        QuantType::Oq8G256 | QuantType::OqPlusCompact => {
            let (m, k) = module_tensor_shape(tensor)?;
            oq8_moe_packed_len(m, k).map_err(WeightPagerError::InvalidModule)
        }
        // The arch-combined dense OQ4 layout contains an indexed tail, but its
        // relative offset is not represented by hfqm_modules.v1. Refuse it
        // rather than point an indexed kernel at the dense prefix.
        QuantType::Oq4G256ArchPacked => Err(WeightPagerError::InvalidModule(format!(
            "routed tensor {} uses dense Oq4G256ArchPacked storage; regenerate a canonical pageable artifact",
            tensor.name
        ))),
        QuantType::OqPlusG256 => Err(WeightPagerError::InvalidModule(format!(
            "routed tensor {} uses OqPlusG256 storage without an indexed expert contract; use OqPlusCompact or Oq8G256",
            tensor.name
        ))),
        _ => Ok(tensor.data_size),
    }
}

/// Env-gated phase timing for the paged routed-expert path.
///
/// `HIPFIRE_PAGER_TIMING=1` accumulates wall nanoseconds per phase and prints a
/// cumulative summary every `HIPFIRE_PAGER_TIMING_EVERY` layer admissions
/// (default 400).
///
/// This exists because the paged path is CPU-bound for reasons that were twice
/// mis-attributed by reading the code — first to the host repack, which a
/// pre-transformed artifact then disproved by pegging a core just as hard. A
/// sampling profiler would be the right tool, but `perf_event_paranoid=4` and
/// `ptrace_scope` block both `perf` and `gdb`/`eu-stack` attach on this box, so
/// the process has to time itself.
///
/// Deliberately coarse: four phases that partition one `ensure_paged_experts_resident`
/// call, so the answer is "which phase", not "which line". That is enough to
/// choose where to look next, and it costs two `Instant::now()` per phase when
/// enabled and one relaxed atomic load when not.
pub mod page_timing {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::OnceLock;

    #[derive(Clone, Copy)]
    #[repr(usize)]
    pub enum Phase {
        /// D2H readback of the router's top-k indices.
        TopkReadback = 0,
        /// Budget admission for the layer's expert set.
        WouldFit = 1,
        /// Page-in of the selected experts (fetch and/or host repack).
        EnsureResident = 2,
        /// Rewriting the device-side expert pointer table.
        PatchPtrTable = 3,
        // ── per-EXPERT path (qwen4_exp): one round trip per routed expert,
        // rather than one pointer-table patch per layer. These NEST, so they are
        // reported as absolutes and per-call means, never as shares of a sum.
        /// Whole `expert_pair` call: the per-access cost being hunted.
        ExpertPair = 4,
        /// Acquiring the shared pager mutex.
        MutexWait = 5,
        /// `ensure_expert_module_resident` on a RESIDENT module: hash + LRU touch.
        EnsureWarm = 6,
        /// `ensure_expert_module_resident` on a MISS: budget, fetch, repack, upload.
        EnsureCold = 7,
        /// `resident_expert_views` plus building the two `WeightTensor` views.
        Views = 8,
        /// The two `weight_gemv` calls the pair feeds — the compute denominator.
        ExpertGemv = 9,
        // ── inside EnsureCold. Splits the one phase that turned out to BE the
        // cost, so "cold load is 798 us" becomes "which of the three".
        /// `transport.read_host`: pulling the module's bytes off drive.
        ColdRead = 10,
        /// `prepare_expert_module`: the CPU host repack into the device form.
        ColdRepack = 11,
        /// `upload_raw_pooled`: the H2D copy.
        ColdUpload = 12,
    }

    const N: usize = 13;
    const PHASE_NAMES: [&str; N] = [
        "topk_readback",
        "would_fit",
        "ensure_resident",
        "patch_ptrs",
        "expert_pair(total)",
        "  mutex_wait",
        "  ensure_warm",
        "  ensure_cold",
        "  views",
        "expert_gemv",
        "    cold_read",
        "    cold_repack",
        "    cold_upload",
    ];
    static NANOS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
    /// Per-phase call counts. A single global counter cannot produce a per-call
    /// mean, which is the number that distinguishes "a lot of cheap calls" from
    /// "a few expensive ones" — and that distinction is the whole question here.
    static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
    static ADMISSIONS: AtomicU64 = AtomicU64::new(0);
    static WARNED: AtomicBool = AtomicBool::new(false);

    pub fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("HIPFIRE_PAGER_TIMING").as_deref() == Ok("1"))
    }

    fn dump_every() -> u64 {
        static EVERY: OnceLock<u64> = OnceLock::new();
        *EVERY.get_or_init(|| {
            std::env::var("HIPFIRE_PAGER_TIMING_EVERY")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|v| *v > 0)
                .unwrap_or(400)
        })
    }

    pub fn record(phase: Phase, nanos: u64) {
        if !enabled() {
            return;
        }
        NANOS[phase as usize].fetch_add(nanos, Ordering::Relaxed);
        COUNTS[phase as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// Call once per `ensure_paged_experts_resident`; prints on a cadence.
    pub fn admission(experts_admitted: usize) {
        if !enabled() {
            return;
        }
        let n = ADMISSIONS.fetch_add(1, Ordering::Relaxed) + 1;
        if n % dump_every() != 0 {
            return;
        }
        let vals: Vec<u64> = NANOS.iter().map(|a| a.load(Ordering::Relaxed)).collect();
        let cnts: Vec<u64> = COUNTS.iter().map(|a| a.load(Ordering::Relaxed)).collect();
        if vals.iter().all(|v| *v == 0) {
            if !WARNED.swap(true, Ordering::Relaxed) {
                eprintln!("[pager-timing] no phase time recorded — is the paged path live?");
            }
            return;
        }
        // eprintln, not tracing: this is env-gated diagnostic output, and the
        // examples that exercise the paged path install no tracing subscriber,
        // so a `debug!` here printed nothing and read as "no phase time".
        eprintln!(
            "[pager-timing] admissions={n} last_set={experts_admitted}\n{:<20} {:>10} {:>10} {:>12}",
            "phase", "calls", "total_s", "mean_us"
        );
        for i in 0..N {
            if cnts[i] == 0 && vals[i] == 0 {
                continue;
            }
            let mean_us = if cnts[i] > 0 {
                (vals[i] as f64 / cnts[i] as f64) / 1e3
            } else {
                0.0
            };
            eprintln!(
                "[pager-timing] {:<20} {:>10} {:>10.3} {:>12.3}",
                PHASE_NAMES[i],
                cnts[i],
                vals[i] as f64 / 1e9,
                mean_us
            );
        }
    }

    /// Time `f`, attributing its wall time to `phase`.
    pub fn timed<T>(phase: Phase, f: impl FnOnce() -> T) -> T {
        if !enabled() {
            return f();
        }
        let t = std::time::Instant::now();
        let out = f();
        record(phase, t.elapsed().as_nanos() as u64);
        out
    }
}

/// Attributes a cold page-in to `Phase::EnsureCold` on scope exit.
///
/// A Drop guard rather than a `timed()` closure because the cold path is a long
/// run of `?` early returns (budget refusal, eviction failure, a malformed
/// module); wrapping it in a closure would mean restructuring the function, and
/// timing only the success path would under-report exactly the failures worth
/// seeing.
struct ColdGuard(Option<std::time::Instant>);

impl Drop for ColdGuard {
    fn drop(&mut self) {
        if let Some(t) = self.0 {
            page_timing::record(
                page_timing::Phase::EnsureCold,
                t.elapsed().as_nanos() as u64,
            );
        }
    }
}

/// Which expert-module slot a tensor fills, if any.
///
/// Must be an EXACT suffix match on the weight, never `contains`. An expert
/// module also carries `<proj>.awq_scale.weight`, and
/// `"gate_up_proj.awq_scale.weight".contains("gate_up_proj")` is true — so a
/// `contains` test let the sidecar, which is stored second, overwrite the
/// weight's offset. The expert pointer table then aimed the routed GEMV at a
/// 512 B scale vector instead of a 399 KB weight matrix.
///
/// Symptom, in case it comes back: paged decode output that does not depend on
/// the expert weights at all — three artifacts differing only in expert content
/// produced one identical logit hash. Only artifacts WITH AWQ sidecars were
/// affected, so plain `oq4` paged bit-exactly throughout and hid it.
fn expert_module_tensor_role(name: &str) -> Option<ExpertRole> {
    if name.ends_with("gate_up_proj.weight") {
        Some(ExpertRole::GateUp)
    } else if name.ends_with("down_proj.weight") {
        Some(ExpertRole::Down)
    } else if name.ends_with("w1.weight") {
        // deepseek4 / minimax / lfm2moe name their projections w1 (gate), w3
        // (up), w2 (down), and store gate and up as SEPARATE tensors that the
        // arch concatenates into one gate_up buffer. `ExpertRole::GateUp` is a
        // single span, so w1 can only stand for gate_up when w3 immediately
        // follows it — which `expert_role_rank`'s w1/w3/w2 ordering guarantees
        // and `module_gate_up_span_is_contiguous` below verifies per module.
        Some(ExpertRole::GateUp)
    } else if name.ends_with("w2.weight") {
        Some(ExpertRole::Down)
    } else {
        // w3 deliberately has no role: it is the tail of the gate_up span that
        // w1 already names, not a third slot.
        None
    }
}

/// Verify that a `w1`/`w3` module really does store gate and up back to back.
///
/// This is the guard that keeps the w1-as-gate_up mapping honest. An artifact
/// quantized before the w1/w3/w2 role ranks lays each expert out **w1, w2, w3**,
/// so a gate_up span starting at w1 would run straight into the DOWN weights.
/// The kernel would read it happily and produce garbage — a wrong answer, not a
/// crash — so this refuses at registration instead.
fn module_gate_up_span_is_contiguous(module: &HfqModuleRecord) -> bool {
    let Some(w1) = module
        .tensors
        .iter()
        .find(|t| t.name.ends_with("w1.weight"))
    else {
        // No w1 means this is a `gate_up_proj` module; nothing to check.
        return true;
    };
    let Some(w3) = module
        .tensors
        .iter()
        .find(|t| t.name.ends_with("w3.weight"))
    else {
        return false;
    };
    match module_tensor_resident_len(w1, ExpertResidentLayout::IndexedMoeBlocks) {
        Ok(len) => w1.rel_offset.saturating_add(len) == w3.rel_offset,
        Err(_) => false,
    }
}

fn module_requires_host_repack(module: &HfqModuleRecord, layout: ExpertResidentLayout) -> bool {
    if layout == ExpertResidentLayout::PerExpertNative {
        // EVERY type `per_expert_native_form` transforms must be listed, or the
        // module takes the verbatim-fetch branch and the GEMV reads raw on-disk
        // bytes. That is not a fallback — it is silent garbage: oq8 experts
        // served this way produced non-finite logits, having been fetched
        // untouched because `Oq8G256` was missing from this list while the
        // converter handled it.
        //
        // The one exception is `Oq4G256MoeBlocks`, which is STORED already
        // transformed and is the reason this is a list of types rather than
        // "anything the converter accepts".
        return module.tensors.iter().any(|tensor| {
            matches!(
                QuantType::from_code(tensor.quant_type),
                Some(
                    QuantType::Oq4G256
                        | QuantType::Oq8G256
                        | QuantType::Oq8G128
                        | QuantType::OqPlusG256
                        | QuantType::Oq3G256
                        | QuantType::OqPlusCompact
                        | QuantType::OqPlusCompactG128
                )
            )
        });
    }
    module.tensors.iter().any(|tensor| {
        matches!(
            QuantType::from_code(tensor.quant_type),
            Some(QuantType::Oq4G256 | QuantType::Oq8G256 | QuantType::OqPlusCompact)
        )
    })
}

/// What a device allocation actually costs in GTT, for THIS process's allocator.
///
/// The 2 MiB granule below is ROCr's FRAGMENT allocator: small requests are
/// carved from 2 MiB blocks. With `HSA_DISABLE_FRAGMENT_ALLOCATOR=1` (set by
/// the daemon adapter and by `Gpu::init`) each request is its own buffer object
/// and the rounding is gone — the 2026-10-02 two-model replay lost exactly the
/// weights' rounding (40.8 → 36.2 GiB loaded). Charging the fragmented cost
/// then under-fills an expert budget by up to 1.64x on Qwen3.8-Flash-Next.
pub fn gtt_alloc_cost(bytes: usize) -> usize {
    if fragment_allocator_disabled() {
        bytes.div_ceil(4 << 10) * (4 << 10)
    } else {
        gtt_alloc_cost_fragmented(bytes)
    }
}

/// `HSA_DISABLE_FRAGMENT_ALLOCATOR=1` in this process. Read once: ROCr reads it
/// once too, at init, so a later change would not describe the live allocator.
pub fn fragment_allocator_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| {
        std::env::var("HSA_DISABLE_FRAGMENT_ALLOCATOR").is_ok_and(|v| v.trim() == "1")
    })
}

/// Round a device allocation to what it costs under ROCr's fragment allocator.
///
/// MEASURED on gfx1151 (`examples/gtt_granularity`), not assumed. Three regimes:
///
/// | requested | rounds to | measured |
/// |---|---|---|
/// | <= 512 KiB | page-granular, effectively exact | 96 KiB -> 96 KiB |
/// | 512 KiB .. 2 MiB | next power of two | 1.25 / 1.5 / 1.75 MiB -> 2 MiB |
/// | > 2 MiB | next multiple of 2 MiB | 5 MiB -> 6, 9 MiB -> 10 |
///
/// Above 2 MiB the granule is 2 MiB and NOT the next power of two -- 5 MiB
/// costs 6, not 8 -- which is what distinguishes this from a buddy allocator
/// and what makes grouping small allocations worthwhile.
///
/// The tax lands on OQ weights specifically because every OQ block is a 4-byte
/// scale on top of a power-of-two payload (260 = 4 + 256, 132 = 4 + 128). That
/// puts every routed-expert tensor a hair OVER a boundary: 2,129,920 B is
/// 2 MiB + 32 KiB and costs a full 4 MiB. 1.6% over the line, 97% tax.
///
/// Known imprecision: between 256 and 512 KiB the driver rounds on some coarser
/// internal granule than a page (307,200 B measured at ~348 KiB), so this
/// under-estimates by ~12% there. It does not matter for the callers -- routed
/// expert tensors are >= 1 MiB -- and over-estimating small allocations is the
/// worse error, since it was charging a 32 KiB scale block a full MiB.
pub fn gtt_alloc_cost_fragmented(bytes: usize) -> usize {
    const KIB: usize = 1 << 10;
    const MIB: usize = 1 << 20;
    if bytes == 0 {
        return 0;
    }
    if bytes <= 512 * KIB {
        return bytes.div_ceil(4 * KIB) * (4 * KIB);
    }
    if bytes <= 2 * MIB {
        return bytes.next_power_of_two();
    }
    bytes.div_ceil(2 * MIB) * (2 * MIB)
}

#[cfg(test)]
mod gtt_granularity_agreement_tests {
    use super::gtt_alloc_cost_fragmented;

    /// A paged Oq4G256 expert keeps exactly the split prefix of the arch
    /// combined layout — the bytes `weight_gemv`/`weight_gemm` read — and its
    /// reserved length agrees, so the pager neither drops data it reads nor
    /// budgets for the interleaved tail it no longer uploads.
    #[test]
    fn per_expert_oq4_is_the_split_prefix_of_the_combined_layout() {
        use hipfire_quant_format::QuantType;
        let (m, k) = (32usize, 512usize);
        let canon: Vec<u8> = (0..m * (k / 256) * 130)
            .map(|i| (i * 37 % 251) as u8)
            .collect();
        let (form, _) =
            super::per_expert_native_form(QuantType::Oq4G256.code(), &canon, m, k).unwrap();
        let split = crate::oq4_arch::oq4_arch_split_len(m, k);
        assert_eq!(form.len(), split);
        assert_eq!(
            super::per_expert_native_len(QuantType::Oq4G256, m, k),
            Some(split)
        );
        let full = crate::oq4_arch::oq4_pack_arch_combined(&canon, m, k);
        assert_eq!(full.len(), crate::oq4_arch::oq4_arch_combined_len(m, k));
        assert_eq!(&full[..split], &form[..]);
    }

    /// `estimated_module_resident_bytes` rounds PER TENSOR (`for tensor in
    /// &module.tensors { resident += gtt_alloc_cost(len) }`) while
    /// `ensure_expert_module_resident` allocates ONCE PER MODULE
    /// (`gtt_alloc_cost(module_resident_len(&module, ExpertResidentLayout::IndexedMoeBlocks))`). Both are individually
    /// correct; they disagree whenever the two tensors land in the
    /// 512 KiB..2 MiB power-of-two regime and their sum crosses into the
    /// >2 MiB multiple-of-2-MiB regime.
    ///
    /// Qwen3.8-Flash-Next at oq4 is exactly that shape, and the gap is 26.3 GB
    /// across its 25,088 routed-expert modules — admission passes on 78.9 GB
    /// and the pager then needs 105.2 GB. See BUGS.md, "Load admission
    /// under-estimates routed-expert GTT by 26 GB".
    ///
    /// IGNORED because the fix is not obviously safe: the estimator was
    /// deliberately tuned away from the pager once before (the `compact_resident`
    /// arm, to stop over-estimating a compact artifact 1.80x and refusing the
    /// 122B), so tightening it changes admission for every paged MoE and wants a
    /// real GTT measurement first. Un-ignore when the two are reconciled.
    #[test]
    #[ignore = "known divergence, see BUGS.md: estimator rounds per tensor, pager per module"]
    fn per_tensor_and_per_module_rounding_agree() {
        // Qwen3.8-Flash-Next routed expert, oq4: gate_up Oq4G256 over K=hidden
        // 2560, down Oq4G128 over K=mi 640.
        let gate_up = 1_689_600usize;
        let down = 870_400usize;
        let per_tensor = gtt_alloc_cost_fragmented(gate_up) + gtt_alloc_cost_fragmented(down);
        let per_module = gtt_alloc_cost_fragmented(gate_up + down);
        assert_eq!(
            per_tensor, per_module,
            "admission ({per_tensor}) must not under-count the pager ({per_module})"
        );
    }

    /// The divergence is real and this pins its exact shape, so the ignored test
    /// above cannot be "fixed" by quietly changing the numbers instead of the
    /// code. Delete this one together with the fix.
    #[test]
    fn divergence_is_exactly_three_mib_versus_four() {
        let (gate_up, down) = (1_689_600usize, 870_400usize);
        assert_eq!(
            gtt_alloc_cost_fragmented(gate_up),
            2 << 20,
            "gate_up rounds to 2 MiB"
        );
        assert_eq!(
            gtt_alloc_cost_fragmented(down),
            1 << 20,
            "down rounds to 1 MiB"
        );
        assert_eq!(
            gtt_alloc_cost_fragmented(gate_up + down),
            4 << 20,
            "module rounds to 4 MiB"
        );
        // And this is why no tiny fixture can catch it. `qwen3_5_moe_mi640_k10`
        // at hidden 512 / mi 640 gives gate_up = 1280*(512/256)*132 and
        // down = 512*(640/128)*68 — the WHOLE MODULE is under 512 KiB, so every
        // term stays in the page-granular regime where rounding is near-exact.
        // Measured on the real artifact's module table: 1.006x both ways.
        let (fx_gu, fx_dn) = (1280 * 2 * 132usize, 512 * 5 * 68usize);
        assert!(
            fx_gu + fx_dn <= 512 << 10,
            "fixture module is page-granular"
        );
        let fx_per_tensor = gtt_alloc_cost_fragmented(fx_gu) + gtt_alloc_cost_fragmented(fx_dn);
        let fx_per_module = gtt_alloc_cost_fragmented(fx_gu + fx_dn);
        assert!(
            fx_per_tensor.abs_diff(fx_per_module) * 100 / fx_per_module < 2,
            "fixture-sized modules agree to within page alignment \
             ({fx_per_tensor} vs {fx_per_module}) — which is the whole reason \
             this divergence needs a >2 MiB module to surface"
        );
    }
}

/// Estimated resident device bytes for an artifact's routed-expert modules, and
/// what those same modules occupy on disk.
///
/// Returns `(resident, on_disk)` so a caller can price the whole artifact as
/// `file_len - on_disk + resident`. The two differ for two compounding reasons,
/// both measured:
///
/// 1. `OqPlusCompact` routed experts are EXPANDED to `Oq8G256` on load
///    (`load_moe_expert`), 4.25 bits/weight becoming 8.125 -- 1.80x.
/// 2. Each expert tensor is its own allocation, so each pays the GTT rounding
///    above -- another 1.88x.
///
/// Together that is why a 17.93 GiB MoE artifact consumes 63 GiB, and why the
/// 122B (63.9 GiB) does not fit in 124 GiB of unified memory.
///
/// Unreadable or unrecognized modules fall back to their disk length rather
/// than erroring: this feeds an admission estimate, and refusing to load
/// because a size could not be predicted is worse than predicting it low.
pub fn estimated_module_resident_bytes(hfq: &HfqFile) -> (u64, u64) {
    let mut resident = 0u64;
    let mut on_disk = 0u64;
    // The loader keeps routed experts compact where every expert in the layer is
    // a layout the per-expert stride table can describe -- compact or Oq8. A
    // layer carrying a full-precision fallback expert takes a path with no
    // compact arm and keeps the expansion, so check that model-wide, which is
    // the conservative direction.
    let compact_resident = crate::oq8_arch::compact_resident_enabled()
        && hfq.modules().iter().all(|m| {
            m.tensors
                .iter()
                // Sidecars, not weights: a routed expert carries an F16
                // `awq_scale` alongside its two projections, and judging the
                // layer on those would reject every real artifact.
                .filter(|t| !t.name.contains("awq_scale"))
                .all(|t| {
                    // Both compact groups qualify: `split_compact_planes` only
                    // reorders bytes at 256 AND at 128. Omitting G128 here
                    // priced a qwen4_exp `oq4.25++` artifact as if its 24576
                    // ragged-K `down_proj` experts expanded to Oq8, which is the
                    // 1.80x this function exists to avoid -- the daemon then
                    // refused a 172 GB model needing "124.8 GiB" that the
                    // serving path loads with 8.4 GiB of experts resident.
                    t.quant_type == QuantType::OqPlusCompact.code()
                        || t.quant_type == QuantType::OqPlusCompactG128.code()
                        || t.quant_type == QuantType::Oq8G256.code()
                })
        });
    for module in hfq.modules() {
        on_disk += module.data_size as u64;
        for tensor in &module.tensors {
            // `module_tensor_resident_len` answers for the PAGER, which repacks
            // OqPlusCompact to Oq8 blocks. The resident loader no longer does:
            // it keeps the compact planes, and `split_compact_planes` preserves
            // the byte count exactly. Asking the pager's question here would
            // over-estimate a compact artifact by 1.80x and refuse a load that
            // now fits -- which is precisely the 122B.
            let compact_tensor = tensor.quant_type == QuantType::OqPlusCompact.code()
                || tensor.quant_type == QuantType::OqPlusCompactG128.code();
            let len = if compact_resident && compact_tensor {
                tensor.data_size
            } else {
                module_tensor_resident_len(tensor, ExpertResidentLayout::IndexedMoeBlocks)
                    .unwrap_or(tensor.data_size)
            };
            resident += gtt_alloc_cost(len) as u64;
        }
    }
    (resident, on_disk)
}

/// GTT bytes every routed-expert module of `hfq` would cost resident in
/// `layout` — what a pager needs to hold the whole table without evicting.
pub fn module_table_resident_bytes(hfq: &HfqFile, layout: ExpertResidentLayout) -> u64 {
    hfq.modules()
        .iter()
        .map(|m| {
            module_resident_len(m, layout)
                .map(|len| gtt_alloc_cost(len) as u64)
                .unwrap_or(m.data_size as u64)
        })
        .sum()
}

/// Bytes that are NEVER resident: read from drive during the forward pass
/// rather than uploaded at load.
///
/// The qwen4_exp n-gram table is ~102 GB — 41% of that model's parameters — and
/// `ngram_store` reads exactly `heads` 4 KiB blocks per token with `O_DIRECT`
/// instead of holding it. "Keeping it on drive rather than resident is what
/// makes the model fit" (see `ngram_store`), so pricing it as resident is what
/// made `check_load_headroom` refuse the 180B: it estimated 172.2 GiB against
/// 121.7 GiB available, while the same load path actually sits near 20 GiB.
///
/// Matched by name, as `estimated_module_resident_bytes` already matches
/// `awq_scale` and `qwen4exp-gate.sh` matches these same shards. These tensors
/// are not module members, so this never double-counts against that function's
/// `on_disk`; `on_drive_is_disjoint_from_modules` pins that.
pub fn estimated_on_drive_bytes(hfq: &HfqFile) -> u64 {
    hfq.tensors()
        .iter()
        .filter(|t| on_drive_tensor(&t.name))
        .map(|t| t.data_size as u64)
        .sum()
}

/// Is this tensor read from drive per token rather than uploaded at load?
pub(crate) fn on_drive_tensor(name: &str) -> bool {
    name.contains("ngram_embedding.shard_")
}

fn module_resident_len(
    module: &HfqModuleRecord,
    layout: ExpertResidentLayout,
) -> Result<usize, WeightPagerError> {
    if !module_requires_host_repack(module, layout) {
        // Still validate unsupported transformed storage before accepting its
        // disk length as the resident layout.
        for tensor in &module.tensors {
            module_tensor_resident_len(tensor, layout)?;
        }
        return Ok(module.data_size);
    }
    let mut tensors = module.tensors.iter().collect::<Vec<_>>();
    tensors.sort_by_key(|tensor| tensor.rel_offset);
    let mut len = 0usize;
    for tensor in tensors {
        len = align_up(len, MODULE_TENSOR_ALIGN);
        len = len
            .checked_add(module_tensor_resident_len(tensor, layout)?)
            .ok_or_else(|| {
                WeightPagerError::InvalidModule(format!(
                    "resident byte length overflows for module {}",
                    module.module_id
                ))
            })?;
    }
    Ok(len)
}

/// One tensor's device-side repack (see `kernels/src/pager_repack.hip`).
#[derive(Clone, Copy, Debug)]
enum DeviceRepack {
    /// Canonical `Oq4G256` -> arch combined layout.
    Oq4Combined { m: usize, k: usize },
    /// `OqPlusCompact*` interleaved blocks -> normalised split planes.
    CompactSplit {
        n_groups: usize,
        block_bytes: usize,
        group: usize,
    },
}

#[derive(Clone, Copy, Debug)]
struct DeviceRepackStep {
    src_rel: usize,
    src_len: usize,
    dst_rel: usize,
    dst_len: usize,
    op: DeviceRepack,
}

/// How a module's DISK bytes become its per-expert device form on the GPU:
/// the same tensor order, alignment and offsets as [`prepare_expert_module`],
/// with each transform done by a kernel instead of the host.
#[derive(Clone, Debug)]
struct DeviceRepackPlan {
    steps: Vec<DeviceRepackStep>,
    total: usize,
    gate_up_rel: usize,
    down_rel: usize,
    gate_up_len: usize,
    down_len: usize,
}

/// `HIPFIRE_PAGER_CPU_REPACK=1` — DEBUG A/B only: page in through the host
/// repack (the pre-device path) instead of the device kernels.
fn device_repack_enabled() -> bool {
    std::env::var("HIPFIRE_PAGER_CPU_REPACK").as_deref() != Ok("1")
}

/// The device plan for `module`, or `None` when any tensor needs a transform
/// the kernels do not implement — the caller then takes the host path for the
/// WHOLE module, so a module is never half device-, half host-repacked.
fn device_repack_plan(
    module: &HfqModuleRecord,
    layout: ExpertResidentLayout,
) -> Option<DeviceRepackPlan> {
    if layout != ExpertResidentLayout::PerExpertNative {
        return None;
    }
    let mut tensors = module.tensors.iter().collect::<Vec<_>>();
    tensors.sort_by_key(|t| t.rel_offset);
    let (mut steps, mut cursor) = (Vec::new(), 0usize);
    let (mut gate_up, mut down) = (None, None);
    for t in tensors {
        let (m, k) = module_tensor_shape(t).ok()?;
        let op = match QuantType::from_code(t.quant_type)? {
            QuantType::Oq4G256 if crate::oq4_arch::oq4_arch_unsupported_reason(m, k).is_none() => {
                DeviceRepack::Oq4Combined { m, k }
            }
            qt @ (QuantType::OqPlusCompact | QuantType::OqPlusCompactG128)
                if crate::oq8_arch::compact_kept_resident(m, k) =>
            {
                let group = if qt == QuantType::OqPlusCompactG128 {
                    128
                } else {
                    256
                };
                let n_groups = m * (k / group);
                if n_groups == 0 || t.data_size % n_groups != 0 {
                    return None;
                }
                let block_bytes = t.data_size / n_groups;
                let header = 2 + group / 2;
                // The host transforms pass a malformed block through untouched;
                // leave that case to them rather than reproduce it.
                if block_bytes < header + 2 || (block_bytes - header) % 2 != 0 {
                    return None;
                }
                DeviceRepack::CompactSplit {
                    n_groups,
                    block_bytes,
                    group,
                }
            }
            _ => return None,
        };
        let dst_len = match op {
            DeviceRepack::Oq4Combined { m, k } => crate::oq4_arch::oq4_arch_combined_len(m, k),
            DeviceRepack::CompactSplit { .. } => t.data_size,
        };
        let dst_rel = align_up(cursor, MODULE_TENSOR_ALIGN);
        cursor = dst_rel + dst_len;
        match expert_module_tensor_role(&t.name) {
            Some(ExpertRole::GateUp) => gate_up = Some((dst_rel, dst_len)),
            Some(ExpertRole::Down) => down = Some((dst_rel, dst_len)),
            None => {}
        }
        steps.push(DeviceRepackStep {
            src_rel: t.rel_offset,
            src_len: t.data_size,
            dst_rel,
            dst_len,
            op,
        });
    }
    // The pager budgets from `module_resident_len` before reading; a plan
    // that disagrees with it would mis-account every eviction.
    if module_resident_len(module, layout).ok()? != cursor {
        return None;
    }
    let ((gate_up_rel, gate_up_len), (down_rel, down_len)) = (gate_up?, down?);
    Some(DeviceRepackPlan {
        steps,
        total: cursor,
        gate_up_rel,
        down_rel,
        gate_up_len,
        down_len,
    })
}

/// Upload `disk` (the module's on-disk bytes) and repack it into a fresh
/// POOLED device tensor of `plan.total` bytes. Alignment padding between
/// tensors is left unwritten; nothing reads it.
fn device_repack(gpu: &mut Gpu, plan: &DeviceRepackPlan, disk: &[u8]) -> HipResult<GpuTensor> {
    let staging = gpu.upload_raw_pooled(disk, &[disk.len()])?;
    let run = |gpu: &mut Gpu| -> HipResult<GpuTensor> {
        let dst = gpu.alloc_tensor(&[plan.total], hipfire_rdna::DType::Raw)?;
        for st in &plan.steps {
            let src = staging.sub_offset(st.src_rel, st.src_len);
            let out = dst.sub_offset(st.dst_rel, st.dst_len);
            let r = match st.op {
                DeviceRepack::Oq4Combined { m, k } => gpu.pager_oq4_combined(&src, &out, m, k),
                DeviceRepack::CompactSplit {
                    n_groups,
                    block_bytes,
                    group,
                } => gpu.pager_compact_split(&src, &out, n_groups, block_bytes, group),
            };
            if let Err(e) = r {
                let _ = gpu.free_tensor(dst);
                return Err(e);
            }
        }
        Ok(dst)
    };
    let r = run(gpu);
    // Same stream: the kernels above are ordered before any later reuse of
    // the staging buffer, including a synchronous upload into it.
    gpu.free_tensor(staging)?;
    r
}

/// PARITY HOOK: repack `module` (whose on-disk bytes are `disk`) both ways and
/// compare every tensor's bytes. `Ok(None)` when the device path declines the
/// module; otherwise `(bytes_compared, bytes_differing)`.
pub fn device_repack_parity(
    gpu: &mut Gpu,
    module: &HfqModuleRecord,
    disk: &[u8],
) -> Result<Option<(usize, usize)>, String> {
    let layout = ExpertResidentLayout::PerExpertNative;
    let Some(plan) = device_repack_plan(module, layout) else {
        return Ok(None);
    };
    let host = prepare_expert_module(module, disk, layout).map_err(|e| format!("{e:?}"))?;
    if (
        host.gate_up_rel,
        host.down_rel,
        host.gate_up_len,
        host.down_len,
    ) != (
        plan.gate_up_rel,
        plan.down_rel,
        plan.gate_up_len,
        plan.down_len,
    ) || host.bytes.len() != plan.total
    {
        return Err(format!(
            "module {}: device plan layout differs from host",
            module.module_id
        ));
    }
    let dev = device_repack(gpu, &plan, disk).map_err(|e| format!("{e:?}"))?;
    let got = gpu
        .download_raw(&dev, plan.total)
        .map_err(|e| format!("{e:?}"));
    gpu.free_tensor(dev).map_err(|e| format!("{e:?}"))?;
    let got = got?;
    let (mut compared, mut differ) = (0usize, 0usize);
    for st in &plan.steps {
        let r = st.dst_rel..st.dst_rel + st.dst_len;
        compared += st.dst_len;
        differ += host.bytes[r.clone()]
            .iter()
            .zip(&got[r])
            .filter(|(a, b)| a != b)
            .count();
    }
    Ok(Some((compared, differ)))
}

fn prepare_expert_module(
    module: &HfqModuleRecord,
    disk_bytes: &[u8],
    layout: ExpertResidentLayout,
) -> Result<PreparedExpertModule, WeightPagerError> {
    if disk_bytes.len() != module.data_size {
        return Err(WeightPagerError::InvalidModule(format!(
            "module {} read {} bytes, expected {}",
            module.module_id,
            disk_bytes.len(),
            module.data_size
        )));
    }
    let mut tensors = module.tensors.iter().collect::<Vec<_>>();
    tensors.sort_by_key(|tensor| tensor.rel_offset);
    let capacity = module_resident_len(module, layout)?;
    let mut bytes = Vec::with_capacity(capacity);
    let mut gate_up_rel = None;
    let mut down_rel = None;
    let mut gate_up_len = None;
    let mut down_len = None;

    for tensor in tensors {
        let source_end = tensor
            .rel_offset
            .checked_add(tensor.data_size)
            .ok_or_else(|| {
                WeightPagerError::InvalidModule(format!(
                    "tensor {} source range overflows",
                    tensor.name
                ))
            })?;
        let source = disk_bytes
            .get(tensor.rel_offset..source_end)
            .ok_or_else(|| {
                WeightPagerError::InvalidModule(format!(
                    "tensor {} source range {}..{} exceeds module {} bytes",
                    tensor.name, tensor.rel_offset, source_end, module.data_size
                ))
            })?;
        let aligned = align_up(bytes.len(), MODULE_TENSOR_ALIGN);
        bytes.resize(aligned, 0);
        let resident_rel = bytes.len();
        let quant_type = QuantType::from_code(tensor.quant_type).ok_or_else(|| {
            WeightPagerError::InvalidModule(format!(
                "routed tensor {} has unknown quant_type {}",
                tensor.name, tensor.quant_type
            ))
        })?;
        let transformed = if layout == ExpertResidentLayout::PerExpertNative {
            // THE SAME CALL THE RESIDENT LOADER MAKES. Not a reimplementation of
            // it — see `per_expert_native_form` for why that distinction is the
            // whole point here.
            let (m, k) = module_tensor_shape(tensor)?;
            let out = per_expert_native_form(tensor.quant_type, source, m, k)
                .map(|(bytes, _)| bytes)
                // A type with no per-expert form is never paged (the arch
                // declines it at load), so passing the bytes through is
                // unreachable in practice and harmless if reached.
                .unwrap_or_else(|| source.to_vec());
            // The pager reserves and budgets from `per_expert_native_len` BEFORE
            // reading anything, so that length is the one restatement of this
            // layout left. Check it here rather than let a stale formula
            // mis-account every eviction.
            if let Some(want) = per_expert_native_len(quant_type, m, k) {
                if out.len() != want {
                    return Err(WeightPagerError::InvalidModule(format!(
                        "tensor {} ({:?} [{m}, {k}]): the per-expert form is {} bytes but \
                         `per_expert_native_len` reserved {want} — the two have drifted",
                        tensor.name,
                        quant_type,
                        out.len()
                    )));
                }
            }
            out
        } else {
            match quant_type {
                QuantType::Oq4G256 => {
                    let (m, k) = module_tensor_shape(tensor)?;
                    oq4_canonical_to_moe_blocks(source, m, k)
                        .map_err(WeightPagerError::InvalidModule)?
                }
                QuantType::Oq8G256 => {
                    let (m, k) = module_tensor_shape(tensor)?;
                    oq8_canonical_to_moe_blocks(source, m, k)
                        .map_err(WeightPagerError::InvalidModule)?
                }
                QuantType::OqPlusCompact => {
                    let (m, k) = module_tensor_shape(tensor)?;
                    oqplus_compact_to_moe_oq8_blocks(source, m, k)
                        .map_err(WeightPagerError::InvalidModule)?
                }
                QuantType::Oq4G256ArchPacked | QuantType::OqPlusG256 => {
                    // Produce the precise diagnostic shared with preflight.
                    module_tensor_resident_len(tensor, layout)?;
                    unreachable!("unsupported OQ module storage returned a resident length")
                }
                _ => source.to_vec(),
            }
        };
        bytes.extend_from_slice(&transformed);
        match expert_module_tensor_role(&tensor.name) {
            Some(ExpertRole::GateUp) => {
                gate_up_rel = Some(resident_rel);
                gate_up_len = Some(transformed.len());
            }
            Some(ExpertRole::Down) => {
                down_rel = Some(resident_rel);
                down_len = Some(transformed.len());
            }
            None => {}
        }
    }

    if bytes.len() != capacity {
        return Err(WeightPagerError::InvalidModule(format!(
            "module {} prepared {} resident bytes, planned {capacity}",
            module.module_id,
            bytes.len()
        )));
    }
    Ok(PreparedExpertModule {
        bytes,
        gate_up_rel: gate_up_rel.ok_or_else(|| {
            WeightPagerError::InvalidModule(format!(
                "module {} missing gate_up_proj tensor",
                module.module_id
            ))
        })?,
        down_rel: down_rel.ok_or_else(|| {
            WeightPagerError::InvalidModule(format!(
                "module {} missing down_proj tensor",
                module.module_id
            ))
        })?,
        gate_up_len: gate_up_len.unwrap_or(0),
        down_len: down_len.unwrap_or(0),
    })
}

fn read_direct_allow_eof(file: &File, dst: &mut [u8], offset: u64) -> std::io::Result<usize> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let mut done = 0usize;
        while done < dst.len() {
            let remaining = dst.len() - done;
            let n = file.read_at(&mut dst[done..], offset + done as u64)?;
            if n == 0 {
                break;
            }
            done += n;
            if n < remaining {
                break;
            }
        }
        Ok(done)
    }
    #[cfg(not(unix))]
    {
        let _ = (file, dst, offset);
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "direct I/O requires unix",
        ))
    }
}

struct AlignedHostBuffer {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for AlignedHostBuffer {}

impl AlignedHostBuffer {
    fn new(len: usize, align: usize) -> std::io::Result<Self> {
        let mut ptr = std::ptr::null_mut();
        let rc = unsafe { libc::posix_memalign(&mut ptr, align, len.max(1)) };
        if rc != 0 {
            return Err(std::io::Error::from_raw_os_error(rc));
        }
        Ok(Self {
            ptr: ptr.cast(),
            len,
        })
    }

    fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        assert!(len <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for AlignedHostBuffer {
    fn drop(&mut self) {
        unsafe { libc::free(self.ptr.cast()) };
    }
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Construction-time config. Keep this small and explicit — runtime flags
/// belong on `Qwen35Config`, not here.
#[derive(Debug, Clone)]
pub struct PagerConfig {
    /// How registered weights are kept resident. See [`ResidencyPolicy`].
    pub residency: ResidencyPolicy,
    /// The DEVICE LAYOUT a paged routed expert is prepared into. See
    /// [`ExpertResidentLayout`].
    pub expert_layout: ExpertResidentLayout,
    /// If true, the pager prints structured residency events to stderr.
    /// Disabled by default; useful when debugging eviction policy.
    pub trace: bool,
}

/// What the pager does when a weight is needed.
///
/// This was previously a magic value: `vram_budget_bytes == u64::MAX` meant
/// "never evict" and anything else meant "evict LRU against this budget", with
/// three separate `!= u64::MAX` guards spelling the distinction out at each use.
/// The two behaviours are now named, because §M5 needs `PinAll` to be a stated
/// policy an artifact can ask for — not a sentinel that happens to fall out of
/// an unlimited budget.
///
/// **This is a rename, not a new mechanism.** `PinAll` does exactly what
/// `u64::MAX` did.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidencyPolicy {
    /// Every registered weight stays resident for the model's lifetime. No
    /// eviction, no LRU walk on admission.
    PinAll,
    /// Admit on demand and evict LRU against a byte budget.
    LazyLru {
        /// Soft cap on VRAM bytes the pager may hold for paged weights.
        /// Eviction runs when admitting a weight would exceed it.
        vram_budget_bytes: u64,
    },
}

impl ResidencyPolicy {
    /// LRU budget a routed-expert pager gets when nothing names one. Matches
    /// `qwen35_expert_cache_mb`'s default. Pinning is NOT a safe default: a
    /// model whose experts exceed host memory (Qwen3.8-Flash-Next: ~160 GB of
    /// experts on a 124 GB box) pins its way into OOM a few hundred tokens in.
    /// Bigger is not faster either — 48 GiB measured slower than 8 GiB.
    pub const DEFAULT_EXPERT_LRU_BYTES: u64 = 8 << 30;

    /// `LazyLru` against `budget`, or against the default when none is set.
    pub fn expert_lru(budget: Option<u64>) -> Self {
        Self::LazyLru {
            vram_budget_bytes: budget.unwrap_or(Self::DEFAULT_EXPERT_LRU_BYTES),
        }
    }
}

impl PagerConfig {
    /// The eviction budget, or `None` when nothing is ever evicted. Every
    /// budget consult goes through here so `PinAll` cannot be half-honoured.
    pub fn eviction_budget(&self) -> Option<u64> {
        match self.residency {
            ResidencyPolicy::PinAll => None,
            // A `LazyLru` asking for u64::MAX is asking for PinAll; treat it as
            // such rather than doing an LRU walk that can never free anything.
            ResidencyPolicy::LazyLru { vram_budget_bytes } if vram_budget_bytes == u64::MAX => None,
            ResidencyPolicy::LazyLru { vram_budget_bytes } => Some(vram_budget_bytes),
        }
    }
}

/// What device layout a paged routed expert lands in.
///
/// The pager was written for ONE consumer — the indexed MoE kernels, which read
/// `[scale][nibbles]` MoE blocks and are handed device pointers through
/// `patch_expert_module_ptr_table`. A second consumer exists: qwen4_exp does CPU
/// top-k and loops one expert at a time through `weight_gemv`, so it needs each
/// expert in the layout that dispatch accepts, not the indexed one.
///
/// The two differ per quant type, and neither is convertible to the other for
/// free, so the choice is made once at pager construction rather than guessed
/// per module.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
pub enum ExpertResidentLayout {
    /// MoE blocks for the `*_indexed*` kernels. Canonical OQ4/OQ8 are converted
    /// to `[f32 scale][nibbles]` blocks, and compact is EXPANDED to Oq8 blocks
    /// (4.25 b/w -> 8.125, 1.80x) because those kernels cannot read compact.
    #[default]
    IndexedMoeBlocks,
    /// The layouts `hipfire_runtime::weights::weight_gemv` dispatches on:
    /// canonical OQ4 -> the arch combined form (`DType::Oq4G256`), and compact
    /// -> SPLIT PLANES (`DType::OqCompactG256` / `OqCompactG128`), which
    /// `gemv_oq_compact_grouped` and the iu4x2 GEMMs read directly.
    ///
    /// Compact stays compact here. That is the whole point: expanding it is what
    /// makes a 4.25 b/w artifact cost 8.125, and `split_compact_planes`
    /// preserves the byte count exactly, so the resident length is the disk
    /// length.
    PerExpertNative,
}

impl Default for PagerConfig {
    fn default() -> Self {
        Self {
            residency: ResidencyPolicy::PinAll,
            expert_layout: ExpertResidentLayout::IndexedMoeBlocks,
            trace: false,
        }
    }
}

// ---------------------------------------------------------------------------
// WeightPager
// ---------------------------------------------------------------------------

/// Tracks which weights are currently resident in VRAM and provides the
/// `ensure_resident` / `evict_lru_until` primitives the forward path uses.
///
/// **This is the GPU-side of the pager.** The CPU-side scheduling
/// (compute router → decide top-k → call ensure_resident) happens in the
/// caller; see [`crate::cpu_router::CpuRouter`].
pub struct WeightPager {
    /// What's currently in VRAM. Maps weight identity to a `Resident` record
    /// holding the buffer + bookkeeping for LRU.
    resident: HashMap<WeightId, Resident>,
    /// Recency queue for LRU eviction. Most-recently-used at the back.
    /// We use VecDeque because mutations are O(n) but n is tiny (top-k
    /// experts × layers, max ~thousands), and VecDeque iteration is
    /// cache-friendly.
    lru: VecDeque<WeightId>,
    /// Bytes currently held by `resident`.
    vram_used_bytes: u64,
    /// Per-weight (file_offset, byte_len) for cold-load via Transport.
    /// Populated at registration time when the model loader walks the HFQ
    /// tensor index. Stable across the run.
    catalog: HashMap<WeightId, ByteRange>,
    /// Per-routed-expert module byte ranges. HFQM v2 uses this path so one
    /// cold load brings in `gate_up_proj` and `down_proj` as a contiguous slab.
    module_catalog: HashMap<ExpertModuleKey, HfqModuleRecord>,
    /// Resident routed expert modules. Separate from `resident` so module LRU
    /// frees whole expert slabs instead of individual tensor slices.
    resident_modules: HashMap<ExpertModuleKey, ResidentModule>,
    module_lru: ModuleLru,
    module_stats: ModulePagerStats,
    /// Device expert-pointer tables, registered once per layer at load and then
    /// maintained by the pager itself on every residency transition (push model).
    ///
    /// The alternative — having each dispatch site call
    /// `patch_expert_module_ptr_table` after ensuring residency — is what the hand
    /// decode path does, and it fails open: the default-ON lowered pipeline simply
    /// never calls it, so the table stays all-zero and the indexed kernels
    /// dereference null, wedging the GPU. Correctness must not depend on every
    /// caller remembering, so residency changes update the table here instead.
    expert_ptr_tables: HashMap<u16, ExpertPtrTables>,
    /// Transport implementation (v0.1: pread + H2D, future: io_uring + P2P).
    transport: Box<dyn Transport>,
    /// Construction-time config.
    config: PagerConfig,
}

#[derive(Debug, Clone, Copy)]
pub struct ByteRange {
    pub offset: usize,
    pub len: usize,
}

/// Uniform-shape MoE expert metadata for v0.1.
///
/// Qwen3.5-MoE-A3B has 256 experts that all share the same gate_up and down
/// shape, so we store one set of dimensions per layer instead of per-expert.
/// When we add a heterogeneous-shape MoE arch (Mixtral derivatives, etc.),
/// this generalizes to `Vec<ExpertShape>` indexed by expert index.
#[derive(Debug, Clone, Copy)]
pub struct ExpertShape {
    /// Output rows of the fused gate_up matrix = `2 * moe_intermediate_size`.
    pub gate_up_m: usize,
    /// Input cols of gate_up = `hidden_size`.
    pub gate_up_k: usize,
    /// Output rows of down = `hidden_size`.
    pub down_m: usize,
    /// Input cols of down = `moe_intermediate_size`.
    pub down_k: usize,
}

struct Resident {
    /// The actual VRAM tensor (pager owns its lifecycle). `dtype: Raw` —
    /// callers reinterpret the bytes via their own `WeightTensor` wrapper at
    /// access time. Storing as `GpuTensor` (rather than the lower-level
    /// `DeviceBuffer`) keeps the pager idiomatic with the rest of the
    /// hipfire-rdna API and lets us free via `gpu.free_tensor`.
    tensor: GpuTensor,
    /// Cached byte length so eviction can update `vram_used_bytes` cheaply.
    bytes: u64,
}

/// Non-owning aliases of one layer's device expert-pointer tables. The arch owns
/// the tensors; the pager writes 8-byte slots into them on residency transitions.
struct ExpertPtrTables {
    gate_up: hip_bridge::DeviceBuffer,
    down: hip_bridge::DeviceBuffer,
}

struct ResidentModule {
    tensor: GpuTensor,
    bytes: u64,
    gate_up_ptr: u64,
    down_ptr: u64,
    gate_up_len: usize,
    down_len: usize,
}

/// One resident routed expert, addressed the way a per-expert consumer needs.
///
/// `gate_up_rel` / `down_rel` are byte offsets into `buf`, which holds the whole
/// module (both projections) in ONE allocation — so a per-expert view is a single
/// `sub_offset`, and the GTT rounding is paid once per module rather than per
/// projection.
pub struct ResidentExpertViews<'a> {
    pub buf: &'a GpuTensor,
    pub gate_up_rel: usize,
    pub down_rel: usize,
    /// Each role's OWN byte length. Slice to THIS, not to the end of `buf`:
    /// see `PreparedExpertModule::gate_up_len`.
    pub gate_up_len: usize,
    pub down_len: usize,
}

/// What one role's weights look like ONCE RESIDENT, answered from the module
/// table alone.
///
/// An arch needs the device dtype and `[m, k]` at load time to build its weight
/// views, but paging an expert in to find out would defeat the point — the whole
/// reason to page is that they do not all fit. This reads the registered
/// metadata instead and touches no bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedRoleDesc {
    pub dtype: DType,
    pub m: usize,
    pub k: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModulePagerStats {
    pub registered_modules: usize,
    pub resident_modules: usize,
    pub resident_module_bytes: u64,
    pub module_cache_hits: u64,
    pub module_cold_loads: u64,
    pub module_evictions: u64,
}

impl WeightPager {
    pub fn new(transport: Box<dyn Transport>, config: PagerConfig) -> Self {
        Self {
            resident: HashMap::new(),
            lru: VecDeque::new(),
            vram_used_bytes: 0,
            catalog: HashMap::new(),
            module_catalog: HashMap::new(),
            resident_modules: HashMap::new(),
            expert_ptr_tables: HashMap::new(),
            module_lru: ModuleLru::default(),
            module_stats: ModulePagerStats::default(),
            transport,
            config,
        }
    }

    /// Convenience: open `hfq_path` with the v0.1 pread+H2D transport.
    /// Equivalent to constructing a [`PreadH2DTransport`] manually and passing
    /// it to [`Self::new`].
    pub fn with_pread_transport(hfq_path: &Path, config: PagerConfig) -> std::io::Result<Self> {
        let transport = PreadH2DTransport::open(hfq_path)?;
        Ok(Self::new(Box::new(transport), config))
    }

    /// Convenience: open `hfq_path` with the experimental pinned-host staging
    /// transport (`pread` into `hipHostMalloc` memory, then `hipMemcpyAsync`).
    pub fn with_pinned_transport(hfq_path: &Path, config: PagerConfig) -> std::io::Result<Self> {
        let transport = PinnedH2DTransport::open(hfq_path)?;
        Ok(Self::new(Box::new(transport), config))
    }

    /// Convenience: open `hfq_path` with the experimental `O_DIRECT`
    /// host-staged transport.
    pub fn with_direct_transport(hfq_path: &Path, config: PagerConfig) -> std::io::Result<Self> {
        let transport = DirectH2DTransport::open(hfq_path)?;
        Ok(Self::new(Box::new(transport), config))
    }

    /// Select a transport from `HIPFIRE_LOAD_TRANSPORT`.
    ///
    /// Supported values:
    /// - `pread` (default): Rust heap staging + synchronous H2D
    /// - `pinned`: HIP pinned host staging + async H2D
    /// - `direct`: O_DIRECT aligned host staging + synchronous H2D
    pub fn with_env_transport(hfq_path: &Path, config: PagerConfig) -> std::io::Result<Self> {
        match std::env::var("HIPFIRE_LOAD_TRANSPORT").ok().as_deref() {
            Some("pinned") | Some("pinned-h2d") => Self::with_pinned_transport(hfq_path, config),
            Some("direct") | Some("direct-h2d") | Some("odirect") => {
                Self::with_direct_transport(hfq_path, config)
            }
            _ => Self::with_pread_transport(hfq_path, config),
        }
    }

    /// Register that `id` lives at `range` in the HFQ file. Called by the
    /// loader when it walks the tensor index. Must be called before any
    /// `ensure_resident(id)` for that id.
    pub fn register(&mut self, id: WeightId, range: ByteRange) {
        self.catalog.insert(id, range);
    }

    /// Register one routed expert module from an HFQM v2 module table.
    /// Non-routed module kinds are deliberately ignored by this pager; the
    /// regular model/slab loader owns always-resident weights.
    pub fn register_expert_module(
        &mut self,
        module: HfqModuleRecord,
    ) -> Result<(), WeightPagerError> {
        if module.kind != HfqModuleKind::RoutedExpert {
            return Err(WeightPagerError::InvalidModule(format!(
                "module {} has kind {:?}, expected routed_expert",
                module.module_id, module.kind
            )));
        }
        let layer = module.layer.ok_or_else(|| {
            WeightPagerError::InvalidModule(format!("module {} missing layer", module.module_id))
        })?;
        let expert = module.expert.ok_or_else(|| {
            WeightPagerError::InvalidModule(format!("module {} missing expert", module.module_id))
        })?;
        if !module_gate_up_span_is_contiguous(&module) {
            return Err(WeightPagerError::InvalidModule(format!(
                "module {:?} (layer {:?} expert {:?}) stores w1 and w3 non-adjacently, so \
                 gate_up cannot be one span; re-quantize with the w1/w3/w2 role ranks",
                module.module_id, module.layer, module.expert
            )));
        }
        if find_module_tensor_rel_ptr(&module, ExpertRole::GateUp).is_none()
            || find_module_tensor_rel_ptr(&module, ExpertRole::Down).is_none()
        {
            return Err(WeightPagerError::InvalidModule(format!(
                "module {} missing gate_up_proj or down_proj tensor",
                module.module_id
            )));
        }
        module_resident_len(&module, self.config.expert_layout)?;
        self.module_catalog
            .insert(ExpertModuleKey { layer, expert }, module);
        self.module_stats.registered_modules = self.module_catalog.len();
        Ok(())
    }

    pub fn register_expert_modules<I>(&mut self, modules: I) -> Result<usize, WeightPagerError>
    where
        I: IntoIterator<Item = HfqModuleRecord>,
    {
        let mut n = 0usize;
        for module in modules {
            if module.kind == HfqModuleKind::RoutedExpert {
                self.register_expert_module(module)?;
                n += 1;
            }
        }
        Ok(n)
    }

    /// Number of registered weights. Useful for diagnostics.
    pub fn registered_count(&self) -> usize {
        self.catalog.len()
    }

    pub fn registered_module_count(&self) -> usize {
        self.module_catalog.len()
    }

    pub fn resident_module_count(&self) -> usize {
        self.resident_modules.len()
    }

    pub fn would_fit_expert_module_set(
        &self,
        layer: u16,
        experts: &[u16],
    ) -> Result<(), WeightPagerError> {
        let mut unique = experts.to_vec();
        unique.sort_unstable();
        unique.dedup();
        let mut need = 0u64;
        for expert in unique {
            let key = ExpertModuleKey { layer, expert };
            let module = self
                .module_catalog
                .get(&key)
                .ok_or(WeightPagerError::ModuleNotRegistered(key))?;
            need =
                need.saturating_add(module_resident_len(module, self.config.expert_layout)? as u64);
        }
        self.would_fit(need)
    }

    /// Worst-case budget check: sums the `k` largest expert data sizes for
    /// `layer` and verifies they fit. Safer than [`would_fit_expert_module_set`]
    /// for heterogeneous expert sizes because it probes the heaviest possible
    /// routing set rather than an arbitrary fixed prefix.
    pub fn would_fit_largest_expert_module_set(
        &self,
        layer: u16,
        k: usize,
    ) -> Result<(), WeightPagerError> {
        let mut sizes: Vec<u64> = self
            .module_catalog
            .iter()
            .filter(|(key, _)| key.layer == layer)
            .map(|(_, module)| {
                module_resident_len(module, self.config.expert_layout)
                    .map(|size| gtt_alloc_cost(size) as u64)
            })
            .collect::<Result<Vec<_>, _>>()?;
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        let need: u64 = sizes.iter().take(k).sum();
        self.would_fit(need)
    }

    pub fn module_stats(&self) -> ModulePagerStats {
        ModulePagerStats {
            registered_modules: self.module_catalog.len(),
            resident_modules: self.resident_modules.len(),
            resident_module_bytes: self.resident_modules.values().map(|m| m.bytes).sum(),
            ..self.module_stats
        }
    }

    /// Returns true if `id` is currently in VRAM.
    pub fn is_resident(&self, id: WeightId) -> bool {
        self.resident.contains_key(&id)
    }

    /// Ensure `id` is in VRAM. Synchronous.
    ///
    /// Behavior:
    /// - Already resident → mark recently-used, return Ok.
    /// - Not registered (loader bug) → `NotRegistered` error, no GPU work.
    /// - Cold (registered but not resident) → if adding `id` would exceed
    ///   `config.vram_budget_bytes`, evict LRU residents until enough room.
    ///   Then fetch via transport, populate, track residency.
    pub fn ensure_resident(&mut self, id: WeightId, gpu: &mut Gpu) -> Result<(), WeightPagerError> {
        if self.resident.contains_key(&id) {
            self.touch_lru(id);
            return Ok(());
        }
        let range = *self
            .catalog
            .get(&id)
            .ok_or(WeightPagerError::NotRegistered(id))?;
        // What the DRIVER will take, not what we asked for. Charging the raw
        // length under-counts by up to 1.969x (see `gtt_alloc_cost`), and it
        // under-counts hardest on exactly the budget-constrained runs paging
        // exists to serve -- the pager would sit "correctly" at an 8 GiB budget
        // while holding ~15 GiB of GTT. That is the already-documented 122B
        // failure mode below: accounting at budget, RSS at zero, GTT climbing.
        let need = gtt_alloc_cost(range.len) as u64;
        // Hard cap: a single weight that exceeds `vram_budget_bytes` can't
        // fit no matter how much we evict. Reject up front rather than
        // dutifully draining the residency map and then fetching anyway —
        // that path used to silently violate the budget because
        // `evict_lru_until` interpreted `need > budget` as "free everything"
        // and stopped, allowing the subsequent fetch to push usage past the
        // cap.
        self.would_fit(need)?;
        // Evict if cold-loading `id` would exceed budget. Skip when budget is
        // u64::MAX (the unlimited / testing default — saves the LRU walk).
        if self
            .config
            .eviction_budget()
            .is_some_and(|budget| self.vram_used_bytes.saturating_add(need) > budget)
        {
            self.evict_lru_until(need, gpu)?;
        }
        let (tensor, _handle) = self.transport.fetch(range.offset, range.len, gpu)?;
        self.vram_used_bytes = self.vram_used_bytes.saturating_add(need);
        self.resident.insert(
            id,
            Resident {
                tensor,
                bytes: need,
            },
        );
        self.lru.push_back(id);
        if self.config.trace {
            tracing::debug!(
                "cold-load {id:?} ({} bytes) — {} resident, {} bytes used",
                range.len,
                self.resident.len(),
                self.vram_used_bytes
            );
        }
        Ok(())
    }

    /// Is this expert module currently resident? Lets a caller verify that a
    /// whole top-k selection survived its own admission loop — admitting the
    /// last expert can evict an earlier one, and the evicted slot is nulled.
    pub fn is_expert_module_resident(&self, key: ExpertModuleKey) -> bool {
        self.resident_modules.contains_key(&key)
    }

    /// Hint the transport to start reading every non-resident module of
    /// `keys` (cold paging reads them one blocking pread at a time; with the
    /// hint the device serves them in parallel and the preads hit page cache).
    pub fn prefetch_expert_modules(&self, keys: &[ExpertModuleKey]) {
        for key in keys {
            if self.resident_modules.contains_key(key) {
                continue;
            }
            if let Some(m) = self.module_catalog.get(key) {
                self.transport.prefetch(m.data_offset, m.data_size);
            }
        }
    }

    /// Page in up to `max` routed-expert modules that are not resident yet, in
    /// (layer, expert) order, WITHOUT evicting: it stops at the first module that
    /// would not fit in the budget's free space. Returns how many it paged in; 0
    /// means there is nothing left to warm (everything resident, or full).
    pub fn warm_step(&mut self, gpu: &mut Gpu, max: usize) -> Result<usize, WeightPagerError> {
        let mut keys: Vec<ExpertModuleKey> = self
            .module_catalog
            .keys()
            .filter(|k| !self.resident_modules.contains_key(k))
            .copied()
            .collect();
        keys.sort_unstable();
        keys.truncate(max);
        self.prefetch_expert_modules(&keys);
        let budget = self.config.eviction_budget();
        let mut n = 0;
        for key in keys {
            let module = &self.module_catalog[&key];
            let need =
                gtt_alloc_cost(module_resident_len(module, self.config.expert_layout)?) as u64;
            if budget.is_some_and(|b| self.vram_used_bytes.saturating_add(need) > b) {
                break;
            }
            self.ensure_expert_module_resident(key, gpu)?;
            // Read once into the device copy; leaving it cached would double the
            // memory the kernel has to reclaim while the table fills.
            let m = &self.module_catalog[&key];
            self.transport.drop_cache(m.data_offset, m.data_size);
            n += 1;
        }
        Ok(n)
    }

    pub fn ensure_expert_module_resident(
        &mut self,
        key: ExpertModuleKey,
        gpu: &mut Gpu,
    ) -> Result<(), WeightPagerError> {
        if self.resident_modules.contains_key(&key) {
            let t = page_timing::enabled().then(std::time::Instant::now);
            self.touch_module_lru(key);
            self.module_stats.module_cache_hits =
                self.module_stats.module_cache_hits.saturating_add(1);
            if let Some(t) = t {
                page_timing::record(
                    page_timing::Phase::EnsureWarm,
                    t.elapsed().as_nanos() as u64,
                );
            }
            return Ok(());
        }
        let t_cold = page_timing::enabled().then(std::time::Instant::now);
        let _cold = ColdGuard(t_cold);
        let module = self
            .module_catalog
            .get(&key)
            .cloned()
            .ok_or(WeightPagerError::ModuleNotRegistered(key))?;
        // One allocation per module (gate_up + down contiguous), so the GTT
        // rounding applies once to the whole module rather than per tensor --
        // which is why module paging is cheaper than the per-tensor resident
        // path even before eviction.
        let need = gtt_alloc_cost(module_resident_len(&module, self.config.expert_layout)?) as u64;
        self.would_fit(need)?;
        if self
            .config
            .eviction_budget()
            .is_some_and(|budget| self.vram_used_bytes.saturating_add(need) > budget)
        {
            self.evict_lru_until(need, gpu)?;
        }
        let layout = self.config.expert_layout;
        let device_plan = (device_repack_enabled() && module_requires_host_repack(&module, layout))
            .then(|| device_repack_plan(&module, layout))
            .flatten();
        let (tensor, gate_up_rel, down_rel, gate_up_len, down_len) = if let Some(plan) = device_plan
        {
            // DEVICE repack: the host reads the disk bytes and uploads them as
            // they are; kernels write the per-expert form on the GPU. Saves the
            // host transform (~196 us/module on the 180B) and uploads the disk
            // size instead of the ~2.4x larger device form.
            let disk_bytes = page_timing::timed(page_timing::Phase::ColdRead, || {
                self.transport
                    .read_host(module.data_offset, module.data_size, gpu)
            })?;
            let tensor = page_timing::timed(page_timing::Phase::ColdUpload, || {
                device_repack(gpu, &plan, &disk_bytes)
            })?;
            (
                tensor,
                plan.gate_up_rel,
                plan.down_rel,
                plan.gate_up_len,
                plan.down_len,
            )
        } else if module_requires_host_repack(&module, layout) {
            let disk_bytes = page_timing::timed(page_timing::Phase::ColdRead, || {
                self.transport
                    .read_host(module.data_offset, module.data_size, gpu)
            })?;
            let prepared = page_timing::timed(page_timing::Phase::ColdRepack, || {
                prepare_expert_module(&module, &disk_bytes, layout)
            })?;
            // POOLED, not `upload_raw`. Eviction returns the buffer via
            // `free_tensor` -> `pool.free`, so allocating outside the pool means
            // every cold load takes fresh GTT while every eviction piles into a
            // free-list nothing draws from. `upload_raw_pooled` exists for this
            // call site and its doc says so; the pager just never used it.
            //
            // This is the host-repack branch, and `module_requires_host_repack`
            // is true for exactly Oq4G256 / Oq8G256 / OqPlusCompact — every Opus
            // artifact — so it is the branch a paging Opus MoE actually takes.
            // Its sibling `else` was already pooled, which is why the bug needed
            // a paging Opus model to show up at all.
            //
            // Found twice independently, so both measurements are kept:
            //   * paged 122B: ~9.6 MB leaked per page-in, system memory climbing
            //     ~1.1 GB/s to 116 GB, then OOM on a 9 MiB allocation — while the
            //     pager's own accounting sat correctly at its 8 GiB budget and
            //     the daemon's RSS stayed at 0 (it is GTT, so it never shows in
            //     RSS).
            //   * 32768-token KLD of Qwen3.6-35B-A3B--oq4 at a 6144 MB expert
            //     cache: died at ~1 min before, runs 1h49m to completion after,
            //     returning a KLD bit-identical to the same score with paging
            //     disabled. A SMALLER cache died FASTER — backwards for a budget,
            //     and the signature of a leak proportional to eviction count.
            // `cargo run -p hipfire-rdna --example pool_churn_upload_raw` bounds
            // it: 200 unpooled cycles strand 400 MiB, 4000 pooled cycles strand
            // nothing.
            let tensor = page_timing::timed(page_timing::Phase::ColdUpload, || {
                gpu.upload_raw_pooled(&prepared.bytes, &[prepared.bytes.len()])
            })?;
            (
                tensor,
                prepared.gate_up_rel,
                prepared.down_rel,
                prepared.gate_up_len,
                prepared.down_len,
            )
        } else {
            let (tensor, _handle) =
                self.transport
                    .fetch(module.data_offset, module.data_size, gpu)?;
            let gate_up_rel = find_module_tensor_rel_ptr(&module, ExpertRole::GateUp)
                .ok_or_else(|| WeightPagerError::InvalidModule(module.module_id.clone()))?;
            let down_rel = find_module_tensor_rel_ptr(&module, ExpertRole::Down)
                .ok_or_else(|| WeightPagerError::InvalidModule(module.module_id.clone()))?;
            let gate_up_len = find_module_tensor_len(&module, ExpertRole::GateUp).unwrap_or(0);
            let down_len = find_module_tensor_len(&module, ExpertRole::Down).unwrap_or(0);
            (tensor, gate_up_rel, down_rel, gate_up_len, down_len)
        };
        let base = tensor.buf.as_ptr() as usize;
        self.vram_used_bytes = self.vram_used_bytes.saturating_add(need);
        let gate_up_ptr = base.saturating_add(gate_up_rel) as u64;
        let down_ptr = base.saturating_add(down_rel) as u64;
        self.resident_modules.insert(
            key,
            ResidentModule {
                tensor,
                bytes: need,
                gate_up_ptr,
                down_ptr,
                gate_up_len,
                down_len,
            },
        );
        // Push hook 1 of 3 — page-in. The slot must be live before any kernel can
        // select this expert, and this is the only point at which it becomes
        // selectable, so publishing here is what makes the table self-maintaining.
        self.write_expert_ptr_slot(gpu, key, gate_up_ptr, down_ptr)
            .map_err(WeightPagerError::Hip)?;
        self.module_lru.push_back(key);
        self.module_stats.module_cold_loads = self.module_stats.module_cold_loads.saturating_add(1);
        if self.config.trace {
            tracing::debug!(
                "cold-load module layer={} expert={} ({} bytes) — {} modules resident, {} bytes used",
                key.layer,
                key.expert,
                need,
                self.resident_modules.len(),
                self.vram_used_bytes
            );
        }
        Ok(())
    }

    /// Patch the device-side `expert_*_ptrs` indirection table so the indexed
    /// MoE GEMV kernels read the currently-resident buffer pointers for the
    /// active experts in `top_indices` for `layer`.
    ///
    /// The ptr tables are laid out as `[num_experts × u64]` (8-byte device
    /// pointers per expert slot). For each `idx` in `top_indices`, we write
    /// the GPU pointer of that expert's resident gate_up buffer into
    /// `gate_up_ptrs.buf[idx * 8 .. idx * 8 + 8]`, same for down_ptrs.
    ///
    /// Caller must have already called `ensure_resident` for both
    /// `WeightId::Expert{layer, expert: idx, role: GateUp}` and
    /// `WeightId::Expert{layer, expert: idx, role: Down}` for every idx in
    /// `top_indices` — this method asserts that and panics on miss (loader bug).
    ///
    /// # THIS FUNCTION HAS NO CALLERS (verified 2026-08-10)
    ///
    /// Nothing in the workspace calls it, so under paged residency the expert
    /// pointer tables are allocated and left **all zero**. The indexed MoE kernels
    /// read `expert_ptrs[topk_indices[..]]` and dereference the result, so they
    /// dereference null and wedge the GPU — an `amdgpu` MES hang and a full device
    /// reset, observed on a 35B (BUGS.md, `gemv_oq4g256_moe_gate_up_k8_indexed_batched`,
    /// HIP 719, measured `non_null=0/256` immediately before the launch).
    ///
    /// Being `pub` in a library crate is why rustc never flagged it: `dead_code`
    /// does not fire on public items, so this sat unreferenced while two doc
    /// comments in `hipfire-arch-qwen35/src/qwen35/layout.rs` described it as live
    /// machinery.
    ///
    /// Wiring it up is not sufficient on its own: the **default** execution path is
    /// the lowered super-op pipeline, whose `MoeParams` carries no pager, so it has
    /// nothing to call this on. Fixing paged+indexed MoE means giving that path
    /// pager access, or refusing the combination in backend selection.
    /// Register the device pointer tables for `layer`. Call once at load, before
    /// any expert of that layer can become resident.
    ///
    /// The pager keeps non-owning aliases: the arch owns the tensors, and the
    /// pager only writes 8-byte slots into them. Registering a layer twice
    /// replaces the aliases, which is what a model reload wants.
    ///
    /// A layer that is never registered is simply not maintained — page-ins for it
    /// write nowhere. That is why `MoeFfnWeights` must register before dispatch,
    /// and why `paged_ptr_tables_registered()` exists for selection to check.
    pub fn register_expert_ptr_tables(
        &mut self,
        layer: u16,
        gate_up_ptrs: &GpuTensor,
        down_ptrs: &GpuTensor,
    ) {
        self.expert_ptr_tables.insert(
            layer,
            ExpertPtrTables {
                // SAFETY: non-owning aliases. The arch owns these tensors for the
                // lifetime of the model; the pager only writes into them and never
                // frees them.
                gate_up: unsafe { gate_up_ptrs.buf.alias() },
                down: unsafe { down_ptrs.buf.alias() },
            },
        );
    }

    /// True when `layer`'s tables are registered, i.e. the pager will keep them
    /// consistent with residency. Backend selection uses this to decide whether
    /// the indexed paged path is safe to admit.
    pub fn expert_ptr_tables_registered(&self, layer: u16) -> bool {
        self.expert_ptr_tables.contains_key(&layer)
    }

    /// Write one expert's slot in the registered tables. `(0, 0)` nulls it.
    ///
    /// Errors are propagated rather than swallowed: a failed write leaves the
    /// table disagreeing with residency, and the kernels dereference it without
    /// validation, so a silent failure here is a GPU wedge later.
    fn write_expert_ptr_slot(
        &self,
        gpu: &mut Gpu,
        key: ExpertModuleKey,
        gate_up_ptr: u64,
        down_ptr: u64,
    ) -> HipResult<()> {
        let Some(tables) = self.expert_ptr_tables.get(&key.layer) else {
            return Ok(());
        };
        let offset = (key.expert as usize) * 8;
        gpu.hip
            .memcpy_htod_offset(&tables.gate_up, offset, &gate_up_ptr.to_le_bytes())?;
        gpu.hip
            .memcpy_htod_offset(&tables.down, offset, &down_ptr.to_le_bytes())?;
        Ok(())
    }

    pub fn patch_expert_ptr_table(
        &self,
        layer: u16,
        top_indices: &[u16],
        gate_up_ptrs: &GpuTensor,
        down_ptrs: &GpuTensor,
        gpu: &mut Gpu,
    ) -> HipResult<()> {
        for &idx in top_indices {
            let gate_up_id = WeightId::Expert {
                layer,
                expert: idx,
                role: ExpertRole::GateUp,
            };
            let down_id = WeightId::Expert {
                layer,
                expert: idx,
                role: ExpertRole::Down,
            };
            let gate_up_tensor = self
                .resident
                .get(&gate_up_id)
                .unwrap_or_else(|| panic!("patch_expert_ptr_table: {gate_up_id:?} not resident"));
            let down_tensor = self
                .resident
                .get(&down_id)
                .unwrap_or_else(|| panic!("patch_expert_ptr_table: {down_id:?} not resident"));
            // u64 pointer values, written into the device table at expert idx's slot.
            let gate_up_ptr = gate_up_tensor.tensor.buf.as_ptr() as u64;
            let down_ptr = down_tensor.tensor.buf.as_ptr() as u64;
            let offset = (idx as usize) * 8;
            gpu.hip
                .memcpy_htod_offset(&gate_up_ptrs.buf, offset, &gate_up_ptr.to_le_bytes())?;
            gpu.hip
                .memcpy_htod_offset(&down_ptrs.buf, offset, &down_ptr.to_le_bytes())?;
        }
        Ok(())
    }

    /// A resident routed expert's buffer and the offset of each projection
    /// WITHIN it, in elements of that buffer.
    ///
    /// The pager otherwise publishes residency only as device pointers pushed
    /// into `expert_ptr_tables`, which is what the `*_indexed*` kernels read.
    /// A consumer that dispatches one expert at a time — qwen4_exp does CPU
    /// top-k and calls `weight_gemv` per expert — needs a tensor it can
    /// sub-offset instead, so this returns the same information in that form.
    ///
    /// Returns `None` when the module is not resident; call
    /// [`Self::ensure_expert_module_resident`] first.
    /// True when `key` was registered, without regard to residency.
    pub fn has_expert_module(&self, key: ExpertModuleKey) -> bool {
        self.module_catalog.contains_key(&key)
    }

    /// Describe `role`'s resident form for `key` from metadata only.
    ///
    /// `None` when the module is unregistered, the role is absent, or the
    /// configured layout has no `weight_gemv` dtype for that quant type — all
    /// three mean "this arch cannot page this expert", which a caller should
    /// treat as a reason to load resident rather than as an error.
    pub fn expert_module_role_desc(
        &self,
        key: ExpertModuleKey,
        role: ExpertRole,
    ) -> Option<PagedRoleDesc> {
        let module = self.module_catalog.get(&key)?;
        let tensor = module
            .tensors
            .iter()
            .find(|t| expert_module_tensor_role(&t.name) == Some(role))?;
        let (m, k) = module_tensor_shape(tensor).ok()?;
        // The dtype is whatever the shared converter yields — asked with a
        // zero-filled buffer of the right length, because these transforms are
        // shape-driven and the answer does not depend on the values. Deriving it
        // from a second `match` here is exactly the duplication that made a paged
        // oq8 expert serve raw bytes.
        let (_, dtype) =
            per_expert_native_form(tensor.quant_type, &vec![0u8; tensor.data_size], m, k)?;
        Some(PagedRoleDesc { dtype, m, k })
    }

    pub fn resident_expert_views(&self, key: ExpertModuleKey) -> Option<ResidentExpertViews<'_>> {
        let m = self.resident_modules.get(&key)?;
        let base = m.tensor.buf.as_ptr() as u64;
        Some(ResidentExpertViews {
            buf: &m.tensor,
            gate_up_rel: m.gate_up_ptr.saturating_sub(base) as usize,
            down_rel: m.down_ptr.saturating_sub(base) as usize,
            gate_up_len: m.gate_up_len,
            down_len: m.down_len,
        })
    }

    pub fn patch_expert_module_ptr_table(
        &self,
        layer: u16,
        top_indices: &[u16],
        gate_up_ptrs: &GpuTensor,
        down_ptrs: &GpuTensor,
        gpu: &mut Gpu,
    ) -> HipResult<()> {
        for &expert in top_indices {
            let key = ExpertModuleKey { layer, expert };
            let Some(module) = self.resident_modules.get(&key) else {
                return Err(hip_bridge::HipError::new(
                    0,
                    &format!(
                        "patch_expert_module_ptr_table: layer={} expert={} not resident",
                        layer, expert
                    ),
                ));
            };
            let offset = (expert as usize) * 8;
            gpu.hip.memcpy_htod_offset(
                &gate_up_ptrs.buf,
                offset,
                &module.gate_up_ptr.to_le_bytes(),
            )?;
            gpu.hip
                .memcpy_htod_offset(&down_ptrs.buf, offset, &module.down_ptr.to_le_bytes())?;
        }
        Ok(())
    }

    /// Evict residents from the LRU front (least-recently-used) until at
    /// least `need_bytes` would fit under the budget. Returns
    /// [`WeightPagerError::BudgetExhausted`] if nothing more can be evicted
    /// but space is still insufficient, OR if `need_bytes > budget` and
    /// the budget is finite (no amount of eviction can fit the requested
    /// weight in that case, and the prior implementation silently drained
    /// the residency map and let the caller violate the cap anyway).
    ///
    /// Frees evicted tensors via `gpu.free_tensor` — the underlying VRAM
    /// returns to the hipfire-rdna allocator pool, available for the next
    /// `transport.fetch`.
    pub fn evict_lru_until(
        &mut self,
        need_bytes: u64,
        gpu: &mut Gpu,
    ) -> Result<(), WeightPagerError> {
        // Reject up front when the requested weight is alone bigger than
        // the budget. Without this guard, `target_used` saturates to 0 and
        // the loop drains the residency map without erroring.
        self.would_fit(need_bytes)?;
        let budget = self.config.eviction_budget().unwrap_or(u64::MAX);
        // How much we need to free so that vram_used + need <= budget.
        let target_used = budget.saturating_sub(need_bytes);
        while self.vram_used_bytes > target_used && !self.lru.is_empty() {
            let id = self
                .lru
                .pop_front()
                .ok_or(WeightPagerError::BudgetExhausted {
                    need_bytes,
                    in_use: self.vram_used_bytes,
                    budget,
                })?;
            if let Some(r) = self.resident.remove(&id) {
                self.vram_used_bytes = self.vram_used_bytes.saturating_sub(r.bytes);
                let _ = gpu.free_tensor(r.tensor);
                if self.config.trace {
                    tracing::debug!(
                        "evict {id:?} ({} bytes) — {} resident, {} used",
                        r.bytes,
                        self.resident.len(),
                        self.vram_used_bytes
                    );
                }
            } else {
                // LRU and residency map are out of sync — caller pushed onto
                // LRU without inserting into `resident`, or removed without
                // updating LRU. In release this is a silent drop; debug
                // builds catch the invariant violation.
                debug_assert!(
                    false,
                    "weight_pager: LRU contained {id:?} but residency map did not"
                );
            }
        }
        while self.vram_used_bytes > target_used {
            let key = self
                .module_lru
                .pop_front()
                .ok_or(WeightPagerError::BudgetExhausted {
                    need_bytes,
                    in_use: self.vram_used_bytes,
                    budget,
                })?;
            if let Some(r) = self.resident_modules.remove(&key) {
                // Push hook 2 of 3 — eviction. Null the slot BEFORE freeing the
                // buffer: between the free and the null the table would name
                // memory the pager no longer owns, and the indexed kernels read
                // it without validation. A stale pointer is worse than a null one
                // (null faults immediately; stale may silently read reused VRAM).
                self.write_expert_ptr_slot(gpu, key, 0, 0)
                    .map_err(WeightPagerError::Hip)?;
                self.vram_used_bytes = self.vram_used_bytes.saturating_sub(r.bytes);
                let _ = gpu.free_tensor(r.tensor);
                self.module_stats.module_evictions =
                    self.module_stats.module_evictions.saturating_add(1);
                if self.config.trace {
                    tracing::debug!(
                        "evict module layer={} expert={} ({} bytes) — {} modules resident, {} used",
                        key.layer,
                        key.expert,
                        r.bytes,
                        self.resident_modules.len(),
                        self.vram_used_bytes
                    );
                }
            } else {
                debug_assert!(
                    false,
                    "weight_pager: module LRU contained {key:?} but residency map did not"
                );
            }
        }
        Ok(())
    }

    /// Free all resident tensors back to the GPU pool. Called on model
    /// teardown so VRAM goes back to the system. After this, the pager is
    /// effectively reset (catalog stays, residency map is empty).
    pub fn free_all(&mut self, gpu: &mut Gpu) {
        for (_id, r) in self.resident.drain() {
            let _ = gpu.free_tensor(r.tensor);
        }
        // Push hook 3 of 3 — bulk teardown. This is the one an explicit
        // patch-at-the-call-site design misses: nothing here ever looked like a
        // "dispatch", so no caller would have thought to re-patch, and every slot
        // would name freed memory. Collect first because `drain()` borrows self.
        let drained: Vec<ExpertModuleKey> = self.resident_modules.keys().copied().collect();
        for key in drained {
            // Best-effort: free_all is a teardown path and must not fail. A failed
            // null here is still safer than the old behaviour, where the slot was
            // never cleared at all.
            let _ = self.write_expert_ptr_slot(gpu, key, 0, 0);
        }
        for (_key, r) in self.resident_modules.drain() {
            let _ = gpu.free_tensor(r.tensor);
        }
        self.lru.clear();
        self.module_lru.clear();
        self.vram_used_bytes = 0;
    }

    /// Get the resident tensor for `id`. Returns `None` if not resident
    /// (caller should `ensure_resident` first). Does not affect LRU.
    pub fn get(&self, id: WeightId) -> Option<&GpuTensor> {
        self.resident.get(&id).map(|r| &r.tensor)
    }

    /// Insert an already-resident weight. Used by the loader for
    /// always-resident weights (token embeds, norms, the router itself in
    /// v0.1) — they live in VRAM from startup but the pager tracks them so
    /// they're visible to `get()` and accounted in `vram_used_bytes`.
    pub fn insert_resident(&mut self, id: WeightId, tensor: GpuTensor, bytes: u64) {
        if let Some(prev) = self.resident.remove(&id) {
            self.vram_used_bytes = self.vram_used_bytes.saturating_sub(prev.bytes);
            self.lru.retain(|x| *x != id);
        }
        self.resident.insert(id, Resident { tensor, bytes });
        self.lru.push_back(id);
        self.vram_used_bytes = self.vram_used_bytes.saturating_add(bytes);
    }

    /// Mark `id` as recently used. No-op if not resident.
    pub fn touch_lru(&mut self, id: WeightId) {
        if let Some(pos) = self.lru.iter().position(|x| *x == id) {
            self.lru.remove(pos);
            self.lru.push_back(id);
        }
    }

    pub fn touch_module_lru(&mut self, key: ExpertModuleKey) {
        self.module_lru.touch(key);
    }

    /// Bytes currently held resident. Cheap (cached, not a sum).
    pub fn vram_used_bytes(&self) -> u64 {
        self.vram_used_bytes
    }

    /// Number of currently-resident weights.
    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }

    /// Pre-flight budget check. Returns Err if a fetch of `need` bytes
    /// could not fit even with full eviction. Used by `ensure_resident`
    /// and `evict_lru_until`; exposed so unit tests can exercise the
    /// invariant without constructing a real Gpu.
    pub fn would_fit(&self, need: u64) -> Result<(), WeightPagerError> {
        let Some(budget) = self.config.eviction_budget() else {
            return Ok(());
        };
        if need > budget {
            return Err(WeightPagerError::BudgetExhausted {
                need_bytes: need,
                in_use: self.vram_used_bytes,
                budget,
            });
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub enum WeightPagerError {
    /// Weight wasn't registered with the pager. Loader bug.
    NotRegistered(WeightId),
    /// Expert module wasn't registered with the pager. Loader/catalog bug.
    ModuleNotRegistered(ExpertModuleKey),
    /// Module table entry is malformed for routed expert paging.
    InvalidModule(String),
    /// Hipfire HIP error (transfer / alloc failed).
    Hip(hip_bridge::HipError),
    /// Eviction couldn't free enough room — budget too small for the
    /// requested weight. User needs to raise `vram_budget_bytes` or
    /// reduce the working set somehow.
    BudgetExhausted {
        need_bytes: u64,
        in_use: u64,
        budget: u64,
    },
    /// Stub for paths still being filled in.
    Unimplemented(&'static str),
}

impl std::fmt::Display for WeightPagerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotRegistered(id) => write!(f, "weight not registered: {id:?}"),
            Self::ModuleNotRegistered(key) => write!(
                f,
                "expert module not registered: layer={} expert={}",
                key.layer, key.expert
            ),
            Self::InvalidModule(msg) => write!(f, "invalid expert module: {msg}"),
            Self::Hip(e) => write!(f, "hip error: {e}"),
            Self::BudgetExhausted {
                need_bytes,
                in_use,
                budget,
            } => write!(
                f,
                "weight pager: cannot evict to fit {need_bytes} bytes \
                 (in_use={in_use}, budget={budget}); raise the LazyLru budget \
                 or reduce paged working set"
            ),
            Self::Unimplemented(why) => write!(f, "weight pager: unimplemented ({why})"),
        }
    }
}

impl std::error::Error for WeightPagerError {}

impl From<hip_bridge::HipError> for WeightPagerError {
    fn from(e: hip_bridge::HipError) -> Self {
        Self::Hip(e)
    }
}

/// Offset of an expert module's weight tensor, for the verbatim (no host
/// repack) page-in path.
///
/// Goes through [`expert_module_tensor_role`] for the same reason
/// `prepare_expert_module` does: this used to be `t.name.contains(role)`, and
/// `"gate_up_proj.awq_scale.weight".contains("gate_up_proj")` is true, so on any
/// artifact carrying AWQ sidecars the FIRST match could be the sidecar and the
/// pointer table would aim the routed GEMV at a scale vector. The repack path
/// had the same defect and it made paged decode ignore its expert weights
/// entirely; this path is only latent because nothing ships pre-transformed
/// expert modules yet.
fn find_module_tensor_rel_ptr(module: &HfqModuleRecord, role: ExpertRole) -> Option<usize> {
    module
        .tensors
        .iter()
        .find(|t| expert_module_tensor_role(&t.name) == Some(role))
        .map(|t| t.rel_offset)
}

/// On-disk byte length of one role's tensor. Correct as a RESIDENT length only
/// on the verbatim-fetch path, where nothing is repacked; the repacking path
/// takes its lengths from `PreparedExpertModule`.
fn find_module_tensor_len(module: &HfqModuleRecord, role: ExpertRole) -> Option<usize> {
    module
        .tensors
        .iter()
        .find(|t| expert_module_tensor_role(&t.name) == Some(role))
        .map(|t| t.data_size)
}

// ---------------------------------------------------------------------------
// Convenience: open an HfqFile by path. The loader uses the existing
// HfqFile::open directly; this re-export keeps the module's surface minimal.
// ---------------------------------------------------------------------------

/// Forwarding helper so callers don't need a separate `use crate::hfq::HfqFile`.
pub fn open_hfq(path: &Path) -> std::io::Result<HfqFile> {
    HfqFile::open(path)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {

    /// The headroom guard subtracts module bytes AND on-drive bytes. If a name
    /// could be both, the two subtractions would double-count and the guard
    /// would admit a load that does not fit — the failure direction that OOM-kills
    /// the session. Also pins the pattern against a typo: a `shard` that matched
    /// nothing would silently return 0 bytes on drive, restoring the 172.2 GiB
    /// refusal this function exists to fix.
    #[test]
    fn on_drive_is_disjoint_from_modules() {
        use super::{expert_module_tensor_role as role, on_drive_tensor};

        // Real shard names from the 180B must match, or the subtraction is a no-op.
        for n in [
            "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight",
            "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_99.weight",
        ] {
            assert!(on_drive_tensor(n), "must be priced as on-drive: {n}");
            assert_eq!(
                role(n),
                None,
                "an on-drive tensor must not be a module member"
            );
        }

        // Routed-expert weights are priced by estimated_module_resident_bytes.
        for n in [
            "model.layers.0.mlp.experts.11.gate_up_proj.weight",
            "model.layers.0.mlp.experts.11.down_proj.weight",
        ] {
            assert!(
                !on_drive_tensor(n),
                "module weight must not be double-subtracted: {n}"
            );
        }

        // Neighbours that stay resident must not be swept up.
        assert!(!on_drive_tensor(
            "model.language_model.layers.0.ple.ple_embedding.weight"
        ));
    }

    /// A sidecar must never claim the weight's slot. This is the exact bug that
    /// made paged decode ignore its own expert weights on every calibrated
    /// artifact; `contains` passes this list, `ends_with` does not.
    #[test]
    fn expert_module_sidecars_do_not_claim_the_weight_slot() {
        use super::expert_module_tensor_role as role;
        let p = "model.layers.0.mlp.experts.11.";
        assert_eq!(
            role(&format!("{p}gate_up_proj.weight")),
            Some(ExpertRole::GateUp)
        );
        assert_eq!(
            role(&format!("{p}down_proj.weight")),
            Some(ExpertRole::Down)
        );
        for sidecar in [
            "gate_up_proj.awq_scale.weight",
            "down_proj.awq_scale.weight",
            "gate_up_proj.scale.weight",
        ] {
            assert_eq!(
                role(&format!("{p}{sidecar}")),
                None,
                "{sidecar} must not claim an expert weight slot"
            );
        }
    }

    /// Both page-in paths must agree on which tensor is the weight: the repack
    /// path via `prepare_expert_module`, and the verbatim path via
    /// `find_module_tensor_rel_ptr`. They had the same `contains` bug; a fix to
    /// one that missed the other would be silent, because only the repack path
    /// is exercised by any shipping artifact today.
    #[test]
    fn verbatim_page_in_picks_the_weight_not_the_sidecar() {
        use super::{find_module_tensor_rel_ptr, ExpertRole};
        let t = |name: &str, rel: usize| HfqModuleTensor {
            name: name.to_string(),
            quant_type: 36,
            shape: vec![2048, 3072],
            group_size: 256,
            rel_offset: rel,
            data_size: 8,
        };
        let module = HfqModuleRecord {
            module_id: "layers.0.experts.7".into(),
            kind: crate::hfq_modules::HfqModuleKind::RoutedExpert,
            layer: Some(0),
            expert: Some(7),
            placement_policy: None,
            data_offset: 0,
            data_size: 64,
            // Sidecars interleaved exactly as the writer emits them: each
            // weight is immediately followed by its scale.
            tensors: vec![
                t("model.layers.0.mlp.experts.7.gate_up_proj.weight", 0),
                t(
                    "model.layers.0.mlp.experts.7.gate_up_proj.awq_scale.weight",
                    16,
                ),
                t("model.layers.0.mlp.experts.7.down_proj.weight", 32),
                t(
                    "model.layers.0.mlp.experts.7.down_proj.awq_scale.weight",
                    48,
                ),
            ],
        };
        assert_eq!(
            find_module_tensor_rel_ptr(&module, ExpertRole::GateUp),
            Some(0)
        );
        assert_eq!(
            find_module_tensor_rel_ptr(&module, ExpertRole::Down),
            Some(32)
        );
    }

    use super::*;
    use std::io::Write;

    #[test]
    fn weight_id_is_hashable() {
        let mut map = HashMap::new();
        let a = WeightId::Expert {
            layer: 0,
            expert: 0,
            role: ExpertRole::GateUp,
        };
        let b = WeightId::Expert {
            layer: 0,
            expert: 0,
            role: ExpertRole::Down,
        };
        map.insert(a, 1u32);
        map.insert(b, 2u32);
        assert_eq!(map.get(&a), Some(&1));
        assert_eq!(map.get(&b), Some(&2));
    }

    /// Write some bytes to a temp file and verify `PreadH2DTransport::open`
    /// can read arbitrary ranges via the staging buffer. The actual upload
    /// to GPU is exercised in integration tests; here we directly call the
    /// pread helper to keep the unit test device-free.
    #[test]
    fn pread_transport_reads_range() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("hipfire-pager-test-{}.bin", std::process::id()));
        let payload: Vec<u8> = (0..1024u32).flat_map(|i| (i as u8).to_le_bytes()).collect();
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&payload)
            .unwrap();

        let mut t = PreadH2DTransport::open(&path).unwrap();
        // Read [256..768) — should match payload[256..768].
        t.pread_into_staging(256, 512).unwrap();
        assert_eq!(&t.staging[..512], &payload[256..768]);
        // Read a smaller range; staging must cover it.
        t.pread_into_staging(0, 16).unwrap();
        assert_eq!(&t.staging[..16], &payload[..16]);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn pager_starts_empty() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("hipfire-pager-empty-{}.bin", std::process::id()));
        std::fs::File::create(&path)
            .unwrap()
            .write_all(b"x")
            .unwrap();
        let pager = WeightPager::with_pread_transport(&path, PagerConfig::default()).unwrap();
        assert_eq!(pager.registered_count(), 0);
        assert_eq!(pager.vram_used_bytes(), 0);
        let _ = std::fs::remove_file(&path);
    }

    /// An unregistered layer must be reported as unmaintained, and slot writes
    /// for it must be a silent no-op rather than an error.
    ///
    /// This is the predicate backend selection keys on. If it ever returned true
    /// for a layer the pager is not maintaining, selection would admit the indexed
    /// paged path against a table nobody updates — which is precisely the null
    /// dereference that wedges the GPU (BUGS.md, `non_null=0/256`). Getting a
    /// false positive here is therefore a device-crash bug, not a logic slip.
    #[test]
    fn unregistered_layer_is_not_maintained_and_slot_writes_are_noops() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("hipfire-pager-ptrtbl-{}.bin", std::process::id()));
        std::fs::File::create(&path)
            .unwrap()
            .write_all(b"x")
            .unwrap();
        let pager = WeightPager::with_pread_transport(&path, PagerConfig::default()).unwrap();

        assert!(
            !pager.expert_ptr_tables_registered(0),
            "a layer nobody registered must never report as maintained"
        );
        assert!(!pager.expert_ptr_tables_registered(39));

        // No GPU is touched: with no tables registered the write returns early,
        // which is what makes a fully-resident model pay nothing for this path.
        // (The device-write half is verified end to end with
        // HIPFIRE_MOE_PTR_TABLE_DUMP on real hardware — a unit test cannot
        // allocate device tables.)
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn register_then_get_returns_none_until_resident() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("hipfire-pager-reg-{}.bin", std::process::id()));
        std::fs::File::create(&path)
            .unwrap()
            .write_all(b"x")
            .unwrap();
        let mut pager = WeightPager::with_pread_transport(&path, PagerConfig::default()).unwrap();
        let id = WeightId::Expert {
            layer: 0,
            expert: 0,
            role: ExpertRole::GateUp,
        };
        pager.register(id, ByteRange { offset: 0, len: 1 });
        assert_eq!(pager.registered_count(), 1);
        // Catalog hit, not yet resident → get returns None.
        assert!(!pager.is_resident(id));
        assert!(pager.get(id).is_none());
        // ensure_resident requires a real Gpu — exercised in integration tests.
        let _ = std::fs::remove_file(&path);
    }

    /// A routed expert whose tensors are stored in one quant type, sized so the
    /// on-disk bytes match that type's real layout.
    fn routed_module_qt(qt: u8, gate_up_len: usize, down_len: usize) -> HfqModuleRecord {
        HfqModuleRecord {
            module_id: "layers.0.experts.0".to_string(),
            kind: HfqModuleKind::RoutedExpert,
            layer: Some(0),
            expert: Some(0),
            placement_policy: Some("lazy_lru".to_string()),
            data_offset: 4096,
            data_size: gate_up_len + down_len,
            tensors: vec![
                crate::hfq_modules::HfqModuleTensor {
                    name: "model.layers.0.mlp.experts.0.gate_up_proj.weight".to_string(),
                    quant_type: qt,
                    shape: vec![1024, 2048],
                    group_size: 256,
                    rel_offset: 0,
                    data_size: gate_up_len,
                },
                crate::hfq_modules::HfqModuleTensor {
                    name: "model.layers.0.mlp.experts.0.down_proj.weight".to_string(),
                    quant_type: qt,
                    shape: vec![2048, 512],
                    group_size: 256,
                    rel_offset: gate_up_len,
                    data_size: down_len,
                },
            ],
        }
    }

    /// A prepared module must report each role's OWN length, not "the rest of
    /// the module".
    ///
    /// `ResidentExpertViews` hands an arch two offsets into one allocation. The
    /// arch used to slice each role to the END of that allocation, so gate_up's
    /// view carried down_proj's bytes too. That is invisible to any consumer
    /// that only reads forward from the offset -- and fatal to one that derives
    /// a stride from the LENGTH, which the compact Opus arm of `weight_gemv`
    /// does (`block_stride = byte_size / blocks`). An over-long view gives an
    /// over-large stride, which reads the same bytes as a different format: the
    /// 180B qwen4_exp artifact loaded fine and produced non-finite logits on the
    /// first token.
    ///
    /// Asserted as "gate_up ends at or before down starts" as well as on the
    /// exact lengths, because the containment property is the one the consumer
    /// actually depends on.
    #[test]
    fn prepared_roles_report_their_own_lengths_not_the_rest_of_the_module() {
        for (qt, group) in [
            (QuantType::OqPlusCompact, 256usize),
            (QuantType::OqPlusCompactG128, 128usize),
        ] {
            let block = 2 + group / 2 + 2 * 2;
            let (gu_m, gu_k) = (1024usize, 2048usize);
            let (dn_m, dn_k) = (2048usize, 512usize);
            let gu_len = (gu_m * gu_k / group) * block;
            let dn_len = (dn_m * dn_k / group) * block;
            let module = routed_module_qt(qt.code(), gu_len, dn_len);
            let disk: Vec<u8> = (0..gu_len + dn_len).map(|i| (i % 251) as u8 | 1).collect();

            let prepared =
                prepare_expert_module(&module, &disk, ExpertResidentLayout::PerExpertNative)
                    .expect("prepare");

            assert_eq!(
                prepared.gate_up_len, gu_len,
                "{qt:?}: compact only reorders, so gate_up keeps its disk length"
            );
            assert_eq!(prepared.down_len, dn_len, "{qt:?}: same for down");
            assert!(
                prepared.gate_up_rel + prepared.gate_up_len <= prepared.down_rel,
                "{qt:?}: gate_up's region ({}..{}) runs into down's ({}) -- a view \
                 sliced to gate_up_len would carry down_proj's bytes",
                prepared.gate_up_rel,
                prepared.gate_up_rel + prepared.gate_up_len,
                prepared.down_rel
            );
            assert!(
                prepared.down_rel + prepared.down_len <= prepared.bytes.len(),
                "{qt:?}: down's region runs past the module"
            );
            assert_ne!(
                prepared.gate_up_len,
                prepared.bytes.len() - prepared.gate_up_rel,
                "{qt:?}: gate_up_len equals the rest of the module, which is the \
                 bug this test exists for"
            );
        }
    }

    /// A paged expert must be BYTE-IDENTICAL to the same expert loaded resident.
    ///
    /// The two sides are `prepare_expert_module` (paged) and
    /// `oq8_arch_load_allow_compact` (resident, what `stack_experts` calls). They
    /// were not identical: the resident loader normalises the sparse-overlay
    /// padding before splitting planes and the paged one only split, so a paged
    /// expert decoded with junk corrections in the unused overlay slots. Nothing
    /// errors on that — the logits are just wrong — so the invariant is asserted
    /// here rather than left to a serving diff.
    ///
    /// Overlay bytes are deliberately filled with a non-zero pattern; with a
    /// zeroed buffer both paths agree trivially and the test proves nothing.
    #[test]
    fn a_paged_compact_expert_matches_the_resident_loader_byte_for_byte() {
        for (qt, group) in [
            (QuantType::OqPlusCompact, 256usize),
            (QuantType::OqPlusCompactG128, 128usize),
        ] {
            // n_out = 2 correction slots, which is what makes the padding real.
            let block = 2 + group / 2 + 2 * 2;
            let (gu_m, gu_k) = (1024usize, 2048usize);
            let (dn_m, dn_k) = (2048usize, 512usize);
            let gu_len = (gu_m * gu_k / group) * block;
            let dn_len = (dn_m * dn_k / group) * block;
            let mut module = routed_module_qt(qt.code(), gu_len, dn_len);
            for t in &mut module.tensors {
                t.group_size = group as u32;
            }

            let disk: Vec<u8> = (0..gu_len + dn_len).map(|i| (i % 251 + 1) as u8).collect();
            let prepared =
                prepare_expert_module(&module, &disk, ExpertResidentLayout::PerExpertNative)
                    .expect("prepare");

            for (rel_start, len, m, k, resident_rel) in [
                (0usize, gu_len, gu_m, gu_k, prepared.gate_up_rel),
                (gu_len, dn_len, dn_m, dn_k, prepared.down_rel),
            ] {
                let (want, _) = crate::oq8_arch::oq8_arch_load_allow_compact(
                    qt.code(),
                    &disk[rel_start..rel_start + len],
                    m,
                    k,
                )
                .expect("resident loader handles compact");
                assert_eq!(
                    &prepared.bytes[resident_rel..resident_rel + want.len()],
                    &want[..],
                    "{qt:?} [{m}, {k}]: paged bytes differ from the resident loader"
                );
            }
        }
    }

    /// `PerExpertNative` must NOT expand compact.
    ///
    /// The indexed layout converts `OqPlusCompact` to Oq8 MoE blocks — 4.25 b/w
    /// becoming 8.125, 1.80x — because those kernels cannot read compact. A
    /// per-expert consumer reads compact directly (`gemv_oq_compact_grouped`,
    /// the iu4x2 GEMMs), so its residency must stay at the disk length:
    /// `split_compact_planes` only reorders bytes.
    ///
    /// Asserted as a RATIO against the indexed layout rather than a constant,
    /// because the expansion is the thing that must not happen, and a constant
    /// would still pass if both paths grew.
    #[test]
    fn per_expert_native_keeps_compact_compact() {
        // Compact blocks: [f16 scale][k/2 nibbles] per group, no overlay.
        let gu_groups = 1024 * 2048 / 256;
        let dn_groups = 2048 * 512 / 256;
        let block = 2 + 128;
        let m = routed_module_qt(
            QuantType::OqPlusCompact.code(),
            gu_groups * block,
            dn_groups * block,
        );

        let native = module_resident_len(&m, ExpertResidentLayout::PerExpertNative).unwrap();
        let indexed = module_resident_len(&m, ExpertResidentLayout::IndexedMoeBlocks).unwrap();

        assert_eq!(
            native, m.data_size,
            "compact must stay at its disk length under PerExpertNative"
        );
        assert!(
            indexed > native,
            "the indexed layout expands compact ({indexed} vs {native}); if it no \
             longer does, this test has lost its point"
        );
    }

    /// G128 compact (qt 52) is what qwen4_exp's `down_proj` is, and the indexed
    /// path does not list it at all — it falls through to the disk length, which
    /// is right only by accident. Under `PerExpertNative` it is right on purpose.
    #[test]
    fn per_expert_native_handles_compact_g128() {
        let gu_groups = 1024 * 2048 / 128;
        let dn_groups = 2048 * 512 / 128;
        let block = 2 + 64;
        let m = routed_module_qt(
            QuantType::OqPlusCompactG128.code(),
            gu_groups * block,
            dn_groups * block,
        );
        assert_eq!(
            module_resident_len(&m, ExpertResidentLayout::PerExpertNative).unwrap(),
            m.data_size
        );
        assert!(
            module_requires_host_repack(&m, ExpertResidentLayout::PerExpertNative),
            "compact needs its planes split before a per-expert GEMV reads it"
        );
    }

    /// The whole point of `Oq4G256MoeBlocks`: it is stored in the layout the
    /// indexed kernels consume, so page-in is a verbatim fetch instead of a
    /// per-module CPU transform. Canonical OQ4 must still repack.
    #[test]
    fn moe_blocks_storage_needs_no_host_repack_but_canonical_does() {
        let groups_gu = 1024 * 2048 / 256;
        let groups_dn = 2048 * 512 / 256;

        let canonical =
            routed_module_qt(QuantType::Oq4G256.code(), groups_gu * 130, groups_dn * 130);
        assert!(
            module_requires_host_repack(&canonical, ExpertResidentLayout::IndexedMoeBlocks),
            "canonical OQ4 is 130 B/group on disk and must be transformed on page-in"
        );

        let packed = routed_module_qt(
            QuantType::Oq4G256MoeBlocks.code(),
            groups_gu * 132,
            groups_dn * 132,
        );
        assert!(
            !module_requires_host_repack(&packed, ExpertResidentLayout::IndexedMoeBlocks),
            "pre-transformed OQ4 must be fetched verbatim — this predicate IS the CPU cost"
        );
    }

    /// Both forms resolve to the SAME resident length; they differ only in what
    /// is on disk. If these ever diverge the pager would size a slab wrong.
    #[test]
    fn moe_blocks_and_canonical_agree_on_resident_length() {
        let groups_gu = 1024 * 2048 / 256;
        let groups_dn = 2048 * 512 / 256;
        let canonical =
            routed_module_qt(QuantType::Oq4G256.code(), groups_gu * 130, groups_dn * 130);
        let packed = routed_module_qt(
            QuantType::Oq4G256MoeBlocks.code(),
            groups_gu * 132,
            groups_dn * 132,
        );

        for (tc, tp) in canonical.tensors.iter().zip(&packed.tensors) {
            assert_eq!(
                module_tensor_resident_len(tc, ExpertResidentLayout::IndexedMoeBlocks).unwrap(),
                module_tensor_resident_len(tp, ExpertResidentLayout::IndexedMoeBlocks).unwrap(),
                "resident length must not depend on which on-disk form was used"
            );
        }
        // And the pre-transformed on-disk size IS the resident size.
        assert_eq!(
            module_tensor_resident_len(&packed.tensors[0], ExpertResidentLayout::IndexedMoeBlocks)
                .unwrap(),
            packed.tensors[0].data_size,
        );
    }

    fn routed_module(layer: u16, expert: u16) -> HfqModuleRecord {
        HfqModuleRecord {
            module_id: format!("layers.{layer}.experts.{expert}"),
            kind: HfqModuleKind::RoutedExpert,
            layer: Some(layer),
            expert: Some(expert),
            placement_policy: Some("lazy_lru".to_string()),
            data_offset: 4096,
            data_size: 64,
            tensors: vec![
                crate::hfq_modules::HfqModuleTensor {
                    name: format!("model.layers.{layer}.mlp.experts.{expert}.gate_up_proj.weight"),
                    quant_type: 15,
                    shape: vec![8, 4],
                    group_size: 256,
                    rel_offset: 0,
                    data_size: 32,
                },
                crate::hfq_modules::HfqModuleTensor {
                    name: format!("model.layers.{layer}.mlp.experts.{expert}.down_proj.weight"),
                    quant_type: 15,
                    shape: vec![4, 4],
                    group_size: 256,
                    rel_offset: 32,
                    data_size: 32,
                },
            ],
        }
    }

    #[test]
    fn register_expert_modules_tracks_catalog_stats() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "hipfire-pager-module-reg-{}.bin",
            std::process::id()
        ));
        std::fs::File::create(&path)
            .unwrap()
            .write_all(b"x")
            .unwrap();
        let mut pager = WeightPager::with_pread_transport(&path, PagerConfig::default()).unwrap();
        let n = pager
            .register_expert_modules([routed_module(2, 7), routed_module(2, 8)])
            .unwrap();
        assert_eq!(n, 2);
        assert_eq!(pager.registered_module_count(), 2);
        let stats = pager.module_stats();
        assert_eq!(stats.registered_modules, 2);
        assert_eq!(stats.resident_modules, 0);
        assert_eq!(stats.resident_module_bytes, 0);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn register_expert_module_rejects_missing_down_tensor() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "hipfire-pager-module-bad-{}.bin",
            std::process::id()
        ));
        std::fs::File::create(&path)
            .unwrap()
            .write_all(b"x")
            .unwrap();
        let mut pager = WeightPager::with_pread_transport(&path, PagerConfig::default()).unwrap();
        let mut module = routed_module(0, 0);
        module.tensors.retain(|t| !t.name.contains("down_proj"));
        assert!(matches!(
            pager.register_expert_module(module),
            Err(WeightPagerError::InvalidModule(_))
        ));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn canonical_oq4_module_prepares_indexed_blocks_and_resident_offsets() {
        let mut gate_up = vec![0u8; 130];
        gate_up[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        gate_up[2..].fill(0x21);
        let mut down = vec![0u8; 130];
        down[..2].copy_from_slice(&0x3800u16.to_le_bytes());
        down[2..].fill(0x87);

        let mut disk = gate_up.clone();
        disk.resize(160, 0);
        disk.extend_from_slice(&down);
        let module = HfqModuleRecord {
            module_id: "layers.0.experts.0".to_string(),
            kind: HfqModuleKind::RoutedExpert,
            layer: Some(0),
            expert: Some(0),
            placement_policy: Some("lazy_lru".to_string()),
            data_offset: 4096,
            data_size: disk.len(),
            tensors: vec![
                HfqModuleTensor {
                    name: "model.layers.0.mlp.experts.0.gate_up_proj.weight".to_string(),
                    quant_type: QuantType::Oq4G256.code(),
                    shape: vec![1, 256],
                    group_size: 256,
                    rel_offset: 0,
                    data_size: gate_up.len(),
                },
                HfqModuleTensor {
                    name: "model.layers.0.mlp.experts.0.down_proj.weight".to_string(),
                    quant_type: QuantType::Oq4G256.code(),
                    shape: vec![1, 256],
                    group_size: 256,
                    rel_offset: 160,
                    data_size: down.len(),
                },
            ],
        };

        assert_eq!(
            module_resident_len(&module, ExpertResidentLayout::IndexedMoeBlocks).unwrap(),
            292
        );
        let prepared =
            prepare_expert_module(&module, &disk, ExpertResidentLayout::IndexedMoeBlocks).unwrap();
        assert_eq!(prepared.bytes.len(), 292);
        assert_eq!(prepared.gate_up_rel, 0);
        assert_eq!(prepared.down_rel, 160);
        assert_eq!(&prepared.bytes[..4], &1.0f32.to_le_bytes());
        assert_eq!(&prepared.bytes[4..132], &gate_up[2..]);
        assert_eq!(&prepared.bytes[160..164], &0.5f32.to_le_bytes());
        assert_eq!(&prepared.bytes[164..292], &down[2..]);
    }

    #[test]
    fn routed_module_rejects_dense_arch_packed_oq4_storage() {
        let mut module = routed_module(0, 0);
        module.tensors[0].quant_type = QuantType::Oq4G256ArchPacked.code();
        assert!(matches!(
            module_resident_len(&module, ExpertResidentLayout::IndexedMoeBlocks),
            Err(WeightPagerError::InvalidModule(message))
                if message.contains("dense Oq4G256ArchPacked")
        ));
    }

    /// `PinAll` must never evict and never reject. Both were previously
    /// spelled `vram_budget_bytes == u64::MAX`, and the old code carried that
    /// comparison at three separate sites — miss one and a pinned pager quietly
    /// starts evicting. Routing every consult through `eviction_budget()` is
    /// what this asserts.
    #[test]
    fn pin_all_never_budgets_and_lazy_lru_does() {
        let pin = PagerConfig {
            expert_layout: ExpertResidentLayout::IndexedMoeBlocks,
            residency: ResidencyPolicy::PinAll,
            trace: false,
        };
        assert_eq!(pin.eviction_budget(), None);
        // The default has always been "no eviction"; it must stay that way.
        assert_eq!(PagerConfig::default().eviction_budget(), None);

        let lazy = PagerConfig {
            expert_layout: ExpertResidentLayout::IndexedMoeBlocks,
            residency: ResidencyPolicy::LazyLru {
                vram_budget_bytes: 100,
            },
            trace: false,
        };
        assert_eq!(lazy.eviction_budget(), Some(100));

        // A LazyLru of u64::MAX is PinAll spelled the old way. It must NOT come
        // back as Some(u64::MAX), or `evict_lru_until` walks the LRU to free
        // bytes it can never need.
        let unlimited = PagerConfig {
            expert_layout: ExpertResidentLayout::IndexedMoeBlocks,
            residency: ResidencyPolicy::LazyLru {
                vram_budget_bytes: u64::MAX,
            },
            trace: false,
        };
        assert_eq!(unlimited.eviction_budget(), None);
    }

    /// Regression: a need bigger than the entire budget must NOT cause
    /// `evict_lru_until` to silently drain the residency map and return Ok.
    /// Prior to this guard, `target_used = budget.saturating_sub(need)` was 0
    /// and the loop exited cleanly even though the subsequent fetch in
    /// `ensure_resident` would push usage past the cap.
    #[test]
    fn would_fit_rejects_need_bigger_than_budget() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("hipfire-pager-budget-{}.bin", std::process::id()));
        std::fs::File::create(&path)
            .unwrap()
            .write_all(b"x")
            .unwrap();
        let pager = WeightPager::with_pread_transport(
            &path,
            PagerConfig {
                expert_layout: ExpertResidentLayout::IndexedMoeBlocks,
                residency: ResidencyPolicy::LazyLru {
                    vram_budget_bytes: 100,
                },
                trace: false,
            },
        )
        .unwrap();
        // need <= budget → ok
        assert!(pager.would_fit(50).is_ok());
        assert!(pager.would_fit(100).is_ok());
        // need > budget → BudgetExhausted, even on an empty pager
        match pager.would_fit(1000) {
            Err(WeightPagerError::BudgetExhausted {
                need_bytes,
                in_use,
                budget,
            }) => {
                assert_eq!(need_bytes, 1000);
                assert_eq!(in_use, 0);
                assert_eq!(budget, 100);
            }
            other => panic!("expected BudgetExhausted, got {other:?}"),
        }
        let _ = std::fs::remove_file(&path);
    }

    /// Sanity: with the unlimited budget (default), would_fit accepts
    /// arbitrary sizes — the cap is a no-op in that mode.
    #[test]
    fn would_fit_accepts_anything_when_budget_unlimited() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("hipfire-pager-unlim-{}.bin", std::process::id()));
        std::fs::File::create(&path)
            .unwrap()
            .write_all(b"x")
            .unwrap();
        let pager = WeightPager::with_pread_transport(&path, PagerConfig::default()).unwrap();
        // Default is u64::MAX; even u64::MAX - 1 fits.
        assert!(pager.would_fit(u64::MAX - 1).is_ok());
        let _ = std::fs::remove_file(&path);
    }
}

#[cfg(test)]
mod gtt_cost_tests {
    use super::gtt_alloc_cost_fragmented;

    const KIB: usize = 1 << 10;
    const MIB: usize = 1 << 20;

    /// Every row is a measured pair from `examples/gtt_granularity` on gfx1151.
    #[test]
    fn matches_the_measured_table() {
        let measured: &[(usize, usize)] = &[
            // page-granular regime
            (4 * KIB, 4 * KIB),
            (32 * KIB, 32 * KIB),
            (96 * KIB, 96 * KIB),
            (512 * KIB, 512 * KIB),
            // next-power-of-two regime
            (768 * KIB, MIB),
            (MIB, MIB),
            (1_310_720, 2 * MIB),
            (1_572_864, 2 * MIB),
            (1_835_008, 2 * MIB),
            (2 * MIB, 2 * MIB),
            // 2 MiB-multiple regime -- NOT next-power-of-two
            (2_129_920, 4 * MIB),
            (2_621_440, 4 * MIB),
            (3 * MIB, 4 * MIB),
            (4_325_376, 6 * MIB),
            (5 * MIB, 6 * MIB),
            (6 * MIB, 6 * MIB),
            (9 * MIB, 10 * MIB),
        ];
        for &(request, expect) in measured {
            assert_eq!(
                gtt_alloc_cost_fragmented(request),
                expect,
                "gtt_alloc_cost_fragmented({request}) should be {expect}"
            );
        }
    }

    #[test]
    fn the_two_routed_expert_sizes_pay_the_tax() {
        // What a 35B-A3B load actually requests per expert, today.
        assert_eq!(gtt_alloc_cost_fragmented(1_064_960), 2 * MIB);
        assert_eq!(gtt_alloc_cost_fragmented(2_129_920), 4 * MIB);
    }

    #[test]
    fn splitting_the_scale_plane_removes_the_tax() {
        // The point of grouping scales: the payload plane is exactly a power of
        // two (1 byte per weight, and weight counts are powers of two), so it
        // pays nothing -- and the scales, grouped per layer, are one clean
        // allocation instead of 128 boundary-crossing ones.
        assert_eq!(gtt_alloc_cost_fragmented(2 * MIB), 2 * MIB);
        assert_eq!(gtt_alloc_cost_fragmented(MIB), MIB);
        assert_eq!(gtt_alloc_cost_fragmented(6 * MIB), 6 * MIB);
        // Same weights, same scales, 1.969x less GTT.
        let split = gtt_alloc_cost_fragmented(2 * MIB) + gtt_alloc_cost_fragmented(MIB);
        let interleaved =
            gtt_alloc_cost_fragmented(2_129_920) + gtt_alloc_cost_fragmented(1_064_960);
        assert_eq!(interleaved, 6 * MIB);
        assert_eq!(split, 3 * MIB);
    }

    #[test]
    fn a_small_scale_block_is_not_charged_a_whole_mib() {
        // The bug this replaced: charging a 1 MiB granule below 2 MiB made a
        // 32 KiB scale block cost 32x what it does.
        assert_eq!(gtt_alloc_cost_fragmented(32 * KIB), 32 * KIB);
        assert_eq!(gtt_alloc_cost_fragmented(49_152), 49_152);
    }

    #[test]
    fn zero_is_free() {
        assert_eq!(gtt_alloc_cost_fragmented(0), 0);
    }
}

/// Least-recently-used order over resident expert modules, O(log n) per touch.
///
/// It was a `VecDeque` searched with `position()` on every hit: once a model's
/// whole expert table is resident (Flash-Next: 24,576 modules) that scan ran
/// 480 times per decode token and was the single largest CPU stall between the
/// MoE layers. Each key carries the stamp of its last use; the map orders
/// stamps, so the front is the least recently used key, exactly as before.
#[derive(Default)]
struct ModuleLru {
    by_stamp: std::collections::BTreeMap<u64, ExpertModuleKey>,
    stamp: HashMap<ExpertModuleKey, u64>,
    clock: u64,
}

impl ModuleLru {
    fn push_back(&mut self, key: ExpertModuleKey) {
        self.clock += 1;
        if let Some(old) = self.stamp.insert(key, self.clock) {
            self.by_stamp.remove(&old);
        }
        self.by_stamp.insert(self.clock, key);
    }

    /// Move `key` to the back if present (a hit); absent keys are ignored.
    fn touch(&mut self, key: ExpertModuleKey) {
        if self.stamp.contains_key(&key) {
            self.push_back(key);
        }
    }

    fn pop_front(&mut self) -> Option<ExpertModuleKey> {
        let (_, key) = self.by_stamp.pop_first()?;
        self.stamp.remove(&key);
        Some(key)
    }

    fn clear(&mut self) {
        self.by_stamp.clear();
        self.stamp.clear();
    }
}

#[cfg(test)]
mod module_lru_tests {
    use super::{ExpertModuleKey, ModuleLru};

    fn k(e: u16) -> ExpertModuleKey {
        ExpertModuleKey {
            layer: 0,
            expert: e,
        }
    }

    #[test]
    fn evicts_least_recently_used_first() {
        let mut lru = ModuleLru::default();
        for e in 0..4 {
            lru.push_back(k(e));
        }
        lru.touch(k(0)); // 1 2 3 0
        lru.touch(k(9)); // absent: no-op
        lru.touch(k(2)); // 1 3 0 2
        let order: Vec<u16> = std::iter::from_fn(|| lru.pop_front())
            .map(|x| x.expert)
            .collect();
        assert_eq!(order, vec![1, 3, 0, 2]);
        assert!(lru.pop_front().is_none());
    }
}

/// `POSIX_FADV_WILLNEED` on a byte range of `file`: start reading it into the
/// page cache without waiting.
fn fadvise_willneed(file: &File, offset: usize, len: usize) {
    #[cfg(unix)]
    fadvise(file, offset, len, libc::POSIX_FADV_WILLNEED);
    #[cfg(not(unix))]
    let _ = (file, offset, len);
}

fn fadvise_dontneed(file: &File, offset: usize, len: usize) {
    #[cfg(unix)]
    fadvise(file, offset, len, libc::POSIX_FADV_DONTNEED);
    #[cfg(not(unix))]
    let _ = (file, offset, len);
}

#[cfg(unix)]
fn fadvise(file: &File, offset: usize, len: usize, advice: libc::c_int) {
    use std::os::unix::io::AsRawFd;
    unsafe {
        libc::posix_fadvise(
            file.as_raw_fd(),
            offset as libc::off_t,
            len as libc::off_t,
            advice,
        );
    }
}

/// Cumulative microseconds some task stalled on memory (`/proc/pressure/memory`
/// `some total=`), or `None` without PSI.
pub fn memory_stall_us() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/pressure/memory").ok()?;
    s.lines()
        .find(|l| l.starts_with("some"))?
        .split_whitespace()
        .find_map(|f| f.strip_prefix("total="))?
        .parse()
        .ok()
}
