// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 hipfire contributors
// hipfire — see LICENSE and NOTICE in the project root.

//! # hipfire-archs — the arch aggregation point
//!
//! Every architecture registers itself at link time via
//! [`hipfire_arch_api::register_arch!`], but Rust drops rlibs whose items are
//! never referenced — which would drop the registrations with them. This crate
//! force-links each arch crate so all registrations survive, and exposes the
//! process-wide [`ArchRegistry`] built from them.
//!
//! ## Adding an architecture
//!
//! 1. add the arch crate to this crate's `Cargo.toml` `[dependencies]`;
//! 2. add a `use <crate> as _;` line to [`force_link`] below.
//!
//! That's it — no daemon/scheduler/quantizer edits. The completeness gate
//! (`no-gpu-ci`) fails if a shipped catalog id has no registered arch.

use hipfire_arch_api::ArchRegistry;
use std::sync::OnceLock;

/// Force-link every arch crate so its `register_arch!` submissions are pulled into
/// the final binary. Referencing the crate (even as `_`) creates the link edge.
mod force_link {
    // Every migrated family's offline Ingest spec (llama, qwen, gemma3, deepseek4,
    // nemotron, …), via the lean bundle.
    #[allow(unused_imports)]
    use hipfire_arch_specs as _;
    // Serving-heavy factory registrations are kept out of the lean spec bundle,
    // but must be force-linked into daemon/eval binaries through this aggregate.
    #[allow(unused_imports)]
    use hipfire_arch_gemma4 as _;
    #[allow(unused_imports)]
    use hipfire_arch_idefics3 as _;
    #[allow(unused_imports)]
    use hipfire_arch_qwen2 as _;
    #[allow(unused_imports)]
    use hipfire_arch_qwen4exp as _;
    // The template's two halves (serving ToyModel + offline Ingest) on one id.
    #[allow(unused_imports)]
    use hipfire_arch_template as _;
    #[allow(unused_imports)]
    use hipfire_arch_template_spec as _;
}

pub use hipfire_arch_api::{self as api, Arch, ArchId, Caps, RegisteredArch};

static REGISTRY: OnceLock<ArchRegistry> = OnceLock::new();

/// The process-wide arch registry, built once from all linked registrations.
pub fn registry() -> &'static ArchRegistry {
    REGISTRY.get_or_init(ArchRegistry::build)
}

/// True if `arch_id` (an on-disk `u32` header value) denotes a diffusion
/// container: the legacy generic-diffusion marker
/// ([`hipfire_arch_api::ARCH_ID_DIFFUSION_LEGACY`]) or any registered per-family
/// diffusion arch (declares the `Diffusion` capability). Routing/detection uses
/// this instead of a magic constant.
pub fn is_diffusion_arch(arch_id: u32) -> bool {
    arch_id == hipfire_arch_api::ARCH_ID_DIFFUSION_LEGACY
        || u16::try_from(arch_id)
            .ok()
            .is_some_and(|id| registry().is_diffusion(ArchId(id)))
}

/// What a model artifact is for, from its header arch id alone: the serving
/// surface it belongs on. Vision is a refinement of `TextGen` callers make from
/// the arch's feature row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArtifactKind {
    TextGen,
    TextEmbed,
    /// Query + documents in, relevance scores out (`/v1/rerank`).
    Rerank,
    /// Page image in, structured document out (Granite-Docling's DocTags).
    /// Driven through chat completions, but with no image it invents a page.
    DocumentConvert,
    ImageGen,
    /// A drafter / head sidecar, not loadable on its own.
    Draft,
}

/// Drafter/role sidecar arch ids: a header carries one only when the file IS
/// the sidecar.
const ARCH_ID_DFLASH_DRAFT: u32 = 20;
const ARCH_ID_MTP_HEAD: u32 = 21;

/// [`artifact_kind`] refined from the file: embedding and reranker fine-tunes
/// share their base model's arch id (Qwen3-Embedding / Qwen3-Reranker are
/// arch 1, like Qwen3 chat). `None` for a non-HFQ file.
pub fn artifact_kind_of_file(path: &std::path::Path) -> Option<ArtifactKind> {
    let kind = artifact_kind(hipfire_model::read_hfq_arch_id(path)?);
    if kind != ArtifactKind::TextGen {
        return Some(kind);
    }
    if hipfire_model::read_hfq_front_metadata(path, 64 << 10)
        .is_some_and(|m| m.get("embedding").is_some())
    {
        return Some(ArtifactKind::TextEmbed);
    }
    // ponytail: a reranker artifact carries no marker (its config says
    // Qwen3ForCausalLM, like chat), so the model name decides. Upgrade: have the
    // quantizer write a `rerank` block next to `embedding` and test that.
    let name = path.file_name()?.to_string_lossy().to_ascii_lowercase();
    if name.split("--").next()?.contains("reranker") {
        return Some(ArtifactKind::Rerank);
    }
    Some(kind)
}

pub fn artifact_kind(arch_id: u32) -> ArtifactKind {
    if is_diffusion_arch(arch_id) {
        return ArtifactKind::ImageGen;
    }
    match arch_id {
        hipfire_arch_api::ARCH_ID_EMBEDDINGGEMMA => ArtifactKind::TextEmbed,
        hipfire_arch_api::ARCH_ID_IDEFICS3 => ArtifactKind::DocumentConvert,
        ARCH_ID_DFLASH_DRAFT | ARCH_ID_MTP_HEAD | hipfire_arch_api::ARCH_ID_DSPARK_DRAFT => {
            ArtifactKind::Draft
        }
        _ => ArtifactKind::TextGen,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A header + front JSON, enough for `artifact_kind_of_file`.
    fn hfq(dir: &std::path::Path, name: &str, arch: u32, meta: &str) -> std::path::PathBuf {
        let mut b = b"HFQM".to_vec();
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&arch.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&32u64.to_le_bytes());
        b.extend_from_slice(&(32 + meta.len() as u64).to_le_bytes());
        b.extend_from_slice(meta.as_bytes());
        let p = dir.join(name);
        std::fs::write(&p, b).unwrap();
        p
    }

    #[test]
    fn fine_tunes_sharing_a_chat_arch_are_told_apart_by_file() {
        let dir = std::env::temp_dir().join(format!("hipfire-kind-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let chat = hfq(&dir, "Qwen3-8B--oq4.hfq", 1, r#"{"architecture":{}}"#);
        let embed = hfq(
            &dir,
            "Qwen3-Embedding-0.6B--bf16.hfq",
            1,
            r#"{"embedding":{"schema":"hipfire.embedding.v1"}}"#,
        );
        let rerank = hfq(&dir, "Qwen3-Reranker-0.6B--oq8.hfq", 1, "{}");
        let doc = hfq(&dir, "Granite-Docling-258M--bf16.hfq", 27, "{}");
        assert_eq!(artifact_kind_of_file(&chat), Some(ArtifactKind::TextGen));
        assert_eq!(artifact_kind_of_file(&embed), Some(ArtifactKind::TextEmbed));
        assert_eq!(artifact_kind_of_file(&rerank), Some(ArtifactKind::Rerank));
        assert_eq!(
            artifact_kind_of_file(&doc),
            Some(ArtifactKind::DocumentConvert)
        );
        assert_eq!(artifact_kind_of_file(&dir.join("missing.hfq")), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn is_diffusion_arch_covers_legacy_and_per_family() {
        assert!(is_diffusion_arch(
            hipfire_arch_api::ARCH_ID_DIFFUSION_LEGACY
        ));
        assert!(is_diffusion_arch(hipfire_arch_api::ARCH_ID_KREA2));
        assert!(is_diffusion_arch(hipfire_arch_api::ARCH_ID_QWEN_IMAGE));
        assert!(is_diffusion_arch(hipfire_arch_api::ARCH_ID_FLUX2));
        // A text LM arch is not diffusion.
        assert!(!is_diffusion_arch(hipfire_arch_api::ARCH_ID_QWEN35_DENSE));
        assert!(!is_diffusion_arch(999));
    }

    #[test]
    fn bundle_merges_template_spec_and_serving() {
        // The template registers from TWO crates on id 0xFF — its serving crate
        // (ToyModel) and its offline `-spec` crate (Ingest). Reaching it through the
        // bundle proves (a) force-linking preserved both inventory submissions
        // across the crate boundary (the real daemon path), and (b) the registry
        // MERGED them into one arch carrying both capabilities.
        let reg = registry();
        let t = reg
            .get(ArchId(0xFF))
            .expect("template arch reachable through the bundle");
        assert_eq!(t.family, "template");
        assert!(
            t.caps.toy_model.is_some(),
            "ToyModel from the serving crate"
        );
        assert!(t.caps.ingest.is_some(), "Ingest from the -spec crate");
        assert!(t.caps.batched_prefill.is_none());
    }

    #[test]
    fn bundle_exposes_llama_spec_ingest() {
        // The lean llama `-spec` crate's Ingest quant-policy is reachable through
        // the bundle — the path the quantizer will use to consult an arch's needs.
        let llama = registry()
            .get(ArchId(0x00))
            .expect("llama spec reachable through the bundle");
        assert_eq!(llama.family, "llama");
        assert!(llama.caps.ingest.is_some(), "llama declares Ingest");
    }

    #[test]
    fn serving_factory_bundle_has_two_consumers() {
        let qwen2 = hipfire_runtime::arch::serving_factory(7)
            .expect("unique qwen2 factory")
            .expect("qwen2 factory linked");
        let gemma4 = hipfire_runtime::arch::serving_factory(24)
            .expect("unique Gemma 4 factory")
            .expect("Gemma 4 factory linked");
        assert_eq!(qwen2.family(), "qwen2");
        assert_eq!(gemma4.family(), "gemma4");
    }

    /// Qwen3.8-Flash-Next reaches the daemon by DATA lookup, not an `arch_id`
    /// branch. Registration is `inventory`-based, so the failure this guards is a
    /// missing link edge: without the `use hipfire_arch_qwen4exp as _;` above, the
    /// factory simply is not in the binary and the daemon reports the artifact as
    /// an unknown architecture.
    #[test]
    fn qwen4exp_serving_factory_is_linked() {
        let f = hipfire_runtime::arch::serving_factory(26)
            .expect("unique qwen4_exp factory")
            .expect("qwen4_exp factory linked");
        assert_eq!(f.family(), "qwen4exp");
        assert_eq!(f.arch_id(), 26);
    }

    /// Completeness gate. Two invariants that hold today and guard migration:
    ///  1. no two archs claim the same id, and every arch has a family name;
    ///  2. a migration LEDGER — the exact set of ids on the capability layer.
    ///
    /// Bullet 2 forces every migration to be an intentional one-line edit here
    /// (and catches an accidental dropped registration). Full catalog
    /// completeness — asserting every *shipped* catalog id is registered — turns
    /// on once all families have migrated; until then this ledger tracks progress.
    #[test]
    fn registry_integrity_and_migration_ledger() {
        use std::collections::BTreeSet;
        let reg = registry();

        let ids: Vec<u16> = reg.iter().map(|a| a.id.0).collect();
        let unique: BTreeSet<u16> = ids.iter().copied().collect();
        assert_eq!(
            ids.len(),
            unique.len(),
            "duplicate arch ids registered: {ids:?}"
        );
        for a in reg.iter() {
            assert!(!a.family.is_empty(), "arch {} has an empty family", a.id);
        }

        // Ids CURRENTLY migrated onto the capability layer. Add one per family as
        // it moves over; a mismatch means either a dropped registration or an
        // untracked addition. Ids: 0 llama, 1 qwen2/3, 5 qwen3.5, 6 qwen3.5-moe,
        // 8 dots-ocr, 9 deepseek4, 10 minimax, 11 lfm2, 12 gemma3, 13 gemma3-vl,
        // 14 nemotron-h, 15 mamba2, 16 zaya, 17 krea2 (diffusion),
        // 18 qwen-image (diffusion), 19 embeddinggemma, 23 flux2 (diffusion),
        // 24 gemma4, 25 cohere2-moe, 26 qwen4-exp, 27 idefics3, 0xFF template.
        let expected: BTreeSet<u16> = [
            0, 1, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 23, 24, 25, 26, 27, 0xFF,
        ]
        .into_iter()
        .collect();
        assert_eq!(
            unique, expected,
            "arch migration ledger drift — update the expected set as families \
             move onto the capability layer (added or dropped id detected)"
        );
    }
}
