use std::path::{Path, PathBuf};

use hipfire_config::hipfire_dir;
use hipfire_model::{
    build_llm_registry_in, find_model_in_roots, list_local_models_in, LlmModelRegistry,
};

/// Resolve a model identifier to an absolute file path for **network callers**.
///
/// Unlike the local CLI resolver, this is confined to a fixed set of read-only
/// roots — the configured local `models_dir` plus the admin-configured
/// `network_dir` (e.g. an NFS share) when set. It never honors an arbitrary absolute path or a
/// `..`-escaping identifier from the request, and canonicalizes every result to
/// confirm it stays inside a root. Within each root it resolves, in order:
/// exact name, `<arg>.hfq`, normalized variants, then a quant-ranked fuzzy
/// scan; admin `~/.hipfire/models.json` aliases are honored only when their
/// target also stays inside a root.
pub fn find_model(arg: &str, models_dir: &Path, network_dir: Option<&Path>) -> Option<PathBuf> {
    let mut roots = vec![models_dir.to_path_buf()];
    if let Some(dir) = network_dir {
        roots.push(dir.to_path_buf());
    }
    let aliases = hipfire_dir().join("models.json");
    find_model_in_roots(arg, &roots, Some(&aliases))
}

/// The request's model (or the configured default) under the name its
/// `model_overrides` are keyed by. A request may name a model by alias or a
/// fuzzy match (`qwen3.8-flash-next`) while the overrides are keyed by the
/// artifact (`Qwen3.8-Flash-Next-180B--oq4.5`); matched by the literal
/// string alone, such a request silently ran with none of them, MTP and KV
/// settings included. A name that carries overrides of its own wins.
pub async fn request_model(
    state: &crate::state::SharedState,
    requested: Option<&String>,
) -> Option<String> {
    let cfg = state.config.lock().await;
    let arg = requested.cloned().or(cfg.default_model.clone())?;
    let has = |k: &str| cfg.model_overrides.contains_key(k);
    if has(&arg) {
        return Some(arg);
    }
    let path = find_model(&arg, &state.models_dir, state.models_network_dir.as_deref());
    Some(override_key(arg, path.as_deref(), has))
}

fn override_key(arg: String, path: Option<&Path>, has: impl Fn(&str) -> bool) -> String {
    if has(&arg) {
        return arg;
    }
    path.and_then(|p| p.file_stem())
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| has(s))
        .unwrap_or(arg)
}

/// List all non-sidecar .hfq files in the models directory.
pub fn list_local_models(models_dir: &Path) -> Vec<PathBuf> {
    list_local_models_in(models_dir)
}

pub fn local_llm_registry(models_dir: &Path) -> LlmModelRegistry {
    let hipfire = hipfire_dir();
    build_llm_registry_in(
        models_dir,
        &hipfire.join("triattn"),
        &hipfire.join("drafts"),
        &hipfire.join("templates"),
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn override_key_follows_the_resolved_artifact() {
        let has = |k: &str| k == "Model-9B--oq4" || k == "own";
        let p = std::path::Path::new("/m/Model-9B--oq4.hfq");
        let key = |a: &str, p| super::override_key(a.into(), p, has);
        assert_eq!(key("model-9b", Some(p)), "Model-9B--oq4");
        assert_eq!(key("own", Some(p)), "own");
        assert_eq!(
            key("other", Some(std::path::Path::new("/m/X--oq4.hfq"))),
            "other"
        );
        assert_eq!(key("missing", None), "missing");
    }
}
