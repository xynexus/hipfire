use axum::{extract::State, response::Json};
use hipfire_model::model_display_name;
use serde_json::Value;
use std::path::Path;

use crate::model::discovery::local_llm_registry;
use crate::state::SharedState;

/// Ids and capabilities only, so no registry build: that reads every model's
/// full metadata and tensor index, which made this endpoint take 5.5 s. The
/// header's arch id decides both. Non-HFQ files, drafter sidecars and
/// diffusion checkpoints (served by `/sdapi/v1/*`, listed by
/// `/sdapi/v1/sd-models`) are left out; the rest carry `capabilities`
/// (`chat`, `embeddings`, `rerank`, or `document`: page image in, DocTags out) so a chat
/// client can skip what it cannot drive.
pub async fn get_models(State(state): State<SharedState>) -> Json<Value> {
    use hipfire_archs::ArtifactKind;
    let models = hipfire_model::list_local_models_in(&state.models_dir)
        .into_iter()
        .filter_map(|p| {
            let cap = match hipfire_archs::artifact_kind_of_file(&p)? {
                ArtifactKind::TextGen => "chat",
                ArtifactKind::TextEmbed => "embeddings",
                ArtifactKind::Rerank => "rerank",
                ArtifactKind::DocumentConvert => "document",
                ArtifactKind::ImageGen | ArtifactKind::Draft => return None,
            };
            Some((p, cap))
        });
    Json(bun_model_list_json(models))
}

pub async fn get_model_registry(State(state): State<SharedState>) -> Json<Value> {
    Json(
        serde_json::to_value(local_llm_registry(&state.models_dir)).unwrap_or_else(|err| {
            serde_json::json!({
                "error": {
                    "message": format!("failed to serialize model registry: {err}"),
                    "type": "internal_error"
                }
            })
        }),
    )
}

fn bun_model_list_json<I, P>(models: I) -> Value
where
    I: IntoIterator<Item = (P, &'static str)>,
    P: AsRef<Path>,
{
    let data: Vec<Value> = models
        .into_iter()
        .map(|(path, cap)| {
            serde_json::json!({
                "id": model_display_name(path.as_ref()),
                "capabilities": [cap],
            })
        })
        .collect();

    serde_json::json!({ "data": data })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn model_list_matches_bun_shape() {
        let models = [
            PathBuf::from("/models/qwen3.5-9b-mq4.hfq"),
            PathBuf::from("/models/EmbeddingGemma-300M.bf16.hfq"),
        ];

        assert_eq!(
            bun_model_list_json(models.iter().zip(["chat", "embeddings"])),
            serde_json::json!({
                "data": [
                    { "id": "qwen3.5-9b-mq4", "capabilities": ["chat"] },
                    { "id": "EmbeddingGemma-300M.bf16", "capabilities": ["embeddings"] }
                ]
            })
        );
    }
}
