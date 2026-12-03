use axum::{extract::State, response::Json};
use hipfire_model::model_display_name;
use serde_json::Value;
use std::path::Path;

use crate::model::discovery::local_llm_registry;
use crate::state::SharedState;

/// Ids only, so no registry build: that reads every model's full metadata
/// and tensor index, which made this endpoint take 5.5 s. A header check keeps
/// non-HFQ files out, as the registry's failed parse used to, and diffusion
/// checkpoints too: they are served by `/sdapi/v1/*` (listed by
/// `/sdapi/v1/sd-models`), and a chat client that picks one gets a load error.
pub async fn get_models(State(state): State<SharedState>) -> Json<Value> {
    let models = hipfire_model::list_local_models_in(&state.models_dir)
        .into_iter()
        .filter(|p| {
            hipfire_model::read_hfq_arch_id(p).is_some_and(|a| !hipfire_archs::is_diffusion_arch(a))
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
    I: IntoIterator<Item = P>,
    P: AsRef<Path>,
{
    let data: Vec<Value> = models
        .into_iter()
        .map(|path| {
            serde_json::json!({
                "id": model_display_name(path.as_ref()),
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
            PathBuf::from("/models/qwen3.5-9b-q8.hfq"),
        ];

        assert_eq!(
            bun_model_list_json(models.iter()),
            serde_json::json!({
                "data": [
                    { "id": "qwen3.5-9b-mq4" },
                    { "id": "qwen3.5-9b-q8" }
                ]
            })
        );
    }
}
