// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! `/v1/videos`, after OpenAI's: create a job, poll it, fetch the MP4.
//!
//! Finished videos are kept in memory, the last few of them.

use axum::{
    extract::{Path, State},
    http::{header, StatusCode},
    response::{IntoResponse, Json, Response},
};
use hipfire_diffusion::{DiffusionError, LtxRuntime, VideoRequest};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use super::sdapi::{
    decode_sd_init_images, diffusion_error_response, discover_diffusion_hfq_models, run_on_gpu,
};
use crate::state::SharedState;

const KEPT: usize = 16;
/// Pixels times frames. Twice the largest clip that fits next to a chat model; past
/// it a request only ties up the GPU before it fails.
const MAX_VOLUME: usize = 2 * 1280 * 704 * 121;

#[derive(Debug, Deserialize)]
pub struct CreateVideo {
    pub prompt: String,
    #[serde(default)]
    pub model: Option<String>,
    /// `WIDTHxHEIGHT`, rounded to multiples of 32.
    #[serde(default)]
    pub size: Option<String>,
    /// A number, or OpenAI's string.
    #[serde(default)]
    pub seconds: Option<Value>,
    #[serde(default)]
    pub fps: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    /// The first frame, in base64 or as a data URL.
    #[serde(default, alias = "input_reference")]
    pub image: Option<String>,
}

impl CreateVideo {
    fn to_request(&self) -> Result<VideoRequest, String> {
        if self.prompt.trim().is_empty() {
            return Err("a video needs a prompt".into());
        }
        let size = self.size.as_deref().unwrap_or("768x512");
        let (width, height) = size
            .split_once('x')
            .and_then(|(w, h)| Some((w.trim().parse().ok()?, h.trim().parse().ok()?)))
            .ok_or_else(|| format!("size must be WIDTHxHEIGHT, got {size:?}"))?;
        let seconds = match &self.seconds {
            None => 5.0,
            Some(value) => value
                .as_f64()
                .or_else(|| value.as_str()?.trim().parse().ok())
                .filter(|s| s.is_finite() && *s > 0.0)
                .ok_or_else(|| format!("seconds must be a positive number, got {value}"))?,
        };
        let fps = self.fps.unwrap_or(24.0);
        if !(1.0..=60.0).contains(&fps) {
            return Err(format!("fps must be between 1 and 60, got {fps}"));
        }
        let round = |side: usize| (side.saturating_add(16) / 32 * 32).max(64);
        let (width, height) = (round(width), round(height));
        let frames = (seconds * f64::from(fps) / 8.0).round().clamp(1.0, 1e6) as usize * 8 + 1;
        let volume = width.saturating_mul(height).saturating_mul(frames);
        if volume > MAX_VOLUME {
            return Err(format!(
                "{width}x{height} for {frames} frames is too large; ask for less of either"
            ));
        }
        let image = self.image.clone().filter(|image| !image.is_empty());
        let image = image
            .map(|image| decode_sd_init_images(&[image]))
            .transpose()
            .map_err(|error| error.to_string())?;
        Ok(VideoRequest {
            image,
            prompt: self.prompt.clone(),
            width,
            height,
            frames,
            fps,
            seed: self
                .seed
                .unwrap_or_else(|| (uuid::Uuid::new_v4().as_u128() >> 96) as i64),
        })
    }
}

#[derive(Debug)]
enum Outcome {
    Running(f32),
    Done(axum::body::Bytes),
    Failed(String),
}

#[derive(Debug)]
struct Job {
    id: String,
    model: String,
    created_at: u64,
    request: VideoRequest,
    outcome: Outcome,
}

impl Job {
    fn json(&self) -> Value {
        let (status, progress, error) = match &self.outcome {
            Outcome::Running(0.0) => ("queued", 0.0, None),
            Outcome::Running(done) => ("in_progress", *done, None),
            Outcome::Done(_) => ("completed", 1.0, None),
            Outcome::Failed(message) => ("failed", 0.0, Some(message)),
        };
        let r = &self.request;
        json!({
            "id": self.id,
            "object": "video",
            "model": self.model,
            "status": status,
            "progress": (progress * 100.0) as u32,
            "created_at": self.created_at,
            "size": format!("{}x{}", r.width, r.height),
            "seconds": format!("{:.1}", r.frames as f32 / r.fps),
            "fps": r.fps,
            "seed": r.seed,
            "prompt": r.prompt,
            "error": error.map(|message| json!({ "code": "video_failed", "message": message })),
        })
    }
}

static JOBS: Mutex<VecDeque<Job>> = Mutex::new(VecDeque::new());

fn jobs() -> MutexGuard<'static, VecDeque<Job>> {
    JOBS.lock().unwrap_or_else(|e| e.into_inner())
}

fn set_outcome(id: &str, outcome: Outcome) {
    if let Some(job) = jobs().iter_mut().find(|job| job.id == id) {
        job.outcome = outcome;
    }
}

/// Make room for one more job. `false` when all that are kept still run.
fn make_room(jobs: &mut VecDeque<Job>) -> bool {
    if jobs.len() < KEPT {
        return true;
    }
    let finished = jobs
        .iter()
        .position(|job| !matches!(job.outcome, Outcome::Running(_)));
    finished.map(|at| jobs.remove(at)).is_some()
}

fn error(status: StatusCode, message: impl Into<String>) -> Response {
    let body = json!({ "error": { "message": message.into(), "type": "invalid_request_error" } });
    (status, Json(body)).into_response()
}

/// The named video model, or else the newest (last by name: LTX-2.5 over 2.3).
fn find_model(models_dir: &std::path::Path, wanted: Option<&str>) -> Option<(String, PathBuf)> {
    discover_diffusion_hfq_models(models_dir)
        .into_iter()
        .rev()
        .map(|inspection| inspection.summary)
        .filter(|summary| summary.pipeline_class == LtxRuntime::PIPELINE_CLASS)
        .find(|summary| {
            let stem = summary.path.file_stem().and_then(|stem| stem.to_str());
            wanted.is_none_or(|wanted| wanted == summary.model_name || Some(wanted) == stem)
        })
        .map(|summary| (summary.model_name, summary.path))
}

pub async fn create_video(
    State(state): State<SharedState>,
    Json(body): Json<CreateVideo>,
) -> Response {
    let request = match body.to_request() {
        Ok(request) => request,
        Err(message) => return error(StatusCode::BAD_REQUEST, message),
    };
    let wanted = body.model.as_deref().filter(|model| !model.is_empty());
    let Some((model, path)) = find_model(&state.models_dir, wanted) else {
        return error(StatusCode::NOT_FOUND, "no such video model");
    };
    let options = match state.diffusion_runtime_default() {
        options if options.rocm_device_id.is_some() => options,
        _ => {
            return diffusion_error_response(DiffusionError::BackendUnavailable(
                "video needs a GPU".into(),
            ))
        }
    };
    let job = Job {
        id: format!("video_{}", uuid::Uuid::new_v4().simple()),
        model: model.clone(),
        created_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
        request: request.clone(),
        outcome: Outcome::Running(0.0),
    };
    let (id, reply) = (job.id.clone(), job.json());
    {
        let mut jobs = jobs();
        if !make_room(&mut jobs) {
            return error(StatusCode::TOO_MANY_REQUESTS, "too many videos are waiting");
        }
        jobs.push_back(job);
    }
    tokio::spawn(async move {
        let running = id.clone();
        let result = run_on_gpu(&state, &model, move |gpu| {
            let runtime = LtxRuntime::load(&path)?;
            let video = runtime.generate(&request, options, &mut |done| {
                set_outcome(&running, Outcome::Running(done.max(0.001)));
                gpu.yield_if_wanted()
            })?;
            hipfire_media::encode_mp4(
                &video.rgb,
                video.width,
                video.height,
                video.fps,
                &video.sound,
                hipfire_diffusion::AUDIO_RATE,
            )
            .map_err(DiffusionError::Io)
        })
        .await;
        set_outcome(
            &id,
            match result {
                Ok(mp4) => Outcome::Done(mp4.into()),
                Err(error) => {
                    tracing::warn!("video {id} failed: {error}");
                    Outcome::Failed(error.to_string())
                }
            },
        );
    });
    Json(reply).into_response()
}

pub async fn get_video(Path(id): Path<String>) -> Response {
    match jobs().iter().find(|job| job.id == id) {
        Some(job) => Json(job.json()).into_response(),
        None => error(StatusCode::NOT_FOUND, "no such video"),
    }
}

pub async fn get_video_content(Path(id): Path<String>) -> Response {
    match jobs()
        .iter()
        .find(|job| job.id == id)
        .map(|job| &job.outcome)
    {
        Some(Outcome::Done(mp4)) => {
            ([(header::CONTENT_TYPE, "video/mp4")], mp4.clone()).into_response()
        }
        Some(Outcome::Running(_)) => error(StatusCode::CONFLICT, "the video is not finished"),
        Some(Outcome::Failed(message)) => error(StatusCode::CONFLICT, message.clone()),
        None => error(StatusCode::NOT_FOUND, "no such video"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(body: Value) -> Result<VideoRequest, String> {
        serde_json::from_value::<CreateVideo>(body)
            .unwrap()
            .to_request()
    }

    #[test]
    fn requests_round_to_what_the_model_can_make() {
        let r = parse(json!({ "prompt": "a", "size": "1280x720", "seconds": "4" })).unwrap();
        assert_eq!((r.width, r.height, r.frames), (1280, 736, 97));
        let r = parse(json!({ "prompt": "a", "seconds": 5 })).unwrap();
        assert_eq!((r.width, r.height, r.frames), (768, 512, 121));
        for bad in [
            json!({ "prompt": " " }),
            json!({ "prompt": "a", "size": "big" }),
            json!({ "prompt": "a", "seconds": -1 }),
            json!({ "prompt": "a", "seconds": 1e300 }),
            json!({ "prompt": "a", "size": "99999999999999x99999999999999" }),
            json!({ "prompt": "a", "fps": 0 }),
        ] {
            assert!(parse(bad.clone()).is_err(), "{bad}");
        }
    }

    #[test]
    fn only_finished_videos_make_room() {
        let job = |outcome| Job {
            id: String::new(),
            model: String::new(),
            created_at: 0,
            request: parse(json!({ "prompt": "a" })).unwrap(),
            outcome,
        };
        let mut jobs: VecDeque<Job> = (0..KEPT).map(|_| job(Outcome::Running(0.5))).collect();
        assert!(!make_room(&mut jobs));
        jobs[3].outcome = Outcome::Failed("x".into());
        assert!(make_room(&mut jobs));
        assert_eq!(jobs.len(), KEPT - 1);
        assert!(jobs
            .iter()
            .all(|j| matches!(j.outcome, Outcome::Running(_))));
    }
}
