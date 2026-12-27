//! heatguard client: hipfire gives memory back under host memory pressure
//! instead of being killed for it.
//!
//! heatguard is the host's root guard daemon. It publishes a thermal level and a
//! memory level (0 ok .. 3 critical) in `/run/heatguard/state.json` and on
//! `/run/heatguard/events.sock` (heatguard CONTRACT.md, v2). The server owns the
//! policy and the daemon the state it releases, through the existing daemon ops
//! (`release_sessions`, `unload_worker`). Design and the level table:
//! docs/HEATGUARD.md.

use std::collections::HashSet;
use std::future::Future;
use std::path::Path;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Duration;

use axum::response::Response;
use hipfire_daemon_adapter::DaemonEngine;
use hipfire_scheduler::{ResidentWorkerLedgerEntry, WorkHold, WorkloadClass};
use serde_json::Value;
use tokio::io::AsyncBufReadExt;

use crate::state::SharedState;

pub const RUN_DIR: &str = "/run/heatguard";

/// Memory levels. TIGHT drops caches, LOW also unloads idle parked workers and
/// loads nothing new, CRITICAL unloads every worker not serving a request.
pub const TIGHT: u8 = 1;
pub const LOW: u8 = 2;
pub const CRITICAL: u8 = 3;

/// A snapshot older than this says nothing (contract: stale means OK).
const STALE_S: f64 = 5.0;
/// Priority bands at or above this are bulk work, deferred while the host is warm.
const BULK_PRIORITY: u8 = 128;
/// While memory is LOW or worse, look again this often for workers gone idle.
const RECHECK: Duration = Duration::from_secs(10);

/// The levels one snapshot reports.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct Levels {
    pub thermal_level: u8,
    pub memory_level: u8,
    pub memory_state: String,
    pub mem_available_mib: Option<u64>,
    pub gtt_used_mib: Option<u64>,
}

/// Host memory as measured around a release.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct Meter {
    pub mem_available_mib: Option<u64>,
    pub gtt_used_mib: Option<u64>,
}

impl Meter {
    pub fn now() -> Self {
        let gtt: Vec<u64> = hipfire_sysinfo::read_gpu_telemetry()
            .iter()
            .filter_map(|gpu| gpu.gtt_used_bytes)
            .collect();
        Self {
            mem_available_mib: hipfire_sysinfo::read_host_memory().map(|m| m.available_bytes >> 20),
            gtt_used_mib: (!gtt.is_empty()).then(|| gtt.iter().sum::<u64>() >> 20),
        }
    }
}

/// One thing hipfire gave back, and what the host had before and after.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Release {
    pub at_unix_ms: u64,
    pub memory_level: u8,
    pub action: &'static str,
    pub released: Vec<String>,
    pub before: Meter,
    pub after: Meter,
}

#[derive(Clone, Debug, Default, serde::Serialize)]
struct Status {
    enabled: bool,
    /// How the levels arrived: `socket`, `state.json`, or `none` (heatguard
    /// absent, stale or unreadable: no pressure).
    source: &'static str,
    #[serde(flatten)]
    levels: Levels,
    loads_refused: u64,
    releases: u64,
    last_release: Option<Release>,
}

/// What hipfire last heard from heatguard. The levels are atomics so request
/// paths read them without blocking on anything.
#[derive(Default)]
pub struct Heatguard {
    thermal: AtomicU8,
    memory: AtomicU8,
    /// Woken on every level change.
    changed: tokio::sync::Notify,
    status: std::sync::Mutex<Status>,
}

impl Heatguard {
    pub fn thermal(&self) -> u8 {
        self.thermal.load(Ordering::Relaxed)
    }

    pub fn memory(&self) -> u8 {
        self.memory.load(Ordering::Relaxed)
    }

    /// TIGHT or worse: hold no prefix checkpoints.
    pub fn drops_caches(&self) -> bool {
        self.memory() >= TIGHT
    }

    /// Start no deferred job (downloads, conversions, training commands) while
    /// the host is hot or short of memory.
    pub fn defers_bulk(&self) -> bool {
        self.thermal() >= 2 || self.memory() >= LOW
    }

    /// LOW or worse: why loading `model` is refused, for a 503. Logged and counted.
    pub fn load_refusal(&self, model: &str) -> Option<String> {
        let level = self.memory();
        if level < LOW {
            return None;
        }
        let mut status = self.status.lock().unwrap();
        status.loads_refused += 1;
        let why = format!(
            "memory pressure: heatguard reports host memory {} (level {level}); hipfire \
             loads no model while it lasts, so {model} is not loaded. Retry later.",
            status.levels.memory_state
        );
        tracing::warn!("heatguard: refused to load {model}: memory level {level}");
        Some(why)
    }

    /// Take a snapshot's levels; `None` (no information) means no pressure.
    fn apply(&self, levels: Option<Levels>, source: &'static str) {
        let source = if levels.is_some() { source } else { "none" };
        let levels = levels.unwrap_or_default();
        let thermal = self.thermal.swap(levels.thermal_level, Ordering::Relaxed);
        let memory = self.memory.swap(levels.memory_level, Ordering::Relaxed);
        if (thermal, memory) != (levels.thermal_level, levels.memory_level) {
            let msg = format!(
                "heatguard: memory level {memory} -> {} ({}), thermal level {thermal} -> {} (via {source})",
                levels.memory_level,
                if levels.memory_state.is_empty() { "ok" } else { &levels.memory_state },
                levels.thermal_level,
            );
            if levels.memory_level > memory || levels.thermal_level > thermal {
                tracing::warn!("{msg}");
            } else {
                tracing::info!("{msg}");
            }
            self.changed.notify_one();
        }
        let mut status = self.status.lock().unwrap();
        status.source = source;
        status.levels = levels;
    }

    /// Record a release: what went, and host memory before and after.
    pub(crate) fn record(&self, action: &'static str, released: Vec<String>, before: Meter) {
        let after = Meter::now();
        let level = self.memory();
        let mib = |m: Option<u64>| m.map_or("?".to_string(), |v| v.to_string());
        tracing::warn!(
            "heatguard: memory level {level}: {action} released {} ({}); MemAvailable {} -> {} MiB, GTT used {} -> {} MiB",
            released.len(),
            released.join(", "),
            mib(before.mem_available_mib),
            mib(after.mem_available_mib),
            mib(before.gtt_used_mib),
            mib(after.gtt_used_mib),
        );
        let mut status = self.status.lock().unwrap();
        status.releases += 1;
        status.last_release = Some(Release {
            at_unix_ms: crate::batch_runner::now_ms(),
            memory_level: level,
            action,
            released,
            before,
            after,
        });
    }

    pub fn health_json(&self) -> Value {
        serde_json::to_value(&*self.status.lock().unwrap()).unwrap_or(Value::Null)
    }
}

/// The levels in one heatguard snapshot, or `None` when it carries no
/// information: unparseable, an unknown schema version, a stopped heatguard, or
/// -- when `now` is given -- older than 5 s. Fields this does not know are ignored.
pub fn parse_snapshot(text: &str, now: Option<f64>) -> Option<Levels> {
    let v: Value = serde_json::from_str(text).ok()?;
    if !matches!(v["version"].as_u64(), Some(1 | 2)) || v["state"] == "stopped" {
        return None;
    }
    if let Some(now) = now {
        if now - v["updated"].as_f64()? > STALE_S {
            return None;
        }
    }
    let level = |x: &Value| x.as_u64().map_or(0, |n| n.min(3) as u8);
    let memory = &v["memory"];
    Some(Levels {
        thermal_level: level(&v["level"]),
        memory_level: level(&memory["level"]),
        memory_state: memory["state"].as_str().unwrap_or("ok").to_string(),
        mem_available_mib: memory["mem_available_mib"]
            .as_u64()
            .or(v["mem_available_mib"].as_u64()),
        gtt_used_mib: memory["gtt_used_mib"].as_u64(),
    })
}

/// How the listener paces itself.
#[derive(Clone, Copy, Debug)]
pub struct Timing {
    /// state.json poll interval while the socket is down.
    pub poll: Duration,
    /// Socket reconnect backoff, doubling from `retry_min` to `retry_max`.
    pub retry_min: Duration,
    pub retry_max: Duration,
    /// The socket only speaks on change; after this long silent, confirm from
    /// state.json that heatguard is alive rather than wedged.
    pub silence: Duration,
}

pub const TIMING: Timing = Timing {
    poll: Duration::from_secs(1),
    retry_min: Duration::from_secs(1),
    retry_max: Duration::from_secs(30),
    silence: Duration::from_secs(5),
};

async fn read_state(dir: &Path) -> Option<Levels> {
    let text = tokio::fs::read_to_string(dir.join("state.json"))
        .await
        .ok()?;
    parse_snapshot(&text, Some(crate::batch_runner::now_ms() as f64 / 1000.0))
}

/// Follow heatguard in `dir` forever: its events socket when it is up, else
/// state.json, reconnecting with backoff. Only `hg` is touched, so a request
/// never waits on this.
pub async fn listen(hg: &Heatguard, dir: &Path, timing: Timing) {
    let mut retry = timing.retry_min;
    loop {
        if let Ok(stream) = tokio::net::UnixStream::connect(dir.join("events.sock")).await {
            retry = timing.retry_min;
            let mut lines = tokio::io::BufReader::new(stream).lines();
            loop {
                match tokio::time::timeout(timing.silence, lines.next_line()).await {
                    // An event is the current state however old its `updated`:
                    // the socket sends on change only.
                    Ok(Ok(Some(line))) => hg.apply(parse_snapshot(&line, None), "socket"),
                    Ok(_) => break,
                    Err(_) => hg.apply(read_state(dir).await, "socket"),
                }
            }
            tracing::info!("heatguard: events socket closed; polling state.json");
        }
        let until = tokio::time::Instant::now() + retry;
        while tokio::time::Instant::now() < until {
            hg.apply(read_state(dir).await, "state.json");
            tokio::time::sleep(timing.poll).await;
        }
        retry = (retry * 2).min(timing.retry_max);
    }
}

/// Queued work the scheduler holds back at these levels: bulk bands and
/// training while warm, image generation too while hot, training while memory
/// is LOW.
pub fn work_hold(thermal: u8, memory: u8) -> WorkHold {
    let mut classes = Vec::new();
    if thermal >= 1 || memory >= LOW {
        classes.push(WorkloadClass::Training);
    }
    if thermal >= 2 {
        classes.push(WorkloadClass::ImageGeneration);
    }
    WorkHold {
        from_priority: (thermal >= 1).then_some(BULK_PRIORITY),
        classes,
    }
}

/// The resident workers memory `level` unloads, least recently used first.
/// Never a busy one: it is serving a request or holds parked or queued work.
/// LOW keeps the most recently used worker (the active one; the rest are
/// parked spares), CRITICAL keeps nothing idle.
pub fn workers_to_unload(
    level: u8,
    workers: &[ResidentWorkerLedgerEntry],
) -> Vec<ResidentWorkerLedgerEntry> {
    if level < LOW {
        return Vec::new();
    }
    let active = workers.iter().max_by_key(|w| w.last_used_seq);
    let mut idle: Vec<ResidentWorkerLedgerEntry> = workers
        .iter()
        .filter(|w| !w.busy)
        .filter(|w| level >= CRITICAL || active.is_none_or(|a| a.worker_key_id != w.worker_key_id))
        .cloned()
        .collect();
    idle.sort_by_key(|w| w.last_used_seq);
    idle
}

/// The resident workers, busy when the batch runner has a cycle, parked work
/// or queued work on them.
async fn ledger(state: &SharedState) -> Vec<ResidentWorkerLedgerEntry> {
    let mut busy: HashSet<String> = crate::routes::chat::busy_workers(state);
    for job in state.batch_inbox.lock().await.values() {
        match job {
            crate::batch_runner::ScheduledJob::Text(p) => {
                busy.insert(p.worker_key_id.clone());
            }
            crate::batch_runner::ScheduledJob::Embed(e) => busy.extend(e.req.worker_key_id.clone()),
            _ => {}
        }
    }
    crate::routes::chat::resident_workers_from_loaded_models(
        &*state.loaded_models.lock().await,
        &busy,
    )
}

/// The one daemon call the releaser makes; tests stand a fake in for it.
pub(crate) trait WorkerUnloader {
    fn unload_worker(
        &mut self,
        worker_key_id: &str,
    ) -> impl Future<Output = anyhow::Result<Value>> + Send;
}

impl WorkerUnloader for DaemonEngine {
    fn unload_worker(
        &mut self,
        worker_key_id: &str,
    ) -> impl Future<Output = anyhow::Result<Value>> + Send {
        DaemonEngine::unload_worker(self, worker_key_id.to_string())
    }
}

/// Unload what the current memory level sheds, recording each unload. Call it
/// holding the engine, so no batch starts on a worker meanwhile.
pub(crate) async fn unload_idle_workers(state: &SharedState, engine: &mut impl WorkerUnloader) {
    for worker in workers_to_unload(state.heatguard.memory(), &ledger(state).await) {
        let before = Meter::now();
        if let Err(e) = engine.unload_worker(&worker.worker_key_id).await {
            tracing::warn!("heatguard: unloading {} failed: {e}", worker.model_path);
            continue;
        }
        state
            .loaded_models
            .lock()
            .await
            .retain(|_, m| m.worker_key_id.as_deref() != Some(worker.worker_key_id.as_str()));
        state
            .heatguard
            .record("unload_worker", vec![worker.model_path], before);
    }
}

async fn shed_workers(state: SharedState) {
    if workers_to_unload(state.heatguard.memory(), &ledger(&state).await).is_empty() {
        return;
    }
    // Waits out a batch cycle; the runner parks at its quantum for a waiter, and
    // the parked work keeps its worker busy.
    let mut slot = state.lock_engine().await;
    if let Some(engine) = slot.as_mut() {
        unload_idle_workers(&state, engine).await;
    }
}

/// How long a load reservation outlives the load: memory PSI avg10 is a 10 s
/// average, and a MoE model's expert warm-up keeps faulting for ~35 s after the
/// load returns (Qwen4-35B-A3B on halo). heatguard caps a reservation at 120 s
/// from its grant, so a load plus this tail past that is unprotected for the rest.
const RESERVATION_TAIL: Duration = Duration::from_secs(60);
/// heatguard answers a reservation from memory; anything slower is a wedged
/// guard, and a load proceeds without one.
const RESERVATION_REPLY: Duration = Duration::from_secs(2);

/// A load reservation granted by heatguard (CONTRACT.md, requests.sock). While it
/// is held, heatguard reads the load's PSI burst as expected, not as a host
/// running short. Dropping it keeps the connection open for
/// [`RESERVATION_TAIL`], then closes it, which releases the reservation.
pub struct Reservation {
    stream: Option<tokio::net::UnixStream>,
    tail: Duration,
    label: String,
}

impl Drop for Reservation {
    /// The load is done and MemAvailable already counts it, so first shrink the
    /// reservation to a token size on the same connection: PSI stays muted for the
    /// tail without charging the model twice against the next load. Then hold
    /// the connection for the tail and close it.
    fn drop(&mut self) {
        if let Some(mut stream) = self.stream.take() {
            let (tail, label) = (self.tail, std::mem::take(&mut self.label));
            if let Ok(rt) = tokio::runtime::Handle::try_current() {
                rt.spawn(async move {
                    use tokio::io::AsyncWriteExt;
                    let resize = serde_json::json!({
                        "op": "reserve",
                        "bytes": 1,
                        "ttl_s": tail.as_secs() + 10,
                        "label": label,
                    });
                    let exchange = async {
                        stream.write_all(format!("{resize}\n").as_bytes()).await?;
                        let mut line = String::new();
                        tokio::io::BufReader::new(&mut stream)
                            .read_line(&mut line)
                            .await?;
                        Ok::<_, std::io::Error>(line)
                    };
                    // Refused or unanswered: the full-size entry stays until its ttl.
                    let _ = tokio::time::timeout(RESERVATION_REPLY, exchange).await;
                    tokio::time::sleep(tail).await;
                    drop(stream);
                });
            }
        }
    }
}

/// Ask heatguard in `dir` for `bytes` before loading `model`. `Ok(None)`: no
/// reservation was made and the load goes ahead as before (heatguard off,
/// absent, older than requests.sock, or not answering). `Err`: heatguard
/// refused, with a "memory pressure" reason for the 503.
pub async fn reserve_in(
    dir: &Path,
    model: &str,
    bytes: u64,
    tail: Duration,
) -> Result<Option<Reservation>, String> {
    use tokio::io::AsyncWriteExt;
    let Ok(mut stream) = tokio::net::UnixStream::connect(dir.join("requests.sock")).await else {
        return Ok(None);
    };
    let request = serde_json::json!({
        "op": "reserve",
        "bytes": bytes,
        "ttl_s": 120,
        "label": model,
    });
    let exchange = async {
        stream.write_all(format!("{request}\n").as_bytes()).await?;
        let mut line = String::new();
        tokio::io::BufReader::new(&mut stream)
            .read_line(&mut line)
            .await?;
        Ok::<_, std::io::Error>(line)
    };
    let reply = match tokio::time::timeout(RESERVATION_REPLY, exchange).await {
        Ok(Ok(line)) => line,
        _ => {
            tracing::warn!(
                "heatguard: no answer to a load reservation for {model}; loading without one"
            );
            return Ok(None);
        }
    };
    let reply: Value = serde_json::from_str(&reply).unwrap_or_default();
    if reply["ok"] == true {
        tracing::info!("heatguard: reserved {} MiB to load {model}", bytes >> 20);
        return Ok(Some(Reservation {
            stream: Some(stream),
            tail,
            label: model.to_string(),
        }));
    }
    let reason = reply["reason"].as_str().unwrap_or("no reason given");
    tracing::warn!(
        "heatguard: refused a {} MiB reservation for {model}: {reason}",
        bytes >> 20
    );
    Err(format!(
        "memory pressure: heatguard refused to reserve {} MiB to load {model} ({reason}). Retry later.",
        bytes >> 20
    ))
}

impl Heatguard {
    /// [`reserve_in`] on the host's heatguard, unless `heatguard = "off"`.
    /// Refusals are counted with the other refused loads.
    pub async fn reserve(&self, model: &str, bytes: u64) -> Result<Option<Reservation>, String> {
        if bytes == 0 || !self.status.lock().unwrap().enabled {
            return Ok(None);
        }
        let dir = Path::new(RUN_DIR);
        let mut result = reserve_in(dir, model, bytes, RESERVATION_TAIL).await;
        if result.is_err() && bytes > 1 {
            // ponytail: a size refusal is not enforced, so a load is refused only
            // when memory really is short (LOW, or under heatguard's floor), as
            // before reservations; the token reservation still mutes the PSI
            // burst. The file-size estimate is close for a warmed Qwen4-35B-A3B
            // (57 GiB file, 50.8 GiB GTT after expert warm-up; ~19 GiB just
            // after the load returns), but the planner may keep or evict
            // workers in ways the estimate can't see. Enforce sizes once they
            // come from each model's measured footprint.
            result = reserve_in(dir, model, 1, RESERVATION_TAIL).await;
        }
        if result.is_err() {
            self.status.lock().unwrap().loads_refused += 1;
        }
        result
    }
}

/// A 503 for a request whose model is not resident while memory is LOW, for the
/// streaming routes, which must refuse before they commit to a 200.
pub(crate) async fn refuse_unloaded_model(
    state: &SharedState,
    model: Option<&str>,
) -> Option<Response> {
    if state.heatguard.memory() < LOW {
        return None;
    }
    let model = match model {
        Some(model) => model.to_string(),
        None => state.config.lock().await.default_model.clone()?,
    };
    let path = crate::model::discovery::find_model(
        &model,
        &state.models_dir,
        state.models_network_dir.as_deref(),
    )?;
    if state
        .loaded_models
        .lock()
        .await
        .contains_key(path.to_string_lossy().as_ref())
    {
        return None;
    }
    let why = state.heatguard.load_refusal(&model)?;
    Some(crate::routes::responses::error_response(
        crate::routes::responses::load_error_body(&why),
    ))
}

/// Follow heatguard unless `heatguard = "off"`, and act on what it says.
pub fn spawn(state: SharedState, setting: &str) {
    if setting == "off" {
        tracing::info!("heatguard: off (config heatguard = \"off\")");
        return;
    }
    {
        let mut status = state.heatguard.status.lock().unwrap();
        status.enabled = true;
        status.source = "none";
    }
    if !Path::new(RUN_DIR).exists() {
        tracing::info!("heatguard: {RUN_DIR} absent; following it once heatguard starts");
    }
    let listener = state.clone();
    tokio::spawn(async move { listen(&listener.heatguard, Path::new(RUN_DIR), TIMING).await });
    tokio::spawn(react(state));
}

/// Apply the levels: hold work in the scheduler, and while memory is LOW or
/// worse unload idle workers (in its own task, so a long wait for the engine
/// never delays the next hold change).
async fn react(state: SharedState) {
    let mut held = (0, 0);
    let mut shedding: Option<tokio::task::JoinHandle<()>> = None;
    loop {
        let levels = (state.heatguard.thermal(), state.heatguard.memory());
        if levels != held {
            state
                .work_scheduler
                .lock()
                .await
                .set_hold(work_hold(levels.0, levels.1));
            held = levels;
        }
        if levels.1 >= LOW && shedding.as_ref().is_none_or(|h| h.is_finished()) {
            crate::routes::sdapi::release_warm_diffusion(&state, None).await;
            shedding = Some(tokio::spawn(shed_workers(state.clone())));
        }
        tokio::select! {
            _ = state.heatguard.changed.notified() => {}
            _ = tokio::time::sleep(RECHECK) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hipfire_scheduler::{ResidencyMode, ResourceUsage};

    fn worker(id: &str, last_used_seq: u64, busy: bool) -> ResidentWorkerLedgerEntry {
        ResidentWorkerLedgerEntry {
            worker_key_id: id.to_string(),
            model_path: format!("/models/{id}.hfq"),
            residency_mode: ResidencyMode::Full,
            resource_usage: ResourceUsage::zero(),
            last_used_seq,
            busy,
        }
    }

    fn ids(workers: Vec<ResidentWorkerLedgerEntry>) -> Vec<String> {
        workers.into_iter().map(|w| w.worker_key_id).collect()
    }

    fn at(thermal: u8, memory: u8) -> Heatguard {
        let hg = Heatguard::default();
        hg.apply(
            Some(Levels {
                thermal_level: thermal,
                memory_level: memory,
                ..Levels::default()
            }),
            "test",
        );
        hg
    }

    /// level -> actions, against an idle LRU worker, a serving one, and an idle
    /// most-recently-used one.
    #[test]
    fn memory_policy_table() {
        let workers = [
            worker("old", 1, false),
            worker("serving", 2, true),
            worker("recent", 3, false),
        ];
        let table: [(u8, bool, bool, &[&str]); 4] = [
            (0, false, false, &[]),
            (TIGHT, true, false, &[]),
            (LOW, true, true, &["old"]),
            (CRITICAL, true, true, &["old", "recent"]),
        ];
        for (level, drops_caches, refuses, unloads) in table {
            let hg = at(0, level);
            assert_eq!(hg.drops_caches(), drops_caches, "level {level}");
            assert_eq!(hg.load_refusal("m").is_some(), refuses, "level {level}");
            assert_eq!(hg.defers_bulk(), level >= LOW, "level {level}");
            assert_eq!(
                ids(workers_to_unload(level, &workers)),
                unloads,
                "level {level}"
            );
        }
        // The worker in use being the most recent one leaves no idle worker kept at LOW.
        let workers = [worker("old", 1, false), worker("serving", 2, true)];
        assert_eq!(ids(workers_to_unload(LOW, &workers)), ["old"]);
    }

    #[test]
    fn thermal_policy_table() {
        let bulk = Some(BULK_PRIORITY);
        let (train, image) = (WorkloadClass::Training, WorkloadClass::ImageGeneration);
        assert_eq!(work_hold(0, 0), WorkHold::default());
        assert_eq!(
            work_hold(1, 0),
            WorkHold {
                from_priority: bulk,
                classes: vec![train]
            }
        );
        assert_eq!(
            work_hold(2, 0),
            WorkHold {
                from_priority: bulk,
                classes: vec![train, image]
            }
        );
        assert_eq!(
            work_hold(0, LOW),
            WorkHold {
                from_priority: None,
                classes: vec![train]
            }
        );
        assert!(!at(1, 0).defers_bulk());
        assert!(at(2, 0).defers_bulk());
        assert!(at(0, 0).load_refusal("m").is_none());
    }

    #[test]
    fn snapshots_without_information_mean_no_pressure() {
        let snap = |updated: f64| {
            format!(
                r#"{{"version":2,"seq":7,"state":"warm","level":1,"updated":{updated},"future":[1],
                "memory":{{"level":2,"state":"low","since":1.0,"mem_available_mib":9000,"gtt_used_mib":40000}}}}"#
            )
        };
        let levels = parse_snapshot(&snap(100.0), Some(103.0)).unwrap();
        assert_eq!(
            levels,
            Levels {
                thermal_level: 1,
                memory_level: 2,
                memory_state: "low".into(),
                mem_available_mib: Some(9000),
                gtt_used_mib: Some(40000),
            }
        );
        assert_eq!(parse_snapshot(&snap(100.0), Some(106.0)), None, "stale");
        assert!(
            parse_snapshot(&snap(100.0), None).is_some(),
            "socket events are not aged"
        );
        assert_eq!(parse_snapshot("{\"version\":2,", None), None, "malformed");
        assert_eq!(parse_snapshot(r#"{"version":3,"updated":1}"#, None), None);
        assert_eq!(
            parse_snapshot(r#"{"version":2,"state":"stopped","level":2}"#, None),
            None
        );
        // v1: thermal only.
        let v1 =
            parse_snapshot(r#"{"version":1,"state":"hot","level":2,"updated":1}"#, None).unwrap();
        assert_eq!((v1.thermal_level, v1.memory_level), (2, 0));
    }

    const FAST: Timing = Timing {
        poll: Duration::from_millis(10),
        retry_min: Duration::from_millis(50),
        retry_max: Duration::from_millis(200),
        silence: Duration::from_secs(30),
    };

    fn now_s() -> f64 {
        crate::batch_runner::now_ms() as f64 / 1000.0
    }

    fn state_json(memory: u8, updated: f64) -> String {
        format!(
            r#"{{"version":2,"state":"ok","level":0,"updated":{updated},"memory":{{"level":{memory},"state":"x"}}}}"#
        )
    }

    async fn until(what: &str, f: impl Fn() -> bool) {
        for _ in 0..500 {
            if f() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("timed out waiting for: {what}");
    }

    fn source(hg: &Heatguard) -> &'static str {
        hg.status.lock().unwrap().source
    }

    #[tokio::test]
    async fn reservations_grant_refuse_and_fail_open() {
        const TAIL: Duration = Duration::from_millis(400);
        use tokio::io::AsyncWriteExt;
        let dir = tempfile::tempdir().unwrap();
        // No requests.sock: an older heatguard, load as before.
        assert!(matches!(
            reserve_in(dir.path(), "m", 1, TAIL).await,
            Ok(None)
        ));

        // A fake heatguard with room for 100 bytes across every connection; a
        // connection's new request replaces its old one. It reports closes.
        let listener = tokio::net::UnixListener::bind(dir.path().join("requests.sock")).unwrap();
        let (closed_tx, mut closed_rx) = tokio::sync::mpsc::unbounded_channel();
        let held = std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new()));
        tokio::spawn(async move {
            for conn in 0u32.. {
                let (mut s, _) = listener.accept().await.unwrap();
                let (tx, held) = (closed_tx.clone(), held.clone());
                tokio::spawn(async move {
                    let (r, mut w) = s.split();
                    let mut lines = tokio::io::BufReader::new(r).lines();
                    while let Ok(Some(line)) = lines.next_line().await {
                        let v: Value = serde_json::from_str(&line).unwrap();
                        let bytes = v["bytes"].as_u64().unwrap();
                        let reply = {
                            let mut h = held.lock().unwrap();
                            let others: u64 =
                                h.iter().filter(|(c, _)| **c != conn).map(|(_, b)| *b).sum();
                            if others + bytes <= 100 {
                                h.insert(conn, bytes);
                                r#"{"ok":true,"expires_in_s":120}"#
                            } else {
                                r#"{"ok":false,"reason":"below the floor"}"#
                            }
                        };
                        w.write_all(format!("{reply}\n").as_bytes()).await.unwrap();
                    }
                    held.lock().unwrap().remove(&conn);
                    let _ = tx.send(());
                });
            }
        });

        let err = reserve_in(dir.path(), "m", 101, TAIL).await.err().unwrap();
        assert!(
            err.starts_with("memory pressure") && err.contains("below the floor"),
            "{err}"
        );
        assert!(
            closed_rx.recv().await.is_some(),
            "refused connection closed"
        );

        // Two back-to-back 60-byte loads: while the first is loading the second
        // doesn't fit; once it is done its tail is charged a token byte, so the
        // second does.
        let first = reserve_in(dir.path(), "a", 60, TAIL)
            .await
            .unwrap()
            .expect("granted");
        assert!(reserve_in(dir.path(), "b", 60, TAIL).await.is_err());
        assert!(closed_rx.recv().await.is_some());
        drop(first);
        tokio::time::sleep(TAIL / 4).await;
        let second = reserve_in(dir.path(), "b", 60, TAIL)
            .await
            .unwrap()
            .expect("granted after the first load");
        // The first is still held through its tail, then released by closing.
        assert!(closed_rx.try_recv().is_err(), "released before the tail");
        tokio::time::timeout(Duration::from_secs(5), closed_rx.recv())
            .await
            .unwrap();
        drop(second);
    }

    #[tokio::test]
    async fn listener_polls_state_json_when_there_is_no_socket() {
        let dir = tempfile::tempdir().unwrap();
        let hg = std::sync::Arc::new(Heatguard::default());
        let (h, d) = (hg.clone(), dir.path().to_path_buf());
        let task = tokio::spawn(async move { listen(&h, &d, FAST).await });
        let file = dir.path().join("state.json");

        std::fs::write(&file, state_json(2, now_s())).unwrap();
        until("fresh LOW", || hg.memory() == LOW).await;
        assert_eq!(source(&hg), "state.json");
        std::fs::write(&file, state_json(3, now_s() - 10.0)).unwrap();
        until("stale reads as OK", || {
            hg.memory() == 0 && source(&hg) == "none"
        })
        .await;
        std::fs::write(&file, state_json(1, now_s())).unwrap();
        until("fresh TIGHT", || hg.memory() == TIGHT).await;
        std::fs::write(&file, "{ not json").unwrap();
        until("malformed reads as OK", || hg.memory() == 0).await;
        std::fs::write(&file, state_json(2, now_s())).unwrap();
        until("LOW again", || hg.memory() == LOW).await;
        std::fs::remove_file(&file).unwrap();
        until("missing reads as OK", || hg.memory() == 0).await;
        task.abort();
    }

    #[tokio::test]
    async fn listener_prefers_the_socket_and_reconnects_after_a_drop() {
        use tokio::io::AsyncWriteExt;
        let dir = tempfile::tempdir().unwrap();
        let socket = tokio::net::UnixListener::bind(dir.path().join("events.sock")).unwrap();
        let hg = std::sync::Arc::new(Heatguard::default());
        let (h, d) = (hg.clone(), dir.path().to_path_buf());
        let task = tokio::spawn(async move { listen(&h, &d, FAST).await });

        let (mut conn, _) = socket.accept().await.unwrap();
        // Events are judged by arrival, not by their (old) `updated`.
        conn.write_all(format!("{}\n", state_json(1, 1.0)).as_bytes())
            .await
            .unwrap();
        until("TIGHT from the socket", || hg.memory() == TIGHT).await;
        assert_eq!(source(&hg), "socket");
        conn.write_all(format!("{}\n", state_json(3, 1.0)).as_bytes())
            .await
            .unwrap();
        until("CRITICAL from the socket", || hg.memory() == CRITICAL).await;

        // heatguard restarts: the socket drops, state.json carries on.
        std::fs::write(dir.path().join("state.json"), state_json(2, now_s())).unwrap();
        drop(conn);
        until("LOW from state.json", || {
            hg.memory() == LOW && source(&hg) == "state.json"
        })
        .await;

        let (mut conn, _) = socket.accept().await.unwrap();
        conn.write_all(format!("{}\n", state_json(0, 1.0)).as_bytes())
            .await
            .unwrap();
        until("OK from the new socket", || {
            hg.memory() == 0 && source(&hg) == "socket"
        })
        .await;
        task.abort();
    }

    /// A socket that stays open but silent while state.json goes stale is a
    /// wedged heatguard: no information, so no pressure.
    #[tokio::test]
    async fn a_silent_socket_is_checked_against_state_json() {
        use tokio::io::AsyncWriteExt;
        let dir = tempfile::tempdir().unwrap();
        let socket = tokio::net::UnixListener::bind(dir.path().join("events.sock")).unwrap();
        let hg = std::sync::Arc::new(Heatguard::default());
        let (h, d) = (hg.clone(), dir.path().to_path_buf());
        let timing = Timing {
            silence: Duration::from_millis(300),
            ..FAST
        };
        let task = tokio::spawn(async move { listen(&h, &d, timing).await });
        let (mut conn, _) = socket.accept().await.unwrap();
        conn.write_all(format!("{}\n", state_json(3, 1.0)).as_bytes())
            .await
            .unwrap();
        until("CRITICAL", || hg.memory() == CRITICAL).await;
        until("silence without a fresh state.json reads as OK", || {
            hg.memory() == 0
        })
        .await;
        task.abort();
        drop(conn);
    }

    /// Records what the releaser asked the daemon to unload.
    #[derive(Default)]
    struct FakeDaemon {
        unloaded: Vec<String>,
    }

    impl WorkerUnloader for FakeDaemon {
        fn unload_worker(
            &mut self,
            worker_key_id: &str,
        ) -> impl Future<Output = anyhow::Result<Value>> + Send {
            self.unloaded.push(worker_key_id.to_string());
            async { Ok(Value::Null) }
        }
    }

    async fn loaded(state: &SharedState, path: &str, worker: &str, last_used: u64) {
        state.loaded_models.lock().await.insert(
            path.to_string(),
            crate::state::LoadedModelState {
                worker_key_id: Some(worker.to_string()),
                cache_capable: true,
                max_seq: 4096,
                arch: None,
                batch_prefill_capable: None,
                thinks: None,
                has_draft_model: false,
                last_used,
            },
        );
    }

    /// At CRITICAL every idle worker goes, and none with work on it: a decode
    /// cycle, a parked batch, or a request queued for it.
    #[tokio::test]
    async fn never_unloads_a_worker_serving_an_in_flight_request() {
        let state = crate::state::AppState::new(hipfire_config::HipfireConfig::default());
        for (worker, last_used) in [("decoding", 1), ("parked", 2), ("queued", 3), ("idle", 4)] {
            loaded(&state, &format!("/models/{worker}.hfq"), worker, last_used).await;
        }
        {
            let mut gauges = state.worker_gauges.lock().unwrap();
            gauges.entry("decoding".into()).or_default().active = 2;
            gauges.entry("parked".into()).or_default().parked = 1;
        }
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let spec = crate::batch_runner::SessionSpec {
            id: "req".into(),
            prompt: "hi".into(),
            messages_history: None,
            system_prompt: None,
            state_kinds: vec![],
            assistant_prefix: String::new(),
            policy: crate::batch_runner::GenerationPolicy {
                max_tokens: 1,
                max_think_tokens: 0,
                ignore_eos: false,
                sampling: None,
            },
            solo: false,
            tools: None,
            stop: Default::default(),
        };
        state.batch_inbox.lock().await.insert(
            "req".into(),
            crate::batch_runner::ScheduledJob::Text(crate::batch_runner::PendingRequest {
                spec,
                worker_key_id: "queued".into(),
                tx,
                resume_position: None,
            }),
        );
        state.heatguard.apply(
            Some(Levels {
                memory_level: CRITICAL,
                ..Levels::default()
            }),
            "test",
        );

        let mut daemon = FakeDaemon::default();
        unload_idle_workers(&state, &mut daemon).await;
        assert_eq!(daemon.unloaded, ["idle"]);
        let mut left: Vec<String> = state.loaded_models.lock().await.keys().cloned().collect();
        left.sort();
        assert_eq!(
            left,
            [
                "/models/decoding.hfq",
                "/models/parked.hfq",
                "/models/queued.hfq"
            ]
        );
        let health = state.heatguard.health_json();
        assert_eq!(health["releases"], 1);
        assert_eq!(health["last_release"]["action"], "unload_worker");
        assert_eq!(health["last_release"]["released"][0], "/models/idle.hfq");
        assert!(health["last_release"]["before"].is_object());
    }

    #[tokio::test]
    async fn refuses_new_loads_at_low() {
        let models = tempfile::tempdir().unwrap();
        for name in ["Resident--mq4.hfq", "Other--mq4.hfq"] {
            std::fs::write(models.path().join(name), b"hfq").unwrap();
        }
        let mut config = hipfire_config::HipfireConfig::default();
        config.models_dir = Some(models.path().to_string_lossy().into_owned());
        let state = crate::state::AppState::new(config);
        let resident = models.path().join("Resident--mq4.hfq");
        loaded(&state, &resident.to_string_lossy(), "resident", 1).await;

        assert!(
            refuse_unloaded_model(&state, Some("Other--mq4.hfq"))
                .await
                .is_none(),
            "level 0"
        );
        state.heatguard.apply(
            Some(Levels {
                memory_level: LOW,
                ..Levels::default()
            }),
            "test",
        );
        let refused = refuse_unloaded_model(&state, Some("Other--mq4.hfq"))
            .await
            .unwrap();
        assert_eq!(
            refused.status(),
            axum::http::StatusCode::SERVICE_UNAVAILABLE
        );
        assert!(refused
            .headers()
            .contains_key(axum::http::header::RETRY_AFTER));
        let body = axum::body::to_bytes(refused.into_body(), 1 << 16)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["code"], "memory_pressure");
        assert!(body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Other--mq4.hfq"));
        // A resident model is served: nothing to load.
        assert!(refuse_unloaded_model(&state, Some("Resident--mq4.hfq"))
            .await
            .is_none());
        // The load path itself refuses too, before touching the daemon.
        let err = crate::routes::chat::ensure_model_loaded(&state, "Other--mq4.hfq", 0)
            .await
            .err()
            .unwrap();
        assert!(err.starts_with("memory pressure"), "{err}");
        assert_eq!(state.heatguard.health_json()["loads_refused"], 2);
    }
}
