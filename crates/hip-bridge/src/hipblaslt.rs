// SPDX-License-Identifier: Apache-2.0
// hipfire — see LICENSE and NOTICE in the project root.

//! Minimal FFI wrapper around libhipblaslt.so: one plain matmul entry point.
//!
//! Why: on gfx1151 hipBLASLt's tuned bf16 Tensile kernels run the Qwen3.8-27B
//! prefill shapes at 26-40 TFLOP/s, ~4x hipfire's own bf16 WMMA GEMMs and ~10x
//! rocBLAS (docs/experiments/2026-12-01-halogen-vs-hipfire.md). Loaded lazily
//! via `libloading`; absence is a recoverable error and callers fall back.
//!
//! Descriptors and the heuristic-chosen algorithm are cached per problem key,
//! so steady-state calls are one `hipblasLtMatmul`.

use libloading::{Library, Symbol};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;

pub const HIPBLAS_STATUS_SUCCESS: u32 = 0;
const HIPBLAS_OP_N: i32 = 111;
const HIPBLAS_OP_T: i32 = 112;
const HIPBLAS_COMPUTE_32F: u32 = 2;
const HIPBLASLT_MATMUL_DESC_TRANSA: u32 = 0;
const HIPBLASLT_MATMUL_DESC_TRANSB: u32 = 1;
const HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: u32 = 1;
/// Heuristic candidates kept per problem for [`HipblasLt::tune`].
const MAX_CANDIDATES: usize = 16;

/// `hipDataType` subset.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HipDataType {
    F32 = 0,
    F16 = 2,
    Bf16 = 14,
}

#[derive(Debug)]
pub struct HipblasLtError {
    pub status: u32,
    pub context: String,
}
impl std::fmt::Display for HipblasLtError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "hipBLASLt error {} in {}", self.status, self.context)
    }
}
impl std::error::Error for HipblasLtError {}
pub type HipblasLtResult<T> = Result<T, HipblasLtError>;

type Handle = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
struct Algo {
    data: [u8; 16],
    max_workspace_bytes: usize,
}
impl Algo {
    /// The library's solution index (the first word of the opaque data).
    fn solution(&self) -> i32 {
        i32::from_le_bytes([self.data[0], self.data[1], self.data[2], self.data[3]])
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
struct HeuristicResult {
    algo: Algo,
    workspace_size: usize,
    state: u32,
    waves_count: f32,
    reserved: [i32; 4],
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    trans_a: bool,
    trans_b: bool,
    m: u64,
    n: u64,
    k: u64,
    lda: i64,
    ldb: i64,
    ldd: i64,
    ab: HipDataType,
    d: HipDataType,
    accumulate: bool,
}

struct Plan {
    desc: Handle,
    a: Handle,
    b: Handle,
    d: Handle,
    /// Heuristic candidates, best-first; `pick` is what `matmul` runs.
    algos: Vec<Algo>,
    pick: usize,
}
unsafe impl Send for Plan {}

pub struct HipblasLt {
    _lib: Library,
    handle: Handle,
    plans: Mutex<HashMap<Key, Plan>>,
    /// (m, k, row bucket, operand type, output type) -> the solution
    /// [`Self::tune_class`] measured fastest; new plans of the class start on it.
    tuned: Mutex<HashMap<(u64, u64, u64, HipDataType, HipDataType), i32>>,
    f_desc_create: unsafe extern "C" fn(*mut Handle, u32, u32) -> u32,
    f_desc_set: unsafe extern "C" fn(Handle, u32, *const c_void, usize) -> u32,
    f_layout_create: unsafe extern "C" fn(*mut Handle, u32, u64, u64, i64) -> u32,
    f_pref_create: unsafe extern "C" fn(*mut Handle) -> u32,
    f_pref_set: unsafe extern "C" fn(Handle, u32, *const c_void, usize) -> u32,
    f_pref_destroy: unsafe extern "C" fn(Handle) -> u32,
    f_destroy: unsafe extern "C" fn(Handle) -> u32,
    #[allow(clippy::type_complexity)]
    f_heuristic: unsafe extern "C" fn(
        Handle,
        Handle,
        Handle,
        Handle,
        Handle,
        Handle,
        Handle,
        i32,
        *mut HeuristicResult,
        *mut i32,
    ) -> u32,
    #[allow(clippy::type_complexity)]
    f_matmul: unsafe extern "C" fn(
        Handle,
        Handle,
        *const c_void,
        *const c_void,
        Handle,
        *const c_void,
        Handle,
        *const c_void,
        *const c_void,
        Handle,
        *mut c_void,
        Handle,
        *const Algo,
        *mut c_void,
        usize,
        *mut c_void,
    ) -> u32,
}
// The handle is only used from the thread that owns the `Gpu`; plans are
// behind a Mutex. hipBLASLt handles are documented thread-safe for matmul.
unsafe impl Send for HipblasLt {}
unsafe impl Sync for HipblasLt {}

fn get_sym<T: Copy>(lib: &Library, name: &str) -> HipblasLtResult<T> {
    let s: Symbol<'_, T> =
        unsafe { lib.get(name.as_bytes()) }.map_err(|e| err(0, format!("symbol {name}: {e}")))?;
    Ok(*s)
}

fn err(status: u32, context: impl Into<String>) -> HipblasLtError {
    HipblasLtError {
        status,
        context: context.into(),
    }
}

macro_rules! ck {
    ($e:expr, $ctx:expr) => {{
        let s = $e;
        if s != HIPBLAS_STATUS_SUCCESS {
            return Err(err(s, $ctx));
        }
    }};
}

impl Drop for HipblasLt {
    fn drop(&mut self) {
        unsafe { (self.f_destroy)(self.handle) };
    }
}

impl HipblasLt {
    pub fn load() -> HipblasLtResult<Self> {
        let lib = [
            "libhipblaslt.so.1",
            "libhipblaslt.so",
            "/opt/rocm/lib/libhipblaslt.so.1",
        ]
        .iter()
        .find_map(|n| unsafe { Library::new(n).ok() })
        .ok_or_else(|| err(0, "dlopen libhipblaslt.so.1 failed"))?;
        macro_rules! sym {
            ($name:expr) => {
                get_sym(&lib, $name)?
            };
        }
        let f_create: unsafe extern "C" fn(*mut Handle) -> u32 = sym!("hipblasLtCreate");
        let mut handle: Handle = std::ptr::null_mut();
        ck!(unsafe { f_create(&mut handle) }, "hipblasLtCreate");
        Ok(Self {
            f_desc_create: sym!("hipblasLtMatmulDescCreate"),
            f_desc_set: sym!("hipblasLtMatmulDescSetAttribute"),
            f_layout_create: sym!("hipblasLtMatrixLayoutCreate"),
            f_pref_create: sym!("hipblasLtMatmulPreferenceCreate"),
            f_pref_set: sym!("hipblasLtMatmulPreferenceSetAttribute"),
            f_pref_destroy: sym!("hipblasLtMatmulPreferenceDestroy"),
            f_destroy: sym!("hipblasLtDestroy"),
            f_heuristic: sym!("hipblasLtMatmulAlgoGetHeuristic"),
            f_matmul: sym!("hipblasLtMatmul"),
            handle,
            plans: Mutex::new(HashMap::new()),
            tuned: Mutex::new(HashMap::new()),
            _lib: lib,
        })
    }

    /// Column-major `D[m×n] = op(A)[m×k] · op(B)[k×n] (+ D if accumulate)`,
    /// f32 compute. `ld*` are leading dimensions of the stored matrices.
    /// No workspace: kernels that need one are skipped by the heuristic.
    ///
    /// For hipfire's row-major `Y[N,M] = X[N,K] · W[M,K]^T`: `trans_a=true`,
    /// `trans_b=false`, `m=M, n=N, k=K, lda=ldb=K, ldd=M`, A=W, B=X, D=Y.
    ///
    /// # Safety
    /// Pointers must be valid device buffers of the implied sizes; `stream` a
    /// valid `hipStream_t` (or null).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matmul(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        a: *const c_void,
        lda: usize,
        b: *const c_void,
        ldb: usize,
        ab_type: HipDataType,
        d: *mut c_void,
        ldd: usize,
        d_type: HipDataType,
        accumulate: bool,
        stream: *mut c_void,
    ) -> HipblasLtResult<()> {
        let key = Key {
            trans_a,
            trans_b,
            m: m as u64,
            n: n as u64,
            k: k as u64,
            lda: lda as i64,
            ldb: ldb as i64,
            ldd: ldd as i64,
            ab: ab_type,
            d: d_type,
            accumulate,
        };
        let mut plans = self.plans.lock().unwrap();
        if !plans.contains_key(&key) {
            let plan = self.make_plan(&key)?;
            plans.insert(key, plan);
        }
        let p = &plans[&key];
        let algo = &p.algos[p.pick];
        let alpha = 1.0f32;
        let beta = if accumulate { 1.0f32 } else { 0.0 };
        ck!(
            (self.f_matmul)(
                self.handle,
                p.desc,
                &alpha as *const f32 as *const c_void,
                a,
                p.a,
                b,
                p.b,
                &beta as *const f32 as *const c_void,
                d,
                p.d,
                d,
                p.d,
                algo,
                std::ptr::null_mut(),
                0,
                stream,
            ),
            format!("hipblasLtMatmul m={m} n={n} k={k}")
        );
        Ok(())
    }

    /// Whether the heuristic has any algorithm for this problem (packed leading
    /// dimensions). Caches the plan, so a later `matmul` on it is free to start.
    #[allow(clippy::too_many_arguments)]
    pub fn has_algo(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        ab_type: HipDataType,
        d_type: HipDataType,
    ) -> bool {
        let key = Key {
            trans_a,
            trans_b,
            m: m as u64,
            n: n as u64,
            k: k as u64,
            lda: if trans_a { k } else { m } as i64,
            ldb: if trans_b { n } else { k } as i64,
            ldd: m as i64,
            ab: ab_type,
            d: d_type,
            accumulate: false,
        };
        let mut plans = self.plans.lock().unwrap();
        if plans.contains_key(&key) {
            return true;
        }
        match self.make_plan(&key) {
            Ok(plan) => {
                plans.insert(key, plan);
                true
            }
            Err(_) => false,
        }
    }

    /// Time every heuristic candidate for this problem (`reps` runs each,
    /// `sync` must block until the stream is idle) and keep the fastest for
    /// later `matmul` calls. Returns (candidate, median ms) per candidate.
    ///
    /// # Safety
    /// As [`Self::matmul`]; the call writes `d` repeatedly.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn tune(
        &self,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        a: *const c_void,
        lda: usize,
        b: *const c_void,
        ldb: usize,
        ab_type: HipDataType,
        d: *mut c_void,
        ldd: usize,
        d_type: HipDataType,
        accumulate: bool,
        stream: *mut c_void,
        reps: usize,
        mut sync: impl FnMut(),
    ) -> HipblasLtResult<Vec<(usize, f64)>> {
        let key = Key {
            trans_a,
            trans_b,
            m: m as u64,
            n: n as u64,
            k: k as u64,
            lda: lda as i64,
            ldb: ldb as i64,
            ldd: ldd as i64,
            ab: ab_type,
            d: d_type,
            accumulate,
        };
        // Plan creation goes through matmul (one warm run with the default).
        self.matmul(
            trans_a, trans_b, m, n, k, a, lda, b, ldb, ab_type, d, ldd, d_type, accumulate, stream,
        )?;
        let count = self.plans.lock().unwrap()[&key].algos.len();
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            self.plans.lock().unwrap().get_mut(&key).unwrap().pick = i;
            let mut ts = Vec::with_capacity(reps);
            for _ in 0..reps.max(1) + 1 {
                sync();
                let t = std::time::Instant::now();
                if self
                    .matmul(
                        trans_a, trans_b, m, n, k, a, lda, b, ldb, ab_type, d, ldd, d_type,
                        accumulate, stream,
                    )
                    .is_err()
                {
                    ts.clear();
                    break;
                }
                sync();
                ts.push(t.elapsed().as_secs_f64() * 1e3);
            }
            if ts.len() > 1 {
                ts.remove(0); // first run of a candidate loads its code object
                ts.sort_by(|x, y| x.partial_cmp(y).unwrap());
                out.push((i, ts[ts.len() / 2]));
            }
        }
        let best = out
            .iter()
            .min_by(|x, y| x.1.partial_cmp(&y.1).unwrap())
            .map_or(0, |b| b.0);
        self.plans.lock().unwrap().get_mut(&key).unwrap().pick = best;
        Ok(out)
    }

    /// Whether [`Self::tune_class`] has run for this (m, k, types).
    pub fn class_tuned(
        &self,
        m: usize,
        n: usize,
        k: usize,
        ab: HipDataType,
        d: HipDataType,
    ) -> bool {
        self.tuned
            .lock()
            .unwrap()
            .contains_key(&(m as u64, k as u64, row_bucket(n as u64), ab, d))
    }

    /// [`Self::tune`] once for the problem's (m, k, types) class: the winning
    /// solution becomes the starting pick of every later plan of the class
    /// that lists it (other `n`). The heuristic's first candidate is not
    /// always close: 9.5 against 31 TFLOPS at m 2048, k 512 on gfx1151. It is
    /// kept unless another measures 20% faster.
    ///
    /// # Safety
    /// As [`Self::tune`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn tune_class(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: *const c_void,
        lda: usize,
        b: *const c_void,
        ldb: usize,
        ab_type: HipDataType,
        d: *mut c_void,
        d_type: HipDataType,
        stream: *mut c_void,
        sync: impl FnMut(),
    ) -> HipblasLtResult<()> {
        let class = (m as u64, k as u64, row_bucket(n as u64), ab_type, d_type);
        // Recorded first, so a failing tune is not retried every call.
        self.tuned.lock().unwrap().insert(class, -1);
        let (ta, tb, acc) = (true, false, false);
        let times = self.tune(
            ta, tb, m, n, k, a, lda, b, ldb, ab_type, d, m, d_type, acc, stream, 3, sync,
        )?;
        // The first candidate stays unless another is clearly faster: three
        // runs of a sub-millisecond GEMM do not rank the rest.
        let ms = |i: usize| times.iter().find(|t| t.0 == i).map_or(f64::MAX, |t| t.1);
        let best = times
            .iter()
            .min_by(|x, y| x.1.partial_cmp(&y.1).unwrap())
            .map_or(0, |t| t.0);
        let pick = if ms(best) * 1.2 < ms(0) { best } else { 0 };
        let mut plans = self.plans.lock().unwrap();
        let plan = plans.iter_mut().find(|(key, _)| {
            (key.m, key.n, key.k, key.ab, key.d) == (class.0, n as u64, class.1, ab_type, d_type)
                && (key.lda, key.ldb) == (lda as i64, ldb as i64)
                && key.trans_a
                && !key.trans_b
                && !key.accumulate
        });
        if let Some((_, p)) = plan {
            p.pick = pick;
            let id = p.algos[pick].solution();
            self.tuned.lock().unwrap().insert(class, id);
        }
        Ok(())
    }

    fn make_plan(&self, key: &Key) -> HipblasLtResult<Plan> {
        unsafe {
            let mut desc: Handle = std::ptr::null_mut();
            ck!(
                (self.f_desc_create)(&mut desc, HIPBLAS_COMPUTE_32F, HipDataType::F32 as u32),
                "MatmulDescCreate"
            );
            let ta = if key.trans_a {
                HIPBLAS_OP_T
            } else {
                HIPBLAS_OP_N
            };
            let tb = if key.trans_b {
                HIPBLAS_OP_T
            } else {
                HIPBLAS_OP_N
            };
            ck!(
                (self.f_desc_set)(
                    desc,
                    HIPBLASLT_MATMUL_DESC_TRANSA,
                    &ta as *const i32 as _,
                    4
                ),
                "TRANSA"
            );
            ck!(
                (self.f_desc_set)(
                    desc,
                    HIPBLASLT_MATMUL_DESC_TRANSB,
                    &tb as *const i32 as _,
                    4
                ),
                "TRANSB"
            );
            // Stored shapes (column-major rows x cols).
            let (ar, ac) = if key.trans_a {
                (key.k, key.m)
            } else {
                (key.m, key.k)
            };
            let (br, bc) = if key.trans_b {
                (key.n, key.k)
            } else {
                (key.k, key.n)
            };
            let mut a: Handle = std::ptr::null_mut();
            let mut b: Handle = std::ptr::null_mut();
            let mut d: Handle = std::ptr::null_mut();
            ck!(
                (self.f_layout_create)(&mut a, key.ab as u32, ar, ac, key.lda),
                "layout A"
            );
            ck!(
                (self.f_layout_create)(&mut b, key.ab as u32, br, bc, key.ldb),
                "layout B"
            );
            ck!(
                (self.f_layout_create)(&mut d, key.d as u32, key.m, key.n, key.ldd),
                "layout D"
            );
            let mut pref: Handle = std::ptr::null_mut();
            ck!((self.f_pref_create)(&mut pref), "PreferenceCreate");
            let ws: u64 = 0;
            ck!(
                (self.f_pref_set)(
                    pref,
                    HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &ws as *const u64 as _,
                    8
                ),
                "pref workspace"
            );
            let mut res = [std::mem::zeroed::<HeuristicResult>(); MAX_CANDIDATES];
            let mut got = 0i32;
            let s = (self.f_heuristic)(
                self.handle,
                desc,
                a,
                b,
                d,
                d,
                pref,
                MAX_CANDIDATES as i32,
                res.as_mut_ptr(),
                &mut got,
            );
            (self.f_pref_destroy)(pref);
            if s != HIPBLAS_STATUS_SUCCESS || got < 1 {
                return Err(err(
                    s,
                    format!(
                        "no hipBLASLt algorithm for m={} n={} k={} ab={:?} d={:?}",
                        key.m, key.n, key.k, key.ab, key.d
                    ),
                ));
            }
            let algos: Vec<Algo> = res[..got as usize]
                .iter()
                .filter(|r| r.state == HIPBLAS_STATUS_SUCCESS)
                .map(|r| r.algo)
                .collect();
            let pick = self
                .tuned
                .lock()
                .unwrap()
                .get(&(key.m, key.k, row_bucket(key.n), key.ab, key.d))
                .and_then(|id| algos.iter().position(|a| a.solution() == *id))
                .unwrap_or(0);
            Ok(Plan {
                desc,
                a,
                b,
                d,
                algos,
                pick,
            })
        }
    }
}

/// The row-count class a tuned pick applies to: the next power of two. The
/// best kernel for a 512-row GEMM is not the best for 4096 rows (fewer M
/// tiles than WGPs), and one tuned at either was used for both.
fn row_bucket(n: u64) -> u64 {
    n.next_power_of_two()
}
