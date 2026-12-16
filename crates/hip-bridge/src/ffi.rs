// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Kaden Schutt
// hipfire — see LICENSE and NOTICE in the project root.

//! FFI bindings to libamdhip64.so via dlopen.
//! No link-time dependency — runtime loads the shared library.

use crate::error::{HipError, HipResult};
use crate::{BufferOrigin, DeviceBuffer, MemcpyKind};
use libloading::{Library, Symbol};
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::ptr;

/// Per-thread accumulators for time spent inside HIP FFI calls. Used by
/// Phase 3a host-vs-GPU diagnostics to attribute the forward pass wall
/// clock to specific HIP runtime calls.
pub mod launch_counters {
    use std::cell::Cell;

    macro_rules! counter {
        ($mod_name:ident) => {
            pub mod $mod_name {
                use std::cell::Cell;
                thread_local! {
                    pub(super) static TIME_NS: Cell<u64> = const { Cell::new(0) };
                    pub(super) static COUNT: Cell<u64> = const { Cell::new(0) };
                    pub(super) static BYTES: Cell<u64> = const { Cell::new(0) };
                }
                #[inline]
                pub fn record(ns: u64) {
                    TIME_NS.with(|c| c.set(c.get() + ns));
                    COUNT.with(|c| c.set(c.get() + 1));
                }
                #[inline]
                pub fn record_bytes(ns: u64, bytes: u64) {
                    TIME_NS.with(|c| c.set(c.get() + ns));
                    COUNT.with(|c| c.set(c.get() + 1));
                    BYTES.with(|c| c.set(c.get() + bytes));
                }
                pub fn time_ns() -> u64 {
                    TIME_NS.with(|c| c.get())
                }
                pub fn count() -> u64 {
                    COUNT.with(|c| c.get())
                }
                pub fn bytes() -> u64 {
                    BYTES.with(|c| c.get())
                }
                pub fn reset() {
                    TIME_NS.with(|c| c.set(0));
                    COUNT.with(|c| c.set(0));
                    BYTES.with(|c| c.set(0));
                }
            }
        };
    }

    // Existing counter — kept for back-compat with profile_host_vs_gpu.
    thread_local! {
        static TIME_NS: Cell<u64> = const { Cell::new(0) };
        static COUNT: Cell<u64> = const { Cell::new(0) };
    }

    #[inline]
    pub(super) fn record(ns: u64) {
        TIME_NS.with(|c| c.set(c.get() + ns));
        COUNT.with(|c| c.set(c.get() + 1));
        launch_kernel::record(ns);
    }

    pub fn reset() {
        TIME_NS.with(|c| c.set(0));
        COUNT.with(|c| c.set(0));
        launch_kernel::reset();
        memcpy_dtod::reset();
        memcpy_htod::reset();
        memcpy_dtoh::reset();
        memset::reset();
        ensure_kernel_lookup::reset();
        stream_sync::reset();
        event_sync::reset();
        device_sync::reset();
        graph_launch::reset();
    }

    pub fn time_ns() -> u64 {
        TIME_NS.with(|c| c.get())
    }
    pub fn count() -> u64 {
        COUNT.with(|c| c.get())
    }

    // Per-API counters
    counter!(launch_kernel);
    counter!(memcpy_dtod);
    counter!(memcpy_htod);
    counter!(memcpy_dtoh);
    counter!(memset);
    counter!(ensure_kernel_lookup);
    counter!(stream_sync);
    counter!(event_sync);
    counter!(device_sync);
    counter!(graph_launch);
}

// Opaque HIP handles (pointers to internal structs)
type HipStream = *mut c_void;
type HipModule = *mut c_void;
type HipFunction = *mut c_void;
type HipEvent = *mut c_void;
type HipGraph = *mut c_void;
type HipGraphExec = *mut c_void;
type HipHostMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> u32;
type HipHostFreeFn = unsafe extern "C" fn(*mut c_void) -> u32;

// Virtual memory management — optional symbols; see `crate::vmm`. Layouts mirror
// hip_runtime_api.h (hipMemAllocationProp is 32 bytes, location at 8, flags at 24;
// hipMemAccessDesc is 12), checked against the header with offsetof.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct HipMemLocation {
    pub(crate) kind: c_int,
    pub(crate) id: c_int,
}
#[repr(C)]
pub(crate) struct HipMemAllocationProp {
    pub(crate) alloc_type: c_int,
    pub(crate) requested_handle_type: c_int,
    pub(crate) location: HipMemLocation,
    pub(crate) win32_handle_meta_data: *mut c_void,
    pub(crate) compression_type: u8,
    pub(crate) gpu_direct_rdma_capable: u8,
    pub(crate) usage: u16,
}
#[repr(C)]
pub(crate) struct HipMemAccessDesc {
    pub(crate) location: HipMemLocation,
    pub(crate) flags: c_int,
}
const HIP_MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
const HIP_MEM_LOCATION_TYPE_DEVICE: c_int = 1;
const HIP_MEM_ACCESS_FLAGS_PROT_READ_WRITE: c_int = 3;
const HIP_MEM_ALLOCATION_GRANULARITY_MINIMUM: c_int = 0;
const HIP_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: c_int = 89;
type HipMemCreateFn =
    unsafe extern "C" fn(*mut *mut c_void, usize, *const HipMemAllocationProp, u64) -> u32;
type HipMemReleaseFn = unsafe extern "C" fn(*mut c_void) -> u32;
type HipMemAddressReserveFn =
    unsafe extern "C" fn(*mut *mut c_void, usize, usize, *mut c_void, u64) -> u32;
type HipMemAddressFreeFn = unsafe extern "C" fn(*mut c_void, usize) -> u32;
type HipMemMapFn = unsafe extern "C" fn(*mut c_void, usize, usize, *mut c_void, u64) -> u32;
type HipMemUnmapFn = unsafe extern "C" fn(*mut c_void, usize) -> u32;
type HipMemSetAccessFn =
    unsafe extern "C" fn(*mut c_void, usize, *const HipMemAccessDesc, usize) -> u32;
type HipMemRetainAllocationHandleFn = unsafe extern "C" fn(*mut *mut c_void, *mut c_void) -> u32;
type HipMemGetAllocationGranularityFn =
    unsafe extern "C" fn(*mut usize, *const HipMemAllocationProp, c_int) -> u32;

// External-memory interop (dma-buf import) — CUDA-compat API; optional symbols. Lets the
// GPU import an amdgpu GTT dma-buf as a native device pointer (the correct zero-copy
// heterogeneous handoff, verified working on ROCm-7.14/gfx1151).
type HipImportExtMemFn =
    unsafe extern "C" fn(*mut *mut c_void, *const HipExternalMemoryHandleDesc) -> u32;
type HipExtMemGetMappedFn =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const HipExternalMemoryBufferDesc) -> u32;
type HipDestroyExtMemFn = unsafe extern "C" fn(*mut c_void) -> u32;

const HIP_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD: c_uint = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct HipExtMemWin32 {
    handle: *mut c_void,
    name: *const c_void,
}
#[repr(C)]
union HipExtMemHandleUnion {
    fd: c_int,
    win32: HipExtMemWin32,
    nv_sci_buf: *const c_void,
}
/// `hipExternalMemoryHandleDesc` (ABI-matched: enum + union{fd,…} + size + flags + reserved[16]).
#[repr(C)]
struct HipExternalMemoryHandleDesc {
    type_: c_uint,
    handle: HipExtMemHandleUnion,
    size: u64,
    flags: c_uint,
    reserved: [c_uint; 16],
}
/// `hipExternalMemoryBufferDesc`.
#[repr(C)]
struct HipExternalMemoryBufferDesc {
    offset: u64,
    size: u64,
    flags: c_uint,
    reserved: [c_uint; 16],
}

const HIP_SUCCESS: u32 = 0;
/// `hipErrorNotReady` — an async operation is still outstanding.
///
/// Named here because it is the one HIP status that is a legitimate ANSWER
/// rather than a failure: the query entry points return it to mean "not yet",
/// and treating it as an error would make polling impossible.
const HIP_ERROR_NOT_READY: u32 = 600;
/// `hipDeviceAttributeIntegrated` in HIP's cuda-compatible attribute block.
const HIP_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 16;
/// `hipDeviceAttributeMultiprocessorCount` (number of CUs / multiprocessors).
const HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 63;

/// `hipPointerAttribute_t` per ROCm 6.4.3 layout. ROCm 5.x not supported.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HipPointerAttribute {
    pub mem_type: u32,
    pub device: c_int,
    pub device_pointer: *mut c_void,
    pub host_pointer: *mut c_void,
    pub is_managed: c_int,
    pub allocation_flags: c_uint,
}

impl Default for HipPointerAttribute {
    fn default() -> Self {
        Self {
            mem_type: 0,
            device: -1,
            device_pointer: ptr::null_mut(),
            host_pointer: ptr::null_mut(),
            is_managed: 0,
            allocation_flags: 0,
        }
    }
}

/// Loaded HIP runtime — holds the dlopen'd library and resolved function pointers.
pub struct HipRuntime {
    _lib: Library,
    /// Device pointers `malloc` handed out and `free` has not taken back; kept
    /// only after [`HipRuntime::track_allocations`].
    live: Option<std::sync::Mutex<std::collections::HashSet<usize>>>,
    /// Modules loaded while tracking; each pins its code object on the device.
    live_modules: std::sync::Mutex<Vec<usize>>,

    // Init
    fn_init: unsafe extern "C" fn(c_uint) -> u32,

    // Version
    fn_runtime_get_version: unsafe extern "C" fn(*mut c_int) -> u32,

    // Device management
    fn_get_device_count: unsafe extern "C" fn(*mut c_int) -> u32,
    fn_set_device: unsafe extern "C" fn(c_int) -> u32,
    fn_set_device_flags: unsafe extern "C" fn(c_uint) -> u32,
    fn_get_device: unsafe extern "C" fn(*mut c_int) -> u32,

    // Multi-device / peer access
    fn_device_can_access_peer: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> u32,
    fn_device_enable_peer_access: unsafe extern "C" fn(c_int, c_uint) -> u32,
    fn_memcpy_peer: unsafe extern "C" fn(*mut c_void, c_int, *const c_void, c_int, usize) -> u32,
    fn_memcpy_peer_async:
        unsafe extern "C" fn(*mut c_void, c_int, *const c_void, c_int, usize, HipStream) -> u32,
    fn_pointer_get_attributes: unsafe extern "C" fn(*mut HipPointerAttribute, *const c_void) -> u32,

    // Memory
    fn_malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> u32,
    fn_free: unsafe extern "C" fn(*mut c_void) -> u32,
    fn_host_malloc: Option<HipHostMallocFn>,
    fn_host_free: Option<HipHostFreeFn>,
    fn_mem_create: Option<HipMemCreateFn>,
    fn_mem_release: Option<HipMemReleaseFn>,
    fn_mem_address_reserve: Option<HipMemAddressReserveFn>,
    fn_mem_address_free: Option<HipMemAddressFreeFn>,
    fn_mem_map: Option<HipMemMapFn>,
    fn_mem_unmap: Option<HipMemUnmapFn>,
    fn_mem_set_access: Option<HipMemSetAccessFn>,
    fn_mem_retain_allocation_handle: Option<HipMemRetainAllocationHandleFn>,
    fn_mem_get_allocation_granularity: Option<HipMemGetAllocationGranularityFn>,
    fn_memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_uint) -> u32,
    /// `hipMemcpy2D(dst, dpitch, src, spitch, width, height, kind)`.
    fn_memcpy_2d:
        unsafe extern "C" fn(*mut c_void, usize, *const c_void, usize, usize, usize, c_uint) -> u32,
    fn_memcpy_async:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_uint, HipStream) -> u32,
    fn_memset: unsafe extern "C" fn(*mut c_void, c_int, usize) -> u32,
    fn_memset_async: unsafe extern "C" fn(*mut c_void, c_int, usize, HipStream) -> u32,

    // Streams
    fn_stream_create: unsafe extern "C" fn(*mut HipStream) -> u32,
    fn_stream_create_with_flags: unsafe extern "C" fn(*mut HipStream, u32) -> u32,
    fn_stream_synchronize: unsafe extern "C" fn(HipStream) -> u32,
    fn_stream_query: unsafe extern "C" fn(HipStream) -> u32,
    fn_stream_destroy: unsafe extern "C" fn(HipStream) -> u32,

    // Modules & kernels
    fn_module_load: unsafe extern "C" fn(*mut HipModule, *const c_char) -> u32,
    fn_module_unload: unsafe extern "C" fn(HipModule) -> u32,
    fn_module_load_data: unsafe extern "C" fn(*mut HipModule, *const c_void) -> u32,
    fn_module_get_function: unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> u32,
    fn_module_launch_kernel: unsafe extern "C" fn(
        HipFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        HipStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> u32,
    // Cooperative launch (grid.sync-capable). No `extra` blob — kernelParams only.
    fn_module_launch_cooperative: unsafe extern "C" fn(
        HipFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        HipStream,
        *mut *mut c_void,
    ) -> u32,
    // Occupancy query for sizing a cooperative grid to the device's resident
    // workgroup limit. (numBlocks*, func, blockSize, dynSharedMemBytes).
    fn_occupancy_max_active_blocks:
        unsafe extern "C" fn(*mut c_int, HipFunction, c_int, usize) -> u32,

    // Events
    fn_event_create: unsafe extern "C" fn(*mut HipEvent) -> u32,
    fn_event_record: unsafe extern "C" fn(HipEvent, HipStream) -> u32,
    fn_event_synchronize: unsafe extern "C" fn(HipEvent) -> u32,
    fn_event_query: unsafe extern "C" fn(HipEvent) -> u32,
    fn_event_elapsed_time: unsafe extern "C" fn(*mut f32, HipEvent, HipEvent) -> u32,
    fn_event_destroy: unsafe extern "C" fn(HipEvent) -> u32,
    fn_stream_wait_event: unsafe extern "C" fn(HipStream, HipEvent, c_uint) -> u32,

    // Error
    fn_get_error_string: unsafe extern "C" fn(u32) -> *const i8,
    fn_get_last_error: unsafe extern "C" fn() -> u32,

    // Graph capture & replay
    fn_stream_begin_capture: unsafe extern "C" fn(HipStream, c_uint) -> u32,
    fn_stream_end_capture: unsafe extern "C" fn(HipStream, *mut HipGraph) -> u32,
    fn_graph_instantiate:
        unsafe extern "C" fn(*mut HipGraphExec, HipGraph, *mut HipGraph, *mut c_void, usize) -> u32,
    fn_graph_launch: unsafe extern "C" fn(HipGraphExec, HipStream) -> u32,
    fn_graph_exec_destroy: unsafe extern "C" fn(HipGraphExec) -> u32,
    fn_graph_destroy: unsafe extern "C" fn(HipGraph) -> u32,
    // Stream memory ops (HIP 7.2+)
    fn_stream_write_value32: unsafe extern "C" fn(HipStream, *mut c_void, u32, c_uint) -> u32,
    fn_device_synchronize: unsafe extern "C" fn() -> u32,
    fn_get_device_properties: unsafe extern "C" fn(*mut u8, c_int) -> u32,
    fn_get_device_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> u32,
    fn_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> u32,
    fn_import_external_memory: Option<HipImportExtMemFn>,
    fn_external_memory_get_mapped_buffer: Option<HipExtMemGetMappedFn>,
    fn_destroy_external_memory: Option<HipDestroyExtMemFn>,
}

// HipRuntime is Send+Sync — the underlying HIP runtime is thread-safe for API calls.
unsafe impl Send for HipRuntime {}
unsafe impl Sync for HipRuntime {}

macro_rules! load_fn {
    ($lib:expr, $name:expr, $ty:ty) => {{
        let sym: Symbol<'_, $ty> = $lib
            .get($name.as_bytes())
            .map_err(|e| HipError::new(0, &format!("failed to load symbol {}: {e}", $name)))?;
        *sym.into_raw()
    }};
}

macro_rules! load_optional_fn {
    ($lib:expr, $name:expr, $ty:ty) => {{
        match $lib.get::<$ty>($name.as_bytes()) {
            Ok(sym) => Some(*sym),
            Err(_) => None,
        }
    }};
}

impl HipRuntime {
    /// Load the HIP runtime via dlopen.
    /// Searches the system library path, then /opt/rocm/lib.
    pub fn load() -> HipResult<Self> {
        #[cfg(target_os = "windows")]
        let lib = unsafe {
            let userprofile = std::env::var("USERPROFILE").unwrap_or_default();
            let hip_path = std::env::var("HIP_PATH").unwrap_or_default();
            let p1 = format!(r"{userprofile}\.hipfire\runtime\amdhip64.dll");
            let p2 = format!(r"{hip_path}\bin\amdhip64.dll");
            // Try unversioned first, then versioned names (HIP SDK 7.x installs amdhip64_7.dll)
            Library::new(&p1)
                .or_else(|_| Library::new(&p2))
                .or_else(|_| Library::new("amdhip64.dll"))
                .or_else(|_| Library::new("amdhip64_7.dll"))
                .or_else(|_| Library::new("amdhip64_6.dll"))
                .or_else(|_| {
                    // Try versioned names in explicit paths (runtime dir + HIP_PATH)
                    let rt = format!(r"{userprofile}\.hipfire\runtime");
                    let hp = format!(r"{hip_path}\bin");
                    Library::new(&format!(r"{rt}\amdhip64_7.dll"))
                        .or_else(|_| Library::new(&format!(r"{rt}\amdhip64_6.dll")))
                        .or_else(|_| Library::new(&format!(r"{hp}\amdhip64_7.dll")))
                        .or_else(|_| Library::new(&format!(r"{hp}\amdhip64_6.dll")))
                })
                .map_err(|e| {
                    HipError::new(
                        0,
                        &format!(
                            "failed to load amdhip64.dll: {e}. \
                             Searched: {p1}, {p2}, amdhip64.dll, amdhip64_7.dll, amdhip64_6.dll (PATH). \
                             Is ROCm/HIP installed?"
                        ),
                    )
                })?
        };

        #[cfg(not(target_os = "windows"))]
        let lib = unsafe {
            // Try unversioned first (canonical with rocm-hip-devel symlink),
            // then versioned SONAMEs. Fedora's `rocm-hip` package ships only
            // `libamdhip64.so.6` — the unversioned `.so` symlink is in the
            // `-devel` package which most users don't have. Reported in #64.
            //
            // /opt/rocm before the versioned SONAMEs: a service without
            // LD_LIBRARY_PATH would otherwise take a distro's older libamdhip64-7
            // over the ROCm whose hipcc and hipBLASLt it uses.
            Library::new("libamdhip64.so")
                .or_else(|_| Library::new("/opt/rocm/lib/libamdhip64.so"))
                .or_else(|_| Library::new("/opt/rocm/lib/libamdhip64.so.7"))
                .or_else(|_| Library::new("libamdhip64.so.7"))
                .or_else(|_| Library::new("libamdhip64.so.6"))
                .or_else(|_| Library::new("libamdhip64.so.5"))
                .or_else(|_| Library::new("/opt/rocm/lib/libamdhip64.so.6"))
                .or_else(|_| Library::new("/opt/rocm/lib/libamdhip64.so.5"))
                .map_err(|e| {
                    HipError::new(
                        0,
                        &format!(
                            "failed to dlopen libamdhip64.so: {e}. \
                             Tried: libamdhip64.so, libamdhip64.so.7, .so.6, .so.5, \
                             /opt/rocm/lib/libamdhip64.so, /opt/rocm/lib/libamdhip64.so.7, \
                             /opt/rocm/lib/libamdhip64.so.6, /opt/rocm/lib/libamdhip64.so.5. \
                             Is ROCm installed?"
                        ),
                    )
                })?
        };

        let runtime = unsafe {
            Self {
                fn_init: load_fn!(lib, "hipInit", unsafe extern "C" fn(c_uint) -> u32),
                fn_runtime_get_version: load_fn!(
                    lib,
                    "hipRuntimeGetVersion",
                    unsafe extern "C" fn(*mut c_int) -> u32
                ),
                fn_get_device_count: load_fn!(
                    lib,
                    "hipGetDeviceCount",
                    unsafe extern "C" fn(*mut c_int) -> u32
                ),
                fn_set_device: load_fn!(lib, "hipSetDevice", unsafe extern "C" fn(c_int) -> u32),
                fn_set_device_flags: load_fn!(
                    lib,
                    "hipSetDeviceFlags",
                    unsafe extern "C" fn(c_uint) -> u32
                ),
                fn_get_device: load_fn!(
                    lib,
                    "hipGetDevice",
                    unsafe extern "C" fn(*mut c_int) -> u32
                ),
                fn_device_can_access_peer: load_fn!(
                    lib,
                    "hipDeviceCanAccessPeer",
                    unsafe extern "C" fn(*mut c_int, c_int, c_int) -> u32
                ),
                fn_device_enable_peer_access: load_fn!(
                    lib,
                    "hipDeviceEnablePeerAccess",
                    unsafe extern "C" fn(c_int, c_uint) -> u32
                ),
                fn_memcpy_peer: load_fn!(
                    lib,
                    "hipMemcpyPeer",
                    unsafe extern "C" fn(*mut c_void, c_int, *const c_void, c_int, usize) -> u32
                ),
                fn_memcpy_peer_async: load_fn!(
                    lib,
                    "hipMemcpyPeerAsync",
                    unsafe extern "C" fn(
                        *mut c_void,
                        c_int,
                        *const c_void,
                        c_int,
                        usize,
                        HipStream,
                    ) -> u32
                ),
                fn_pointer_get_attributes: load_fn!(
                    lib,
                    "hipPointerGetAttributes",
                    unsafe extern "C" fn(*mut HipPointerAttribute, *const c_void) -> u32
                ),
                fn_malloc: load_fn!(
                    lib,
                    "hipMalloc",
                    unsafe extern "C" fn(*mut *mut c_void, usize) -> u32
                ),
                fn_free: load_fn!(lib, "hipFree", unsafe extern "C" fn(*mut c_void) -> u32),
                fn_host_malloc: load_optional_fn!(lib, "hipHostMalloc", HipHostMallocFn),
                fn_host_free: load_optional_fn!(lib, "hipHostFree", HipHostFreeFn)
                    .or_else(|| load_optional_fn!(lib, "hipFreeHost", HipHostFreeFn)),
                fn_mem_create: load_optional_fn!(lib, "hipMemCreate", HipMemCreateFn),
                fn_mem_release: load_optional_fn!(lib, "hipMemRelease", HipMemReleaseFn),
                fn_mem_address_reserve: load_optional_fn!(
                    lib,
                    "hipMemAddressReserve",
                    HipMemAddressReserveFn
                ),
                fn_mem_address_free: load_optional_fn!(
                    lib,
                    "hipMemAddressFree",
                    HipMemAddressFreeFn
                ),
                fn_mem_map: load_optional_fn!(lib, "hipMemMap", HipMemMapFn),
                fn_mem_unmap: load_optional_fn!(lib, "hipMemUnmap", HipMemUnmapFn),
                fn_mem_set_access: load_optional_fn!(lib, "hipMemSetAccess", HipMemSetAccessFn),
                fn_mem_retain_allocation_handle: load_optional_fn!(
                    lib,
                    "hipMemRetainAllocationHandle",
                    HipMemRetainAllocationHandleFn
                ),
                fn_mem_get_allocation_granularity: load_optional_fn!(
                    lib,
                    "hipMemGetAllocationGranularity",
                    HipMemGetAllocationGranularityFn
                ),
                fn_memcpy: load_fn!(
                    lib,
                    "hipMemcpy",
                    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_uint) -> u32
                ),
                fn_memcpy_2d: load_fn!(
                    lib,
                    "hipMemcpy2D",
                    unsafe extern "C" fn(
                        *mut c_void,
                        usize,
                        *const c_void,
                        usize,
                        usize,
                        usize,
                        c_uint,
                    ) -> u32
                ),
                fn_memcpy_async: load_fn!(
                    lib,
                    "hipMemcpyAsync",
                    unsafe extern "C" fn(
                        *mut c_void,
                        *const c_void,
                        usize,
                        c_uint,
                        HipStream,
                    ) -> u32
                ),
                fn_memset: load_fn!(
                    lib,
                    "hipMemset",
                    unsafe extern "C" fn(*mut c_void, c_int, usize) -> u32
                ),
                fn_memset_async: load_fn!(
                    lib,
                    "hipMemsetAsync",
                    unsafe extern "C" fn(*mut c_void, c_int, usize, HipStream) -> u32
                ),
                fn_stream_create: load_fn!(
                    lib,
                    "hipStreamCreate",
                    unsafe extern "C" fn(*mut HipStream) -> u32
                ),
                fn_stream_create_with_flags: load_fn!(
                    lib,
                    "hipStreamCreateWithFlags",
                    unsafe extern "C" fn(*mut HipStream, u32) -> u32
                ),
                fn_stream_synchronize: load_fn!(
                    lib,
                    "hipStreamSynchronize",
                    unsafe extern "C" fn(HipStream) -> u32
                ),
                fn_stream_query: load_fn!(
                    lib,
                    "hipStreamQuery",
                    unsafe extern "C" fn(HipStream) -> u32
                ),
                fn_stream_destroy: load_fn!(
                    lib,
                    "hipStreamDestroy",
                    unsafe extern "C" fn(HipStream) -> u32
                ),
                fn_module_unload: load_fn!(
                    lib,
                    "hipModuleUnload",
                    unsafe extern "C" fn(HipModule) -> u32
                ),
                fn_module_load: load_fn!(
                    lib,
                    "hipModuleLoad",
                    unsafe extern "C" fn(*mut HipModule, *const c_char) -> u32
                ),
                fn_module_load_data: load_fn!(
                    lib,
                    "hipModuleLoadData",
                    unsafe extern "C" fn(*mut HipModule, *const c_void) -> u32
                ),
                fn_module_get_function: load_fn!(
                    lib,
                    "hipModuleGetFunction",
                    unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> u32
                ),
                fn_module_launch_kernel: load_fn!(
                    lib,
                    "hipModuleLaunchKernel",
                    unsafe extern "C" fn(
                        HipFunction,
                        c_uint,
                        c_uint,
                        c_uint,
                        c_uint,
                        c_uint,
                        c_uint,
                        c_uint,
                        HipStream,
                        *mut *mut c_void,
                        *mut *mut c_void,
                    ) -> u32
                ),
                fn_module_launch_cooperative: load_fn!(
                    lib,
                    "hipModuleLaunchCooperativeKernel",
                    unsafe extern "C" fn(
                        HipFunction,
                        c_uint,
                        c_uint,
                        c_uint,
                        c_uint,
                        c_uint,
                        c_uint,
                        c_uint,
                        HipStream,
                        *mut *mut c_void,
                    ) -> u32
                ),
                fn_occupancy_max_active_blocks: load_fn!(
                    lib,
                    "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor",
                    unsafe extern "C" fn(*mut c_int, HipFunction, c_int, usize) -> u32
                ),
                fn_event_create: load_fn!(
                    lib,
                    "hipEventCreate",
                    unsafe extern "C" fn(*mut HipEvent) -> u32
                ),
                fn_event_record: load_fn!(
                    lib,
                    "hipEventRecord",
                    unsafe extern "C" fn(HipEvent, HipStream) -> u32
                ),
                fn_event_synchronize: load_fn!(
                    lib,
                    "hipEventSynchronize",
                    unsafe extern "C" fn(HipEvent) -> u32
                ),
                fn_event_query: load_fn!(
                    lib,
                    "hipEventQuery",
                    unsafe extern "C" fn(HipEvent) -> u32
                ),
                fn_event_elapsed_time: load_fn!(
                    lib,
                    "hipEventElapsedTime",
                    unsafe extern "C" fn(*mut f32, HipEvent, HipEvent) -> u32
                ),
                fn_event_destroy: load_fn!(
                    lib,
                    "hipEventDestroy",
                    unsafe extern "C" fn(HipEvent) -> u32
                ),
                fn_stream_wait_event: load_fn!(
                    lib,
                    "hipStreamWaitEvent",
                    unsafe extern "C" fn(HipStream, HipEvent, c_uint) -> u32
                ),
                fn_get_error_string: load_fn!(
                    lib,
                    "hipGetErrorString",
                    unsafe extern "C" fn(u32) -> *const i8
                ),
                fn_get_last_error: load_fn!(lib, "hipGetLastError", unsafe extern "C" fn() -> u32),
                fn_stream_begin_capture: load_fn!(
                    lib,
                    "hipStreamBeginCapture",
                    unsafe extern "C" fn(HipStream, c_uint) -> u32
                ),
                fn_stream_end_capture: load_fn!(
                    lib,
                    "hipStreamEndCapture",
                    unsafe extern "C" fn(HipStream, *mut HipGraph) -> u32
                ),
                fn_graph_instantiate: load_fn!(
                    lib,
                    "hipGraphInstantiate",
                    unsafe extern "C" fn(
                        *mut HipGraphExec,
                        HipGraph,
                        *mut HipGraph,
                        *mut c_void,
                        usize,
                    ) -> u32
                ),
                fn_graph_launch: load_fn!(
                    lib,
                    "hipGraphLaunch",
                    unsafe extern "C" fn(HipGraphExec, HipStream) -> u32
                ),
                fn_graph_exec_destroy: load_fn!(
                    lib,
                    "hipGraphExecDestroy",
                    unsafe extern "C" fn(HipGraphExec) -> u32
                ),
                fn_graph_destroy: load_fn!(
                    lib,
                    "hipGraphDestroy",
                    unsafe extern "C" fn(HipGraph) -> u32
                ),
                fn_stream_write_value32: load_fn!(
                    lib,
                    "hipStreamWriteValue32",
                    unsafe extern "C" fn(HipStream, *mut c_void, u32, c_uint) -> u32
                ),
                fn_device_synchronize: load_fn!(
                    lib,
                    "hipDeviceSynchronize",
                    unsafe extern "C" fn() -> u32
                ),
                fn_get_device_properties: load_fn!(
                    lib,
                    "hipGetDeviceProperties",
                    unsafe extern "C" fn(*mut u8, c_int) -> u32
                ),
                fn_get_device_attribute: load_fn!(
                    lib,
                    "hipDeviceGetAttribute",
                    unsafe extern "C" fn(*mut c_int, c_int, c_int) -> u32
                ),
                fn_mem_get_info: load_fn!(
                    lib,
                    "hipMemGetInfo",
                    unsafe extern "C" fn(*mut usize, *mut usize) -> u32
                ),
                fn_import_external_memory: load_optional_fn!(
                    lib,
                    "hipImportExternalMemory",
                    HipImportExtMemFn
                ),
                fn_external_memory_get_mapped_buffer: load_optional_fn!(
                    lib,
                    "hipExternalMemoryGetMappedBuffer",
                    HipExtMemGetMappedFn
                ),
                fn_destroy_external_memory: load_optional_fn!(
                    lib,
                    "hipDestroyExternalMemory",
                    HipDestroyExtMemFn
                ),
                _lib: lib,
                live: None,
                live_modules: Default::default(),
            }
        };

        // Empirically required on ROCm 7.2 — hipcc-linked binaries get an
        // implicit init via shared-library constructors at process start;
        // a dlopen'd runtime doesn't, and ROCm 7.2's hipModuleLoad returns
        // 303 (hipErrorSharedObjectInitFailed) on otherwise-valid .hsaco
        // blobs without it. Older HIP libs implicitly init on the first
        // hipMalloc/hipGetDevice call, so the absence used to be tolerated.
        // hipInit(0) is documented as safe to call repeatedly.
        let code = unsafe { (runtime.fn_init)(0) };
        runtime.check(code, "hipInit")?;
        Ok(runtime)
    }

    fn check(&self, code: u32, context: &str) -> HipResult<()> {
        if code == HIP_SUCCESS {
            Ok(())
        } else {
            Err(HipError::from_code(
                code,
                context,
                Some(&self.fn_get_error_string),
            ))
        }
    }

    // ── Version ────────────────────────────────────────────────

    /// Get HIP runtime version as (major, minor). E.g. ROCm 6.3 → (6, 3).
    pub fn runtime_version(&self) -> HipResult<(i32, i32)> {
        let mut version: c_int = 0;
        let code = unsafe { (self.fn_runtime_get_version)(&mut version) };
        self.check(code, "hipRuntimeGetVersion")?;
        // HIP version encoding: major * 10000000 + minor * 100000 + patch
        let major = version / 10_000_000;
        let minor = (version % 10_000_000) / 100_000;
        Ok((major, minor))
    }

    // ── Device management ───────────────────────────────────────

    pub fn device_count(&self) -> HipResult<i32> {
        let mut count: c_int = 0;
        let code = unsafe { (self.fn_get_device_count)(&mut count) };
        self.check(code, "hipGetDeviceCount")?;
        Ok(count)
    }

    pub fn set_device(&self, id: i32) -> HipResult<()> {
        let code = unsafe { (self.fn_set_device)(id) };
        self.check(code, "hipSetDevice")
    }

    /// Set HIP device scheduling flags before the device context is created.
    ///
    /// HIP uses these flags to choose how host sync calls wait for GPU work:
    /// spin is lowest-latency but consumes a CPU core; yield/blocking are more
    /// cooperative with the OS and reduce CPU pressure during long prefill.
    pub fn set_device_flags(&self, flags: u32) -> HipResult<()> {
        let code = unsafe { (self.fn_set_device_flags)(flags as c_uint) };
        self.check(code, "hipSetDeviceFlags")
    }

    pub fn current_device(&self) -> HipResult<i32> {
        let mut id: c_int = 0;
        let code = unsafe { (self.fn_get_device)(&mut id) };
        self.check(code, "hipGetDevice")?;
        Ok(id)
    }

    // ── Virtual memory management (see `crate::vmm`) ────────────

    fn vmm_prop(&self) -> HipResult<HipMemAllocationProp> {
        Ok(HipMemAllocationProp {
            alloc_type: HIP_MEM_ALLOCATION_TYPE_PINNED,
            requested_handle_type: 0,
            location: HipMemLocation {
                kind: HIP_MEM_LOCATION_TYPE_DEVICE,
                id: self.current_device()?,
            },
            win32_handle_meta_data: ptr::null_mut(),
            compression_type: 0,
            gpu_direct_rdma_capable: 0,
            usage: 0,
        })
    }

    /// Minimum physical page size for [`Self::vmm_create`], or `None` when this
    /// runtime or device has no virtual memory management.
    pub fn vmm_granularity(&self) -> Option<usize> {
        let (
            Some(granularity),
            Some(_),
            Some(_),
            Some(_),
            Some(_),
            Some(_),
            Some(_),
            Some(_),
            Some(_),
        ) = (
            self.fn_mem_get_allocation_granularity,
            self.fn_mem_create,
            self.fn_mem_release,
            self.fn_mem_address_reserve,
            self.fn_mem_address_free,
            self.fn_mem_map,
            self.fn_mem_unmap,
            self.fn_mem_set_access,
            self.fn_mem_retain_allocation_handle,
        )
        else {
            return None;
        };
        let device = self.current_device().ok()?;
        let mut supported: c_int = 0;
        let code = unsafe {
            (self.fn_get_device_attribute)(
                &mut supported,
                HIP_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                device,
            )
        };
        if code != 0 || supported == 0 {
            return None;
        }
        let prop = self.vmm_prop().ok()?;
        let mut bytes = 0usize;
        let code =
            unsafe { granularity(&mut bytes, &prop, HIP_MEM_ALLOCATION_GRANULARITY_MINIMUM) };
        (code == 0 && bytes > 0).then_some(bytes)
    }

    /// Reserve `size` bytes of device virtual address space, backed by nothing.
    pub(crate) fn vmm_reserve(&self, size: usize) -> HipResult<*mut c_void> {
        let f = self
            .fn_mem_address_reserve
            .ok_or_else(|| HipError::new(0, "no hipMemAddressReserve"))?;
        let mut ptr = ptr::null_mut();
        self.check(
            unsafe { f(&mut ptr, size, 0, ptr::null_mut(), 0) },
            "hipMemAddressReserve",
        )?;
        Ok(ptr)
    }

    pub(crate) fn vmm_free_reservation(&self, ptr: *mut c_void, size: usize) -> HipResult<()> {
        let f = self
            .fn_mem_address_free
            .ok_or_else(|| HipError::new(0, "no hipMemAddressFree"))?;
        self.check(unsafe { f(ptr, size) }, "hipMemAddressFree")
    }

    /// Back `[ptr, ptr+size)` with fresh physical memory (grant access afterwards with
    /// [`Self::vmm_set_access`]). The handle is released at once: the mapping keeps the
    /// memory alive until its last unmap.
    pub(crate) fn vmm_map_new(&self, ptr: *mut c_void, size: usize) -> HipResult<()> {
        let (create, release, map) = (
            self.fn_mem_create
                .ok_or_else(|| HipError::new(0, "no hipMemCreate"))?,
            self.fn_mem_release
                .ok_or_else(|| HipError::new(0, "no hipMemRelease"))?,
            self.fn_mem_map
                .ok_or_else(|| HipError::new(0, "no hipMemMap"))?,
        );
        let prop = self.vmm_prop()?;
        let mut handle = ptr::null_mut();
        self.check(
            unsafe { create(&mut handle, size, &prop, 0) },
            "hipMemCreate",
        )?;
        let mapped = self.check(unsafe { map(ptr, size, 0, handle, 0) }, "hipMemMap");
        let _ = unsafe { release(handle) };
        mapped
    }

    /// Map the physical memory already behind `src` at `dst` too — the two ranges
    /// then read and write the same bytes. `size` must cover exactly one mapping's
    /// worth (one page as created by [`Self::vmm_map_new`]).
    pub(crate) fn vmm_map_alias(
        &self,
        dst: *mut c_void,
        src: *mut c_void,
        size: usize,
    ) -> HipResult<()> {
        let (retain, release, map) = (
            self.fn_mem_retain_allocation_handle
                .ok_or_else(|| HipError::new(0, "no hipMemRetainAllocationHandle"))?,
            self.fn_mem_release
                .ok_or_else(|| HipError::new(0, "no hipMemRelease"))?,
            self.fn_mem_map
                .ok_or_else(|| HipError::new(0, "no hipMemMap"))?,
        );
        let mut handle = ptr::null_mut();
        self.check(
            unsafe { retain(&mut handle, src) },
            "hipMemRetainAllocationHandle",
        )?;
        let mapped = self.check(unsafe { map(dst, size, 0, handle, 0) }, "hipMemMap");
        let _ = unsafe { release(handle) };
        mapped
    }

    /// Make a mapped span readable and writable by the current device. Once per span
    /// rather than per page: the call costs about as much as a map.
    pub(crate) fn vmm_set_access(&self, ptr: *mut c_void, size: usize) -> HipResult<()> {
        let f = self
            .fn_mem_set_access
            .ok_or_else(|| HipError::new(0, "no hipMemSetAccess"))?;
        let desc = HipMemAccessDesc {
            location: HipMemLocation {
                kind: HIP_MEM_LOCATION_TYPE_DEVICE,
                id: self.current_device()?,
            },
            flags: HIP_MEM_ACCESS_FLAGS_PROT_READ_WRITE,
        };
        self.check(unsafe { f(ptr, size, &desc, 1) }, "hipMemSetAccess")
    }

    /// Unmap `[ptr, ptr+size)`. Physical memory is freed once no mapping remains.
    pub(crate) fn vmm_unmap(&self, ptr: *mut c_void, size: usize) -> HipResult<()> {
        let f = self
            .fn_mem_unmap
            .ok_or_else(|| HipError::new(0, "no hipMemUnmap"))?;
        self.check(unsafe { f(ptr, size) }, "hipMemUnmap")
    }

    // ── Multi-device / peer access ──────────────────────────────

    pub fn can_access_peer(&self, device: i32, peer_device: i32) -> HipResult<bool> {
        let mut can: c_int = 0;
        let code = unsafe { (self.fn_device_can_access_peer)(&mut can, device, peer_device) };
        self.check(code, "hipDeviceCanAccessPeer")?;
        Ok(can != 0)
    }

    /// Idempotent: hipErrorPeerAccessAlreadyEnabled (704) → Ok. Caller must
    /// have bound the source device first (`set_device`).
    pub fn enable_peer_access(&self, peer_device: i32) -> HipResult<()> {
        let code = unsafe { (self.fn_device_enable_peer_access)(peer_device, 0) };
        if code == HIP_SUCCESS || code == crate::HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED {
            Ok(())
        } else {
            Err(HipError::from_code(
                code,
                "hipDeviceEnablePeerAccess",
                Some(&self.fn_get_error_string),
            ))
        }
    }

    pub fn memcpy_peer(
        &self,
        dst: &DeviceBuffer,
        dst_device: i32,
        src: &DeviceBuffer,
        src_device: i32,
        size: usize,
    ) -> HipResult<()> {
        assert!(
            size <= dst.size(),
            "size ({size}) exceeds dst ({})",
            dst.size()
        );
        assert!(
            size <= src.size(),
            "size ({size}) exceeds src ({})",
            src.size()
        );
        let code = unsafe {
            (self.fn_memcpy_peer)(
                dst.as_ptr(),
                dst_device,
                src.as_ptr() as *const c_void,
                src_device,
                size,
            )
        };
        self.check(code, "hipMemcpyPeer")
    }

    /// Cross-device peer copy with per-buffer byte offsets. `dst_offset`
    /// and `src_offset` slide the start of each side; `size` is the bytes
    /// transferred. Both ranges must lie within the respective buffer.
    /// Synchronous (uses hipMemcpyPeer under the hood).
    #[allow(clippy::too_many_arguments)]
    pub fn memcpy_peer_offset(
        &self,
        dst: &DeviceBuffer,
        dst_offset: usize,
        dst_device: i32,
        src: &DeviceBuffer,
        src_offset: usize,
        src_device: i32,
        size: usize,
    ) -> HipResult<()> {
        assert!(
            dst_offset + size <= dst.size(),
            "dst_offset ({dst_offset}) + size ({size}) exceeds dst ({})",
            dst.size(),
        );
        assert!(
            src_offset + size <= src.size(),
            "src_offset ({src_offset}) + size ({size}) exceeds src ({})",
            src.size(),
        );
        let dst_ptr = unsafe { (dst.as_ptr() as *mut u8).add(dst_offset) as *mut c_void };
        let src_ptr = unsafe { (src.as_ptr() as *const u8).add(src_offset) as *const c_void };
        let code = unsafe { (self.fn_memcpy_peer)(dst_ptr, dst_device, src_ptr, src_device, size) };
        self.check(code, "hipMemcpyPeer (offset)")
    }

    /// Stream must belong to one of the two devices involved.
    pub fn memcpy_peer_async(
        &self,
        dst: &DeviceBuffer,
        dst_device: i32,
        src: &DeviceBuffer,
        src_device: i32,
        size: usize,
        stream: &Stream,
    ) -> HipResult<()> {
        assert!(
            size <= dst.size(),
            "size ({size}) exceeds dst ({})",
            dst.size()
        );
        assert!(
            size <= src.size(),
            "size ({size}) exceeds src ({})",
            src.size()
        );
        let code = unsafe {
            (self.fn_memcpy_peer_async)(
                dst.as_ptr(),
                dst_device,
                src.as_ptr() as *const c_void,
                src_device,
                size,
                stream.0,
            )
        };
        self.check(code, "hipMemcpyPeerAsync")
    }

    pub fn pointer_get_attributes(&self, buf: &DeviceBuffer) -> HipResult<HipPointerAttribute> {
        let mut attr = HipPointerAttribute::default();
        let code = unsafe { (self.fn_pointer_get_attributes)(&mut attr, buf.as_ptr()) };
        self.check(code, "hipPointerGetAttributes")?;
        Ok(attr)
    }

    // ── Memory management ───────────────────────────────────────

    pub fn malloc(&self, size: usize) -> HipResult<DeviceBuffer> {
        let mut ptr: *mut c_void = ptr::null_mut();
        let code = unsafe { (self.fn_malloc)(&mut ptr, size) };
        if code == 0 {
            alloc_stats::record(size);
        }
        // Attach the requested size. A bare "hipMalloc: out of memory" cannot
        // distinguish a sizing bug (an absurd request) from genuine pressure or a
        // pool-placement problem, and this allocator is the only place the size
        // exists — the same reasoning as naming the kernel on a launch failure.
        if code != 0 && std::env::var("HIPFIRE_MALLOC_BACKTRACE").ok().as_deref() == Some("1") {
            // The size alone says whether a request is absurd; it does not say
            // which buffer asked for it. Opt-in because capturing a backtrace on
            // every failure would be noise on paths that recover by retrying
            // smaller.
            eprintln!(
                "[hipMalloc FAILED] {size} bytes ({:.2} MiB), code={code}\n{}",
                size as f64 / (1024.0 * 1024.0),
                std::backtrace::Backtrace::force_capture()
            );
        }
        if code != 0 {
            // Report free/total at the moment of failure. Without it, an OOM on a
            // modest request is unattributable: it could be genuine exhaustion,
            // fragmentation, or the request landing in a pool smaller than the
            // device's headline capacity. Those need different fixes.
            let mut free: usize = 0;
            let mut total: usize = 0;
            let info_code = unsafe { (self.fn_mem_get_info)(&mut free, &mut total) };
            let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
            let where_ = if info_code == 0 {
                format!(", free={:.1} MiB of total={:.1} MiB", mib(free), mib(total))
            } else {
                String::new()
            };
            return Err(HipError::new(
                code,
                &format!("hipMalloc({size} bytes = {:.2} MiB){where_}", mib(size)),
            ));
        }
        if let Some(live) = &self.live {
            live.lock().unwrap().insert(ptr as usize);
        }
        Ok(DeviceBuffer {
            ptr,
            size,
            origin: BufferOrigin::Direct,
        })
    }

    /// Remember every later `malloc`, so [`Self::free_tracked`] can release what
    /// is still live. For a runtime whose owner is torn down inside a process
    /// that keeps going: `DeviceBuffer` has no `Drop`, so anything an early
    /// return strands would otherwise stay allocated until exit.
    pub fn track_allocations(&mut self) {
        self.live.get_or_insert_with(Default::default);
    }

    fn track_module(&self, module: HipModule) {
        if self.live.is_some() {
            self.live_modules.lock().unwrap().push(module as usize);
        }
    }

    /// Free every tracked allocation still live and return how many there were.
    /// Modules loaded while tracking are unloaded too.
    ///
    /// # Safety
    /// No `DeviceBuffer`, `Module` or `Function` from this runtime may be used or
    /// freed afterwards, and no work may be in flight.
    pub unsafe fn free_tracked(&self) -> usize {
        let Some(live) = &self.live else { return 0 };
        let pointers = std::mem::take(&mut *live.lock().unwrap_or_else(|e| e.into_inner()));
        for &ptr in &pointers {
            (self.fn_free)(ptr as *mut c_void);
        }
        let mut modules = self.live_modules.lock().unwrap_or_else(|e| e.into_inner());
        for module in modules.drain(..) {
            (self.fn_module_unload)(module as HipModule);
        }
        pointers.len()
    }

    /// Allocate page-locked host memory through HIP. This is the staging
    /// allocation to use when callers want `hipMemcpyAsync` to route through
    /// the fast pinned-memory path instead of pageable Rust heap memory.
    pub fn host_malloc(&self, size: usize, flags: u32) -> HipResult<HostBuffer> {
        let host_malloc = self.fn_host_malloc.ok_or_else(|| {
            HipError::new(
                0,
                "hipHostMalloc symbol not available in loaded HIP runtime",
            )
        })?;
        let host_free = self.fn_host_free.ok_or_else(|| {
            HipError::new(
                0,
                "hipHostFree/hipFreeHost symbol not available in loaded HIP runtime",
            )
        })?;
        let mut ptr: *mut c_void = ptr::null_mut();
        let code = unsafe { host_malloc(&mut ptr, size, flags as c_uint) };
        self.check(code, "hipHostMalloc")?;
        Ok(HostBuffer {
            ptr,
            size,
            host_free,
        })
    }

    /// # Safety
    /// Caller must ensure the buffer is not in use by any pending GPU operations.
    pub fn free(&self, buf: DeviceBuffer) -> HipResult<()> {
        // A non-owning view reaching hipFree frees memory it does not own, which
        // is the corruption in #262 with the pool taken out of the middle.
        debug_assert!(
            buf.origin() != BufferOrigin::NonOwning,
            "hipFree on a non-owning buffer ({:p}, {} B)",
            buf.ptr,
            buf.size
        );
        if let Some(live) = &self.live {
            live.lock().unwrap().remove(&(buf.ptr as usize));
        }
        let code = unsafe { (self.fn_free)(buf.ptr) };
        self.check(code, "hipFree")
    }

    /// Import an external dma-buf (e.g. an amdgpu GTT BO exported via `PRIME_HANDLE_TO_FD`)
    /// as a native GPU device pointer, via the HIP external-memory API
    /// (`hipImportExternalMemory` OpaqueFd → `hipExternalMemoryGetMappedBuffer`). A GPU
    /// compute kernel then operates on the *same physical pages* as the exporting engine
    /// (the NPU/CPU) — the zero-copy heterogeneous handoff (verified on ROCm-7.14/gfx1151).
    /// The returned [`ImportedBuffer`] owns the external-memory object; drop frees the
    /// mapping and destroys it. `size` must be the exported buffer's byte size.
    pub fn import_dmabuf(&self, fd: i32, size: usize) -> HipResult<ImportedBuffer> {
        let import = self
            .fn_import_external_memory
            .ok_or_else(|| HipError::new(0, "hipImportExternalMemory not in loaded HIP runtime"))?;
        let get_mapped = self.fn_external_memory_get_mapped_buffer.ok_or_else(|| {
            HipError::new(
                0,
                "hipExternalMemoryGetMappedBuffer not in loaded HIP runtime",
            )
        })?;
        let destroy = self.fn_destroy_external_memory.ok_or_else(|| {
            HipError::new(0, "hipDestroyExternalMemory not in loaded HIP runtime")
        })?;

        let mut ext: *mut c_void = ptr::null_mut();
        let mut hd: HipExternalMemoryHandleDesc = unsafe { std::mem::zeroed() };
        hd.type_ = HIP_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
        hd.handle.fd = fd;
        hd.size = size as u64;
        let code = unsafe { import(&mut ext, &hd) };
        self.check(code, "hipImportExternalMemory")?;

        let mut mapped: *mut c_void = ptr::null_mut();
        let mut bd: HipExternalMemoryBufferDesc = unsafe { std::mem::zeroed() };
        bd.size = size as u64;
        let code = unsafe { get_mapped(&mut mapped, ext, &bd) };
        if code != HIP_SUCCESS {
            unsafe { destroy(ext) };
            self.check(code, "hipExternalMemoryGetMappedBuffer")?;
        }
        Ok(ImportedBuffer {
            ptr: mapped,
            size,
            ext_mem: ext,
            fn_free: self.fn_free,
            fn_destroy: destroy,
        })
    }

    /// Copy host data into GPU buffer at a byte offset.
    #[track_caller]
    pub fn memcpy_htod_offset(
        &self,
        dst: &DeviceBuffer,
        offset: usize,
        src: &[u8],
    ) -> HipResult<()> {
        crate::copy_census::record(std::panic::Location::caller(), src.len());
        assert!(
            offset + src.len() <= dst.size,
            "offset ({}) + source ({}) exceeds device buffer ({})",
            offset,
            src.len(),
            dst.size
        );
        let dst_ptr = unsafe { (dst.ptr as *mut u8).add(offset) as *mut c_void };
        let code = unsafe {
            (self.fn_memcpy)(
                dst_ptr,
                src.as_ptr() as *const c_void,
                src.len(),
                MemcpyKind::HostToDevice as c_uint,
            )
        };
        self.check(code, "hipMemcpy H2D offset")
    }

    /// Copy bytes between GPU buffers with offsets on both sides.
    #[track_caller]
    /// Strided device-to-device copy: `height` rows of `width` bytes, from
    /// `src + src_offset` (row pitch `spitch`) to `dst + dst_offset` (row
    /// pitch `dpitch`). One call where per-row `memcpy_dtod_at`s would each
    /// pay a synchronous launch.
    #[allow(clippy::too_many_arguments)]
    pub fn memcpy_dtod_2d_at(
        &self,
        dst: &DeviceBuffer,
        dst_offset: usize,
        dpitch: usize,
        src: &DeviceBuffer,
        src_offset: usize,
        spitch: usize,
        width: usize,
        height: usize,
    ) -> HipResult<()> {
        if height == 0 {
            return Ok(());
        }
        assert!(width <= dpitch && width <= spitch);
        assert!(dst_offset + (height - 1) * dpitch + width <= dst.size);
        assert!(src_offset + (height - 1) * spitch + width <= src.size);
        let dst_ptr = unsafe { (dst.ptr as *mut u8).add(dst_offset) as *mut c_void };
        let src_ptr = unsafe { (src.ptr as *const u8).add(src_offset) as *const c_void };
        let code = unsafe {
            (self.fn_memcpy_2d)(
                dst_ptr,
                dpitch,
                src_ptr,
                spitch,
                width,
                height,
                MemcpyKind::DeviceToDevice as c_uint,
            )
        };
        self.check(code, "hipMemcpy2D D2D")
    }

    pub fn memcpy_dtod_at(
        &self,
        dst: &DeviceBuffer,
        dst_offset: usize,
        src: &DeviceBuffer,
        src_offset: usize,
        size: usize,
    ) -> HipResult<()> {
        crate::copy_census::record(std::panic::Location::caller(), size);
        assert!(dst_offset + size <= dst.size);
        assert!(src_offset + size <= src.size);
        let loc = std::panic::Location::caller();
        let dst_ptr = unsafe { (dst.ptr as *mut u8).add(dst_offset) as *mut c_void };
        let src_ptr = unsafe { (src.ptr as *const u8).add(src_offset) as *const c_void };
        let t = std::time::Instant::now();
        let code = unsafe {
            (self.fn_memcpy)(dst_ptr, src_ptr, size, MemcpyKind::DeviceToDevice as c_uint)
        };
        crate::ffi::launch_counters::memcpy_dtod::record(t.elapsed().as_nanos() as u64);
        static DUMP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *DUMP.get_or_init(|| std::env::var("HIPFIRE_MEMCPY_DUMP").ok().as_deref() == Some("1")) {
            eprintln!(
                "memcpy_dtod_at bytes={} at {}:{}",
                size,
                loc.file(),
                loc.line()
            );
        }
        self.check(code, "hipMemcpy D2D at offset")
    }

    /// Copy bytes from one GPU buffer at an offset to another GPU buffer.
    #[track_caller]
    pub fn memcpy_dtod_offset(
        &self,
        dst: &DeviceBuffer,
        src: &DeviceBuffer,
        src_offset: usize,
        size: usize,
    ) -> HipResult<()> {
        crate::copy_census::record(std::panic::Location::caller(), size);
        assert!(size <= dst.size, "size ({size}) exceeds dst ({})", dst.size);
        assert!(src_offset + size <= src.size, "src_offset+size exceeds src");
        let src_ptr = unsafe { (src.ptr as *const u8).add(src_offset) as *const c_void };
        let t = std::time::Instant::now();
        let code = unsafe {
            (self.fn_memcpy)(dst.ptr, src_ptr, size, MemcpyKind::DeviceToDevice as c_uint)
        };
        crate::ffi::launch_counters::memcpy_dtod::record(t.elapsed().as_nanos() as u64);
        self.check(code, "hipMemcpy D2D offset")
    }

    #[track_caller]
    pub fn memcpy_htod(&self, dst: &DeviceBuffer, src: &[u8]) -> HipResult<()> {
        crate::copy_census::record(std::panic::Location::caller(), src.len());
        assert!(
            src.len() <= dst.size,
            "source ({}) exceeds device buffer ({})",
            src.len(),
            dst.size
        );
        let t = std::time::Instant::now();
        let code = unsafe {
            (self.fn_memcpy)(
                dst.ptr,
                src.as_ptr() as *const c_void,
                src.len(),
                MemcpyKind::HostToDevice as c_uint,
            )
        };
        crate::ffi::launch_counters::memcpy_htod::record(t.elapsed().as_nanos() as u64);
        self.check(code, "hipMemcpy H2D")
    }

    #[track_caller]
    pub fn memcpy_dtoh(&self, dst: &mut [u8], src: &DeviceBuffer) -> HipResult<()> {
        crate::copy_census::record(std::panic::Location::caller(), dst.len());
        assert!(
            dst.len() <= src.size,
            "destination ({}) exceeds device buffer ({})",
            dst.len(),
            src.size
        );
        let loc = std::panic::Location::caller();
        let t = std::time::Instant::now();
        let code = unsafe {
            (self.fn_memcpy)(
                dst.as_mut_ptr() as *mut c_void,
                src.ptr as *const c_void,
                dst.len(),
                MemcpyKind::DeviceToHost as c_uint,
            )
        };
        let elapsed = t.elapsed().as_nanos() as u64;
        crate::ffi::launch_counters::memcpy_dtoh::record_bytes(elapsed, dst.len() as u64);
        static DUMP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let dump =
            *DUMP.get_or_init(|| std::env::var("HIPFIRE_DTOH_DUMP").ok().as_deref() == Some("1"));
        if dump {
            eprintln!(
                "dtoh bytes={} us={} at {}:{}",
                dst.len(),
                elapsed / 1000,
                loc.file(),
                loc.line()
            );
        }
        self.check(code, "hipMemcpy D2H")
    }

    /// Copy bytes from a GPU buffer at a given source offset to host.
    /// `dst.len()` bytes are copied starting from `src.ptr + src_offset`.
    #[track_caller]
    pub fn memcpy_dtoh_at(
        &self,
        dst: &mut [u8],
        src: &DeviceBuffer,
        src_offset: usize,
    ) -> HipResult<()> {
        crate::copy_census::record(std::panic::Location::caller(), dst.len());
        assert!(
            src_offset + dst.len() <= src.size,
            "src_offset ({}) + dst len ({}) exceeds device buffer ({})",
            src_offset,
            dst.len(),
            src.size
        );
        let src_ptr = unsafe { (src.ptr as *const u8).add(src_offset) as *const c_void };
        let loc = std::panic::Location::caller();
        let t = std::time::Instant::now();
        let code = unsafe {
            (self.fn_memcpy)(
                dst.as_mut_ptr() as *mut c_void,
                src_ptr,
                dst.len(),
                MemcpyKind::DeviceToHost as c_uint,
            )
        };
        let elapsed = t.elapsed().as_nanos() as u64;
        crate::ffi::launch_counters::memcpy_dtoh::record_bytes(elapsed, dst.len() as u64);
        static DUMP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let dump =
            *DUMP.get_or_init(|| std::env::var("HIPFIRE_DTOH_DUMP").ok().as_deref() == Some("1"));
        if dump {
            eprintln!(
                "dtoh_at bytes={} us={} at {}:{}",
                dst.len(),
                elapsed / 1000,
                loc.file(),
                loc.line()
            );
        }
        self.check(code, "hipMemcpy D2H at offset")
    }

    #[track_caller]
    pub fn memcpy_dtod(
        &self,
        dst: &DeviceBuffer,
        src: &DeviceBuffer,
        size: usize,
    ) -> HipResult<()> {
        crate::copy_census::record(std::panic::Location::caller(), size);
        assert!(size <= dst.size && size <= src.size);
        let loc = std::panic::Location::caller();
        let t = std::time::Instant::now();
        let code = unsafe {
            (self.fn_memcpy)(
                dst.ptr,
                src.ptr as *const c_void,
                size,
                MemcpyKind::DeviceToDevice as c_uint,
            )
        };
        crate::ffi::launch_counters::memcpy_dtod::record(t.elapsed().as_nanos() as u64);
        static DUMP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *DUMP.get_or_init(|| std::env::var("HIPFIRE_MEMCPY_DUMP").ok().as_deref() == Some("1")) {
            eprintln!(
                "memcpy_dtod bytes={} at {}:{}",
                size,
                loc.file(),
                loc.line()
            );
        }
        self.check(code, "hipMemcpy D2D")
    }

    #[track_caller]
    pub fn memset(&self, buf: &DeviceBuffer, value: i32, size: usize) -> HipResult<()> {
        crate::copy_census::record(std::panic::Location::caller(), size);
        assert!(size <= buf.size);
        let loc = std::panic::Location::caller();
        let t = std::time::Instant::now();
        let code = unsafe { (self.fn_memset)(buf.ptr, value, size) };
        let elapsed = t.elapsed().as_nanos() as u64;
        crate::ffi::launch_counters::memset::record_bytes(elapsed, size as u64);
        static DUMP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let dump =
            *DUMP.get_or_init(|| std::env::var("HIPFIRE_MEMSET_DUMP").ok().as_deref() == Some("1"));
        if dump {
            eprintln!(
                "memset bytes={} us={} at {}:{}",
                size,
                elapsed / 1000,
                loc.file(),
                loc.line()
            );
        }
        self.check(code, "hipMemset")
    }

    /// Async memset on a specific stream — does NOT block the host.
    /// Caller must ensure stream-ordering downstream work syncs correctly.
    #[track_caller]
    pub fn memset_async(
        &self,
        buf: &DeviceBuffer,
        value: i32,
        size: usize,
        stream: &Stream,
    ) -> HipResult<()> {
        assert!(size <= buf.size);
        let loc = std::panic::Location::caller();
        let t = std::time::Instant::now();
        let code = unsafe { (self.fn_memset_async)(buf.ptr, value, size, stream.0) };
        let elapsed = t.elapsed().as_nanos() as u64;
        crate::ffi::launch_counters::memset::record_bytes(elapsed, size as u64);
        static DUMP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let dump =
            *DUMP.get_or_init(|| std::env::var("HIPFIRE_MEMSET_DUMP").ok().as_deref() == Some("1"));
        if dump {
            eprintln!(
                "memset_async bytes={} us={} at {}:{}",
                size,
                elapsed / 1000,
                loc.file(),
                loc.line()
            );
        }
        self.check(code, "hipMemsetAsync")
    }

    // ── Streams ─────────────────────────────────────────────────

    pub fn stream_create(&self) -> HipResult<Stream> {
        let mut stream: HipStream = ptr::null_mut();
        let code = unsafe { (self.fn_stream_create)(&mut stream) };
        self.check(code, "hipStreamCreate")?;
        Ok(Stream(stream))
    }

    /// A stream that does NOT synchronize with the legacy null stream
    /// (`hipStreamNonBlocking`), so work on it can overlap null-stream work.
    pub fn stream_create_nonblocking(&self) -> HipResult<Stream> {
        let mut stream: HipStream = ptr::null_mut();
        let code = unsafe { (self.fn_stream_create_with_flags)(&mut stream, 1) };
        self.check(code, "hipStreamCreateWithFlags")?;
        Ok(Stream(stream))
    }

    pub fn stream_synchronize(&self, stream: &Stream) -> HipResult<()> {
        let t = std::time::Instant::now();
        let code = unsafe { (self.fn_stream_synchronize)(stream.0) };
        crate::ffi::launch_counters::stream_sync::record(t.elapsed().as_nanos() as u64);
        self.check(code, "hipStreamSynchronize")
    }

    /// Has every operation queued on `stream` completed? Non-blocking.
    ///
    /// Same contract as [`Self::event_query`]: `Ok(false)` is "still running",
    /// not an error. See that method for why the `hipErrorNotReady` case cannot
    /// go through `check`.
    pub fn stream_query(&self, stream: &Stream) -> HipResult<bool> {
        let code = unsafe { (self.fn_stream_query)(stream.0) };
        match code {
            HIP_SUCCESS => Ok(true),
            HIP_ERROR_NOT_READY => Ok(false),
            other => Err(HipError::from_code(
                other,
                "hipStreamQuery",
                Some(&self.fn_get_error_string),
            )),
        }
    }

    pub fn stream_destroy(&self, stream: Stream) -> HipResult<()> {
        let code = unsafe { (self.fn_stream_destroy)(stream.0) };
        self.check(code, "hipStreamDestroy")
    }

    // ── Modules & Kernels ───────────────────────────────────────

    pub fn module_load(&self, path: &str) -> HipResult<Module> {
        let c_path =
            CString::new(path).map_err(|_| HipError::new(1, "invalid path for module_load"))?;
        let mut module: HipModule = ptr::null_mut();
        let code = unsafe { (self.fn_module_load)(&mut module, c_path.as_ptr()) };
        self.check(code, "hipModuleLoad")?;
        self.track_module(module);
        Ok(Module(module))
    }

    pub fn module_load_data(&self, image: &[u8]) -> HipResult<Module> {
        let mut module: HipModule = ptr::null_mut();
        let code =
            unsafe { (self.fn_module_load_data)(&mut module, image.as_ptr() as *const c_void) };
        self.check(code, "hipModuleLoadData")?;
        self.track_module(module);
        Ok(Module(module))
    }

    pub fn module_get_function(&self, module: &Module, name: &str) -> HipResult<Function> {
        let c_name = CString::new(name)
            .map_err(|_| HipError::new(1, "invalid kernel name for module_get_function"))?;
        let mut func: HipFunction = ptr::null_mut();
        let code = unsafe { (self.fn_module_get_function)(&mut func, module.0, c_name.as_ptr()) };
        self.check(code, "hipModuleGetFunction")?;
        Ok(Function(func))
    }

    /// Launch a kernel on the GPU.
    ///
    /// # Safety
    /// `params` must contain valid pointers to kernel arguments matching the kernel signature.
    pub unsafe fn launch_kernel(
        &self,
        func: &Function,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem: u32,
        stream: Option<&Stream>,
        params: &mut [*mut c_void],
    ) -> HipResult<()> {
        let stream_raw = stream.map_or(ptr::null_mut(), |s| s.0);
        let t = std::time::Instant::now();
        let code = (self.fn_module_launch_kernel)(
            func.0,
            grid[0],
            grid[1],
            grid[2],
            block[0],
            block[1],
            block[2],
            shared_mem,
            stream_raw,
            params.as_mut_ptr(),
            ptr::null_mut(),
        );
        crate::ffi::launch_counters::record(t.elapsed().as_nanos() as u64);
        if code != 0 {
            // `hipModuleLaunchKernel: invalid argument` with no further detail is
            // unattributable: `Function` is an opaque handle carrying no name, so
            // the launch geometry is the only evidence available at this layer —
            // and it is usually the answer, since the common causes are a zero
            // dimension, a block over the 1024-thread limit, or shared memory
            // above the per-block cap.
            return self.check(
                code,
                &format!(
                    "hipModuleLaunchKernel (grid={}x{}x{} block={}x{}x{} threads/block={} shared={}B params={})",
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    block[0] as u64 * block[1] as u64 * block[2] as u64,
                    shared_mem,
                    params.len(),
                ),
            );
        }
        self.check(code, "hipModuleLaunchKernel")
    }

    /// Cooperative launch (enables `cg::this_grid().sync()` / cross-workgroup grid
    /// sync). The grid must fit the device's resident-workgroup limit for the kernel
    /// (gfx1151: ~160 blocks of 256 threads); size the grid accordingly and
    /// grid-stride inside. `params` is the kernelParams array (no `extra` blob path).
    pub unsafe fn launch_cooperative_kernel(
        &self,
        func: &Function,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem: u32,
        stream: Option<&Stream>,
        params: &mut [*mut c_void],
    ) -> HipResult<()> {
        let stream_raw = stream.map_or(ptr::null_mut(), |s| s.0);
        let t = std::time::Instant::now();
        let code = (self.fn_module_launch_cooperative)(
            func.0,
            grid[0],
            grid[1],
            grid[2],
            block[0],
            block[1],
            block[2],
            shared_mem,
            stream_raw,
            params.as_mut_ptr(),
        );
        crate::ffi::launch_counters::record(t.elapsed().as_nanos() as u64);
        self.check(code, "hipModuleLaunchCooperativeKernel")
    }

    /// Max resident workgroups per multiprocessor for `func` at the given block
    /// size and dynamic shared-memory bytes. Multiply by the multiprocessor
    /// count to size a cooperative grid to the device's residency limit (a
    /// cooperative launch that exceeds it fails with `hipErrorCooperativeLaunchTooLarge`).
    pub fn occupancy_max_active_blocks_per_mp(
        &self,
        func: &Function,
        block_size: u32,
        dyn_shared_mem: usize,
    ) -> HipResult<i32> {
        let mut num_blocks: c_int = 0;
        let code = unsafe {
            (self.fn_occupancy_max_active_blocks)(
                &mut num_blocks,
                func.0,
                block_size as c_int,
                dyn_shared_mem,
            )
        };
        self.check(code, "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor")?;
        Ok(num_blocks as i32)
    }

    /// Launch a kernel using the `extra` path, passing a contiguous kernarg
    /// byte buffer instead of the traditional `void**` pointer-per-arg array.
    ///
    /// This path is REQUIRED for graph capture on gfx1100 / ROCm 6.3: when a
    /// launch is captured into a stream graph via `hipStreamBeginCapture`, the
    /// kernelParams path (`*mut *mut c_void`) only captures pointers, not the
    /// pointed-to values. By the time the graph is replayed, the stack frame
    /// that held those values is gone and the kernel reads garbage. The
    /// `extra` path, on the other hand, hands HIP a single blob pointer +
    /// size, and HIP copies the blob contents into the kernel node at capture
    /// time.
    ///
    /// The caller owns the `kernarg_blob` slice and is responsible for keeping
    /// it alive for the lifetime of any graph that captured this launch. For
    /// one-shot launches (no capture) the blob may be stack-local.
    ///
    /// Layout contract: `kernarg_blob` must be the kernel's full kernarg
    /// struct, laid out with natural alignment per field (matching the way
    /// hipcc emits the kernel's argument ABI). Total blob size is passed
    /// alongside the pointer via HIP_LAUNCH_PARAM_BUFFER_SIZE.
    ///
    /// # Safety
    /// `kernarg_blob` must have layout + size matching the kernel signature,
    /// and all contained pointers must be valid GPU addresses.
    pub unsafe fn launch_kernel_blob(
        &self,
        func: &Function,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem: u32,
        stream: Option<&Stream>,
        kernarg_blob: &mut [u8],
    ) -> HipResult<()> {
        // HIP `extra` mode sentinel constants (from hip_runtime.h):
        //   HIP_LAUNCH_PARAM_BUFFER_POINTER = 0x01
        //   HIP_LAUNCH_PARAM_BUFFER_SIZE    = 0x02
        //   HIP_LAUNCH_PARAM_END            = 0x03
        // The `extra` array alternates sentinel, value pointer, ..., END.
        let mut blob_size: usize = kernarg_blob.len();
        let blob_ptr: *mut c_void = kernarg_blob.as_mut_ptr() as *mut c_void;
        let size_ptr: *mut c_void = (&mut blob_size as *mut usize) as *mut c_void;
        let mut extra: [*mut c_void; 5] = [
            0x01 as *mut c_void, // HIP_LAUNCH_PARAM_BUFFER_POINTER
            blob_ptr,            // → persistent kernarg blob
            0x02 as *mut c_void, // HIP_LAUNCH_PARAM_BUFFER_SIZE
            size_ptr,            // → &blob_size (must live across the call)
            0x03 as *mut c_void, // HIP_LAUNCH_PARAM_END
        ];

        let stream_raw = stream.map_or(ptr::null_mut(), |s| s.0);
        let t = std::time::Instant::now();
        let code = (self.fn_module_launch_kernel)(
            func.0,
            grid[0],
            grid[1],
            grid[2],
            block[0],
            block[1],
            block[2],
            shared_mem,
            stream_raw,
            ptr::null_mut(), // kernelParams = null (we use extra)
            extra.as_mut_ptr(),
        );
        crate::ffi::launch_counters::record(t.elapsed().as_nanos() as u64);
        self.check(code, "hipModuleLaunchKernel(extra blob)")
    }

    // ── Events ──────────────────────────────────────────────────

    pub fn event_create(&self) -> HipResult<Event> {
        let mut event: HipEvent = ptr::null_mut();
        let code = unsafe { (self.fn_event_create)(&mut event) };
        self.check(code, "hipEventCreate")?;
        Ok(Event(event))
    }

    pub fn event_record(&self, event: &Event, stream: Option<&Stream>) -> HipResult<()> {
        let stream_raw = stream.map_or(ptr::null_mut(), |s| s.0);
        let code = unsafe { (self.fn_event_record)(event.0, stream_raw) };
        self.check(code, "hipEventRecord")
    }

    pub fn event_synchronize(&self, event: &Event) -> HipResult<()> {
        let t = std::time::Instant::now();
        let code = unsafe { (self.fn_event_synchronize)(event.0) };
        crate::ffi::launch_counters::event_sync::record(t.elapsed().as_nanos() as u64);
        self.check(code, "hipEventSynchronize")
    }

    /// Has `event` completed? Non-blocking.
    ///
    /// `Ok(false)` means "not yet" and is the normal answer, NOT a failure:
    /// `hipEventQuery` reports an outstanding event as `hipErrorNotReady`, so
    /// routing that through [`Self::check`] like every other entry point would
    /// turn the expected case into an `Err` and make the call useless. Only a
    /// third code is a real error.
    ///
    /// This exists so a caller can POLL. `event_synchronize` blocks, which
    /// serialises the pipeline a prefetch is trying to overlap — the v2 daemon
    /// plan lists the absence of a non-blocking query as a hard prerequisite for
    /// real async transfer for exactly that reason.
    pub fn event_query(&self, event: &Event) -> HipResult<bool> {
        let code = unsafe { (self.fn_event_query)(event.0) };
        match code {
            HIP_SUCCESS => Ok(true),
            HIP_ERROR_NOT_READY => Ok(false),
            other => Err(HipError::from_code(
                other,
                "hipEventQuery",
                Some(&self.fn_get_error_string),
            )),
        }
    }

    pub fn event_elapsed_ms(&self, start: &Event, stop: &Event) -> HipResult<f32> {
        let mut ms: f32 = 0.0;
        let code = unsafe { (self.fn_event_elapsed_time)(&mut ms, start.0, stop.0) };
        self.check(code, "hipEventElapsedTime")?;
        Ok(ms)
    }

    pub fn event_destroy(&self, event: Event) -> HipResult<()> {
        let code = unsafe { (self.fn_event_destroy)(event.0) };
        self.check(code, "hipEventDestroy")
    }

    pub fn stream_wait_event(&self, stream: &Stream, event: &Event) -> HipResult<()> {
        let code = unsafe { (self.fn_stream_wait_event)(stream.0, event.0, 0) };
        self.check(code, "hipStreamWaitEvent")
    }

    // ── Error query ─────────────────────────────────────────────

    pub fn last_error(&self) -> u32 {
        unsafe { (self.fn_get_last_error)() }
    }

    // ── Async memory ops ────────────────────────────────────────

    pub fn memcpy_htod_async(
        &self,
        dst: &DeviceBuffer,
        src: &[u8],
        stream: &Stream,
    ) -> HipResult<()> {
        assert!(src.len() <= dst.size);
        let code = unsafe {
            (self.fn_memcpy_async)(
                dst.ptr,
                src.as_ptr() as *const c_void,
                src.len(),
                MemcpyKind::HostToDevice as c_uint,
                stream.0,
            )
        };
        self.check(code, "hipMemcpyAsync H2D")
    }

    pub fn memcpy_dtoh_async(
        &self,
        dst: &mut [u8],
        src: &DeviceBuffer,
        stream: &Stream,
    ) -> HipResult<()> {
        assert!(dst.len() <= src.size);
        let code = unsafe {
            (self.fn_memcpy_async)(
                dst.as_mut_ptr() as *mut c_void,
                src.ptr as *const c_void,
                dst.len(),
                MemcpyKind::DeviceToHost as c_uint,
                stream.0,
            )
        };
        self.check(code, "hipMemcpyAsync D2H")
    }

    /// Async D→D copy with optional offsets on both sides. Ordered on
    /// `stream` and capturable by hipStreamBeginCapture — use this in
    /// place of sync `memcpy_dtod_at` wherever the copy needs to live
    /// inside a hipGraph.
    pub fn memcpy_dtod_async_at(
        &self,
        dst: &DeviceBuffer,
        dst_offset: usize,
        src: &DeviceBuffer,
        src_offset: usize,
        size: usize,
        stream: &Stream,
    ) -> HipResult<()> {
        assert!(dst_offset + size <= dst.size);
        assert!(src_offset + size <= src.size);
        let dst_ptr = unsafe { (dst.ptr as *mut u8).add(dst_offset) as *mut c_void };
        let src_ptr = unsafe { (src.ptr as *const u8).add(src_offset) as *const c_void };
        let code = unsafe {
            (self.fn_memcpy_async)(
                dst_ptr,
                src_ptr,
                size,
                MemcpyKind::DeviceToDevice as c_uint,
                stream.0,
            )
        };
        self.check(code, "hipMemcpyAsync D2D offset")
    }

    // ── Graph capture & replay ──────────────────────────────────

    /// Begin capturing all operations on `stream` into a graph.
    /// mode=0 is hipStreamCaptureModeGlobal.
    pub fn stream_begin_capture(&self, stream: &Stream, mode: u32) -> HipResult<()> {
        let code = unsafe { (self.fn_stream_begin_capture)(stream.0, mode as c_uint) };
        self.check(code, "hipStreamBeginCapture")
    }

    /// End capture on `stream`, returning the captured graph.
    pub fn stream_end_capture(&self, stream: &Stream) -> HipResult<Graph> {
        let mut graph: HipGraph = ptr::null_mut();
        let code = unsafe { (self.fn_stream_end_capture)(stream.0, &mut graph) };
        self.check(code, "hipStreamEndCapture")?;
        Ok(Graph(graph))
    }

    /// Instantiate an executable graph from a captured graph.
    pub fn graph_instantiate(&self, graph: &Graph) -> HipResult<GraphExec> {
        let mut exec: HipGraphExec = ptr::null_mut();
        let code = unsafe {
            (self.fn_graph_instantiate)(&mut exec, graph.0, ptr::null_mut(), ptr::null_mut(), 0)
        };
        self.check(code, "hipGraphInstantiate")?;
        Ok(GraphExec(exec))
    }

    /// Launch an executable graph on `stream`.
    pub fn graph_launch(&self, exec: &GraphExec, stream: &Stream) -> HipResult<()> {
        let t = std::time::Instant::now();
        let code = unsafe { (self.fn_graph_launch)(exec.0, stream.0) };
        crate::ffi::launch_counters::graph_launch::record(t.elapsed().as_nanos() as u64);
        self.check(code, "hipGraphLaunch")
    }

    pub fn graph_exec_destroy(&self, exec: GraphExec) -> HipResult<()> {
        let code = unsafe { (self.fn_graph_exec_destroy)(exec.0) };
        self.check(code, "hipGraphExecDestroy")
    }

    pub fn graph_destroy(&self, graph: Graph) -> HipResult<()> {
        let code = unsafe { (self.fn_graph_destroy)(graph.0) };
        self.check(code, "hipGraphDestroy")
    }

    /// Write a 32-bit value to a device address on the stream.
    /// The write is ordered with respect to other operations on the stream.
    /// Graph-safe: can be used before hipGraphLaunch to update device state
    /// that captured kernels will read (e.g., position buffers).
    pub fn stream_write_value32(
        &self,
        stream: &Stream,
        ptr: &DeviceBuffer,
        value: u32,
        flags: u32,
    ) -> HipResult<()> {
        let code = unsafe { (self.fn_stream_write_value32)(stream.0, ptr.as_ptr(), value, flags) };
        self.check(code, "hipStreamWriteValue32")
    }

    pub fn device_synchronize(&self) -> HipResult<()> {
        let t = std::time::Instant::now();
        let code = unsafe { (self.fn_device_synchronize)() };
        crate::ffi::launch_counters::device_sync::record(t.elapsed().as_nanos() as u64);
        self.check(code, "hipDeviceSynchronize")
    }

    /// Get GPU architecture string (e.g., "gfx1010", "gfx1030", "gfx1100").
    /// Allocates a large buffer for hipDeviceProp_t, reads gcnArchName from offset 0.
    pub fn get_arch(&self, device_id: i32) -> HipResult<String> {
        let mut buf = vec![0u8; 1024]; // hipDeviceProp_t varies by ROCm version, 1024 is safe
        let code = unsafe { (self.fn_get_device_properties)(buf.as_mut_ptr(), device_id as c_int) };
        self.check(code, "hipGetDeviceProperties")?;
        // gcnArchName is a null-terminated C string at the start of the struct
        // Actually it's at a fixed offset. On ROCm 5/6, gcnArchName is at offset 500+.
        // Safer: search for "gfx" in the buffer.
        let s = String::from_utf8_lossy(&buf);
        if let Some(pos) = s.find("gfx") {
            let arch_str = &s[pos..];
            let end = arch_str
                .find(|c: char| c == '\0' || c == ':' || c == ' ')
                .unwrap_or(arch_str.len());
            Ok(arch_str[..end].to_string())
        } else {
            // Fallback: read as null-terminated string from known offsets
            // gcnArchName is typically at offset 0 in older ROCm or at a named field
            let cstr = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr() as *const c_char) };
            let name = cstr.to_string_lossy().to_string();
            if name.starts_with("gfx") {
                let end = name.find(':').unwrap_or(name.len());
                Ok(name[..end].to_string())
            } else {
                Ok("unknown".to_string())
            }
        }
    }

    /// Query a HIP device attribute by enum ID. See `hipDeviceAttribute_t` in
    /// `hip_runtime_api.h` for valid IDs. Used by the profiler to read CU count
    /// when sysfs/KFD is unavailable (Windows, restricted containers).
    pub fn get_device_attribute(&self, attr_id: i32, device_id: i32) -> HipResult<i32> {
        let mut value: c_int = 0;
        let code = unsafe {
            (self.fn_get_device_attribute)(&mut value, attr_id as c_int, device_id as c_int)
        };
        self.check(code, "hipDeviceGetAttribute")?;
        Ok(value as i32)
    }

    /// True when HIP reports the device as an integrated GPU. For hipfire's
    /// loader policy this is the practical UMA signal: CPU and GPU memory draw
    /// from the same physical pool, so file-backed mmap/page-cache pressure and
    /// allocation granularity matter differently than on a discrete card.
    pub fn is_integrated_device(&self, device_id: i32) -> HipResult<bool> {
        Ok(self.get_device_attribute(HIP_DEVICE_ATTRIBUTE_INTEGRATED, device_id)? != 0)
    }

    /// Number of multiprocessors (compute units) on the device. Multiply by the
    /// per-MP occupancy of a kernel to size a cooperative grid to the residency
    /// limit (gfx1151: 20 CUs).
    pub fn multiprocessor_count(&self, device_id: i32) -> HipResult<i32> {
        self.get_device_attribute(HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device_id)
    }

    /// Get VRAM info: (free_bytes, total_bytes).
    pub fn get_vram_info(&self) -> HipResult<(usize, usize)> {
        let mut free: usize = 0;
        let mut total: usize = 0;
        let code = unsafe { (self.fn_mem_get_info)(&mut free, &mut total) };
        self.check(code, "hipMemGetInfo")?;
        Ok((free, total))
    }
}

// ── Handle wrappers ─────────────────────────────────────────────

/// GPU stream handle.
pub struct Stream(HipStream);
unsafe impl Send for Stream {}

impl Stream {
    /// Null/default HIP stream wrapper. Useful for APIs that accept a stream
    /// handle but where callers deliberately want default-stream semantics.
    pub fn null() -> Self {
        Self(ptr::null_mut())
    }

    /// Alias for `as_raw` used by TP/RCCL collective callers that hand a raw
    /// stream pointer to `ncclAllReduce`.
    pub fn raw_ptr(&self) -> *mut c_void {
        self.0
    }
}

/// A GPU device pointer backed by an imported external dma-buf (via the HIP external-memory
/// API — see [`HipRuntime::import_dmabuf`]). Owns the `hipExternalMemory_t`; drop frees the
/// mapping and destroys the object. Use [`Self::as_ptr`] for kernel dispatch.
pub struct ImportedBuffer {
    ptr: *mut c_void,
    size: usize,
    ext_mem: *mut c_void,
    fn_free: unsafe extern "C" fn(*mut c_void) -> u32,
    fn_destroy: HipDestroyExtMemFn,
}

// The pages are shared physical memory; the handle is an owned import.
unsafe impl Send for ImportedBuffer {}

impl ImportedBuffer {
    /// The GPU device pointer (kernels compute on it directly).
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }
    pub fn size(&self) -> usize {
        self.size
    }
}

impl Drop for ImportedBuffer {
    fn drop(&mut self) {
        // Free the mapped buffer, then destroy the external-memory object (CUDA/HIP order).
        unsafe {
            (self.fn_free)(self.ptr);
            (self.fn_destroy)(self.ext_mem);
        }
    }
}

/// HIP page-locked host allocation.
pub struct HostBuffer {
    ptr: *mut c_void,
    size: usize,
    host_free: HipHostFreeFn,
}

impl HostBuffer {
    pub fn size(&self) -> usize {
        self.size
    }

    pub fn as_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr
    }

    /// # Safety
    /// Caller must ensure no GPU operation is concurrently reading this host
    /// allocation while the returned slice is mutated.
    pub unsafe fn as_mut_slice(&mut self) -> &mut [u8] {
        std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.size)
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.size) }
    }

    /// Alias for `as_mut_ptr` used by the TP/RCCL collective callers (which take
    /// a raw pointer to hand to `ncclAllReduce`).
    pub fn raw_ptr(&self) -> *mut c_void {
        self.ptr
    }
}

unsafe impl Send for HostBuffer {}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = unsafe { (self.host_free)(self.ptr) };
            self.ptr = ptr::null_mut();
            self.size = 0;
        }
    }
}

/// Loaded GPU module (compiled kernels).
pub struct Module(HipModule);
unsafe impl Send for Module {}

/// Handle to a specific kernel function within a module.
pub struct Function(HipFunction);
unsafe impl Send for Function {}

/// GPU event for timing.
pub struct Event(HipEvent);
unsafe impl Send for Event {}

/// Captured GPU operation graph.
pub struct Graph(HipGraph);
unsafe impl Send for Graph {}

/// Executable (instantiated) graph ready for replay.
pub struct GraphExec(HipGraphExec);
unsafe impl Send for GraphExec {}

/// Device-allocation accounting for `HIPFIRE_ALLOC_REPORT=1`.
///
/// Lives at `hipMalloc` rather than in `GpuPool` because the pool is NOT the
/// choke point: a 35B MoE load routes only 2.04 GiB of scratch through
/// `alloc_tensor` while consuming 63 GiB, so a pool-level histogram measures
/// the wrong layer entirely. Every device byte passes through here.
///
/// Off by default -- the Mutex is not something to take per allocation for a
/// diagnostic nobody is reading.
pub mod alloc_stats {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    pub fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("HIPFIRE_ALLOC_REPORT").as_deref() == Ok("1"))
    }

    #[allow(clippy::type_complexity)]
    fn hist() -> &'static Mutex<(usize, HashMap<usize, (usize, usize)>)> {
        static H: OnceLock<Mutex<(usize, HashMap<usize, (usize, usize)>)>> = OnceLock::new();
        H.get_or_init(|| Mutex::new((0, HashMap::new())))
    }

    /// Record one successful device allocation of `size` bytes.
    pub fn record(size: usize) {
        if !enabled() {
            return;
        }
        if let Ok(mut h) = hist().lock() {
            h.0 += size;
            let e = h.1.entry(size).or_insert((0, 0));
            e.0 += 1;
            e.1 += size;
        }
    }

    /// Breakdown of device allocations, largest aggregate first.
    pub fn report(top_n: usize) -> String {
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        let Ok(h) = hist().lock() else {
            return "alloc report: lock poisoned".to_string();
        };
        let mut rows: Vec<(usize, usize, usize)> =
            h.1.iter().map(|(s, (c, b))| (*b, *s, *c)).collect();
        rows.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let n_calls: usize = rows.iter().map(|r| r.2).sum();
        let mut out = format!(
            "hipMalloc: {:.2} GiB across {} allocations, {} distinct sizes",
            gib(h.0),
            n_calls,
            rows.len()
        );
        for (bytes, size, count) in rows.into_iter().take(top_n) {
            out.push_str(&format!(
                "\n  {:>8.2} GiB  {:>8} x {:>12} B",
                gib(bytes),
                count,
                size
            ));
        }
        out
    }
}
