//! Apple Objective-C / Metal framework interop runtime (macOS/iOS only).
//!
//! Only compiled and linked when a GPU backend feature (`vulkan` or `wgpu`) is enabled so
//! `--no-default-features` avoids linking `Foundation`, `Metal`, and `libobjc`.

use super::{
    DEFAULT_METAL_MAX_THREADS_PER_THREADGROUP, DEFAULT_METAL_THREAD_EXECUTION_WIDTH,
    MetalBinaryArchive, MetalComputeKernel, MetalObjectsExport, MtlBufferBinding, MtlBufferHandle,
    MtlCommandBufferHandle, MtlCommandQueueHandle, MtlDeviceHandle,
};

#[cfg(target_arch = "aarch64")]
type ObjcBool = bool;
#[cfg(not(target_arch = "aarch64"))]
type ObjcBool = core::ffi::c_schar;

#[cfg(target_arch = "aarch64")]
const fn objc_bool_is_true(val: ObjcBool) -> bool {
    val
}

#[cfg(not(target_arch = "aarch64"))]
const fn objc_bool_is_true(val: ObjcBool) -> bool {
    val != 0
}

/// `MTLGPUFamilyApple7` (`1007` — Apple M1 / A14 and all newer Apple Silicon GPUs).
const MTL_GPU_FAMILY_APPLE7: isize = 1007;
/// `MTLGPUFamilyMac2` (`2002` — macOS Metal 2.3+ `simdgroup_matrix`-capable tier).
const MTL_GPU_FAMILY_MAC2: isize = 2002;
/// `MTLCommandBufferStatusCompleted` (`4`).
const MTL_CMD_BUF_STATUS_COMPLETED: usize = 4;
/// `MTLCommandBufferStatusError` (`5`).
const MTL_CMD_BUF_STATUS_ERROR: usize = 5;
/// `MTLBarrierScopeBuffers` (`1 << 0`).
const MTL_BARRIER_SCOPE_BUFFERS: usize = 1;
/// `MTLResourceStorageModeShared` (`0 << 4`).
const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;
/// `MTLPipelineOptionNone` (`0`).
const MTL_PIPELINE_OPTION_NONE: usize = 0;
/// Fallback host page alignment (`16 KiB` Apple Silicon page size) if `vm_page_size` is zero.
const FALLBACK_APPLE_PAGE_SIZE: usize = 16_384;

type MsgSendU64 = unsafe extern "C" fn(*mut core::ffi::c_void, *mut core::ffi::c_void) -> u64;

pub(crate) fn query_system_default_working_set_bytes() -> Option<u64> {
    static CACHED_SYSTEM_WORKING_SET: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CACHED_SYSTEM_WORKING_SET.get_or_init(|| {
        let pool = AutoreleasePoolGuard::push();
        let sels = MetalSelectors::get();
        // SAFETY: `MTLCreateSystemDefaultDevice` is thread-safe and returns a +1 retained `id<MTLDevice>` or null.
        let dev = unsafe { MTLCreateSystemDefaultDevice() };
        if dev.is_null() {
            drop(pool);
            return None;
        }
        // SAFETY: `objc_msgSend` is cast to the exact `uint64_t (id, SEL)` ABI for `recommendedMaxWorkingSetSize`.
        let send: MsgSendU64 = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
        let sel = sels.recommended_max_working_set_size.as_raw();
        // SAFETY: `dev` is a non-null `id<MTLDevice>` instance.
        let bytes = unsafe { send(dev, sel) };
        // SAFETY: `MTLCreateSystemDefaultDevice` returns a +1 retained object (`Create` rule).
        unsafe { objc_release(dev) };
        drop(pool);
        (bytes > 0).then_some(bytes)
    })
}

pub(crate) fn query_device_working_set_bytes(mtl_device: MtlDeviceHandle) -> Option<u64> {
    if mtl_device.is_null() {
        return None;
    }
    let selectors = MetalSelectors::get();
    // SAFETY: `objc_msgSend` is cast to the exact `uint64_t (id, SEL)` ABI for `recommendedMaxWorkingSetSize`.
    let send: MsgSendU64 = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    let dev_raw = mtl_device.as_raw();
    let sel = selectors.recommended_max_working_set_size.as_raw();
    // SAFETY: `mtl_device` is a non-null `id<MTLDevice>` instance.
    let bytes = unsafe { send(dev_raw, sel) };
    (bytes > 0).then_some(bytes)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MtlSize {
    width: usize,
    height: usize,
    depth: usize,
}

#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> *mut core::ffi::c_void;
}

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_getClass(name: *const core::ffi::c_char) -> *mut core::ffi::c_void;
    fn sel_registerName(name: *const core::ffi::c_char) -> *mut core::ffi::c_void;
    fn objc_autoreleasePoolPush() -> *mut core::ffi::c_void;
    fn objc_autoreleasePoolPop(pool: *mut core::ffi::c_void);
    fn objc_msgSend();
}

struct AutoreleasePoolGuard(*mut core::ffi::c_void);

impl AutoreleasePoolGuard {
    fn push() -> Self {
        // SAFETY: `objc_autoreleasePoolPush` creates a thread-local Objective-C autorelease pool token.
        let pool = unsafe { objc_autoreleasePoolPush() };
        Self(pool)
    }
}

impl Drop for AutoreleasePoolGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0` is the matching autorelease pool token pushed on the current thread.
        unsafe { objc_autoreleasePoolPop(self.0) };
    }
}

#[derive(Clone, Copy)]
#[repr(transparent)]
struct ObjcStaticPtr(*mut core::ffi::c_void);

// SAFETY: Registered Objective-C `Class` and interned `SEL` pointers are process-global and immutable across threads.
unsafe impl Send for ObjcStaticPtr {}
// SAFETY: Registered Objective-C `Class` and interned `SEL` pointers are process-global and immutable across threads.
unsafe impl Sync for ObjcStaticPtr {}

impl ObjcStaticPtr {
    const fn as_raw(self) -> *mut core::ffi::c_void {
        self.0
    }
}

fn register_objc_sel(name: &core::ffi::CStr) -> ObjcStaticPtr {
    let ptr = name.as_ptr();
    // SAFETY: `ptr` points to a static null-terminated C string literal, and `sel_registerName` is thread-safe.
    let sel = unsafe { sel_registerName(ptr) };
    ObjcStaticPtr(sel)
}

fn lookup_objc_class(name: &core::ffi::CStr) -> ObjcStaticPtr {
    let ptr = name.as_ptr();
    // SAFETY: `ptr` points to a static null-terminated C string literal, and `objc_getClass` is thread-safe.
    let cls = unsafe { objc_getClass(ptr) };
    ObjcStaticPtr(cls)
}

#[link(name = "System")]
unsafe extern "C" {
    static vm_page_size: usize;
    fn dispatch_data_create(
        buffer: *const core::ffi::c_void,
        size: usize,
        queue: *mut core::ffi::c_void,
        destructor: *mut core::ffi::c_void,
    ) -> *mut core::ffi::c_void;
    fn dispatch_release(object: *mut core::ffi::c_void);
}

struct MetalSelectors {
    ns_string_cls: ObjcStaticPtr,
    ns_url_cls: ObjcStaticPtr,
    ns_array_cls: ObjcStaticPtr,
    ns_process_info_cls: ObjcStaticPtr,
    mtl_compute_pso_desc_cls: ObjcStaticPtr,
    mtl_binary_archive_desc_cls: ObjcStaticPtr,
    alloc: ObjcStaticPtr,
    init: ObjcStaticPtr,
    process_info: ObjcStaticPtr,
    operating_system_version_string: ObjcStaticPtr,
    release: ObjcStaticPtr,
    responds_to_selector: ObjcStaticPtr,
    supports_family: ObjcStaticPtr,
    localized_description: ObjcStaticPtr,
    utf8_string: ObjcStaticPtr,
    string_with_utf8_string: ObjcStaticPtr,
    file_url_with_path: ObjcStaticPtr,
    array_with_object: ObjcStaticPtr,
    new_library_with_source: ObjcStaticPtr,
    new_library_with_data: ObjcStaticPtr,
    new_function_with_name: ObjcStaticPtr,
    new_compute_pso: ObjcStaticPtr,
    new_compute_pso_with_desc: ObjcStaticPtr,
    set_compute_function: ObjcStaticPtr,
    set_binary_archives: ObjcStaticPtr,
    new_binary_archive_with_desc: ObjcStaticPtr,
    set_url: ObjcStaticPtr,
    add_compute_pso_fns: ObjcStaticPtr,
    serialize_to_url: ObjcStaticPtr,
    max_total_threads_per_tg: ObjcStaticPtr,
    thread_execution_width: ObjcStaticPtr,
    new_buffer_no_copy: ObjcStaticPtr,
    recommended_max_working_set_size: ObjcStaticPtr,
    command_buffer: ObjcStaticPtr,
    compute_command_encoder: ObjcStaticPtr,
    set_compute_pso: ObjcStaticPtr,
    set_buffer: ObjcStaticPtr,
    set_bytes: ObjcStaticPtr,
    dispatch_threadgroups: ObjcStaticPtr,
    memory_barrier_with_scope: ObjcStaticPtr,
    end_encoding: ObjcStaticPtr,
    commit: ObjcStaticPtr,
    wait_until_completed: ObjcStaticPtr,
    status: ObjcStaticPtr,
    error: ObjcStaticPtr,
}

impl MetalSelectors {
    fn get() -> &'static Self {
        static METAL_SELECTORS: std::sync::OnceLock<MetalSelectors> = std::sync::OnceLock::new();
        METAL_SELECTORS.get_or_init(|| Self {
            ns_string_cls: lookup_objc_class(c"NSString"),
            ns_url_cls: lookup_objc_class(c"NSURL"),
            ns_array_cls: lookup_objc_class(c"NSArray"),
            ns_process_info_cls: lookup_objc_class(c"NSProcessInfo"),
            mtl_compute_pso_desc_cls: lookup_objc_class(c"MTLComputePipelineDescriptor"),
            mtl_binary_archive_desc_cls: lookup_objc_class(c"MTLBinaryArchiveDescriptor"),
            alloc: register_objc_sel(c"alloc"),
            init: register_objc_sel(c"init"),
            process_info: register_objc_sel(c"processInfo"),
            operating_system_version_string: register_objc_sel(c"operatingSystemVersionString"),
            release: register_objc_sel(c"release"),
            responds_to_selector: register_objc_sel(c"respondsToSelector:"),
            supports_family: register_objc_sel(c"supportsFamily:"),
            localized_description: register_objc_sel(c"localizedDescription"),
            utf8_string: register_objc_sel(c"UTF8String"),
            string_with_utf8_string: register_objc_sel(c"stringWithUTF8String:"),
            file_url_with_path: register_objc_sel(c"fileURLWithPath:"),
            array_with_object: register_objc_sel(c"arrayWithObject:"),
            new_library_with_source: register_objc_sel(c"newLibraryWithSource:options:error:"),
            new_library_with_data: register_objc_sel(c"newLibraryWithData:error:"),
            new_function_with_name: register_objc_sel(c"newFunctionWithName:"),
            new_compute_pso: register_objc_sel(c"newComputePipelineStateWithFunction:error:"),
            new_compute_pso_with_desc: register_objc_sel(
                c"newComputePipelineStateWithDescriptor:options:reflection:error:",
            ),
            set_compute_function: register_objc_sel(c"setComputeFunction:"),
            set_binary_archives: register_objc_sel(c"setBinaryArchives:"),
            new_binary_archive_with_desc: register_objc_sel(
                c"newBinaryArchiveWithDescriptor:error:",
            ),
            set_url: register_objc_sel(c"setUrl:"),
            add_compute_pso_fns: register_objc_sel(
                c"addComputePipelineFunctionsWithDescriptor:error:",
            ),
            serialize_to_url: register_objc_sel(c"serializeToURL:error:"),
            max_total_threads_per_tg: register_objc_sel(c"maxTotalThreadsPerThreadgroup"),
            thread_execution_width: register_objc_sel(c"threadExecutionWidth"),
            new_buffer_no_copy: register_objc_sel(
                c"newBufferWithBytesNoCopy:length:options:deallocator:",
            ),
            recommended_max_working_set_size: register_objc_sel(c"recommendedMaxWorkingSetSize"),
            command_buffer: register_objc_sel(c"commandBuffer"),
            compute_command_encoder: register_objc_sel(c"computeCommandEncoder"),
            set_compute_pso: register_objc_sel(c"setComputePipelineState:"),
            set_buffer: register_objc_sel(c"setBuffer:offset:atIndex:"),
            set_bytes: register_objc_sel(c"setBytes:length:atIndex:"),
            dispatch_threadgroups: register_objc_sel(
                c"dispatchThreadgroups:threadsPerThreadgroup:",
            ),
            memory_barrier_with_scope: register_objc_sel(c"memoryBarrierWithScope:"),
            end_encoding: register_objc_sel(c"endEncoding"),
            commit: register_objc_sel(c"commit"),
            wait_until_completed: register_objc_sel(c"waitUntilCompleted"),
            status: register_objc_sel(c"status"),
            error: register_objc_sel(c"error"),
        })
    }
}

type ObjcPtr = *mut core::ffi::c_void;
type MsgSendVoid = unsafe extern "C" fn(ObjcPtr, ObjcPtr);
type MsgSendId = unsafe extern "C" fn(ObjcPtr, ObjcPtr) -> ObjcPtr;
type MsgSendCStr = unsafe extern "C" fn(ObjcPtr, ObjcPtr) -> *const core::ffi::c_char;
type MsgSendStr = unsafe extern "C" fn(ObjcPtr, ObjcPtr, *const core::ffi::c_char) -> ObjcPtr;
type MsgSendNewLib =
    unsafe extern "C" fn(ObjcPtr, ObjcPtr, ObjcPtr, ObjcPtr, *mut ObjcPtr) -> ObjcPtr;
type MsgSendNewFn = unsafe extern "C" fn(ObjcPtr, ObjcPtr, ObjcPtr) -> ObjcPtr;
type MsgSendNewPso = unsafe extern "C" fn(ObjcPtr, ObjcPtr, ObjcPtr, *mut ObjcPtr) -> ObjcPtr;
type MsgSendSetPso = unsafe extern "C" fn(ObjcPtr, ObjcPtr, ObjcPtr);
type MsgSendSetBuf = unsafe extern "C" fn(ObjcPtr, ObjcPtr, ObjcPtr, usize, usize);
type MsgSendSetBytes =
    unsafe extern "C" fn(ObjcPtr, ObjcPtr, *const core::ffi::c_void, usize, usize);
type MsgSendDispatch = unsafe extern "C" fn(ObjcPtr, ObjcPtr, MtlSize, MtlSize);
type MsgSendUsize = unsafe extern "C" fn(ObjcPtr, ObjcPtr) -> usize;
type MsgSendBoolPtr = unsafe extern "C" fn(ObjcPtr, ObjcPtr, ObjcPtr) -> ObjcBool;
type MsgSendBoolIsize = unsafe extern "C" fn(ObjcPtr, ObjcPtr, isize) -> ObjcBool;
type MsgSendBoolIdErr = unsafe extern "C" fn(ObjcPtr, ObjcPtr, ObjcPtr, *mut ObjcPtr) -> ObjcBool;
type MsgSendNewPsoDesc =
    unsafe extern "C" fn(ObjcPtr, ObjcPtr, ObjcPtr, usize, ObjcPtr, *mut ObjcPtr) -> ObjcPtr;
type MsgSendNewBufNoCopy =
    unsafe extern "C" fn(ObjcPtr, ObjcPtr, ObjcPtr, usize, usize, ObjcPtr) -> ObjcPtr;
type MsgSendBarrier = unsafe extern "C" fn(ObjcPtr, ObjcPtr, usize);

pub(crate) fn query_device_supports_simdgroup_matrix(mtl_device: MtlDeviceHandle) -> bool {
    if mtl_device.is_null() {
        return false;
    }
    let sels = MetalSelectors::get();
    let dev = mtl_device.as_raw();
    // SAFETY: `objc_msgSend` cast matches `BOOL (id, SEL, SEL)` for `-respondsToSelector:`.
    let send_responds: MsgSendBoolPtr = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `dev` is a valid non-null `id<MTLDevice>`.
    let has_sel = unsafe {
        objc_bool_is_true(send_responds(
            dev,
            sels.responds_to_selector.as_raw(),
            sels.supports_family.as_raw(),
        ))
    };
    if !has_sel {
        return false;
    }
    // SAFETY: `objc_msgSend` cast matches `BOOL (id, SEL, MTLGPUFamily)` for `-supportsFamily:`.
    let send_family: MsgSendBoolIsize = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    let sel_family = sels.supports_family.as_raw();
    // SAFETY: `dev` confirmed support for `-supportsFamily:` above (`MTLGPUFamilyApple7`).
    let has_apple7 =
        objc_bool_is_true(unsafe { send_family(dev, sel_family, MTL_GPU_FAMILY_APPLE7) });
    if has_apple7 {
        return true;
    }
    // SAFETY: `dev` confirmed support for `-supportsFamily:` above (`MTLGPUFamilyMac2`).
    objc_bool_is_true(unsafe { send_family(dev, sel_family, MTL_GPU_FAMILY_MAC2) })
}

fn make_nsstring(sels: &MetalSelectors, cstr: &core::ffi::CStr) -> *mut core::ffi::c_void {
    let cls = sels.ns_string_cls.as_raw();
    if cls.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: `objc_msgSend` cast matches `id (Class, SEL, const char*)`.
    let send_str: MsgSendStr = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `cstr` is a valid null-terminated UTF-8 string.
    unsafe { send_str(cls, sels.string_with_utf8_string.as_raw(), cstr.as_ptr()) }
}

fn alloc_init_objc(sels: &MetalSelectors, cls: *mut core::ffi::c_void) -> *mut core::ffi::c_void {
    if cls.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: `objc_msgSend` cast matches `id (id, SEL)` for `+alloc` and `-init`.
    let send_id: MsgSendId = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `cls` is a non-null Objective-C class supporting `+alloc` / `-init`.
    let raw = unsafe { send_id(cls, sels.alloc.as_raw()) };
    if raw.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: Consumes `+alloc` into a +1 initialized instance.
    unsafe { send_id(raw, sels.init.as_raw()) }
}

fn make_file_nsurl(
    sels: &MetalSelectors,
    path: &std::path::Path,
) -> Option<*mut core::ffi::c_void> {
    if sels.ns_url_cls.as_raw().is_null() {
        return None;
    }
    let cstr = match std::ffi::CString::new(path.to_str()?) {
        Ok(val) => val,
        Err(err) => {
            tracing::debug!(error = %err, "NSURL path contained interior NUL byte");
            return None;
        }
    };
    let ns_path = make_nsstring(sels, &cstr);
    if ns_path.is_null() {
        return None;
    }
    // SAFETY: `objc_msgSend` cast matches `id (Class, SEL, NSString*)`.
    let send_url: MsgSendNewFn = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `ns_path` is a valid `NSString*` and `NSURL` responds to `+fileURLWithPath:`.
    let url = unsafe {
        send_url(
            sels.ns_url_cls.as_raw(),
            sels.file_url_with_path.as_raw(),
            ns_path,
        )
    };
    (!url.is_null()).then_some(url)
}

fn unique_archive_scratch_path(tag: &str) -> std::path::PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let pid = std::process::id();
    std::env::temp_dir().join(format!("gpu_compute_mtba_{tag}_{pid}_{seq}.metallib"))
}

pub(crate) fn create_binary_archive_apple(
    device: MtlDeviceHandle,
    initial_bytes: Option<&[u8]>,
) -> Option<*mut core::ffi::c_void> {
    if device.is_null() {
        return None;
    }
    let pool = AutoreleasePoolGuard::push();
    let sels = MetalSelectors::get();
    let desc_cls = sels.mtl_binary_archive_desc_cls.as_raw();
    if desc_cls.is_null() {
        drop(pool);
        return None;
    }
    let dev_raw = device.as_raw();
    // SAFETY: `objc_msgSend` cast matches `BOOL (id, SEL, SEL)`.
    let send_responds: MsgSendBoolPtr = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `dev_raw` is a valid non-null `id<MTLDevice>`.
    let supported = unsafe {
        objc_bool_is_true(send_responds(
            dev_raw,
            sels.responds_to_selector.as_raw(),
            sels.new_binary_archive_with_desc.as_raw(),
        ))
    };
    if !supported {
        drop(pool);
        return None;
    }
    // SAFETY: `objc_msgSend` cast matches `void (id, SEL, id)` for `-setUrl:`.
    let send_set_id: MsgSendSetPso = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `objc_msgSend` cast matches `id (id, SEL, id, NSError**)`.
    let send_new_arch: MsgSendNewPso = unsafe { core::mem::transmute(objc_msgSend as *const ()) };

    let mut staged_path: Option<std::path::PathBuf> = None;
    if let Some(payload) =
        initial_bytes.filter(|b| super::binary_archive::validate_metallib_magic(b))
    {
        let tmp = unique_archive_scratch_path("load");
        match std::fs::write(&tmp, payload) {
            Ok(()) => staged_path = Some(tmp),
            Err(err) => {
                tracing::debug!(error = %err, "failed staging initial MTLBinaryArchive bytes; starting empty");
            }
        }
    }

    let open_with_path = |path_opt: Option<&std::path::Path>| -> *mut core::ffi::c_void {
        let desc = alloc_init_objc(sels, desc_cls);
        if desc.is_null() {
            return core::ptr::null_mut();
        }
        if let Some(url) = path_opt.and_then(|p| make_file_nsurl(sels, p)) {
            // SAFETY: `desc` is a valid `MTLBinaryArchiveDescriptor*` and `url` is a valid `NSURL*`.
            unsafe { send_set_id(desc, sels.set_url.as_raw(), url) };
        }
        let mut err_obj: *mut core::ffi::c_void = core::ptr::null_mut();
        // SAFETY: `dev_raw` and `desc` are valid Metal objects; returns +1 retained `id<MTLBinaryArchive>`.
        let arch = unsafe {
            send_new_arch(
                dev_raw,
                sels.new_binary_archive_with_desc.as_raw(),
                desc,
                &raw mut err_obj,
            )
        };
        // SAFETY: `desc` is a +1 retained object from `alloc`/`init`.
        unsafe { objc_release(desc) };
        arch
    };

    let mut archive = open_with_path(staged_path.as_deref());
    if let Some(ref tmp) = staged_path
        && let Err(err) = std::fs::remove_file(tmp)
    {
        tracing::debug!(error = %err, path = %tmp.display(), "cleanup of staged MTLBinaryArchive temp file failed");
    }
    if archive.is_null() && staged_path.is_some() {
        tracing::debug!("hydrated MTLBinaryArchive rejected by driver; opening fresh archive");
        archive = open_with_path(None);
    }
    drop(pool);
    (!archive.is_null()).then_some(archive)
}

pub(crate) fn serialize_binary_archive_apple(
    archive: *mut core::ffi::c_void,
) -> Result<Vec<u8>, crate::error::DeviceError> {
    let pool = AutoreleasePoolGuard::push();
    let sels = MetalSelectors::get();
    let tmp = unique_archive_scratch_path("save");
    let Some(url) = make_file_nsurl(sels, &tmp) else {
        drop(pool);
        return Err(crate::error::DeviceError::Backend {
            message: "failed constructing NSURL for MTLBinaryArchive serialization".to_owned(),
        });
    };
    // SAFETY: `objc_msgSend` cast matches `BOOL (id, SEL, NSURL*, NSError**)` for `-serializeToURL:error:`.
    let send_ser: MsgSendBoolIdErr = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    let mut err_obj: *mut core::ffi::c_void = core::ptr::null_mut();
    // SAFETY: `archive` is a valid retained `id<MTLBinaryArchive>` and `url` is a valid `NSURL*`.
    let ok = unsafe {
        objc_bool_is_true(send_ser(
            archive,
            sels.serialize_to_url.as_raw(),
            url,
            &raw mut err_obj,
        ))
    };
    if !ok {
        // SAFETY: `err_obj` was populated by `-serializeToURL:error:`.
        let reason = unsafe { ns_error_description(err_obj) };
        drop(pool);
        return Err(crate::error::DeviceError::Backend {
            message: format!("MTLBinaryArchive serializeToURL failed: {reason}"),
        });
    }
    drop(pool);
    let read_res = std::fs::read(&tmp);
    if let Err(err) = std::fs::remove_file(&tmp) {
        tracing::debug!(error = %err, path = %tmp.display(), "cleanup of serialized MTLBinaryArchive temp file failed");
    }
    read_res.map_err(|err| crate::error::DeviceError::Backend {
        message: format!("failed reading serialized MTLBinaryArchive bytes: {err}"),
    })
}

/// Wraps a coherent UMA host mapping inside a zero-copy `MTLStorageModeShared` `id<MTLBuffer>`
/// via `newBufferWithBytesNoCopy:length:options:deallocator:nil`, returning `(retained_buf, page_offset)`.
pub(crate) fn create_no_copy_shared_buffer_apple(
    device: MtlDeviceHandle,
    mapped_base: core::ptr::NonNull<u8>,
    sub_offset_bytes: u64,
    size_bytes: u64,
) -> Option<(MtlBufferHandle, u64)> {
    if device.is_null() || size_bytes == 0 {
        return None;
    }
    // SAFETY: `vm_page_size` is initialized by dyld/libSystem before `main` and never mutated.
    let raw_page = unsafe { vm_page_size };
    let page_size = if raw_page.is_power_of_two() && raw_page > 0 {
        raw_page
    } else {
        FALLBACK_APPLE_PAGE_SIZE
    };
    let (Ok(sub_off), Ok(req_len)) = (
        usize::try_from(sub_offset_bytes),
        usize::try_from(size_bytes),
    ) else {
        tracing::debug!(
            sub_offset_bytes,
            size_bytes,
            "no-copy Metal buffer range exceeds usize"
        );
        return None;
    };
    let target_addr = mapped_base.as_ptr().addr().checked_add(sub_off)?;
    let page_delta = target_addr & (page_size - 1);
    let Ok(page_off_u64) = u64::try_from(page_delta) else {
        tracing::debug!(page_delta, "no-copy Metal buffer page offset exceeds u64");
        return None;
    };
    let aligned_ptr = mapped_base
        .as_ptr()
        .wrapping_add(sub_off)
        .wrapping_sub(page_delta);
    let aligned_span = page_delta
        .checked_add(req_len)?
        .checked_next_multiple_of(page_size)?;

    let pool = AutoreleasePoolGuard::push();
    let sels = MetalSelectors::get();
    // SAFETY: `objc_msgSend` cast matches `id (id, SEL, void*, NSUInteger, NSUInteger, void*)`.
    let send_no_copy: MsgSendNewBufNoCopy =
        unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `aligned_ptr` is page-aligned within the live UMA allocation and `deallocator: nil`
    // leaves backing memory ownership with the source `wgpu::Buffer`.
    let mtl_buf = unsafe {
        send_no_copy(
            device.as_raw(),
            sels.new_buffer_no_copy.as_raw(),
            aligned_ptr.cast::<core::ffi::c_void>(),
            aligned_span,
            MTL_RESOURCE_STORAGE_MODE_SHARED,
            core::ptr::null_mut(),
        )
    };
    drop(pool);
    (!mtl_buf.is_null()).then_some((MtlBufferHandle::from_raw(mtl_buf), page_off_u64))
}

pub(crate) unsafe fn retain_objc_object(obj: *mut core::ffi::c_void) {
    unsafe extern "C" {
        fn objc_retain(obj: *mut core::ffi::c_void) -> *mut core::ffi::c_void;
    }
    // SAFETY: Caller passes a valid non-null Objective-C object.
    let _retained = unsafe { objc_retain(obj) };
}

pub(crate) unsafe fn objc_release(obj: *mut core::ffi::c_void) {
    let sel = MetalSelectors::get().release.as_raw();
    // SAFETY: `objc_msgSend` is cast to `void (id, SEL)`.
    let send: MsgSendVoid = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `obj` is a valid retained Objective-C object.
    unsafe { send(obj, sel) };
}

unsafe fn ns_error_description(err_obj: *mut core::ffi::c_void) -> String {
    if err_obj.is_null() {
        return "unknown Metal error".to_owned();
    }
    let sels = MetalSelectors::get();
    // SAFETY: `objc_msgSend` is cast to `id (id, SEL)`.
    let send_id: MsgSendId = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `objc_msgSend` is cast to `const char* (id, SEL)`.
    let send_cstr: MsgSendCStr = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `err_obj` is a valid `NSError*` instance.
    let desc_ns = unsafe { send_id(err_obj, sels.localized_description.as_raw()) };
    if desc_ns.is_null() {
        return "unknown Metal error".to_owned();
    }
    // SAFETY: `desc_ns` is a valid `NSString*` instance.
    let c_ptr = unsafe { send_cstr(desc_ns, sels.utf8_string.as_raw()) };
    if c_ptr.is_null() {
        return "unknown Metal error".to_owned();
    }
    // SAFETY: `UTF8String` returns a valid null-terminated UTF-8 C string tied to `desc_ns`.
    unsafe { core::ffi::CStr::from_ptr(c_ptr) }
        .to_string_lossy()
        .into_owned()
}

fn build_compute_kernel_from_library(
    export: MetalObjectsExport,
    id: crate::kernel::KernelId,
    entry_point: &str,
    library: *mut core::ffi::c_void,
    workgroup_size: [u32; 3],
    push_constant_size: u32,
    archive: Option<&MetalBinaryArchive>,
) -> Result<MetalComputeKernel, crate::error::DeviceError> {
    let entry_cstr = match std::ffi::CString::new(entry_point) {
        Ok(c) => c,
        Err(err) => {
            // SAFETY: `library` is a +1 retained `id<MTLLibrary>` transferred into this helper.
            unsafe { objc_release(library) };
            return Err(crate::error::DeviceError::CompilationFailed {
                id,
                reason: format!("Metal entry point contains interior null byte: {err}"),
            });
        }
    };
    let sels = MetalSelectors::get();
    let entry_ns = make_nsstring(sels, &entry_cstr);
    // SAFETY: `objc_msgSend` cast matches `id (id, SEL, NSString*)`.
    let send_new_fn: MsgSendNewFn = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `library` and `entry_ns` are valid Metal/Foundation objects.
    let func = unsafe { send_new_fn(library, sels.new_function_with_name.as_raw(), entry_ns) };
    if func.is_null() {
        // SAFETY: `library` is a +1 retained `id<MTLLibrary>`.
        unsafe { objc_release(library) };
        return Err(crate::error::DeviceError::CompilationFailed {
            id,
            reason: format!("Metal entry point '{entry_point}' not found in compiled library"),
        });
    }

    let dev_raw = export.mtl_device.as_raw();
    let mut pso_err: *mut core::ffi::c_void = core::ptr::null_mut();
    let pipeline_state =
        create_pso_with_optional_archive(sels, dev_raw, func, archive, &mut pso_err);
    // SAFETY: `func` is a +1 retained `id<MTLFunction>` owned by this helper.
    unsafe { objc_release(func) };
    // SAFETY: `library` is a +1 retained `id<MTLLibrary>` owned by this helper.
    unsafe { objc_release(library) };

    if pipeline_state.is_null() {
        // SAFETY: `pso_err` was populated by pipeline state creation.
        let reason = unsafe { ns_error_description(pso_err) };
        return Err(crate::error::DeviceError::CompilationFailed { id, reason });
    }

    // SAFETY: `objc_msgSend` cast matches `NSUInteger (id, SEL)`.
    let send_usize: MsgSendUsize = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `pipeline_state` is a valid non-null `id<MTLComputePipelineState>`.
    let raw_max_tg = unsafe { send_usize(pipeline_state, sels.max_total_threads_per_tg.as_raw()) };
    // SAFETY: `pipeline_state` is a valid non-null `id<MTLComputePipelineState>`.
    let raw_exec_w = unsafe { send_usize(pipeline_state, sels.thread_execution_width.as_raw()) };
    let max_total_threads_per_threadgroup =
        u32::try_from(raw_max_tg).unwrap_or(DEFAULT_METAL_MAX_THREADS_PER_THREADGROUP);
    let thread_execution_width = u32::try_from(raw_exec_w)
        .unwrap_or(DEFAULT_METAL_THREAD_EXECUTION_WIDTH)
        .max(1);

    let req_threads = u64::from(workgroup_size[0].max(1))
        .saturating_mul(u64::from(workgroup_size[1].max(1)))
        .saturating_mul(u64::from(workgroup_size[2].max(1)));
    if raw_max_tg > 0 && req_threads > raw_max_tg as u64 {
        // SAFETY: `pipeline_state` is a +1 retained object being rejected on limit overflow.
        unsafe { objc_release(pipeline_state) };
        return Err(crate::error::DeviceError::CompilationFailed {
            id,
            reason: format!(
                "Metal threadgroup size {workgroup_size:?} ({req_threads} threads) exceeds pipeline maxTotalThreadsPerThreadgroup ({raw_max_tg})"
            ),
        });
    }

    Ok(MetalComputeKernel {
        id,
        mtl_command_queue: export.mtl_command_queue,
        pipeline_state,
        workgroup_size,
        push_constant_size,
        max_total_threads_per_threadgroup,
        thread_execution_width,
    })
}

fn create_pso_with_optional_archive(
    sels: &MetalSelectors,
    dev_raw: *mut core::ffi::c_void,
    func: *mut core::ffi::c_void,
    archive: Option<&MetalBinaryArchive>,
    pso_err: &mut *mut core::ffi::c_void,
) -> *mut core::ffi::c_void {
    if let Some(arch) = archive.filter(|a| !a.as_raw().is_null())
        && !sels.ns_array_cls.as_raw().is_null()
    {
        let desc = alloc_init_objc(sels, sels.mtl_compute_pso_desc_cls.as_raw());
        if !desc.is_null() {
            // SAFETY: `objc_msgSend` cast matches `void (id, SEL, id)`.
            let send_set_id: MsgSendSetPso =
                unsafe { core::mem::transmute(objc_msgSend as *const ()) };
            // SAFETY: `objc_msgSend` cast matches `id (Class, SEL, id)`.
            let send_arr: MsgSendNewFn = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
            // SAFETY: `objc_msgSend` cast matches `id (id, SEL, id, NSUInteger, void*, NSError**)`.
            let send_pso_desc: MsgSendNewPsoDesc =
                unsafe { core::mem::transmute(objc_msgSend as *const ()) };
            // SAFETY: `objc_msgSend` cast matches `BOOL (id, SEL, id, NSError**)`.
            let send_add: MsgSendBoolIdErr =
                unsafe { core::mem::transmute(objc_msgSend as *const ()) };
            // SAFETY: `desc` and `func` are valid Metal objects.
            unsafe { send_set_id(desc, sels.set_compute_function.as_raw(), func) };
            // SAFETY: Creates a 1-element autoreleased `NSArray` wrapping `arch`.
            let arch_arr = unsafe {
                send_arr(
                    sels.ns_array_cls.as_raw(),
                    sels.array_with_object.as_raw(),
                    arch.as_raw(),
                )
            };
            if !arch_arr.is_null() {
                // SAFETY: Attaches `MTLBinaryArchive` lookup list to `desc`.
                unsafe { send_set_id(desc, sels.set_binary_archives.as_raw(), arch_arr) };
            }
            let mut err_slot: *mut core::ffi::c_void = core::ptr::null_mut();
            // SAFETY: Attempts hardware binary archive hit (or compiles via `desc`).
            let pso = unsafe {
                send_pso_desc(
                    dev_raw,
                    sels.new_compute_pso_with_desc.as_raw(),
                    desc,
                    MTL_PIPELINE_OPTION_NONE,
                    core::ptr::null_mut(),
                    &raw mut err_slot,
                )
            };
            err_slot = core::ptr::null_mut();
            // SAFETY: Records compiled pipeline functions into `arch` for disk persistence.
            if unsafe {
                objc_bool_is_true(send_add(
                    arch.as_raw(),
                    sels.add_compute_pso_fns.as_raw(),
                    desc,
                    &raw mut err_slot,
                ))
            } {
                arch.mark_dirty();
            }
            // SAFETY: Balances `+alloc`/`-init` on `desc`.
            unsafe { objc_release(desc) };
            if !pso.is_null() {
                return pso;
            }
        }
    }
    // SAFETY: `objc_msgSend` cast matches `id (id, SEL, id<MTLFunction>, NSError**)`.
    let send_new_pso: MsgSendNewPso = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `dev_raw` and `func` are valid non-null Metal objects.
    unsafe {
        send_new_pso(
            dev_raw,
            sels.new_compute_pso.as_raw(),
            func,
            core::ptr::from_mut(pso_err),
        )
    }
}

pub(crate) fn compile_msl_kernel_with_archive_apple(
    export: MetalObjectsExport,
    id: crate::kernel::KernelId,
    entry_point: &str,
    msl_source: &str,
    workgroup_size: [u32; 3],
    push_constant_size: u32,
    archive: Option<&MetalBinaryArchive>,
) -> Result<MetalComputeKernel, crate::error::DeviceError> {
    let pool = AutoreleasePoolGuard::push();
    if export.mtl_device.is_null() || export.mtl_command_queue.is_null() {
        return Err(crate::error::DeviceError::CompilationFailed {
            id,
            reason: "exported MTLDevice or MTLCommandQueue pointer is null".to_owned(),
        });
    }
    let src_cstr = std::ffi::CString::new(msl_source).map_err(|e| {
        crate::error::DeviceError::CompilationFailed {
            id,
            reason: format!("MSL source contains interior null byte: {e}"),
        }
    })?;

    let sels = MetalSelectors::get();
    let src_ns = make_nsstring(sels, &src_cstr);
    // SAFETY: `objc_msgSend` cast matches `id (id, SEL, NSString*, MTLCompileOptions*, NSError**)`.
    let send_new_lib: MsgSendNewLib = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    let mut err_obj: *mut core::ffi::c_void = core::ptr::null_mut();
    // SAFETY: `export.mtl_device` is a valid `id<MTLDevice>`.
    let library = unsafe {
        send_new_lib(
            export.mtl_device.as_raw(),
            sels.new_library_with_source.as_raw(),
            src_ns,
            core::ptr::null_mut(),
            &raw mut err_obj,
        )
    };
    if library.is_null() {
        // SAFETY: `err_obj` was populated by `newLibraryWithSource:options:error:`.
        let reason = unsafe { ns_error_description(err_obj) };
        drop(pool);
        return Err(crate::error::DeviceError::CompilationFailed { id, reason });
    }
    let result = build_compute_kernel_from_library(
        export,
        id,
        entry_point,
        library,
        workgroup_size,
        push_constant_size,
        archive,
    );
    drop(pool);
    result
}

fn encode_mtl_buffer_bindings(
    encoder: *mut core::ffi::c_void,
    sels: &MetalSelectors,
    mtl_buffers: &[MtlBufferBinding],
) -> Result<(), crate::error::DeviceError> {
    // SAFETY: `objc_msgSend` is cast to `void (id, SEL)`.
    let send_void: MsgSendVoid = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `objc_msgSend` is cast to `void (id, SEL, id, NSUInteger, NSUInteger)`.
    let send_set_buf: MsgSendSetBuf = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    let sel_set_buf = sels.set_buffer.as_raw();
    let sel_end = sels.end_encoding.as_raw();
    for (idx, &binding) in mtl_buffers.iter().enumerate() {
        if binding.buffer.is_null() {
            // SAFETY: `encoder` is an active compute command encoder.
            unsafe { send_void(encoder, sel_end) };
            return Err(crate::error::DeviceError::ExecutionFailed {
                reason: format!("exported MTLBuffer at binding index {idx} is null"),
            });
        }
        let offset = match usize::try_from(binding.offset_bytes) {
            Ok(o) => o,
            Err(err) => {
                // SAFETY: `encoder` is an active compute command encoder.
                unsafe { send_void(encoder, sel_end) };
                return Err(crate::error::DeviceError::ExecutionFailed {
                    reason: format!(
                        "binding.offset_bytes {:#x} exceeds usize::MAX: {err}",
                        binding.offset_bytes
                    ),
                });
            }
        };
        let buf_raw = binding.buffer.as_raw();
        // SAFETY: `encoder` and `binding.buffer` are valid Metal objects.
        unsafe {
            send_set_buf(encoder, sel_set_buf, buf_raw, offset, idx);
        }
    }
    Ok(())
}

pub(crate) fn dispatch_raw_metal_apple(
    mtl_command_queue: MtlCommandQueueHandle,
    pipeline_state: *mut core::ffi::c_void,
    workgroup_size: [u32; 3],
    push_constant_size: u32,
    grid: crate::dispatch::Dispatch,
    mtl_buffers: &[MtlBufferBinding],
    push_constants: &[u8],
) -> Result<(), crate::error::DeviceError> {
    if push_constant_size > 0 && push_constants.len() > push_constant_size as usize {
        return Err(crate::error::DeviceError::ParamsSizeExceeded {
            actual: push_constants.len(),
            max: push_constant_size as usize,
        });
    }
    let single = [super::indirect_batch::MetalIndirectDispatchEntry {
        pipeline_state,
        workgroup_size,
        push_constant_size,
        grid,
        buffers: mtl_buffers.to_vec(),
        push_constants: push_constants.to_vec(),
        barrier_before: false,
    }];
    let cmd_buf = submit_batch_metal_apple(mtl_command_queue, &single)?;
    cmd_buf.wait_until_completed()
}

/// Queries `NSProcessInfo.processInfo.operatingSystemVersionString` for `MTLBinaryArchive`
/// OS-upgrade cache invalidation (`L188.I`).
pub(crate) fn query_apple_os_version_string() -> Option<String> {
    let pool = AutoreleasePoolGuard::push();
    let sels = MetalSelectors::get();
    let cls = sels.ns_process_info_cls.as_raw();
    if cls.is_null() {
        drop(pool);
        return None;
    }
    // SAFETY: `objc_msgSend` is cast to `id (id, SEL)`.
    let send_id: MsgSendId = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `objc_msgSend` is cast to `const char* (id, SEL)`.
    let send_cstr: MsgSendCStr = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `NSProcessInfo` class responds to `+processInfo`.
    let info = unsafe { send_id(cls, sels.process_info.as_raw()) };
    if info.is_null() {
        drop(pool);
        return None;
    }
    // SAFETY: `info` is a valid `NSProcessInfo*`.
    let ver_ns = unsafe { send_id(info, sels.operating_system_version_string.as_raw()) };
    if ver_ns.is_null() {
        drop(pool);
        return None;
    }
    // SAFETY: `ver_ns` is a valid `NSString*`.
    let c_ptr = unsafe { send_cstr(ver_ns, sels.utf8_string.as_raw()) };
    let result = if c_ptr.is_null() {
        None
    } else {
        // SAFETY: `UTF8String` returns a valid null-terminated UTF-8 string tied to `ver_ns`.
        Some(
            unsafe { core::ffi::CStr::from_ptr(c_ptr) }
                .to_string_lossy()
                .into_owned(),
        )
    };
    drop(pool);
    result
}

/// Compiles a precompiled Apple `.metallib` (`MTLB`) binary payload on `export.mtl_device`
/// via `newLibraryWithData:error:` with optional [`MetalBinaryArchive`] caching (`L188.I`, `L196.B`).
pub(crate) fn compile_metallib_kernel_with_archive_apple(
    export: MetalObjectsExport,
    id: crate::kernel::KernelId,
    entry_point: &str,
    metallib_bytes: &[u8],
    workgroup_size: [u32; 3],
    push_constant_size: u32,
    archive: Option<&MetalBinaryArchive>,
) -> Result<MetalComputeKernel, crate::error::DeviceError> {
    let pool = AutoreleasePoolGuard::push();
    if export.mtl_device.is_null() || export.mtl_command_queue.is_null() {
        return Err(crate::error::DeviceError::CompilationFailed {
            id,
            reason: "exported MTLDevice or MTLCommandQueue pointer is null".to_owned(),
        });
    }
    if !super::binary_archive::validate_metallib_magic(metallib_bytes) {
        return Err(crate::error::DeviceError::CompilationFailed {
            id,
            reason: "precompiled metallib payload is missing MTLB magic header".to_owned(),
        });
    }
    let sels = MetalSelectors::get();
    // SAFETY: `dispatch_data_create` with default (null) destructor copies `metallib_bytes`.
    let dispatch_data = unsafe {
        dispatch_data_create(
            metallib_bytes.as_ptr().cast::<core::ffi::c_void>(),
            metallib_bytes.len(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
        )
    };
    if dispatch_data.is_null() {
        return Err(crate::error::DeviceError::CompilationFailed {
            id,
            reason: "dispatch_data_create returned null for metallib payload".to_owned(),
        });
    }
    // SAFETY: `objc_msgSend` cast matches `id (id, SEL, dispatch_data_t, NSError**)`.
    let send_new_lib_data: MsgSendNewPso =
        unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    let mut err_obj: *mut core::ffi::c_void = core::ptr::null_mut();
    // SAFETY: `export.mtl_device` and `dispatch_data` are valid Metal/dispatch objects.
    let library = unsafe {
        send_new_lib_data(
            export.mtl_device.as_raw(),
            sels.new_library_with_data.as_raw(),
            dispatch_data,
            &raw mut err_obj,
        )
    };
    // SAFETY: `dispatch_data` was created by `dispatch_data_create` above.
    unsafe { dispatch_release(dispatch_data) };
    if library.is_null() {
        // SAFETY: `err_obj` was populated by `newLibraryWithData:error:`.
        let reason = unsafe { ns_error_description(err_obj) };
        drop(pool);
        return Err(crate::error::DeviceError::CompilationFailed { id, reason });
    }
    let result = build_compute_kernel_from_library(
        export,
        id,
        entry_point,
        library,
        workgroup_size,
        push_constant_size,
        archive,
    );
    drop(pool);
    result
}

/// Encodes and asynchronously commits an entire [`super::MetalIndirectCommandBatch`] into a
/// single `MTLCommandBuffer` + `MTLComputeCommandEncoder`, eliding redundant pipeline binds and
/// emitting `MTLBarrierScopeBuffers` strictly on entries marked `barrier_before` (`L188.I`, `L196.B`).
pub(crate) fn submit_batch_metal_apple(
    mtl_command_queue: MtlCommandQueueHandle,
    entries: &[super::indirect_batch::MetalIndirectDispatchEntry],
) -> Result<MtlCommandBufferHandle, crate::error::DeviceError> {
    let pool = AutoreleasePoolGuard::push();
    let sels = MetalSelectors::get();
    // SAFETY: `objc_msgSend` cast matches `id (id, SEL)`.
    let send_id: MsgSendId = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `objc_msgSend` cast matches `void (id, SEL)`.
    let send_void: MsgSendVoid = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `objc_msgSend` cast matches `void (id, SEL, id<MTLComputePipelineState>)`.
    let send_set_pso: MsgSendSetPso = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `objc_msgSend` cast matches `void (id, SEL, const void*, NSUInteger, NSUInteger)`.
    let send_set_bytes: MsgSendSetBytes =
        unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `objc_msgSend` cast matches `void (id, SEL, MTLSize, MTLSize)`.
    let send_dispatch: MsgSendDispatch = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `objc_msgSend` cast matches `void (id, SEL, MTLBarrierScope)`.
    let send_barrier: MsgSendBarrier = unsafe { core::mem::transmute(objc_msgSend as *const ()) };

    // SAFETY: `mtl_command_queue` is a valid non-null `id<MTLCommandQueue>`.
    let cmd_buf = unsafe { send_id(mtl_command_queue.as_raw(), sels.command_buffer.as_raw()) };
    if cmd_buf.is_null() {
        return Err(crate::error::DeviceError::ExecutionFailed {
            reason: "failed to create MTLCommandBuffer for batched Metal submission".to_owned(),
        });
    }
    // SAFETY: `cmd_buf` is a valid `id<MTLCommandBuffer>`.
    let encoder = unsafe { send_id(cmd_buf, sels.compute_command_encoder.as_raw()) };
    if encoder.is_null() {
        return Err(crate::error::DeviceError::ExecutionFailed {
            reason: "failed to create MTLComputeCommandEncoder for batched Metal submission"
                .to_owned(),
        });
    }

    let mut active_pso: *mut core::ffi::c_void = core::ptr::null_mut();
    for (idx, entry) in entries.iter().enumerate() {
        if idx > 0 && entry.barrier_before {
            // SAFETY: `encoder` is an active compute command encoder.
            unsafe {
                send_barrier(
                    encoder,
                    sels.memory_barrier_with_scope.as_raw(),
                    MTL_BARRIER_SCOPE_BUFFERS,
                );
            }
        }
        if entry.pipeline_state != active_pso {
            // SAFETY: `entry.pipeline_state` was validated non-null when recorded.
            unsafe {
                send_set_pso(encoder, sels.set_compute_pso.as_raw(), entry.pipeline_state);
            }
            active_pso = entry.pipeline_state;
        }
        encode_mtl_buffer_bindings(encoder, sels, &entry.buffers)?;
        if !entry.push_constants.is_empty() {
            // SAFETY: `entry.push_constants` is a live slice for the duration of encoding.
            unsafe {
                send_set_bytes(
                    encoder,
                    sels.set_bytes.as_raw(),
                    entry.push_constants.as_ptr().cast::<core::ffi::c_void>(),
                    entry.push_constants.len(),
                    entry.buffers.len(),
                );
            }
        }
        let grid_size = MtlSize {
            width: entry.grid.x as usize,
            height: entry.grid.y as usize,
            depth: entry.grid.z as usize,
        };
        let wg_size = MtlSize {
            width: entry.workgroup_size[0].max(1) as usize,
            height: entry.workgroup_size[1].max(1) as usize,
            depth: entry.workgroup_size[2].max(1) as usize,
        };
        // SAFETY: `encoder` has pipeline and bindings bound.
        unsafe {
            send_dispatch(
                encoder,
                sels.dispatch_threadgroups.as_raw(),
                grid_size,
                wg_size,
            );
        }
    }

    // SAFETY: `encoder` is a valid active `MTLComputeCommandEncoder`.
    unsafe { send_void(encoder, sels.end_encoding.as_raw()) };
    // SAFETY: Retain `cmd_buf` before committing and popping the autorelease pool so the returned
    // `MtlCommandBufferHandle` owns a +1 reference released in `Drop`.
    unsafe { retain_objc_object(cmd_buf) };
    // SAFETY: `cmd_buf` finished encoding and is committed onto the shared `MTLCommandQueue`.
    unsafe { send_void(cmd_buf, sels.commit.as_raw()) };
    drop(pool);
    Ok(MtlCommandBufferHandle::from_retained(cmd_buf))
}

pub(crate) fn command_buffer_is_completed(cmd_buf: *mut core::ffi::c_void) -> bool {
    let sels = MetalSelectors::get();
    // SAFETY: `objc_msgSend` cast matches `MTLCommandBufferStatus (id, SEL)`.
    let send_status: MsgSendUsize = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `cmd_buf` is a retained `id<MTLCommandBuffer>`.
    let status = unsafe { send_status(cmd_buf, sels.status.as_raw()) };
    status >= MTL_CMD_BUF_STATUS_COMPLETED
}

pub(crate) fn wait_command_buffer_apple(
    cmd_buf: *mut core::ffi::c_void,
) -> Result<(), crate::error::DeviceError> {
    let pool = AutoreleasePoolGuard::push();
    let sels = MetalSelectors::get();
    // SAFETY: `objc_msgSend` cast matches `void (id, SEL)`.
    let send_void: MsgSendVoid = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `objc_msgSend` cast matches `MTLCommandBufferStatus (id, SEL)`.
    let send_status: MsgSendUsize = unsafe { core::mem::transmute(objc_msgSend as *const ()) };
    // SAFETY: `objc_msgSend` cast matches `NSError* (id, SEL)`.
    let send_id: MsgSendId = unsafe { core::mem::transmute(objc_msgSend as *const ()) };

    // SAFETY: `cmd_buf` is a committed +1 retained `id<MTLCommandBuffer>`.
    unsafe { send_void(cmd_buf, sels.wait_until_completed.as_raw()) };
    // SAFETY: `cmd_buf` finished executing above.
    let status = unsafe { send_status(cmd_buf, sels.status.as_raw()) };
    if status == MTL_CMD_BUF_STATUS_ERROR {
        // SAFETY: `cmd_buf` responds to `-error` with an autoreleased `NSError*`.
        let err_obj = unsafe { send_id(cmd_buf, sels.error.as_raw()) };
        // SAFETY: `err_obj` is either null or a valid `NSError*`.
        let detail = unsafe { ns_error_description(err_obj) };
        drop(pool);
        return Err(crate::error::DeviceError::ExecutionFailed {
            reason: format!("Metal command buffer failed with error: {detail}"),
        });
    }
    drop(pool);
    Ok(())
}
