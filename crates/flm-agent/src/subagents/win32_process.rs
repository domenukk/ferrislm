//! Zero-spawn Win32 Kernel32 Job Object and process liveness/termination helpers.
//!
//! Uses real Win32 Job Objects (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` + `TerminateJobObject`)
//! paired with Toolhelp32 fallback so orphaned grandchildren (including MSYS2/Cygwin subshells
//! whose intermediate parent exited) are terminated atomically in `< 1ms`, without ever spawning
//! `tasklist.exe` or `taskkill.exe` (which depend on WMI/WinStation RPC and can hang or return
//! `ERROR: Access denied` in restricted Windows environments).

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    ffi::c_void,
    mem::size_of,
    ptr,
    sync::{Arc, Mutex, OnceLock},
};

type Handle = *mut c_void;

const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
const PROCESS_SET_QUOTA: u32 = 0x0100;
const PROCESS_TERMINATE: u32 = 0x0001;
const SYNCHRONIZE: u32 = 0x0010_0000;
const STILL_ACTIVE: u32 = 259;
const ERROR_ACCESS_DENIED: u32 = 5;
const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
const TERMINATE_EXIT_CODE: u32 = 1;
const TERMINATE_WAIT_MS: u32 = 200;
const WAIT_OBJECT_0: u32 = 0;
const MAX_PATH_CHARS: usize = 260;
const WIN32_FALSE: i32 = 0;
const MAX_TREE_KILL_PASSES: usize = 2;
const JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION_CLASS: u32 = 1;
const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

#[repr(C)]
struct ProcessEntry32W {
    dw_size: u32,
    cnt_usage: u32,
    th32_process_id: u32,
    th32_default_heap_id: usize,
    th32_module_id: u32,
    cnt_threads: u32,
    th32_parent_process_id: u32,
    pc_pri_class_base: i32,
    dw_flags: u32,
    sz_exe_file: [u16; MAX_PATH_CHARS],
}

#[repr(C)]
#[derive(Default)]
struct JobObjectBasicLimitInformation {
    per_process_user_time_limit: i64,
    per_job_user_time_limit: i64,
    limit_flags: u32,
    minimum_working_set_size: usize,
    maximum_working_set_size: usize,
    active_process_limit: u32,
    affinity: usize,
    priority_class: u32,
    scheduling_class: u32,
}

#[repr(C)]
#[derive(Default)]
struct IoCounters {
    read_ops: u64,
    write_ops: u64,
    other_ops: u64,
    read_bytes: u64,
    write_bytes: u64,
    other_bytes: u64,
}

#[repr(C)]
#[derive(Default)]
struct JobObjectExtendedLimitInformation {
    basic_limit_information: JobObjectBasicLimitInformation,
    io_info: IoCounters,
    process_memory_limit: usize,
    job_memory_limit: usize,
    peak_process_memory_used: usize,
    peak_job_memory_used: usize,
}

#[repr(C)]
#[derive(Default)]
struct JobObjectBasicAccountingInformation {
    total_user_time: i64,
    total_kernel_time: i64,
    this_period_total_user_time: i64,
    this_period_total_kernel_time: i64,
    total_page_fault_count: u32,
    total_processes: u32,
    active_processes: u32,
    total_terminated_processes: u32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn OpenProcess(dw_desired_access: u32, b_inherit_handle: i32, dw_process_id: u32) -> Handle;
    fn GetExitCodeProcess(h_process: Handle, lp_exit_code: *mut u32) -> i32;
    fn TerminateProcess(h_process: Handle, u_exit_code: u32) -> i32;
    fn WaitForSingleObject(h_handle: Handle, dw_milliseconds: u32) -> u32;
    fn CloseHandle(h_object: Handle) -> i32;
    fn GetLastError() -> u32;
    fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> Handle;
    fn Process32FirstW(h_snapshot: Handle, lppe: *mut ProcessEntry32W) -> i32;
    fn Process32NextW(h_snapshot: Handle, lppe: *mut ProcessEntry32W) -> i32;
    fn CreateJobObjectW(lp_job_attributes: *const c_void, lp_name: *const u16) -> Handle;
    fn SetInformationJobObject(
        h_job: Handle,
        job_object_information_class: u32,
        lp_job_object_information: *const c_void,
        cb_job_object_information_length: u32,
    ) -> i32;
    fn QueryInformationJobObject(
        h_job: Handle,
        job_object_information_class: u32,
        lp_job_object_information: *mut c_void,
        cb_job_object_information_length: u32,
        lp_return_length: *mut u32,
    ) -> i32;
    fn AssignProcessToJobObject(h_job: Handle, h_process: Handle) -> i32;
    fn TerminateJobObject(h_job: Handle, u_exit_code: u32) -> i32;
}

fn is_invalid_handle(handle: Handle) -> bool {
    handle.is_null() || handle.addr() == usize::MAX
}

fn close_handle_checked(handle: Handle, context: &'static str, pid: u32) {
    // SAFETY: Caller passes an owned Win32 kernel handle returned by kernel32 that has not
    // yet been closed.
    let closed = unsafe { CloseHandle(handle) };
    if closed == WIN32_FALSE {
        tracing::trace!(pid, context, "Win32 CloseHandle returned false");
    }
}

struct Win32JobObject {
    handle: Handle,
    leader_pid: u32,
}

// SAFETY: Win32 kernel Job Object `HANDLE`s are process-wide kernel object handles that are safe
// to pass across and invoke Win32 APIs on from any thread.
unsafe impl Send for Win32JobObject {}
// SAFETY: Win32 kernel Job Object `HANDLE`s are synchronized internally by the Windows kernel.
unsafe impl Sync for Win32JobObject {}

impl Win32JobObject {
    fn create_and_assign(pid: u32) -> Option<Self> {
        let Ok(info_len) = u32::try_from(size_of::<JobObjectExtendedLimitInformation>()) else {
            return None;
        };
        // SAFETY: `CreateJobObjectW(null, null)` creates an anonymous Job Object with default security.
        let job = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
        if is_invalid_handle(job) {
            tracing::debug!(pid, "CreateJobObjectW failed");
            return None;
        }
        let mut ext = JobObjectExtendedLimitInformation::default();
        ext.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: `job` is valid and `&raw const ext` points to a valid initialized
        // `JobObjectExtendedLimitInformation` of length `info_len`.
        let set_ok = unsafe {
            SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                (&raw const ext).cast::<c_void>(),
                info_len,
            )
        };
        if set_ok == WIN32_FALSE {
            // SAFETY: `GetLastError` reads the thread-local error from `SetInformationJobObject`.
            let err = unsafe { GetLastError() };
            tracing::debug!(
                pid,
                err,
                "SetInformationJobObject(KILL_ON_JOB_CLOSE) failed"
            );
            close_handle_checked(job, "Win32JobObject::set_info_failed", pid);
            return None;
        }
        // SAFETY: `OpenProcess` with `PROCESS_SET_QUOTA | PROCESS_TERMINATE` uses plain integers.
        let proc_handle =
            unsafe { OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, WIN32_FALSE, pid) };
        if is_invalid_handle(proc_handle) {
            close_handle_checked(job, "Win32JobObject::open_proc_failed", pid);
            return None;
        }
        // SAFETY: Both `job` and `proc_handle` are valid kernel handles.
        let assigned = unsafe { AssignProcessToJobObject(job, proc_handle) };
        close_handle_checked(proc_handle, "Win32JobObject::assign_proc", pid);
        if assigned == WIN32_FALSE {
            // SAFETY: `GetLastError` reads the thread-local error from `AssignProcessToJobObject`.
            let err = unsafe { GetLastError() };
            tracing::debug!(pid, err, "AssignProcessToJobObject failed");
            close_handle_checked(job, "Win32JobObject::assign_failed", pid);
            return None;
        }
        Some(Self {
            handle: job,
            leader_pid: pid,
        })
    }

    fn active_processes(&self) -> Option<u32> {
        let Ok(info_len) = u32::try_from(size_of::<JobObjectBasicAccountingInformation>()) else {
            return None;
        };
        let mut acct = JobObjectBasicAccountingInformation::default();
        let mut ret_len: u32 = 0;
        // SAFETY: `self.handle` is valid and `acct` is a valid stack struct of size `info_len`.
        let ok = unsafe {
            QueryInformationJobObject(
                self.handle,
                JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION_CLASS,
                (&raw mut acct).cast::<c_void>(),
                info_len,
                &raw mut ret_len,
            )
        };
        (ok != WIN32_FALSE).then_some(acct.active_processes)
    }

    fn terminate(&self) -> bool {
        // SAFETY: `self.handle` is an owned valid Job Object handle.
        let ok = unsafe { TerminateJobObject(self.handle, TERMINATE_EXIT_CODE) };
        ok != WIN32_FALSE
    }
}

impl Drop for Win32JobObject {
    fn drop(&mut self) {
        close_handle_checked(self.handle, "Win32JobObject::drop", self.leader_pid);
    }
}

fn job_registry() -> &'static Mutex<BTreeMap<u32, Arc<Win32JobObject>>> {
    static JOBS: OnceLock<Mutex<BTreeMap<u32, Arc<Win32JobObject>>>> = OnceLock::new();
    JOBS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Attaches `pid` to a dedicated Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`)
/// idempotently so all future child/grandchild processes are tracked and reaped atomically.
pub(crate) fn attach_job_object(pid: u32) {
    let self_pid = std::process::id();
    if pid == 0 || pid == u32::MAX || pid == self_pid {
        return;
    }
    let mut guard = match job_registry().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if guard.contains_key(&pid) {
        return;
    }
    guard.retain(|_, job| job.active_processes().is_none_or(|n| n > 0));
    drop(guard);

    if let Some(job) = Win32JobObject::create_and_assign(pid) {
        let mut insert_guard = match job_registry().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        insert_guard.entry(pid).or_insert_with(|| Arc::new(job));
    }
}

/// Returns `true` if the Windows process `pid` is currently running (`STILL_ACTIVE`).
#[must_use]
pub(crate) fn is_process_alive(pid: u32) -> bool {
    if pid == 0 || pid == u32::MAX {
        return false;
    }
    // SAFETY: `OpenProcess` is a standard kernel32 query taking plain integer parameters.
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, WIN32_FALSE, pid) };
    if is_invalid_handle(handle) {
        // SAFETY: `GetLastError` reads the thread-local Win32 error code set by `OpenProcess`.
        let err = unsafe { GetLastError() };
        return err == ERROR_ACCESS_DENIED;
    }
    let mut exit_code: u32 = 0;
    // SAFETY: `handle` is a valid process handle with `PROCESS_QUERY_LIMITED_INFORMATION`
    // and `&raw mut exit_code` points to a valid stack `u32`.
    let ok = unsafe { GetExitCodeProcess(handle, &raw mut exit_code) };
    close_handle_checked(handle, "is_process_alive", pid);
    ok != WIN32_FALSE && exit_code == STILL_ACTIVE
}

/// Enumerates `(pid, parent_pid)` pairs for all running Windows processes via Toolhelp32.
fn snapshot_process_parents() -> Vec<(u32, u32)> {
    let Ok(entry_size) = u32::try_from(size_of::<ProcessEntry32W>()) else {
        return Vec::new();
    };
    // SAFETY: `CreateToolhelp32Snapshot` with `TH32CS_SNAPPROCESS` takes no pointer inputs.
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if is_invalid_handle(snapshot) {
        tracing::debug!("CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS) failed");
        return Vec::new();
    }
    let mut entry = ProcessEntry32W {
        dw_size: entry_size,
        cnt_usage: 0,
        th32_process_id: 0,
        th32_default_heap_id: 0,
        th32_module_id: 0,
        cnt_threads: 0,
        th32_parent_process_id: 0,
        pc_pri_class_base: 0,
        dw_flags: 0,
        sz_exe_file: [0; MAX_PATH_CHARS],
    };
    let mut pairs = Vec::new();
    // SAFETY: `snapshot` is valid and `entry.dw_size` is initialized to `size_of::<ProcessEntry32W>()`.
    let mut has_entry = unsafe { Process32FirstW(snapshot, &raw mut entry) } != WIN32_FALSE;
    while has_entry {
        if entry.th32_process_id != 0 {
            pairs.push((entry.th32_process_id, entry.th32_parent_process_id));
        }
        // SAFETY: `snapshot` and `entry` remain valid for subsequent enumeration calls.
        has_entry = unsafe { Process32NextW(snapshot, &raw mut entry) } != WIN32_FALSE;
    }
    close_handle_checked(snapshot, "snapshot_process_parents", 0);
    pairs
}

/// Collects `root_pid` and all transitive descendant PIDs (excluding PID 0 and the current process).
fn collect_process_tree_pids(root_pid: u32) -> Vec<u32> {
    let self_pid = std::process::id();
    if root_pid == 0 || root_pid == u32::MAX || root_pid == self_pid {
        return Vec::new();
    }
    let pairs = snapshot_process_parents();
    let mut visited = BTreeSet::new();
    let mut ordered = Vec::new();
    let mut queue = VecDeque::new();
    if visited.insert(root_pid) {
        ordered.push(root_pid);
        queue.push_back(root_pid);
    }

    while let Some(parent) = queue.pop_front() {
        for &(child_pid, ppid) in &pairs {
            if ppid == parent
                && child_pid != 0
                && child_pid != self_pid
                && visited.insert(child_pid)
            {
                ordered.push(child_pid);
                queue.push_back(child_pid);
            }
        }
    }
    ordered
}

/// Returns `true` if `root_pid` or any process inside its Job Object / descendant tree is alive.
#[must_use]
pub(crate) fn is_process_tree_alive(root_pid: u32) -> bool {
    if root_pid == 0 || root_pid == u32::MAX {
        return false;
    }
    if is_process_alive(root_pid) {
        return true;
    }
    let job_opt = match job_registry().lock() {
        Ok(g) => g.get(&root_pid).cloned(),
        Err(poisoned) => poisoned.into_inner().get(&root_pid).cloned(),
    };
    if let Some(job) = job_opt
        && job.active_processes().is_some_and(|n| n > 0)
    {
        return true;
    }
    let tree = collect_process_tree_pids(root_pid);
    tree.into_iter().skip(1).any(is_process_alive)
}

fn terminate_single_process(pid: u32) -> bool {
    let self_pid = std::process::id();
    if pid == 0 || pid == u32::MAX || pid == self_pid {
        return false;
    }
    // SAFETY: `OpenProcess` with `PROCESS_TERMINATE | SYNCHRONIZE` uses plain integer arguments.
    let handle = unsafe { OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, WIN32_FALSE, pid) };
    if is_invalid_handle(handle) {
        return false;
    }
    // SAFETY: `handle` is valid and carries `PROCESS_TERMINATE`.
    let terminated = unsafe { TerminateProcess(handle, TERMINATE_EXIT_CODE) } != WIN32_FALSE;
    if terminated {
        // SAFETY: `handle` carries `SYNCHRONIZE`; bounded wait settles process exit before return.
        let wait_rc = unsafe { WaitForSingleObject(handle, TERMINATE_WAIT_MS) };
        if wait_rc != WAIT_OBJECT_0 {
            tracing::trace!(
                pid,
                wait_rc,
                "WaitForSingleObject after TerminateProcess did not immediately settle"
            );
        }
    }
    close_handle_checked(handle, "terminate_single_process", pid);
    terminated
}

/// Terminates `root_pid` and all transitive descendants (via its attached Win32 Job Object when
/// registered, plus a Toolhelp32 descendant sweep) without spawning external tools.
///
/// Returns `true` if at least one process or job object was actively terminated.
#[must_use]
pub(crate) fn terminate_process_tree(root_pid: u32) -> bool {
    if root_pid == 0 || root_pid == u32::MAX {
        return false;
    }
    let mut terminated_any = false;
    let job_opt = match job_registry().lock() {
        Ok(mut g) => g.remove(&root_pid),
        Err(poisoned) => poisoned.into_inner().remove(&root_pid),
    };
    if let Some(job) = job_opt {
        if job.terminate() {
            terminated_any = true;
        }
        drop(job);
    }
    for _pass in 0..MAX_TREE_KILL_PASSES {
        let pids = collect_process_tree_pids(root_pid);
        let mut killed_this_pass = false;
        for pid in pids {
            if terminate_single_process(pid) {
                terminated_any = true;
                killed_this_pass = true;
            }
        }
        if !killed_this_pass || !is_process_tree_alive(root_pid) {
            break;
        }
    }
    terminated_any
}
