//! Persistent 4-worker multi-queue `pread` I/O pool for `LowRamStream` (`L195.C`).
//!
//! Eliminates QD=1 serial `pread` stalls on UFS 3.1 / NVMe flash and enables true overlap of
//! `read_experts_sorted` expert streaming with `project_active_d` (`D` group `pread` + SIMD GEMV)
//! in 100% safe Rust without contending for [`flm_common::parallelism::CpuThreadPool`] compute threads.

use std::{
    collections::VecDeque,
    fs::File,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread::JoinHandle,
};

use flm_common::{Error, Result, parallel_scoped::scoped_chunks_mut};

use super::{
    coalesce_sorted_expert_runs, drop_file_cache_range, pread_file_exact,
    should_drop_streamed_page_cache,
};

/// Persistent background `pread` worker count (`4`: saturates UFS 3.1 / NVMe multi-queue IOPS).
const LOW_RAM_IO_WORKERS: usize = 4;
/// Reusable safe bounce-buffer slots for coalesced per-token routed expert runs (`<= 32`).
const MAX_ASYNC_EXPERT_RUN_SLOTS: usize = 32;

struct IoBatchState {
    remaining: AtomicUsize,
    first_error: Mutex<Option<Error>>,
    done_mtx: Mutex<bool>,
    done_cv: Condvar,
}

impl IoBatchState {
    fn new(count: usize) -> Arc<Self> {
        Arc::new(Self {
            remaining: AtomicUsize::new(count),
            first_error: Mutex::new(None),
            done_mtx: Mutex::new(count == 0),
            done_cv: Condvar::new(),
        })
    }

    fn complete_one(&self, maybe_err: Result<()>) {
        if let Err(err) = maybe_err {
            let mut guard = match self.first_error.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if guard.is_none() {
                *guard = Some(err);
            }
        }
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let mut done = match self.done_mtx.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            *done = true;
            drop(done);
            self.done_cv.notify_all();
        }
    }

    fn wait_done(&self) {
        if self.remaining.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut done = match self.done_mtx.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        while !*done {
            done = match self.done_cv.wait(done) {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
        }
        drop(done);
    }

    fn take_result(&self) -> Result<()> {
        self.wait_done();
        let mut guard = match self.first_error.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        match guard.take() {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

struct IoWorkItem {
    slot_idx: usize,
    file_offset: u64,
    byte_len: usize,
    batch: Arc<IoBatchState>,
}

struct IoQueueShared {
    queue: Mutex<IoQueueInner>,
    cv: Condvar,
    slot_bufs: Vec<Mutex<Vec<u8>>>,
}

struct IoQueueInner {
    items: VecDeque<IoWorkItem>,
    shutdown: bool,
}

fn execute_work_item(item: &IoWorkItem, shared: &IoQueueShared, experts_file: &File) {
    let res = match shared.slot_bufs.get(item.slot_idx) {
        Some(slot_mtx) => {
            let mut buf = match slot_mtx.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if buf.len() < item.byte_len {
                buf.resize(item.byte_len, 0u8);
            }
            match buf.get_mut(..item.byte_len) {
                Some(dst_slice) => {
                    pread_file_exact(experts_file, item.file_offset, dst_slice, false)
                }
                None => Err(Error::InvalidShape(
                    "LowRamIoPool slot buffer resize invariant violated".to_owned(),
                )),
            }
        }
        None => Err(Error::InvalidShape(format!(
            "LowRamIoPool slot_idx {} out of bounds",
            item.slot_idx
        ))),
    };
    item.batch.complete_one(res);
}

fn io_worker_loop(shared: &IoQueueShared, experts_file: &File) {
    loop {
        let next_item = {
            let mut guard = match shared.queue.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            loop {
                if let Some(item) = guard.items.pop_front() {
                    break Some(item);
                }
                if guard.shutdown {
                    break None;
                }
                guard = match shared.cv.wait(guard) {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
            }
        };
        let Some(item) = next_item else {
            return;
        };
        execute_work_item(&item, shared, experts_file);
    }
}

/// Persistent multi-thread `pread` pool for `LowRamStream` expert and `D`/`U` streaming (`L195.C`).
pub struct LowRamIoPool {
    shared: Arc<IoQueueShared>,
    experts_file: File,
    du_file: Option<File>,
    workers: Vec<JoinHandle<()>>,
}

impl std::fmt::Debug for LowRamIoPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LowRamIoPool")
            .field("workers", &self.workers.len())
            .finish_non_exhaustive()
    }
}

impl LowRamIoPool {
    /// Start `LOW_RAM_IO_WORKERS` persistent background `pread` workers.
    pub(crate) fn start(experts_file: &File, du_file: Option<&File>) -> Result<Self> {
        let caller_experts = experts_file.try_clone().map_err(Error::Io)?;
        let caller_du = match du_file {
            Some(f) => Some(f.try_clone().map_err(Error::Io)?),
            None => None,
        };
        let slot_bufs = (0..MAX_ASYNC_EXPERT_RUN_SLOTS)
            .map(|_idx| Mutex::new(Vec::new()))
            .collect();
        let shared = Arc::new(IoQueueShared {
            queue: Mutex::new(IoQueueInner {
                items: VecDeque::with_capacity(MAX_ASYNC_EXPERT_RUN_SLOTS),
                shutdown: false,
            }),
            cv: Condvar::new(),
            slot_bufs,
        });
        let mut workers = Vec::with_capacity(LOW_RAM_IO_WORKERS);
        for idx in 0..LOW_RAM_IO_WORKERS {
            let w_exp = experts_file.try_clone().map_err(Error::Io)?;
            let w_shared = Arc::clone(&shared);
            let handle = std::thread::Builder::new()
                .name(format!("flm-strata-pread-{idx}"))
                .spawn(move || io_worker_loop(&w_shared, &w_exp))
                .map_err(Error::Io)?;
            workers.push(handle);
        }
        Ok(Self {
            shared,
            experts_file: caller_experts,
            du_file: caller_du,
            workers,
        })
    }

    /// Release any cached staging buffers inside `slot_bufs` on `trim_memory()`.
    pub(crate) fn trim_buffers(&self) -> u64 {
        let mut freed = 0u64;
        for slot_mtx in &self.shared.slot_bufs {
            let mut guard = match slot_mtx.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            freed = freed.saturating_add(guard.capacity() as u64);
            *guard = Vec::new();
        }
        freed
    }

    /// Read `active_groups` (`group_bytes` each) from `layer_base_off` directly into `dst_packed` in parallel.
    pub(crate) fn read_du_groups_parallel(
        &self,
        layer_base_off: u64,
        group_bytes: usize,
        active_groups: &[usize],
        dst_packed: &mut [u8],
    ) -> Result<()> {
        let n_act = active_groups.len();
        if n_act == 0 || group_bytes == 0 {
            return Ok(());
        }
        let du_f = self.du_file.as_ref().ok_or_else(|| {
            Error::Config("LowRamIoPool missing unmapped latent_dense file".to_owned())
        })?;
        let drop_cache = should_drop_streamed_page_cache(n_act * group_bytes);
        if n_act == 1 {
            let grp = active_groups.first().copied().unwrap_or(0);
            let file_off = layer_base_off + (grp as u64) * (group_bytes as u64);
            let dst = dst_packed.get_mut(..group_bytes).ok_or_else(|| {
                Error::InvalidShape("du staging buffer smaller than group_bytes".to_owned())
            })?;
            return pread_file_exact(du_f, file_off, dst, drop_cache);
        }

        let need_len = n_act * group_bytes;
        let Some(dst_active) = dst_packed.get_mut(..need_len) else {
            return Err(Error::InvalidShape(format!(
                "du staging len {} < needed {need_len}",
                dst_packed.len()
            )));
        };
        let first_err: Mutex<Option<Error>> = Mutex::new(None);
        scoped_chunks_mut(dst_active, group_bytes, |slot, dst_slot| {
            let Some(&grp) = active_groups.get(slot) else {
                return;
            };
            let file_off = layer_base_off + (grp as u64) * (group_bytes as u64);
            if let Err(err) = pread_file_exact(du_f, file_off, dst_slot, drop_cache) {
                let mut guard = match first_err.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                if guard.is_none() {
                    *guard = Some(err);
                }
            }
        });
        let maybe_err = match first_err.into_inner() {
            Ok(e) => e,
            Err(p) => p.into_inner(),
        };
        match maybe_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// Enqueue asynchronous coalesced `pread`s of `sorted_eids` on persistent background I/O threads,
    /// returning immediately so the caller can overlap `project_active_d` compute on the CPU!
    pub(crate) fn begin_read_experts_sorted<'a>(
        &'a self,
        layer_offset: u64,
        blob_bytes: usize,
        sorted_eids: &[usize],
        dst_all: &'a mut [u8],
    ) -> Result<PendingExpertsRead<'a>> {
        let count = sorted_eids.len();
        let total_bytes = count * blob_bytes;
        let dst_len = dst_all.len();
        let dst_sub = dst_all.get_mut(..total_bytes).ok_or_else(|| {
            Error::InvalidShape(format!("experts_buf len {dst_len} < needed {total_bytes}"))
        })?;
        if total_bytes == 0 {
            return Ok(PendingExpertsRead {
                pool: None,
                layer_offset,
                blob_bytes,
                runs: Vec::new(),
                dst_sub,
                batch: None,
            });
        }
        let runs = coalesce_sorted_expert_runs(sorted_eids);
        if runs.len() > MAX_ASYNC_EXPERT_RUN_SLOTS {
            let drop_cache = should_drop_streamed_page_cache(total_bytes);
            for &(first_eid, slot_start, run_count) in &runs {
                let file_off = layer_offset + (first_eid as u64) * (blob_bytes as u64);
                let byte_len = run_count * blob_bytes;
                let run_dst = dst_sub
                    .get_mut(slot_start * blob_bytes..slot_start * blob_bytes + byte_len)
                    .ok_or_else(|| {
                        Error::InvalidShape("expert run slice out of bounds".to_owned())
                    })?;
                pread_file_exact(&self.experts_file, file_off, run_dst, drop_cache)?;
            }
            return Ok(PendingExpertsRead {
                pool: None,
                layer_offset,
                blob_bytes,
                runs: Vec::new(),
                dst_sub,
                batch: None,
            });
        }

        let batch = IoBatchState::new(runs.len());
        {
            let mut guard = match self.shared.queue.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            for (slot_idx, &(first_eid, _slot_start, run_count)) in runs.iter().enumerate() {
                guard.items.push_back(IoWorkItem {
                    slot_idx,
                    file_offset: layer_offset + (first_eid as u64) * (blob_bytes as u64),
                    byte_len: run_count * blob_bytes,
                    batch: Arc::clone(&batch),
                });
            }
        }
        self.shared.cv.notify_all();
        Ok(PendingExpertsRead {
            pool: Some(self),
            layer_offset,
            blob_bytes,
            runs,
            dst_sub,
            batch: Some(batch),
        })
    }
}

impl Drop for LowRamIoPool {
    fn drop(&mut self) {
        {
            let mut guard = match self.shared.queue.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.shutdown = true;
        }
        self.shared.cv.notify_all();
        for handle in self.workers.drain(..) {
            if let Err(_panic) = handle.join() {
                tracing::warn!("flm-strata-pread worker panicked during shutdown");
            }
        }
    }
}

/// RAII handle for an in-flight `read_experts_sorted` batch borrowing `staging.experts_buf` (`L195.C`).
pub(crate) struct PendingExpertsRead<'a> {
    pool: Option<&'a LowRamIoPool>,
    layer_offset: u64,
    blob_bytes: usize,
    runs: Vec<(usize, usize, usize)>,
    dst_sub: &'a mut [u8],
    batch: Option<Arc<IoBatchState>>,
}

impl<'a> PendingExpertsRead<'a> {
    /// Construct an already-completed `PendingExpertsRead` over `dst_all[..total_bytes]`.
    pub(crate) fn ready(dst_all: &'a mut [u8], total_bytes: usize) -> Result<Self> {
        let dst_len = dst_all.len();
        let dst_sub = dst_all.get_mut(..total_bytes).ok_or_else(|| {
            Error::InvalidShape(format!("experts_buf len {dst_len} < needed {total_bytes}"))
        })?;
        Ok(Self {
            pool: None,
            layer_offset: 0,
            blob_bytes: 0,
            runs: Vec::new(),
            dst_sub,
            batch: None,
        })
    }

    /// Help drain any remaining items, wait for all in-flight expert `pread`s, copy completed runs
    /// into `dst_sub`, apply conditional `DontNeed` eviction, and return the staged byte slice.
    pub(crate) fn wait(mut self) -> Result<&'a [u8]> {
        if let (Some(pool), Some(batch)) = (self.pool, self.batch.take()) {
            while batch.remaining.load(Ordering::Acquire) > 0 {
                let popped = {
                    let mut guard = match pool.shared.queue.lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    guard.items.pop_front()
                };
                match popped {
                    Some(item) => execute_work_item(&item, &pool.shared, &pool.experts_file),
                    None => break,
                }
            }
            batch.take_result()?;
            let total_bytes = self.dst_sub.len();
            for (slot_idx, &(_first_eid, slot_start, run_count)) in self.runs.iter().enumerate() {
                let byte_len = run_count * self.blob_bytes;
                let dst_off = slot_start * self.blob_bytes;
                let run_dst = self
                    .dst_sub
                    .get_mut(dst_off..dst_off + byte_len)
                    .ok_or_else(|| {
                        Error::InvalidShape("expert run destination out of bounds".to_owned())
                    })?;
                let slot_mtx = pool.shared.slot_bufs.get(slot_idx).ok_or_else(|| {
                    Error::InvalidShape("expert run slot index out of bounds".to_owned())
                })?;
                let slot_guard = match slot_mtx.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                let src_slice = slot_guard.get(..byte_len).ok_or_else(|| {
                    Error::InvalidShape("expert run slot buffer shorter than byte_len".to_owned())
                })?;
                run_dst.copy_from_slice(src_slice);
                drop(slot_guard);
            }
            if should_drop_streamed_page_cache(total_bytes) {
                for &(first_eid, _slot_start, run_count) in &self.runs {
                    let file_off =
                        self.layer_offset + (first_eid as u64) * (self.blob_bytes as u64);
                    drop_file_cache_range(
                        &pool.experts_file,
                        file_off,
                        (run_count * self.blob_bytes) as u64,
                    );
                }
            }
        }
        let dst_ptr_slice: &'a mut [u8] = std::mem::take(&mut self.dst_sub);
        Ok(dst_ptr_slice)
    }
}

impl Drop for PendingExpertsRead<'_> {
    fn drop(&mut self) {
        if let Some(ref batch) = self.batch {
            batch.wait_done();
        }
    }
}
