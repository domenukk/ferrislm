//! Zero-copy, dynamically load-balanced parallel loops over borrowed data.
//!
//! [`CpuThreadPool`] tasks are `'static`, so the copying helpers in [`crate::parallelism`] clone
//! inputs into `Arc`s and outputs into per-worker `Vec`s, and split work statically. On a shared
//! host one descheduled worker then stalls the whole barrier. The loops here borrow their data,
//! write outputs in place, and let every participant claim small chunks from an atomic counter
//! (the `ggml` scheduling model), so a slow thread simply claims fewer chunks.

use std::{
    marker::PhantomData,
    sync::atomic::{AtomicUsize, Ordering},
};

use crate::parallelism::{CpuThreadPool, try_enter_parallel_scope};

const MAX_STACK_OFFSET_RANGES: usize = 256;

#[derive(Clone, Copy)]
struct SharedMutPtr<T>(*mut T);

// SAFETY: the pointer is only dereferenced through chunks that the atomic claim counter hands to
// exactly one participant, so sharing it is equivalent to sending disjoint `&mut [T]`s.
unsafe impl<T: Send> Sync for SharedMutPtr<T> {}
// SAFETY: sending the wrapper only moves the pointer; dereferences follow the claim rule above.
unsafe impl<T: Send> Send for SharedMutPtr<T> {}

impl<T> SharedMutPtr<T> {
    /// The base pointer (a method, so closures capture the `Sync` wrapper, not the raw field).
    const fn get(&self) -> *mut T {
        self.0
    }
}

/// Order in which the pool threads claim the items of a dynamically scheduled loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimOrder {
    /// First item first.
    Ascending,
    /// Last item first: causal workloads whose item cost grows with the index start their longest
    /// items while every thread is still free, so no thread is left alone with one at the end.
    Descending,
}

impl ClaimOrder {
    /// The item handed out by the `claim`-th claim of `num_items` items.
    const fn item(self, claim: usize, num_items: usize) -> usize {
        match self {
            Self::Ascending => claim,
            Self::Descending => num_items - 1 - claim,
        }
    }
}

/// Runs `body(item)` once for every `item < num_items`, claimed dynamically by `pool`'s threads
/// in `order`.
///
/// Runs inline when `num_items <= 1` or `pool` has a single participating thread.
fn for_each_claimed_on_pool(
    pool: &CpuThreadPool,
    num_items: usize,
    order: ClaimOrder,
    body: &(dyn Fn(usize) + Sync),
) {
    let next = AtomicUsize::new(0);
    let claim_loop = || {
        loop {
            let claim = next.fetch_add(1, Ordering::Relaxed);
            if claim >= num_items {
                break;
            }
            body(order.item(claim, num_items));
        }
    };
    let participants = pool.num_threads().min(num_items);
    if cfg!(target_arch = "wasm32") || participants <= 1 {
        claim_loop();
        return;
    }
    let local: &(dyn Fn() + Sync) = &claim_loop;
    // SAFETY: `execute_borrowed_task` returns only after every participant finished the task (its
    // barrier also waits when a task panics, and re-raises the panic afterwards), and workers take
    // their task slot without calling it again, so the erased borrow never outlives this frame.
    let erased =
        unsafe { std::mem::transmute::<&(dyn Fn() + Sync), &'static (dyn Fn() + Sync)>(local) };
    pool.execute_borrowed_task(participants, erased);
}

/// Runs `body()` once on every participating thread of the global [`CpuThreadPool`] when no outer
/// parallel scope is active, returning `true` when all pool threads executed `body`.
///
/// When called from inside an already-active parallel scope, executes `body()` inline on the
/// calling thread only and returns `false`.
pub fn broadcast_all_threads(body: &(dyn Fn() + Sync)) -> bool {
    if cfg!(target_arch = "wasm32") {
        body();
        return true;
    }
    if CpuThreadPool::is_in_pool_task() {
        body();
        return false;
    }
    let scope_guard = crate::parallelism::enter_outer_parallel_scope();
    let pool = CpuThreadPool::global();
    let participants = pool.num_threads();
    if participants <= 1 {
        body();
        drop(scope_guard);
        return true;
    }
    // SAFETY: `execute_borrowed_task` returns only after every participant finished `body` at the
    // generation barrier (even when a task panics, before re-raising), and each worker takes its
    // slot without calling it again, so the erased borrow never outlives this stack frame.
    let erased =
        unsafe { std::mem::transmute::<&(dyn Fn() + Sync), &'static (dyn Fn() + Sync)>(body) };
    pool.execute_borrowed_task(participants, erased);
    drop(scope_guard);
    true
}

/// Runs `body(item)` once for every `item < num_items`, claimed dynamically by the global pool
/// threads in `order`.
///
/// Runs inline when there is a single item, a single thread, or an enclosing parallel scope.
fn for_each_claimed(num_items: usize, order: ClaimOrder, body: &(dyn Fn(usize) + Sync)) {
    if num_items <= 1 || cfg!(target_arch = "wasm32") {
        for claim in 0..num_items {
            body(order.item(claim, num_items));
        }
        return;
    }
    let Some(scope_guard) = try_enter_parallel_scope() else {
        for claim in 0..num_items {
            body(order.item(claim, num_items));
        }
        return;
    };
    let pool = CpuThreadPool::global();
    for_each_claimed_on_pool(pool.as_ref(), num_items, order, body);
    drop(scope_guard);
}

fn run_chunks_mut<T, F, R>(data: &mut [T], chunk_len: usize, run: R, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
    R: FnOnce(usize, &(dyn Fn(usize) + Sync)),
{
    let (len, step) = (data.len(), chunk_len.max(1));
    let base = SharedMutPtr(data.as_mut_ptr());
    run(len.div_ceil(step), &|chunk_idx| {
        let start = chunk_idx * step;
        let chunk_ptr = base.get().wrapping_add(start);
        // SAFETY: `chunk_idx` is claimed exactly once, so `[start, start + n)` is disjoint from
        // every other live chunk; it lies inside `data`, which stays mutably borrowed until
        // `run` returns.
        let chunk = unsafe { std::slice::from_raw_parts_mut(chunk_ptr, step.min(len - start)) };
        f(chunk_idx, chunk);
    });
}

/// Runs `f(chunk_idx, chunk)` over consecutive `chunk_len`-element chunks of `data` (the last one
/// may be shorter) on `pool`, writing in place.
pub(crate) fn scoped_chunks_mut_on_pool<T, F>(
    pool: &CpuThreadPool,
    data: &mut [T],
    chunk_len: usize,
    f: F,
) where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    run_chunks_mut(
        data,
        chunk_len,
        |num_chunks, body| {
            for_each_claimed_on_pool(pool, num_chunks, ClaimOrder::Ascending, body);
        },
        f,
    );
}

/// Runs `f(chunk_idx, chunk)` over consecutive `chunk_len`-element chunks of `data` (the last one
/// may be shorter) on the global pool, writing in place.
pub fn scoped_chunks_mut<T, F>(data: &mut [T], chunk_len: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    scoped_chunks_mut_ordered(data, chunk_len, ClaimOrder::Ascending, f);
}

/// [`scoped_chunks_mut`] with the chunks claimed in `order`.
pub fn scoped_chunks_mut_ordered<T, F>(data: &mut [T], chunk_len: usize, order: ClaimOrder, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    run_chunks_mut(
        data,
        chunk_len,
        |num_chunks, body| for_each_claimed(num_chunks, order, body),
        f,
    );
}

/// Chunk geometry of one side of [`scoped_chunks2_mut`].
struct PairedSide<T> {
    base: SharedMutPtr<T>,
    len: usize,
    step: usize,
}

impl<T> PairedSide<T> {
    fn new(data: &mut [T], chunk_len: usize) -> Self {
        Self {
            base: SharedMutPtr(data.as_mut_ptr()),
            len: data.len(),
            step: chunk_len.max(1),
        }
    }

    const fn chunks(&self) -> usize {
        self.len.div_ceil(self.step)
    }

    /// `[start, start + n)` of chunk `idx` (empty past the end).
    fn range(&self, idx: usize) -> (usize, usize) {
        let start = idx.saturating_mul(self.step).min(self.len);
        (start, self.step.min(self.len - start))
    }
}

/// Runs `f(chunk_idx, a_chunk, b_chunk)` over paired chunks of `a` and `b` on the global pool.
///
/// Item `i` covers chunk `i` of `a` (`a_chunk_len` elements) and of `b` (`b_chunk_len` elements),
/// both written in place; a side whose chunks ran out gets an empty slice.
pub fn scoped_chunks2_mut<A, B, F>(
    a: &mut [A],
    a_chunk_len: usize,
    b: &mut [B],
    b_chunk_len: usize,
    f: F,
) where
    A: Send,
    B: Send,
    F: Fn(usize, &mut [A], &mut [B]) + Sync,
{
    let (side_a, side_b) = (
        PairedSide::new(a, a_chunk_len),
        PairedSide::new(b, b_chunk_len),
    );
    let items = side_a.chunks().max(side_b.chunks());
    for_each_claimed(items, ClaimOrder::Ascending, &|idx| {
        let (a_start, a_n) = side_a.range(idx);
        let (b_start, b_n) = side_b.range(idx);
        let (a_ptr, b_ptr) = (
            side_a.base.get().wrapping_add(a_start),
            side_b.base.get().wrapping_add(b_start),
        );
        // SAFETY: `idx` is claimed exactly once, so `[a_start, a_start + a_n)` is disjoint from
        // every other live chunk of `a`; it lies inside `a`, which stays mutably borrowed until
        // `for_each_claimed` returns.
        let a_chunk = unsafe { std::slice::from_raw_parts_mut(a_ptr, a_n) };
        // SAFETY: as above, for `b`.
        let b_chunk = unsafe { std::slice::from_raw_parts_mut(b_ptr, b_n) };
        f(idx, a_chunk, b_chunk);
    });
}

/// Mutable view of the columns `col_start..col_start + cols` of the rows
/// `row_start..row_start + rows` of a row-major matrix.
#[derive(Debug)]
pub struct ColumnBlockMut<'a, T> {
    base: *mut T,
    row_len: usize,
    row_start: usize,
    rows: usize,
    col_start: usize,
    cols: usize,
    _borrow: PhantomData<&'a mut [T]>,
}

impl<'a, T> ColumnBlockMut<'a, T> {
    /// A view of the whole matrix `data` (`[data.len() / row_len, row_len]`).
    #[must_use]
    pub fn whole(data: &'a mut [T], row_len: usize) -> Self {
        let row_len = row_len.max(1);
        Self {
            base: data.as_mut_ptr(),
            row_len,
            row_start: 0,
            rows: data.len().div_euclid(row_len),
            col_start: 0,
            cols: row_len,
            _borrow: PhantomData,
        }
    }

    /// First matrix row covered by this view.
    #[must_use]
    pub const fn row_start(&self) -> usize {
        self.row_start
    }

    /// Number of matrix rows covered by this view.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// First matrix column covered by this view.
    #[must_use]
    pub const fn col_start(&self) -> usize {
        self.col_start
    }

    /// Number of columns covered by this view.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// This view's columns of its `row`-th row (matrix row `row_start + row`), or `None` past
    /// the view's last row.
    pub const fn row_mut(&mut self, row: usize) -> Option<&mut [T]> {
        if row >= self.rows {
            return None;
        }
        let row_ptr = self
            .base
            .wrapping_add((self.row_start + row) * self.row_len + self.col_start);
        // SAFETY: the columns lie inside row `row` of the borrowed matrix, no other view covers
        // them, and the returned borrow is tied to `&mut self`, so it cannot alias another row.
        Some(unsafe { std::slice::from_raw_parts_mut(row_ptr, self.cols) })
    }
}

/// One row-major output matrix of a grouped block dispatch: `data` has `row_len` columns and is
/// split into blocks of `block_cols` columns by `block_rows` rows (the last ones may be smaller).
#[derive(Debug)]
pub struct ColumnSplit<'a, T> {
    /// The borrowed matrix.
    pub data: &'a mut [T],
    /// Columns per matrix row.
    pub row_len: usize,
    /// Columns per block.
    pub block_cols: usize,
    /// Rows per block ([`Self::ALL_ROWS`] keeps every row in one block).
    pub block_rows: usize,
}

impl<T> ColumnSplit<'_, T> {
    /// [`Self::block_rows`] value for blocks spanning every matrix row.
    pub const ALL_ROWS: usize = usize::MAX;
}

/// Geometry of one [`ColumnSplit`] with its data erased to a shareable pointer.
#[derive(Clone, Copy)]
struct SplitGeometry<T> {
    base: SharedMutPtr<T>,
    row_len: usize,
    rows: usize,
    col_step: usize,
    row_step: usize,
    row_blocks: usize,
    blocks: usize,
}

impl<T> SplitGeometry<T> {
    fn of(split: &mut ColumnSplit<'_, T>) -> Self {
        let (row_len, col_step) = (split.row_len.max(1), split.block_cols.max(1));
        let rows = split.data.len().div_euclid(row_len);
        let row_step = split.block_rows.clamp(1, rows.max(1));
        let row_blocks = rows.div_ceil(row_step);
        Self {
            base: SharedMutPtr(split.data.as_mut_ptr()),
            row_len,
            rows,
            col_step,
            row_step,
            row_blocks,
            blocks: row_len.div_ceil(col_step) * row_blocks,
        }
    }

    /// Column-block index and view of block `item` (row blocks of a column block are adjacent).
    const fn block(&self, item: usize) -> (usize, ColumnBlockMut<'_, T>) {
        let (col_block, row_block) = (
            item.div_euclid(self.row_blocks),
            item.rem_euclid(self.row_blocks),
        );
        let (col_start, row_start) = (col_block * self.col_step, row_block * self.row_step);
        let cols = if self.col_step < self.row_len - col_start {
            self.col_step
        } else {
            self.row_len - col_start
        };
        let rows = if self.row_step < self.rows - row_start {
            self.row_step
        } else {
            self.rows - row_start
        };
        let view = ColumnBlockMut {
            base: self.base.get(),
            row_len: self.row_len,
            row_start,
            rows,
            col_start,
            cols,
            _borrow: PhantomData,
        };
        (col_block, view)
    }
}

/// Runs `f(split_idx, col_block_idx, block)` over the blocks of every matrix in one dispatch.
///
/// Projections that share an input (`q`/`k`/`v`, `gate`/`up`) thereby pay for a single barrier.
pub fn scoped_column_block_groups_mut<T, F, const N: usize>(splits: [ColumnSplit<'_, T>; N], f: F)
where
    T: Send,
    F: Fn(usize, usize, ColumnBlockMut<'_, T>) + Sync,
{
    let mut splits = splits;
    let geometry = splits.each_mut().map(SplitGeometry::of);
    let total: usize = geometry.iter().map(|g| g.blocks).sum();
    for_each_claimed(total, ClaimOrder::Ascending, &|item| {
        let mut local = item;
        for (split_idx, split) in geometry.iter().enumerate() {
            if local < split.blocks {
                let (col_block, view) = split.block(local);
                f(split_idx, col_block, view);
                return;
            }
            local -= split.blocks;
        }
    });
}

/// Splits `split.data` into its blocks and runs `f(col_block_idx, block)` for each on the global
/// pool.
///
/// This is the output split of a matrix product `Y[tokens, N]` by output feature (and, for
/// matrices too narrow to occupy every thread, by token).
pub fn scoped_column_blocks_mut<T, F>(split: ColumnSplit<'_, T>, f: F)
where
    T: Send,
    F: Fn(usize, ColumnBlockMut<'_, T>) + Sync,
{
    scoped_column_block_groups_mut([split], |_split, block_idx, block| f(block_idx, block));
}

/// Runs `f(range_idx, slice)` in parallel over non-empty offset ranges of `data`.
///
/// Each included `range_idx` (`include(range_idx) == true`) receives the disjoint slice
/// `(offsets[range_idx] as usize * stride)..(offsets[range_idx + 1] as usize * stride)`.
/// `offsets` must be monotonically non-decreasing and fit within `data.len()`.
pub fn scoped_offset_ranges_mut<T, P, F>(
    data: &mut [T],
    offsets: &[u32],
    stride: usize,
    include: P,
    f: F,
) where
    T: Send,
    P: Fn(usize) -> bool,
    F: Fn(usize, &mut [T]) + Sync,
{
    if stride == 0
        || offsets.len() < 2
        || !offsets
            .iter()
            .zip(offsets.iter().skip(1))
            .all(|(&start_off, &end_off)| start_off <= end_off)
    {
        return;
    }
    let Some(&last_offset) = offsets.last() else {
        return;
    };
    let Some(total_end) = (last_offset as usize).checked_mul(stride) else {
        return;
    };
    if total_end > data.len() {
        return;
    }

    let num_ranges = offsets.len() - 1;
    let mut stack_active = [0usize; MAX_STACK_OFFSET_RANGES];
    let mut heap_active = Vec::new();
    let active_slice: &[usize] = if num_ranges <= MAX_STACK_OFFSET_RANGES {
        let mut count = 0usize;
        for (idx, (&start_off, &end_off)) in offsets.iter().zip(offsets.iter().skip(1)).enumerate()
        {
            if start_off < end_off
                && include(idx)
                && let Some(slot) = stack_active.get_mut(count)
            {
                *slot = idx;
                count += 1;
            }
        }
        let Some(sub) = stack_active.get(..count) else {
            return;
        };
        sub
    } else {
        heap_active.extend(
            offsets
                .iter()
                .zip(offsets.iter().skip(1))
                .enumerate()
                .filter_map(|(idx, (&start_off, &end_off))| {
                    (start_off < end_off && include(idx)).then_some(idx)
                }),
        );
        &heap_active
    };

    if active_slice.is_empty() {
        return;
    }

    let base = SharedMutPtr(data.as_mut_ptr());
    for_each_claimed(active_slice.len(), ClaimOrder::Ascending, &|item| {
        let Some(&range_idx) = active_slice.get(item) else {
            return;
        };
        let (Some(&start_off), Some(&end_off)) =
            (offsets.get(range_idx), offsets.get(range_idx + 1))
        else {
            return;
        };
        let start = (start_off as usize) * stride;
        let len = ((end_off - start_off) as usize) * stride;
        let ptr = base.get().wrapping_add(start);
        // SAFETY: `offsets` was verified above to be monotonically non-decreasing with
        // `total_end <= data.len()`, and `active_slice` contains strictly increasing indices
        // claimed at most once via `for_each_claimed`, so `[start, start + len)` is in-bounds
        // and disjoint from every other live slice.
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
        f(range_idx, slice);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scoped_offset_ranges_mut_writes_disjoint_variable_length_slices() {
        let offsets = [0u32, 2, 2, 5, 6];
        let stride = 4usize;
        let mut data = vec![0usize; 6 * stride];

        scoped_offset_ranges_mut(
            &mut data,
            &offsets,
            stride,
            |range_idx| range_idx < offsets.len(),
            |range_idx, slice| {
                for v in slice.iter_mut() {
                    *v = (range_idx + 1) * 10;
                }
            },
        );

        assert_eq!(data.get(0..8), Some([10usize; 8].as_slice()));
        assert_eq!(data.get(8..20), Some([30usize; 12].as_slice()));
        assert_eq!(data.get(20..24), Some([40usize; 4].as_slice()));
    }

    #[test]
    fn test_broadcast_all_threads_executes_once_per_pool_participant() {
        let pool = CpuThreadPool::global();
        let expected = pool.num_threads();
        let visits = AtomicUsize::new(0);
        let ran_all = broadcast_all_threads(&|| {
            visits.fetch_add(1, Ordering::Relaxed);
        });
        assert!(ran_all, "outer broadcast must reach all pool participants");
        assert_eq!(visits.load(Ordering::Relaxed), expected);
    }
}
