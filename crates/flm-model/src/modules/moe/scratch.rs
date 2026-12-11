//! Preallocated heap workspace for [`super::MoeBlock`] when a model dimension exceeds the
//! stack fast-path bounds (`MAX_STACK_*`).
//!
//! The stack path (fixed-size arrays inside the forward functions) is always preferred. When a
//! dimension is larger than its bound the block does **not** allocate per token: it owns one
//! [`MoeScratch`] sized from its shape at construction, reused for every forward call, and the
//! choice is observable through [`super::MoeBlock::scratch_mode`].

use std::sync::{
    Mutex, MutexGuard, PoisonError,
    atomic::{AtomicUsize, Ordering},
};

const TILE_ROW_ALIGNMENT: usize = 4;

/// Largest `num_experts` served by the stack router scratch (`[f32; N]` logits / scores / order).
pub const MAX_STACK_EXPERTS: usize = 256;

/// Largest router `top_k` served by the stack index / weight arrays.
pub const MAX_STACK_TOP_K: usize = 16;

/// Largest routing group count (`n_group`) served by the stack group-score arrays.
pub const MAX_STACK_ROUTING_GROUPS: usize = 16;

/// Largest `max(moe_intermediate_size, shared_intermediate_size)` served by the stack expert
/// gate / up / intermediate scratch.
pub const MAX_STACK_INTERMEDIATE: usize = 2048;

/// Largest `hidden_size` served by the stack expert-output scratch.
pub const MAX_STACK_HIDDEN: usize = 2048;

/// Backing store a [`super::MoeBlock`] forward uses for its working arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeScratchMode {
    /// Every dimension fits its `MAX_STACK_*` bound; the forward path never touches the heap.
    Stack,
    /// At least one dimension exceeds its bound; the block reuses a heap workspace of
    /// `bytes` bytes allocated once (at construction or on the first call after a shape change).
    Heap {
        /// Total bytes held by the reusable workspace.
        bytes: usize,
    },
}

/// Shape a [`MoeScratch`] must be able to serve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeScratchDims {
    /// Routed expert count (router logits / scores length).
    pub num_experts: usize,
    /// Experts activated per token (routing index / weight length).
    pub top_k: usize,
    /// Routing group count for group-limited routing.
    pub n_group: usize,
    /// `max(moe_intermediate_size, shared_intermediate_size)`.
    pub max_intermediate: usize,
    /// Hidden size (expert output length).
    pub hidden_size: usize,
}

const fn heap_len(dim: usize, stack_bound: usize) -> usize {
    if dim > stack_bound { dim } else { 0 }
}

fn grow<T: Copy + Default>(v: &mut Vec<T>, len: usize) {
    if v.len() < len {
        v.resize(len, T::default());
    }
}

/// Router-internal arrays (scores, ordering, group scores, `u32` indices) for shapes beyond
/// [`MAX_STACK_EXPERTS`] / [`MAX_STACK_ROUTING_GROUPS`] / [`MAX_STACK_TOP_K`].
#[derive(Debug, Clone, Default)]
pub struct RouterScratch {
    /// Sigmoid scores before bias (`num_experts > MAX_STACK_EXPERTS`).
    pub(super) raw_scores: Vec<f32>,
    /// Biased selection scores (`num_experts > MAX_STACK_EXPERTS`).
    pub(super) select_scores: Vec<f32>,
    /// Expert permutation sorted by selection score (`num_experts > MAX_STACK_EXPERTS`).
    pub(super) expert_order: Vec<usize>,
    /// Group scores (`n_group > MAX_STACK_ROUTING_GROUPS`).
    pub(super) group_scores: Vec<f32>,
    /// Group permutation (`n_group > MAX_STACK_ROUTING_GROUPS`).
    pub(super) group_order: Vec<usize>,
    /// Selected expert indices as `u32` for the softmax kernel (`top_k > MAX_STACK_TOP_K`).
    pub(super) indices_u32: Vec<u32>,
}

impl RouterScratch {
    /// Router scratch for `num_experts` experts, `n_group` groups and `top_k` selections;
    /// allocates only the vectors whose dimension exceeds its stack bound.
    #[must_use]
    pub fn for_dims(num_experts: usize, n_group: usize, top_k: usize) -> Self {
        let mut scratch = Self::default();
        scratch.grow_to(num_experts, n_group, top_k);
        scratch
    }

    pub(super) fn grow_to(&mut self, num_experts: usize, n_group: usize, top_k: usize) {
        let experts = heap_len(num_experts, MAX_STACK_EXPERTS);
        grow(&mut self.raw_scores, experts);
        grow(&mut self.select_scores, experts);
        grow(&mut self.expert_order, experts);
        let groups = heap_len(n_group, MAX_STACK_ROUTING_GROUPS);
        grow(&mut self.group_scores, groups);
        grow(&mut self.group_order, groups);
        grow(&mut self.indices_u32, heap_len(top_k, MAX_STACK_TOP_K));
    }

    const fn heap_bytes(&self) -> usize {
        (self.raw_scores.len() + self.select_scores.len() + self.group_scores.len())
            * size_of::<f32>()
            + (self.expert_order.len() + self.group_order.len()) * size_of::<usize>()
            + self.indices_u32.len() * size_of::<u32>()
    }
}

/// Routing-decision arrays: router logits and the selected indices / weights, plus the
/// router-internal [`RouterScratch`].
#[derive(Debug, Clone, Default)]
pub struct RoutingScratch {
    /// Router logits (`num_experts > MAX_STACK_EXPERTS`).
    pub(super) logits: Vec<f32>,
    /// Selected expert indices (`top_k > MAX_STACK_TOP_K`).
    pub(super) indices: Vec<usize>,
    /// Selected expert weights (`top_k > MAX_STACK_TOP_K`).
    pub(super) weights: Vec<f32>,
    /// Router-internal arrays.
    pub(super) router: RouterScratch,
}

impl RoutingScratch {
    fn grow_to(&mut self, dims: MoeScratchDims) {
        grow(
            &mut self.logits,
            heap_len(dims.num_experts, MAX_STACK_EXPERTS),
        );
        let top_k = heap_len(dims.top_k, MAX_STACK_TOP_K);
        grow(&mut self.indices, top_k);
        grow(&mut self.weights, top_k);
        self.router
            .grow_to(dims.num_experts, dims.n_group, dims.top_k);
    }

    const fn heap_bytes(&self) -> usize {
        (self.logits.len() + self.weights.len()) * size_of::<f32>()
            + self.indices.len() * size_of::<usize>()
            + self.router.heap_bytes()
    }
}

/// Expert-evaluation arrays for shapes beyond [`MAX_STACK_INTERMEDIATE`] / [`MAX_STACK_HIDDEN`].
#[derive(Debug, Clone, Default)]
pub struct ExpertScratch {
    /// Gate projection scratch (`max_intermediate > MAX_STACK_INTERMEDIATE`).
    pub(super) gate: Vec<f32>,
    /// Up projection scratch (`max_intermediate > MAX_STACK_INTERMEDIATE`).
    pub(super) up: Vec<f32>,
    /// `swiglu` intermediate scratch (`max_intermediate > MAX_STACK_INTERMEDIATE`).
    pub(super) inter: Vec<f32>,
    /// Expert output scratch (`hidden_size > MAX_STACK_HIDDEN`).
    pub(super) out: Vec<f32>,
}

impl ExpertScratch {
    fn grow_to(&mut self, dims: MoeScratchDims) {
        let inter = heap_len(dims.max_intermediate, MAX_STACK_INTERMEDIATE);
        grow(&mut self.gate, inter);
        grow(&mut self.up, inter);
        grow(&mut self.inter, inter);
        grow(&mut self.out, heap_len(dims.hidden_size, MAX_STACK_HIDDEN));
    }

    const fn heap_bytes(&self) -> usize {
        (self.gate.len() + self.up.len() + self.inter.len() + self.out.len()) * size_of::<f32>()
    }
}

/// Maximum number of routed experts supported by pre-allocated CSR batch workspace.
pub const MAX_EXPERTS: usize = 256;

/// Assignment of a token to an expert slot within a CSR batch.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TokenSlotAssignment {
    /// Token index within the batch ($[0, M)$).
    pub tok_idx: u32,
    /// Routing weight $g_{t, s}$ allocated to this expert.
    pub weight: f32,
}

impl TokenSlotAssignment {
    /// Creates a new assignment.
    #[must_use]
    pub const fn new(tok_idx: u32, weight: f32) -> Self {
        Self { tok_idx, weight }
    }
}

/// Pre-allocated CSR routing workspace and reusable batch execution buffers.
#[derive(Debug, Clone)]
pub struct MoeBatchScratch {
    /// Histogram of token assignments per expert.
    pub expert_counts: [u32; MAX_EXPERTS],
    /// CSR prefix-sum offsets per expert: slice for expert `e` is `expert_offsets[e]..expert_offsets[e + 1]`.
    pub expert_offsets: [u32; MAX_EXPERTS + 1],
    /// Flattened CSR assignments mapping expert rows back to tokens and weights.
    pub flat_token_slots: Vec<TokenSlotAssignment>,
    /// Contiguous gathered input activations for a single routed expert batch (`[num_tokens, hidden_size]`).
    pub gathered_x_arena: Vec<f32>,
    /// Contiguous expert outputs for a single routed expert batch before scatter-scale-add (`[num_tokens, hidden_size]`).
    pub exp_out_arena: Vec<f32>,
    /// Intermediate router logits for the batch or single token (`num_experts`).
    pub computed_logits: Vec<f32>,
    /// Flat selected expert indices across all tokens (`[num_tokens * top_k]`).
    pub selected_indices: Vec<usize>,
    /// Flat selected expert weights across all tokens (`[num_tokens * top_k]`).
    pub selected_weights: Vec<f32>,
    /// Intermediate gate buffer for routed expert execution.
    pub expert_gate: Vec<f32>,
    /// Intermediate up buffer for routed expert execution.
    pub expert_up: Vec<f32>,
    /// Intermediate swiglu buffer for routed expert execution.
    pub expert_inter: Vec<f32>,
    /// Intermediate gate buffer for shared expert execution (`[num_tokens * shared_inter]`).
    pub shared_gate: Vec<f32>,
    /// Intermediate up buffer for shared expert execution (`[num_tokens * shared_inter]`).
    pub shared_up: Vec<f32>,
    /// Intermediate swiglu buffer for shared expert execution (`[num_tokens * shared_inter]`).
    pub shared_inter: Vec<f32>,
    /// Intermediate output buffer for shared expert execution (`[num_tokens * hidden_size]`).
    pub shared_out: Vec<f32>,
}

impl Default for MoeBatchScratch {
    fn default() -> Self {
        Self {
            expert_counts: [0u32; MAX_EXPERTS],
            expert_offsets: [0u32; MAX_EXPERTS + 1],
            flat_token_slots: Vec::new(),
            gathered_x_arena: Vec::new(),
            exp_out_arena: Vec::new(),
            computed_logits: Vec::new(),
            selected_indices: Vec::new(),
            selected_weights: Vec::new(),
            expert_gate: Vec::new(),
            expert_up: Vec::new(),
            expert_inter: Vec::new(),
            shared_gate: Vec::new(),
            shared_up: Vec::new(),
            shared_inter: Vec::new(),
            shared_out: Vec::new(),
        }
    }
}

impl MoeBatchScratch {
    /// Sized workspace for batch execution of up to `num_tokens` tokens.
    #[must_use]
    pub fn for_batch(
        num_tokens: usize,
        num_experts: usize,
        top_k: usize,
        hidden_size: usize,
        moe_intermediate: usize,
        shared_intermediate: usize,
    ) -> Self {
        let mut scratch = Self::default();
        if scratch.ensure_for(
            num_tokens,
            num_experts,
            top_k,
            hidden_size,
            moe_intermediate,
            shared_intermediate,
        ) {
            tracing::trace!(
                num_tokens,
                bytes = scratch.heap_bytes(),
                "Initialized MoeBatchScratch capacity"
            );
        }
        scratch
    }

    /// Ensures all vectors have at least the capacity required for the given batch shape.
    /// Returns `true` if any vector was reallocated.
    pub fn ensure_for(
        &mut self,
        num_tokens: usize,
        num_experts: usize,
        top_k: usize,
        hidden_size: usize,
        moe_intermediate: usize,
        shared_intermediate: usize,
    ) -> bool {
        let before_bytes = self.heap_bytes();
        let total_slots = num_tokens.saturating_mul(top_k);
        let per_expert_arena = total_slots.saturating_mul(hidden_size);
        grow(&mut self.flat_token_slots, total_slots);
        grow(&mut self.gathered_x_arena, per_expert_arena);
        grow(&mut self.exp_out_arena, per_expert_arena);
        grow(&mut self.selected_indices, total_slots);
        grow(&mut self.selected_weights, total_slots);
        grow(&mut self.computed_logits, num_experts);

        let max_expert_inter = num_tokens.saturating_mul(moe_intermediate);
        grow(&mut self.expert_gate, max_expert_inter);
        grow(&mut self.expert_up, max_expert_inter);
        grow(&mut self.expert_inter, max_expert_inter);

        if shared_intermediate > 0 {
            let shared_inter_total = num_tokens.saturating_mul(shared_intermediate);
            grow(&mut self.shared_gate, shared_inter_total);
            grow(&mut self.shared_up, shared_inter_total);
            grow(&mut self.shared_inter, shared_inter_total);
            grow(&mut self.shared_out, num_tokens.saturating_mul(hidden_size));
        }
        self.heap_bytes() != before_bytes
    }

    /// Total heap bytes held by the batch scratch buffers.
    #[must_use]
    pub const fn heap_bytes(&self) -> usize {
        self.flat_token_slots.len() * size_of::<TokenSlotAssignment>()
            + (self.gathered_x_arena.len()
                + self.exp_out_arena.len()
                + self.selected_weights.len()
                + self.computed_logits.len()
                + self.expert_gate.len()
                + self.expert_up.len()
                + self.expert_inter.len()
                + self.shared_gate.len()
                + self.shared_up.len()
                + self.shared_inter.len()
                + self.shared_out.len())
                * size_of::<f32>()
            + self.selected_indices.len() * size_of::<usize>()
    }
}

/// Heap workspace for the dimensions that do not fit the stack bounds.
///
/// Every vector stays **empty (no allocation)** while its dimension fits the corresponding
/// `MAX_STACK_*` bound, so a block whose shape is fully stack-served costs nothing here.
#[derive(Debug, Clone, Default)]
pub struct MoeScratch {
    /// Routing-decision arrays.
    pub(super) routing: RoutingScratch,
    /// Expert-evaluation arrays.
    pub(super) expert: ExpertScratch,
    /// Batched MoE routing and execution scratch.
    pub batch: MoeBatchScratch,
}

impl std::ops::Deref for MoeScratch {
    type Target = MoeBatchScratch;

    fn deref(&self) -> &Self::Target {
        &self.batch
    }
}

impl std::ops::DerefMut for MoeScratch {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.batch
    }
}

impl MoeScratch {
    /// Workspace sized for `dims`; allocates only the vectors whose dimension exceeds its bound.
    #[must_use]
    pub fn for_dims(dims: MoeScratchDims) -> Self {
        let mut scratch = Self::default();
        scratch.grow_to(dims);
        scratch
    }

    /// Ensures the workspace can serve `dims`, growing (never shrinking) the vectors whose
    /// dimension exceeds its stack bound. Returns `true` when any vector had to grow, which
    /// on an already-sized block means its shape changed after construction.
    pub fn ensure_for(&mut self, dims: MoeScratchDims) -> bool {
        let before = self.heap_bytes();
        self.grow_to(dims);
        self.heap_bytes() != before
    }

    /// Ensures batch workspace has capacity for `num_tokens`.
    pub fn ensure_for_batch(
        &mut self,
        num_tokens: usize,
        num_experts: usize,
        top_k: usize,
        hidden_size: usize,
        moe_intermediate: usize,
        shared_intermediate: usize,
    ) -> bool {
        self.batch.ensure_for(
            num_tokens,
            num_experts,
            top_k,
            hidden_size,
            moe_intermediate,
            shared_intermediate,
        )
    }

    fn grow_to(&mut self, dims: MoeScratchDims) {
        self.routing.grow_to(dims);
        self.expert.grow_to(dims);
    }

    /// Total bytes currently held on the heap by this workspace (0 for a fully stack-served shape).
    #[must_use]
    pub const fn heap_bytes(&self) -> usize {
        self.routing.heap_bytes() + self.expert.heap_bytes() + self.batch.heap_bytes()
    }

    /// Which backing store forwards through this workspace use.
    #[must_use]
    pub const fn mode(&self) -> MoeScratchMode {
        match self.heap_bytes() {
            0 => MoeScratchMode::Stack,
            bytes => MoeScratchMode::Heap { bytes },
        }
    }
}

/// Block-owned [`MoeScratch`] behind a mutex so `&self` forwards can reuse it.
///
/// Uncontended in the decode loop (one token at a time per block); `Clone` clones the inner
/// workspace so a cloned block owns its own buffers.
#[derive(Debug)]
pub struct SharedMoeScratch {
    inner: Mutex<MoeScratch>,
}

impl SharedMoeScratch {
    /// Wraps a pre-sized workspace.
    #[must_use]
    pub const fn new(scratch: MoeScratch) -> Self {
        Self {
            inner: Mutex::new(scratch),
        }
    }

    /// Locks the workspace; a poisoned lock is recovered because the workspace holds no
    /// invariants beyond vector lengths (every forward fully overwrites what it reads).
    pub fn lock(&self) -> MutexGuard<'_, MoeScratch> {
        self.inner.lock().unwrap_or_else(|poison| {
            tracing::warn!(error = %poison, "SharedMoeScratch mutex poisoned; recovering inner workspace");
            poison.into_inner()
        })
    }
}

impl Clone for SharedMoeScratch {
    fn clone(&self) -> Self {
        Self::new(self.lock().clone())
    }
}

/// Stack arrays for one routing decision (`compute_logits_and_route`).
#[derive(Debug)]
pub struct RouteStack {
    pub(super) logits: [f32; MAX_STACK_EXPERTS],
    pub(super) idx: [usize; MAX_STACK_TOP_K],
    pub(super) w: [f32; MAX_STACK_TOP_K],
}

impl Default for RouteStack {
    fn default() -> Self {
        Self {
            logits: [0.0; MAX_STACK_EXPERTS],
            idx: [0; MAX_STACK_TOP_K],
            w: [0.0; MAX_STACK_TOP_K],
        }
    }
}

impl RouteStack {
    pub(super) const fn new() -> Self {
        Self {
            logits: [0.0f32; MAX_STACK_EXPERTS],
            idx: [0usize; MAX_STACK_TOP_K],
            w: [0.0f32; MAX_STACK_TOP_K],
        }
    }
}

/// Stack arrays for one expert evaluation (`forward_with_router_logits`).
#[derive(Debug)]
pub struct ExpertStack {
    pub(super) gate: [f32; MAX_STACK_INTERMEDIATE],
    pub(super) up: [f32; MAX_STACK_INTERMEDIATE],
    pub(super) inter: [f32; MAX_STACK_INTERMEDIATE],
    pub(super) out: [f32; MAX_STACK_HIDDEN],
}

impl ExpertStack {
    pub(super) const fn new() -> Self {
        Self {
            gate: [0.0f32; MAX_STACK_INTERMEDIATE],
            up: [0.0f32; MAX_STACK_INTERMEDIATE],
            inter: [0.0f32; MAX_STACK_INTERMEDIATE],
            out: [0.0f32; MAX_STACK_HIDDEN],
        }
    }
}

impl super::MoeBlock {
    pub(super) const fn dims_for(
        num_experts: usize,
        top_k: usize,
        n_group: usize,
        max_intermediate: usize,
        hidden_size: usize,
    ) -> MoeScratchDims {
        MoeScratchDims {
            num_experts,
            top_k,
            n_group,
            max_intermediate,
            hidden_size,
        }
    }

    pub(super) fn build_scratch(
        num_experts: usize,
        top_k: usize,
        n_group: usize,
        max_intermediate: usize,
        hidden_size: usize,
    ) -> SharedMoeScratch {
        let dims = Self::dims_for(num_experts, top_k, n_group, max_intermediate, hidden_size);
        let scratch = MoeScratch::for_dims(dims);
        if let MoeScratchMode::Heap { bytes } = scratch.mode() {
            tracing::info!(
                num_experts,
                top_k,
                max_intermediate,
                hidden_size,
                heap_bytes = bytes,
                "MoeBlock shape exceeds stack bounds; using preallocated heap scratch"
            );
        }
        SharedMoeScratch::new(scratch)
    }

    /// Shape the block's routing / expert scratch must serve (reflects the *current* public
    /// fields, which callers may adjust after construction).
    #[must_use]
    pub fn scratch_dims(&self) -> MoeScratchDims {
        Self::dims_for(
            self.num_experts,
            self.top_k,
            self.n_group,
            self.moe_intermediate_size
                .max(self.shared_gate_proj.out_features),
            self.hidden_size,
        )
    }

    /// Whether forwards run entirely on stack arrays or reuse the block's heap workspace.
    #[must_use]
    pub fn scratch_mode(&self) -> MoeScratchMode {
        self.scratch.lock().mode()
    }

    /// A caller-owned workspace sized for this block, for hoisting outside multi-token loops
    /// with [`super::MoeBlock::forward_with_scratch`].
    #[must_use]
    pub fn new_scratch(&self) -> MoeScratch {
        MoeScratch::for_dims(self.scratch_dims())
    }

    /// Pre-allocates batch workspace buffers in the block's scratch for up to `max_tokens`.
    ///
    /// # Panics
    /// Panics if `self.num_experts > MAX_EXPERTS`.
    pub fn ensure_batch_scratch(&self, max_tokens: usize) {
        let mut guard = self.locked_scratch();
        let dims = self.scratch_dims();
        assert!(
            dims.num_experts <= MAX_EXPERTS,
            "{}",
            super::ERR_EXPERT_COUNT_EXCEEDS_CSR_CAPACITY
        );
        let shared_inter = self.shared_gate_proj.out_features;
        let reallocated = guard.batch.ensure_for(
            max_tokens,
            dims.num_experts,
            dims.top_k,
            dims.hidden_size,
            self.moe_intermediate_size,
            shared_inter,
        );
        if reallocated {
            tracing::debug!(
                max_tokens,
                bytes = guard.batch.heap_bytes(),
                "Pre-allocated batch scratch"
            );
        }
        drop(guard);
        ensure_worker_expert_scratch_warmed(self, max_tokens);
        if self.hidden_size >= super::MIN_PARALLEL_EXPERT_HIDDEN_SIZE {
            super::warm_single_token_topk_out(self.top_k.saturating_mul(self.hidden_size));
        }
    }

    /// Locks the block-owned workspace and re-sizes it if a public dimension changed since
    /// construction (logged: that is the only way a forward can allocate after the first call).
    pub(super) fn locked_scratch(&self) -> MutexGuard<'_, MoeScratch> {
        let mut guard = self.scratch.lock();
        let dims = self.scratch_dims();
        if guard.ensure_for(dims) {
            tracing::warn!(
                ?dims,
                heap_bytes = guard.heap_bytes(),
                "MoeBlock dimensions changed after construction; heap scratch re-sized"
            );
        }
        guard
    }

    pub(super) fn expert_buffers<'a>(
        &self,
        stack: &'a mut ExpertStack,
        scratch: &'a mut ExpertScratch,
    ) -> Option<super::ExpertBuffers<'a>> {
        let max_inter = self
            .moe_intermediate_size
            .max(self.shared_gate_proj.out_features);
        let (s_g, s_u, s_i) = if max_inter <= MAX_STACK_INTERMEDIATE {
            (&mut stack.gate[..], &mut stack.up[..], &mut stack.inter[..])
        } else {
            (
                &mut scratch.gate[..],
                &mut scratch.up[..],
                &mut scratch.inter[..],
            )
        };
        let s_o = if self.hidden_size <= MAX_STACK_HIDDEN {
            &mut stack.out[..]
        } else {
            &mut scratch.out[..]
        };
        Some((
            s_g.get_mut(..max_inter)?,
            s_u.get_mut(..max_inter)?,
            s_i.get_mut(..max_inter)?,
            s_o.get_mut(..self.hidden_size)?,
        ))
    }
}

static WARMED_POOL_ID: AtomicUsize = AtomicUsize::new(0);
static WARMED_EPOCH: AtomicUsize = AtomicUsize::new(0);
static WARMED_INTER_LEN: AtomicUsize = AtomicUsize::new(0);
static WARMED_NUM_EXPERTS: AtomicUsize = AtomicUsize::new(0);
static WARMED_N_GROUP: AtomicUsize = AtomicUsize::new(0);
static WARMED_TOP_K: AtomicUsize = AtomicUsize::new(0);
static WARMED_QMM_SUMS: AtomicUsize = AtomicUsize::new(0);
static WARMED_QMM_STAGED: AtomicUsize = AtomicUsize::new(0);
static WARMED_Q8_BLOCKS: AtomicUsize = AtomicUsize::new(0);
static WARM_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static THREAD_WARMED_EPOCH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Clone, Copy)]
struct WarmCapacities {
    inter_len: usize,
    num_experts: usize,
    n_group: usize,
    top_k: usize,
    qmm_sums: usize,
    qmm_staged: usize,
    q8_blocks: usize,
}

pub(super) struct WorkerRoutingSlices<'a> {
    pub(super) logits: &'a mut [f32],
    pub(super) indices: &'a mut [usize],
    pub(super) weights: &'a mut [f32],
    pub(super) pairs: &'a mut [(usize, f32)],
    pub(super) router: &'a mut RouterScratch,
}

#[derive(Default)]
struct WorkerExpertScratch {
    gate: Vec<f32>,
    up: Vec<f32>,
    inter: Vec<f32>,
    logits: Vec<f32>,
    indices: Vec<usize>,
    weights: Vec<f32>,
    pairs: Vec<(usize, f32)>,
    router: RouterScratch,
}

impl WorkerExpertScratch {
    fn ensure_len(&mut self, len: usize) {
        grow(&mut self.gate, len);
        grow(&mut self.up, len);
        grow(&mut self.inter, len);
    }

    fn ensure_routing(&mut self, num_experts: usize, n_group: usize, top_k: usize) {
        grow(&mut self.logits, heap_len(num_experts, MAX_STACK_EXPERTS));
        let heap_topk = heap_len(top_k, MAX_STACK_TOP_K);
        grow(&mut self.indices, heap_topk);
        grow(&mut self.weights, heap_topk);
        grow(&mut self.pairs, heap_topk);
        self.router.grow_to(num_experts, n_group, top_k);
    }
}

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static WORKER_EXPERT_SCRATCH: std::cell::RefCell<WorkerExpertScratch> =
        const {
            std::cell::RefCell::new(WorkerExpertScratch {
                gate: Vec::new(),
                up: Vec::new(),
                inter: Vec::new(),
                logits: Vec::new(),
                indices: Vec::new(),
                weights: Vec::new(),
                pairs: Vec::new(),
                router: RouterScratch {
                    raw_scores: Vec::new(),
                    select_scores: Vec::new(),
                    expert_order: Vec::new(),
                    group_scores: Vec::new(),
                    group_order: Vec::new(),
                    indices_u32: Vec::new(),
                },
            })
        };
}

pub(super) fn with_worker_expert_scratch(
    inter_len: usize,
    f: impl FnOnce(&mut [f32], &mut [f32], &mut [f32]),
) {
    WORKER_EXPERT_SCRATCH.with(|cell| {
        let mut tls = cell.borrow_mut();
        tls.ensure_len(inter_len);
        let WorkerExpertScratch {
            ref mut gate,
            ref mut up,
            ref mut inter,
            ..
        } = *tls;
        f(gate, up, inter);
    });
}

pub(super) fn with_worker_routing_scratch(
    num_experts: usize,
    n_group: usize,
    top_k: usize,
    f: impl FnOnce(WorkerRoutingSlices<'_>),
) {
    let mut logits_stack = [0.0f32; MAX_STACK_EXPERTS];
    let mut idx_stack = [0usize; MAX_STACK_TOP_K];
    let mut w_stack = [0.0f32; MAX_STACK_TOP_K];
    let mut pairs_stack = [(0usize, 0.0f32); MAX_STACK_TOP_K];

    WORKER_EXPERT_SCRATCH.with(|cell| {
        let mut tls = cell.borrow_mut();
        tls.ensure_routing(num_experts, n_group, top_k);
        let WorkerExpertScratch {
            ref mut logits,
            ref mut indices,
            ref mut weights,
            ref mut pairs,
            ref mut router,
            ..
        } = *tls;

        let logits_opt = if num_experts <= MAX_STACK_EXPERTS {
            logits_stack.get_mut(..num_experts)
        } else {
            logits.get_mut(..num_experts)
        };
        let indices_opt = if top_k <= MAX_STACK_TOP_K {
            idx_stack.get_mut(..top_k)
        } else {
            indices.get_mut(..top_k)
        };
        let weights_opt = if top_k <= MAX_STACK_TOP_K {
            w_stack.get_mut(..top_k)
        } else {
            weights.get_mut(..top_k)
        };
        let pairs_opt = if top_k <= MAX_STACK_TOP_K {
            pairs_stack.get_mut(..top_k)
        } else {
            pairs.get_mut(..top_k)
        };
        let (Some(logits_slice), Some(indices_slice), Some(weights_slice), Some(pairs_slice)) =
            (logits_opt, indices_opt, weights_opt, pairs_opt)
        else {
            assert_eq!(
                num_experts, 0,
                "WorkerExpertScratch slice bounds invariant violated (num_experts={num_experts}, top_k={top_k})"
            );
            assert_eq!(
                top_k, 0,
                "WorkerExpertScratch slice bounds invariant violated (num_experts={num_experts}, top_k={top_k})"
            );
            return;
        };

        f(WorkerRoutingSlices {
            logits: logits_slice,
            indices: indices_slice,
            weights: weights_slice,
            pairs: pairs_slice,
            router,
        });
    });
}

fn warm_current_thread_scratch(caps: WarmCapacities, epoch: usize) {
    WORKER_EXPERT_SCRATCH.with(|cell| {
        let mut tls = cell.borrow_mut();
        tls.ensure_len(caps.inter_len);
        tls.ensure_routing(caps.num_experts, caps.n_group, caps.top_k);
    });
    flm_quant::matmul::warm_qmm_thread_local_scratch(caps.qmm_sums, caps.qmm_staged);
    flm_quant::q8_act::warm_q8_1_thread_local_scratch(caps.q8_blocks);
    THREAD_WARMED_EPOCH.with(|cell| cell.set(epoch));
}

pub(super) fn ensure_worker_expert_scratch_warmed(block: &super::MoeBlock, max_tokens: usize) {
    let pool_id = flm_common::parallelism::CpuThreadPool::global_pool_id();
    let pool_threads = flm_common::parallelism::CpuThreadPool::global_num_threads().max(1);
    let inter_len = if block.hidden_size >= super::MIN_PARALLEL_EXPERT_HIDDEN_SIZE {
        max_tokens.saturating_mul(block.moe_intermediate_size)
    } else {
        0
    };
    let max_feat = block
        .hidden_size
        .max(block.moe_intermediate_size)
        .max(block.shared_gate_proj.out_features);
    let min_group = block
        .experts
        .first()
        .map_or(flm_quant::GROUP_SIZE, |e| {
            e.gate_proj.group_size.min(e.down_proj.group_size)
        })
        .max(1);
    let qmm_sums = max_tokens.saturating_mul(max_feat.div_ceil(min_group));
    let aligned_out = max_feat
        .div_ceil(pool_threads)
        .next_multiple_of(TILE_ROW_ALIGNMENT)
        .saturating_mul(pool_threads);
    let qmm_staged = max_tokens.saturating_mul(aligned_out.max(max_feat));
    let q8_blocks =
        max_tokens.saturating_mul(flm_quant::q8_act::BlockQ8_1::blocks_for_len(max_feat));

    let epoch = WARMED_EPOCH.load(Ordering::Acquire);
    if epoch != 0
        && WARMED_POOL_ID.load(Ordering::Acquire) == pool_id
        && WARMED_INTER_LEN.load(Ordering::Acquire) >= inter_len
        && WARMED_NUM_EXPERTS.load(Ordering::Acquire) >= block.num_experts
        && WARMED_N_GROUP.load(Ordering::Acquire) >= block.n_group
        && WARMED_TOP_K.load(Ordering::Acquire) >= block.top_k
        && WARMED_QMM_SUMS.load(Ordering::Acquire) >= qmm_sums
        && WARMED_QMM_STAGED.load(Ordering::Acquire) >= qmm_staged
        && WARMED_Q8_BLOCKS.load(Ordering::Acquire) >= q8_blocks
    {
        if THREAD_WARMED_EPOCH.with(std::cell::Cell::get) != epoch {
            warm_current_thread_scratch(
                WarmCapacities {
                    inter_len: WARMED_INTER_LEN.load(Ordering::Acquire),
                    num_experts: WARMED_NUM_EXPERTS.load(Ordering::Acquire),
                    n_group: WARMED_N_GROUP.load(Ordering::Acquire),
                    top_k: WARMED_TOP_K.load(Ordering::Acquire),
                    qmm_sums: WARMED_QMM_SUMS.load(Ordering::Acquire),
                    qmm_staged: WARMED_QMM_STAGED.load(Ordering::Acquire),
                    q8_blocks: WARMED_Q8_BLOCKS.load(Ordering::Acquire),
                },
                epoch,
            );
        }
        return;
    }

    if flm_common::parallelism::CpuThreadPool::is_in_pool_task() {
        warm_current_thread_scratch(
            WarmCapacities {
                inter_len,
                num_experts: block.num_experts,
                n_group: block.n_group,
                top_k: block.top_k,
                qmm_sums,
                qmm_staged,
                q8_blocks,
            },
            0,
        );
        return;
    }

    let _guard = WARM_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let target = WarmCapacities {
        inter_len: WARMED_INTER_LEN.load(Ordering::Relaxed).max(inter_len),
        num_experts: WARMED_NUM_EXPERTS
            .load(Ordering::Relaxed)
            .max(block.num_experts),
        n_group: WARMED_N_GROUP.load(Ordering::Relaxed).max(block.n_group),
        top_k: WARMED_TOP_K.load(Ordering::Relaxed).max(block.top_k),
        qmm_sums: WARMED_QMM_SUMS.load(Ordering::Relaxed).max(qmm_sums),
        qmm_staged: WARMED_QMM_STAGED.load(Ordering::Relaxed).max(qmm_staged),
        q8_blocks: WARMED_Q8_BLOCKS.load(Ordering::Relaxed).max(q8_blocks),
    };
    let next_epoch = WARMED_EPOCH.load(Ordering::Relaxed).wrapping_add(1).max(1);
    if flm_common::parallel_scoped::broadcast_all_threads(&|| {
        warm_current_thread_scratch(target, next_epoch);
    }) {
        WARMED_INTER_LEN.store(target.inter_len, Ordering::Release);
        WARMED_NUM_EXPERTS.store(target.num_experts, Ordering::Release);
        WARMED_N_GROUP.store(target.n_group, Ordering::Release);
        WARMED_TOP_K.store(target.top_k, Ordering::Release);
        WARMED_QMM_SUMS.store(target.qmm_sums, Ordering::Release);
        WARMED_QMM_STAGED.store(target.qmm_staged, Ordering::Release);
        WARMED_Q8_BLOCKS.store(target.q8_blocks, Ordering::Release);
        WARMED_POOL_ID.store(pool_id, Ordering::Release);
        WARMED_EPOCH.store(next_epoch, Ordering::Release);
    }
}
