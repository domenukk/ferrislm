//! Compacted GPU CSR-bucketed MoE projection parameters and indirect dispatch recording (`L192.A`).

pub use flm_ops::kernels::moe_csr::{
    GatherQmmCsrParams, GatherQmmCsrSwigluParams, MOE_CSR_DOWN_INDIRECT_OFFSET_BYTES,
    MOE_CSR_GATE_UP_INDIRECT_OFFSET_BYTES, MOE_CSR_INDIRECT_WORDS, MOE_CSR_MAX_EXPERTS,
    MOE_CSR_TILE_K, MOE_CSR_TILE_M, MOE_CSR_TILE_N, MOE_CSR_WORDS_PER_ACTIVE_TILE,
    MoeCsrActiveTile, MoeCsrBuildBindings, MoeCsrBuildBucketsParams, MoeCsrExpertCap,
    MoeCsrFilterChunkParams, MoeCsrIndirectSummary,
};
use flm_ops::kernels::moe_csr::{record_moe_csr_build_buckets, record_moe_csr_filter_chunk_tiles};
use gpu_compute::{Binding, CommandStream, ComputeKernel};

use crate::{model::record::SlotPoolBinding, modules::ComputeResultExt};

/// Which routed MoE expert projection (`gate`, `up`, or `down`) a single-projection CSR dispatch
/// evaluates (`L188.D`, `L192.A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeCsrProjection {
    /// Routed `gate_proj` (`input_is_token = 1`, indirect grid offset `0`).
    Gate,
    /// Routed `up_proj` (`input_is_token = 1`, indirect grid offset `0`).
    Up,
    /// Routed `down_proj` (`input_is_token = 0`, indirect grid offset `12`).
    Down,
}

impl MoeCsrProjection {
    /// Byte offset inside the 8-word `indirect_args` buffer storing this projection's `[x, y, z]`
    /// indirect workgroup counts (`L192.A`).
    #[must_use]
    pub const fn indirect_offset_bytes(self) -> u64 {
        match self {
            Self::Gate | Self::Up => MOE_CSR_GATE_UP_INDIRECT_OFFSET_BYTES,
            Self::Down => MOE_CSR_DOWN_INDIRECT_OFFSET_BYTES,
        }
    }
}

/// Builds [`GatherQmmCsrParams`] for a flat or slot-pool compacted indirect CSR projection (`L192.A`).
#[must_use]
pub const fn build_gather_qmm_csr_params(
    proj: MoeCsrProjection,
    slot_pool: Option<SlotPoolBinding<'_>>,
    (out_features, in_features, top_k, num_experts): (u32, u32, u32, u32),
    (layer_idx, lut_stride, slots_per_chunk, zero_unmapped): (u32, u32, u32, bool),
) -> GatherQmmCsrParams {
    let input_is_token = match proj {
        MoeCsrProjection::Gate | MoeCsrProjection::Up => 1,
        MoeCsrProjection::Down => 0,
    };
    let zero_flag = if zero_unmapped { 1 } else { 0 };
    if let Some(sp) = slot_pool {
        let b = sp.bundle;
        let (w_off, s_off, b_off) = match proj {
            MoeCsrProjection::Gate => (
                b.gate_w_offset_words,
                b.gate_s_offset_bytes,
                b.gate_b_offset_bytes,
            ),
            MoeCsrProjection::Up => (
                b.up_w_offset_words,
                b.up_s_offset_bytes,
                b.up_b_offset_bytes,
            ),
            MoeCsrProjection::Down => (
                b.down_w_offset_words,
                b.down_s_offset_bytes,
                b.down_b_offset_bytes,
            ),
        };
        GatherQmmCsrParams {
            out_features,
            in_features,
            top_k,
            num_experts,
            input_is_token,
            overflow_slot_idx: sp.total_slots,
            layer_idx,
            lut_stride,
            slots_per_chunk,
            slot_stride_words: sp.slot_stride_words,
            proj_w_offset_words: w_off,
            proj_s_offset_bytes: s_off,
            proj_b_offset_bytes: b_off,
            window_base_slot: sp.window_base_slot,
            window_slot_count: sp.window_slot_count,
            zero_unmapped: zero_flag,
        }
    } else {
        GatherQmmCsrParams {
            out_features,
            in_features,
            top_k,
            num_experts,
            input_is_token,
            overflow_slot_idx: num_experts,
            layer_idx,
            lut_stride: 0,
            slots_per_chunk: 0,
            slot_stride_words: 0,
            proj_w_offset_words: 0,
            proj_s_offset_bytes: 0,
            proj_b_offset_bytes: 0,
            window_base_slot: 0,
            window_slot_count: num_experts,
            zero_unmapped: zero_flag,
        }
    }
}

/// Builds [`GatherQmmCsrSwigluParams`] for a flat or slot-pool fused `Gate + Up + SwiGLU`
/// compacted indirect CSR dispatch (`L192.A`).
#[must_use]
pub const fn build_gather_qmm_csr_swiglu_params(
    slot_pool: Option<SlotPoolBinding<'_>>,
    (out_features, in_features, top_k, num_experts): (u32, u32, u32, u32),
    (layer_idx, lut_stride, zero_unmapped): (u32, u32, bool),
) -> GatherQmmCsrSwigluParams {
    let zero_flag = if zero_unmapped { 1 } else { 0 };
    if let Some(sp) = slot_pool {
        let b = sp.bundle;
        GatherQmmCsrSwigluParams {
            out_features,
            in_features,
            top_k,
            num_experts,
            overflow_slot_idx: sp.total_slots,
            layer_idx,
            lut_stride,
            slot_stride_words: sp.slot_stride_words,
            gate_w_offset_words: b.gate_w_offset_words,
            gate_s_offset_bytes: b.gate_s_offset_bytes,
            gate_b_offset_bytes: b.gate_b_offset_bytes,
            up_w_offset_words: b.up_w_offset_words,
            up_s_offset_bytes: b.up_s_offset_bytes,
            up_b_offset_bytes: b.up_b_offset_bytes,
            window_base_slot: sp.window_base_slot,
            window_slot_count: sp.window_slot_count,
            zero_unmapped: zero_flag,
            pad0: 0,
        }
    } else {
        GatherQmmCsrSwigluParams {
            out_features,
            in_features,
            top_k,
            num_experts,
            overflow_slot_idx: num_experts,
            layer_idx,
            lut_stride: 0,
            slot_stride_words: 0,
            gate_w_offset_words: 0,
            gate_s_offset_bytes: 0,
            gate_b_offset_bytes: 0,
            up_w_offset_words: 0,
            up_s_offset_bytes: 0,
            up_b_offset_bytes: 0,
            window_base_slot: 0,
            window_slot_count: num_experts,
            zero_unmapped: zero_flag,
            pad0: 0,
        }
    }
}

/// Builds [`MoeCsrFilterChunkParams`] for per-chunk `MultiChunkSlotPool` active-tile filtering (`L192.A`).
#[must_use]
pub const fn build_moe_csr_filter_chunk_params(
    chunk_sp: SlotPoolBinding<'_>,
    (num_experts, gate_up_n_blocks, down_n_blocks, max_active_tiles): (u32, u32, u32, u32),
    (layer_idx, lut_stride, zero_unmapped): (u32, u32, bool),
) -> MoeCsrFilterChunkParams {
    MoeCsrFilterChunkParams {
        num_experts,
        gate_up_n_blocks,
        down_n_blocks,
        max_active_tiles,
        layer_idx,
        lut_stride,
        window_base_slot: chunk_sp.window_base_slot,
        window_slot_count: chunk_sp.window_slot_count,
        overflow_slot_idx: chunk_sp.total_slots,
        zero_unmapped: if zero_unmapped { 1 } else { 0 },
        pad0: 0,
        pad1: 0,
    }
}

/// Stacked `PackedBf16x2` flat expert weight bindings for [`record_moe_csr_flat_packed_indirect`] (`L192.A`).
#[derive(Debug, Clone, Copy)]
pub struct MoeCsrFlatPackedWeights<'a> {
    /// Stacked `gate_proj` 4-bit weights (`[E, inter, hidden / 8]`).
    pub gate_w_q: &'a dyn Binding,
    /// Stacked `gate_proj` packed `bf16x2` `(scale, bias)` (`[E, inter, hidden / gs]`).
    pub gate_packed_sb: &'a dyn Binding,
    /// Stacked `up_proj` 4-bit weights (`[E, inter, hidden / 8]`).
    pub up_w_q: &'a dyn Binding,
    /// Stacked `up_proj` packed `bf16x2` `(scale, bias)` (`[E, inter, hidden / gs]`).
    pub up_packed_sb: &'a dyn Binding,
    /// Stacked `down_proj` 4-bit weights (`[E, hidden, inter / 8]`).
    pub down_w_q: &'a dyn Binding,
    /// Stacked `down_proj` packed `bf16x2` `(scale, bias)` (`[E, hidden, inter / gs]`).
    pub down_packed_sb: &'a dyn Binding,
}

/// Compiled kernels for full compacted CSR MoE block execution (`L192.A`).
#[derive(Debug, Clone, Copy)]
pub struct MoeCsrIndirectKernels<'a> {
    /// GPU CSR bucket + compacted active-tile + indirect-grid builder (`MODE = 1`).
    pub build_buckets: &'a dyn ComputeKernel,
    /// Fused `Gate + Up + SwiGLU` compacted indirect kernel (`MODE = 3`).
    pub fused_swiglu: &'a dyn ComputeKernel,
    /// Single-projection compacted indirect `down_proj` kernel (`MODE = 2`).
    pub down_qmm: &'a dyn ComputeKernel,
}

/// Dimensions of a single compacted CSR MoE macro-block (`L192.A`).
#[derive(Debug, Clone, Copy)]
pub struct MoeCsrBlockDims {
    /// Tokens in the macro-block (`M`).
    pub num_tokens: u32,
    /// Hidden size (`K_gate_up = N_down`).
    pub hidden_dim: u32,
    /// Per-expert intermediate size (`N_gate_up = K_down`).
    pub inter_dim: u32,
    /// Routed experts per token (`top_k`).
    pub top_k: u32,
    /// Total routed experts (`E <= 512`).
    pub num_experts: u32,
    /// Element stride between token rows in `selected_indices`.
    pub router_tok_stride: u32,
    /// Tile capacity of `active_tiles` (`active_tiles.len() / 2`).
    pub max_active_tiles: u32,
}

impl MoeCsrBlockDims {
    /// Constructs [`MoeCsrBuildBucketsParams`] from these macro-block dimensions.
    #[must_use]
    pub const fn build_params(self) -> MoeCsrBuildBucketsParams {
        MoeCsrBuildBucketsParams {
            num_tokens: self.num_tokens,
            top_k: self.top_k,
            num_experts: self.num_experts,
            router_tok_stride: self.router_tok_stride,
            gate_up_n_blocks: self.inter_dim.div_ceil(MOE_CSR_TILE_N),
            down_n_blocks: self.hidden_dim.div_ceil(MOE_CSR_TILE_N),
            max_active_tiles: self.max_active_tiles,
            pad0: 0,
        }
    }
}

/// Records zero-host-sync GPU CSR bucket compaction + indirect fused `Gate+Up+SwiGLU` + indirect
/// `down_proj` over flat `PackedBf16x2` expert weights (`0` empty workgroups launched; `L192.A`).
///
/// # Errors
/// Returns [`flm_common::Error`] if any compute dispatch or barrier fails to record.
pub fn record_moe_csr_flat_packed_indirect(
    cmd: &mut CommandStream,
    kernels: &MoeCsrIndirectKernels<'_>,
    dims: &MoeCsrBlockDims,
    build: &MoeCsrBuildBindings<'_>,
    weights: &MoeCsrFlatPackedWeights<'_>,
    (in_x, routed_act, expert_out): (&dyn Binding, &dyn Binding, &dyn Binding),
) -> flm_common::Result<()> {
    record_moe_csr_build_buckets(cmd, kernels.build_buckets, build, &dims.build_params())?;

    let swiglu_params = build_gather_qmm_csr_swiglu_params(
        None,
        (
            dims.inter_dim,
            dims.hidden_dim,
            dims.top_k,
            dims.num_experts,
        ),
        (0, 0, true),
    );
    cmd.dispatch_indirect_with(
        kernels.fused_swiglu,
        &[
            in_x,
            build.active_tiles,
            build.token_slot_indices,
            weights.gate_w_q,
            weights.gate_packed_sb,
            weights.up_w_q,
            weights.up_packed_sb,
            routed_act,
        ],
        bytemuck::bytes_of(&swiglu_params),
        build.indirect_args,
        MOE_CSR_GATE_UP_INDIRECT_OFFSET_BYTES,
    )
    .compute()?;
    cmd.barrier_compute().compute()?;

    let down_params = build_gather_qmm_csr_params(
        MoeCsrProjection::Down,
        None,
        (
            dims.hidden_dim,
            dims.inter_dim,
            dims.top_k,
            dims.num_experts,
        ),
        (0, 0, 0, true),
    );
    cmd.dispatch_indirect_with(
        kernels.down_qmm,
        &[
            routed_act,
            build.active_tiles,
            build.token_slot_indices,
            weights.down_w_q,
            weights.down_packed_sb,
            expert_out,
        ],
        bytemuck::bytes_of(&down_params),
        build.indirect_args,
        MOE_CSR_DOWN_INDIRECT_OFFSET_BYTES,
    )
    .compute()
}

/// Records zero-host-sync compacted indirect fused `Gate+Up+SwiGLU` + `down_proj` across a single-
/// or multi-chunk `SlotPoolBinding` (`0` empty or out-of-window workgroups; `L192.A`).
///
/// Assumes [`record_moe_csr_build_buckets`] has already populated `build` for the current block.
///
/// # Errors
/// Returns [`flm_common::Error`] if any compute dispatch or barrier fails to record.
pub fn record_moe_csr_slot_pool_indirect(
    cmd: &mut CommandStream,
    (fused_swiglu, down_qmm, filter_chunk): (
        &dyn ComputeKernel,
        &dyn ComputeKernel,
        Option<&dyn ComputeKernel>,
    ),
    dims: &MoeCsrBlockDims,
    sp: SlotPoolBinding<'_>,
    (layer_idx, lut_stride, slots_per_chunk, chunk_mask): (u32, u32, u32, u64),
    build: &MoeCsrBuildBindings<'_>,
    (in_x, routed_act, expert_out, expert_to_slot): (
        &dyn Binding,
        &dyn Binding,
        &dyn Binding,
        &dyn Binding,
    ),
) -> flm_common::Result<()> {
    let dispatch_window = |cmd: &mut CommandStream,
                           win_sp: SlotPoolBinding<'_>,
                           zero_unmapped: bool|
     -> flm_common::Result<()> {
        let swiglu_params = build_gather_qmm_csr_swiglu_params(
            Some(win_sp),
            (
                dims.inter_dim,
                dims.hidden_dim,
                dims.top_k,
                dims.num_experts,
            ),
            (layer_idx, lut_stride, zero_unmapped),
        );
        cmd.dispatch_indirect_with(
            fused_swiglu,
            &[
                in_x,
                build.active_tiles,
                build.token_slot_indices,
                win_sp.arena,
                routed_act,
                expert_to_slot,
            ],
            bytemuck::bytes_of(&swiglu_params),
            build.indirect_args,
            MOE_CSR_GATE_UP_INDIRECT_OFFSET_BYTES,
        )
        .compute()?;
        cmd.barrier_compute().compute()?;

        let down_params = build_gather_qmm_csr_params(
            MoeCsrProjection::Down,
            Some(win_sp),
            (
                dims.hidden_dim,
                dims.inter_dim,
                dims.top_k,
                dims.num_experts,
            ),
            (layer_idx, lut_stride, slots_per_chunk, zero_unmapped),
        );
        cmd.dispatch_indirect_with(
            down_qmm,
            &[
                routed_act,
                build.active_tiles,
                build.token_slot_indices,
                win_sp.arena,
                win_sp.arena,
                expert_out,
                expert_to_slot,
            ],
            bytemuck::bytes_of(&down_params),
            build.indirect_args,
            MOE_CSR_DOWN_INDIRECT_OFFSET_BYTES,
        )
        .compute()
    };

    if sp.chunks.is_empty() {
        return dispatch_window(cmd, sp, true);
    }
    let gate_up_n = dims.inter_dim.div_ceil(MOE_CSR_TILE_N);
    let down_n = dims.hidden_dim.div_ceil(MOE_CSR_TILE_N);
    let mut first = true;
    for (chunk_idx, chunk) in sp.chunks.iter().enumerate() {
        let skip = chunk_mask != 0
            && chunk_idx < u64::BITS as usize
            && (chunk_mask & (1u64 << chunk_idx)) == 0;
        if skip {
            continue;
        }
        let win_sp = sp.for_chunk(chunk);
        if let Some(fk) = filter_chunk {
            let fp = build_moe_csr_filter_chunk_params(
                win_sp,
                (dims.num_experts, gate_up_n, down_n, dims.max_active_tiles),
                (layer_idx, lut_stride, first),
            );
            record_moe_csr_filter_chunk_tiles(
                cmd,
                fk,
                [
                    build.bucket_offsets,
                    expert_to_slot,
                    build.active_tiles,
                    build.indirect_args,
                ],
                &fp,
            )?;
        }
        dispatch_window(cmd, win_sp, first)?;
        cmd.barrier_compute().compute()?;
        first = false;
    }
    Ok(())
}
