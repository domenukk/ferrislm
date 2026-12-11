/*! ---
name: swiglu_down_proj
description: "Decoupled SwiGLU activation and Quantized 4-bit GEMV decode for ferrisLM Computes y = (silu(gate) * up) @ W_down^T for 1 token"
types:
  - Scalar = enum(f32, f16)
params:
  - QUANT_GROUP_SIZE = u32
  - NIBBLES_PER_WORD = u32
  - WORKGROUP_SIZE = u32
  - SUBGROUP = bool
  - WORDS_PER_GROUP = u32
  - PACKED_SB = bool := false
  - CLAMP_SWIGLU = bool := false
test-matrix:
  - { Scalar: f32, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WORKGROUP_SIZE: 64, SUBGROUP: false, WORDS_PER_GROUP: 8 }
  - { Scalar: f32, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WORKGROUP_SIZE: 64, SUBGROUP: false, WORDS_PER_GROUP: 8, PACKED_SB: true }
  - { Scalar: f32, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WORKGROUP_SIZE: 64, SUBGROUP: false, WORDS_PER_GROUP: 8, CLAMP_SWIGLU: true }
  - { Scalar: f32, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WORKGROUP_SIZE: 64, SUBGROUP: false, WORDS_PER_GROUP: 8, PACKED_SB: true, CLAMP_SWIGLU: true }
  - { Scalar: f32, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WORKGROUP_SIZE: 32, SUBGROUP: true, WORDS_PER_GROUP: 8 }
  - { Scalar: f32, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WORKGROUP_SIZE: 32, SUBGROUP: true, WORDS_PER_GROUP: 8, CLAMP_SWIGLU: true }
  - { Scalar: f32, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WORKGROUP_SIZE: 64, SUBGROUP: true, WORDS_PER_GROUP: 8 }
  - { Scalar: f32, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WORKGROUP_SIZE: 128, SUBGROUP: true, WORDS_PER_GROUP: 8 }
  - { Scalar: f32, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WORKGROUP_SIZE: 128, SUBGROUP: true, WORDS_PER_GROUP: 8, CLAMP_SWIGLU: true }
  - { Scalar: f16, QUANT_GROUP_SIZE: 64, NIBBLES_PER_WORD: 8, WORKGROUP_SIZE: 64, SUBGROUP: true, WORDS_PER_GROUP: 8 }
--- */


//!include "./include/common.tmpl.wgsl" with Scalar = Scalar
//!if CLAMP_SWIGLU
//!include "./include/swiglu_clamp.tmpl.wgsl"
//!endif
//!include "./include/quant4.tmpl.wgsl" with Scalar = Scalar
//!include "./include/wg_reduce.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, SUBGROUP = SUBGROUP

//!include "./include/slot_pool_params_fields.tmpl.wgsl" with LAYOUT = SwigluDown

@group(0) @binding(0) var<storage, read> gate: array<Scalar>;
@group(0) @binding(1) var<storage, read> up: array<Scalar>;
@group(0) @binding(2) var<storage, read> expert_indices: array<u32>;
@group(0) @binding(3) var<storage, read> w_q: array<u32>;
//!if PACKED_SB
@group(0) @binding(4) var<storage, read> packed_sb: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_y: array<Scalar>;
//!else
@group(0) @binding(4) var<storage, read> scales: array<Scalar>;
@group(0) @binding(5) var<storage, read> biases: array<Scalar>;
@group(0) @binding(6) var<storage, read_write> out_y: array<Scalar>;
//!endif

//!include "./include/slot_addressing.tmpl.wgsl" with Scalar = Scalar

var<private> private_in_col_offset: u32;

fn load_act8(col: u32) -> Act8 {
    let base_col = private_in_col_offset + col;
//!if CLAMP_SWIGLU
    let lim = params.swiglu_limit;
    return Act8(
        vec4<Scalar>(
            Scalar(clamped_swiglu_eval_f32(f32(gate[base_col]), f32(up[base_col]), lim)),
            Scalar(clamped_swiglu_eval_f32(f32(gate[base_col + 1u]), f32(up[base_col + 1u]), lim)),
            Scalar(clamped_swiglu_eval_f32(f32(gate[base_col + 2u]), f32(up[base_col + 2u]), lim)),
            Scalar(clamped_swiglu_eval_f32(f32(gate[base_col + 3u]), f32(up[base_col + 3u]), lim)),
        ),
        vec4<Scalar>(
            Scalar(clamped_swiglu_eval_f32(f32(gate[base_col + 4u]), f32(up[base_col + 4u]), lim)),
            Scalar(clamped_swiglu_eval_f32(f32(gate[base_col + 5u]), f32(up[base_col + 5u]), lim)),
            Scalar(clamped_swiglu_eval_f32(f32(gate[base_col + 6u]), f32(up[base_col + 6u]), lim)),
            Scalar(clamped_swiglu_eval_f32(f32(gate[base_col + 7u]), f32(up[base_col + 7u]), lim)),
        ),
    );
//!else
    return Act8(
        vec4<Scalar>(
            silu(gate[base_col]) * up[base_col],
            silu(gate[base_col + 1u]) * up[base_col + 1u],
            silu(gate[base_col + 2u]) * up[base_col + 2u],
            silu(gate[base_col + 3u]) * up[base_col + 3u],
        ),
        vec4<Scalar>(
            silu(gate[base_col + 4u]) * up[base_col + 4u],
            silu(gate[base_col + 5u]) * up[base_col + 5u],
            silu(gate[base_col + 6u]) * up[base_col + 6u],
            silu(gate[base_col + 7u]) * up[base_col + 7u],
        ),
    );
//!endif
}

//!include "./include/moe_window_guard.tmpl.wgsl" with Scalar = Scalar, QUANT_GROUP_SIZE = QUANT_GROUP_SIZE, NIBBLES_PER_WORD = NIBBLES_PER_WORD
//!include "./include/qgemv_core.tmpl.wgsl" with Scalar = Scalar, WORKGROUP_SIZE = WORKGROUP_SIZE, NIBBLES_PER_WORD = NIBBLES_PER_WORD, WORDS_PER_GROUP = WORDS_PER_GROUP, SUBGROUP = SUBGROUP, IS_MOE = true, USE_Q8_1_ACTIVATION = false, HAS_PACKED_DOT4 = false, USE_TEXEL_BUFFER = false, PACKED_SB = PACKED_SB

var<workgroup> wg_half_row_scratch: array<Scalar, WORKGROUP_SIZE>;

//!if SUBGROUP
/// One butterfly step of the 64-lane half-row sum: adds the partner value at lane `tid ^ offset`.
///
/// Partners inside the same subgroup (`offset < sg_size`) are exchanged with a shuffle; partners
/// in another subgroup go through workgroup memory. The shuffle MUST only be issued when
/// `offset < sg_size`: it used to run unconditionally (its result discarded by a `select` when
/// the partner lived in another subgroup), and on Apple GPUs via MoltenVK an XOR mask at or above
/// the SIMD width (32 with `WORKGROUP_SIZE = 128`) corrupted the reduction nondeterministically
/// (~60-90% of dispatches off by 1-10% rel-L2), whereas the shared-memory-only variant and this
/// guarded form are exact. `sg_size` is uniform, so every invocation takes the same branch and
/// the barriers stay in uniform control flow.
fn swiglu_half_subgroup_step(val: Scalar, offset: u32, tid: u32, sg_size: u32) -> Scalar {
    if (offset < sg_size) {
        return val + subgroupShuffleXor(val, offset);
    }
    wg_half_row_scratch[tid] = val;
    workgroupBarrier();
    let cross = wg_half_row_scratch[tid ^ offset];
    workgroupBarrier();
    return val + cross;
}

fn swiglu_reduce_half_row64(partial_in: Scalar, tid: u32, sg_size: u32) -> Scalar {
    var partial = partial_in;
    partial = swiglu_half_subgroup_step(partial, 32u, tid, sg_size);
    partial = swiglu_half_subgroup_step(partial, 16u, tid, sg_size);
    partial = swiglu_half_subgroup_step(partial, 8u, tid, sg_size);
    partial = swiglu_half_subgroup_step(partial, 4u, tid, sg_size);
    partial = swiglu_half_subgroup_step(partial, 2u, tid, sg_size);
    partial = swiglu_half_subgroup_step(partial, 1u, tid, sg_size);
    return partial;
}
//!else
fn swiglu_reduce_half_row64(partial_in: Scalar, tid: u32) -> Scalar {
    var partial = partial_in;
    for (var offset = 32u; offset > 0u; offset >>= 1u) {
        wg_half_row_scratch[tid] = partial;
        workgroupBarrier();
        partial = partial + wg_half_row_scratch[tid ^ offset];
        workgroupBarrier();
    }
    return partial;
}
//!endif

@compute @workgroup_size(WORKGROUP_SIZE)
fn swiglu_down_proj_kernel(
    @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
//!if SUBGROUP
    @builtin(subgroup_invocation_id) lane_id: u32, @builtin(subgroup_size) sg_size: u32,
//!endif
) {
    let tid = lid.x;
    let k_idx = wid.y;
    let out_feat = params.out_features & 0x7FFFFFFFu;
    let out_row_offset = k_idx * out_feat;
    let raw_u32_per_row = params.in_features / NIBBLES_PER_WORD;
    let multi_row = (WORKGROUP_SIZE == 128u) && (raw_u32_per_row <= 64u);

//!if WORKGROUP_SIZE == 128
    if (raw_u32_per_row > 64u) {
        let in_feat = params.in_features;
        private_in_col_offset = k_idx * in_feat;

        let warp_id = tid >> 5u;
        let lane32 = tid & 31u;
        let row0 = wid.x * 8u + warp_id * 2u;
        let row1 = row0 + 1u;
        let valid0 = row0 < out_feat;
        let valid1 = row1 < out_feat;

        let dense_single = (params.num_experts == 1u)
            && (params.slot_stride_words == 0u)
            && (params.window_slot_count == 0u)
            && (k_idx == 0u)
            && ((arrayLength(&expert_indices) == 0u) || (expert_indices[0u] == 0u));

        if (dense_single) {
            let num_groups = in_feat / QUANT_GROUP_SIZE;
            let u32_per_row = raw_u32_per_row;
            let active_u32_per_row = select(0u, num_groups * WORDS_PER_GROUP, valid0);
            var acc0: f32 = 0.0;
            var acc1: f32 = 0.0;
            let row0_u32 = row0 * u32_per_row;
            let row0_sb = row0 * num_groups;
            let row1_u32 = row1 * u32_per_row;
            let row1_sb = row1 * num_groups;

            var w_idx = lane32;
            while (w_idx < active_u32_per_row) {
                let g = w_idx / WORDS_PER_GROUP;
                let base_col = w_idx * NIBBLES_PER_WORD;
                let act = load_act8(base_col);
                let x_sum = q4_x_sum(act);
                let q0 = q4_word_q_dot(load_w_q_word(row0_u32 + w_idx), act);
                let sb0 = qgemv_load_sb_f32(row0_sb + g);
                acc0 += f32(Scalar(sb0.x) * q0 + Scalar(sb0.y) * x_sum);
                if (valid1) {
                    let q1 = q4_word_q_dot(load_w_q_word(row1_u32 + w_idx), act);
                    let sb1 = qgemv_load_sb_f32(row1_sb + g);
                    acc1 += f32(Scalar(sb1.x) * q1 + Scalar(sb1.y) * x_sum);
                }
                w_idx += 32u;
            }

//!if SUBGROUP
            if (sg_size == 32u) {
                acc0 = subgroupAdd(acc0);
                acc1 = subgroupAdd(acc1);
            } else {
                for (var offset = 16u; offset > 0u; offset >>= 1u) {
                    if (offset < sg_size) {
                        acc0 += subgroupShuffleXor(acc0, offset);
                        acc1 += subgroupShuffleXor(acc1, offset);
                    } else {
                        wg_half_row_scratch[tid] = Scalar(acc0);
                        workgroupBarrier();
                        acc0 += f32(wg_half_row_scratch[tid ^ offset]);
                        workgroupBarrier();
                        wg_half_row_scratch[tid] = Scalar(acc1);
                        workgroupBarrier();
                        acc1 += f32(wg_half_row_scratch[tid ^ offset]);
                        workgroupBarrier();
                    }
                }
            }
//!else
            for (var offset = 16u; offset > 0u; offset >>= 1u) {
                wg_half_row_scratch[tid] = Scalar(acc0);
                workgroupBarrier();
                acc0 += f32(wg_half_row_scratch[tid ^ offset]);
                workgroupBarrier();
                wg_half_row_scratch[tid] = Scalar(acc1);
                workgroupBarrier();
                acc1 += f32(wg_half_row_scratch[tid ^ offset]);
                workgroupBarrier();
            }
//!endif

            if (lane32 == 0u) {
                let accumulate = (params.out_features & 0x80000000u) != 0u;
                let out_len = arrayLength(&out_y);
                if (valid0 && row0 < out_len) {
                    out_y[row0] = select(Scalar(acc0), Scalar(f32(out_y[row0]) + acc0), accumulate);
                }
                if (valid1 && row1 < out_len) {
                    out_y[row1] = select(Scalar(acc1), Scalar(f32(out_y[row1]) + acc1), accumulate);
                }
            }
            return;
        }

        let guard0 = evaluate_moe_window(row0, k_idx, valid0);
        let guard1 = evaluate_moe_window(row1, k_idx, valid1);

        var acc0 = Scalar(0.0);
        var acc1 = Scalar(0.0);
        let active_u32_per_row = guard0.num_groups * WORDS_PER_GROUP;
        let row0_u32 = select(
            guard0.moe_base_u32 + row0 * guard0.u32_per_row,
            guard0.offsets.base_u32,
            guard0.is_slot_pool,
        );
        let row0_sb = guard0.moe_base_sb + row0 * guard0.num_groups;
        let row1_u32 = select(
            guard1.moe_base_u32 + row1 * guard1.u32_per_row,
            guard1.offsets.base_u32,
            guard1.is_slot_pool,
        );
        let row1_sb = guard1.moe_base_sb + row1 * guard1.num_groups;

        var w_idx = lane32;
        while (w_idx < active_u32_per_row) {
            let g = w_idx / WORDS_PER_GROUP;
            let base_col = w_idx * NIBBLES_PER_WORD;
            let act = load_act8(base_col);
            let x_sum = q4_x_sum(act);
            let q0 = q4_word_q_dot(load_w_q_word(row0_u32 + w_idx), act);
            var s0: Scalar;
            var b0: Scalar;
            if (guard0.is_slot_pool) {
                s0 = slot_bf16(guard0.offsets.slot_base_word, guard0.offsets.local_s_byte + g * 2u);
                b0 = slot_bf16(guard0.offsets.slot_base_word, guard0.offsets.local_b_byte + g * 2u);
            } else {
                let sb0 = qgemv_load_sb_f32(row0_sb + g);
                s0 = Scalar(sb0.x);
                b0 = Scalar(sb0.y);
            }
            acc0 += s0 * q0 + b0 * x_sum;

            if (guard1.in_bound_range) {
                let q1 = q4_word_q_dot(load_w_q_word(row1_u32 + w_idx), act);
                var s1: Scalar;
                var b1: Scalar;
                if (guard1.is_slot_pool) {
                    s1 = slot_bf16(guard1.offsets.slot_base_word, guard1.offsets.local_s_byte + g * 2u);
                    b1 = slot_bf16(guard1.offsets.slot_base_word, guard1.offsets.local_b_byte + g * 2u);
                } else {
                    let sb1 = qgemv_load_sb_f32(row1_sb + g);
                    s1 = Scalar(sb1.x);
                    b1 = Scalar(sb1.y);
                }
                acc1 += s1 * q1 + b1 * x_sum;
            }
            w_idx += 32u;
        }

//!if SUBGROUP
        if (sg_size == 32u) {
            acc0 = subgroupAdd(acc0);
            acc1 = subgroupAdd(acc1);
        } else {
            for (var offset = 16u; offset > 0u; offset >>= 1u) {
                if (offset < sg_size) {
                    acc0 += subgroupShuffleXor(acc0, offset);
                    acc1 += subgroupShuffleXor(acc1, offset);
                } else {
                    wg_half_row_scratch[tid] = acc0;
                    workgroupBarrier();
                    acc0 += wg_half_row_scratch[tid ^ offset];
                    workgroupBarrier();
                    wg_half_row_scratch[tid] = acc1;
                    workgroupBarrier();
                    acc1 += wg_half_row_scratch[tid ^ offset];
                    workgroupBarrier();
                }
            }
        }
//!else
        for (var offset = 16u; offset > 0u; offset >>= 1u) {
            wg_half_row_scratch[tid] = acc0;
            workgroupBarrier();
            acc0 += wg_half_row_scratch[tid ^ offset];
            workgroupBarrier();
            wg_half_row_scratch[tid] = acc1;
            workgroupBarrier();
            acc1 += wg_half_row_scratch[tid ^ offset];
            workgroupBarrier();
        }
//!endif

        if (lane32 == 0u) {
            store_moe_row_output(guard0, out_row_offset + row0, acc0);
            store_moe_row_output(guard1, out_row_offset + row1, acc1);
        }
        return;
    }
//!endif

    if (multi_row) {
        let row_sub_id = tid / 64u;
        let local_tid = tid & 63u;
        let out_row = wid.x * 2u + row_sub_id;
        let valid_row = out_row < out_feat;
        let guard = evaluate_moe_window(out_row, k_idx, valid_row);
        private_in_col_offset = k_idx * guard.in_feat;

        var thread_acc = Scalar(0.0);
        let active_u32_per_row = guard.num_groups * WORDS_PER_GROUP;
        let row_u32 = select(
            guard.moe_base_u32 + out_row * guard.u32_per_row,
            guard.offsets.base_u32,
            guard.is_slot_pool,
        );
        let row_sb = guard.moe_base_sb + out_row * guard.num_groups;
        var w_idx = local_tid;
        while (w_idx < active_u32_per_row) {
            let g = w_idx / WORDS_PER_GROUP;
            let base_col = w_idx * NIBBLES_PER_WORD;
            let dot = q4_word_dot(load_w_q_word(row_u32 + w_idx), load_act8(base_col));
            var s: Scalar;
            var b: Scalar;
            if (guard.is_slot_pool) {
                s = slot_bf16(guard.offsets.slot_base_word, guard.offsets.local_s_byte + g * 2u);
                b = slot_bf16(guard.offsets.slot_base_word, guard.offsets.local_b_byte + g * 2u);
            } else {
                let sb_p = qgemv_load_sb_f32(row_sb + g);
                s = Scalar(sb_p.x);
                b = Scalar(sb_p.y);
            }
            thread_acc += q4_affine(dot, s, b);
            w_idx += 64u;
        }
//!if SUBGROUP
        let total = swiglu_reduce_half_row64(thread_acc, tid, sg_size);
//!else
        let total = swiglu_reduce_half_row64(thread_acc, tid);
//!endif
        if (local_tid == 0u && valid_row) {
            store_moe_row_output(guard, out_row_offset + out_row, total);
        }
        return;
    }

    let out_row = wid.x;
    let valid_row = out_row < out_feat;
    let guard = evaluate_moe_window(out_row, k_idx, valid_row);
    private_in_col_offset = k_idx * guard.in_feat;

//!if SUBGROUP
    let total = qgemv_reduce_moe_row(guard, out_row, tid, lane_id, sg_size);
//!else
    let total = qgemv_reduce_moe_row(guard, out_row, tid);
//!endif

    if (tid == 0u) {
        store_moe_row_output(guard, out_row_offset + out_row, total);
    }
}
