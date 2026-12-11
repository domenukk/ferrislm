// verification-level: V5
//! V5 suite for `L192.A` (`L188.M(b)`): CSR MoE non-empty M-tile compaction, zero-host-sync GPU
//! indirect dispatch (`Vulkan` + `wgpu`), fused `Gate+Up+SwiGLU`, & `var<workgroup>` reduction.
#![cfg(test)]
#![forbid(unsafe_code)]

mod l192a_support;

use std::sync::{Arc, Mutex};

use fast_rands::RomuDuoJrRand;
use flm_common::{Error, ExpertId, LayerIdx, Result, SlotId};
use flm_engine::{
    ModelConfig, PrefillChunkSize, SessionState,
    prefill::{
        moe_csr_blocks_total, prefill, prefill_host_syncs_total, reset_moe_csr_blocks_total,
        reset_prefill_host_syncs_total,
    },
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{MlpModule, model::Model, modules::moe::csr::*};
use flm_ops::kernels::moe_csr::*;
use flm_stream::{MultiChunkSlotPool, ResidencyManager, SlotPool};
use flm_testkit::TinyModelSpec;
use gpu_compute::{CommandStream, ComputeDevice, Dispatch, KernelId, TypedBuffer};
use l192a_support::{
    CombineParams, RoutingPattern, StackedAffine4Fixture, argmax_idx, assert_empty_chunk, map_dev,
    optional_wgpu_device, random_f32_vec, rel_l2_vs_f64, sample_f32_signed, silu_f64, to_u32,
    vulkan_device,
};

static SUITE_LOCK: Mutex<()> = Mutex::new(());

const REL_L2_TOL: f64 = 1e-3;
const WEBGPU_MAX_WG_STORAGE_BYTES: usize = 16_384;
const WEBGPU_MAX_WG_INVOCATIONS: u32 = 256;
const WEBGPU_MAX_STORAGE_BINDINGS: usize = 8;
const MAX_TEST_RSS_KIB: usize = 1_048_576;
const TOP_K_EIGHT: usize = 8;
const PADDED_STRIDE_EXTRA: usize = 4;
const PAD_SENTINEL_EXPERT: u32 = 0x00FF_FFFE;
const OUTPUT_SENTINEL_F32: f32 = -777.25;
const LUT_MISS_BIT: u32 = 0x8000_0000;
const OP_HIDDEN: usize = 128;
const OP_INTER: usize = 64;
const OP_DIM_512E: usize = 64;
const ENGINE_LAYERS: usize = 3;
const ENGINE_EXPERTS: usize = 128;
const ENGINE_DIM: usize = 64;
const ENGINE_VOCAB: usize = 128;
const ENGINE_MAX_POS: usize = 1024;
const ENGINE_SEED: u64 = 0x192A_0088;
const ENGINE_ALIGN: usize = 64;
const ENGINE_SLOTS_PER_CHUNK: usize = 64;
const ENGINE_MAX_SYNCS: u64 = 2;
const COMBINE_WG: u32 = 256;
const COMBINE_FLAG_SHARED: u32 = 1;
const ENTRY_CSR_COMBINE: &str = "moe_csr_combine_residual_kernel";
const ID_CSR_COMBINE: KernelId = KernelId::new("moe_csr_combine_residual");

fn build_routing_indices(
    pattern: RoutingPattern,
    m_tokens: usize,
    top_k: usize,
    num_experts: usize,
) -> (Vec<u32>, usize) {
    let stride = match pattern {
        RoutingPattern::StridedZipf => top_k + PADDED_STRIDE_EXTRA,
        RoutingPattern::SkewedTwo
        | RoutingPattern::SkewedTopK
        | RoutingPattern::SparseOnePerExpert => top_k,
    };
    let mut out = vec![PAD_SENTINEL_EXPERT; m_tokens * stride];
    let exp_a = 13usize % num_experts;
    let exp_b = num_experts.saturating_sub(7) % num_experts;
    // Odd step is always coprime to power-of-two expert counts {128, 256, 512}.
    let coprime_step = 37usize;
    for tok in 0..m_tokens {
        for slot in 0..top_k {
            let r = tok * top_k + slot;
            let exp = match pattern {
                RoutingPattern::SkewedTwo => {
                    if (tok + slot) % 2 == 0 {
                        exp_a
                    } else {
                        exp_b
                    }
                }
                RoutingPattern::SkewedTopK => {
                    let step = num_experts.checked_div(top_k).expect("non-zero top_k");
                    ((slot * step) + 5) % num_experts
                }
                RoutingPattern::SparseOnePerExpert => (r * coprime_step + 3) % num_experts,
                RoutingPattern::StridedZipf => match slot {
                    0 => 0,
                    1 => num_experts >> 1,
                    2 => (tok % 4) + 1,
                    _ => ((tok * 11 + slot * 29) % (num_experts - 8)) + 8,
                },
            };
            out[tok * stride + slot] = to_u32(exp).expect("expert fits u32");
        }
    }
    (out, stride)
}

fn exact_expected_tile_and_expert_counts(
    indices: &[u32],
    m_tokens: usize,
    top_k: usize,
    stride: usize,
    num_experts: usize,
) -> (Vec<u32>, u32, u32) {
    let mut counts = vec![0u32; num_experts];
    for tok in 0..m_tokens {
        for slot in 0..top_k {
            if let Some(c) = counts.get_mut(indices[tok * stride + slot] as usize) {
                *c += 1;
            }
        }
    }
    let (mut tiles, mut exps) = (0u32, 0u32);
    for &c in &counts {
        if c > 0 {
            tiles += c.div_ceil(MOE_CSR_TILE_M);
            exps += 1;
        }
    }
    (counts, tiles, exps)
}

struct CsrBucketBufs {
    indices: TypedBuffer<u32>,
    offsets: TypedBuffer<u32>,
    slots: TypedBuffer<u32>,
    tiles: TypedBuffer<u32>,
    indirect: TypedBuffer<u32>,
    bound_tiles: usize,
}

impl CsrBucketBufs {
    fn alloc_and_seed(
        dev: &dyn ComputeDevice,
        indices_host: &[u32],
        m_tokens: usize,
        top_k: usize,
        num_experts: usize,
    ) -> Result<Self> {
        let bound_tiles = max_csr_active_tiles(m_tokens, top_k, num_experts);
        let tile_words = bound_tiles.max(1) * MOE_CSR_WORDS_PER_ACTIVE_TILE;
        let indices = alloc_seeded(dev, indices_host, 1)?;
        let offsets = TypedBuffer::<u32>::storage(dev, num_experts + 1).map_err(map_dev)?;
        let slots = TypedBuffer::<u32>::storage(dev, (m_tokens * top_k).max(1)).map_err(map_dev)?;
        let tiles = alloc_seeded(dev, &vec![u32::MAX; tile_words], tile_words)?;
        let indirect = alloc_seeded(dev, &[999u32; MOE_CSR_INDIRECT_WORDS], 1)?;
        Ok(Self {
            indices,
            offsets,
            slots,
            tiles,
            indirect,
            bound_tiles,
        })
    }

    fn as_bindings(&self) -> MoeCsrBuildBindings<'_> {
        MoeCsrBuildBindings {
            selected_indices: &self.indices,
            bucket_offsets: &self.offsets,
            token_slot_indices: &self.slots,
            active_tiles: &self.tiles,
            indirect_args: &self.indirect,
        }
    }

    fn read_summary(&self) -> Result<MoeCsrIndirectSummary> {
        MoeCsrIndirectSummary::from_words(&self.indirect.read().map_err(map_dev)?)
    }
}

fn make_block_dims(d: [usize; 7]) -> Result<MoeCsrBlockDims> {
    Ok(MoeCsrBlockDims {
        num_tokens: to_u32(d[0])?,
        hidden_dim: to_u32(d[1])?,
        inter_dim: to_u32(d[2])?,
        top_k: to_u32(d[3])?,
        num_experts: to_u32(d[4])?,
        router_tok_stride: to_u32(d[5])?,
        max_active_tiles: to_u32(d[6])?,
    })
}

fn alloc_seeded<T: gpu_compute::layout::ShaderType + Send + Sync + 'static>(
    dev: &dyn ComputeDevice,
    data: &[T],
    min_len: usize,
) -> Result<TypedBuffer<T>> {
    let buf = TypedBuffer::<T>::storage(dev, data.len().max(min_len)).map_err(map_dev)?;
    if !data.is_empty() {
        buf.write(data).map_err(map_dev)?;
    }
    Ok(buf)
}

fn verify_compaction_case(
    dev: &Arc<dyn ComputeDevice>,
    build_k: &dyn gpu_compute::ComputeKernel,
    label: &str,
    (m_tokens, top_k, num_experts, pattern): (usize, usize, usize, RoutingPattern),
    (gate_up_n_blocks, down_n_blocks): (u32, u32),
) -> Result<u32> {
    let (indices, stride) = build_routing_indices(pattern, m_tokens, top_k, num_experts);
    let (counts, math_tiles, math_experts) =
        exact_expected_tile_and_expert_counts(&indices, m_tokens, top_k, stride, num_experts);
    let (ref_offsets, _ref_slots, ref_tiles) =
        compute_csr_buckets_and_tiles_cpu(&indices, m_tokens, top_k, stride, num_experts);
    assert_eq!(to_u32(ref_tiles.len())?, math_tiles);

    let bufs = CsrBucketBufs::alloc_and_seed(dev.as_ref(), &indices, m_tokens, top_k, num_experts)?;
    assert!((math_tiles as usize) <= bufs.bound_tiles);
    let (h, inter) = (
        (down_n_blocks * MOE_CSR_TILE_N) as usize,
        (gate_up_n_blocks * MOE_CSR_TILE_N) as usize,
    );
    let dims = make_block_dims([
        m_tokens,
        h,
        inter,
        top_k,
        num_experts,
        stride,
        bufs.bound_tiles,
    ])?;
    let mut cmd = CommandStream::recording(Arc::clone(dev)).map_err(map_dev)?;
    record_moe_csr_build_buckets(&mut cmd, build_k, &bufs.as_bindings(), &dims.build_params())?;
    cmd.submit_and_wait().map_err(map_dev)?;

    let gpu_offsets = bufs.offsets.read().map_err(map_dev)?;
    let gpu_slots = bufs.slots.read().map_err(map_dev)?;
    let gpu_tile_words = bufs.tiles.read().map_err(map_dev)?;
    let summary = bufs.read_summary()?;

    assert_eq!(
        (
            gpu_offsets,
            summary.active_tile_count,
            summary.active_expert_count
        ),
        (ref_offsets, math_tiles, math_experts),
        "[{label}] M={m_tokens} E={num_experts} {pattern:?}",
    );
    if m_tokens == 4 && top_k == TOP_K_EIGHT {
        assert!(summary.active_tile_count <= 32);
    }
    let exp_grids = if m_tokens == 0 {
        ([0, 0, 0], [0, 0, 0])
    } else {
        assert!(math_tiles > 0 && math_tiles <= MOE_CSR_MAX_WG_PER_DIM);
        (
            [gate_up_n_blocks, math_tiles, 1],
            [down_n_blocks, math_tiles, 1],
        )
    };
    assert_eq!((summary.gate_up_grid, summary.down_grid), exp_grids);

    let mut seen_routes = vec![false; m_tokens * top_k];
    for (t_idx, expected_tile) in ref_tiles.iter().enumerate() {
        let actual =
            MoeCsrActiveTile::decode_pair(gpu_tile_words[t_idx * 2], gpu_tile_words[t_idx * 2 + 1]);
        assert_eq!(actual, *expected_tile);
        assert!(actual.tile_count >= 1 && actual.tile_count <= MOE_CSR_TILE_M);
        assert!(counts[actual.expert_id as usize] > 0);
        for dm in 0..actual.tile_count {
            let r = gpu_slots[(actual.tile_start + dm) as usize] as usize;
            assert!(!seen_routes[r], "duplicate route index {r}");
            seen_routes[r] = true;
            let tok_idx = r.checked_div(top_k).expect("non-zero top_k");
            assert_eq!(indices[tok_idx * stride + (r % top_k)], actual.expert_id);
        }
    }
    assert!(seen_routes.iter().all(|&s| s));
    Ok(summary.active_tile_count)
}

fn verify_compaction_on_device(dev: &Arc<dyn ComputeDevice>, label: &str) -> Result<()> {
    let patterns = [
        RoutingPattern::SkewedTwo,
        RoutingPattern::SkewedTopK,
        RoutingPattern::SparseOnePerExpert,
        RoutingPattern::StridedZipf,
    ];
    for &e in &[128usize, 256usize] {
        let cap = MoeCsrExpertCap::for_num_experts(e).ok_or_else(|| Error::Config("cap".into()))?;
        let bk = compile_moe_csr_build_buckets_kernel(dev, cap)?;
        let (mut s4, mut sk256) = (0u32, 0u32);
        for &m in &[0usize, 1, 4, 8, 16, 65, 256] {
            for p in patterns {
                let t = verify_compaction_case(
                    dev,
                    bk.as_ref(),
                    label,
                    (m, TOP_K_EIGHT, e, p),
                    (16, 64),
                )?;
                if (m, p) == (4, RoutingPattern::SparseOnePerExpert) {
                    s4 = t;
                }
                if (m, p) == (256, RoutingPattern::SkewedTwo) {
                    sk256 = t;
                }
            }
        }
        eprintln!(
            "[L192.A Compaction] [{label}] dev={} E={e} M4_sparse={s4} M256_skew2={sk256}",
            dev.name()
        );
    }
    let b512 = compile_moe_csr_build_buckets_kernel(dev, MoeCsrExpertCap::E512)?;
    let spec512 = (
        65,
        TOP_K_EIGHT,
        MOE_CSR_MAX_EXPERTS,
        RoutingPattern::SparseOnePerExpert,
    );
    assert_eq!(
        verify_compaction_case(dev, b512.as_ref(), label, spec512, (16, 64))?,
        512
    );
    Ok(())
}

#[test]
fn test_l192a_exact_nonempty_tile_compaction_and_indirect_args_matrix() -> Result<()> {
    let _g = SUITE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(vk_dev) = vulkan_device() else {
        return Ok(());
    };
    verify_compaction_on_device(&vk_dev, "vulkan")?;
    if let Some(wgpu_dev) = optional_wgpu_device() {
        verify_compaction_on_device(&wgpu_dev, "wgpu")?;
    }
    Ok(())
}

struct FullMoeParitySpec(
    (usize, usize, usize, usize, usize),
    &'static [usize],
    &'static [RoutingPattern],
    u64,
);

struct UploadedExpertTriplet {
    gate: StackedAffine4Fixture,
    up: StackedAffine4Fixture,
    down: StackedAffine4Fixture,
    gate_wq: TypedBuffer<u32>,
    gate_sb: TypedBuffer<u32>,
    up_wq: TypedBuffer<u32>,
    up_sb: TypedBuffer<u32>,
    down_wq: TypedBuffer<u32>,
    down_sb: TypedBuffer<u32>,
}

impl UploadedExpertTriplet {
    fn generate(
        dev: &dyn ComputeDevice,
        rng: &mut RomuDuoJrRand,
        (num_experts, hidden, inter, group_size): (usize, usize, usize, usize),
    ) -> Result<Self> {
        let gate = StackedAffine4Fixture::generate(rng, [num_experts, inter, hidden, group_size]);
        let up = StackedAffine4Fixture::generate(rng, [num_experts, inter, hidden, group_size]);
        let down = StackedAffine4Fixture::generate(rng, [num_experts, hidden, inter, group_size]);
        Ok(Self {
            gate_wq: alloc_seeded(dev, &gate.w_q, 1)?,
            gate_sb: alloc_seeded(dev, &gate.packed_sb, 1)?,
            up_wq: alloc_seeded(dev, &up.w_q, 1)?,
            up_sb: alloc_seeded(dev, &up.packed_sb, 1)?,
            down_wq: alloc_seeded(dev, &down.w_q, 1)?,
            down_sb: alloc_seeded(dev, &down.packed_sb, 1)?,
            gate,
            up,
            down,
        })
    }

    fn bindings(&self) -> MoeCsrFlatPackedWeights<'_> {
        MoeCsrFlatPackedWeights {
            gate_w_q: &self.gate_wq,
            gate_packed_sb: &self.gate_sb,
            up_w_q: &self.up_wq,
            up_packed_sb: &self.up_sb,
            down_w_q: &self.down_wq,
            down_packed_sb: &self.down_sb,
        }
    }

    fn eval_swiglu_down_add_f64(
        &self,
        exp: usize,
        w: f64,
        x: &[f64],
        s: &mut F64Scratch,
        out: &mut [f64],
    ) {
        self.gate.matvec_f64(exp, x, &mut s.0);
        self.up.matvec_f64(exp, x, &mut s.1);
        for ((a, &g), &u) in s.2.iter_mut().zip(s.0.iter()).zip(s.1.iter()) {
            *a = silu_f64(g) * u;
        }
        self.down.matvec_f64(exp, &s.2, &mut s.3);
        for (dst, &dv) in out.iter_mut().zip(s.3.iter()) {
            *dst = w.mul_add(dv, *dst);
        }
    }
}

struct F64Scratch(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

fn compile_combine_kernel(
    dev: &Arc<dyn ComputeDevice>,
) -> Result<Arc<dyn gpu_compute::ComputeKernel>> {
    use flm_ops::shader::gather_qmm_small_m::{Params, Scalar};
    let p = Params::builder()
        .scalar(Scalar::F32)
        .workgroup_size(64)
        .quant_group_size(64)
        .max_m(8);
    let tpl = p
        .use_q8_1_activation(false)
        .has_packed_dot4(false)
        .with_slot_pool(false)
        .packed_sb(false)
        .csr_mode(4)
        .build()
        .template();
    let s = flm_ops::embedded_spirv::resolve_kernel_spec(
        dev.as_ref(),
        ID_CSR_COMBINE,
        ENTRY_CSR_COMBINE,
        Some(&tpl),
        None,
    );
    dev.compile(&s).map_err(|e| Error::Compute(e.to_string()))
}

fn combine_and_submit(
    mut cmd: CommandStream,
    combine_k: &dyn gpu_compute::ComputeKernel,
    (m, top_k, hidden, stride): (usize, usize, usize, usize),
    binds: [&dyn gpu_compute::Binding; 6],
) -> Result<()> {
    cmd.barrier_compute().map_err(map_dev)?;
    if m > 0 {
        let cp = CombineParams {
            total_tokens: to_u32(m)?,
            top_k: to_u32(top_k)?,
            hidden_dim: to_u32(hidden)?,
            router_tok_stride: to_u32(stride)?,
            flags: COMBINE_FLAG_SHARED,
            clip_alpha: 0.0,
            pad0: 0,
            pad1: 0,
        };
        let grid = Dispatch::linear(to_u32(m * hidden)?.div_ceil(COMBINE_WG));
        cmd.dispatch_with(combine_k, grid, &binds, bytemuck::bytes_of(&cp))
            .map_err(map_dev)?;
    }
    cmd.submit_and_wait().map_err(map_dev)
}

fn alloc_f32(dev: &dyn ComputeDevice, len: usize) -> Result<TypedBuffer<f32>> {
    TypedBuffer::<f32>::storage(dev, len.max(1)).map_err(map_dev)
}

fn verify_indirect_swiglu_down_combine_f64_parity(
    dev: &Arc<dyn ComputeDevice>,
    backend_label: &str,
    FullMoeParitySpec((num_experts, hidden, inter, group_size, top_k), m_list, patterns, seed): &FullMoeParitySpec,
) -> Result<()> {
    let (num_experts, hidden, inter, group_size, top_k) =
        (*num_experts, *hidden, *inter, *group_size, *top_k);
    let mut rng = RomuDuoJrRand::with_seed((*seed).max(1));
    let routed = UploadedExpertTriplet::generate(
        dev.as_ref(),
        &mut rng,
        (num_experts, hidden, inter, group_size),
    )?;
    let shared =
        UploadedExpertTriplet::generate(dev.as_ref(), &mut rng, (1, hidden, inter, group_size))?;
    let cap = MoeCsrExpertCap::for_num_experts(num_experts)
        .ok_or_else(|| Error::Config("unsupported expert count".to_owned()))?;
    let gs_u32 = to_u32(group_size)?;
    let build_k = compile_moe_csr_build_buckets_kernel(dev, cap)?;
    let build_shared_k = compile_moe_csr_build_buckets_kernel(dev, MoeCsrExpertCap::E128)?;
    let swiglu_k = compile_gather_qmm_csr_swiglu_kernel(dev, gs_u32, false)?;
    let down_k = compile_gather_qmm_csr_kernel(dev, gs_u32, false, true)?;
    let combine_k = compile_combine_kernel(dev)?;
    let dummy_sg = alloc_f32(dev.as_ref(), 1)?;
    let fire_cnt = TypedBuffer::<u32>::storage(dev.as_ref(), 1).map_err(map_dev)?;

    for &m_tokens in *m_list {
        let in_x = random_f32_vec(&mut rng, m_tokens * hidden, 0.8);
        let res0 = random_f32_vec(&mut rng, m_tokens * hidden, 0.5);
        for &pattern in *patterns {
            let (indices, stride) = build_routing_indices(pattern, m_tokens, top_k, num_experts);
            let mut weights = vec![0.0_f32; m_tokens * stride];
            for tok in 0..m_tokens {
                let (row, mut s) = (&mut weights[tok * stride..tok * stride + top_k], 0.0_f32);
                for d in row.iter_mut() {
                    *d = 0.05 + sample_f32_signed(&mut rng, 0.45).abs();
                    s += *d;
                }
                for d in row.iter_mut() {
                    *d /= s;
                }
            }
            let r_bufs = CsrBucketBufs::alloc_and_seed(
                dev.as_ref(),
                &indices,
                m_tokens,
                top_k,
                num_experts,
            )?;
            let s_bufs = CsrBucketBufs::alloc_and_seed(
                dev.as_ref(),
                &vec![0u32; m_tokens.max(1)],
                m_tokens,
                1,
                1,
            )?;
            let x_buf = alloc_seeded(dev.as_ref(), &in_x, hidden)?;
            let act_buf = alloc_f32(dev.as_ref(), m_tokens * top_k * inter)?;
            let exp_len = (m_tokens * top_k * hidden).max(hidden);
            let exp_out_buf =
                alloc_seeded(dev.as_ref(), &vec![OUTPUT_SENTINEL_F32; exp_len], exp_len)?;
            let sh_act_buf = alloc_f32(dev.as_ref(), m_tokens * inter)?;
            let sh_out_buf = alloc_f32(dev.as_ref(), m_tokens * hidden)?;
            let w_buf = alloc_seeded(dev.as_ref(), &weights, 1)?;
            let h_buf = alloc_seeded(dev.as_ref(), &res0, 1)?;

            let mut cmd = CommandStream::recording(Arc::clone(dev)).map_err(map_dev)?;
            let r_dims = make_block_dims([
                m_tokens,
                hidden,
                inter,
                top_k,
                num_experts,
                stride,
                r_bufs.bound_tiles,
            ])?;
            let s_dims = make_block_dims([m_tokens, hidden, inter, 1, 1, 1, s_bufs.bound_tiles])?;
            let pairs = [
                (
                    build_k.as_ref(),
                    &r_dims,
                    &r_bufs,
                    &routed,
                    &act_buf,
                    &exp_out_buf,
                ),
                (
                    build_shared_k.as_ref(),
                    &s_dims,
                    &s_bufs,
                    &shared,
                    &sh_act_buf,
                    &sh_out_buf,
                ),
            ];
            for (bk, dims, bufs, trip, ab, ob) in pairs {
                let ik = MoeCsrIndirectKernels {
                    build_buckets: bk,
                    fused_swiglu: swiglu_k.as_ref(),
                    down_qmm: down_k.as_ref(),
                };
                record_moe_csr_flat_packed_indirect(
                    &mut cmd,
                    &ik,
                    dims,
                    &bufs.as_bindings(),
                    &trip.bindings(),
                    (&x_buf, ab, ob),
                )?;
            }
            combine_and_submit(
                cmd,
                combine_k.as_ref(),
                (m_tokens, top_k, hidden, stride),
                [
                    &exp_out_buf,
                    &w_buf,
                    &sh_out_buf,
                    &dummy_sg,
                    &h_buf,
                    &fire_cnt,
                ],
            )?;
            let (_, math_tiles, _) = exact_expected_tile_and_expert_counts(
                &indices,
                m_tokens,
                top_k,
                stride,
                num_experts,
            );
            assert_eq!(r_bufs.read_summary()?.active_tile_count, math_tiles);
            if m_tokens == 0 {
                let untouched = exp_out_buf.read().map_err(map_dev)?;
                assert!(
                    untouched
                        .iter()
                        .all(|&v| v.to_bits() == OUTPUT_SENTINEL_F32.to_bits())
                );
                continue;
            }

            let mut ref_h: Vec<f64> = res0.iter().map(|&v| f64::from(v)).collect();
            let mut scr = F64Scratch(
                vec![0.0; inter],
                vec![0.0; inter],
                vec![0.0; inter],
                vec![0.0; hidden],
            );
            for tok in 0..m_tokens {
                let x64: Vec<f64> = in_x[tok * hidden..(tok + 1) * hidden]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let h_out = &mut ref_h[tok * hidden..(tok + 1) * hidden];
                shared.eval_swiglu_down_add_f64(0, 1.0, &x64, &mut scr, h_out);
                for slot in 0..top_k {
                    let (exp, w) = (
                        indices[tok * stride + slot] as usize,
                        f64::from(weights[tok * stride + slot]),
                    );
                    routed.eval_swiglu_down_add_f64(exp, w, &x64, &mut scr, h_out);
                }
            }
            let err = rel_l2_vs_f64(&h_buf.read().map_err(map_dev)?, &ref_h);
            assert!(
                err < REL_L2_TOL,
                "[{backend_label}] E={num_experts} gs={group_size} M={m_tokens} {pattern:?} err={err:.3e}"
            );
        }
    }
    eprintln!(
        "[L192.A f64 Parity] backend={backend_label} dev={} E={num_experts} gs={group_size} M={m_list:?} ok",
        dev.name()
    );
    Ok(())
}

#[test]
fn test_l192a_indirect_fused_swiglu_down_combine_f64_parity_vulkan_and_wgpu() -> Result<()> {
    const P_BOTH: &[RoutingPattern] = &[
        RoutingPattern::SkewedTwo,
        RoutingPattern::SparseOnePerExpert,
    ];
    const P_ZIPF: &[RoutingPattern] = &[RoutingPattern::StridedZipf];
    const P_SP: &[RoutingPattern] = &[RoutingPattern::SparseOnePerExpert];
    let _guard = SUITE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(vk_dev) = vulkan_device() else {
        return Ok(());
    };
    let (d128, d128_g32) = (
        (128, OP_HIDDEN, OP_INTER, 64, TOP_K_EIGHT),
        (128, OP_HIDDEN, OP_INTER, 32, TOP_K_EIGHT),
    );
    let (d256, d512) = (
        (256, OP_HIDDEN, OP_INTER, 64, TOP_K_EIGHT),
        (512, OP_DIM_512E, OP_DIM_512E, 64, TOP_K_EIGHT),
    );
    let specs = [
        FullMoeParitySpec(d128, &[0, 1, 4, 8, 16, 65, 256], P_BOTH, 0x192A_1280),
        FullMoeParitySpec(d128_g32, &[1, 4, 16, 65], P_ZIPF, 0x192A_1283),
        FullMoeParitySpec(d256, &[1, 4, 8, 16, 65, 256], P_BOTH, 0x192A_2560),
        FullMoeParitySpec(d512, &[4, 16], P_SP, 0x192A_5120),
    ];
    for s in &specs {
        verify_indirect_swiglu_down_combine_f64_parity(&vk_dev, "vulkan", s)?;
    }
    if let Some(wgpu_dev) = optional_wgpu_device() {
        for s in &specs[..3] {
            verify_indirect_swiglu_down_combine_f64_parity(&wgpu_dev, "wgpu", s)?;
        }
    }
    Ok(())
}

fn bundle_aligned_bytes(b: &flm_stream::ExpertBundleRef<'_>) -> usize {
    let lens = [
        b.gate_w.len(),
        b.gate_s.len(),
        b.gate_b.len(),
        b.up_w.len(),
        b.up_s.len(),
        b.up_b.len(),
        b.down_w.len(),
        b.down_s.len(),
        b.down_b.len(),
    ];
    lens.into_iter()
        .map(|sz| sz.next_multiple_of(ENGINE_ALIGN))
        .sum()
}

fn build_reversed_multichunk_pool(
    model: &Model,
    per_chunk: usize,
) -> Result<(Arc<dyn SlotPool>, ResidencyManager)> {
    let mut counts = Vec::with_capacity(model.layers.len());
    let mut bundle_bytes = 0usize;
    for l in &model.layers {
        if let MlpModule::Moe(m) = &l.mlp {
            counts.push(m.num_experts);
            if let Some(e0) = m.experts.first() {
                bundle_bytes = bundle_aligned_bytes(&e0.as_bundle_ref());
            }
        } else {
            counts.push(0);
        }
    }
    let chunk_cap = bundle_bytes.next_multiple_of(ENGINE_ALIGN) * per_chunk;
    let raw = MultiChunkSlotPool::new_device_with_mapping(
        model.context.as_ref(),
        counts.iter().sum(),
        bundle_bytes,
        chunk_cap,
        true,
        1,
    )
    .map_err(map_dev)?;
    let pool: Arc<dyn SlotPool> = Arc::new(raw);
    let (mut residency, mut base) = (
        ResidencyManager::new_with_topology(pool.num_slots(), &counts),
        0usize,
    );
    for (li, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(ref moe) = layer.mlp else {
            continue;
        };
        for (ei, expert) in moe.experts.iter().enumerate() {
            let sid = SlotId::new(base + (moe.num_experts - 1 - ei));
            assert!(
                pool.write_slot_bundle(sid, &expert.as_bundle_ref())
                    .map_err(map_dev)?
                    > 0
            );
            residency.mark_resident(LayerIdx::new(li), ExpertId::new(ei), sid);
        }
        base += moe.num_experts;
    }
    assert!(pool.num_slots() > pool.slots_per_chunk());
    Ok((pool, residency))
}

fn verify_chunk_filter_partition(dev: &Arc<dyn ComputeDevice>) -> Result<()> {
    const E: usize = 128;
    let build_k = compile_moe_csr_build_buckets_kernel(dev, MoeCsrExpertCap::E128)?;
    let filter_k = compile_moe_csr_filter_chunk_tiles_kernel(dev)?;
    let (indices, stride) = build_routing_indices(RoutingPattern::SkewedTwo, 65, TOP_K_EIGHT, E);
    let mut lut = vec![LUT_MISS_BIT; E];
    for (e, dst) in lut.iter_mut().enumerate() {
        if e != 13 {
            *dst = to_u32(E - 1 - e)?;
        }
    }
    let bufs = CsrBucketBufs::alloc_and_seed(dev.as_ref(), &indices, 65, TOP_K_EIGHT, E)?;
    let lut_buf = alloc_seeded(dev.as_ref(), &lut, E)?;
    let mut cmd = CommandStream::recording(Arc::clone(dev)).map_err(map_dev)?;
    let dims = make_block_dims([65, 256, 128, TOP_K_EIGHT, E, stride, bufs.bound_tiles])?;
    record_moe_csr_build_buckets(
        &mut cmd,
        build_k.as_ref(),
        &bufs.as_bindings(),
        &dims.build_params(),
    )?;
    cmd.submit_and_wait().map_err(map_dev)?;
    let global_tiles = bufs.read_summary()?.active_tile_count;
    let (mut sum_tiles, mut empty_chunks) = (0u32, 0u32);
    for c_idx in 0..4u32 {
        let mut c = CommandStream::recording(Arc::clone(dev)).map_err(map_dev)?;
        let fp = MoeCsrFilterChunkParams {
            num_experts: 128,
            gate_up_n_blocks: 4,
            down_n_blocks: 8,
            max_active_tiles: to_u32(bufs.bound_tiles)?,
            layer_idx: 0,
            lut_stride: 128,
            window_base_slot: c_idx * 32,
            window_slot_count: 32,
            overflow_slot_idx: 128,
            zero_unmapped: u32::from(c_idx == 0),
            pad0: 0,
            pad1: 0,
        };
        let binds: [&dyn gpu_compute::Binding; 4] =
            [&bufs.offsets, &lut_buf, &bufs.tiles, &bufs.indirect];
        record_moe_csr_filter_chunk_tiles(&mut c, filter_k.as_ref(), binds, &fp)?;
        c.submit_and_wait().map_err(map_dev)?;
        let cs = bufs.read_summary()?;
        sum_tiles += cs.active_tile_count;
        if c_idx > 0 {
            assert_empty_chunk(&cs);
            empty_chunks += 1;
        }
    }
    assert_eq!((sum_tiles, empty_chunks), (global_tiles, 3));
    Ok(())
}

fn run_checked_engine_prefill(
    model: &Model,
    state: &mut SessionState,
    prompt: &[u32],
    (cpu_logits, cpu_f64): (&[f32], &[f64]),
    min_blocks: u64,
    tag: &str,
) -> Result<(f64, u64, u64)> {
    state.is_fully_resident = true;
    reset_moe_csr_blocks_total();
    reset_prefill_host_syncs_total();
    let mut out = vec![0.0_f32; cpu_logits.len()];
    prefill(
        model,
        prompt,
        state,
        Some(PrefillChunkSize::new(prompt.len())?),
        &mut out,
    )?;
    let (blocks, syncs, err) = (
        moe_csr_blocks_total(),
        prefill_host_syncs_total(),
        rel_l2_vs_f64(&out, cpu_f64),
    );
    assert!(
        blocks >= min_blocks && syncs <= ENGINE_MAX_SYNCS,
        "{tag}: blocks={blocks} syncs={syncs}"
    );
    assert!(
        argmax_idx(&out) == argmax_idx(cpu_logits) && err < REL_L2_TOL,
        "{tag}: err={err:.3e}"
    );
    Ok((err, blocks, syncs))
}

fn verify_engine_prefill_on_device(
    dev: &Arc<dyn ComputeDevice>,
    label: &str,
    cfg: &ModelConfig,
    cpu_model: &Model,
    m_list: &[usize],
) -> Result<()> {
    let gm = build_seeded_random_model(Arc::clone(dev), cfg, ENGINE_SEED);
    let moe_n = gm
        .layers
        .iter()
        .filter(|l| matches!(l.mlp, MlpModule::Moe(_)))
        .count() as u64;
    assert!(moe_n >= 2);
    for &m in m_list {
        let prompt = (0..m)
            .map(|i| to_u32((i * 19 + 5) % cfg.vocab_size))
            .collect::<Result<Vec<_>>>()?;
        let cl = flm_quant::q8_act::with_exact_f32_activations(|| -> Result<Vec<f32>> {
            let (mut cs, mut out) = (
                SessionState::for_model(cpu_model),
                vec![0.0; cfg.vocab_size],
            );
            cs.force_cpu = true;
            prefill(cpu_model, &prompt, &mut cs, None, &mut out)?;
            Ok(out)
        })?;
        let c64: Vec<f64> = cl.iter().map(|&v| f64::from(v)).collect();
        let mut fs = SessionState::for_model(&gm);
        let (fe, _, _) = run_checked_engine_prefill(
            &gm,
            &mut fs,
            &prompt,
            (&cl, &c64),
            moe_n,
            &format!("{label}-flat-m{m}"),
        )?;
        if m == 4 || m == 65 {
            let (pool, res) = build_reversed_multichunk_pool(&gm, ENGINE_SLOTS_PER_CHUNK)?;
            let mut ss = SessionState::for_model(&gm)
                .with_slot_pool(pool)
                .with_residency(res);
            let (se, sb, sy) = run_checked_engine_prefill(
                &gm,
                &mut ss,
                &prompt,
                (&cl, &c64),
                moe_n,
                &format!("{label}-sp-m{m}"),
            )?;
            eprintln!(
                "[L192.A Engine E2E] [{label}] dev={} E={ENGINE_EXPERTS} M={m} flat={fe:.3e} sp={se:.3e} syncs={sy} blocks={sb}",
                dev.name()
            );
        }
    }
    Ok(())
}

#[test]
fn test_l192a_multichunk_slot_pool_filter_and_engine_prefill_parity() -> Result<()> {
    let _guard = SUITE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(vk_dev) = vulkan_device() else {
        return Ok(());
    };
    verify_chunk_filter_partition(&vk_dev)?;

    let spec = TinyModelSpec {
        num_layers: ENGINE_LAYERS,
        num_experts: ENGINE_EXPERTS,
        hidden_size: ENGINE_DIM,
        intermediate_size: ENGINE_DIM,
        group_size: ENGINE_DIM,
        vocab_size: ENGINE_VOCAB,
    };
    let mut cfg = ModelConfig::from_json_str(&spec.config_json_string())?;
    cfg.max_position_embeddings = ENGINE_MAX_POS;
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let cpu_model = build_seeded_random_model(cpu_dev, &cfg, ENGINE_SEED);

    verify_engine_prefill_on_device(&vk_dev, "vulkan", &cfg, &cpu_model, &[4, 8, 16, 65, 256])?;
    if let Some(wgpu_dev) = optional_wgpu_device() {
        verify_chunk_filter_partition(&wgpu_dev)?;
        verify_engine_prefill_on_device(&wgpu_dev, "wgpu", &cfg, &cpu_model, &[4, 16, 65])?;
    }
    Ok(())
}

#[test]
fn test_l192a_workgroup_memory_limits_and_rss_budget() -> Result<()> {
    let _guard = SUITE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    assert_eq!(
        (MOE_CSR_QMM_WORKGROUP_BYTES, MOE_CSR_FILTER_WORKGROUP_BYTES),
        (2_128, 0)
    );
    const {
        assert!(MOE_CSR_QMM_WORKGROUP_BYTES < WEBGPU_MAX_WG_STORAGE_BYTES);
    }
    let caps = [
        (MoeCsrExpertCap::E128, 512, 1_156),
        (MoeCsrExpertCap::E256, 1_024, 2_180),
        (MoeCsrExpertCap::E512, 2_048, 4_228),
    ];
    for (cap, exp_build, exp_router) in caps {
        assert_eq!(
            (cap.build_workgroup_bytes(), cap.router_workgroup_bytes()),
            (exp_build, exp_router)
        );
        assert!(exp_router < WEBGPU_MAX_WG_STORAGE_BYTES);
    }
    assert!(
        MOE_CSR_BUILD_WORKGROUP_SIZE.max(MOE_CSR_QMM_WORKGROUP_SIZE) <= WEBGPU_MAX_WG_INVOCATIONS
    );
    for (m, e, expected) in [
        (0, 128, 0),
        (1, 128, 8),
        (4, 128, 32),
        (4, 256, 32),
        (16, 128, 128),
        (16, 256, 128),
        (256, 128, 248),
        (256, 256, 368),
    ] {
        assert_eq!(max_csr_active_tiles(m, 8, e), expected);
    }

    let check_k = |k: &dyn gpu_compute::ComputeKernel| {
        assert!(k.bindings().len() <= WEBGPU_MAX_STORAGE_BINDINGS);
        let wg = k.workgroup_size();
        assert!(wg[0] * wg[1] * wg[2] <= WEBGPU_MAX_WG_INVOCATIONS);
    };
    if let Some(dev) = vulkan_device() {
        for cap in [
            MoeCsrExpertCap::E128,
            MoeCsrExpertCap::E256,
            MoeCsrExpertCap::E512,
        ] {
            check_k(compile_moe_csr_build_buckets_kernel(&dev, cap)?.as_ref());
        }
        for gs in [32u32, 64] {
            for sp in [false, true] {
                check_k(compile_gather_qmm_csr_swiglu_kernel(&dev, gs, sp)?.as_ref());
                for packed in [false, true] {
                    check_k(compile_gather_qmm_csr_kernel(&dev, gs, sp, packed)?.as_ref());
                }
            }
        }
        check_k(compile_moe_csr_filter_chunk_tiles_kernel(&dev)?.as_ref());
    }
    match std::fs::read_to_string("/proc/self/status") {
        Ok(status) => {
            for line in status.lines() {
                if let Some(digits) = line
                    .strip_prefix("VmRSS:")
                    .and_then(|r| r.split_whitespace().next())
                {
                    let rss_kib = digits
                        .parse::<usize>()
                        .map_err(|e| Error::Compute(e.to_string()))?;
                    eprintln!("[L192.A RSS] VmRSS = {rss_kib} KiB (limit {MAX_TEST_RSS_KIB} KiB)");
                    assert!(
                        rss_kib < MAX_TEST_RSS_KIB,
                        "VmRSS {rss_kib} KiB >= {MAX_TEST_RSS_KIB}"
                    );
                }
            }
        }
        Err(err) => eprintln!("[L192.A RSS] /proc/self/status skipped: {err}"),
    }
    Ok(())
}
