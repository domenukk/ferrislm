//! Expanded decode replay helpers (`L180.C`, `L196.A`): dynamic Split-K MLA, stochastic GPU
//! sampling, compressed GQA/MLA KV caches (`Bf16`, `Fp8E4m3`, `Q4_0`), and DSA sparse attention
//! across both Vulkan secondary command buffers and native `wgpu` replay plans.

use std::{
    any::Any,
    collections::{HashMap, HashSet, hash_map::DefaultHasher},
    hash::Hash,
    sync::{Arc, Weak},
};

use flm_common::{KvPrecision, Result};
use flm_model::{
    model::{AttentionModule, LayerState, Model},
    modules::{
        gqa::{cache::GqaKvPrecision, record::ID_GQA_DECODE_SPLITK_KERNEL},
        mla::dsa::{
            DSA_INDEX_SCORE_ENTRY, DSA_TOPK_SELECT_ENTRY, DSA_WORKGROUP_SIZE, DsaTopkSelectParams,
            ID_DSA_INDEX_SCORE, ID_DSA_TOPK_SELECT,
        },
    },
};
use flm_ops::kernels::{
    attention_gqa::{GQA_SPLITK_REDUCE_FLAG, GqaParams},
    gqa_sinks::{
        GqaSinkKernelVariant, ID_GQA_DECODE_BF16_SINKS, ID_GQA_DECODE_FP8_E4M3_SINKS,
        ID_GQA_DECODE_SINKS, compile_gqa_sink_indirect_kernel,
    },
    kv_precision::{
        GqaKvQuantParams, ID_GQA_DECODE_BF16, ID_GQA_DECODE_FP8_E4M3, ID_PACK_KV_BF16,
        ID_PACK_KV_FP8, ID_PACK_KV_Q4_0, KvPackMode, PackKvIndirectParams, Q4_0_SUPERBLOCK_ELEMS,
        compile_gqa_decode_kv_quant_indirect_kernel, compile_kv_pack_indirect_kernel,
    },
    mla::{
        ID_MLA_DECODE_DSA, ID_MLA_DECODE_DSA_Q4, ID_MLA_DECODE_REDUCE, ID_MLA_DECODE_REDUCE_Q4,
        ID_MLA_DECODE_SPLITK, MLA_KV_LORA_RANK, MLA_NUM_HEADS, MLA_WORKGROUP_SIZE, MlaParams,
        MlaReduceParams, MlaSplitKParams, compile_mla_decode_dsa_indirect_for_dims,
        compile_mla_decode_reduce_indirect_kernel, device_supports_mla_q4,
        get_or_compile_mla_q4_kernels,
    },
    sampling::{
        ID_STOCHASTIC_SAMPLE, ID_STOCHASTIC_SAMPLE_STAGE1,
        compile_stochastic_sample_indirect_kernel, compile_stochastic_sample_stage1_kernel,
        compile_stochastic_sample_stage2_indirect_kernel,
    },
    scatter_rows::{
        SCATTER_ROWS_WORKGROUP_SIZE, ScatterRowsParams, compile_scatter_rows_ring_kernel,
    },
    wht_kv::{GQA_WHT_MAX_HEAD_DIM, WHT_GPU_BLOCK_64, WHT_GPU_BLOCK_128, select_gpu_wht_block},
};
use gpu_compute::{Binding as _, ComputeDevice, Dispatch, KernelSpec, TypedBuffer};

use super::{
    kernels::{
        FBuf, KArc, ReplaySink, TracedBinding, TracedDispatch, U32_BYTES, err_invalid, vk_err,
    },
    wht_indirect::{MlaKvBufMeta, try_emit_mla_rope_pack_indirect, try_emit_wht_kv4_indirect},
};
use crate::{
    gpu_decode_state::GpuDecodeState,
    sampling::{InlineSampler, InlineSamplingPlan},
    state::SessionState,
};

const SPLITK_LSE_PAIR_WORDS: usize = 2;
const SPLITK_STAGE_BINDING_COUNT: usize = 4;
const SPLITK_REDUCE_Q4_BINDING_COUNT: usize = 5;
const PACK_KV_BINDING_COUNT: usize = 2;
const PACK_KV_PUSH_BYTES: usize = 8;
const STOCHASTIC_SAMPLE_BINDING_COUNT: usize = 1;
const STOCHASTIC_SAMPLE_TWO_STAGE_BINDING_COUNT: usize = 2;
const KV_QUANT_ATTN_BINDING_COUNT: usize = 4;
const GQA_SINKS_ATTN_BINDING_COUNT: usize = 5;
const DSA_SCORE_BINDING_COUNT: usize = 6;
const DSA_TOPK_BINDING_COUNT: usize = 2;
const DSA_DECODE_DENSE_BINDING_COUNT: usize = 5;
const DSA_DECODE_Q4_BINDING_COUNT: usize = 6;
const SAMPLED_TOKEN_POSITION_OFFSET: usize = 1;
const MIN_DSA_TOPK: u32 = 1;
const KV_MODE_Q8_0: u32 = 1;
const KV_MODE_Q4: u32 = 2;
const BF16_ELEMS_PER_WORD: usize = 2;
const FP8_ELEMS_PER_WORD: usize = 4;

#[derive(Debug, Clone, Copy)]
pub(super) struct GqaKvBufMeta {
    pub(super) total_bytes: u64,
    pub(super) cap_tokens: u32,
    pub(super) head_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TracedPackKvParams {
    num_elements: u32,
    out_word_offset: u32,
}

/// Candidate buffer copy evaluated by [`IndirectCaptureCtx::try_emit_dsa_key_scatter`].
#[derive(Debug, Clone, Copy)]
pub(super) struct DsaCopyCandidate {
    pub(super) arena_handle: u64,
    pub(super) src_handle: u64,
    pub(super) src_offset_bytes: u64,
    pub(super) dst_handle: u64,
    pub(super) size_bytes: u64,
}

/// Dispatch outcome for [`try_record_expanded_indirect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum IndirectMatch {
    /// Dispatch was rewritten into the target replay sink.
    Recorded,
    /// Dispatch is not one of the expanded indirect kernels; caller should try standard paths.
    Unhandled,
    /// Dispatch matched an expanded kernel family but had an unsupported binding/push layout.
    Bailout,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum ExpandedKernelKey {
    MlaReduceIndirect,
    MlaReduceQ4IndirectHighOcc,
    StochasticSampleIndirect,
    StochasticSampleStage1,
    StochasticSampleStage2Indirect,
    PackKvIndirect(KvPackMode),
    ScatterRowsRing,
    GqaDecodeKvQuant { is_fp8: bool },
    GqaDecodeDenseSinks,
    GqaDecodeKvQuantSinks { is_fp8: bool },
    DsaIndexScoreIndirect,
    DsaTopkSelectIndirect,
}

/// Device scratch buffers owned by a [`super::capture::ReplayEntry`] so dynamic Split-K and DSA
/// dispatches scale safely across `1..=kv_capacity` without re-recording (`L180.C`, `L196.A`).
#[derive(Debug, Default)]
pub(super) struct ReplayAuxScratch {
    splitk_lse: Option<FBuf>,
    splitk_latent: Option<FBuf>,
    splitk_max_splits: u32,
    dsa_scores: Option<FBuf>,
    dsa_out_pos: Option<TypedBuffer<u32>>,
}

impl ReplayAuxScratch {
    #[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
    pub(super) fn register_device_buffers(
        &self,
        register: &mut dyn FnMut(&Arc<dyn gpu_compute::DeviceBuffer>),
    ) {
        if let Some(ref b) = self.splitk_lse {
            register(b.device_buffer());
        }
        if let Some(ref b) = self.splitk_latent {
            register(b.device_buffer());
        }
        if let Some(ref b) = self.dsa_scores {
            register(b.device_buffer());
        }
        if let Some(ref b) = self.dsa_out_pos {
            register(b.device_buffer());
        }
    }
}

/// Capture-time metadata shared across traced events of one decode step (`L180.C`, `L196.A`).
pub(super) struct IndirectCaptureCtx {
    pub(super) aux: ReplayAuxScratch,
    dsa_capacity_u32: u32,
    pub(super) cap_pos_u32: u32,
    pub(super) gqa_kv_bufs: HashMap<u64, GqaKvBufMeta>,
    pub(super) mla_kv_bufs: HashMap<u64, MlaKvBufMeta>,
    pub(super) kv_cache_handles: HashSet<u64>,
    dsa_k_buf_bytes: HashMap<u64, u64>,
    dsa_layer_dims: Vec<[u32; 6]>,
    dsa_layer_cursor: usize,
    last_dsa_index_topk: u32,
    compiled: HashMap<ExpandedKernelKey, KArc>,
    dsa_compiled: HashMap<[u32; 6], KArc>,
    retained: Vec<KArc>,
    pub(super) dsa_k_weaks: Vec<Weak<dyn Any + Send + Sync>>,
}

impl IndirectCaptureCtx {
    pub(super) fn build(
        model: &Model,
        state: &SessionState,
        cap_pos: usize,
        splitk_active: bool,
    ) -> Result<Self> {
        let dev = model.context.as_ref();
        let cap_pos_u32 = u32::try_from(cap_pos).map_err(vk_err)?;

        let mut aux = ReplayAuxScratch::default();
        let splitk_cap = model
            .layers
            .iter()
            .zip(&state.model_state.layers)
            .filter_map(|(ld, ls)| match (&ld.attention, ls) {
                (AttentionModule::Mla(m), LayerState::Mla(mc))
                    if (splitk_active || m.kv_b_lora.is_some())
                        && m.is_standard_dims()
                        && m.dsa_indexer.is_none()
                        && mc.precision != KvPrecision::WhtKv4
                        && mla_precision_replay_eligible(mc.precision) =>
                {
                    Some(mc.max_seq_len.max(mc.len().saturating_add(1)).max(1))
                }
                _ => None,
            })
            .max();
        if let Some(sk_cap) = splitk_cap {
            let max_splits = MlaSplitKParams::high_occupancy_splits(sk_cap);
            let lse_len = max_splits
                .saturating_mul(MLA_NUM_HEADS)
                .saturating_mul(SPLITK_LSE_PAIR_WORDS);
            let lat_len = max_splits
                .saturating_mul(MLA_NUM_HEADS)
                .saturating_mul(MLA_KV_LORA_RANK);
            aux.splitk_lse = Some(FBuf::storage(dev, lse_len).map_err(vk_err)?);
            aux.splitk_latent = Some(FBuf::storage(dev, lat_len).map_err(vk_err)?);
            aux.splitk_max_splits = u32::try_from(max_splits).map_err(vk_err)?;
        }

        let mut gqa_kv_bufs = HashMap::new();
        let mut mla_kv_bufs = HashMap::new();
        let mut kv_cache_handles = HashSet::new();
        let mut dsa_k_buf_bytes = HashMap::new();
        let mut dsa_layer_dims = Vec::new();
        let mut dsa_k_weaks: Vec<Weak<dyn Any + Send + Sync>> = Vec::new();
        let mut max_dsa_topk = 0usize;
        let mut max_dsa_cap = 0usize;

        for (ld, ls) in model.layers.iter().zip(&state.model_state.layers) {
            if let LayerState::Gqa(gc) = ls
                && let Some(buf) = gc.device_buffer()
            {
                let cap_tokens = u32::try_from(gc.max_seq_len).map_err(vk_err)?;
                let head_dim = u32::try_from(gc.raw_head_dim()).map_err(vk_err)?;
                let handle = buf.buffer().handle().0;
                kv_cache_handles.insert(handle);
                gqa_kv_bufs.insert(
                    handle,
                    GqaKvBufMeta {
                        total_bytes: buf.size_bytes(),
                        cap_tokens,
                        head_dim,
                    },
                );
            }
            if let LayerState::Mla(mc) = ls
                && let Some(buf) = mc.device_buffer()
            {
                kv_cache_handles.insert(buf.buffer().handle().0);
            }
            if let (AttentionModule::Mla(mla), LayerState::Mla(mc)) = (&ld.attention, ls)
                && mc.precision == KvPrecision::WhtKv4
                && let Some(buf) = mc.device_buffer()
            {
                let dims = mc.token_dims();
                match select_gpu_wht_block(dims.latent) {
                    Ok(wht_block)
                        if dims.latent == mla.kv_a_layernorm.dim
                            && dims.rope == mla.qk_rope_head_dim =>
                    {
                        let (latent_w, rope_w) = dims.stored_widths(KvPrecision::WhtKv4);
                        let stored_w = latent_w.saturating_add(rope_w);
                        mla_kv_bufs.insert(
                            buf.buffer().handle().0,
                            MlaKvBufMeta {
                                kv_lora_rank: u32::try_from(dims.latent).map_err(vk_err)?,
                                qk_rope_dim: u32::try_from(dims.rope).map_err(vk_err)?,
                                wht_block,
                                latent_words: u32::try_from(latent_w).map_err(vk_err)?,
                                rope_words: u32::try_from(rope_w).map_err(vk_err)?,
                                stored_token_words: u32::try_from(stored_w).map_err(vk_err)?,
                                cap_tokens: u32::try_from(mc.max_seq_len).map_err(vk_err)?,
                            },
                        );
                    }
                    Ok(_) => {
                        tracing::debug!(
                            cache_latent = dims.latent,
                            cache_rope = dims.rope,
                            "skipping MLA WhtKv4 replay metadata on dim mismatch"
                        );
                    }
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            latent = dims.latent,
                            "skipping MLA WhtKv4 replay metadata on unsupported wht_block"
                        );
                    }
                }
            }
            if let (AttentionModule::Mla(mla), LayerState::Mla(mc)) = (&ld.attention, ls)
                && let Some(ref idx) = mla.dsa_indexer
            {
                let key_dim = idx.spec.key_dim().max(1);
                let k_buf = mc.ensure_device_indexer_k_buffer(dev, key_dim)?;
                let k_cap = k_buf.len().div_euclid(key_dim);
                let layer_cap = mc
                    .max_seq_len
                    .max(k_cap)
                    .max(mc.len().saturating_add(1))
                    .max(1);
                max_dsa_cap = max_dsa_cap.max(layer_cap);
                dsa_k_buf_bytes.insert(k_buf.buffer().handle().0, k_buf.size_bytes());
                let keep_any: Arc<dyn Any + Send + Sync> = k_buf;
                dsa_k_weaks.push(Arc::downgrade(&keep_any));
                let dims = [
                    u32::try_from(mla.num_heads).map_err(vk_err)?,
                    u32::try_from(mla.qk_head_dim).map_err(vk_err)?,
                    u32::try_from(mla.qk_nope_head_dim).map_err(vk_err)?,
                    u32::try_from(mla.qk_rope_head_dim).map_err(vk_err)?,
                    u32::try_from(mla.v_head_dim).map_err(vk_err)?,
                    u32::try_from(mla.kv_a_layernorm.dim).map_err(vk_err)?,
                ];
                dsa_layer_dims.push(dims);
                max_dsa_topk = max_dsa_topk.max(idx.spec.index_topk as usize);
            }
        }

        let dsa_capacity_u32 = if dsa_layer_dims.is_empty() {
            0
        } else {
            let dsa_cap = max_dsa_cap.max(1);
            let pos_cap = max_dsa_topk.min(dsa_cap).max(1);
            aux.dsa_scores = Some(FBuf::storage(dev, dsa_cap).map_err(vk_err)?);
            aux.dsa_out_pos = Some(TypedBuffer::<u32>::storage(dev, pos_cap).map_err(vk_err)?);
            u32::try_from(dsa_cap).map_err(vk_err)?
        };

        Ok(Self {
            aux,
            dsa_capacity_u32,
            cap_pos_u32,
            gqa_kv_bufs,
            mla_kv_bufs,
            kv_cache_handles,
            dsa_k_buf_bytes,
            dsa_layer_dims,
            dsa_layer_cursor: 0,
            last_dsa_index_topk: MIN_DSA_TOPK,
            compiled: HashMap::new(),
            dsa_compiled: HashMap::new(),
            retained: Vec::new(),
            dsa_k_weaks,
        })
    }

    pub(super) fn try_emit_dsa_key_scatter(
        &self,
        sink: &mut dyn ReplaySink,
        scatter_k: &KArc,
        pos_b: TracedBinding,
        copy: DsaCopyCandidate,
    ) -> Result<bool> {
        let Some(&dst_total_bytes) = self.dsa_k_buf_bytes.get(&copy.dst_handle) else {
            return Ok(false);
        };
        let word_bytes = U32_BYTES as u64;
        if (copy.src_offset_bytes != 0 && copy.src_handle != copy.arena_handle)
            || copy.size_bytes == 0
            || !copy.size_bytes.is_multiple_of(word_bytes)
        {
            return Err(err_invalid());
        }
        let key_dim = u32::try_from(copy.size_bytes.div_euclid(word_bytes)).map_err(vk_err)?;
        let sp = ScatterRowsParams {
            num_rows: 1,
            hidden_dim: key_dim,
        };
        let grid = Dispatch::xy(key_dim.div_ceil(SCATTER_ROWS_WORKGROUP_SIZE), 1);
        let src = TracedBinding::storage(copy.src_handle, copy.src_offset_bytes, copy.size_bytes);
        let dst = TracedBinding::storage(copy.dst_handle, 0, dst_total_bytes);
        sink.dispatch(scatter_k, grid, &[src, pos_b, dst], bytemuck::bytes_of(&sp))?;
        Ok(true)
    }

    pub(super) fn retain_kernel(&mut self, kernel: &KArc) {
        let ptr = Arc::as_ptr(kernel).cast::<()>();
        if !self
            .retained
            .iter()
            .any(|existing| std::ptr::eq(Arc::as_ptr(existing).cast::<()>(), ptr))
        {
            self.retained.push(Arc::clone(kernel));
        }
    }

    pub(super) fn into_parts(
        self,
    ) -> (
        ReplayAuxScratch,
        Vec<KArc>,
        Vec<Weak<dyn Any + Send + Sync>>,
    ) {
        let mut kernels: Vec<KArc> = self.compiled.into_values().collect();
        kernels.extend(self.dsa_compiled.into_values());
        kernels.extend(self.retained);
        (self.aux, kernels, self.dsa_k_weaks)
    }

    fn get_or_compile_dsa_decode(&mut self, gpu: &GpuDecodeState, dims: [u32; 6]) -> Result<KArc> {
        if let Some(existing) = self.dsa_compiled.get(&dims) {
            return Ok(Arc::clone(existing));
        }
        let compiled = compile_mla_decode_dsa_indirect_for_dims(
            gpu.kernels.device.as_ref(),
            gpu.kernels.dtype,
            dims,
        )?;
        self.dsa_compiled.insert(dims, Arc::clone(&compiled));
        Ok(compiled)
    }

    pub(super) fn scatter_rows_ring_kernel(&mut self, gpu: &GpuDecodeState) -> Result<KArc> {
        self.get_or_compile(gpu, ExpandedKernelKey::ScatterRowsRing)
    }

    pub(super) fn get_or_compile(
        &mut self,
        gpu: &GpuDecodeState,
        key: ExpandedKernelKey,
    ) -> Result<KArc> {
        if let Some(existing) = self.compiled.get(&key) {
            return Ok(Arc::clone(existing));
        }
        let dev = gpu.kernels.device.as_ref();
        let dtype = gpu.kernels.dtype;
        let compiled = match key {
            ExpandedKernelKey::MlaReduceIndirect => {
                compile_mla_decode_reduce_indirect_kernel(dev, dtype)?
            }
            ExpandedKernelKey::MlaReduceQ4IndirectHighOcc => {
                compile_mla_reduce_q4_indirect_high_occ(dev)?
            }
            ExpandedKernelKey::StochasticSampleIndirect => {
                compile_stochastic_sample_indirect_kernel(dev)?
            }
            ExpandedKernelKey::StochasticSampleStage1 => {
                compile_stochastic_sample_stage1_kernel(dev)?
            }
            ExpandedKernelKey::StochasticSampleStage2Indirect => {
                compile_stochastic_sample_stage2_indirect_kernel(dev)?
            }
            ExpandedKernelKey::PackKvIndirect(mode) => compile_kv_pack_indirect_kernel(dev, mode)?,
            ExpandedKernelKey::ScatterRowsRing => compile_scatter_rows_ring_kernel(dev, dtype)?,
            ExpandedKernelKey::GqaDecodeKvQuant { is_fp8 } => {
                compile_gqa_decode_kv_quant_indirect_kernel(dev, is_fp8)?
            }
            ExpandedKernelKey::GqaDecodeDenseSinks => compile_gqa_sink_indirect_kernel(
                dev,
                GqaSinkKernelVariant::DenseDecode { indirect_pos: true },
            )?,
            ExpandedKernelKey::GqaDecodeKvQuantSinks { is_fp8 } => {
                compile_gqa_sink_indirect_kernel(
                    dev,
                    GqaSinkKernelVariant::PackedDecode {
                        is_fp8,
                        indirect_pos: true,
                    },
                )?
            }
            ExpandedKernelKey::DsaIndexScoreIndirect => compile_dsa_score_indirect(dev)?,
            ExpandedKernelKey::DsaTopkSelectIndirect => compile_dsa_topk_indirect(dev)?,
        };
        self.compiled.insert(key, Arc::clone(&compiled));
        Ok(compiled)
    }
}

fn compile_mla_reduce_q4_indirect_high_occ(dev: &dyn ComputeDevice) -> Result<KArc> {
    const Q4_STD_KV_LORA_RANK: u32 = 512;
    const Q4_STD_QK_NOPE_DIM: u32 = 128;
    const Q4_STD_V_HEAD_DIM: u32 = 128;
    const MLA_REDUCE_Q4_ENTRY: &str = "mla_decode_reduce_q4_kernel";
    let subgroup = device_supports_mla_q4(dev.caps());
    let tpl = flm_ops::shader::mla_decode_reduce_q4::Params::builder()
        .scalar(flm_ops::shader::mla_decode_reduce_q4::Scalar::F32)
        .workgroup_size(MLA_WORKGROUP_SIZE)
        .kv_lora_rank(Q4_STD_KV_LORA_RANK)
        .qk_nope_dim(Q4_STD_QK_NOPE_DIM)
        .v_head_dim(Q4_STD_V_HEAD_DIM)
        .subgroup(subgroup)
        .tokens_per_split(MlaSplitKParams::HIGH_OCCUPANCY_TOKENS_PER_SPLIT_U32)
        .indirect_pos(true)
        .build()
        .template();
    let spec = KernelSpec::new(ID_MLA_DECODE_REDUCE_Q4, "")
        .with_entry_point(MLA_REDUCE_Q4_ENTRY)
        .with_template(&tpl);
    dev.compile(&spec).map_err(vk_err)
}

fn compile_dsa_score_indirect(dev: &dyn ComputeDevice) -> Result<KArc> {
    let tpl = flm_ops::shader::dsa_index_score::Params::builder()
        .workgroup_size(DSA_WORKGROUP_SIZE)
        .indirect_pos(true)
        .build()
        .template();
    let spec = KernelSpec::new(ID_DSA_INDEX_SCORE, "")
        .with_entry_point(DSA_INDEX_SCORE_ENTRY)
        .with_template(&tpl);
    dev.compile(&spec).map_err(vk_err)
}

fn compile_dsa_topk_indirect(dev: &dyn ComputeDevice) -> Result<KArc> {
    let tpl = flm_ops::shader::dsa_topk_select::Params::builder()
        .workgroup_size(DSA_WORKGROUP_SIZE)
        .subgroup(false)
        .indirect_pos(true)
        .build()
        .template();
    let spec = KernelSpec::new(ID_DSA_TOPK_SELECT, "")
        .with_entry_point(DSA_TOPK_SELECT_ENTRY)
        .with_template(&tpl);
    dev.compile(&spec).map_err(vk_err)
}

fn slice_of<T: bytemuck::Pod + gpu_compute::layout::ShaderType + Send + Sync + 'static>(
    buf: &TypedBuffer<T>,
) -> TracedBinding {
    TracedBinding::storage(
        buf.buffer().handle().0,
        buf.offset_bytes(),
        buf.size_bytes(),
    )
}

fn classify_pack_kv_mode(name: &str) -> Option<KvPackMode> {
    if name == ID_PACK_KV_BF16.as_str() {
        Some(KvPackMode::Bf16)
    } else if name == ID_PACK_KV_FP8.as_str() {
        Some(KvPackMode::Fp8E4m3)
    } else if name == ID_PACK_KV_Q4_0.as_str() {
        Some(KvPackMode::Q4_0)
    } else {
        None
    }
}

/// Returns `true` when `gqa` cache's storage precision is supported by decode replay (`L180.C`, `L197.D`).
#[must_use]
pub(super) const fn gqa_precision_replay_eligible(
    cache: &flm_model::modules::gqa::GqaKvCache,
) -> bool {
    let head_dim = cache.raw_head_dim();
    let kv_dim = cache.kv_heads.saturating_mul(head_dim);
    match cache.gqa_precision() {
        GqaKvPrecision::F32 => true,
        GqaKvPrecision::Bf16 => kv_dim > 0 && kv_dim.is_multiple_of(BF16_ELEMS_PER_WORD),
        GqaKvPrecision::Fp8E4m3 => kv_dim > 0 && kv_dim.is_multiple_of(FP8_ELEMS_PER_WORD),
        GqaKvPrecision::Q4_0 => kv_dim > 0 && kv_dim.is_multiple_of(Q4_0_SUPERBLOCK_ELEMS),
        GqaKvPrecision::WhtKv4 => {
            kv_dim > 0
                && head_dim > 0
                && head_dim <= GQA_WHT_MAX_HEAD_DIM
                && head_dim.is_multiple_of(WHT_GPU_BLOCK_64 as usize)
                && kv_dim.is_multiple_of(WHT_GPU_BLOCK_64 as usize)
        }
        GqaKvPrecision::Q8_0 | GqaKvPrecision::Iq4Nl => false,
    }
}

const fn mla_precision_replay_eligible(precision: KvPrecision) -> bool {
    matches!(
        precision,
        KvPrecision::F32 | KvPrecision::Bf16 | KvPrecision::Fp8E4m3 | KvPrecision::WhtKv4
    )
}

/// Returns `true` when an MLA layer (with or without DSA indexer) is supported by replay (`L180.C`, `L197.D`).
#[must_use]
pub(super) const fn mla_layer_replay_eligible(
    mla: &flm_model::modules::mla::MlaAttention,
    cache: &flm_model::modules::mla::cache::MlaKvCache,
) -> bool {
    let prec_ok = mla_precision_replay_eligible(cache.precision);
    if matches!(cache.precision, KvPrecision::WhtKv4) {
        let dims = cache.token_dims();
        let wht_block = if dims.latent.is_multiple_of(WHT_GPU_BLOCK_128 as usize) {
            WHT_GPU_BLOCK_128 as usize
        } else {
            WHT_GPU_BLOCK_64 as usize
        };
        return mla.dsa_indexer.is_none()
            && dims.latent > 0
            && dims.latent.is_multiple_of(WHT_GPU_BLOCK_64 as usize)
            && dims.latent <= wht_block.saturating_mul(4)
            && dims.rope > 0;
    }
    match mla.dsa_indexer.as_ref() {
        Some(idx) => {
            prec_ok
                && idx.wq_b.group_size == flm_model::QUANT_GROUP_SIZE
                && idx.wk.group_size == flm_model::QUANT_GROUP_SIZE
                && idx.weights_proj.group_size == flm_model::QUANT_GROUP_SIZE
        }
        None => prec_ok,
    }
}

/// Hashes sampling plan parameters (excluding per-step RNG seed, fed via `step_words`) into `h`.
pub(super) fn hash_sampling_plan(h: &mut DefaultHasher, gpu: &GpuDecodeState) -> Result<()> {
    let plan = InlineSamplingPlan::for_gpu(gpu)?;
    gpu.greedy_decode
        .load(std::sync::atomic::Ordering::Relaxed)
        .hash(h);
    gpu.debug_introspect_logits
        .load(std::sync::atomic::Ordering::Relaxed)
        .hash(h);
    gpu.cpu_logits_required
        .load(std::sync::atomic::Ordering::Relaxed)
        .hash(h);
    match plan.sampler {
        InlineSampler::DeviceArgmax => 0_u8.hash(h),
        InlineSampler::HostChain(reason) => (1_u8, std::mem::discriminant(&reason)).hash(h),
        InlineSampler::DeviceStochastic(p) => {
            (2_u8, p.temperature.to_bits(), p.top_k, p.top_p.to_bits()).hash(h);
        }
    }
    Ok(())
}

/// Resolves the per-token RNG seed matching `DecodeStateMachine::record_inline_gpu_sampling`.
pub(super) fn resolve_replay_step_seed(
    gpu: &GpuDecodeState,
    state: &SessionState,
    step_u32: u32,
    default_base: u64,
) -> Result<u64> {
    match InlineSamplingPlan::for_gpu(gpu)?.sampler {
        InlineSampler::DeviceStochastic(device) => {
            let sampled_pos = state
                .token_history
                .len()
                .saturating_add(SAMPLED_TOKEN_POSITION_OFFSET);
            Ok(crate::sampling::resolve_step_seed(device.seed, sampled_pos))
        }
        InlineSampler::DeviceArgmax | InlineSampler::HostChain(_) => {
            Ok(default_base.wrapping_add(u64::from(step_u32)))
        }
    }
}

pub(super) struct ExpandedEmitEnv<'a> {
    pub(super) sink: &'a mut dyn ReplaySink,
    pub(super) gpu: &'a GpuDecodeState,
    pub(super) ctx: &'a mut IndirectCaptureCtx,
    pub(super) step_b: TracedBinding,
    pub(super) grid: Dispatch,
}

/// Attempts to encode a dynamic Split-K, stochastic sample, compressed KV, or DSA dispatch.
pub(super) fn try_record_expanded_indirect(
    sink: &mut dyn ReplaySink,
    gpu: &GpuDecodeState,
    ctx: &mut IndirectCaptureCtx,
    step_b: TracedBinding,
    d: &TracedDispatch<'_>,
) -> Result<IndirectMatch> {
    let name = d.kernel_name;
    let grid = Dispatch::new(d.grid[0], d.grid[1], d.grid[2]);

    if name == ID_STOCHASTIC_SAMPLE_STAGE1.as_str() {
        if d.bindings.len() != STOCHASTIC_SAMPLE_TWO_STAGE_BINDING_COUNT {
            return Ok(IndirectMatch::Bailout);
        }
        let k = ctx.get_or_compile(gpu, ExpandedKernelKey::StochasticSampleStage1)?;
        sink.dispatch(&k, grid, d.bindings, d.push_constants)?;
        return Ok(IndirectMatch::Recorded);
    }

    if name == ID_STOCHASTIC_SAMPLE.as_str() {
        let mut rbs: Vec<TracedBinding> = d.bindings.to_vec();
        let key = match rbs.len() {
            STOCHASTIC_SAMPLE_BINDING_COUNT => ExpandedKernelKey::StochasticSampleIndirect,
            STOCHASTIC_SAMPLE_TWO_STAGE_BINDING_COUNT => {
                ExpandedKernelKey::StochasticSampleStage2Indirect
            }
            _ => return Ok(IndirectMatch::Bailout),
        };
        rbs.push(step_b);
        let k = ctx.get_or_compile(gpu, key)?;
        sink.dispatch(&k, grid, &rbs, d.push_constants)?;
        return Ok(IndirectMatch::Recorded);
    }

    let mut env = ExpandedEmitEnv {
        sink,
        gpu,
        ctx,
        step_b,
        grid,
    };

    match try_emit_wht_kv4_indirect(&mut env, d)? {
        IndirectMatch::Unhandled => {}
        outcome => return Ok(outcome),
    }

    if let Some(mode) = classify_pack_kv_mode(name) {
        return emit_pack_kv_indirect(&mut env, mode, d);
    }

    if name == ID_GQA_DECODE_SINKS.as_str() {
        return emit_gqa_dense_sinks_attn(&mut env, d);
    }

    if name == ID_GQA_DECODE_BF16_SINKS.as_str() || name == ID_GQA_DECODE_FP8_E4M3_SINKS.as_str() {
        let is_fp8 = name == ID_GQA_DECODE_FP8_E4M3_SINKS.as_str();
        return emit_gqa_kv_quant_sinks_attn(&mut env, is_fp8, d);
    }

    if name == ID_GQA_DECODE_BF16.as_str() || name == ID_GQA_DECODE_FP8_E4M3.as_str() {
        let is_fp8 = name == ID_GQA_DECODE_FP8_E4M3.as_str();
        return emit_gqa_kv_quant_attn(&mut env, is_fp8, d);
    }

    if name == ID_GQA_DECODE_SPLITK_KERNEL.as_str()
        && d.push_constants.len() == size_of::<GqaKvQuantParams>()
    {
        let qp: GqaKvQuantParams = bytemuck::pod_read_unaligned(d.push_constants);
        let is_fp8 = qp.pad0 != 0 || qp.pad1 != 0;
        return emit_gqa_kv_quant_attn(&mut env, is_fp8, d);
    }

    if name == ID_GQA_DECODE_SPLITK_KERNEL.as_str()
        && d.push_constants.len() != size_of::<GqaParams>()
    {
        return Ok(IndirectMatch::Bailout);
    }

    if name == ID_MLA_DECODE_SPLITK.as_str()
        || name == ID_MLA_DECODE_REDUCE.as_str()
        || name == ID_MLA_DECODE_REDUCE_Q4.as_str()
    {
        return emit_mla_splitk_dynamic(&mut env, d);
    }

    if name == ID_DSA_INDEX_SCORE.as_str()
        || name == ID_DSA_TOPK_SELECT.as_str()
        || name == ID_MLA_DECODE_DSA.as_str()
        || name == ID_MLA_DECODE_DSA_Q4.as_str()
    {
        return emit_dsa_indirect(&mut env, d);
    }

    Ok(IndirectMatch::Unhandled)
}

fn emit_pack_kv_indirect(
    env: &mut ExpandedEmitEnv<'_>,
    mode: KvPackMode,
    d: &TracedDispatch<'_>,
) -> Result<IndirectMatch> {
    let ([b0, b1], Some(raw)) = (d.bindings, d.push_constants.get(..PACK_KV_PUSH_BYTES)) else {
        return Ok(IndirectMatch::Bailout);
    };
    if d.bindings.len() != PACK_KV_BINDING_COUNT {
        return Ok(IndirectMatch::Bailout);
    }
    let traced: TracedPackKvParams = bytemuck::pod_read_unaligned(raw);
    let wpt_usize = mode.words_per_token(traced.num_elements as usize);
    let Ok(wpt) = u32::try_from(wpt_usize) else {
        return Ok(IndirectMatch::Bailout);
    };
    if wpt == 0 {
        return Ok(IndirectMatch::Bailout);
    }
    let Some(meta) = env.ctx.gqa_kv_bufs.get(&b1.buffer_handle).copied() else {
        if mode == KvPackMode::Bf16 {
            return try_emit_mla_rope_pack_indirect(
                env,
                *b0,
                *b1,
                traced.num_elements,
                traced.out_word_offset,
                wpt,
            );
        }
        return Ok(IndirectMatch::Bailout);
    };
    let full_bytes = meta.total_bytes;
    let word_bytes = U32_BYTES as u64;
    let tensor_words_u64 = if b1.size_bytes.saturating_mul(2) == full_bytes {
        b1.size_bytes.div_euclid(word_bytes)
    } else if b1.size_bytes == full_bytes {
        b1.size_bytes.div_euclid(word_bytes * 2)
    } else {
        return Ok(IndirectMatch::Bailout);
    };
    let Ok(tensor_words) = u32::try_from(tensor_words_u64) else {
        return Ok(IndirectMatch::Bailout);
    };
    let cap_tokens = if meta.cap_tokens > 0 {
        meta.cap_tokens
    } else {
        tensor_words.div_euclid(wpt)
    };
    if cap_tokens == 0 || cap_tokens.saturating_mul(wpt) > tensor_words {
        return Ok(IndirectMatch::Bailout);
    }
    let base_word_offset = if traced.out_word_offset >= tensor_words {
        tensor_words
    } else {
        0
    };
    let expected =
        base_word_offset.saturating_add((env.ctx.cap_pos_u32 % cap_tokens).saturating_mul(wpt));
    if expected != traced.out_word_offset {
        return Ok(IndirectMatch::Bailout);
    }
    let push = PackKvIndirectParams {
        num_elements: traced.num_elements,
        base_word_offset,
        cap_tokens,
        words_per_token: wpt,
    };
    let rbs = [*b0, *b1, env.step_b];
    let k = env
        .ctx
        .get_or_compile(env.gpu, ExpandedKernelKey::PackKvIndirect(mode))?;
    env.sink
        .dispatch(&k, env.grid, &rbs, bytemuck::bytes_of(&push))?;
    Ok(IndirectMatch::Recorded)
}

fn emit_gqa_dense_sinks_attn(
    env: &mut ExpandedEmitEnv<'_>,
    d: &TracedDispatch<'_>,
) -> Result<IndirectMatch> {
    let ([_, b1, b2, _, _], Some(raw)) =
        (d.bindings, d.push_constants.get(..size_of::<GqaParams>()))
    else {
        return Ok(IndirectMatch::Bailout);
    };
    if d.bindings.len() != GQA_SINKS_ATTN_BINDING_COUNT
        || b1.buffer_handle != b2.buffer_handle
        || !env.ctx.gqa_kv_bufs.contains_key(&b1.buffer_handle)
    {
        return Ok(IndirectMatch::Bailout);
    }
    let gp: GqaParams = bytemuck::pod_read_unaligned(raw);
    if (gp.sliding_window & GQA_SPLITK_REDUCE_FLAG) != 0 {
        return Ok(IndirectMatch::Bailout);
    }
    let mut rbs: Vec<TracedBinding> = d.bindings.to_vec();
    rbs.push(env.step_b);
    let k = env
        .ctx
        .get_or_compile(env.gpu, ExpandedKernelKey::GqaDecodeDenseSinks)?;
    env.sink.dispatch(&k, env.grid, &rbs, d.push_constants)?;
    Ok(IndirectMatch::Recorded)
}

fn emit_gqa_kv_quant_sinks_attn(
    env: &mut ExpandedEmitEnv<'_>,
    is_fp8: bool,
    d: &TracedDispatch<'_>,
) -> Result<IndirectMatch> {
    let ([_, b1, b2, _, _], Some(raw)) = (
        d.bindings,
        d.push_constants.get(..size_of::<GqaKvQuantParams>()),
    ) else {
        return Ok(IndirectMatch::Bailout);
    };
    if d.bindings.len() != GQA_SINKS_ATTN_BINDING_COUNT || b1.buffer_handle != b2.buffer_handle {
        return Ok(IndirectMatch::Bailout);
    }
    let Some(meta) = env.ctx.gqa_kv_bufs.get(&b1.buffer_handle).copied() else {
        return Ok(IndirectMatch::Bailout);
    };
    if meta.cap_tokens == 0 {
        return Ok(IndirectMatch::Bailout);
    }
    let mut qp: GqaKvQuantParams = bytemuck::pod_read_unaligned(raw);
    if is_fp8 && (qp.pad0 == KV_MODE_Q8_0 || (qp.pad0 == KV_MODE_Q4 && qp.pad1 != 0)) {
        return Ok(IndirectMatch::Bailout);
    }
    qp.pad2 = meta.cap_tokens;
    let mut rbs: Vec<TracedBinding> = d.bindings.to_vec();
    rbs.push(env.step_b);
    let k = env
        .ctx
        .get_or_compile(env.gpu, ExpandedKernelKey::GqaDecodeKvQuantSinks { is_fp8 })?;
    env.sink
        .dispatch(&k, env.grid, &rbs, bytemuck::bytes_of(&qp))?;
    Ok(IndirectMatch::Recorded)
}

fn emit_gqa_kv_quant_attn(
    env: &mut ExpandedEmitEnv<'_>,
    is_fp8: bool,
    d: &TracedDispatch<'_>,
) -> Result<IndirectMatch> {
    let ([_, b1, b2, _], Some(raw)) = (
        d.bindings,
        d.push_constants.get(..size_of::<GqaKvQuantParams>()),
    ) else {
        return Ok(IndirectMatch::Bailout);
    };
    if d.bindings.len() != KV_QUANT_ATTN_BINDING_COUNT || b1.buffer_handle != b2.buffer_handle {
        return Ok(IndirectMatch::Bailout);
    }
    let Some(meta) = env.ctx.gqa_kv_bufs.get(&b1.buffer_handle).copied() else {
        return Ok(IndirectMatch::Bailout);
    };
    if meta.cap_tokens == 0 {
        return Ok(IndirectMatch::Bailout);
    }
    let mut qp: GqaKvQuantParams = bytemuck::pod_read_unaligned(raw);
    if is_fp8 && (qp.pad0 == KV_MODE_Q8_0 || (qp.pad0 == KV_MODE_Q4 && qp.pad1 != 0)) {
        return Ok(IndirectMatch::Bailout);
    }
    qp.pad2 = meta.cap_tokens;
    let mut rbs: Vec<TracedBinding> = d.bindings.to_vec();
    rbs.push(env.step_b);
    let k = env
        .ctx
        .get_or_compile(env.gpu, ExpandedKernelKey::GqaDecodeKvQuant { is_fp8 })?;
    env.sink
        .dispatch(&k, env.grid, &rbs, bytemuck::bytes_of(&qp))?;
    Ok(IndirectMatch::Recorded)
}

fn emit_mla_splitk_dynamic(
    env: &mut ExpandedEmitEnv<'_>,
    d: &TracedDispatch<'_>,
) -> Result<IndirectMatch> {
    let (Some(lse_buf), Some(lat_buf)) = (
        env.ctx.aux.splitk_lse.as_ref(),
        env.ctx.aux.splitk_latent.as_ref(),
    ) else {
        return Ok(IndirectMatch::Bailout);
    };
    let (lse_s, lat_s) = (slice_of(lse_buf), slice_of(lat_buf));
    let max_splits = env.ctx.aux.splitk_max_splits.max(1);
    let name = d.kernel_name;

    if name == ID_MLA_DECODE_SPLITK.as_str() {
        let ([b0, b1, _, _], Some(raw)) = (
            d.bindings,
            d.push_constants.get(..size_of::<MlaSplitKParams>()),
        ) else {
            return Ok(IndirectMatch::Bailout);
        };
        if d.bindings.len() != SPLITK_STAGE_BINDING_COUNT {
            return Ok(IndirectMatch::Bailout);
        }
        let mut sp: MlaSplitKParams = bytemuck::pod_read_unaligned(raw);
        sp.num_splits = max_splits;
        sp.pad0 = MlaSplitKParams::HIGH_OCCUPANCY_TOKENS_PER_SPLIT_U32;
        let rbs = [*b0, *b1, lse_s, lat_s, env.step_b];
        let k = Arc::clone(&env.gpu.kernels.decode_indirect_kernels()?.mla_decode_splitk);
        env.sink.dispatch(
            &k,
            Dispatch::linear(max_splits),
            &rbs,
            bytemuck::bytes_of(&sp),
        )?;
        return Ok(IndirectMatch::Recorded);
    }

    let Some(raw) = d.push_constants.get(..size_of::<MlaReduceParams>()) else {
        return Ok(IndirectMatch::Bailout);
    };
    let mut rp: MlaReduceParams = bytemuck::pod_read_unaligned(raw);
    rp.num_splits = max_splits;
    rp.pad0 = MlaSplitKParams::HIGH_OCCUPANCY_TOKENS_PER_SPLIT_U32;

    if name == ID_MLA_DECODE_REDUCE.as_str() {
        let [_, _, b2, b3] = d.bindings else {
            return Ok(IndirectMatch::Bailout);
        };
        if d.bindings.len() != SPLITK_STAGE_BINDING_COUNT {
            return Ok(IndirectMatch::Bailout);
        }
        let rbs = [lse_s, lat_s, *b2, *b3, env.step_b];
        let k = env
            .ctx
            .get_or_compile(env.gpu, ExpandedKernelKey::MlaReduceIndirect)?;
        env.sink
            .dispatch(&k, env.grid, &rbs, bytemuck::bytes_of(&rp))?;
        return Ok(IndirectMatch::Recorded);
    }

    let [_, _, b2, b3, b4] = d.bindings else {
        return Ok(IndirectMatch::Bailout);
    };
    if d.bindings.len() != SPLITK_REDUCE_Q4_BINDING_COUNT {
        return Ok(IndirectMatch::Bailout);
    }
    let rbs = [lse_s, lat_s, *b2, *b3, *b4, env.step_b];
    let k = env
        .ctx
        .get_or_compile(env.gpu, ExpandedKernelKey::MlaReduceQ4IndirectHighOcc)?;
    env.sink
        .dispatch(&k, env.grid, &rbs, bytemuck::bytes_of(&rp))?;
    Ok(IndirectMatch::Recorded)
}

fn emit_dsa_indirect(
    env: &mut ExpandedEmitEnv<'_>,
    d: &TracedDispatch<'_>,
) -> Result<IndirectMatch> {
    let (Some(scores_buf), Some(pos_buf)) = (
        env.ctx.aux.dsa_scores.as_ref(),
        env.ctx.aux.dsa_out_pos.as_ref(),
    ) else {
        return Ok(IndirectMatch::Bailout);
    };
    let (scores_s, pos_s) = (slice_of(scores_buf), slice_of(pos_buf));
    let name = d.kernel_name;

    if name == ID_DSA_INDEX_SCORE.as_str() {
        let [b0, b1, b2, b3, b4, _] = d.bindings else {
            return Ok(IndirectMatch::Bailout);
        };
        if d.bindings.len() != DSA_SCORE_BINDING_COUNT {
            return Ok(IndirectMatch::Bailout);
        }
        let rbs = [*b0, *b1, *b2, *b3, *b4, scores_s, env.step_b];
        let cap_grid =
            Dispatch::linear(env.ctx.dsa_capacity_u32.max(1).div_ceil(DSA_WORKGROUP_SIZE));
        let k = env
            .ctx
            .get_or_compile(env.gpu, ExpandedKernelKey::DsaIndexScoreIndirect)?;
        env.sink.dispatch(&k, cap_grid, &rbs, d.push_constants)?;
        return Ok(IndirectMatch::Recorded);
    }

    if name == ID_DSA_TOPK_SELECT.as_str() {
        let Some(raw) = d.push_constants.get(..size_of::<DsaTopkSelectParams>()) else {
            return Ok(IndirectMatch::Bailout);
        };
        if d.bindings.len() != DSA_TOPK_BINDING_COUNT {
            return Ok(IndirectMatch::Bailout);
        }
        let tp: DsaTopkSelectParams = bytemuck::pod_read_unaligned(raw);
        env.ctx.last_dsa_index_topk = tp.index_topk.max(MIN_DSA_TOPK);
        let rbs = [scores_s, pos_s, env.step_b];
        let k = env
            .ctx
            .get_or_compile(env.gpu, ExpandedKernelKey::DsaTopkSelectIndirect)?;
        env.sink
            .dispatch(&k, Dispatch::linear(1), &rbs, d.push_constants)?;
        return Ok(IndirectMatch::Recorded);
    }

    let Some(raw) = d.push_constants.get(..size_of::<MlaParams>()) else {
        return Ok(IndirectMatch::Bailout);
    };
    let mut mp: MlaParams = bytemuck::pod_read_unaligned(raw);
    mp.seq_len = env.ctx.last_dsa_index_topk;
    let Some(&dims) = env.ctx.dsa_layer_dims.get(env.ctx.dsa_layer_cursor) else {
        return Ok(IndirectMatch::Bailout);
    };
    env.ctx.dsa_layer_cursor += 1;

    if name == ID_MLA_DECODE_DSA.as_str() {
        let [b0, b1, b2, b3, _] = d.bindings else {
            return Ok(IndirectMatch::Bailout);
        };
        if d.bindings.len() != DSA_DECODE_DENSE_BINDING_COUNT {
            return Ok(IndirectMatch::Bailout);
        }
        let rbs = [*b0, *b1, *b2, *b3, pos_s, env.step_b];
        let k = env.ctx.get_or_compile_dsa_decode(env.gpu, dims)?;
        env.sink
            .dispatch(&k, env.grid, &rbs, bytemuck::bytes_of(&mp))?;
        return Ok(IndirectMatch::Recorded);
    }

    let [b0, b1, b2, b3, b4, _] = d.bindings else {
        return Ok(IndirectMatch::Bailout);
    };
    if d.bindings.len() != DSA_DECODE_Q4_BINDING_COUNT {
        return Ok(IndirectMatch::Bailout);
    }
    let rbs = [*b0, *b1, *b2, *b3, *b4, pos_s, env.step_b];
    let k = get_or_compile_mla_q4_kernels(&env.gpu.kernels.device)?.decode_dsa_indirect;
    env.ctx.retain_kernel(&k);
    env.sink
        .dispatch(&k, env.grid, &rbs, bytemuck::bytes_of(&mp))?;
    Ok(IndirectMatch::Recorded)
}
