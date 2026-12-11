//! Native Vulkan / `wgpu` / WebGPU GPU runner for `thinkingmachines/Inkling-2-Mini`
//! (`inkling2_loop`, `Track L200`).
//!
//! Keeps weights in native quantized representations (`NVFP4` w/ per-expert `.scale`, `Q8_0`,
//! `Q5_K`, `Q4_K`, `Q6_K`, `Q4_0`, `BF16`, `F32`) with automatic `max_storage_buffer_range` bank
//! splitting, priority-tiered GDDR6/GTT placement (pinning spine + hottest core looped layers
//! first), single-`CommandStream` zero-sync per-token execution in [`InklingGpuResidencyMode::AllResident`],
//! bounded LRU expert streaming in [`InklingGpuResidencyMode::StreamedExperts`], both `F32` and
//! `WHT-KV4` device KV banks, and verbatim `FLMIKV1` cartridge export/mount parity.

#![forbid(unsafe_code)]

mod cartridge;
mod expert_cache;
mod kv_state;
mod record;
mod record_layer;
mod record_moe;
mod weights;
mod weights_types;

use std::{path::Path, sync::Arc};

pub use expert_cache::InklingStreamedCacheStats;
use expert_cache::StreamedExpertCache;
use flm_common::{Error, ModelSpec, Result, policy::SparseKvPolicy};
use flm_ops::{
    GpuTensor,
    kernels::{
        inkling::{InklingKernelSet, compile_inkling_nope_attn_wht_kv4},
        wht_kv::{
            WHT_GPU_BLOCK_64, WHT_GPU_BLOCK_128, WhtKvPackSpec, get_or_compile_wht_kv_pack_kernel,
        },
    },
};
use gpu_compute::{CommandStream, ComputeDevice};
pub use kv_state::InklingGpuState;
use kv_state::{ConvSlotCursorSnapshot, GpuKvBank, GpuStepScratch, GpuWhtKvKernels};
use record::{
    StepOutputMode, execute_step_router_split, execute_step_single_submit, read_argmax_token,
};
pub use weights::{DEFAULT_STREAMED_EXPERT_SLOTS, ENV_INKLING_GPU_EXPERT_SLOTS};
use weights::{
    GpuExpertStorage, GpuLoopControllerLayer, GpuOutputChunk, GpuPhysicalLayer, QuantKernelCache,
    parse_streamed_slots_env, upload_inkling_weights,
};

use super::{
    cartridge_bridge::{CartridgeExportMetadata, LoopedCartridgeMountReceipt},
    gguf_loader::InklingGgufReader,
    gguf_runner::{InklingConvSnapshot, InklingGgufRunner},
    kv_f32::{ONE_USIZE, ZERO_F32, ZERO_USIZE, arg_err, shape_err},
    moe::rms_norm_weighted,
    safetensors_loader::{InklingSafetensorsReader, InklingWeightReader},
};
use crate::{
    arch::inkling::{
        InklingLoopConfig,
        namer::{GGUF_INKLING_TOKEN_EMBD, GGUF_INKLING_TOKEN_EMBD_NORM},
    },
    modules::sparse_kv::{FINGERPRINT_BYTES, FlmKvCartridge},
};

const MIN_CONV_KERNEL_SIZE: usize = 2;
const ERR_INVALID_CONV_KERNEL: &str = "Inkling shortconv kernel size must be >= 2";
const ERR_INVALID_SCHEDULE: &str = "invalid Inkling looped schedule alignment";
const ERR_TOKEN_OOB: &str = "token_id out of bounds for unpadded_vocab_size";
const ERR_EMBED_DIM_MISMATCH: &str = "custom embedding length mismatch for Inkling hidden_size";
const ERR_EMBED_NON_FINITE: &str = "non-finite value in custom embedding input";
const ERR_STATE_MISMATCH: &str = "InklingGpuState logical layer count mismatch";
const ERR_EMPTY_PROMPT: &str = "prefill_prompt requires at least one token";

#[derive(Debug, Clone, Copy)]
enum GpuPrefillItem<'a> {
    Token(u32),
    Embedding(&'a [f32]),
}

/// GPU expert residency strategy for [`InklingGpuRunner`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum InklingGpuResidencyMode {
    /// Select [`Self::AllResident`] when spine + experts fit within device VRAM + GTT headroom,
    /// otherwise [`Self::StreamedExperts`].
    #[default]
    Auto,
    /// Upload all spine and routed expert weights to GPU memory (single submit per token).
    AllResident,
    /// Upload spine weights only and stream routed experts on demand via a bounded GPU LRU cache.
    StreamedExperts,
}

impl InklingGpuResidencyMode {
    /// Short human-readable label for CLI banners and JSON reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::AllResident => "AllResident",
            Self::StreamedExperts => "StreamedExperts",
        }
    }
}

/// Construction options for [`InklingGpuRunner`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InklingGpuOptions {
    /// Requested expert residency mode (`Auto`, `AllResident`, or `StreamedExperts`).
    pub residency: InklingGpuResidencyMode,
    /// Optional cap overriding `DeviceCaps::max_storage_buffer_range` (for multi-bank testing).
    pub max_binding_bytes_override: Option<u64>,
    /// Optional explicit per-pool expert slot count for `StreamedExperts` (overrides env var).
    pub streamed_expert_slots: Option<usize>,
    /// Optional subgroup shader compilation override (`None` = auto-detect from `DeviceCaps`).
    pub force_subgroup: Option<bool>,
}

/// GPU weight memory accounting reported by [`InklingGpuRunner::memory_stats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InklingGpuMemoryStats {
    /// Bytes uploaded for attention projections, norms, loop controllers, and `output.weight`.
    pub spine_bytes: u64,
    /// Bytes uploaded for resident routed MoE experts (`0` in `StreamedExperts` mode).
    pub resident_expert_bytes: u64,
    /// Resolved active residency mode.
    pub residency_mode: InklingGpuResidencyMode,
}

impl InklingGpuMemoryStats {
    /// Total static GPU bytes allocated by the runner (`spine_bytes + resident_expert_bytes`).
    #[must_use]
    pub const fn total_weight_bytes(self) -> u64 {
        self.spine_bytes.saturating_add(self.resident_expert_bytes)
    }
}

/// Per-stage GPU timestamp breakdown (in milliseconds) for one forward step.
///
/// Records four contiguous paired regions per logical layer plus `lm_head` (`48 * 8 + 2 = 386`
/// timestamps in single-submit mode, well below the `512`-query Vulkan pool cap) so the stage
/// sums cover ~100% of `total_gpu_ms` in both `AllResident` and `StreamedExperts` modes.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InklingStageProfile {
    /// Attention `AttnRes` mix, cross-pass loop controllers, input `RMSNorms`, `Q`/`K`/`V`/`R`/gate/sink/dynamic-conv projections, causal `K`/`V` short-convolutions, scaled L2 clips, `tau`, and parameter-free `V` `RMSNorm`.
    pub attn_proj_ms: f64,
    /// KV append / `WHT-KV4` pack and zero-`RoPE` `d_rel` + sink attention.
    pub nope_attn_ms: f64,
    /// Sigmoid output gate, `wo`, `attn_post_conv`, block snapshot `RMSNorm`, `FFN` `AttnRes` mix, cross-pass controller, `ffn_norm`, router GEMV, and deterministic top-K selection.
    pub attn_out_ms: f64,
    /// Routed `NVFP4` gate/up gather, fused `SiTU` down-projection, weighted `MoE` combine, and `ffn_post_conv` + residual.
    pub moe_nvfp4_ms: f64,
    /// Routed K-quant / `F32` gate/up, standalone `SiTU`, down-projection, weighted `MoE` combine, and `ffn_post_conv` + residual.
    pub moe_kquant_ms: f64,
    /// Final `output_res_query` mix, `output_norm`, chunked `output.weight`, softcap, and argmax.
    pub lm_head_ms: f64,
    /// Sum of end-to-end GPU timestamp spans across all submissions in the step.
    pub total_gpu_ms: f64,
    /// Host wall-clock time spent recording `CommandStream` dispatches (and resolving streamed expert slots).
    pub host_record_ms: f64,
    /// Host wall-clock time spent waiting on GPU submission completion.
    pub host_wait_ms: f64,
}

/// Native GPU runner for 48-logical-layer `inkling2_loop` checkpoints (`GGUF` & `SafeTensors`,
/// `Vulkan` / `wgpu` / WebGPU).
#[derive(Debug)]
pub struct InklingGpuRunner {
    pub(super) device: Arc<dyn ComputeDevice>,
    pub(super) reader: InklingWeightReader,
    pub(super) unpadded_vocab_size: usize,
    token_embd_norm: Vec<f32>,
    pub(super) output_norm: GpuTensor,
    pub(super) output_res_query: GpuTensor,
    output_chunks: Vec<GpuOutputChunk>,
    layers: Vec<GpuPhysicalLayer>,
    loop_layers: Vec<GpuLoopControllerLayer>,
    kernels: InklingKernelSet,
    quant_kernels: QuantKernelCache,
    force_subgroup: Option<bool>,
    max_binding_bytes: u64,
    streamed_slots_per_pool: usize,
    needs_router_split: bool,
    memory_stats: InklingGpuMemoryStats,
}

impl InklingGpuRunner {
    /// Opens an `inkling2_loop` checkpoint (`.gguf`, `.safetensors`, `.safetensors.index.json`, or
    /// model directory) and uploads native quantized weights to `device`.
    ///
    /// # Errors
    /// Returns [`Error`] if mapping, validation, env parsing, shader compilation, or upload fails.
    pub fn open(
        path: &Path,
        device: Arc<dyn ComputeDevice>,
        options: InklingGpuOptions,
    ) -> Result<Self> {
        let reader = InklingWeightReader::open_auto(path)?;
        Self::from_weight_reader(reader, device, options)
    }

    /// Opens an `inkling2_loop` `SafeTensors` checkpoint explicitly and uploads weights to `device`.
    ///
    /// # Errors
    /// Returns [`Error`] if `config.json`, `SafeTensors` validation, compilation, or upload fails.
    pub fn open_safetensors(
        path: &Path,
        device: Arc<dyn ComputeDevice>,
        options: InklingGpuOptions,
    ) -> Result<Self> {
        let reader = InklingWeightReader::open_safetensors(path)?;
        Self::from_weight_reader(reader, device, options)
    }

    /// Builds a GPU runner from an already-validated [`InklingGgufReader`].
    ///
    /// # Errors
    /// Returns [`Error`] if schedule alignment, env var syntax, compilation, or GPU upload fails.
    pub fn from_reader(
        reader: InklingGgufReader,
        device: Arc<dyn ComputeDevice>,
        options: InklingGpuOptions,
    ) -> Result<Self> {
        Self::from_weight_reader(InklingWeightReader::Gguf(reader), device, options)
    }

    /// Builds a GPU runner from an already-validated [`InklingSafetensorsReader`].
    ///
    /// # Errors
    /// Returns [`Error`] if schedule alignment, env var syntax, compilation, or GPU upload fails.
    pub fn from_safetensors_reader(
        reader: InklingSafetensorsReader,
        device: Arc<dyn ComputeDevice>,
        options: InklingGpuOptions,
    ) -> Result<Self> {
        Self::from_weight_reader(InklingWeightReader::Safetensors(reader), device, options)
    }

    /// Builds a GPU runner from a unified [`InklingWeightReader`] (`GGUF` or `SafeTensors`).
    ///
    /// # Errors
    /// Returns [`Error`] if schedule alignment, env var syntax, compilation, or GPU upload fails.
    pub fn from_weight_reader(
        reader: InklingWeightReader,
        device: Arc<dyn ComputeDevice>,
        options: InklingGpuOptions,
    ) -> Result<Self> {
        let cfg = reader.config();
        let sched = cfg.schedule;
        let block = cfg.attn_res.layers_per_block;
        if cfg.sconv_kernel_size < MIN_CONV_KERNEL_SIZE {
            return Err(Error::Config(format!(
                "{ERR_INVALID_CONV_KERNEL}: got {}",
                cfg.sconv_kernel_size
            )));
        }
        if block == ZERO_USIZE
            || sched.core_start == ZERO_USIZE
            || !sched.core_start.is_multiple_of(block)
            || !sched.core_end.is_multiple_of(block)
        {
            return Err(Error::Config(format!(
                "{ERR_INVALID_SCHEDULE}: core={}..{}, block_size={block}",
                sched.core_start, sched.core_end
            )));
        }
        let env_slots = parse_streamed_slots_env(cfg.num_experts_per_tok)?;
        let streamed_slots_per_pool = match options.streamed_expert_slots {
            Some(v) if v < cfg.num_experts_per_tok.max(ONE_USIZE) => {
                return Err(Error::Config(format!(
                    "streamed_expert_slots ({v}) must be >= num_experts_per_tok ({})",
                    cfg.num_experts_per_tok
                )));
            }
            Some(v) => v,
            None => match env_slots {
                Some(v) => v,
                None => DEFAULT_STREAMED_EXPERT_SLOTS,
            },
        };
        let requested_mode = if options.residency == InklingGpuResidencyMode::Auto
            && (options.streamed_expert_slots.is_some() || env_slots.is_some())
        {
            InklingGpuResidencyMode::StreamedExperts
        } else {
            options.residency
        };

        let unpadded_vocab_size = reader.unpadded_vocab_size()?;
        let token_embd_norm = reader.read_tensor_f32(GGUF_INKLING_TOKEN_EMBD_NORM)?;
        let kernels =
            InklingKernelSet::compile_with_subgroup(device.as_ref(), options.force_subgroup)?;
        let uploaded = upload_inkling_weights(
            &device,
            &reader,
            unpadded_vocab_size,
            requested_mode,
            options.max_binding_bytes_override,
        )?;
        let hw_max = device
            .caps()
            .max_storage_buffer_range
            .min(device.caps().max_buffer_size);
        let max_binding_bytes = options
            .max_binding_bytes_override
            .map_or(hw_max, |ov| ov.min(hw_max));
        let needs_router_split = uploaded.resolved_mode == InklingGpuResidencyMode::StreamedExperts
            || uploaded.layers.iter().any(|l| {
                matches!(
                    (&l.gate_up_exps, &l.down_exps),
                    (
                        GpuExpertStorage::ResidentF32 { .. } | GpuExpertStorage::Streamed(_),
                        _
                    ) | (
                        _,
                        GpuExpertStorage::ResidentF32 { .. } | GpuExpertStorage::Streamed(_)
                    )
                )
            });

        let memory_stats = InklingGpuMemoryStats {
            spine_bytes: uploaded.spine_bytes,
            resident_expert_bytes: uploaded.expert_bytes,
            residency_mode: uploaded.resolved_mode,
        };
        Ok(Self {
            device,
            reader,
            unpadded_vocab_size,
            token_embd_norm,
            output_norm: uploaded.output_norm,
            output_res_query: uploaded.output_res_query,
            output_chunks: uploaded.output_chunks,
            layers: uploaded.layers,
            loop_layers: uploaded.loop_layers,
            kernels,
            quant_kernels: uploaded.quant_kernels,
            force_subgroup: options.force_subgroup,
            max_binding_bytes,
            streamed_slots_per_pool,
            needs_router_split,
            memory_stats,
        })
    }

    /// Borrows the underlying [`ComputeDevice`].
    #[must_use]
    pub fn device(&self) -> &Arc<dyn ComputeDevice> {
        &self.device
    }

    /// Borrows the unified [`InklingWeightReader`] (`GGUF` or `SafeTensors`).
    #[must_use]
    pub const fn weight_reader(&self) -> &InklingWeightReader {
        &self.reader
    }

    /// Borrows the underlying [`InklingGgufReader`] when backed by `GGUF`.
    #[must_use]
    pub const fn gguf_reader(&self) -> Option<&InklingGgufReader> {
        self.reader.gguf_reader()
    }

    /// Borrows the validated [`InklingLoopConfig`].
    #[must_use]
    pub const fn config(&self) -> &InklingLoopConfig {
        self.reader.config()
    }

    /// Unpadded vocabulary size (`200,058` on `Inkling-2-Mini`).
    #[must_use]
    pub const fn unpadded_vocab_size(&self) -> usize {
        self.unpadded_vocab_size
    }

    /// Resolved residency mode (`AllResident` or `StreamedExperts`).
    #[must_use]
    pub const fn residency_mode(&self) -> InklingGpuResidencyMode {
        self.memory_stats.residency_mode
    }

    /// Static GPU weight allocation summary.
    #[must_use]
    pub const fn memory_stats(&self) -> InklingGpuMemoryStats {
        self.memory_stats
    }

    /// Configured GPU slot capacity per expert shape pool in `StreamedExperts` mode (`0` otherwise).
    #[must_use]
    pub const fn streamed_slots_per_pool(&self) -> usize {
        match self.memory_stats.residency_mode {
            InklingGpuResidencyMode::StreamedExperts => self.streamed_slots_per_pool,
            InklingGpuResidencyMode::Auto | InklingGpuResidencyMode::AllResident => ZERO_USIZE,
        }
    }

    /// Number of `max_storage_buffer_range`-legal horizontal slices in `output.weight`.
    #[must_use]
    pub const fn output_chunk_count(&self) -> usize {
        self.output_chunks.len()
    }

    /// High-water mark of allocated device bytes reported by the underlying [`ComputeDevice`].
    #[must_use]
    pub fn device_peak_allocated_bytes(&self) -> Option<u64> {
        self.device.memory_usage().map(|m| m.peak_allocated_bytes)
    }

    /// Human-readable adapter label (e.g. `vulkan:AMD Radeon Pro W6400 (RADV NAVI24)`).
    #[must_use]
    pub fn adapter_label(&self) -> String {
        format!(
            "{}:{}",
            self.device.backend_kind().as_str(),
            self.device.name()
        )
    }

    fn max_gate_rank(&self) -> usize {
        self.loop_layers
            .iter()
            .flat_map(|ll| ll.ctrls.iter().map(|c| c.gate_rank))
            .max()
            .map_or(ONE_USIZE, |r| r.max(ONE_USIZE))
    }

    fn max_unaligned_output_chunk(&self) -> usize {
        self.output_chunks
            .iter()
            .filter(|c| !c.offset_aligned)
            .map(|c| c.row_count)
            .max()
            .map_or(ONE_USIZE, |r| r.max(ONE_USIZE))
    }

    fn build_state_with_kv(&self, kv: GpuKvBank) -> Result<InklingGpuState> {
        let cfg = self.config();
        let conv_slots = InklingGpuState::build_conv_slots(&self.device, cfg)?;
        let conv_bytes_allocated = InklingGpuState::conv_slots_bytes_allocated(&conv_slots)?;
        let conv_cursor_backup = vec![ConvSlotCursorSnapshot::default(); conv_slots.len()];
        let scratch = GpuStepScratch::new(
            &self.device,
            cfg,
            self.unpadded_vocab_size,
            self.max_gate_rank(),
            self.max_unaligned_output_chunk(),
        )?;
        let expert_cache =
            if self.memory_stats.residency_mode == InklingGpuResidencyMode::StreamedExperts {
                if self.streamed_slots_per_pool < cfg.num_experts_per_tok.max(ONE_USIZE) {
                    return Err(Error::Config(format!(
                        "streamed_expert_slots ({}) must be >= num_experts_per_tok ({})",
                        self.streamed_slots_per_pool, cfg.num_experts_per_tok
                    )));
                }
                Some(StreamedExpertCache::new(
                    Arc::clone(&self.device),
                    self.streamed_slots_per_pool,
                    self.max_binding_bytes,
                )?)
            } else {
                None
            };
        Ok(InklingGpuState {
            kv,
            conv_slots,
            conv_bytes_allocated,
            conv_cursor_backup,
            scratch,
            expert_cache,
            stream: CommandStream::new(Arc::clone(&self.device)),
            position: ZERO_USIZE,
            profiling_enabled: false,
            last_profile: None,
        })
    }

    /// Allocates a fresh exact-`f32` [`InklingGpuState`] across all logical layer slots.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid dimensions or GPU allocation failure.
    pub fn new_f32_state(&self) -> Result<InklingGpuState> {
        let kv = InklingGpuState::build_f32_bank(&self.device, self.config())?;
        self.build_state_with_kv(kv)
    }

    /// Allocates a fresh `WHT-KV4` [`InklingGpuState`] compatible with `FLMIKV1` cartridges.
    ///
    /// # Errors
    /// Returns [`Error`] if `head_dim` is unsupported (`!= 64, 128`) or shader compilation fails.
    pub fn new_wht_kv4_state(&self, policy: SparseKvPolicy) -> Result<InklingGpuState> {
        let cfg = self.config();
        let need_64 = cfg.head_dim == WHT_GPU_BLOCK_64 as usize
            || cfg.swa_head_dim == WHT_GPU_BLOCK_64 as usize;
        let need_128 = cfg.head_dim == WHT_GPU_BLOCK_128 as usize
            || cfg.swa_head_dim == WHT_GPU_BLOCK_128 as usize;
        let compile_bundle = |wht_block: u32| -> Result<GpuWhtKvKernels> {
            let pack_plain = get_or_compile_wht_kv_pack_kernel(
                &self.device,
                WhtKvPackSpec {
                    wht_block,
                    use_dc_mean: false,
                    emit_sketch: false,
                    indirect_pos: false,
                },
            )?;
            let pack_dc = get_or_compile_wht_kv_pack_kernel(
                &self.device,
                WhtKvPackSpec {
                    wht_block,
                    use_dc_mean: true,
                    emit_sketch: false,
                    indirect_pos: false,
                },
            )?;
            let attend = compile_inkling_nope_attn_wht_kv4(
                self.device.as_ref(),
                wht_block,
                self.force_subgroup,
            )?;
            Ok(GpuWhtKvKernels {
                pack_plain,
                pack_dc,
                attend,
            })
        };
        let k64 = if need_64 {
            Some(compile_bundle(WHT_GPU_BLOCK_64)?)
        } else {
            None
        };
        let k128 = if need_128 {
            Some(compile_bundle(WHT_GPU_BLOCK_128)?)
        } else {
            None
        };
        let kv = InklingGpuState::build_wht_bank(&self.device, cfg, policy, k64, k128)?;
        self.build_state_with_kv(kv)
    }

    fn validate_state(&self, state: &InklingGpuState) -> Result<()> {
        let expected = self.config().logical_layer_count();
        if state.kv.logical_layer_count() != expected || state.conv_slots.len() != expected {
            return Err(shape_err(format!(
                "{ERR_STATE_MISMATCH}: kv={}, conv={}, expected {expected}",
                state.kv.logical_layer_count(),
                state.conv_slots.len()
            )));
        }
        Ok(())
    }

    fn normed_embedding_for(&self, token_id: u32) -> Result<Vec<f32>> {
        let tok_idx = usize::try_from(token_id)
            .map_err(|err| arg_err(format!("token_id exceeds usize: {err}")))?;
        if tok_idx >= self.unpadded_vocab_size {
            return Err(arg_err(format!(
                "{ERR_TOKEN_OOB}: {token_id} >= {}",
                self.unpadded_vocab_size
            )));
        }
        let cfg = self.config();
        let raw = self.reader.read_row_f32(GGUF_INKLING_TOKEN_EMBD, tok_idx)?;
        let mut cur = vec![ZERO_F32; cfg.hidden_size];
        rms_norm_weighted(&raw, &self.token_embd_norm, cfg.rms_norm_eps, &mut cur)?;
        Ok(cur)
    }

    fn normed_custom_embedding(&self, raw_emb: &[f32]) -> Result<Vec<f32>> {
        let cfg = self.config();
        if raw_emb.len() != cfg.hidden_size {
            return Err(shape_err(format!(
                "{ERR_EMBED_DIM_MISMATCH}: got {}, expected {}",
                raw_emb.len(),
                cfg.hidden_size
            )));
        }
        if !raw_emb.iter().all(|v| v.is_finite()) {
            return Err(arg_err(ERR_EMBED_NON_FINITE.to_owned()));
        }
        let mut cur = vec![ZERO_F32; cfg.hidden_size];
        rms_norm_weighted(raw_emb, &self.token_embd_norm, cfg.rms_norm_eps, &mut cur)?;
        Ok(cur)
    }

    fn run_normed_embedding_mode(
        &self,
        emb: &[f32],
        state: &mut InklingGpuState,
        mode: StepOutputMode,
    ) -> Result<()> {
        if self.needs_router_split {
            execute_step_router_split(self, emb, state, mode)
        } else {
            execute_step_single_submit(self, emb, state, mode)
        }
    }

    fn run_step_mode(
        &self,
        token_id: u32,
        state: &mut InklingGpuState,
        mode: StepOutputMode,
    ) -> Result<()> {
        self.validate_state(state)?;
        let emb = self.normed_embedding_for(token_id)?;
        self.run_normed_embedding_mode(&emb, state, mode)
    }

    fn run_step_embedding_mode(
        &self,
        raw_emb: &[f32],
        state: &mut InklingGpuState,
        mode: StepOutputMode,
    ) -> Result<()> {
        self.validate_state(state)?;
        let emb = self.normed_custom_embedding(raw_emb)?;
        self.run_normed_embedding_mode(&emb, state, mode)
    }

    /// Runs a full 48-logical-layer forward step for `token_id` and returns `[unpadded_vocab_size]`
    /// softcapped output logits.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid token/state or GPU execution failure.
    pub fn step_token(&self, token_id: u32, state: &mut InklingGpuState) -> Result<Vec<f32>> {
        self.run_step_mode(token_id, state, StepOutputMode::FullLogits)?;
        let logits = state.scratch.logits.read_f32()?;
        let _check = InklingGgufRunner::argmax_token(&logits)?;
        Ok(logits)
    }

    /// Runs a full 48-logical-layer GPU forward step for a pre-computed input embedding vector
    /// (`len == hidden_size`, e.g., visual tokens from `Inkling2VisionEncoder`) and returns logits.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid embedding length, non-finite values, or GPU execution failure.
    pub fn step_embedding(
        &self,
        embed_vec: &[f32],
        state: &mut InklingGpuState,
    ) -> Result<Vec<f32>> {
        self.run_step_embedding_mode(embed_vec, state, StepOutputMode::FullLogits)?;
        let logits = state.scratch.logits.read_f32()?;
        let _check = InklingGgufRunner::argmax_token(&logits)?;
        Ok(logits)
    }

    /// Runs a full forward step for `embed_vec` using on-device GPU argmax.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid embedding, state mismatch, or GPU execution failure.
    pub fn step_embedding_argmax(
        &self,
        embed_vec: &[f32],
        state: &mut InklingGpuState,
    ) -> Result<u32> {
        self.run_step_embedding_mode(embed_vec, state, StepOutputMode::ArgmaxOnly)?;
        read_argmax_token(state, self.unpadded_vocab_size)
    }

    /// Runs a full forward step using on-device GPU argmax (reading back `4 B` instead of full logits).
    ///
    /// Matching `argmax_stage1.tmpl.wgsl`, fast GPU argmax skips isolated `NaN` logits (preserving
    /// the highest finite logit) and triggers [`Error::NanPoisoning`] only if all logits are `NaN`
    /// (or if the returned index is out of range). Use [`Self::step_token`] when strict per-element
    /// non-finite logit rejection is required.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid token/state, all-`NaN` logits ([`Error::NanPoisoning`]), or GPU execution failure.
    pub fn step_token_argmax(&self, token_id: u32, state: &mut InklingGpuState) -> Result<u32> {
        self.run_step_mode(token_id, state, StepOutputMode::ArgmaxOnly)?;
        read_argmax_token(state, self.unpadded_vocab_size)
    }

    /// Prefills `token_ids`, skipping `output.weight` on leading tokens, and returns final logits.
    ///
    /// # Errors
    /// Returns [`Error`] if `token_ids` is empty or any token step fails.
    pub fn prefill_prompt(
        &self,
        token_ids: &[u32],
        state: &mut InklingGpuState,
    ) -> Result<Vec<f32>> {
        let Some((&last_tok, leading)) = token_ids.split_last() else {
            return Err(arg_err(ERR_EMPTY_PROMPT.to_owned()));
        };
        for &tok in leading {
            self.run_step_mode(tok, state, StepOutputMode::None)?;
        }
        self.step_token(last_tok, state)
    }

    /// Prefills `token_ids` and returns the greedy argmax token ID for the final prompt token.
    ///
    /// # Errors
    /// Returns [`Error`] if `token_ids` is empty or any token step fails.
    pub fn prefill_prompt_argmax(
        &self,
        token_ids: &[u32],
        state: &mut InklingGpuState,
    ) -> Result<u32> {
        let Some((&last_tok, leading)) = token_ids.split_last() else {
            return Err(arg_err(ERR_EMPTY_PROMPT.to_owned()));
        };
        for &tok in leading {
            self.run_step_mode(tok, state, StepOutputMode::None)?;
        }
        self.step_token_argmax(last_tok, state)
    }

    fn build_gpu_prefill_sequence<'a>(
        token_ids: &[u32],
        visual_embeddings: &'a [&'a [f32]],
        image_token_id: Option<u32>,
    ) -> Vec<GpuPrefillItem<'a>> {
        let has_placeholder = image_token_id.is_some_and(|img_id| token_ids.contains(&img_id));
        let placeholder_count = image_token_id.map_or(ZERO_USIZE, |id| {
            token_ids.iter().filter(|&&t| t == id).count()
        });
        let mut plan = Vec::with_capacity(token_ids.len().saturating_add(visual_embeddings.len()));
        let mut inserted_visuals = false;
        let mut visual_cursor = ZERO_USIZE;
        for (tok_pos, &tok) in token_ids.iter().enumerate() {
            if has_placeholder && Some(tok) == image_token_id {
                if placeholder_count == visual_embeddings.len() {
                    if let Some(&emb) = visual_embeddings.get(visual_cursor) {
                        plan.push(GpuPrefillItem::Embedding(emb));
                        visual_cursor = visual_cursor.saturating_add(ONE_USIZE);
                    }
                } else if !inserted_visuals {
                    for &emb in visual_embeddings {
                        plan.push(GpuPrefillItem::Embedding(emb));
                    }
                    inserted_visuals = true;
                }
                continue;
            }
            plan.push(GpuPrefillItem::Token(tok));
            if !has_placeholder && !inserted_visuals && tok_pos == ZERO_USIZE {
                for &emb in visual_embeddings {
                    plan.push(GpuPrefillItem::Embedding(emb));
                }
                inserted_visuals = true;
            }
        }
        plan
    }

    /// Prefills `token_ids` interleaved with `visual_embeddings`, skipping `output.weight` on
    /// leading items and returning full `[unpadded_vocab_size]` logits on the final item.
    ///
    /// # Errors
    /// Returns [`Error`] if `token_ids` is empty, any embedding mismatches `hidden_size`, or GPU fails.
    pub fn prefill_with_embeddings(
        &self,
        token_ids: &[u32],
        visual_embeddings: &[&[f32]],
        image_token_id: Option<u32>,
        state: &mut InklingGpuState,
    ) -> Result<Vec<f32>> {
        if visual_embeddings.is_empty() {
            return self.prefill_prompt(token_ids, state);
        }
        let seq = Self::build_gpu_prefill_sequence(token_ids, visual_embeddings, image_token_id);
        let Some((last, leading)) = seq.split_last() else {
            return Err(arg_err(ERR_EMPTY_PROMPT.to_owned()));
        };
        for item in leading {
            match *item {
                GpuPrefillItem::Token(tok) => {
                    self.run_step_mode(tok, state, StepOutputMode::None)?;
                }
                GpuPrefillItem::Embedding(emb) => {
                    self.run_step_embedding_mode(emb, state, StepOutputMode::None)?;
                }
            }
        }
        match *last {
            GpuPrefillItem::Token(tok) => self.step_token(tok, state),
            GpuPrefillItem::Embedding(emb) => self.step_embedding(emb, state),
        }
    }

    /// Prefills `token_ids` interleaved with `visual_embeddings` and returns final on-device GPU argmax.
    ///
    /// # Errors
    /// Returns [`Error`] if `token_ids` is empty, any embedding mismatches `hidden_size`, or GPU fails.
    pub fn prefill_with_embeddings_argmax(
        &self,
        token_ids: &[u32],
        visual_embeddings: &[&[f32]],
        image_token_id: Option<u32>,
        state: &mut InklingGpuState,
    ) -> Result<u32> {
        if visual_embeddings.is_empty() {
            return self.prefill_prompt_argmax(token_ids, state);
        }
        let seq = Self::build_gpu_prefill_sequence(token_ids, visual_embeddings, image_token_id);
        let Some((last, leading)) = seq.split_last() else {
            return Err(arg_err(ERR_EMPTY_PROMPT.to_owned()));
        };
        for item in leading {
            match *item {
                GpuPrefillItem::Token(tok) => {
                    self.run_step_mode(tok, state, StepOutputMode::None)?;
                }
                GpuPrefillItem::Embedding(emb) => {
                    self.run_step_embedding_mode(emb, state, StepOutputMode::None)?;
                }
            }
        }
        match *last {
            GpuPrefillItem::Token(tok) => self.step_token_argmax(tok, state),
            GpuPrefillItem::Embedding(emb) => self.step_embedding_argmax(emb, state),
        }
    }

    /// Exports all logical `WHT-KV4` slots and 4-ring convolution histories verbatim (`FLMIKV1`).
    ///
    /// # Errors
    /// Returns [`Error`] if `state` is not `WhtKv4`, eligibility fails, or token count is insufficient.
    pub fn export_cartridge(
        &self,
        spec: &ModelSpec,
        state: &InklingGpuState,
        meta: CartridgeExportMetadata,
    ) -> Result<(FlmKvCartridge, InklingConvSnapshot)> {
        self.validate_state(state)?;
        cartridge::export_gpu_state_cartridge(state, spec, meta)
    }

    /// Mounts a validated `FLMIKV1` cartridge verbatim into an empty `WHT-KV4` [`InklingGpuState`].
    ///
    /// # Errors
    /// Returns [`Error`] if `state` is non-empty, not `WhtKv4`, or fingerprint/layout checks fail.
    pub fn mount_cartridge(
        &self,
        spec: &ModelSpec,
        cartridge: &FlmKvCartridge,
        expected_model_fingerprint: &[u8; FINGERPRINT_BYTES],
        expected_tokenizer_fingerprint: &[u8; FINGERPRINT_BYTES],
        conv_snapshot: Option<&InklingConvSnapshot>,
        state: &mut InklingGpuState,
    ) -> Result<LoopedCartridgeMountReceipt> {
        self.validate_state(state)?;
        cartridge::mount_gpu_state_cartridge(
            state,
            &self.device,
            self.config(),
            spec,
            cartridge,
            (expected_model_fingerprint, expected_tokenizer_fingerprint),
            conv_snapshot,
        )
    }
}
