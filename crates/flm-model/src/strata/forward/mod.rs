//! End-to-end `StrataModel` loader, batched prefill, and zero-alloc decode (`L189.A`, `L191.C`).

mod byte_sources;
mod shard;
mod shard_planner;
mod shard_wire;
mod state;

use std::{
    ops::Range,
    path::{Path, PathBuf},
    sync::Arc,
};

pub use byte_sources::{StrataByteSources, StrataLatentDenseFormat};
use flm_common::{
    Error, Instant, Result,
    memory_budget::{ResolvedStrataResidency, StrataDuChoice, StrataFitPlan, StrataResidencyMode},
    policy::DeviceProfile,
};
use flm_quant::q8_act::quantize_row_q8_1;
use flm_simd::Q8_BLOCK_ELEMS;
use gpu_compute::device::ComputeDevice;
use serde::{Deserialize, Serialize};
pub(crate) use shard::set_strata_session_pos;
pub use shard_planner::{
    MAX_STRATA_CLUSTER_PHONES, StrataPhoneClusterPlan, StrataPhoneShardAssignment,
};
pub use shard_wire::{
    StrataShardActivationPacket, StrataShardBatchPacket, WIRE_DTYPE_BF16, WIRE_DTYPE_F32,
    WIRE_DTYPE_Q8_0,
};
pub use state::StrataSessionState;

use super::{
    config::{StrataExpertFormat, StrataExpertsManifest, StrataGeometry, StrataModelJson},
    gpu_accel::{StrataGpuAccel, StrataGpuPolicy},
    layout::{LayerBytes, LayerMixerLayout, TrunkLayout},
    num::{sub, sub_mut},
    ops_batch::{LayerSlice, TokenBatchSpan},
    ops_gdn::{GdnScratch, GdnStepCtx, gdn_layer_step_with_arena},
    ops_hc_ple::{HcScratch, PleScratch, hc_read, hc_write, ple_block_step},
    ops_moe::{MoeLayerInputs, MoeScratch, MoeSubTimings, moe_layer_step},
    ops_qsa::{QsaLayerCtx, QsaScratch, StrataRopeFreqs, qsa_layer_step},
    ple::{PleTableReader, compute_ngram_rows},
    storage::{LatentDenseSpec, StrataWeightBackend},
    tokenizer::StrataTokenizer,
};
#[cfg(not(target_arch = "wasm32"))]
use super::{
    shard_slice::{OpenedLocalPackMeta, open_local_strata_pack_meta, open_ple_and_tokenizer},
    storage::LowRamPinOptions,
};

#[cfg(not(target_arch = "wasm32"))]
const FILE_EXPERTS_BIN: &str = "experts.bin";
#[cfg(not(target_arch = "wasm32"))]
const ENV_FLM_CPU_THREADS: &str = "FLM_CPU_THREADS";
/// Maximum tokens processed per layer-major prefill chunk (`256` tokens × `40 KiB` residual = `10 MiB`).
const MAX_LAYER_MAJOR_PREFILL_CHUNK: usize = 256;

/// Options controlling how [`StrataModel::open`] or [`StrataModel::from_byte_sources`] sizes
/// residency, `D`/`U` format, and GPU offload.
#[derive(Clone, Debug)]
pub struct StrataModelOpenOptions {
    /// Host/device hardware profile for [`StrataFitPlan::solve`].
    pub device_profile: DeviceProfile,
    /// Desired residency tier (`Auto`, `ResidentFast`, or `LowRamStream`).
    pub residency_mode: StrataResidencyMode,
    /// Desired latent `D`/`U` format (`Auto`, `Q8`, or `Q4`).
    pub du_choice: StrataDuChoice,
    /// Requested context length (`0` selects mode default: `8192` resident, `4096` low-RAM).
    pub requested_context_len: usize,
    /// Optional explicit host/device RAM ceiling in bytes (for testing / mobile enforcement).
    pub explicit_memory_budget_bytes: Option<u64>,
    /// Optional Vulkan / WebGPU compute device for shader acceleration.
    pub gpu_device: Option<Arc<dyn ComputeDevice>>,
    /// Policy controlling GPU weight offload.
    pub gpu_policy: StrataGpuPolicy,
}

impl Default for StrataModelOpenOptions {
    fn default() -> Self {
        Self {
            device_profile: DeviceProfile::default(),
            residency_mode: StrataResidencyMode::Auto,
            du_choice: StrataDuChoice::Auto,
            requested_context_len: 0,
            explicit_memory_budget_bytes: None,
            gpu_device: None,
            gpu_policy: StrataGpuPolicy::Auto,
        }
    }
}

/// Cumulative per-stage forward timing breakdown (nanoseconds) for profiling and optimization.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct StrataStageProfile {
    /// Number of tokens profiled.
    pub tokens: u64,
    /// Token embedding lookup.
    pub embed_ns: u64,
    /// PLE n-gram hashing + `pread`/cache gather.
    pub ple_gather_ns: u64,
    /// PLE block projection + signed-sqrt gate + dilated conv.
    pub ple_block_ns: u64,
    /// Hyper-connection read + write across both sub-blocks and final readout.
    pub hc_ns: u64,
    /// Gated `DeltaNet` recurrent layers (`36` layers).
    pub gdn_ns: u64,
    /// QSA indexed attention + Lightning Indexer layers (`12` layers).
    pub qsa_ns: u64,
    /// MoE router projection + top-10 selection.
    pub router_ns: u64,
    /// Active-group latent `D` + colscale + activation quantization.
    pub latent_d_ns: u64,
    /// Top-10 routed latent experts `A` (`Q3_K`/`IQ4_NL` or `NVFP4`).
    pub latent_a_ns: u64,
    /// Group-pooled latent `U`.
    pub latent_u_ns: u64,
    /// Shared `SwiGLU` expert + scalar sigmoid gate + combine.
    pub shared_exp_ns: u64,
    /// Final `output.weight` LM head projection.
    pub lm_head_ns: u64,
}

/// Fully loaded, validated `qwen4exp` / `strata` Latent Sparse MoE model (`L189.A`, `L191.C`).
pub struct StrataModel {
    pack_dir: PathBuf,
    model_json: StrataModelJson,
    pub(crate) geom: StrataGeometry,
    pub(crate) layout: TrunkLayout,
    pub(crate) experts: StrataExpertsManifest,
    pub(crate) du_spec: LatentDenseSpec,
    pub(crate) labels: Vec<u8>,
    pub(crate) inv_colscales: Option<Vec<f32>>,
    pub(crate) rope: StrataRopeFreqs,
    pub(crate) fit_plan: StrataFitPlan,
    pub(crate) backend: StrataWeightBackend,
    pub(crate) ple_reader: Option<PleTableReader>,
    tokenizer: StrataTokenizer,
    pub(crate) gpu: Option<StrataGpuAccel>,
    load_elapsed_ms: f64,
}

impl Drop for StrataModel {
    fn drop(&mut self) {
        super::mtp::unregister_model_sidecars(self);
        super::loop_adapter::unregister_model_loop_adapter(self);
    }
}

pub(crate) fn session_residual(state: &StrataSessionState) -> &[f32] {
    &state.residual
}

pub(crate) fn session_residual_mut(state: &mut StrataSessionState) -> &mut [f32] {
    &mut state.residual
}

impl std::fmt::Debug for StrataModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StrataModel")
            .field("pack_dir", &self.pack_dir)
            .field("model_name", &self.model_json.model_name)
            .field("n_layers", &self.geom.n_layers)
            .field("n_embd", &self.geom.n_embd)
            .field("latent_dim", &self.experts.latent_dim)
            .field("expert_format", &self.experts.format)
            .field("residency", &self.fit_plan.residency)
            .field("du_q4", &self.du_spec.is_q4)
            .finish_non_exhaustive()
    }
}

/// Computes the optional auto-expanded pool thread count for large `ResidentFast` Strata models.
///
/// Uses `topo.performance_cores` (never `physical_cores`, so heterogeneous big.LITTLE `SoCs` like
/// `Tensor G2` stay pinned to performance cores instead of waiting on efficiency-core stragglers)
/// and returns `None` whenever an explicit override is active (`has_env_override` or
/// `current_threads != default_workers`).
#[must_use]
pub const fn resolve_strata_resident_auto_threads(
    topo: &flm_common::parallelism::CpuTopology,
    default_workers: usize,
    current_threads: usize,
    has_env_override: bool,
) -> Option<usize> {
    if has_env_override || current_threads != default_workers {
        return None;
    }
    let perf = topo.performance_cores.get();
    let max_pool = flm_common::parallelism::MAX_POOL_THREADS;
    let target_threads = if perf < max_pool { perf } else { max_pool };
    if current_threads < target_threads {
        Some(target_threads)
    } else {
        None
    }
}

impl StrataModel {
    /// Open, strictly validate, and initialize a `strata` Latent Sparse MoE pack at `pack_dir` (`L189.A`).
    ///
    /// # Errors
    /// Fails loudly with [`Error::Config`], [`Error::InvalidShape`], [`Error::InvalidDType`], or
    /// [`Error::Io`] on any missing file, bad magic/version, shape mismatch, truncated archive, or
    /// insufficient memory budget.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(pack_dir: impl AsRef<Path>, opts: StrataModelOpenOptions) -> Result<Self> {
        let t0 = Instant::now();
        let dir = pack_dir.as_ref().to_path_buf();
        let OpenedLocalPackMeta {
            model_json,
            skel_path,
            skel_hdr,
            geom,
            layout,
            experts,
            inv_colscales,
            du_spec,
            selected_du_path,
            labels,
            ple_path,
            has_ple_file,
            sizing,
            fit_plan,
        } = open_local_strata_pack_meta(&dir, &opts)?;

        if fit_plan.residency == ResolvedStrataResidency::ResidentFast
            && sizing.experts_bytes >= flm_common::memory_budget::GIB_BYTES
            && let Some(target_threads) = resolve_strata_resident_auto_threads(
                flm_common::parallelism::CpuTopology::detect(),
                flm_common::parallelism::Parallelism::current().worker_count(),
                flm_common::global_cpu_thread_pool().num_threads(),
                std::env::var_os(ENV_FLM_CPU_THREADS).is_some(),
            )
        {
            let pool = flm_common::reconfigure_global_cpu_thread_pool(target_threads);
            debug_assert!(pool.num_threads() >= 1);
        }

        let experts_path = dir.join(FILE_EXPERTS_BIN);
        let backend = StrataWeightBackend::open(
            fit_plan.residency,
            LowRamPinOptions {
                pin_du_mmap: fit_plan.pin_latent_dense_mmap,
                keep_lm_head_resident: fit_plan.keep_lm_head_resident,
            },
            &skel_path,
            &selected_du_path,
            &experts_path,
            &layout,
            experts.total_bytes,
        )?;
        let (ple_reader, tokenizer, rope) =
            open_ple_and_tokenizer(&dir, &ple_path, has_ple_file, &geom, &fit_plan)?;
        let profile_is_uma = opts.device_profile.memory.architecture
            == flm_common::policy::MemoryArchitecture::Unified;
        let gpu = shard::open_optional_gpu_with_uma(
            opts.gpu_device,
            opts.gpu_policy,
            fit_plan.gpu_hot_weight_budget_bytes,
            &backend,
            &layout,
            (&du_spec, profile_is_uma),
        )?;

        let model = Self {
            pack_dir: dir,
            model_json,
            geom,
            layout,
            experts,
            du_spec,
            labels,
            inv_colscales,
            rope,
            fit_plan,
            backend,
            ple_reader,
            tokenizer,
            gpu,
            load_elapsed_ms: t0.elapsed().as_secs_f64() * 1_000.0,
        };
        super::mtp::init_opened_model_sidecars(&model, &skel_path, &skel_hdr)?;
        super::loop_adapter::init_opened_model_loop_adapter(&model, &model.pack_dir)?;
        Ok(model)
    }

    pub(super) fn require_embed_tensor(&self, op: &str) -> Result<()> {
        if self.layout.token_embd.byte_len == 0 {
            return Err(Error::Config(format!(
                "{op}: token_embd.weight is not loaded on this sliced worker shard"
            )));
        }
        Ok(())
    }

    pub(super) fn require_lm_head_tensors(&self, op: &str) -> Result<()> {
        if self.layout.output_weight.byte_len == 0 || self.layout.output_hc_bytes == 0 {
            return Err(Error::Config(format!(
                "{op}: output.weight / output_hc tensors are not loaded on this sliced worker shard"
            )));
        }
        Ok(())
    }

    pub(super) fn require_loaded_layer_range(
        &self,
        layer_range: &Range<usize>,
        op: &str,
    ) -> Result<()> {
        for l in layer_range.clone() {
            let loaded_trunk = self
                .layout
                .layers
                .get(l)
                .is_some_and(|layer| layer.span_bytes > 0);
            if !loaded_trunk || !self.du_spec.contains_layer(l) {
                return Err(Error::Config(format!(
                    "{op}: layer {l} is not loaded in this sliced Strata shard"
                )));
            }
        }
        Ok(())
    }

    /// Pack directory path (or logical pack name when loaded via [`Self::from_byte_sources`]).
    #[must_use]
    pub fn pack_dir(&self) -> &Path {
        &self.pack_dir
    }

    /// Parsed `model.json` metadata.
    #[must_use]
    pub const fn model_json(&self) -> &StrataModelJson {
        &self.model_json
    }

    /// Validated `qwen4exp` trunk geometry.
    #[must_use]
    pub const fn geometry(&self) -> &StrataGeometry {
        &self.geom
    }

    /// Expert quantization format (`Q3kIq4Nl` or `Nvfp4`).
    #[must_use]
    pub const fn expert_format(&self) -> StrataExpertFormat {
        self.experts.format
    }

    /// Latent dimension `ELL` (`1792` or `1280` for 48-layer `qwen4exp`).
    #[must_use]
    pub const fn latent_dim(&self) -> usize {
        self.experts.latent_dim
    }

    /// Number of routing projection groups per layer `G` (`8`).
    #[must_use]
    pub const fn num_groups(&self) -> usize {
        self.du_spec.num_groups
    }

    /// Solved memory and residency plan.
    #[must_use]
    pub const fn fit_plan(&self) -> &StrataFitPlan {
        &self.fit_plan
    }

    /// Loaded tokenizer and chat-template metadata.
    #[must_use]
    pub const fn tokenizer(&self) -> &StrataTokenizer {
        &self.tokenizer
    }

    /// Optional active Vulkan / WebGPU accelerator.
    #[must_use]
    pub const fn gpu(&self) -> Option<&StrataGpuAccel> {
        self.gpu.as_ref()
    }

    /// Cumulative GPU compute kernel dispatches executed by this model (`L191.C`).
    #[must_use]
    pub fn gpu_dispatch_count(&self) -> u64 {
        self.gpu
            .as_ref()
            .map_or(0, StrataGpuAccel::gpu_dispatch_count)
    }

    /// Wall-clock time spent opening and validating the pack (milliseconds).
    #[must_use]
    pub const fn load_elapsed_ms(&self) -> f64 {
        self.load_elapsed_ms
    }

    /// PLE row cache statistics `(hits, misses, physical_bytes_pread)`.
    #[must_use]
    pub fn ple_io_stats(&self) -> (u64, u64, u64) {
        let (hits, misses, bytes) = self
            .ple_reader
            .as_ref()
            .map_or((0, 0, 0), PleTableReader::stats);
        let pf_hits = self.ple_prefetcher().map_or(0, |pf| pf.stats().cache_hits);
        (hits.saturating_add(pf_hits), misses, bytes)
    }

    /// Returns `true` when `output.weight` (`lm_head`) is backed by a resident or clean-`mmap` slice (`L195.C`).
    #[must_use]
    pub fn has_resident_lm_head(&self) -> bool {
        matches!(
            self.backend.resident_lm_head_bytes(&self.layout),
            Ok(Some(_))
        )
    }

    /// Reclaim clean file-backed page cache (`latent_dense` mmap + skeleton/experts fadvise) and
    /// clear the PLE n-gram LRU cache under OS memory pressure (`L191.C`).
    #[must_use]
    pub fn trim_memory(&self) -> u64 {
        let weight_reclaimed = self.backend.trim_memory();
        let ple_reclaimed = self
            .ple_reader
            .as_ref()
            .map_or(0, PleTableReader::clear_cache);
        let prefetch_reclaimed = self.ple_prefetcher().map_or(0, |pf| pf.clear());
        weight_reclaimed
            .saturating_add(ple_reclaimed)
            .saturating_add(prefetch_reclaimed)
    }

    /// Allocate a fresh zero-initialized [`StrataSessionState`] with pre-allocated zero-alloc
    /// forward scratch buffers for this model.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] only on unexpected row-size calculation failure.
    pub fn new_session_state(&self) -> Result<StrataSessionState> {
        StrataSessionState::allocate(self)
    }

    /// Layer-major prompt prefill: advances sequence state across all `tokens` (`len >= 1`) while
    /// reading each layer's weights ONCE per chunk, then writes the final token's vocabulary
    /// logits into `logits_out` (`len == geom.n_vocab`, `L189.A`).
    ///
    /// # Errors
    /// Returns an error if `tokens` is empty, exceeds fitted `context_len`, or hits an I/O error.
    pub fn prefill_tokens(
        &self,
        state: &mut StrataSessionState,
        tokens: &[u32],
        logits_out: &mut [f32],
        profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        if let Some(adapter) = self.loop_adapter() {
            return super::loop_adapter::with_fallback_loop_state(
                self,
                &adapter,
                state,
                |st, ls| {
                    self.prefill_tokens_inner(
                        st,
                        Some((&adapter, ls)),
                        tokens,
                        Some(logits_out),
                        profile,
                    )
                },
            );
        }
        self.prefill_tokens_inner(state, None, tokens, Some(logits_out), profile)
    }

    pub(crate) fn prefill_tokens_inner(
        &self,
        state: &mut StrataSessionState,
        mut loop_ctx: Option<(
            &super::loop_adapter::StrataLoopAdapter,
            &mut super::loop_adapter::StrataLoopSessionState,
        )>,
        tokens: &[u32],
        mut logits_out: Option<&mut [f32]>,
        mut profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        self.require_embed_tensor("prefill_tokens")?;
        if logits_out.is_some() {
            self.require_lm_head_tensors("prefill_tokens")?;
        }
        self.require_loaded_layer_range(&(0..self.geom.n_layers), "prefill_tokens")?;
        if tokens.is_empty() {
            return Err(Error::InvalidShape(
                "prefill_tokens requires at least one token".to_owned(),
            ));
        }
        if let Some(logits) = logits_out.as_deref()
            && logits.len() != self.geom.n_vocab
        {
            return Err(Error::InvalidShape(format!(
                "logits_out len {} != vocab {}",
                logits.len(),
                self.geom.n_vocab
            )));
        }
        if state.pos + tokens.len() > self.fit_plan.context_len {
            return Err(Error::InvalidShape(format!(
                "prefill of {} tokens at pos {} exceeds fitted context_len {}",
                tokens.len(),
                state.pos,
                self.fit_plan.context_len
            )));
        }

        let batch_cap = match self.fit_plan.residency {
            ResolvedStrataResidency::ResidentFast => super::ops_batch::RESIDENT_BATCH_PREFILL_CAP,
            ResolvedStrataResidency::LowRamStream => super::ops_batch::LOWRAM_BATCH_PREFILL_CAP,
        };
        let chunk_cap = self
            .fit_plan
            .prefill_chunk
            .min(batch_cap)
            .clamp(1, MAX_LAYER_MAJOR_PREFILL_CHUNK);
        let h = self.geom.n_embd;
        let hcd = self.geom.hc_dim();
        let n_heads_ple = self.geom.ple.total_heads;

        let total_chunks = tokens.len().div_ceil(chunk_cap);
        for (chunk_idx, tok_chunk) in tokens.chunks(chunk_cap).enumerate() {
            let nt = tok_chunk.len();
            let base_pos = state.pos;
            state.ensure_batch_capacity(nt, &self.geom);

            let t_emb = profile.is_some().then(Instant::now);
            for (ti, &tok) in tok_chunk.iter().enumerate() {
                self.backend.embed_token(
                    &self.layout,
                    &self.geom,
                    tok,
                    &mut state.staging,
                    sub_mut(&mut state.mixed, 0, h),
                )?;
                let r_tok = sub_mut(&mut state.batch_residuals, ti * hcd, hcd);
                for c in 0..self.geom.hc_count {
                    sub_mut(r_tok, c * h, h).copy_from_slice(sub(&state.mixed, 0, h));
                }
            }
            if let (Some(p), Some(st)) = (profile.as_deref_mut(), t_emb) {
                p.embed_ns += super::num::elapsed_ns(st);
            }

            let all_row_ids = if !self.geom.ple.layers.is_empty() && self.ple_reader.is_some() {
                let mut ids = vec![0u32; nt * n_heads_ple];
                super::ple_prefetch::compute_batch_ngram_rows_advancing(
                    tok_chunk,
                    &mut state.ple,
                    &self.geom.ple,
                    &mut ids,
                )?;
                ids
            } else {
                Vec::new()
            };

            let gather_ns = if let Some((adapter, ref mut loop_state)) = loop_ctx {
                super::loop_adapter::run_looped_prefill_with_ple(
                    self,
                    adapter,
                    TokenBatchSpan {
                        base_pos,
                        count: nt,
                    },
                    &all_row_ids,
                    state,
                    loop_state,
                    profile.as_deref_mut(),
                )?
            } else {
                self.run_with_ple_readahead(
                    &all_row_ids,
                    state,
                    true,
                    nt * h,
                    |st, layer_range| {
                        for l in layer_range {
                            let Some(layer) = self.layout.layers.get(l) else {
                                continue;
                            };
                            let next_layer = self.layout.layers.get(l + 1);
                            self.backend
                                .with_layer_bytes(layer, next_layer, |layer_buf| {
                                    let force_all_gpu = self
                                        .gpu
                                        .as_ref()
                                        .is_some_and(|g| g.policy() == StrataGpuPolicy::ForceAll);
                                    if nt >= 2 && !force_all_gpu {
                                        let ell = self.experts.latent_dim;
                                        let n_exp = self.geom.n_expert;
                                        let Some(exp_spec) = self.experts.layers.get(l) else {
                                            return Ok(());
                                        };
                                        let moe_inp = MoeLayerInputs {
                                            moe_w: &layer.moe,
                                            layer_buf,
                                            exp_spec,
                                            du_spec: &self.du_spec,
                                            layer_labels: sub(&self.labels, l * n_exp, n_exp),
                                            layer_inv_scale: self
                                                .inv_colscales
                                                .as_deref()
                                                .map(|all| sub(all, l * ell, ell)),
                                            geom: &self.geom,
                                            backend: &self.backend,
                                            gpu: self.gpu.as_ref(),
                                        };
                                        super::ops_batch::run_layer_batch(
                                            LayerSlice {
                                                layout: layer,
                                                bytes: layer_buf,
                                            },
                                            TokenBatchSpan {
                                                base_pos,
                                                count: nt,
                                            },
                                            &self.rope,
                                            &moe_inp,
                                            st,
                                            profile.as_deref_mut(),
                                        )
                                    } else {
                                        for ti in 0..nt {
                                            self.run_single_layer_on_token(
                                                layer,
                                                layer_buf,
                                                base_pos + ti,
                                                Some(ti),
                                                st,
                                                profile.as_deref_mut(),
                                            )?;
                                        }
                                        Ok(())
                                    }
                                })?;
                        }
                        Ok(())
                    },
                )?
            };
            if let Some(p) = profile.as_deref_mut() {
                p.ple_gather_ns += gather_ns;
            }

            state.pos += nt;
            if let Some(p) = profile.as_deref_mut() {
                p.tokens += nt as u64;
            }

            if chunk_idx + 1 == total_chunks {
                let last_r = sub(&state.batch_residuals, (nt - 1) * hcd, hcd);
                sub_mut(&mut state.residual, 0, hcd).copy_from_slice(last_r);
                if let Some(logits) = logits_out.as_deref_mut() {
                    self.compute_lm_head(state, logits, profile.as_deref_mut())?;
                }
            }
        }
        Ok(())
    }

    /// Zero-allocation single-token autoregressive decode step at `state.pos`, writing `logits_out` (`L189.A`).
    ///
    /// # Errors
    /// Returns an error if `state.pos >= context_len`, `token_id >= vocab`, or I/O fails.
    pub fn decode_token(
        &self,
        state: &mut StrataSessionState,
        token_id: u32,
        logits_out: &mut [f32],
        profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        if let Some(adapter) = self.loop_adapter() {
            return super::loop_adapter::with_fallback_loop_state(
                self,
                &adapter,
                state,
                |st, ls| {
                    self.decode_token_inner(st, Some((&adapter, ls)), token_id, logits_out, profile)
                },
            );
        }
        self.decode_token_inner(state, None, token_id, logits_out, profile)
    }

    pub(crate) fn decode_token_inner(
        &self,
        state: &mut StrataSessionState,
        loop_ctx: Option<(
            &super::loop_adapter::StrataLoopAdapter,
            &mut super::loop_adapter::StrataLoopSessionState,
        )>,
        token_id: u32,
        logits_out: &mut [f32],
        mut profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        self.require_embed_tensor("decode_token")?;
        self.require_lm_head_tensors("decode_token")?;
        self.require_loaded_layer_range(&(0..self.geom.n_layers), "decode_token")?;
        if state.pos >= self.fit_plan.context_len {
            return Err(Error::InvalidShape(format!(
                "decode position {} reached fitted context_len {}",
                state.pos, self.fit_plan.context_len
            )));
        }
        if logits_out.len() != self.geom.n_vocab {
            return Err(Error::InvalidShape(format!(
                "logits_out len {} != vocab {}",
                logits_out.len(),
                self.geom.n_vocab
            )));
        }
        let pos = state.pos;
        if let Some((adapter, loop_state)) = loop_ctx {
            self.embed_and_gather_ple_single(state, token_id, profile.as_deref_mut())?;
            super::loop_adapter::run_looped_decode_layers(
                self,
                adapter,
                pos,
                state,
                loop_state,
                profile.as_deref_mut(),
            )?;
        } else {
            let row_ids =
                self.embed_and_plan_ple_single(state, token_id, profile.as_deref_mut())?;
            let gather_ns = self.run_with_ple_readahead(
                &row_ids,
                state,
                false,
                self.geom.n_embd,
                |st, layer_range| {
                    for l in layer_range {
                        let Some(layer) = self.layout.layers.get(l) else {
                            continue;
                        };
                        let next_layer = self.layout.layers.get(l + 1);
                        self.backend
                            .with_layer_bytes(layer, next_layer, |layer_buf| {
                                self.run_single_layer_on_token(
                                    layer,
                                    layer_buf,
                                    pos,
                                    None,
                                    st,
                                    profile.as_deref_mut(),
                                )
                            })?;
                    }
                    Ok(())
                },
            )?;
            if let Some(p) = profile.as_deref_mut() {
                p.ple_gather_ns += gather_ns;
            }
        }

        state.pos += 1;
        if let Some(p) = profile.as_deref_mut() {
            p.tokens += 1;
        }

        if let Some(first_layer) = self.layout.layers.first() {
            self.backend.prefetch_layer(first_layer);
        }
        self.compute_lm_head(state, logits_out, profile)
    }

    fn embed_and_plan_ple_single(
        &self,
        state: &mut StrataSessionState,
        token_id: u32,
        profile: Option<&mut StrataStageProfile>,
    ) -> Result<Vec<u32>> {
        let h = self.geom.n_embd;
        let t_emb = profile.is_some().then(Instant::now);
        self.backend.embed_token(
            &self.layout,
            &self.geom,
            token_id,
            &mut state.staging,
            sub_mut(&mut state.mixed, 0, h),
        )?;
        for c in 0..self.geom.hc_count {
            sub_mut(&mut state.residual, c * h, h).copy_from_slice(sub(&state.mixed, 0, h));
        }
        if let (Some(p), Some(st)) = (profile, t_emb) {
            p.embed_ns += super::num::elapsed_ns(st);
        }
        if self.geom.ple.layers.is_empty() || self.ple_reader.is_none() {
            return Ok(Vec::new());
        }
        let tok_i32 = i32::try_from(token_id)
            .map_err(|_e| Error::InvalidShape("token_id overflows i32".to_owned()))?;
        let nh = self.geom.ple.total_heads;
        compute_ngram_rows(
            tok_i32,
            &state.ple.prev_tokens,
            &self.geom.ple,
            sub_mut(&mut state.ple_row_ids, 0, nh),
        );
        state.ple.push_token(tok_i32);
        Ok(sub(&state.ple_row_ids, 0, nh).to_vec())
    }

    pub(super) fn embed_and_gather_ple_single(
        &self,
        state: &mut StrataSessionState,
        token_id: u32,
        mut profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        let h = self.geom.n_embd;
        let row_ids = self.embed_and_plan_ple_single(state, token_id, profile.as_deref_mut())?;
        if !row_ids.is_empty()
            && let Some(ref ple_reader) = self.ple_reader
        {
            let t_pg = profile.is_some().then(Instant::now);
            if let Some(prefetcher) = self.ple_prefetcher() {
                prefetcher.gather_rows_into(
                    ple_reader,
                    &row_ids,
                    sub_mut(&mut state.ple_emb, 0, h),
                )?;
            } else {
                ple_reader.gather_into(
                    &row_ids,
                    &mut state.ple_raw_row,
                    sub_mut(&mut state.ple_emb, 0, h),
                )?;
            }
            if let (Some(p), Some(st)) = (profile, t_pg) {
                p.ple_gather_ns += super::num::elapsed_ns(st);
            }
        }
        Ok(())
    }

    pub(super) fn prepare_lm_head_mixed(
        &self,
        state: &mut StrataSessionState,
        profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        let h = self.geom.n_embd;
        let t_hc = profile.is_some().then(Instant::now);
        let out_hc_buf = self.backend.output_hc_slice(&self.layout)?;
        hc_read(
            &state.residual,
            &self.layout.output_hc,
            out_hc_buf,
            &self.geom,
            &mut HcScratch {
                xn: &mut state.hc_xn,
                lo: &mut state.hc_lo,
                up: &mut state.hc_up,
            },
            sub_mut(&mut state.mixed, 0, h),
            None,
        );
        if let (Some(p), Some(st)) = (profile, t_hc) {
            p.hc_ns += super::num::elapsed_ns(st);
        }
        Ok(())
    }

    pub(super) fn lm_head_cpu_fallback(
        &self,
        state: &mut StrataSessionState,
        logits_out: &mut [f32],
    ) -> Result<()> {
        let h = self.geom.n_embd;
        quantize_row_q8_1(
            sub(&state.mixed, 0, h),
            sub_mut(&mut state.x_q8_1, 0, h.div_euclid(Q8_BLOCK_ELEMS)),
        );
        self.backend.lm_head_cpu(
            &self.layout,
            sub(&state.mixed, 0, h),
            sub(&state.x_q8_1, 0, h.div_euclid(Q8_BLOCK_ELEMS)),
            &mut state.staging,
            logits_out,
        )
    }

    pub(super) fn compute_lm_head(
        &self,
        state: &mut StrataSessionState,
        logits_out: &mut [f32],
        mut profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        let h = self.geom.n_embd;
        self.prepare_lm_head_mixed(state, profile.as_deref_mut())?;
        let t_lm = profile.is_some().then(Instant::now);
        let ran_on_gpu = if let Some(gpu) = &self.gpu {
            gpu.try_lm_head_gpu(sub(&state.mixed, 0, h), logits_out)?
        } else {
            false
        };
        if !ran_on_gpu {
            self.lm_head_cpu_fallback(state, logits_out)?;
        }
        if let (Some(p), Some(st)) = (profile, t_lm) {
            p.lm_head_ns += super::num::elapsed_ns(st);
        }
        Ok(())
    }

    pub(super) fn run_layer_pre_moe(
        &self,
        layer: &super::layout::LayerLayout,
        layer_buf: LayerBytes<'_>,
        pos: usize,
        batch_slot: Option<usize>,
        state: &mut StrataSessionState,
        mut profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        let h = self.geom.n_embd;
        let hcd = self.geom.hc_dim();
        let l = layer.index;

        let res_slice: &mut [f32] = match batch_slot {
            Some(ti) => sub_mut(&mut state.batch_residuals, ti * hcd, hcd),
            None => sub_mut(&mut state.residual, 0, hcd),
        };

        if let Some(ref ple_w) = layer.ple {
            let t_pb = profile.is_some().then(Instant::now);
            let emb_ref: &[f32] = match batch_slot {
                Some(ti) => sub(&state.batch_ple_embs, ti * h, h),
                None => sub(&state.ple_emb, 0, h),
            };
            ple_block_step(
                res_slice,
                &mut state.ple,
                ple_w,
                layer_buf,
                &self.geom,
                &mut PleScratch {
                    emb: emb_ref,
                    emb_q8_1: sub_mut(&mut state.x_q8_1, 0, h.div_euclid(Q8_BLOCK_ELEMS)),
                    key: &mut state.hc_xn,
                    query: &mut state.hc_up,
                    value: sub_mut(&mut state.mixed, 0, h),
                    gated: &mut state.ple_gated,
                    normalized: &mut state.ple_norm,
                },
            )?;
            if let (Some(p), Some(st)) = (profile.as_deref_mut(), t_pb) {
                p.ple_block_ns += super::num::elapsed_ns(st);
            }
        }

        let t_hc1 = profile.is_some().then(Instant::now);
        hc_read(
            res_slice,
            &layer.hc_attn,
            layer_buf,
            &self.geom,
            &mut HcScratch {
                xn: &mut state.hc_xn,
                lo: &mut state.hc_lo,
                up: &mut state.hc_up,
            },
            sub_mut(&mut state.mixed, 0, h),
            Some(&mut state.inject),
        );
        if let (Some(p), Some(st)) = (profile.as_deref_mut(), t_hc1) {
            p.hc_ns += super::num::elapsed_ns(st);
        }

        match (&layer.mixer, layer.gdn_ordinal, layer.qsa_ordinal) {
            (LayerMixerLayout::Gdn(gdn_w), Some(g_ord), _) => {
                let t_g = profile.is_some().then(Instant::now);
                let mut gdn_sc = GdnScratch {
                    x_q8_1: sub_mut(&mut state.x_q8_1, 0, h.div_euclid(Q8_BLOCK_ELEMS)),
                    qkv: &mut state.gdn_qkv,
                    z: &mut state.gdn_z,
                    alpha: &mut state.gdn_alpha,
                    beta: &mut state.gdn_beta,
                    y: &mut state.gdn_y,
                    y_q8_1: sub_mut(
                        &mut state.mid_wide_q8_1,
                        0,
                        self.geom.ssm_value_dim.div_euclid(Q8_BLOCK_ELEMS),
                    ),
                };
                gdn_layer_step_with_arena(
                    sub(&state.mixed, 0, h),
                    GdnStepCtx {
                        gdn: gdn_w,
                        layer_buf,
                        geom: &self.geom,
                    },
                    match state.gdn_layers.get_mut(g_ord) {
                        Some(s) => s,
                        None => return Ok(()),
                    },
                    (&mut gdn_sc, Some(state.moe_exp_mid.as_mut_slice())),
                    sub_mut(&mut state.block_out, 0, h),
                )?;
                if let (Some(p), Some(st)) = (profile.as_deref_mut(), t_g) {
                    p.gdn_ns += super::num::elapsed_ns(st);
                }
            }
            (LayerMixerLayout::Qsa(qsa_w), _, Some(q_ord)) => {
                let t_q = profile.is_some().then(Instant::now);
                let q_dim = self.geom.n_head * self.geom.head_dim;
                qsa_layer_step(
                    sub(&state.mixed, 0, h),
                    pos,
                    QsaLayerCtx {
                        qsa: qsa_w,
                        layer_buf,
                        geom: &self.geom,
                        rope: &self.rope,
                    },
                    match state.qsa_layers.get_mut(q_ord) {
                        Some(s) => s,
                        None => return Ok(()),
                    },
                    &mut QsaScratch {
                        x_q8_1: sub_mut(&mut state.x_q8_1, 0, h.div_euclid(Q8_BLOCK_ELEMS)),
                        q_full: &mut state.qsa_q_full,
                        qcur: &mut state.qsa_qcur,
                        kcur: &mut state.qsa_kcur,
                        vcur: &mut state.qsa_vcur,
                        idx_raw: &mut state.qsa_idx_raw,
                        q_idx: &mut state.qsa_q_idx,
                        cos: &mut state.rope_cos,
                        sin: &mut state.rope_sin,
                        scored_cells: &mut state.qsa_scored,
                        selected_ids: &mut state.qsa_selected,
                        attn_out: &mut state.qsa_attn_out,
                        attn_q8_1: sub_mut(
                            &mut state.mid_wide_q8_1,
                            0,
                            q_dim.div_euclid(Q8_BLOCK_ELEMS),
                        ),
                    },
                    sub_mut(&mut state.block_out, 0, h),
                )?;
                if let (Some(p), Some(st)) = (profile.as_deref_mut(), t_q) {
                    p.qsa_ns += super::num::elapsed_ns(st);
                }
            }
            _ => {
                return Err(Error::Config(format!(
                    "internal layout mismatch on layer {l}"
                )));
            }
        }

        let t_hc2 = profile.is_some().then(Instant::now);
        hc_write(
            res_slice,
            sub(&state.block_out, 0, h),
            &state.inject,
            &self.geom,
        );

        hc_read(
            res_slice,
            &layer.hc_ffn,
            layer_buf,
            &self.geom,
            &mut HcScratch {
                xn: &mut state.hc_xn,
                lo: &mut state.hc_lo,
                up: &mut state.hc_up,
            },
            sub_mut(&mut state.mixed, 0, h),
            Some(&mut state.inject),
        );
        if let (Some(p), Some(st)) = (profile, t_hc2) {
            p.hc_ns += super::num::elapsed_ns(st);
        }
        Ok(())
    }

    pub(super) fn run_layer_post_moe(
        &self,
        batch_slot: Option<usize>,
        state: &mut StrataSessionState,
        profile: Option<&mut StrataStageProfile>,
    ) {
        let h = self.geom.n_embd;
        let hcd = self.geom.hc_dim();
        let t_hc3 = profile.is_some().then(Instant::now);
        let res_after: &mut [f32] = match batch_slot {
            Some(ti) => sub_mut(&mut state.batch_residuals, ti * hcd, hcd),
            None => sub_mut(&mut state.residual, 0, hcd),
        };
        hc_write(
            res_after,
            sub(&state.block_out, 0, h),
            &state.inject,
            &self.geom,
        );
        if let (Some(p), Some(st)) = (profile, t_hc3) {
            p.hc_ns += super::num::elapsed_ns(st);
        }
    }

    pub(crate) fn run_single_layer_on_token(
        &self,
        layer: &super::layout::LayerLayout,
        layer_buf: LayerBytes<'_>,
        pos: usize,
        batch_slot: Option<usize>,
        state: &mut StrataSessionState,
        mut profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        self.run_layer_pre_moe(
            layer,
            layer_buf,
            pos,
            batch_slot,
            state,
            profile.as_deref_mut(),
        )?;
        self.run_single_moe_subblock(layer, layer_buf, state, profile.as_deref_mut())?;
        self.run_layer_post_moe(batch_slot, state, profile);
        Ok(())
    }

    fn run_single_moe_subblock(
        &self,
        layer: &super::layout::LayerLayout,
        layer_buf: LayerBytes<'_>,
        state: &mut StrataSessionState,
        profile: Option<&mut StrataStageProfile>,
    ) -> Result<()> {
        let l = layer.index;
        let h = self.geom.n_embd;
        let ell = self.experts.latent_dim;
        let n_exp = self.geom.n_expert;
        let Some(exp_spec) = self.experts.layers.get(l) else {
            return Ok(());
        };
        let layer_labels = sub(&self.labels, l * n_exp, n_exp);
        let layer_inv = self
            .inv_colscales
            .as_deref()
            .map(|all| sub(all, l * ell, ell));
        let mut moe_sub = MoeSubTimings::default();
        let want_sub = profile.is_some();
        moe_layer_step(
            sub(&state.mixed, 0, h),
            &MoeLayerInputs {
                moe_w: &layer.moe,
                layer_buf,
                exp_spec,
                du_spec: &self.du_spec,
                layer_labels,
                layer_inv_scale: layer_inv,
                geom: &self.geom,
                backend: &self.backend,
                gpu: self.gpu.as_ref(),
            },
            &mut state.staging,
            &mut MoeScratch {
                x_q8_1: sub_mut(&mut state.x_q8_1, 0, h.div_euclid(Q8_BLOCK_ELEMS)),
                router_logits: &mut state.moe_logits,
                router_probs: &mut state.moe_probs,
                router_taken: &mut state.moe_taken,
                top_ids: &mut state.moe_top_ids,
                top_weights: &mut state.moe_top_weights,
                xl_groups: &mut state.moe_xl_groups,
                xl_q8_k: &mut state.moe_xl_q8k,
                xl_q8_1: &mut state.moe_xl_q81,
                exp_mid: &mut state.moe_exp_mid,
                exp_mid_q8_1: &mut state.moe_exp_mid_q81,
                exp_yl: &mut state.moe_exp_yl,
                u_tmp: &mut state.moe_u_tmp,
                sh_gate: &mut state.moe_sh_gate,
                sh_up: &mut state.moe_sh_up,
                sh_mid_q8_1: &mut state.moe_sh_q81,
            },
            sub_mut(&mut state.block_out, 0, h),
            want_sub.then_some(&mut moe_sub),
        )?;
        if let Some(p) = profile {
            p.router_ns += moe_sub.router_ns;
            p.latent_d_ns += moe_sub.latent_d_ns;
            p.latent_a_ns += moe_sub.latent_a_ns;
            p.latent_u_ns += moe_sub.latent_u_ns;
            p.shared_exp_ns += moe_sub.shared_ns;
        }
        Ok(())
    }
}

pub(super) use shard::open_optional_gpu;
