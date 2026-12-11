//! Platform-agnostic [`ByteSource`]-backed `StrataModel` constructor (`wasm32` OPFS + native, `L191.C`).

use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

use flm_common::{
    Error, Result,
    memory_budget::{FitStatus, StrataDuChoice, StrataFitPlan},
};
use flm_safetensors::ByteSource;

use super::{
    super::{
        config::{
            StrataExpertsManifest, StrataGeometry, StrataModelJson, StrataPackByteTotals,
            build_pack_sizing, parse_colscale_inverses_from_map, parse_expert_labels,
            parse_native_experts_txt, parse_pack_index_txt, parse_skeleton_geometry,
        },
        gguf_header::parse_gguf_v3_header_from_byte_source,
        gpu_accel::moe_gpu::{
            AsyncMoeLayerSpec, AsyncMoeRuntime, finish_moe_layer_async, prepare_moe_for_async,
        },
        layout::resolve_trunk_layout,
        num::{sub, sub_mut},
        ops_moe::MoeScratch,
        ops_qsa::StrataRopeFreqs,
        ple::PleTableReader,
        storage::{LatentDenseSpec, LowRamPinOptions, StrataWeightBackend},
        tokenizer::StrataTokenizer,
    },
    StrataModel, StrataModelOpenOptions, StrataSessionState, open_optional_gpu,
};

/// Quantization layout of a `latent_dense` [`ByteSource`] archive (`L191.C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StrataLatentDenseFormat {
    /// `latent_dense_q4.bin` (`Q4_0`, 18 B per 32 elements).
    Q4_0,
    /// `latent_dense_q8.bin` (`Q8_0`, 34 B per 32 elements).
    Q8_0,
}

impl StrataLatentDenseFormat {
    /// Returns `true` for `Q4_0` (`18 B/block`).
    #[inline]
    #[must_use]
    pub const fn is_q4(self) -> bool {
        matches!(self, Self::Q4_0)
    }
}

/// Platform-agnostic 64-bit [`ByteSource`] handles and metadata buffers for [`StrataModel`] (`L191.C`).
#[derive(Debug, Clone)]
pub struct StrataByteSources {
    /// Logical pack identifier (e.g. directory or HF repository slug) for diagnostics.
    pub pack_name: String,
    /// 64-bit random-access `ByteSource` for `model-skeleton.gguf`.
    pub skeleton_gguf: Arc<dyn ByteSource>,
    /// 64-bit random-access `ByteSource` for `experts.bin`.
    pub experts_bin: Arc<dyn ByteSource>,
    /// Primary 64-bit random-access `ByteSource` for `latent_dense_q{4,8}.bin`.
    pub latent_dense: Arc<dyn ByteSource>,
    /// Quantization format (`Q4_0` or `Q8_0`) of `latent_dense`.
    pub latent_dense_format: StrataLatentDenseFormat,
    /// Optional alternate `latent_dense` source when both `Q8_0` and `Q4_0` are available.
    pub alt_latent_dense: Option<(Arc<dyn ByteSource>, StrataLatentDenseFormat)>,
    /// Optional 64-bit random-access `ByteSource` for `ple-fp8.gguf` (required when skeleton has PLE layers).
    pub ple_gguf: Option<Arc<dyn ByteSource>>,
    /// Optional raw `model.json` bytes.
    pub model_json: Option<Vec<u8>>,
    /// Optional raw `index.txt` bytes (`# strata pack index v3`).
    pub index_txt: Option<Vec<u8>>,
    /// Raw `native_experts.txt` bytes (`# strata native experts v6`).
    pub native_experts_txt: Vec<u8>,
    /// Raw `labels.bin` bytes (`n_layers * n_expert` little-endian `i32` group indices).
    pub labels_bin: Vec<u8>,
    /// Per-layer `Q3_K` shared column scales (`scales/l{layer}.f32` raw bytes), keyed by layer index.
    pub scales_f32: BTreeMap<usize, Vec<u8>>,
    /// Tokenizer files (`tokenizer.json`, `vocab.json`, `merges.txt`, `token_type.json`, `chat_template.jinja`).
    pub tokenizer_files: BTreeMap<String, Vec<u8>>,
}

type DuPair = (Option<Arc<dyn ByteSource>>, Option<Arc<dyn ByteSource>>);

fn validate_metadata_and_experts(
    sources: &StrataByteSources,
    geom: &StrataGeometry,
) -> Result<(StrataModelJson, StrataExpertsManifest, Option<Vec<f32>>)> {
    let model_json = match sources.model_json.as_deref() {
        Some(bytes) => {
            let parsed: StrataModelJson = serde_json::from_slice(bytes)
                .map_err(|e| Error::Config(format!("invalid model.json: {e}")))?;
            if let Some(fv) = parsed.format_version {
                return Err(Error::Config(format!(
                    "model.json declares native format_version={fv}, not a strata pack"
                )));
            }
            parsed
        }
        None => StrataModelJson::default(),
    };

    if let Some(idx_bytes) = sources.index_txt.as_deref() {
        let idx_text = std::str::from_utf8(idx_bytes)
            .map_err(|e| Error::Config(format!("invalid UTF-8 in index.txt: {e}")))?;
        let summary = parse_pack_index_txt(idx_text)?;
        debug_assert!(summary.tensor_count > 0);
    }

    let native_text = std::str::from_utf8(&sources.native_experts_txt)
        .map_err(|e| Error::Config(format!("invalid UTF-8 in native_experts.txt: {e}")))?;
    let experts = parse_native_experts_txt(native_text, geom)?;
    if let Some(declared_ell) = model_json.latent_dim
        && declared_ell != experts.latent_dim
    {
        return Err(Error::Config(format!(
            "model.json latent_dim ({declared_ell}) != native_experts.txt expert_embd ({})",
            experts.latent_dim
        )));
    }
    let inv_colscales = parse_colscale_inverses_from_map(&sources.scales_f32, &experts)?;
    Ok((model_json, experts, inv_colscales))
}

fn split_du_sources(
    primary: Arc<dyn ByteSource>,
    primary_fmt: StrataLatentDenseFormat,
    alt: Option<(Arc<dyn ByteSource>, StrataLatentDenseFormat)>,
    du_choice: StrataDuChoice,
) -> Result<(DuPair, u64, u64)> {
    let mut q8_src: Option<Arc<dyn ByteSource>> = None;
    let mut q4_src: Option<Arc<dyn ByteSource>> = None;
    match primary_fmt {
        StrataLatentDenseFormat::Q4_0 => q4_src = Some(primary),
        StrataLatentDenseFormat::Q8_0 => q8_src = Some(primary),
    }
    if let Some((alt_src, alt_fmt)) = alt {
        match alt_fmt {
            StrataLatentDenseFormat::Q4_0 => q4_src = Some(alt_src),
            StrataLatentDenseFormat::Q8_0 => q8_src = Some(alt_src),
        }
    }
    let q8_bytes = q8_src.as_deref().map_or(0, ByteSource::len_u64);
    let q4_bytes = q4_src.as_deref().map_or(0, ByteSource::len_u64);
    if q8_bytes == 0 && q4_bytes == 0 {
        return Err(Error::Config(
            "StrataByteSources contains empty latent_dense source".to_owned(),
        ));
    }
    if du_choice == StrataDuChoice::Q8 && q8_bytes == 0 {
        return Err(Error::Config(
            "requested du=q8 but StrataByteSources has no Q8_0 latent_dense".to_owned(),
        ));
    }
    if du_choice == StrataDuChoice::Q4 && q4_bytes == 0 {
        return Err(Error::Config(
            "requested du=q4 but StrataByteSources has no Q4_0 latent_dense".to_owned(),
        ));
    }
    Ok(((q8_src, q4_src), q8_bytes, q4_bytes))
}

impl StrataModel {
    /// Load and validate a [`StrataModel`] over platform-agnostic [`ByteSource`] handles (`L191.C`).
    ///
    /// Never materializes multi-GB `skeleton_gguf`, `experts_bin`, `latent_dense`, or `ple_gguf`
    /// archives into heap `Vec<u8>`s.
    ///
    /// # Errors
    /// Fails loudly with [`Error::Config`], [`Error::InvalidShape`], [`Error::InvalidDType`], or
    /// [`Error::Tensor`] on any malformed header, shape mismatch, truncated source, or budget shortfall.
    pub fn from_byte_sources(
        sources: StrataByteSources,
        opts: StrataModelOpenOptions,
    ) -> Result<Self> {
        let t0 = flm_common::Instant::now();
        let skel_bytes = sources.skeleton_gguf.len_u64();
        let skel_hdr = parse_gguf_v3_header_from_byte_source(
            sources.skeleton_gguf.as_ref(),
            "model-skeleton.gguf",
        )?;
        let geom = parse_skeleton_geometry(&skel_hdr)?;
        let layout = resolve_trunk_layout(&skel_hdr, &geom)?;
        let (model_json, experts, inv_colscales) = validate_metadata_and_experts(&sources, &geom)?;

        let ((q8_src, q4_src), q8_bytes, q4_bytes) = split_du_sources(
            sources.latent_dense,
            sources.latent_dense_format,
            sources.alt_latent_dense,
            opts.du_choice,
        )?;
        let probe_spec = if q8_bytes > 0 {
            LatentDenseSpec::from_byte_len(
                q8_bytes,
                geom.n_layers,
                geom.n_embd,
                experts.latent_dim,
                false,
                "latent_dense_q8.bin",
            )?
        } else {
            LatentDenseSpec::from_byte_len(
                q4_bytes,
                geom.n_layers,
                geom.n_embd,
                experts.latent_dim,
                true,
                "latent_dense_q4.bin",
            )?
        };
        let labels = parse_expert_labels(
            &sources.labels_bin,
            geom.n_layers,
            geom.n_expert,
            probe_spec.num_groups,
        )?;

        if !geom.ple.layers.is_empty() && sources.ple_gguf.is_none() {
            return Err(Error::Config(
                "skeleton declares PLE layers but ple_gguf ByteSource is missing".to_owned(),
            ));
        }
        let ple_bytes = sources.ple_gguf.as_deref().map_or(0, ByteSource::len_u64);
        let sizing = build_pack_sizing(
            &geom,
            &experts,
            probe_spec.num_groups,
            StrataPackByteTotals {
                skeleton_bytes: skel_bytes,
                max_layer_skeleton_bytes: layout.max_packed_layer_bytes as u64,
                lm_head_bytes: layout.output_weight.byte_len as u64,
                latent_dense_q8_bytes: q8_bytes,
                latent_dense_q4_bytes: q4_bytes,
                ple_table_bytes: ple_bytes,
            },
        );
        let fit_plan = StrataFitPlan::solve_with_env_gpu_budget_override(
            &opts.device_profile,
            &sizing,
            opts.requested_context_len,
            opts.residency_mode,
            opts.du_choice,
            opts.explicit_memory_budget_bytes,
        )
        .map_err(Error::Config)?;
        if let FitStatus::DoesNotFit {
            shortfall_bytes,
            required_bytes,
            available_bytes,
        } = fit_plan.status
        {
            return Err(Error::Config(format!(
                "strata pack does not fit in memory budget: requires {required_bytes} B, budget {available_bytes} B (shortfall {shortfall_bytes} B)"
            )));
        }

        let (selected_du, is_q4, du_label) = if fit_plan.use_q4_latent_dense {
            let src = q4_src.ok_or_else(|| {
                Error::Config(
                    "StrataFitPlan selected Q4_0 latent_dense but source is absent".to_owned(),
                )
            })?;
            (src, true, "latent_dense_q4.bin")
        } else {
            let src = q8_src.ok_or_else(|| {
                Error::Config(
                    "StrataFitPlan selected Q8_0 latent_dense but source is absent".to_owned(),
                )
            })?;
            (src, false, "latent_dense_q8.bin")
        };
        let du_spec = LatentDenseSpec::from_byte_len(
            selected_du.len_u64(),
            geom.n_layers,
            geom.n_embd,
            experts.latent_dim,
            is_q4,
            du_label,
        )?;
        if du_spec.num_groups != probe_spec.num_groups {
            return Err(Error::InvalidShape(format!(
                "latent_dense group count mismatch ({} vs {})",
                probe_spec.num_groups, du_spec.num_groups
            )));
        }

        let backend = StrataWeightBackend::from_byte_sources(
            fit_plan.residency,
            LowRamPinOptions {
                pin_du_mmap: fit_plan.pin_latent_dense_mmap,
                keep_lm_head_resident: fit_plan.keep_lm_head_resident,
            },
            sources.skeleton_gguf,
            selected_du,
            sources.experts_bin,
            &layout,
            experts.total_bytes,
        )?;
        let ple_reader = match sources.ple_gguf {
            Some(ple_src) => Some(PleTableReader::from_byte_source(
                ple_src,
                &geom.ple,
                fit_plan.ple_cache_bytes,
            )?),
            None => None,
        };
        let tokenizer = StrataTokenizer::load_from_bytes_map(
            &sources.tokenizer_files,
            geom.eos_token_id,
            geom.pad_token_id,
            geom.n_vocab,
        )?;
        let rope = StrataRopeFreqs::new(geom.n_rot, geom.rope_freq_base);
        let gpu = open_optional_gpu(
            opts.gpu_device,
            opts.gpu_policy,
            fit_plan.gpu_hot_weight_budget_bytes,
            &backend,
            &layout,
            &du_spec,
        )?;
        let load_elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;

        Ok(Self {
            pack_dir: PathBuf::from(sources.pack_name),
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
            load_elapsed_ms,
        })
    }

    /// Asynchronous intermediate prompt prefill executing WebGPU / GPU hot-matrix layers without
    /// projecting the `LM` head (`output.weight`) or reading back vocabulary logits (`wasm32`, `L191.C`).
    ///
    /// # Errors
    /// Returns an error on empty `tokens`, context overflow, storage read failure, or GPU failure.
    pub async fn prefill_tokens_intermediate_async(
        &self,
        state: &mut StrataSessionState,
        tokens: &[u32],
    ) -> Result<()> {
        if tokens.is_empty() {
            return Err(Error::InvalidShape(
                "prefill_tokens_intermediate_async requires at least one token".to_owned(),
            ));
        }
        if state.pos + tokens.len() > self.fit_plan.context_len {
            return Err(Error::InvalidShape(format!(
                "prefill of {} tokens at pos {} exceeds fitted context_len {}",
                tokens.len(),
                state.pos,
                self.fit_plan.context_len
            )));
        }
        for &tok in tokens {
            self.advance_single_token_layers_async(state, tok).await?;
        }
        Ok(())
    }

    /// Asynchronous prompt prefill executing WebGPU / GPU hot-matrix kernels without blocking (`wasm32`, `L191.C`).
    ///
    /// # Errors
    /// Returns an error on empty `tokens`, context overflow, storage read failure, or GPU failure.
    pub async fn prefill_tokens_async(
        &self,
        state: &mut StrataSessionState,
        tokens: &[u32],
        logits_out: &mut [f32],
    ) -> Result<()> {
        if tokens.is_empty() {
            return Err(Error::InvalidShape(
                "prefill_tokens_async requires at least one token".to_owned(),
            ));
        }
        if logits_out.len() != self.geom.n_vocab {
            return Err(Error::InvalidShape(format!(
                "logits_out len {} != vocab {}",
                logits_out.len(),
                self.geom.n_vocab
            )));
        }
        self.prefill_tokens_intermediate_async(state, tokens)
            .await?;
        self.compute_lm_head_async(state, logits_out).await
    }

    /// Asynchronous single-token decode step executing WebGPU / GPU hot-matrix kernels (`wasm32`, `L191.C`).
    ///
    /// # Errors
    /// Returns an error if `state.pos >= context_len`, `token_id >= vocab`, or I/O / GPU fails.
    pub async fn decode_token_async(
        &self,
        state: &mut StrataSessionState,
        token_id: u32,
        logits_out: &mut [f32],
    ) -> Result<()> {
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
        self.advance_single_token_layers_async(state, token_id)
            .await?;
        self.compute_lm_head_async(state, logits_out).await
    }

    async fn advance_single_token_layers_async(
        &self,
        state: &mut StrataSessionState,
        token_id: u32,
    ) -> Result<()> {
        let pos = state.pos;
        let h = self.geom.n_embd;
        let ell = self.experts.latent_dim;
        let n_exp = self.geom.n_expert;
        let x_bpr = h.div_euclid(flm_simd::Q8_BLOCK_ELEMS);

        self.embed_and_gather_ple_single(state, token_id, None)?;

        for l in 0..self.geom.n_layers {
            let (Some(layer), Some(exp_spec)) =
                (self.layout.layers.get(l), self.experts.layers.get(l))
            else {
                continue;
            };
            let next_layer = self.layout.layers.get(l + 1);
            let prep = self
                .backend
                .with_layer_bytes(layer, next_layer, |layer_buf| {
                    self.run_layer_pre_moe(layer, layer_buf, pos, None, state, None)?;
                    prepare_moe_for_async(
                        sub(&state.mixed, 0, h),
                        l,
                        &layer.moe,
                        layer_buf,
                        &self.geom,
                        self.gpu.as_ref(),
                        &mut MoeScratch {
                            x_q8_1: sub_mut(&mut state.x_q8_1, 0, x_bpr),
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
                    )
                })?;

            let layer_labels = sub(&self.labels, l * n_exp, n_exp);
            let layer_inv = self
                .inv_colscales
                .as_deref()
                .map(|all| sub(all, l * ell, ell));
            finish_moe_layer_async(
                sub(&state.mixed, 0, h),
                prep,
                AsyncMoeLayerSpec {
                    exp_spec,
                    du_spec: &self.du_spec,
                    layer_labels,
                    layer_inv_scale: layer_inv,
                },
                AsyncMoeRuntime {
                    geom: &self.geom,
                    backend: &self.backend,
                    gpu: self.gpu.as_ref(),
                },
                &mut state.staging,
                &mut MoeScratch {
                    x_q8_1: sub_mut(&mut state.x_q8_1, 0, x_bpr),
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
            )
            .await?;
            self.run_layer_post_moe(None, state, None);
        }

        state.pos += 1;
        if let Some(first_layer) = self.layout.layers.first() {
            self.backend.prefetch_layer(first_layer);
        }
        Ok(())
    }

    async fn compute_lm_head_async(
        &self,
        state: &mut StrataSessionState,
        logits_out: &mut [f32],
    ) -> Result<()> {
        let h = self.geom.n_embd;
        self.prepare_lm_head_mixed(state, None)?;
        let ran_on_gpu = match &self.gpu {
            Some(gpu) => {
                gpu.try_lm_head_gpu_async(sub(&state.mixed, 0, h), logits_out)
                    .await?
            }
            None => false,
        };
        if !ran_on_gpu {
            self.lm_head_cpu_fallback(state, logits_out)?;
        }
        Ok(())
    }
}
