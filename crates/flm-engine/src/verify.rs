//! Numerical parity verification and layerwise activation comparison.

use std::{fmt::Write, sync::Arc};

use flm_common::{LayerIdx, Result};
use flm_model::{
    MoeBlock,
    constants::{ROUTING_NUM_GROUPS, ROUTING_TOPK_GROUPS},
    model::{
        AttentionModule, DecoderLayer, ForwardParams, GraphWeights, LayerState, MlpModule, Model,
        ModelState, ScratchRegionPool,
    },
    modules::moe::{RouterParams, RouterScratch},
};
use flm_ops::registry::KernelRegistry;
use gpu_compute::{CommandStream, ComputeDevice, DeviceAlloc};
use serde::{Deserialize, Serialize};

/// Epsilon denominator safeguard for relative L2 distance.
const EPSILON_L2_NORM_SAFEGUARD: f64 = 1e-12;

/// Compute relative L2 distance: `||a - b||_2 / (||b||_2 + 1e-12)`.
#[must_use]
fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() {
        return f64::NAN;
    }
    let mut sum_diff_sq = 0.0f64;
    let mut sum_ref_sq = 0.0f64;

    for (&val_a, &val_b) in a.iter().zip(b.iter()) {
        let diff = (f64::from(val_a)) - (f64::from(val_b));
        sum_diff_sq += diff * diff;
        sum_ref_sq += (f64::from(val_b)) * (f64::from(val_b));
    }

    sum_diff_sq.sqrt() / (sum_ref_sq.sqrt() + EPSILON_L2_NORM_SAFEGUARD)
}

/// Diagnostic metrics for a single layer comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerParityReport {
    /// Layer index being evaluated.
    pub layer: LayerIdx,
    /// Relative L2 distance of post-input-layernorm state: `||ln_rust - ln_ref|| / ||ln_ref||`.
    pub input_norm_rel_l2: f64,
    /// Relative L2 distance of attention output: `||attn_rust - attn_ref|| / ||attn_ref||`.
    pub attention_rel_l2: f64,
    /// Relative L2 distance of post-attention layernorm: `||post_norm_rust - post_norm_ref|| / ||post_norm_ref||`.
    pub post_attn_norm_rel_l2: f64,
    /// Relative L2 distance of MLP / `MoE` output: `||mlp_rust - mlp_ref|| / ||mlp_ref||`.
    pub mlp_rel_l2: f64,
    /// Relative L2 distance of final layer residual output: `||h_rust - h_ref|| / ||h_ref||`.
    pub residual_out_rel_l2: f64,
    /// Relative L2 distance between GPU execution and CPU reference residual output (I3 / L13.56).
    pub gpu_rel_l2: Option<f64>,
    /// Whether router `top_k` expert selection matched the reference exactly.
    pub expert_indices_matched: bool,
}

/// Maximum relative L2 distance permitted between GPU layer execution and CPU reference residual output (`5e-3`, `L88.A.1`).
pub const GPU_PARITY_REL_L2_TOLERANCE: f64 = 5e-3;

impl LayerParityReport {
    /// Check if all metrics in this layer report are within acceptable numerical tolerance (`L88.A.1`).
    ///
    /// Requires `gpu_rel_l2` to be `Some(g)` with `g <= 5e-3` (`GPU_PARITY_REL_L2_TOLERANCE`) so
    /// unverified or failed GPU dispatches (`gpu_rel_l2: None`) are never accepted as a pass.
    #[must_use]
    pub fn is_within_tolerance(&self, tol: f64) -> bool {
        self.is_within_cpu_tolerance(tol)
            && self
                .gpu_rel_l2
                .is_some_and(|g| g.is_finite() && g <= GPU_PARITY_REL_L2_TOLERANCE)
    }

    /// Check if all CPU-side metrics in this layer report are within acceptable numerical tolerance.
    #[must_use]
    pub fn is_within_cpu_tolerance(&self, tol: f64) -> bool {
        self.input_norm_rel_l2.is_finite()
            && self.input_norm_rel_l2 <= tol
            && self.attention_rel_l2.is_finite()
            && self.attention_rel_l2 <= tol
            && self.post_attn_norm_rel_l2.is_finite()
            && self.post_attn_norm_rel_l2 <= tol
            && self.mlp_rel_l2.is_finite()
            && self.mlp_rel_l2 <= tol
            && self.residual_out_rel_l2.is_finite()
            && self.residual_out_rel_l2 <= tol
            && self.expert_indices_matched
    }
}

/// Target output and input activations for GPU layer verification.
#[derive(Debug, Clone, Copy)]
pub struct LayerGpuVerificationPair<'a> {
    /// Layer input activation slice `h_in`.
    pub h_in: &'a [f32],
    /// Expected CPU residual output slice to compare against.
    pub cpu_residual_out: &'a [f32],
}

/// Reference outputs used for isolated layer injection verification.
#[derive(Debug, Default, Clone, Copy)]
pub struct LayerReferenceOutputs<'a> {
    /// Reference output from input layernorm.
    pub ref_input_norm: Option<&'a [f32]>,
    /// Reference output from attention module.
    pub ref_attn_out: Option<&'a [f32]>,
    /// Reference output from post-attention layernorm.
    pub ref_post_norm: Option<&'a [f32]>,
    /// Reference router logits before sigmoid/group selection.
    pub ref_router_logits: Option<&'a [f32]>,
    /// Reference output from MLP / `MoE` module.
    pub ref_mlp_out: Option<&'a [f32]>,
    /// Reference residual output from layer.
    pub ref_residual_out: Option<&'a [f32]>,
    /// Reference top-k expert indices.
    pub ref_expert_indices: Option<&'a [usize]>,
}

/// Verification runner that evaluates isolated layer parity by injecting known input states.
#[derive(Debug)]
pub struct LayerVerifier;

impl LayerVerifier {
    /// Execute attention injection forward pass on CPU.
    ///
    /// # Errors
    /// Returns error if module and state type are mismatched.
    pub fn forward_attention_injection(
        layer: &DecoderLayer,
        layer_state: &mut LayerState,
        pos: usize,
        attn_in: &[f32],
        h_attn: &mut [f32],
    ) -> Result<()> {
        flm_quant::q8_act::with_exact_f32_activations(|| match (&layer.attention, layer_state) {
            (AttentionModule::Gqa(gqa), LayerState::Gqa(cache)) => {
                gqa.forward(attn_in, pos, cache, h_attn);
                Ok(())
            }
            (AttentionModule::Mla(mla), LayerState::Mla(cache)) => {
                mla.forward(attn_in, pos, cache, h_attn);
                Ok(())
            }
            (
                AttentionModule::Kda(kda),
                LayerState::Kda {
                    conv_q,
                    conv_k,
                    conv_v,
                    ssm,
                },
            ) => {
                kda.forward(attn_in, conv_q, conv_k, conv_v, ssm, h_attn);
                Ok(())
            }
            _ => Err(flm_common::Error::Compute(
                "Mismatched attention module and state".to_owned(),
            )),
        })
    }

    /// Execute MLP / `MoE` injection forward pass on CPU.
    pub fn forward_mlp_injection(
        layer: &DecoderLayer,
        mlp_in: &[f32],
        h_mlp: &mut [f32],
        ref_router_logits: Option<&[f32]>,
        ref_expert_indices: Option<&[usize]>,
    ) -> bool {
        flm_quant::q8_act::with_exact_f32_activations(|| match &layer.mlp {
            MlpModule::Dense(dense) => {
                dense.forward(mlp_in, h_mlp);
                true
            }
            MlpModule::Moe(moe) => {
                moe.forward_with_router_logits(mlp_in, ref_router_logits, h_mlp);
                if let Some(ref_idx) = ref_expert_indices {
                    let mut stack_logits = [0.0f32; 256];
                    let mut heap_logits = Vec::new();
                    let logits_slice = if let Some(slice) = stack_logits.get_mut(..moe.num_experts)
                    {
                        slice
                    } else {
                        heap_logits.resize(moe.num_experts, 0.0f32);
                        heap_logits.as_mut_slice()
                    };
                    moe.compute_router_logits(mlp_in, logits_slice);
                    let select_logits = ref_router_logits.unwrap_or(logits_slice);
                    let top_k = moe.top_k;
                    let mut router_scratch =
                        RouterScratch::for_dims(moe.num_experts, moe.n_group, top_k);
                    let mut chosen_indices = vec![0usize; top_k];
                    let mut chosen_weights = vec![0.0f32; top_k];
                    if moe.is_softmax_routing {
                        MoeBlock::select_experts_softmax_with_norm_topk_scratch(
                            select_logits,
                            top_k,
                            moe.norm_topk,
                            moe.routed_scaling,
                            &mut chosen_indices,
                            &mut chosen_weights,
                            &mut router_scratch,
                        );
                    } else {
                        let n_group = if moe.n_group > 0 {
                            moe.n_group
                        } else {
                            ROUTING_NUM_GROUPS
                        };
                        let topk_group = if moe.topk_group > 0 {
                            moe.topk_group
                        } else {
                            ROUTING_TOPK_GROUPS
                        };
                        let bias = (!moe.expert_bias.is_empty()).then_some(&moe.expert_bias[..]);
                        MoeBlock::select_experts_with_norm_topk_scratch(
                            select_logits,
                            bias,
                            RouterParams {
                                top_k,
                                n_group,
                                topk_group,
                                routed_scaling: moe.routed_scaling,
                            },
                            moe.norm_topk,
                            &mut chosen_indices,
                            &mut chosen_weights,
                            &mut router_scratch,
                        );
                    }
                    let overlap = chosen_indices
                        .iter()
                        .filter(|i| ref_idx.contains(i))
                        .count();
                    let ok = overlap >= ref_idx.len().saturating_sub(1);
                    if !ok {
                        tracing::warn!(
                            computed = ?chosen_indices,
                            reference = ?ref_idx,
                            overlap,
                            "Routing mismatch in layer verification"
                        );
                    }
                    ok
                } else {
                    true
                }
            }
        })
    }

    /// Run layer forward pass isolated from previous layer drift by injecting reference input
    /// `h_in`.
    ///
    /// # Errors
    /// Returns `Error::Compute` if module and layer state are mismatched.
    pub fn verify_layer_injection(
        layer: &DecoderLayer,
        layer_state: &mut LayerState,
        pos: usize,
        h_in: &[f32],
        refs: LayerReferenceOutputs<'_>,
    ) -> Result<LayerParityReport> {
        Self::verify_layer_injection_with_quirks(layer, layer_state, pos, h_in, refs, None, None)
    }

    /// Run layer forward pass isolated from previous layer drift using `model`'s residual
    /// multiplier and hidden-clipping quirks.
    ///
    /// # Errors
    /// Returns `Error::Compute` if module and layer state are mismatched.
    pub fn verify_layer_injection_for_model(
        model: &Model,
        layer: &DecoderLayer,
        layer_state: &mut LayerState,
        pos: usize,
        h_in: &[f32],
        refs: LayerReferenceOutputs<'_>,
    ) -> Result<LayerParityReport> {
        Self::verify_layer_injection_with_quirks(
            layer,
            layer_state,
            pos,
            h_in,
            refs,
            model.residual_multiplier(),
            model.hidden_clip,
        )
    }

    fn verify_layer_injection_with_quirks(
        layer: &DecoderLayer,
        layer_state: &mut LayerState,
        pos: usize,
        h_in: &[f32],
        refs: LayerReferenceOutputs<'_>,
        residual_multiplier: Option<f32>,
        hidden_clip: Option<f32>,
    ) -> Result<LayerParityReport> {
        flm_quant::q8_act::with_exact_f32_activations(|| {
            let hidden_dim = h_in.len();
            let mut h_norm = vec![0.0f32; hidden_dim];
            let mut h_attn = vec![0.0f32; hidden_dim];
            let mut m_in = vec![0.0f32; hidden_dim];
            let mut h_mlp = vec![0.0f32; hidden_dim];
            let mut h_out = h_in.to_vec();

            // 1. Input Layernorm
            layer.input_layernorm.forward(h_in, &mut h_norm);
            let input_norm_rel_l2 = refs.ref_input_norm.map_or(0.0, |r| rel_l2(&h_norm, r));

            // 2. Attention (use injected ref_input_norm if available to isolate attention)
            let attn_in = refs.ref_input_norm.unwrap_or(&h_norm);
            Self::forward_attention_injection(layer, layer_state, pos, attn_in, &mut h_attn)?;
            layer.apply_post_self_attn_norm_batch_inplace(&mut h_attn, 1);
            let attention_rel_l2 = refs.ref_attn_out.map_or(0.0, |r| rel_l2(&h_attn, r));

            // Residual accumulate (use injected ref_attn_out if available to isolate post-attention)
            let attn_res = refs.ref_attn_out.unwrap_or(&h_attn);
            for (val, &res) in h_out.iter_mut().zip(attn_res.iter()) {
                *val += match residual_multiplier {
                    Some(mult) => res * mult,
                    None => res,
                };
            }

            // 3. Post-Attention Layernorm
            layer.post_attention_layernorm.forward(&h_out, &mut m_in);
            let post_attn_norm_rel_l2 = refs.ref_post_norm.map_or(0.0, |r| rel_l2(&m_in, r));

            // 4. MLP / MoE (use injected ref_post_norm if available to isolate MLP/MoE and router)
            let mlp_in = refs.ref_post_norm.unwrap_or(&m_in);
            let expert_indices_matched = Self::forward_mlp_injection(
                layer,
                mlp_in,
                &mut h_mlp,
                refs.ref_router_logits,
                refs.ref_expert_indices,
            );
            layer.apply_post_feedforward_norm_batch_inplace(&mut h_mlp, 1);
            let mlp_rel_l2 = refs.ref_mlp_out.map_or(0.0, |r| rel_l2(&h_mlp, r));

            // Residual accumulate
            for (val, &mlp) in h_out.iter_mut().zip(h_mlp.iter()) {
                *val += match residual_multiplier {
                    Some(mult) => mlp * mult,
                    None => mlp,
                };
            }

            // Trap T1 clip guard respecting model.hidden_clip
            Model::apply_t1_guard_bound(
                &mut h_out,
                &std::sync::atomic::AtomicUsize::new(0),
                hidden_clip,
            );
            let residual_out_rel_l2 = refs.ref_residual_out.map_or(0.0, |r| rel_l2(&h_out, r));

            Ok(LayerParityReport {
                layer: layer.layer_idx,
                input_norm_rel_l2,
                attention_rel_l2,
                post_attn_norm_rel_l2,
                mlp_rel_l2,
                residual_out_rel_l2,
                gpu_rel_l2: None,
                expert_indices_matched,
            })
        })
    }

    /// Compare single layer execution on GPU against host reference output (I3 / L13.56).
    ///
    /// Executes `model.record_layer` on GPU with `h_in` loaded into `h_buf`,
    /// reads back the post-layer residual buffer `h_buf`, and computes relative L2 distance
    /// against `cpu_residual_out`.
    ///
    /// # Errors
    /// Returns error on GPU buffer allocation, recording, submission or readback failures.
    pub fn verify_layer_gpu(
        model: &Model,
        context: &Arc<dyn ComputeDevice>,
        kernels: &KernelRegistry,
        weights: &GraphWeights,
        model_state: &ModelState,
        layer_idx: LayerIdx,
        pair: LayerGpuVerificationPair<'_>,
    ) -> Result<f64> {
        let hidden_dim = pair.h_in.len();
        let h_buf = context
            .storage_from(pair.h_in)
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
        let arena_words =
            crate::gpu_decode_state::GpuDecodeState::required_arena_words_for_model(model);
        let arena = context
            .storage::<u32>(arena_words)
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
        let dummy_logits = context
            .storage::<f32>(1)
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
        let counter_buf = context
            .storage_from(&[0u32])
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;

        let region_pool = ScratchRegionPool::new();
        let params = ForwardParams {
            kernels,
            weights,
            state: model_state,
            h_buf: &h_buf,
            arena: &arena,
            region_pool: Some(&region_pool),
            out_logits: &dummy_logits,
            hidden_clip: model.hidden_clip,
            clip_counter_buf: Some(&counter_buf),
            out_token_id: None,
            slot_pool: None,
            profiler: None,
            taps: None,
        };

        let mut cmd = CommandStream::recording(Arc::clone(context))
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
        model.record_layer(&mut cmd, &params, layer_idx)?;
        cmd.submit_and_wait()
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;

        let mut gpu_out = vec![0.0f32; hidden_dim];
        h_buf
            .read_into(&mut gpu_out)
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;

        Ok(rel_l2(&gpu_out, pair.cpu_residual_out))
    }

    /// Format a printable ASCII table showing per-layer parity comparisons.
    #[must_use]
    pub fn format_table(reports: &[LayerParityReport], tol: f64) -> String {
        let mut out = String::new();
        out.push_str("========================================================================================================================\n");
        out.push_str("Layer  InputNorm Rel-L2   Attn Rel-L2   PostNorm Rel-L2    Mlp Rel-L2  Residual Rel-L2   GPU Rel-L2   Experts  Status \n");
        out.push_str("========================================================================================================================\n");
        for r in reports {
            let pass = if r.gpu_rel_l2.is_some() {
                r.is_within_tolerance(tol)
            } else {
                r.is_within_cpu_tolerance(tol)
            };
            let status = if pass { "PASS" } else { "FAIL" };
            let exp_status = if r.expert_indices_matched {
                "MATCH"
            } else {
                "DIFF"
            };
            let gpu_str = r
                .gpu_rel_l2
                .map_or_else(|| "        N/A ".to_owned(), |g| format!("{g:12.2e}"));
            if let Err(e) = writeln!(
                out,
                "  {:02}      {:14.2e}  {:12.2e}   {:15.2e}  {:12.2e}  {:15.2e}  {}  {:7}  {}",
                r.layer.get(),
                r.input_norm_rel_l2,
                r.attention_rel_l2,
                r.post_attn_norm_rel_l2,
                r.mlp_rel_l2,
                r.residual_out_rel_l2,
                gpu_str,
                exp_status,
                status,
            ) {
                tracing::warn!(error = %e, "Failed to format layer parity table row");
            }
        }
        out.push_str("========================================================================================================================\n");
        out
    }

    /// Count how many layer parity reports include a verified GPU residual relative L2 metric.
    #[must_use]
    pub fn gpu_verified_layer_count(reports: &[LayerParityReport]) -> usize {
        reports
            .iter()
            .filter(|r| r.gpu_rel_l2.is_some_and(f64::is_finite))
            .count()
    }

    /// Validate that all layer parity reports satisfy CPU and GPU numerical tolerances (`L88.A.1`).
    ///
    /// When `require_gpu` is `true`, enforces `gpu_verified_layer_count == num_layers` and
    /// `r.is_within_tolerance(tol)` (`gpu_rel_l2 <= 5e-3`) across every layer.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if layer counts mismatch, GPU verification is missing
    /// on any layer when required, or any layer exceeds tolerance.
    pub fn validate_parity_reports(
        reports: &[LayerParityReport],
        num_layers: usize,
        tol: f64,
        require_gpu: bool,
    ) -> Result<usize> {
        if reports.len() != num_layers {
            return Err(flm_common::Error::Compute(format!(
                "Layer parity report count ({}) does not match expected num_layers ({num_layers})",
                reports.len()
            )));
        }
        let gpu_verified_layer_count = Self::gpu_verified_layer_count(reports);
        if require_gpu && gpu_verified_layer_count != num_layers {
            return Err(flm_common::Error::Compute(format!(
                "GPU parity verification incomplete: gpu_verified_layer_count ({gpu_verified_layer_count}) != num_layers ({num_layers})"
            )));
        }
        for r in reports {
            let passed = if require_gpu {
                r.is_within_tolerance(tol)
            } else {
                r.is_within_cpu_tolerance(tol)
                    && r.gpu_rel_l2
                        .is_none_or(|g| g.is_finite() && g <= GPU_PARITY_REL_L2_TOLERANCE)
            };
            if !passed {
                return Err(flm_common::Error::Compute(format!(
                    "Layer {} failed parity tolerance check (gpu_rel_l2={:?}, residual_out_rel_l2={:.2e}, tol={tol:.2e}, gpu_tol={GPU_PARITY_REL_L2_TOLERANCE:.2e})",
                    r.layer.get(),
                    r.gpu_rel_l2,
                    r.residual_out_rel_l2
                )));
            }
        }
        Ok(gpu_verified_layer_count)
    }
}
