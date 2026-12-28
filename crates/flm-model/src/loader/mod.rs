//! Model weights loader constructing full execution graphs from safetensors.

pub(crate) mod affine_bits;
pub mod constants;
pub mod dummy;
pub(crate) mod float_quant;
pub mod gguf;
pub mod gqa;
mod host_resident;
pub mod layer_mask;
pub mod layers;
pub mod lora;
pub mod mmap;
pub mod mtp;
pub mod multimodal_loader;
mod qwen_linear;
pub mod sources;
pub mod tensors;

use std::{path::Path, sync::Arc};

use flm_common::{
    AttentionKind, AttentionSpec, LayerPlan, MlpKind, MlpSpec, ModelSpec, QuantScheme, Result,
    RoutingSpec,
};
use flm_safetensors::SafeTensors;
use flm_stream::ExpertStore;
use gpu_compute::ComputeDevice;

use self::constants::{
    SUBSTR_ROUTED_EXPERTS, SUBSTR_SWITCH_MLP, TENSOR_GEMMA4_MODEL_PRE_FFN_NORM,
    TENSOR_GEMMA4_PRE_FFN_NORM, TENSOR_LANGUAGE_MODEL_LM_HEAD,
    TENSOR_LANGUAGE_MODEL_LM_HEAD_WEIGHT, TENSOR_LM_HEAD, TENSOR_LM_HEAD_WEIGHT,
    TENSOR_MUSE_GLIMMER_ATTN_GATE, TENSOR_WORD_EMBEDDINGS,
};
pub use self::{
    dummy::make_dummy_model,
    gguf::{
        discover_sibling_mmproj, is_supported_gguf_block_type, load_model_from_gguf_file,
        load_model_from_gguf_file_with_mask, load_model_from_gguf_store,
        load_model_from_gguf_store_with_mask, validate_gguf_tensor_types,
    },
    layer_mask::ActiveLayerMask,
    layers::{
        is_shard_tensor_required_under_mask, is_shard_tensor_required_under_mask_with_total_layers,
    },
    lora::attach_lora_adapters,
    sources::{
        LoadOptions, load_model_from_dir, load_model_from_dir_base,
        load_model_from_dir_with_adapters, load_model_from_dir_with_arch,
        load_model_from_dir_with_arch_and_layer_mask, load_model_from_dir_with_layer_mask,
        load_model_from_dir_with_options, load_model_from_sources,
        load_model_from_sources_with_arch,
    },
    tensors::{
        bytes_to_bf16_vec, bytes_to_f32_vec, bytes_to_u32_vec, current_peak_rss_bytes,
        load_bf16_vec, load_quant_linear, load_quant_linear_with_context, load_rmsnorm,
        load_tensor_as_f32,
    },
};
use crate::{
    ModelConfig, ROUTING_NUM_GROUPS, ROUTING_TOPK_GROUPS,
    model::{AttentionModule, DecoderLayer, MlpModule, Model},
    modules::prerouter::{FeatureTopKMode, PrerouterHead},
};

struct LayerLoadParams<'a> {
    context: Option<&'a Arc<dyn ComputeDevice>>,
    safetensors: &'a Arc<SafeTensors>,
    expert_store: &'a ExpertStore,
    hidden: usize,
    eps: f32,
    quant_gs: usize,
    dense_inter: usize,
    moe_inter: usize,
    shared_inter: usize,
    num_experts: usize,
    spec: Option<&'a ModelSpec>,
    raw_config_json: Option<&'a serde_json::Value>,
    gigachat4: Option<&'a crate::arch::gigachat4::GigaChat4Config>,
}

/// Returns `true` only when the checkpoint carries Gemma-4's characteristic pre-feedforward norm.
#[must_use]
pub(crate) fn is_gemma4_checkpoint(st: &SafeTensors) -> bool {
    (st.desc(TENSOR_GEMMA4_PRE_FFN_NORM).is_some()
        || st.desc(TENSOR_GEMMA4_MODEL_PRE_FFN_NORM).is_some())
        && st.desc(TENSOR_MUSE_GLIMMER_ATTN_GATE).is_none()
}

fn load_attention_module(
    plan: &LayerPlan,
    p: &LayerLoadParams<'_>,
    l: usize,
) -> Result<AttentionModule> {
    match plan.attention {
        AttentionKind::Mla => {
            if let (Some(gcfg), Some(spec)) = (p.gigachat4, p.spec) {
                return Ok(AttentionModule::Mla(layers::load_gigachat4_mla(
                    p.safetensors,
                    l,
                    gcfg,
                    spec,
                    p.quant_gs,
                    p.context,
                )?));
            }
            let mla_spec = p
                .spec
                .and_then(|s| match s.attn_cfgs.get(plan.attn_cfg.get()) {
                    Some(AttentionSpec::Mla(m)) => Some(m),
                    _ => None,
                });
            let rope_theta = p.spec.map(|s| s.rope.theta).ok_or_else(|| {
                flm_common::Error::Config(format!(
                    "MLA layer {l} requires a ModelSpec to resolve rope_theta"
                ))
            })?;
            Ok(AttentionModule::Mla(layers::load_mla(
                p.safetensors,
                l,
                p.hidden,
                p.quant_gs,
                p.eps,
                (mla_spec, rope_theta),
                p.context,
            )?))
        }
        AttentionKind::Kda => {
            if let Some(gcfg) = p.gigachat4 {
                return Ok(AttentionModule::Kda(layers::load_gigachat4_gdn(
                    p.safetensors,
                    l,
                    gcfg,
                    p.quant_gs,
                    p.context,
                )?));
            }
            let kda_spec = p
                .spec
                .and_then(|s| match s.attn_cfgs.get(plan.attn_cfg.get()) {
                    Some(AttentionSpec::Kda(k)) => Some(k),
                    _ => None,
                });
            Ok(AttentionModule::Kda(layers::load_kda(
                p.safetensors,
                l,
                p.hidden,
                p.quant_gs,
                p.eps,
                kda_spec,
                p.context,
            )?))
        }
        AttentionKind::Gqa => Ok(AttentionModule::Gqa(layers::load_gqa(
            p.safetensors,
            l,
            p.hidden,
            p.quant_gs,
            p.eps,
            (p.spec, p.raw_config_json),
            p.context,
        )?)),
        AttentionKind::Mamba2 => {
            let mamba_spec = p
                .spec
                .and_then(|s| match s.attn_cfgs.get(plan.attn_cfg.get()) {
                    Some(AttentionSpec::Mamba2(m)) => Some(*m),
                    _ => None,
                })
                .ok_or_else(|| {
                    flm_common::Error::Config(format!(
                        "Mamba2 layer {l} requires an AttentionSpec::Mamba2 configuration"
                    ))
                })?;
            let prefixes = [
                format!("model.layers.{l}.mixer"),
                format!("model.layers.{l}.mamba"),
                format!("backbone.layers.{l}.mixer"),
                format!("model.layers.{l}.self_attn"),
                format!("mamba2.{l}"),
            ];
            let chosen_pfx = prefixes
                .iter()
                .find(|pfx| {
                    p.safetensors
                        .desc(&format!("{pfx}.in_proj.weight"))
                        .is_some()
                        || p.safetensors
                            .desc(&format!("{pfx}.ssm_in.weight"))
                            .is_some()
                })
                .map_or_else(|| format!("model.layers.{l}.mixer"), Clone::clone);
            let weights = crate::modules::Mamba2LayerWeights::load_from_safetensors(
                p.safetensors,
                Some(&chosen_pfx),
                mamba_spec.num_heads.get(),
                mamba_spec.head_dim,
                mamba_spec.d_state,
                mamba_spec.conv_kernel_size,
            )?;
            Ok(AttentionModule::Mamba2(Box::new(weights)))
        }
        AttentionKind::Rwkv7 => {
            let rwkv_spec = p
                .spec
                .and_then(|s| match s.attn_cfgs.get(plan.attn_cfg.get()) {
                    Some(AttentionSpec::Rwkv7(r)) => Some(*r),
                    _ => None,
                })
                .ok_or_else(|| {
                    flm_common::Error::Config(format!(
                        "Rwkv7 layer {l} requires an AttentionSpec::Rwkv7 configuration"
                    ))
                })?;
            let prefixes = [
                format!("model.layers.{l}.attn"),
                format!("model.layers.{l}"),
                format!("blocks.{l}"),
                format!("rwkv7.{l}"),
            ];
            let chosen_pfx = prefixes
                .iter()
                .find(|pfx| {
                    p.safetensors.desc(&format!("{pfx}.time_decay")).is_some()
                        || p.safetensors
                            .desc(&format!("{pfx}.att.time_decay"))
                            .is_some()
                })
                .map_or_else(|| format!("model.layers.{l}.attn"), Clone::clone);
            let weights = crate::modules::Rwkv7LayerWeights::load_from_safetensors(
                p.safetensors,
                Some(&chosen_pfx),
                rwkv_spec.num_heads.get(),
                rwkv_spec.head_dim,
            )?;
            Ok(AttentionModule::Rwkv7(Box::new(weights)))
        }
    }
}

fn load_mlp_module(plan: &LayerPlan, p: &LayerLoadParams<'_>, l: usize) -> Result<MlpModule> {
    let mlp_cfg = p.spec.and_then(|s| s.mlp_cfgs.get(plan.mlp_cfg.get()));

    match plan.mlp {
        MlpKind::Dense => {
            let (dense_inter, use_geglu) = match mlp_cfg {
                Some(MlpSpec::Dense(d)) => (
                    d.intermediate,
                    matches!(
                        d.act,
                        flm_common::ActKind::Gelu | flm_common::ActKind::GeluTanh
                    ),
                ),
                _ => (
                    if p.dense_inter > 0 {
                        p.dense_inter
                    } else {
                        p.hidden * 4
                    },
                    false,
                ),
            };
            let dense = layers::load_dense_mlp(
                p.safetensors,
                l,
                p.hidden,
                dense_inter,
                p.quant_gs,
                p.context,
            )?
            .with_geglu(is_gemma4_checkpoint(p.safetensors) || use_geglu)
            .with_swiglu_limit(p.gigachat4.map_or(0.0, |c| c.swiglu_limit));
            Ok(MlpModule::Dense(Box::new(dense)))
        }
        MlpKind::Moe => {
            let (
                moe_inter,
                shared_inter,
                num_experts,
                is_softmax_routing,
                top_k,
                n_group,
                topk_group,
                routed_scaling_opt,
                norm_topk,
            ) = match mlp_cfg {
                Some(MlpSpec::Moe(m)) => {
                    let (n_grp, topk_grp, scaling_opt, norm_tk) = match &m.routing {
                        RoutingSpec::SigmoidGroupTopK(s) => {
                            (s.n_group, s.topk_group, Some(s.scaling), s.norm_topk)
                        }
                        RoutingSpec::SoftmaxTopK(s) => (
                            ROUTING_NUM_GROUPS,
                            ROUTING_TOPK_GROUPS,
                            Some(1.0),
                            s.norm_topk,
                        ),
                        RoutingSpec::SigmoidTopK(s) => {
                            (ROUTING_NUM_GROUPS, ROUTING_TOPK_GROUPS, None, s.norm_topk)
                        }
                    };
                    (
                        m.intermediate,
                        m.shared.as_ref().map_or(0, |s| s.intermediate),
                        m.n_routed.get(),
                        matches!(m.routing, RoutingSpec::SoftmaxTopK(_)),
                        Some(m.top_k.get()),
                        n_grp,
                        topk_grp,
                        scaling_opt,
                        norm_tk,
                    )
                }
                _ => (
                    p.moe_inter,
                    p.shared_inter,
                    p.num_experts,
                    false,
                    None,
                    ROUTING_NUM_GROUPS,
                    ROUTING_TOPK_GROUPS,
                    None,
                    true,
                ),
            };
            let mut moe = layers::load_moe(&layers::MoeLoadParams {
                st: p.safetensors,
                expert_store: p.expert_store,
                layer_idx: l,
                hidden: p.hidden,
                num_experts,
                moe_inter,
                shared_inter,
                quant_gs: p.quant_gs,
                context: p.context,
                n_group,
                topk_group,
            })?;
            moe.layer_id = plan.layer_idx;
            moe.is_softmax_routing = is_softmax_routing;
            moe.norm_topk = norm_topk;
            if let Some(sc) = routed_scaling_opt {
                moe.routed_scaling = sc;
            } else if is_softmax_routing {
                moe.routed_scaling = 1.0;
            }
            if let Some(tk) = top_k {
                moe.top_k = tk;
            }
            if let Some(gcfg) = p.gigachat4 {
                moe.swiglu_limit = gcfg.swiglu_limit;
            }
            Ok(MlpModule::Moe(moe))
        }
    }
}

fn load_decoder_layer(
    plan: &LayerPlan,
    p: &LayerLoadParams<'_>,
    arch_ext: &mut crate::model::ArchRuntimeExt,
) -> Result<DecoderLayer> {
    let l = plan.layer_idx.get();
    if let Some(spec) = p.spec
        && spec.arch == flm_common::ArchId::ERGO
    {
        return layers::ext_dispatch::load_ergo_decoder_layer(
            p.safetensors,
            plan,
            spec,
            (p.hidden, p.quant_gs, p.eps),
            p.context,
            arch_ext,
        );
    }

    let (input_norm, post_self_attn_norm, post_attn_norm, post_ffn_norm) =
        if let Some(gcfg) = p.gigachat4 {
            layers::load_gigachat4_layer_norms(p.safetensors, l, gcfg)?
        } else {
            layers::ext_dispatch::load_standard_or_lfm3_norms(
                p.safetensors,
                l,
                p.hidden,
                p.eps,
                p.spec,
            )?
        };

    let attention = if let Some(spec) = p.spec
        && let Some(ext_attn) = layers::ext_dispatch::try_load_extended_attention(
            p.safetensors,
            plan,
            spec,
            (p.hidden, p.quant_gs, p.eps),
            p.context,
            arch_ext,
        )? {
        ext_attn
    } else {
        load_attention_module(plan, p, l)?
    };
    let mlp = load_mlp_module(plan, p, l)?;

    Ok(DecoderLayer {
        layer_idx: plan.layer_idx,
        plan: *plan,
        input_layernorm: input_norm,
        post_self_attn_layernorm: post_self_attn_norm,
        attention,
        post_attention_layernorm: post_attn_norm,
        post_feedforward_layernorm: post_ffn_norm,
        mlp,
        prerouter: PrerouterHead::load_layer_from_safetensors(
            p.safetensors,
            l,
            FeatureTopKMode::Executed,
        )?,
    })
}

fn extract_spec_mlp_dims_for_loader(spec: &ModelSpec) -> (usize, usize, usize, usize) {
    let mut dense_inter = spec.dims.hidden_size * 4;
    let mut moe_inter = 0;
    let mut shared_inter = 0;
    let mut num_experts = 0;

    for mlp_cfg in &spec.mlp_cfgs {
        match mlp_cfg {
            MlpSpec::Dense(d) => {
                dense_inter = d.intermediate;
            }
            MlpSpec::Moe(m) => {
                moe_inter = m.intermediate;
                if let Some(s) = &m.shared {
                    shared_inter = s.intermediate;
                }
                num_experts = m.n_routed.get();
            }
        }
    }

    (dense_inter, moe_inter, shared_inter, num_experts)
}

/// Load a full `Model` from memory-mapped safetensors weights and architecture config.
///
/// # Errors
/// Returns an error if required weights or layers fail to load.
pub fn load_model(
    context: Arc<dyn ComputeDevice>,
    config: &ModelConfig,
    safetensors: &Arc<SafeTensors>,
) -> Result<Model> {
    load_model_with_layer_mask(context, config, safetensors, ActiveLayerMask::All)
}

/// Load a `Model` from safetensors weights and architecture config using a sparse [`ActiveLayerMask`] (`L162.C.1`).
///
/// # Errors
/// Returns an error if required weights or active layers fail to load.
pub fn load_model_with_layer_mask(
    context: Arc<dyn ComputeDevice>,
    config: &ModelConfig,
    safetensors: &Arc<SafeTensors>,
    mask: ActiveLayerMask,
) -> Result<Model> {
    load_model_from_sources(
        context,
        config,
        safetensors,
        &LoadOptions {
            prerouter_weights: None,
            lora_weights: None,
            layer_mask: mask,
        },
    )
}

/// Validate at load time that all required compute kernels for `scheme` are available.
///
/// See `docs/design/training_and_quant.md` §3.2.
///
/// # Errors
/// Returns [`crate::error::ModelError::UnsupportedWeightSchemeKernel`] naming the missing kernel if `has_kernel` returns `false`.
pub fn validate_weight_scheme_support(
    scheme: flm_common::WeightScheme,
    has_kernel: impl Fn(&str) -> bool,
) -> core::result::Result<(), crate::error::ModelError> {
    for &kernel_id in flm_ops::kernels::mxfp4_fp8::required_kernels_for_scheme(scheme) {
        if !has_kernel(kernel_id) {
            return Err(crate::error::ModelError::UnsupportedWeightSchemeKernel {
                scheme,
                missing_kernel: kernel_id,
            });
        }
    }
    Ok(())
}

/// Validate at load time that a [`flm_ops::KernelRegistry`] supports the given [`flm_common::WeightScheme`].
///
/// # Errors
/// Returns [`crate::error::ModelError::UnsupportedWeightSchemeKernel`] naming the missing kernel if the registry lacks support.
pub fn validate_weight_scheme_on_registry(
    scheme: flm_common::WeightScheme,
    registry: &flm_ops::KernelRegistry,
) -> core::result::Result<(), crate::error::ModelError> {
    validate_weight_scheme_support(scheme, |kernel_id| registry.has_kernel(kernel_id))
}

/// Load a full `Model` using an explicit `ModelSpec`, `ModelConfig`, and `KernelRegistry`.
///
/// Fails at load time if the registry cannot execute `WeightScheme::from(spec.quant)`.
///
/// # Errors
/// Returns [`flm_common::Error`] if the device/registry lacks the scheme's kernel or weights fail to load.
pub fn load_model_with_spec_and_registry(
    context: Arc<dyn ComputeDevice>,
    registry: &flm_ops::KernelRegistry,
    config: &ModelConfig,
    spec: &ModelSpec,
    safetensors: &Arc<SafeTensors>,
) -> Result<Model> {
    let scheme = flm_common::WeightScheme::from(spec.quant);
    validate_weight_scheme_on_registry(scheme, registry).map_err(flm_common::Error::from)?;
    load_model_with_spec(context, config, spec, safetensors)
}

/// Load a full `Model` using an explicit `ModelSpec` and `ModelConfig`.
///
/// # Errors
/// Returns an error if required weights or layers fail to load.
pub fn load_model_with_spec(
    context: Arc<dyn ComputeDevice>,
    config: &ModelConfig,
    spec: &ModelSpec,
    safetensors: &Arc<SafeTensors>,
) -> Result<Model> {
    load_model_with_spec_and_mask(context, config, spec, safetensors, ActiveLayerMask::All)
}

fn advise_active_non_expert_tensors(safetensors: &SafeTensors, mask: ActiveLayerMask) {
    for name in safetensors.tensor_names() {
        if !name.contains(SUBSTR_ROUTED_EXPERTS)
            && !name.contains(SUBSTR_SWITCH_MLP)
            && layers::is_tensor_active_under_mask(name, mask)
            && let Ok(range_u64) = safetensors.tensor_file_range_u64(name)
            && let (Ok(start), Ok(end)) = (
                usize::try_from(range_u64.start),
                usize::try_from(range_u64.end),
            )
            && let Err(err) = safetensors.advise(start..end, flm_safetensors::Advice::WillNeed)
        {
            tracing::trace!(error = %err, tensor = name, "Advisory WillNeed on non-expert tensor returned warning");
        }
    }
}

fn should_evict_page_cache() -> bool {
    flm_stream::read_mem_available_bytes()
        .and_then(|avail| Ok((avail, flm_stream::read_safety_watermark_bytes()?)))
        .is_ok_and(|(avail, watermark)| avail < watermark)
}

/// Fixed headroom added to the estimated GPU trunk footprint before comparing it to live OS
/// available memory in [`should_stream_trunk_on_cpu`].
const GPU_TRUNK_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;
/// Numerator/denominator of the 1.2x safety factor applied to `non_expert_resident_bytes`
/// (staging copies, alignment padding, and driver allocations during upload).
const GPU_TRUNK_OVERHEAD_NUM: u64 = 6;
const GPU_TRUNK_OVERHEAD_DEN: u64 = 5;
const MSG_STREAM_TRUNK_ON_CPU: &str = "Non-expert trunk exceeds live OS available memory; streaming trunk weights from storage on CPU";
const MSG_TRUNK_FIT_PROBE_FAILED: &str = "Could not probe available memory for trunk GPU fit check";

/// Estimate the minimum live memory budget in bytes required to execute `spec`'s trunk on GPU
/// without starving the MoE `SlotPool` or triggering unified-memory OOM during `GraphWeights` upload.
///
/// Accounts for:
/// 1. Device-resident trunk weights (`GraphWeights` widened `f32` scales/biases + `w_q` + staging).
/// 2. Minimum KV cache and recurrent KDA state (`ModelState` + `GpuDecodeState`).
/// 3. For sparse MoE models, the minimum per-layer partitioned `SlotPool` (`active_experts_per_token * expert_bundle_bytes`)
///    so every MoE layer retains at least `top_k` GPU slots without cross-layer thrashing.
/// 4. Fixed GPU pipeline compilation, command buffer, and OS headroom (`GPU_TRUNK_HEADROOM_BYTES`).
#[must_use]
pub(crate) fn estimate_gpu_trunk_execution_bytes(spec: &ModelSpec) -> u64 {
    let trunk_weights_bytes = (spec.non_expert_resident_bytes() as u64)
        .saturating_mul(GPU_TRUNK_OVERHEAD_NUM)
        .div_euclid(GPU_TRUNK_OVERHEAD_DEN);
    let state_floor_bytes =
        (spec.session_state_bytes(flm_common::memory_budget::FIT_MIN_CONTEXT_LEN) as u64)
            .saturating_add(spec.recurrent_state_bytes() as u64);
    let moe_partition_floor_bytes =
        (spec.active_experts_per_token() as u64).saturating_mul(spec.expert_bundle_bytes() as u64);
    trunk_weights_bytes
        .saturating_add(state_floor_bytes)
        .saturating_add(moe_partition_floor_bytes)
        .saturating_add(GPU_TRUNK_HEADROOM_BYTES)
}

fn should_stream_trunk_on_cpu(
    context: &Arc<dyn ComputeDevice>,
    spec: &ModelSpec,
    safetensors: &SafeTensors,
    mask: ActiveLayerMask,
) -> bool {
    if matches!(context.caps().kind_hint, gpu_compute::DeviceKindHint::Cpu) {
        return false;
    }
    if !matches!(
        spec.quant,
        QuantScheme::Plain { .. }
            | QuantScheme::Affine4Bit { .. }
            | QuantScheme::Gptq4 { .. }
            | QuantScheme::Awq4 { .. }
    ) {
        return true;
    }
    if safetensors.source().slice(0..0).is_ok()
        && !cfg!(any(target_os = "ios", target_os = "android"))
    {
        return false;
    }
    if !matches!(mask, ActiveLayerMask::All) {
        return false;
    }
    let trunk_gpu_bytes = estimate_gpu_trunk_execution_bytes(spec);
    match flm_stream::read_mem_available_bytes() {
        Ok(avail) if avail > 0 && trunk_gpu_bytes > avail => {
            tracing::info!(
                trunk_gpu_bytes,
                avail_bytes = avail,
                non_expert_resident_bytes = spec.non_expert_resident_bytes(),
                active_experts_per_token = spec.active_experts_per_token(),
                expert_bundle_bytes = spec.expert_bundle_bytes(),
                "{MSG_STREAM_TRUNK_ON_CPU}"
            );
            true
        }
        Ok(_) => false,
        Err(err) => {
            tracing::trace!(error = %err, "{MSG_TRUNK_FIT_PROBE_FAILED}");
            false
        }
    }
}

/// Pick the device the model is loaded onto: the requested `context`, or a host
/// [`flm_ops::CpuDevice`] when [`should_stream_trunk_on_cpu`] decides the non-expert trunk
/// cannot fit. Returns the device and whether weights must stay host-resident (no GPU upload).
fn select_load_device(
    context: Arc<dyn ComputeDevice>,
    spec: &ModelSpec,
    safetensors: &SafeTensors,
    mask: ActiveLayerMask,
) -> (Arc<dyn ComputeDevice>, bool) {
    if should_stream_trunk_on_cpu(&context, spec, safetensors, mask) {
        (Arc::new(flm_ops::CpuDevice::new()), true)
    } else {
        (context, false)
    }
}

/// Compute kernels for every [`flm_common::WeightScheme`] supported by the `SafeTensors` loader:
/// `Affine4` / `Gptq4` / `Awq4` (`ID_QMV_4BIT`), `Affine8` (`ID_QMV_AFFINE8`, `ID_DEQUANT_AFFINE8`),
/// `Mxfp4` (`ID_QMV_MXFP4`, `ID_DEQUANT_MXFP4`), and `Fp8E4m3` (`ID_QMV_FP8_E4M3`,
/// `ID_DEQUANT_FP8_E4M3`), alongside `Plain` (which requires no quantized kernel).
/// GGUF superblock schemes (`Q4K`..`Q6K`, `Iq4Nl`, `Iq4Xs`) load through
/// [`gguf::load_model_from_gguf_file_with_mask`] and are rejected here at load time.
const SUPPORTED_LOADER_WEIGHT_KERNELS: [gpu_compute::kernel::KernelId; 7] = [
    flm_ops::kernels::qgemm::ID_QMV_4BIT,
    flm_ops::kernels::affine8::ID_QMV_AFFINE8,
    flm_ops::kernels::affine8::ID_DEQUANT_AFFINE8,
    flm_ops::kernels::mxfp4_fp8::ID_QMV_MXFP4,
    flm_ops::kernels::mxfp4_fp8::ID_DEQUANT_MXFP4,
    flm_ops::kernels::mxfp4_fp8::ID_QMV_FP8_E4M3,
    flm_ops::kernels::mxfp4_fp8::ID_DEQUANT_FP8_E4M3,
];

fn is_safetensors_loader_supported_kernel(kernel_id: &str) -> bool {
    SUPPORTED_LOADER_WEIGHT_KERNELS
        .iter()
        .any(|supported| supported.as_str() == kernel_id)
}

fn validate_and_resolve_quant_group_size(spec: &ModelSpec) -> Result<usize> {
    spec.validate_streaming()?;
    let scheme = flm_common::WeightScheme::from(spec.quant);
    validate_weight_scheme_support(scheme, is_safetensors_loader_supported_kernel)
        .map_err(flm_common::Error::from)?;
    Ok(match spec.quant {
        QuantScheme::Affine4Bit { group_size }
        | QuantScheme::Affine8Bit { group_size }
        | QuantScheme::Gptq4 { group_size, .. }
        | QuantScheme::Awq4 { group_size } => group_size,
        QuantScheme::Plain { .. }
        | QuantScheme::Mxfp4
        | QuantScheme::Fp8E4m3 { .. }
        | QuantScheme::Q4K
        | QuantScheme::Iq4Nl
        | QuantScheme::Q6K
        | QuantScheme::Q5K
        | QuantScheme::Q3K
        | QuantScheme::Q2K
        | QuantScheme::Iq4Xs => crate::constants::QUANT_GROUP_SIZE,
    })
}

/// Fallback `RMSNorm` epsilon when `spec.norm.eps` is non-positive, non-finite, or underflows `f32` (`L177.B.2`).
const DEFAULT_LOADER_RMS_NORM_EPS: f32 = 1e-5;

#[must_use]
fn resolve_loader_rms_norm_eps(rms_norm_eps: f64) -> f32 {
    if rms_norm_eps.is_finite() && rms_norm_eps > 0.0 {
        let converted =
            flm_common::sampling::f64_to_f32_lossy(rms_norm_eps, DEFAULT_LOADER_RMS_NORM_EPS);
        if converted > 0.0 {
            return converted;
        }
    }
    DEFAULT_LOADER_RMS_NORM_EPS
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PageCacheRetention {
    Keep,
    EvictAfterUpload,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LmHeadTieMode {
    Separate,
    TiedToEmbeddings,
}

struct TrunkEndpointRequest<'a> {
    safetensors: &'a Arc<SafeTensors>,
    spec: &'a ModelSpec,
    raw_config_json: Option<&'a serde_json::Value>,
    mask: ActiveLayerMask,
    hidden: usize,
    vocab: usize,
    quant_gs: usize,
    eps: f32,
    upload_context: Option<&'a Arc<dyn ComputeDevice>>,
    gigachat4: Option<&'a crate::arch::gigachat4::GigaChat4Config>,
}

struct LoadedTrunkEndpoints {
    norm: crate::modules::norm::RmsNorm,
    lm_head: crate::modules::linear::QuantLinear,
    word_embeddings: crate::modules::linear::QuantLinear,
    tie_mode: LmHeadTieMode,
}

const TENSOR_LANGUAGE_LM_HEAD: &str = "language.lm_head";
const TENSOR_LANGUAGE_LM_HEAD_WEIGHT: &str = "language.lm_head.weight";

fn load_trunk_endpoints(req: &TrunkEndpointRequest<'_>) -> Result<LoadedTrunkEndpoints> {
    let is_gemma4_lm = is_gemma4_checkpoint(req.safetensors);
    let (embed_name, norm_name) =
        layers::ext_dispatch::resolve_trunk_embed_and_norm_names(req.safetensors);
    let norm = if req.spec.arch == flm_common::ArchId::FLUNG {
        crate::modules::norm::RmsNorm::new(req.hidden, req.eps, vec![1.0_f32; req.hidden])
    } else if req.mask.includes_head() {
        if let Some(gcfg) = req.gigachat4 {
            layers::load_gigachat4_norm_site(
                req.safetensors,
                crate::arch::gigachat4::GigaChat4NormSite::FinalNorm,
                req.hidden,
                gcfg.rms_norm_eps,
                gcfg.layernorm_gating_weight,
            )?
        } else {
            tensors::load_rmsnorm_with_kind(
                req.safetensors,
                norm_name,
                req.hidden,
                req.eps,
                req.spec.norm.kind,
            )?
        }
    } else {
        crate::modules::norm::RmsNorm::empty_placeholder(req.eps)
    };
    let lm_head_name = if req.safetensors.desc(TENSOR_LM_HEAD_WEIGHT).is_some() {
        TENSOR_LM_HEAD
    } else if req
        .safetensors
        .desc(TENSOR_LANGUAGE_MODEL_LM_HEAD_WEIGHT)
        .is_some()
    {
        TENSOR_LANGUAGE_MODEL_LM_HEAD
    } else if req
        .safetensors
        .desc(TENSOR_LANGUAGE_LM_HEAD_WEIGHT)
        .is_some()
    {
        TENSOR_LANGUAGE_LM_HEAD
    } else if req.spec.dims.tie_word_embeddings
        || is_gemma4_lm
        || embed_name != TENSOR_WORD_EMBEDDINGS
    {
        embed_name
    } else {
        TENSOR_LM_HEAD
    };
    let lm_head = if req.mask.includes_head() {
        layers::maybe_repack_resident_quant_linear(
            load_quant_linear_with_context(
                req.safetensors,
                lm_head_name,
                req.hidden,
                req.vocab,
                req.quant_gs,
                req.upload_context,
            )?,
            req.upload_context,
        )?
    } else {
        crate::modules::linear::QuantLinear::zeros_with_group_size(0, 0, req.quant_gs)
    };
    let has_embed_on_disk = req
        .safetensors
        .desc(&format!("{embed_name}{}", constants::SUFFIX_WEIGHT))
        .is_some();
    let word_embeddings = if !req.mask.includes_embed() && (!is_gemma4_lm || !has_embed_on_disk) {
        crate::modules::linear::QuantLinear::zeros_with_group_size(0, 0, req.quant_gs)
    } else if lm_head_name == embed_name && req.mask.includes_head() {
        lm_head.clone()
    } else {
        load_quant_linear_with_context(
            req.safetensors,
            embed_name,
            req.hidden,
            req.vocab,
            req.quant_gs,
            None,
        )?
    };
    let tie_mode = if lm_head_name == embed_name {
        LmHeadTieMode::TiedToEmbeddings
    } else {
        LmHeadTieMode::Separate
    };
    Ok(LoadedTrunkEndpoints {
        norm,
        lm_head,
        word_embeddings,
        tie_mode,
    })
}

fn load_masked_decoder_layers(
    plans: &[LayerPlan],
    layer_params: &LayerLoadParams<'_>,
    config: &ModelConfig,
    mask: ActiveLayerMask,
    retention: PageCacheRetention,
) -> Result<(Vec<DecoderLayer>, crate::model::ArchRuntimeExt)> {
    let is_gemma4_lm = is_gemma4_checkpoint(layer_params.safetensors);
    let is_mixer_stack = layer_params
        .spec
        .is_some_and(|s| s.quirks.mixer_stack().is_some());
    let mut layers = Vec::with_capacity(plans.len());
    let mut arch_ext = crate::model::ArchRuntimeExt::empty(plans.len());
    for plan in plans {
        let layer = if mask.is_layer_active(plan.layer_idx.get()) && !is_mixer_stack {
            let loaded = load_decoder_layer(plan, layer_params, &mut arch_ext)?;
            if !is_gemma4_lm
                && (retention == PageCacheRetention::EvictAfterUpload || should_evict_page_cache())
                && let Err(err) = layer_params
                    .safetensors
                    .advise_all(flm_safetensors::Advice::DontNeed)
            {
                tracing::debug!(
                    error = %err,
                    "Advisory DontNeed after layer upload returned warning"
                );
            }
            loaded
        } else {
            layers::inactive_decoder_layer(plan, config)
        };
        layers.push(layer);
    }
    Ok((layers, arch_ext))
}

fn attach_optional_checkpoint_towers(
    mut model: Model,
    req: &TrunkEndpointRequest<'_>,
    num_layers: usize,
) -> Result<Model> {
    if is_gemma4_checkpoint(req.safetensors) {
        let gemma4_ext = gqa::load_gemma4_model_ext(
            req.safetensors,
            req.upload_context,
            (num_layers, req.hidden, req.vocab, req.quant_gs, req.eps),
            req.mask,
            (Some(req.spec), req.raw_config_json),
        )?;
        model = model.with_gemma4_ext(gemma4_ext);
    }
    let native_mm = crate::vision::native_registry::detect_native_checkpoint_towers(
        req.safetensors,
        req.raw_config_json,
        req.hidden,
        req.quant_gs,
    )?;
    let has_vision = multimodal_loader::validate_checkpoint_vision_headers(req.safetensors)?
        || native_mm.has_vision();
    let has_audio = multimodal_loader::validate_checkpoint_audio_headers(req.safetensors)?
        || native_mm.has_audio();
    if has_vision || has_audio {
        crate::vision::native_registry::register_deferred_native_towers(req.safetensors, native_mm);
        model = model.with_deferred_checkpoint_towers(crate::model::DeferredCheckpointTowers {
            safetensors: Arc::clone(req.safetensors),
            quant_group_size: req.quant_gs,
            has_vision,
            has_audio,
        });
    }
    let mtp_modules = mtp::load_native_mtp_modules(&mtp::MtpSafetensorsLoadRequest {
        st: req.safetensors,
        spec: req.spec,
        raw_config_json: req.raw_config_json,
        mask: req.mask,
        hidden: req.hidden,
        vocab: req.vocab,
        quant_gs: req.quant_gs,
        eps: req.eps,
        context: req.upload_context,
    })?;
    if !mtp_modules.is_empty() {
        model = model.with_mtp_layers(mtp_modules);
    }
    Ok(model)
}

/// Load a `Model` using an explicit `ModelSpec`, `ModelConfig`, and sparse [`ActiveLayerMask`] (`L162.C.1`).
///
/// # Errors
/// Returns an error if required weights or active layers fail to load.
pub fn load_model_with_spec_and_mask(
    context: Arc<dyn ComputeDevice>,
    config: &ModelConfig,
    spec: &ModelSpec,
    safetensors: &Arc<SafeTensors>,
    mask: ActiveLayerMask,
) -> Result<Model> {
    load_model_with_spec_and_mask_and_raw_config(context, config, spec, safetensors, mask, None)
}

pub(crate) fn load_model_with_spec_and_mask_and_raw_config(
    context: Arc<dyn ComputeDevice>,
    config: &ModelConfig,
    spec: &ModelSpec,
    safetensors: &Arc<SafeTensors>,
    mask: ActiveLayerMask,
    raw_config_json: Option<&serde_json::Value>,
) -> Result<Model> {
    let quant_gs = validate_and_resolve_quant_group_size(spec)?;
    let (context, stream_trunk_on_cpu) = select_load_device(context, spec, safetensors, mask);
    let upload_context = (!stream_trunk_on_cpu).then_some(&context);
    let hidden = spec.dims.hidden_size;
    let vocab = spec.dims.vocab_size;
    let (dense_inter, moe_inter, shared_inter, num_experts) =
        extract_spec_mlp_dims_for_loader(spec);
    let eps = resolve_loader_rms_norm_eps(spec.norm.eps);
    let float_quant_scope =
        float_quant::FloatQuantScope::for_safetensors_load(spec, context.as_ref(), quant_gs);
    let pin_scope = stream_trunk_on_cpu.then(|| {
        host_resident::HostPinScope::for_streamed_trunk(spec, safetensors, quant_gs, mask)
    });

    let expert_store = ExpertStore::from_spec(Arc::clone(safetensors), spec);
    let is_cpu_device = matches!(context.caps().kind_hint, gpu_compute::DeviceKindHint::Cpu);
    let has_abundant_ram = flm_stream::read_mem_available_bytes()
        .and_then(|avail| {
            flm_stream::read_safety_watermark_bytes().map(|wm| avail.saturating_sub(wm))
        })
        .is_ok_and(|free| free >= (safetensors.len() as u64).saturating_mul(2));
    let should_warm =
        matches!(spec.residency, flm_common::ResidencyPolicy::Resident) && has_abundant_ram;
    let retention = if should_warm
        || (is_cpu_device && has_abundant_ram && flm_common::simulated_mem_available().is_none())
    {
        PageCacheRetention::Keep
    } else {
        PageCacheRetention::EvictAfterUpload
    };
    if should_warm {
        expert_store.warm_all();
    }

    let is_gemma4_lm = is_gemma4_checkpoint(safetensors);
    let cpu_repack_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let upload_context = if is_gemma4_lm {
        should_warm.then_some(&cpu_repack_dev)
    } else {
        upload_context
    };
    let gigachat4_cfg = layers::parse_optional_gigachat4_config(spec, raw_config_json)?;
    let endpoint_req = TrunkEndpointRequest {
        safetensors,
        spec,
        raw_config_json,
        mask,
        hidden,
        vocab,
        quant_gs,
        eps,
        upload_context,
        gigachat4: gigachat4_cfg.as_ref(),
    };
    let endpoints = load_trunk_endpoints(&endpoint_req)?;
    if should_warm {
        advise_active_non_expert_tensors(safetensors, mask);
    }
    if !is_gemma4_lm
        && (retention == PageCacheRetention::EvictAfterUpload || should_evict_page_cache())
        && let Err(err) = safetensors.advise_all(flm_safetensors::Advice::DontNeed)
    {
        tracing::debug!(error = %err, "Advisory DontNeed after lm_head upload returned warning");
    }

    let plans = spec.layers.clone();
    let num_layers = plans.len();
    let layer_params = LayerLoadParams {
        context: upload_context,
        safetensors,
        expert_store: &expert_store,
        hidden,
        eps,
        quant_gs,
        dense_inter,
        moe_inter,
        shared_inter,
        num_experts,
        spec: Some(spec),
        raw_config_json,
        gigachat4: gigachat4_cfg.as_ref(),
    };
    let (layers, arch_ext) =
        load_masked_decoder_layers(&plans, &layer_params, config, mask, retention)?;
    drop(pin_scope);

    let mut effective_config = config.clone();
    if endpoints.tie_mode == LmHeadTieMode::TiedToEmbeddings {
        effective_config.tie_word_embeddings = true;
    }
    let mut model = Model::new(
        Arc::clone(&context),
        effective_config,
        plans,
        endpoints.word_embeddings,
        layers,
        endpoints.norm,
        endpoints.lm_head,
    )
    .with_spec(spec.clone());
    if num_experts > 0 {
        model = model.with_expert_store(Arc::new(expert_store));
    }
    if let Some(cap) = gigachat4_cfg
        .as_ref()
        .and_then(|c| c.final_logit_softcapping)
    {
        model = model.with_final_logit_softcapping(Some(cap));
    }
    let model = layers::ext_dispatch::attach_late_2026_model_extensions(
        model,
        safetensors,
        spec,
        mask,
        (quant_gs, eps),
        upload_context,
        arch_ext,
    )?;
    let model = attach_optional_checkpoint_towers(model, &endpoint_req, num_layers)?
        .with_unrolled_stack_loop(mask)?;
    drop(float_quant_scope);
    tracing::debug!(
        active_layer_weight_bytes = model.active_layer_weight_bytes(),
        "Loaded model decoder layers under ActiveLayerMask"
    );
    Ok(model)
}

/// Load a full `Model` from raw `config.json` bytes and an open [`SafeTensors`] archive without `std::fs`.
///
/// # Errors
/// Returns [`flm_common::Error`] if configuration parsing, architecture resolution, weight validation, or loading fails.
pub fn load_model_from_safetensors(
    config_json_bytes: &[u8],
    safetensors: &Arc<SafeTensors>,
    context: Arc<dyn ComputeDevice>,
) -> Result<Model> {
    load_model_from_safetensors_with_arch(config_json_bytes, safetensors, context, None)
}

/// Load a full `Model` from raw `config.json` bytes, an open [`SafeTensors`] archive, and an optional explicit architecture name.
///
/// # Errors
/// Returns [`flm_common::Error`] if configuration parsing, architecture resolution, weight validation, or loading fails.
pub fn load_model_from_safetensors_with_arch(
    config_json_bytes: &[u8],
    safetensors: &Arc<SafeTensors>,
    context: Arc<dyn ComputeDevice>,
    explicit_arch: Option<&str>,
) -> Result<Model> {
    load_model_from_sources_with_arch(
        config_json_bytes,
        safetensors,
        context,
        explicit_arch,
        &LoadOptions::default(),
    )
}

impl Model {
    /// Construct a `Model` from a [`SafeTensors`] archive and [`ComputeDevice`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if model weight validation or loading fails.
    pub fn from_safetensors(
        config: &ModelConfig,
        safetensors: &Arc<SafeTensors>,
        device: Arc<dyn ComputeDevice>,
    ) -> Result<Self> {
        Self::from_safetensors_sharded(config, safetensors, device)
    }

    /// Construct a `Model` from a sharded or single-shard [`SafeTensors`] archive and [`ComputeDevice`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if model weight validation or loading fails.
    pub fn from_safetensors_sharded(
        config: &ModelConfig,
        safetensors: &Arc<SafeTensors>,
        device: Arc<dyn ComputeDevice>,
    ) -> Result<Self> {
        load_model(device, config, safetensors)
    }

    /// Construct a `Model` from raw `config.json` bytes, a [`SafeTensors`] archive, and a [`ComputeDevice`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if configuration parsing, architecture resolution, or loading fails.
    pub fn from_safetensors_bytes(
        config_json_bytes: &[u8],
        safetensors: &Arc<SafeTensors>,
        device: Arc<dyn ComputeDevice>,
    ) -> Result<Self> {
        load_model_from_safetensors(config_json_bytes, safetensors, device)
    }

    /// Construct a `Model` from a `.gguf` file path (`L144.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if opening the file, architecture resolution, or layer loading fails.
    pub fn from_gguf_file(
        context: Arc<dyn ComputeDevice>,
        path: impl AsRef<Path>,
        explicit_arch: Option<&str>,
    ) -> Result<Self> {
        load_model_from_gguf_file(context, path, explicit_arch)
    }

    /// Construct a `Model` from an open [`flm_safetensors::GgufMappedStore`] (`L144.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if architecture resolution, parameter validation, or layer loading fails.
    pub fn from_gguf_store(
        context: Arc<dyn ComputeDevice>,
        store: &Arc<flm_safetensors::GgufMappedStore>,
        explicit_arch: Option<&str>,
    ) -> Result<Self> {
        load_model_from_gguf_store(context, store, explicit_arch, None)
    }
}

#[cfg(test)]
mod tests;
