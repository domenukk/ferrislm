//! Validates every WGSL template in the crate, pre-compiles default SPIR-V kernels,
//! and generates the typed `shader` and `embedded_spirv` modules (`L153.H.2`).

use std::{fmt::Write as _, fs, path::Path};

use naga::{AddressSpace, ShaderStage, valid};
use wgsl_tmpl::Template;

/// The crate's WGSL kernels, compiled by the kernel registry.
const SHADER_DIR: &str = "shaders";
/// Module generated for [`SHADER_DIR`].
const SHADER_MODULE: &str = "shader";
const EMBEDDED_SPIRV_MODULE: &str = "embedded_spirv.rs";
const PREBAKED_METALLIB_MODULE: &str = "prebaked_metallib";
const METAL_SIMDGROUP_QMM_TEMPLATE: &str = "metal_simdgroup_qmm.tmpl.metal";
const METAL_SIMDGROUP_TILED_ENTRY: &str = "gemm_4bit_simdgroup_tiled_kernel";
const METAL_SIMDGROUP_GATHER_QMM_TEMPLATE: &str = "metal_simdgroup_gather_qmm.tmpl.metal";
const METAL_CSR_SWIGLU_ENTRY: &str = "gather_qmm_csr_swiglu_4bit_simdgroup_kernel";
const METAL_CSR_QMM_ENTRY: &str = "gather_qmm_csr_4bit_simdgroup_kernel";
const METAL_Q4_DECODE_COMMON_INCLUDE: &str = "include/metal_q4_decode_common.tmpl.metal";
const METAL_DECODE_TEMPLATES: [(&str, &str, &str); 5] = [
    (
        "metal_qmv_packed.tmpl.metal",
        "metal_qmv_packed",
        "metal_qmv_packed_kernel",
    ),
    (
        "metal_moe_qmv.tmpl.metal",
        "metal_moe_qmv",
        "metal_moe_qmv_kernel",
    ),
    (
        "metal_kda_decode_fused.tmpl.metal",
        "metal_kda_decode_fused",
        "metal_kda_decode_fused_kernel",
    ),
    (
        "metal_mla_kv_b_lora.tmpl.metal",
        "metal_mla_kv_b_lora",
        "metal_mla_kv_b_lora_kernel",
    ),
    (
        "metal_f32_gemv.tmpl.metal",
        "metal_f32_gemv",
        "metal_f32_gemv_kernel",
    ),
];
const SPIRV_VERSION_MAJOR: u8 = 1;
const SPIRV_VERSION_MINOR: u8 = 3;
const QUANT_GROUP_SIZE_DEFAULT: u32 = 64;
const WORDS_PER_GROUP_DEFAULT: u32 = 8;

const ENABLE_SUBGROUPS_DIRECTIVE: &str = "enable subgroups;";
const ENABLE_SUBGROUPS_SPACES: &str = "                 ";
const ENABLE_PACKED_DOT4_DIRECTIVE: &str = "enable packed_4x8_integer_dot_product;";
const ENABLE_PACKED_DOT4_SPACES: &str = "                                      ";

const PRODUCTION_CAPABILITIES: valid::Capabilities = valid::Capabilities::IMMEDIATES
    .union(valid::Capabilities::SUBGROUP)
    .union(valid::Capabilities::SUBGROUP_BARRIER)
    .union(valid::Capabilities::SHADER_FLOAT16)
    .union(valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32);

struct CompiledSpirvEntry {
    kernel_id: String,
    shader_name: String,
    entry_point: String,
    words_var: String,
    bindings_var: String,
    workgroup_size: [u32; 3],
    push_constant_size: u32,
    is_f16: bool,
    source_fingerprint: u64,
}

fn sanitize_wgsl_for_naga(source: &str) -> String {
    let mut sanitized = source.to_owned();
    while let Some(idx) = sanitized.find(ENABLE_SUBGROUPS_DIRECTIVE) {
        sanitized.replace_range(
            idx..idx.saturating_add(ENABLE_SUBGROUPS_DIRECTIVE.len()),
            ENABLE_SUBGROUPS_SPACES,
        );
    }
    while let Some(idx) = sanitized.find(ENABLE_PACKED_DOT4_DIRECTIVE) {
        sanitized.replace_range(
            idx..idx.saturating_add(ENABLE_PACKED_DOT4_DIRECTIVE.len()),
            ENABLE_PACKED_DOT4_SPACES,
        );
    }
    sanitized
}

fn parse_and_validate_wgsl(source: &str) -> Result<(naga::Module, valid::ModuleInfo), String> {
    let sanitized = sanitize_wgsl_for_naga(source);
    let module = naga::front::wgsl::parse_str(&sanitized).map_err(|e| e.emit_to_string(source))?;
    let mut validator =
        valid::Validator::new(valid::ValidationFlags::all(), PRODUCTION_CAPABILITIES);
    let info = validator
        .validate(&module)
        .map_err(|e| e.emit_to_string(source))?;
    Ok((module, info))
}

fn reflect_binding_type_strs(module: &naga::Module) -> Result<Vec<&'static str>, String> {
    let mut slots: Vec<(u32, &'static str)> = Vec::new();
    for (_, var) in module.global_variables.iter() {
        let Some(resource) = &var.binding else {
            continue;
        };
        if resource.group != 0 {
            return Err(format!("binding group {} is not supported", resource.group));
        }
        let kind_str = match var.space {
            AddressSpace::Storage { access } => {
                if access.contains(naga::StorageAccess::STORE) {
                    "::gpu_compute::layout::BindingType::Storage"
                } else {
                    "::gpu_compute::layout::BindingType::StorageReadOnly"
                }
            }
            AddressSpace::Uniform => "::gpu_compute::layout::BindingType::Uniform",
            AddressSpace::Handle => match &module.types[var.ty].inner {
                naga::TypeInner::Image {
                    dim: naga::ImageDimension::D2,
                    arrayed: false,
                    class: naga::ImageClass::Storage { .. },
                } => "::gpu_compute::layout::BindingType::StorageImage2D",
                naga::TypeInner::Image {
                    dim: naga::ImageDimension::D2,
                    arrayed: false,
                    class: naga::ImageClass::Sampled { multi: false, .. },
                } => "::gpu_compute::layout::BindingType::SampledImage2D",
                naga::TypeInner::Image {
                    dim: naga::ImageDimension::D3,
                    arrayed: false,
                    class: naga::ImageClass::Sampled { multi: false, .. },
                } => "::gpu_compute::layout::BindingType::SampledImage3D",
                naga::TypeInner::Sampler { .. } => "::gpu_compute::layout::BindingType::Sampler",
                other => return Err(format!("unsupported handle type: {other:?}")),
            },
            other => return Err(format!("unsupported address space: {other:?}")),
        };
        slots.push((resource.binding, kind_str));
    }
    slots.sort_unstable_by_key(|(b, _)| *b);
    for (idx, (binding, _)) in slots.iter().enumerate() {
        if usize::try_from(*binding) != Ok(idx) {
            return Err(format!(
                "non-contiguous group 0 bindings at index {idx} (found {binding})"
            ));
        }
    }
    Ok(slots.into_iter().map(|(_, s)| s).collect())
}

fn reflect_push_constant_size(module: &naga::Module) -> u32 {
    let mut total_size = 0u32;
    for (_, var) in module.global_variables.iter() {
        if var.space == AddressSpace::Immediate {
            let ty = &module.types[var.ty];
            let size = match &ty.inner {
                naga::TypeInner::Struct { span, .. } => *span,
                naga::TypeInner::Scalar(scalar) => u32::from(scalar.width),
                naga::TypeInner::Vector { size, scalar } => {
                    let count = match size {
                        naga::VectorSize::Bi => 2u32,
                        naga::VectorSize::Tri => 3u32,
                        naga::VectorSize::Quad => 4u32,
                    };
                    count * u32::from(scalar.width)
                }
                _ => 0,
            };
            total_size = total_size.max(size);
        }
    }
    total_size
}

fn compile_entry_point_to_spirv(
    module: &naga::Module,
    info: &valid::ModuleInfo,
    ep_name: &str,
) -> Result<Vec<u32>, String> {
    let options = naga::back::spv::Options {
        lang_version: (SPIRV_VERSION_MAJOR, SPIRV_VERSION_MINOR),
        flags: naga::back::spv::WriterFlags::empty(),
        zero_initialize_workgroup_memory: naga::back::spv::ZeroInitializeWorkgroupMemoryMode::None,
        force_loop_bounding: false,
        ..Default::default()
    };
    let pipeline_options = naga::back::spv::PipelineOptions {
        shader_stage: ShaderStage::Compute,
        entry_point: ep_name.to_owned(),
    };
    let mut words = naga::back::spv::write_vec(module, info, &options, Some(&pipeline_options))
        .map_err(|e| e.to_string())?;
    let _stripped = wgsl_tmpl::build_support::strip_non_explicit_spirv_array_strides(&mut words);
    Ok(words)
}

fn collect_shaders_recursive(
    dir: &Path,
    out: &mut Vec<(String, String, bool)>,
) -> Result<(), Box<dyn std::error::Error>> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_shaders_recursive(&path, out)?;
        } else if path.is_file()
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".tmpl.wgsl"))
        {
            let stem = path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_suffix(".tmpl.wgsl"))
                .unwrap_or("");
            let content = fs::read_to_string(&path)?;
            let is_fragment = path.components().any(|c| c.as_os_str() == "include");
            out.push((stem.to_owned(), content, is_fragment));
        }
    }
    Ok(())
}

fn write_embedded_spirv_preamble(generated: &mut String) {
    generated
        .push_str("// Auto-generated by flm-ops build.rs (L153.H.2). Do not edit manually.\n\n");
    generated.push_str("/// Pre-compiled SPIR-V kernel metadata.\n");
    generated.push_str("#[derive(Debug, Clone, Copy)]\n");
    generated.push_str("pub struct EmbeddedSpirv {\n");
    generated.push_str("    /// Canonical kernel identifier.\n");
    generated.push_str("    pub kernel_id: &'static str,\n");
    generated.push_str("    /// Shader name identifier.\n");
    generated.push_str("    pub shader_name: &'static str,\n");
    generated.push_str("    /// Entry point name.\n");
    generated.push_str("    pub entry_point: &'static str,\n");
    generated.push_str("    /// Compiled SPIR-V words.\n");
    generated.push_str("    pub words: &'static [u32],\n");
    generated.push_str("    /// Resource binding types.\n");
    generated.push_str("    pub bindings: &'static [::gpu_compute::layout::BindingType],\n");
    generated.push_str("    /// Workgroup size.\n");
    generated.push_str("    pub workgroup_size: [u32; 3],\n");
    generated.push_str("    /// Push constant size in bytes.\n");
    generated.push_str("    pub push_constant_size: u32,\n");
    generated.push_str(
        "    /// `wgsl_tmpl::source_fingerprint` of the expanded Vulkan source it was compiled from.\n",
    );
    generated.push_str("    pub source_fingerprint: u64,\n");
    generated.push_str("}\n\n");
    generated.push_str("impl EmbeddedSpirv {\n");
    generated.push_str("    /// Returns the compiled SPIR-V binary words.\n");
    generated.push_str("    #[must_use]\n");
    generated.push_str("    pub const fn words(&self) -> &'static [u32] { self.words }\n");
    generated.push_str("    /// Returns the resource binding descriptor types.\n");
    generated.push_str("    #[must_use]\n");
    generated.push_str("    pub const fn bindings(&self) -> &'static [::gpu_compute::layout::BindingType] { self.bindings }\n");
    generated.push_str("    /// Returns the compute workgroup size.\n");
    generated.push_str("    #[must_use]\n");
    generated
        .push_str("    pub const fn workgroup_size(&self) -> [u32; 3] { self.workgroup_size }\n");
    generated.push_str("    /// Returns the push constant size in bytes.\n");
    generated.push_str("    #[must_use]\n");
    generated.push_str(
        "    pub const fn push_constant_size(&self) -> u32 { self.push_constant_size }\n",
    );
    generated.push_str("}\n\n");
}

fn point_bool(point: &wgsl_tmpl::header::TestPoint, key: &str) -> bool {
    point.params.get(key).copied() == Some(wgsl_tmpl::ScalarValue::Bool(true))
}

fn point_u32(point: &wgsl_tmpl::header::TestPoint, key: &str) -> Option<u32> {
    match point.params.get(key).copied() {
        Some(wgsl_tmpl::ScalarValue::U32(val)) => Some(val),
        _ => None,
    }
}

fn resolve_quant_kernel_id<'a>(
    name: &'a str,
    ep_name: &str,
    point: &wgsl_tmpl::header::TestPoint,
) -> Option<&'a str> {
    let is_lora = point_bool(point, "ENABLE_LORA_EPILOGUE");
    let with_bias = point_bool(point, "WITH_BIAS");
    let packed_sb = point_bool(point, "PACKED_SB");
    let is_affine8_gemm = point_u32(point, "NIBBLES_PER_WORD") == Some(4);
    let use_q8_1 = point_bool(point, "USE_Q8_1_ACTIVATION");
    let use_texel = point_bool(point, "USE_TEXEL_BUFFER");
    match (name, ep_name) {
        ("dequant", "embed_lookup_4bit_kernel") => Some("embed_lookup_4bit"),
        ("dequant", "dequant_4bit_kernel") => Some("dequant_4bit"),
        ("quantize", _) => Some("quantize_affine4"),
        ("qmv", "qmv_4bit_kernel") if is_lora => Some("qmv_lora_epilogue"),
        ("qmv_packed_lora", "qmv_packed_lora_kernel") => Some("qmv_lora_epilogue"),
        ("qmv", "qmv_4bit_kernel") if use_q8_1 => Some("qmv_4bit_q8_1"),
        ("qmv", "qmv_4bit_kernel") if use_texel => Some("qmv_4bit_texel"),
        ("qmv", "qmv_4bit_kernel") if with_bias => Some("qmv_4bit_bias"),
        ("qmv", "qmv_4bit_kernel") | ("qmv_packed", "qmv_packed_kernel") => Some("qmv_4bit"),
        ("qmv_affine8", "quantize_affine8_kernel") => Some("quantize_affine8"),
        ("qmv_affine8", "dequant_affine8_kernel") => Some("dequant_affine8"),
        ("qmv_affine8", "qmv_affine8_kernel") if with_bias => Some("qmv_affine8_bias"),
        ("qmv_affine8", "qmv_affine8_kernel") => Some("qmv_affine8"),
        ("qmv_affine8_fast", "qmv_affine8_fast_kernel") => Some("qmv_affine8_fast"),
        ("qmv_affine_bits", "qmv_affine_bits_kernel") => Some("qmv_affine_bits"),
        ("qmv_affine_bits", "gather_qmv_affine_bits_kernel") => Some("gather_qmv_affine_bits"),
        ("qmv_affine_bits", "swiglu_down_affine_bits_kernel") => Some("swiglu_down_affine_bits"),
        ("qmv_mxfp4_fp8", "dequant_mxfp4_kernel") => Some("dequant_mxfp4"),
        ("qmv_mxfp4_fp8", "qmv_mxfp4_kernel") => Some("qmv_mxfp4"),
        ("qmv_mxfp4_fp8", "dequant_fp8_e4m3_kernel") => Some("dequant_fp8_e4m3"),
        ("qmv_mxfp4_fp8", "qmv_fp8_e4m3_kernel") => Some("qmv_fp8_e4m3"),
        ("embed_gather", "embed_gather_4bit_kernel") => Some("embed_gather_4bit"),
        ("gemm", "gemm_4bit_tiled_kernel") if is_affine8_gemm => Some("gemm_affine8_tiled"),
        ("gemm", "gemm_4bit_tiled_m16_kernel") if is_affine8_gemm => Some("gemm_affine8_tiled_m16"),
        ("gemm", "gemm_4bit_kernel") if with_bias => Some("gemm_4bit_bias"),
        ("gemm", "gemm_4bit_kernel") => Some("gemm_4bit"),
        ("gemm", "gemm_4bit_tiled_kernel") => Some("gemm_4bit_tiled"),
        ("gemm", "gemm_4bit_tiled_m16_kernel") => Some("gemm_4bit_tiled_m16"),
        ("gemm", "gemm_4bit_tiled_m24_kernel") => Some("gemm_4bit_tiled_m24"),
        ("gemm", "gemm_4bit_tiled_m48_kernel") => Some("gemm_4bit_tiled_m48"),
        ("mmq", "mmq_4bit_kernel") if packed_sb && with_bias => Some("mmq_4bit_packed_bias"),
        ("mmq", "mmq_4bit_kernel") if packed_sb => Some("mmq_4bit_packed"),
        ("mmq", "mmq_4bit_kernel") if with_bias => Some("mmq_4bit_bias"),
        ("mmq", "mmq_4bit_kernel") => Some("mmq_4bit"),
        ("qmm_small_m", "qmm_small_m_4bit_kernel") => Some("qmm_small_m"),
        ("gather_qmm_small_m", "gather_qmm_small_m_4bit_kernel") => Some("gather_qmm_small_m"),
        ("gather_qmm_small_m", "moe_batched_router_topk_kernel") => Some("moe_batched_router_topk"),
        ("gather_qmm_small_m", "moe_csr_combine_residual_kernel") => {
            Some("moe_csr_combine_residual")
        }
        ("moe_csr", "moe_csr_build_buckets_kernel") => Some("moe_csr_build_buckets"),
        ("moe_csr", "gather_qmm_csr_4bit_kernel") => Some("gather_qmm_csr_4bit"),
        ("moe_csr", "gather_qmm_csr_swiglu_4bit_kernel") => Some("gather_qmm_csr_swiglu_4bit"),
        ("moe_csr", "moe_csr_filter_chunk_tiles_kernel") => Some("moe_csr_filter_chunk_tiles"),
        ("gather_qmm_swiglu", "gather_qmm_swiglu_kernel") => Some("gather_qmm_swiglu"),
        ("rmsnorm_qmv", "rmsnorm_qmv_kernel") if is_lora => Some("rmsnorm_qmv_lora_epilogue"),
        ("rmsnorm_qmv", "rmsnorm_qmv_kernel")
        | ("rmsnorm_qmv_packed", "rmsnorm_qmv_packed_kernel") => Some("rmsnorm_qmv"),
        ("gather_qmv", _) => Some("gather_qmv_4bit"),
        ("gather_qmv_mr16", _) => Some("gather_qmv_4bit_mr16"),
        ("swiglu_down_proj", _) => Some("swiglu_down_proj"),
        ("swiglu_down_proj_mr16", _) => Some("swiglu_down_proj_mr16"),
        ("swiglu_down_dense_inplace" | "swiglu_down_packed", _) => {
            Some("swiglu_down_proj_dense_inplace")
        }
        ("moe_affine8", "gather_qmv_affine8_kernel") => Some("gather_qmv_affine8"),
        ("moe_affine8", "swiglu_down_proj_affine8_kernel") => Some("swiglu_down_proj_affine8"),
        ("moe_kquant", "gather_qmv_kquant_kernel") => Some("gather_qmv_kquant"),
        ("moe_kquant", "swiglu_down_proj_kquant_kernel") => Some("swiglu_down_proj_kquant"),
        ("moe_mxfp4", "gather_qmv_mxfp4_kernel") if point_bool(point, "HAS_BIAS") => {
            Some("gather_qmv_mxfp4_bias")
        }
        ("moe_mxfp4", "gather_qmv_mxfp4_kernel") => Some("gather_qmv_mxfp4"),
        ("moe_mxfp4", "swiglu_down_proj_mxfp4_kernel") if point_bool(point, "HAS_BIAS") => {
            Some("swiglu_down_proj_mxfp4_bias")
        }
        ("moe_mxfp4", "swiglu_down_proj_mxfp4_kernel") => Some("swiglu_down_proj_mxfp4"),
        ("moe_expert_lora", "moe_lora_gather_down_kernel") => Some("moe_lora_gather_down"),
        ("moe_expert_lora", "moe_lora_gather_up_add_kernel") => Some("moe_lora_gather_up_add"),
        ("gemv_lora", "gemv_lora_a_kernel") => Some("gemv_lora_a"),
        ("gemv_lora", "gemv_lora_b_add_kernel") => Some("gemv_lora_b_add"),
        ("lora_down_batch", _) => Some("lora_down_batch"),
        _ => None,
    }
}

fn resolve_kernel_id<'a>(
    name: &'a str,
    ep_name: &str,
    point: &wgsl_tmpl::header::TestPoint,
) -> &'a str {
    if let Some(kid) = resolve_quant_kernel_id(name, ep_name, point) {
        return kid;
    }
    let is_one_plus = point_bool(point, "ONE_PLUS_WEIGHT");
    let is_fused = point_bool(point, "FUSED_ROUTER");
    let is_clip_guard = point_bool(point, "CLIP_NAN_GUARD");
    let with_mask = point_bool(point, "WITH_MASK");
    let is_bicubic = point_bool(point, "BICUBIC");
    let temporal = point_u32(point, "TEMPORAL").unwrap_or(1);
    let is_mean_reduce = point_u32(point, "REDUCE") == Some(1);
    let custom_freqs = point_bool(point, "CUSTOM_FREQS");
    let rope_mode_non_zero = point_u32(point, "ROPE_MODE").is_some_and(|m| m != 0);

    match (name, ep_name) {
        ("elementwise", "silu_kernel") => "silu",
        ("elementwise", "add_kernel") => "add",
        ("elementwise", "gelu_erf_kernel") => "gelu_erf",
        ("elementwise", "gelu_tanh_kernel") => "gelu_tanh",
        ("elementwise", "clip_nan_guard_inplace_kernel") => "clip_nan_guard_inplace",
        ("elementwise", "clip_nan_guard_kernel") if is_clip_guard => "clip_nan_guard",
        ("elementwise", "clip_nan_guard_kernel") => "clip_nan_guard_no_counter",
        ("elementwise", "gate_head_kernel") => "gate_head",
        ("norm", "rmsnorm_inplace_kernel") => "rmsnorm_inplace",
        ("norm", "rmsnorm_kernel") if is_one_plus => "rmsnorm_gemma",
        ("norm", "rmsnorm_kernel") => "rmsnorm",
        ("norm", "layernorm_kernel") => "layernorm",
        ("norm_gated", _) => "rmsnorm_gated",
        ("norm_lowrank_gated", "norm_lowrank_gated_kernel") => "norm_lowrank_gated",
        ("gigachat_ops", "clamped_swiglu_kernel") => "clamped_swiglu",
        ("gigachat_ops", "clamp_gate_up_kernel") => "clamp_gate_up",
        ("gigachat_ops", "mul_sigmoid_kernel") => "mul_sigmoid",
        ("gigachat_ops", "mhc_stream_mix_kernel") => "mhc_stream_mix",
        ("gigachat_ops", "oai_swiglu_kernel") => "oai_swiglu",
        ("gigachat_ops", "add_routed_expert_bias_kernel") => "add_routed_expert_bias",
        ("kv_precision_attn", "mla_decode_absorbed_bf16_kernel") => "mla_decode_absorbed_bf16",
        ("kv_precision_attn", "mla_decode_absorbed_fp8_e4m3_kernel") => {
            "mla_decode_absorbed_fp8_e4m3"
        }
        ("kv_precision_attn", "gqa_decode_bf16_kernel") if point_bool(point, "HAS_SINKS") => {
            "gqa_decode_bf16_sinks"
        }
        ("kv_precision_attn", "gqa_decode_bf16_kernel") => "gqa_decode_bf16",
        ("kv_precision_attn", "gqa_decode_fp8_e4m3_kernel") if point_bool(point, "HAS_SINKS") => {
            "gqa_decode_fp8_e4m3_sinks"
        }
        ("kv_precision_attn", "gqa_decode_fp8_e4m3_kernel") => "gqa_decode_fp8_e4m3",
        ("kv_precision_attn", "gqa_prefill_chunk_bf16_kernel")
            if point_bool(point, "HAS_SINKS") =>
        {
            "gqa_prefill_chunk_bf16_sinks"
        }
        ("kv_precision_attn", "gqa_prefill_chunk_bf16_kernel") => "gqa_prefill_chunk_bf16",
        ("kv_precision_attn", "gqa_prefill_chunk_fp8_e4m3_kernel")
            if point_bool(point, "HAS_SINKS") =>
        {
            "gqa_prefill_chunk_fp8_e4m3_sinks"
        }
        ("kv_precision_attn", "gqa_prefill_chunk_fp8_e4m3_kernel") => "gqa_prefill_chunk_fp8_e4m3",
        ("fused_add_rms_norm", _) => "fused_add_rms_norm",
        ("argmax", _) if with_mask => "argmax_masked",
        ("argmax", _) => "argmax",
        ("argmax_stage1", _) => "argmax_stage1_f32",
        ("argmax_stage2", _) if point_bool(point, "RING_OUTPUT") => "sample_reduce_stage2_f32",
        ("argmax_stage2", _) => "argmax_stage2_f32",
        ("kda_decode_fused", _) if point_bool(point, "FUSED_PROLOGUE") => "kda_decode_fused_f32",
        ("kda_decode_fused", _) => "kda_recurrent_8warp_f32",
        ("image_patchify", _) if is_bicubic && temporal == 2 => "image_patchify_video_bicubic",
        ("image_patchify", _) if is_bicubic => "image_patchify_bicubic",
        ("image_patchify", _) => "image_patchify_bilinear",
        ("pixel_unshuffle", _) if is_mean_reduce => "pixel_unshuffle_mean",
        ("pixel_unshuffle", _) => "pixel_unshuffle",
        ("moe", "router_sigmoid_group_kernel") if is_fused => "fused_moe_router",
        ("moe", "router_sigmoid_group_kernel") => "moe_router",
        ("moe", "router_gemv_logits_kernel") => "router_gemv_logits",
        ("moe", "router_topk_group_select_kernel") => "router_topk_group_select",
        ("moe", "router_softmax_topk_kernel") => "softmax_topk",
        ("moe_combine", _) => "moe_combine",
        ("moe_combine_residual", _) => "moe_combine_residual",
        ("sort_by_expert", "scatter_unsort_kernel" | "unsort") => "unsort",
        ("sort_by_expert", _) => "sort_by_expert",
        ("rope", "rope_interleaved_kernel") if custom_freqs => "rope_interleaved_custom",
        ("rope", "rope_neox_kernel") if custom_freqs => "rope_neox_custom",
        ("rope", "rope_interleaved_kernel") if rope_mode_non_zero => "mrope_interleaved",
        ("rope", "rope_neox_kernel") if rope_mode_non_zero => "mrope_neox",
        ("rope", "rope_interleaved_kernel") => "rope_interleaved",
        ("rope", "rope_neox_kernel") => "rope_neox",
        ("mla", "mla_decode_kernel") => "mla_decode",
        ("mla", "mla_decode_dsa_kernel") => "mla_decode_dsa",
        ("mla", "mla_prefill_kernel") => "mla_prefill",
        ("mla", "mla_absorb_q_kernel") => "mla_absorb_q",
        ("mla_decode_q4", "mla_decode_q4_kernel") => "mla_decode_q4",
        ("mla_decode_q4", "mla_decode_dsa_q4_kernel") => "mla_decode_dsa_q4",
        ("mla_decode_q4", "mla_absorb_q_q4_kernel") => "mla_absorb_q_q4",
        ("mla_decode_reduce_q4", "mla_decode_reduce_q4_kernel") => "mla_decode_reduce_q4",
        ("mla_prefill_absorbed", "mla_prefill_absorbed_q4_kernel") => "mla_prefill_absorbed_q4",
        ("mla_prefill_absorbed", "mla_prefill_absorbed_kernel") => "mla_prefill_absorbed",
        ("mla_prefill_absorbed", "kv_b_proj_kernel") => "kv_b_proj",
        ("mla_prefill_absorbed", "mla_prefill_expanded_kernel") => "mla_prefill_expanded",
        ("attention_gqa", "gqa_decode_kernel") if point_bool(point, "HAS_SINKS") => {
            "gqa_decode_sinks"
        }
        ("attention_gqa", "gqa_decode_kernel") => "gqa_decode",
        ("attention_gqa", "gqa_prefill_kernel") if point_bool(point, "HAS_SINKS") => {
            "gqa_prefill_sinks"
        }
        ("attention_gqa", "gqa_prefill_kernel") => "gqa_prefill",
        ("attention_gqa", "gqa_prefill_chunk_kernel") if point_bool(point, "HAS_SINKS") => {
            "gqa_prefill_chunk_sinks"
        }
        ("attention_gqa", "gqa_prefill_chunk_kernel") => "gqa_prefill_chunk",
        ("conv", "short_conv1d_decode_kernel") => "short_conv1d_decode",
        ("conv", "short_conv1d_prefill_kernel") => "short_conv1d_prefill",
        ("sample_reduce", _) => "sample_reduce",
        ("router_resolve_slots", _) => "router_resolve_slots",
        ("stochastic_sample", _) => "stochastic_sample",
        ("kda", "kda_chunk_kernel") | ("kda_chunkwise_wy", _) => "kda_chunk",
        ("kda", "kda_chunk_rows_kernel") => "kda_chunk_rows",
        ("kda", _) => "kda_recurrent",
        ("kda_recurrent_rmsnorm_gated", _) => "kda_recurrent_rmsnorm_gated",
        ("kda_prologue_fused", _) => "kda_prologue_fused",
        ("kda_norm_qk", _) => "kda_norm_qk",
        ("kda_gating", _) => "kda_gating",
        ("kv_cache_write", "main") => "kv_cache_write_f32",
        ("scale_softcap", "unary_scale_softcap_kernel") => "scale_softcap_f32",
        ("scale_softcap", "binary_add_scale_kernel") => "add_scale_f32",
        ("ple_geglu_strided", "ple_geglu_strided_kernel") => "ple_geglu_strided_f32",
        ("vit_rope_2d", "vit_rope_2d_main") => "vit_rope_2d_general",
        ("multimodal_bridges", "mel_frame_norm_main") => "multimodal_mel_frame_norm",
        ("multimodal_bridges", "generic_vision_ln_main") => "generic_vision_layernorm",
        ("multimodal_bridges", "generic_vision_act_main") => "generic_vision_act",
        ("multimodal_bridges", "generic_unshuffle_2d_main") => "generic_spatial_unshuffle_2d",
        ("multimodal_bridges", "generic_avg_pool_2d_main") => "generic_avg_pool_2d",
        ("multimodal_bridges", "generic_resampler_attn_main") => "generic_resampler_cross_attn",
        ("recurrent_mamba2_kda", "mamba2_conv_silu_main") => "mamba2_conv_silu_step",
        ("recurrent_mamba2_kda", "mamba2_dt_softplus_main") => "mamba2_dt_softplus_step",
        ("recurrent_mamba2_kda", "mamba2_ssd_step_main") => "mamba2_ssd_single_step",
        ("recurrent_mamba2_kda", "kda_trait_gating_main") => "kda_trait_gating_step",
        ("recurrent_mamba2_kda", "kda_trait_recurrent_main") => "kda_trait_recurrent_step",
        ("recurrent_rwkv7", "rwkv7_token_shift_main") => "rwkv7_token_shift_step",
        ("recurrent_rwkv7", "rwkv7_wkv_step_main") => "rwkv7_wkv_single_step",
        ("recurrent_rwkv7", "rwkv7_relu_sq_main") => "rwkv7_relu_sq_step",
        ("recurrent_rwkv7", "rwkv7_cm_finalize_main") => "rwkv7_cm_finalize_step",
        ("inkling_moe_nvfp4", "inkling_moe_nvfp4_kernel") if point_bool(point, "IS_SITU_DOWN") => {
            "inkling_moe_nvfp4_situ_down"
        }
        ("inkling_moe_nvfp4", "inkling_moe_nvfp4_kernel") => "inkling_moe_nvfp4",
        ("inkling_loop_ops", "inkling_f32_gemv_kernel") => "inkling_f32_gemv",
        ("inkling_loop_ops", "inkling_rmsnorm_rows_kernel") => "inkling_rmsnorm_rows",
        ("inkling_loop_ops", "inkling_mix_states_kernel") => "inkling_mix_states",
        ("inkling_loop_ops", "inkling_ctrl_apply_kernel") => "inkling_ctrl_apply",
        ("inkling_loop_ops", "inkling_sconv_step_kernel") => "inkling_sconv_step",
        ("inkling_loop_ops", "inkling_qk_clip_scale_kernel") => "inkling_qk_clip_scale",
        ("inkling_loop_ops", "inkling_router_sigmoid_topk_kernel") => "inkling_router_sigmoid_topk",
        ("inkling_loop_ops", "inkling_situ_act_kernel") => "inkling_situ_act",
        ("inkling_loop_ops", "inkling_moe_combine_kernel") => "inkling_moe_combine",
        ("inkling_loop_ops", "inkling_sigmoid_gate_mul_kernel") => "inkling_sigmoid_gate_mul",
        ("inkling_loop_ops", "inkling_logit_softcap_kernel") => "inkling_logit_softcap",
        ("inkling_nope_attn", "inkling_kv_append_f32_kernel") => "inkling_kv_append_f32",
        ("inkling_nope_attn", "inkling_nope_attn_f32_kernel") => "inkling_nope_attn_f32",
        ("inkling_nope_attn_wht_kv4", "inkling_nope_attn_wht_kv4_kernel") => {
            "inkling_nope_attn_wht_kv4"
        }
        ("hadamard_rotate", "hadamard_rotate_kernel") => "hadamard_rotate",
        ("bonsai_q2_0", "bonsai_qmv_kernel") => "bonsai_qmv",
        ("bonsai_q2_0", "bonsai_dequant_kernel") => "bonsai_dequant",
        (other, _) => other,
    }
}

fn should_embed_spirv_shader(name: &str) -> bool {
    name != "attention_gqa_coopmat"
}

fn expand_shader_points(
    name: &str,
    header: &wgsl_tmpl::Header,
) -> Vec<wgsl_tmpl::header::TestPoint> {
    if header.test_matrix.is_empty() {
        return vec![wgsl_tmpl::header::TestPoint::default()];
    }
    let mut points = header.test_matrix.clone();
    if matches!(
        name,
        "qmv" | "gather_qmv" | "rmsnorm_qmv" | "swiglu_down_proj" | "qmv_affine8"
    ) {
        for point in &header.test_matrix {
            let is_f32 = point.types.get("Scalar") == Some(&wgsl_tmpl::WgslType::F32);
            let is_wg32 = point_u32(point, "WORKGROUP_SIZE") == Some(32);
            let is_sg = point_bool(point, "SUBGROUP");
            if is_f32 && is_wg32 && is_sg {
                let mut wg16_point = point.clone();
                wg16_point
                    .params
                    .insert("WORKGROUP_SIZE".to_owned(), wgsl_tmpl::ScalarValue::U32(16));
                points.push(wg16_point);
            }
        }
    }
    if matches!(
        name,
        "kda_recurrent_rmsnorm_gated" | "kda" | "mla" | "mla_decode_splitk"
    ) {
        for point in &header.test_matrix {
            for sg in [false, true] {
                let mut sg_point = point.clone();
                sg_point
                    .params
                    .insert("SUBGROUP".to_owned(), wgsl_tmpl::ScalarValue::Bool(sg));
                points.push(sg_point);
            }
        }
    }
    if name == "mla_decode_q4" {
        for point in &header.test_matrix {
            for dsa in [false, true] {
                for ind in [false, true] {
                    if dsa && ind {
                        continue;
                    }
                    let mut p = point.clone();
                    p.params
                        .insert("DSA_INDEXED".to_owned(), wgsl_tmpl::ScalarValue::Bool(dsa));
                    p.params
                        .insert("INDIRECT_POS".to_owned(), wgsl_tmpl::ScalarValue::Bool(ind));
                    points.push(p);
                }
            }
        }
    }
    if name == "mla_decode_reduce_q4" {
        for point in &header.test_matrix {
            for sg in [false, true] {
                let mut p = point.clone();
                p.params
                    .insert("SUBGROUP".to_owned(), wgsl_tmpl::ScalarValue::Bool(sg));
                points.push(p);
            }
        }
    }
    points
}

fn compile_shader_point(
    name: &str,
    content: &str,
    all_shaders: &[(String, String, bool)],
    point: &wgsl_tmpl::header::TestPoint,
    generated: &mut String,
    compiled_entries: &mut Vec<CompiledSpirvEntry>,
    counter: &mut usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let leaked_content: &'static str = Box::leak(content.to_owned().into_boxed_str());
    let mut tpl = Template::new(leaked_content);
    for (other_name, other_src, _) in all_shaders {
        if other_name != name {
            tpl = tpl.include(other_name.clone(), other_src.clone());
        }
    }
    tpl = tpl.bind_test_point(point);

    if name == "qmv"
        || name == "gather_qmv"
        || name == "rmsnorm_qmv"
        || name == "swiglu_down_proj"
        || name == "quantize"
    {
        tpl = tpl
            .define_u32("QUANT_GROUP_SIZE", QUANT_GROUP_SIZE_DEFAULT)
            .define_u32("WORDS_PER_GROUP", WORDS_PER_GROUP_DEFAULT);
    } else if name == "dequant" || name == "embed_gather" || name == "gemm" {
        tpl = tpl.define_u32("QUANT_GROUP_SIZE", QUANT_GROUP_SIZE_DEFAULT);
    } else if name == "qmv_affine8" {
        tpl = tpl
            .define_u32("QUANT_GROUP_SIZE", QUANT_GROUP_SIZE_DEFAULT)
            .define_u32("WORDS_PER_GROUP", 16);
    }
    let is_f16 = point.types.get("Scalar") == Some(&wgsl_tmpl::WgslType::F16);
    let is_clip_guard = point_bool(point, "CLIP_NAN_GUARD");
    let is_in_place = point_bool(point, "IN_PLACE");

    let expanded = tpl
        .expand_for(wgsl_tmpl::TargetDialect::Vulkan)
        .map_err(|err| format!("failed to expand shader `{name}` ({point:?}): {err}"))?;
    let expanded_source = expanded.into_string();
    let source_fingerprint = wgsl_tmpl::source_fingerprint(&expanded_source);

    let (module, info) = parse_and_validate_wgsl(&expanded_source)
        .map_err(|err| format!("failed to validate shader `{name}` ({point:?}): {err}"))?;
    if point_bool(point, "USE_TEXEL_BUFFER") {
        return Ok(());
    }
    let binding_strs = reflect_binding_type_strs(&module)
        .map_err(|err| format!("failed to reflect bindings for `{name}` ({point:?}): {err}"))?;

    let push_constant_size = reflect_push_constant_size(&module);
    for ep in &module.entry_points {
        if ep.stage != ShaderStage::Compute {
            continue;
        }
        let ep_name = ep.name.as_str();
        if name == "elementwise" {
            if is_in_place {
                if ep_name != "clip_nan_guard_inplace_kernel" {
                    continue;
                }
            } else if (ep_name == "clip_nan_guard_kernel") != is_clip_guard {
                continue;
            }
        }
        if name == "gemm" {
            let is_affine8_point = point_u32(point, "NIBBLES_PER_WORD") == Some(4);
            if is_affine8_point {
                if !matches!(
                    ep_name,
                    "gemm_4bit_tiled_kernel" | "gemm_4bit_tiled_m16_kernel"
                ) {
                    continue;
                }
            } else if matches!(
                ep_name,
                "gemm_4bit_tiled_kernel"
                    | "gemm_4bit_tiled_m16_kernel"
                    | "gemm_4bit_tiled_m24_kernel"
                    | "gemm_4bit_tiled_m48_kernel"
            ) && !point_bool(point, "PACKED_SB")
            {
                continue;
            }
        }
        let kernel_id = resolve_kernel_id(name, ep_name, point);
        if compiled_entries.iter().any(|e| {
            e.kernel_id == kernel_id
                && e.entry_point == ep_name
                && e.source_fingerprint == source_fingerprint
        }) {
            continue;
        }
        let words = compile_entry_point_to_spirv(&module, &info, ep_name).map_err(|err| {
            format!(
                "failed to compile SPIR-V for shader `{name}` entry point `{ep_name}` ({point:?}): {err}"
            )
        })?;
        let words_var = format!("SPIRV_WORDS_{}", *counter);
        let bindings_var = format!("BINDINGS_{}", *counter);
        *counter += 1;

        let formatted_words: Vec<String> = words
            .iter()
            .map(|&w| format!("0x{:04X}_{:04X}", w >> 16, w & 0xFFFF))
            .collect();
        writeln!(
            generated,
            "static {words_var}: &[u32] = &[{}];",
            formatted_words.join(", ")
        )?;
        writeln!(
            generated,
            "static {bindings_var}: &[::gpu_compute::layout::BindingType] = &[{}];\n",
            binding_strs.join(", ")
        )?;

        compiled_entries.push(CompiledSpirvEntry {
            kernel_id: kernel_id.to_owned(),
            shader_name: name.to_owned(),
            entry_point: ep_name.to_owned(),
            words_var,
            bindings_var,
            workgroup_size: ep.workgroup_size,
            push_constant_size,
            is_f16,
            source_fingerprint,
        });
    }
    Ok(())
}

fn write_embedded_spirv_table(
    generated: &mut String,
    compiled_entries: &[CompiledSpirvEntry],
) -> Result<(), Box<dyn std::error::Error>> {
    generated.push_str("/// Pre-compiled default embedded SPIR-V kernels.\n");
    generated.push_str("pub(crate) static DEFAULT_EMBEDDED_SPIRV: &[EmbeddedSpirv] = &[\n");
    for entry in compiled_entries {
        let kid = &entry.kernel_id;
        let name = &entry.shader_name;
        let ep = &entry.entry_point;
        let words_var = &entry.words_var;
        let bindings_var = &entry.bindings_var;
        let wg = &entry.workgroup_size;
        let push_size = entry.push_constant_size;
        let fp = entry.source_fingerprint;
        let fingerprint = format!(
            "0x{:04X}_{:04X}_{:04X}_{:04X}",
            (fp >> 48) & 0xFFFF,
            (fp >> 32) & 0xFFFF,
            (fp >> 16) & 0xFFFF,
            fp & 0xFFFF
        );
        writeln!(
            generated,
            "    EmbeddedSpirv {{\n        kernel_id: {kid:?},\n        shader_name: {name:?},\n        entry_point: {ep:?},\n        words: {words_var},\n        bindings: {bindings_var},\n        workgroup_size: {wg:?},\n        push_constant_size: {push_size},\n        source_fingerprint: {fingerprint},\n    }},"
        )?;
    }
    generated.push_str("];\n\n");

    generated.push_str(
        "/// Look up pre-compiled SPIR-V for exactly the specialization with `source_fingerprint`.\n\
///\n\
/// Matching on kernel id / entry point alone is unsound: one shader has many specializations\n\
/// (subgroup vs. shared-memory reductions, workgroup sizes, quant group sizes), and only the\n\
/// one whose expanded source matches may be substituted for the runtime template.\n\
#[must_use]\n\
pub fn lookup_embedded_spirv_exact(\n\
    id: &str,\n\
    entry_point: &str,\n\
    source_fingerprint: u64,\n\
) -> Option<&'static EmbeddedSpirv> {\n\
    DEFAULT_EMBEDDED_SPIRV.iter().find(|spv| {\n\
        spv.source_fingerprint == source_fingerprint\n\
            && (spv.kernel_id == id || spv.shader_name == id)\n\
            && (spv.entry_point == entry_point || entry_point.is_empty())\n\
    })\n\
}\n",
    );
    Ok(())
}

fn has_spirv_feature() -> bool {
    std::env::var_os("CARGO_FEATURE_VULKAN").is_some()
        || std::env::var_os("CARGO_FEATURE_SPIRV").is_some()
}

fn has_gpu_backend_feature() -> bool {
    has_spirv_feature() || std::env::var_os("CARGO_FEATURE_WGPU").is_some()
}

fn emit_embedded_spirv(
    shaders_dir: &Path,
    out_dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut generated = String::new();
    write_embedded_spirv_preamble(&mut generated);

    // Embedded SPIR-V is only dispatched when `ComputeDevice::supports_spirv()` is true
    // (direct Vulkan or external SPIR-V `ComputeDevice`). Skip compiling and embedding SPIR-V
    // bytes for CPU-only and `wgpu`-only builds (including `wasm32` WebGPU).
    if !has_spirv_feature() {
        write_embedded_spirv_table(&mut generated, &[])?;
        let dest_path = out_dir.join(EMBEDDED_SPIRV_MODULE);
        fs::write(&dest_path, generated)?;
        return Ok(());
    }

    let mut all_shaders = Vec::new();
    collect_shaders_recursive(shaders_dir, &mut all_shaders)?;
    all_shaders.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    let mut compiled_entries = Vec::new();
    let mut counter = 0usize;

    let mut known: std::collections::BTreeMap<String, wgsl_tmpl::Header> =
        std::collections::BTreeMap::new();
    for (name, content, _) in &all_shaders {
        match wgsl_tmpl::Header::parse_with_known(name, content, &known) {
            Ok(hdr) => {
                known.insert(name.clone(), hdr);
            }
            Err(err) => {
                println!("cargo:warning=Failed to parse shader header for {name}: {err}");
            }
        }
    }

    for (name, content, is_fragment) in &all_shaders {
        if *is_fragment || !should_embed_spirv_shader(name) {
            continue;
        }
        let Some(header) = known.get(name) else {
            continue;
        };
        let points = expand_shader_points(name, header);
        for point in &points {
            compile_shader_point(
                name,
                content,
                &all_shaders,
                point,
                &mut generated,
                &mut compiled_entries,
                &mut counter,
            )?;
        }
    }

    // Sort f32 specializations before f16 specializations so default registry matches f32.
    compiled_entries.sort_by_key(|e| e.is_f16);
    write_embedded_spirv_table(&mut generated, &compiled_entries)?;

    let dest_path = out_dir.join(EMBEDDED_SPIRV_MODULE);
    fs::write(&dest_path, generated)?;
    Ok(())
}

fn target_apple_sdk_from_cargo_env() -> Option<wgsl_tmpl::build_support::AppleSdk> {
    let target_os = match std::env::var("CARGO_CFG_TARGET_OS") {
        Ok(value) => value,
        Err(_err) => return None,
    };
    match target_os.as_str() {
        "macos" => Some(wgsl_tmpl::build_support::AppleSdk::MacOs),
        "ios" => {
            if matches!(std::env::var("CARGO_CFG_TARGET_ABI").as_deref(), Ok("sim")) {
                Some(wgsl_tmpl::build_support::AppleSdk::IPhoneSimulator)
            } else {
                Some(wgsl_tmpl::build_support::AppleSdk::IPhoneOs)
            }
        }
        _ => None,
    }
}

fn prebake_or_fallback_metallib(
    variant_name: &str,
    msl_source: &str,
    target_sdk: Option<wgsl_tmpl::build_support::AppleSdk>,
    out_dir: &Path,
) -> Result<wgsl_tmpl::build_support::MetallibPrebakeOutcome, Box<dyn std::error::Error>> {
    if let Some(sdk) = target_sdk
        && has_gpu_backend_feature()
    {
        let config = wgsl_tmpl::build_support::MetallibCompileConfig {
            sdk,
            ..wgsl_tmpl::build_support::MetallibCompileConfig::default()
        };
        Ok(wgsl_tmpl::build_support::prebake_metallib_source(
            variant_name,
            msl_source,
            config,
            out_dir,
        )?)
    } else {
        Ok(
            wgsl_tmpl::build_support::MetallibPrebakeOutcome::FallbackMsl {
                reason: "offline .metallib pre-bake skipped for CPU-only or non-Apple Cargo target"
                    .to_owned(),
                msl_source: msl_source.to_owned(),
                source_fingerprint: wgsl_tmpl::source_fingerprint(msl_source),
            },
        )
    }
}

fn emit_prebaked_metallib(
    shaders_dir: &Path,
    out_dir: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let tmpl_path = shaders_dir.join(METAL_SIMDGROUP_QMM_TEMPLATE);
    let content = fs::read_to_string(&tmpl_path)?;
    let header = wgsl_tmpl::Header::parse(METAL_SIMDGROUP_QMM_TEMPLATE, &content)?;
    let target_sdk = target_apple_sdk_from_cargo_env();

    let mut owned: Vec<(
        String,
        &'static str,
        wgsl_tmpl::build_support::MetallibPrebakeOutcome,
    )> = Vec::new();
    for (idx, point) in header.test_matrix.iter().enumerate() {
        let expanded = Template::new(content.clone())
            .bind_test_point(point)
            .expand_for(wgsl_tmpl::TargetDialect::Msl)
            .map_err(|err| {
                format!("failed to expand `{METAL_SIMDGROUP_QMM_TEMPLATE}` point {idx}: {err}")
            })?;
        let variant_name = format!("metal_simdgroup_qmm_p{idx}");
        let outcome =
            prebake_or_fallback_metallib(&variant_name, expanded.as_str(), target_sdk, out_dir)?;
        owned.push((variant_name, METAL_SIMDGROUP_TILED_ENTRY, outcome));
    }

    let gather_path = shaders_dir.join(METAL_SIMDGROUP_GATHER_QMM_TEMPLATE);
    let gather_content = fs::read_to_string(&gather_path)?;
    let gather_header =
        wgsl_tmpl::Header::parse(METAL_SIMDGROUP_GATHER_QMM_TEMPLATE, &gather_content)?;
    for (idx, point) in gather_header.test_matrix.iter().enumerate() {
        let expanded = Template::new(gather_content.clone())
            .bind_test_point(point)
            .expand_for(wgsl_tmpl::TargetDialect::Msl)
            .map_err(|err| {
                format!(
                    "failed to expand `{METAL_SIMDGROUP_GATHER_QMM_TEMPLATE}` point {idx}: {err}"
                )
            })?;
        let entry_name = if point_bool(point, "FUSED_SWIGLU") {
            METAL_CSR_SWIGLU_ENTRY
        } else {
            METAL_CSR_QMM_ENTRY
        };
        let variant_name = format!("metal_simdgroup_gather_qmm_p{idx}");
        let outcome =
            prebake_or_fallback_metallib(&variant_name, expanded.as_str(), target_sdk, out_dir)?;
        owned.push((variant_name, entry_name, outcome));
    }

    let q4_common_src = fs::read_to_string(shaders_dir.join(METAL_Q4_DECODE_COMMON_INCLUDE))?;
    for (file_name, stem, entry_name) in METAL_DECODE_TEMPLATES {
        let path = shaders_dir.join(file_name);
        let src = fs::read_to_string(&path)?;
        let hdr = wgsl_tmpl::Header::parse(file_name, &src)?;
        for (idx, point) in hdr.test_matrix.iter().enumerate() {
            let expanded = Template::new(src.clone())
                .include("metal_q4_decode_common", q4_common_src.clone())
                .bind_test_point(point)
                .expand_for(wgsl_tmpl::TargetDialect::Msl)
                .map_err(|err| format!("failed to expand `{file_name}` point {idx}: {err}"))?;
            let variant_name = format!("{stem}_p{idx}");
            let outcome = prebake_or_fallback_metallib(
                &variant_name,
                expanded.as_str(),
                target_sdk,
                out_dir,
            )?;
            owned.push((variant_name, entry_name, outcome));
        }
    }

    let entries: Vec<(
        &str,
        &str,
        &wgsl_tmpl::build_support::MetallibPrebakeOutcome,
    )> = owned
        .iter()
        .map(|(name, entry, outcome)| (name.as_str(), *entry, outcome))
        .collect();
    let generated_path = wgsl_tmpl::build_support::emit_prebaked_metallib_module(
        PREBAKED_METALLIB_MODULE,
        &entries,
        out_dir,
    )?;
    // Insert 4-digit hex separators (`0xXXXX_XXXX_XXXX_XXXX_u64`) for pedantic `clippy::unreadable_literal`.
    let raw_rs = fs::read_to_string(&generated_path)?;
    let mut formatted_rs = String::with_capacity(raw_rs.len().saturating_add(64));
    for line in raw_rs.split_inclusive('\n') {
        if let Some((prefix, rest)) = line.split_once("source_fingerprint: 0x")
            && let Some((hex, suffix)) = rest.split_once("u64,")
            && hex.len() == 16
        {
            write!(
                formatted_rs,
                "{prefix}source_fingerprint: 0x{}_{}_{}_{}_u64,{suffix}",
                &hex[0..4],
                &hex[4..8],
                &hex[8..12],
                &hex[12..16],
            )?;
        } else {
            formatted_rs.push_str(line);
        }
    }
    if formatted_rs != raw_rs {
        fs::write(&generated_path, formatted_rs)?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_dir_str = std::env::var("OUT_DIR")?;
    let out_dir = Path::new(&out_dir_str);
    wgsl_tmpl::build_support::embed_shader_dir(SHADER_DIR, SHADER_MODULE)?;
    emit_embedded_spirv(Path::new(SHADER_DIR), out_dir)?;
    emit_prebaked_metallib(Path::new(SHADER_DIR), out_dir)?;
    Ok(())
}
