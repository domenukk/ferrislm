#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub mod build_support;
pub mod header;
pub mod names;
pub mod param;

mod cache;
mod codegen;
mod comment;
mod compiled;
mod condition;
mod dialect;
mod directive;
mod error;
mod features;
mod include_binding;
mod key;
mod padded;
mod placeholder;
pub(crate) mod reflect;
mod scope;
mod synth;
mod template;
mod validate;
mod walk;
mod wesl;

#[cfg(not(target_arch = "wasm32"))]
pub use crate::cache::{
    DEFAULT_RELOAD_CACHE_CAPACITY, ReloadCache, ReloadCacheStats, ReloadedShader,
    global_reload_cache,
};
pub use crate::{
    cache::{
        CachedShader, CompiledCacheConfig, CompiledCacheStats, CompiledShaderCache,
        CompiledShaderKey, DEFAULT_COMPILED_DISK_BYTES, DEFAULT_COMPILED_MEMORY_BYTES,
        DEFAULT_COMPILED_MEMORY_ENTRIES, DEFAULT_EXPANSION_CACHE_CAPACITY, ExpansionCache,
        ExpansionCacheStats, global_expansion_cache, overrides_fingerprint_128,
        payload_checksum_128, source_fingerprint_128, source_fingerprint_128_for,
    },
    compiled::{BoundTemplate, CompiledTemplate},
    condition::ConditionSyntaxError,
    dialect::{
        DEFAULT_WEBGPU_PUSH_BINDING, DEFAULT_WEBGPU_PUSH_GROUP, ExpandedShader, PrecompiledPoint,
        PushConstantSlot, TargetDialect, lower_dialect, source_fingerprint, try_lower_dialect,
        try_lower_dialect_with_slot,
    },
    error::{Error, ErrorKind, ROOT_UNIT, Result},
    features::{
        DeviceFeatures, FallbackSelection, FeatureTier, MAX_EXHAUSTIVE_WESL_FEATURES,
        ShaderFeature, SkippedCandidate, TierSelection, detect_required_features,
        select_and_expand, select_best_from_table, verify_fallback_tiers, wesl_feature_matrix,
    },
    header::{
        Header, IncludeRequirement, Metadata, PLAIN_GLSL_EXTENSION, PLAIN_METAL_EXTENSION,
        PLAIN_WESL_EXTENSION, PLAIN_WGSL_EXTENSION, RequiredItemKind, RequiredVarKind,
        SourceLanguage, SourceName, TMPL_GLSL_EXTENSION, TMPL_METAL_EXTENSION, TMPL_WESL_EXTENSION,
        TMPL_WGSL_EXTENSION, classify_source_name, include_stem, normalize_include_key,
        source_language,
    },
    key::{TemplateKey, include_dag_edges},
    names::Case,
    padded::{PaddedLane, PaddedVec3, PaddedVec3F16},
    param::{
        ConstParam, OverrideParam, OverrideSpec, ScalarType, ScalarValue, SpecConstantBytes,
        SymbolicEnum, TypeBinding, TypeParam, ValueConstraint, ValueParam, WgslExtension,
        WgslLanguageExtension, WgslType, WgslTypeSet, f32_to_f16_bits, symbolic_variant_const_name,
    },
    reflect::{
        BindingAccess, BindingSlot, NamedBindingSlot, ReflectedRustField, ReflectedRustStruct,
        ReflectedShaderLayout, ShaderStage, reflect_glsl_layout, reflect_msl_layout,
        reflect_wgsl_layout,
    },
    template::Template,
    validate::{KnownFragments, validate_source},
};
