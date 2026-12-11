// verification-level: V5
//! Embedded precompiled SPIR-V for default kernel specializations (`Track L153.H.2`).
//!
//! Provides precompiled SPIR-V words for default kernel specializations,
//! bypassing runtime WGSL expansion and Naga parsing at launch.

#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    hash::{Hash as _, Hasher as _},
    sync::{
        Mutex, OnceLock, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

include!(concat!(env!("OUT_DIR"), "/embedded_spirv.rs"));

/// Global flag for Gate R adversarial verification of embedded SPIR-V (`L153.H.2`).
pub static GATE_R_DISABLE_EMBEDDED_SPIRV: AtomicBool = AtomicBool::new(false);

/// Returns `true` if embedded build-time SPIR-V is enabled and active.
#[must_use]
///
/// `FLM_DISABLE_EMBEDDED_SPIRV` is read once per process; [`GATE_R_DISABLE_EMBEDDED_SPIRV`] is
/// checked on every call so tests can toggle it.
pub fn is_embedded_spirv_enabled() -> bool {
    static ENV_DISABLED: OnceLock<bool> = OnceLock::new();
    let env_disabled = *ENV_DISABLED.get_or_init(|| {
        std::env::var("FLM_DISABLE_EMBEDDED_SPIRV")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    });
    !env_disabled && !GATE_R_DISABLE_EMBEDDED_SPIRV.load(Ordering::Relaxed)
}

/// Upper bound on memoized template lookups; far above the number of distinct kernel
/// specializations a model loads, so it only trims pathological churn.
const MAX_MEMOIZED_TEMPLATE_LOOKUPS: usize = 4096;

type TemplateLookupMemo = HashMap<(u64, wgsl_tmpl::TemplateKey), Option<&'static EmbeddedSpirv>>;

/// Memoizes template → embedded SPIR-V so a repeated lookup skips expansion and fingerprinting.
fn template_lookup_memo() -> &'static Mutex<TemplateLookupMemo> {
    static MEMO: OnceLock<Mutex<TemplateLookupMemo>> = OnceLock::new();
    MEMO.get_or_init(|| Mutex::new(HashMap::new()))
}

fn id_entry_hash(id: &str, entry_point: &str) -> u64 {
    let mut state = std::hash::DefaultHasher::new();
    (id, entry_point).hash(&mut state);
    state.finish()
}

static EMBEDDED_HITS: AtomicUsize = AtomicUsize::new(0);
static EMBEDDED_MISSES: AtomicUsize = AtomicUsize::new(0);
static MISSED_KERNELS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// `kernel_id:entry_point` of every exact-lookup miss since process start (diagnostics).
#[must_use]
pub fn embedded_spirv_missed_kernels() -> Vec<String> {
    MISSED_KERNELS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

/// `(hits, misses)` of exact embedded-SPIR-V lookups since process start.
///
/// A miss is not an error — the requested specialization is compiled at runtime — but each one
/// costs a Naga compile at load time; add the variant to the shader's `test-matrix` to embed it.
#[must_use]
pub fn embedded_spirv_lookup_stats() -> (usize, usize) {
    (
        EMBEDDED_HITS.load(Ordering::Relaxed),
        EMBEDDED_MISSES.load(Ordering::Relaxed),
    )
}

fn record_lookup(
    id: &str,
    entry_point: &str,
    found: Option<&'static EmbeddedSpirv>,
) -> Option<&'static EmbeddedSpirv> {
    if found.is_some() {
        EMBEDDED_HITS.fetch_add(1, Ordering::Relaxed);
    } else {
        EMBEDDED_MISSES.fetch_add(1, Ordering::Relaxed);
        MISSED_KERNELS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(format!("{id}:{entry_point}"));
        tracing::debug!(
            kernel = id,
            entry_point,
            "no embedded SPIR-V for this exact specialization; compiling at runtime"
        );
    }
    found
}

/// Precompiled SPIR-V for exactly the specialization `template` expands to (Vulkan dialect).
#[must_use]
pub fn lookup_embedded_for_template(
    id: &str,
    entry_point: &str,
    template: &gpu_compute::Template,
) -> Option<&'static EmbeddedSpirv> {
    if !is_embedded_spirv_enabled() {
        return None;
    }
    let memo_key = (id_entry_hash(id, entry_point), template.key());
    if let Some(found) = template_lookup_memo()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&memo_key)
    {
        let counter = if found.is_some() {
            &EMBEDDED_HITS
        } else {
            &EMBEDDED_MISSES
        };
        counter.fetch_add(1, Ordering::Relaxed);
        return *found;
    }
    let found = match template.expand_for(wgsl_tmpl::TargetDialect::Vulkan) {
        Ok(expanded) => lookup_embedded_for_source(id, entry_point, expanded.as_str()),
        Err(err) => {
            tracing::debug!(kernel = id, error = %err, "template expansion failed during SPIR-V lookup");
            record_lookup(id, entry_point, None)
        }
    };
    let mut memo = template_lookup_memo()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if memo.len() >= MAX_MEMOIZED_TEMPLATE_LOOKUPS {
        memo.clear();
    }
    memo.insert(memo_key, found);
    found
}

/// Precompiled SPIR-V compiled from exactly `vulkan_source`.
#[must_use]
pub fn lookup_embedded_for_source(
    id: &str,
    entry_point: &str,
    vulkan_source: &str,
) -> Option<&'static EmbeddedSpirv> {
    if !is_embedded_spirv_enabled() {
        return None;
    }
    let fingerprint = wgsl_tmpl::source_fingerprint(vulkan_source);
    record_lookup(
        id,
        entry_point,
        lookup_embedded_spirv_exact(id, entry_point, fingerprint),
    )
}

/// Resolve a [`gpu_compute::KernelSpec`] using build-time precompiled SPIR-V when available,
/// or fall back to the provided template/WGSL source (`L153.H.2`).
#[must_use]
pub fn resolve_kernel_spec<'a>(
    device: &dyn gpu_compute::device::ComputeDevice,
    id: gpu_compute::KernelId,
    entry_point: &'static str,
    template: Option<&'a gpu_compute::Template>,
    wgsl_source: Option<&'a str>,
) -> gpu_compute::KernelSpec<'a> {
    let embedded = if device.supports_spirv() {
        match (template, wgsl_source) {
            (Some(tpl), _) => lookup_embedded_for_template(id.as_str(), entry_point, tpl),
            (None, Some(src)) => lookup_embedded_for_source(id.as_str(), entry_point, src),
            (None, None) => None,
        }
    } else {
        None
    };
    if let Some(spv) = embedded {
        gpu_compute::KernelSpec::from_spirv(id, spv.words, spv.bindings, spv.workgroup_size)
            .with_entry_point(entry_point)
            .with_push_constant_size(spv.push_constant_size)
    } else if let Some(tpl) = template {
        gpu_compute::KernelSpec::new(id, "")
            .with_entry_point(entry_point)
            .with_template(tpl)
    } else {
        gpu_compute::KernelSpec {
            id,
            entry_point,
            source: gpu_compute::KernelSource::Wgsl {
                source: wgsl_source.unwrap_or(""),
                template: None,
            },
        }
    }
}
