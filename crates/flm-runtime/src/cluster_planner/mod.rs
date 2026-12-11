//! Architecture-exact heterogeneous 1..=64 phone cluster planner.
//!
//! Plans distributed layer-range inference across `DeepSeek-V3/R1`, `Qwen3-Next` / `Qwen Flash`,
//! `Qwen3.5`, and arbitrary `ModelSpec`, `safetensors`, or `GGUF` checkpoints.

mod assignments;
mod checkpoint_scan;
pub mod ctx_ladder;
pub mod load_guard;
pub mod model_profile;
mod perf;
mod ple_placement;
pub mod solver;
mod solver_dp;
#[cfg(test)]
mod tests;

pub use ctx_ladder::{
    CONTEXT_LADDER_STEPS, ContextLadderPlan, ContextLadderStepOutcome,
    MOBILE_VULKAN_256MIB_BINDING_BYTES, WEBGPU_DEFAULT_MAX_STORAGE_BINDING_BYTES,
    max_ctx_for_binding_limit, plan_context_ladder, range_fits_storage_binding_limit,
    single_layer_kv_binding_bytes,
};
pub use load_guard::{
    ANDROID_BROWSER_HIGH_RAM_CEILING_BYTES, ANDROID_BROWSER_LOW_RAM_CEILING_BYTES,
    ANDROID_BROWSER_MID_RAM_CEILING_BYTES, IOS_SAFARI_TAB_CEILING_BYTES, LoadCrashGuard,
    MAX_RECOVERABLE_LOAD_DEATHS, MobileBrowserKind, PostCrashShareDecision,
    SHARD_LOAD_BREADCRUMB_FILENAME, SHARD_LOAD_CLEAN_FILENAME, ShardLoadBreadcrumb,
    compute_post_crash_pledge_cap, inspect_any_load_crash_breadcrumb,
    inspect_load_crash_breadcrumb, read_last_clean_pledge_bytes,
};
pub use model_profile::{
    ARCH_QWEN4EXP, BITS_PER_WEIGHT_BF16, BITS_PER_WEIGHT_FP8, BITS_PER_WEIGHT_IQ4_XS,
    BITS_PER_WEIGHT_Q2_K, BITS_PER_WEIGHT_Q3_K, BITS_PER_WEIGHT_Q4_K, BITS_PER_WEIGHT_Q5_K,
    BITS_PER_WEIGHT_Q6_K, BITS_PER_WEIGHT_Q8_0, ClusterModelProfile, DEFAULT_QWEN4EXP_PLE_LAYER,
    LayerCostProfile, LayerStateKind, ModelShardingProfile, PRESET_DEEPSEEK_V3_671B,
    PRESET_QWEN3_5_397B_A17B, PRESET_QWEN3_8_FLASH_NEXT, PRESET_QWEN3_NEXT_80B_A3B,
    QWEN4EXP_DEFAULT_HC_COUNT, QWEN4EXP_MTP_Q4_0_BYTES, QWEN4EXP_PLE_TABLE_Q4_0_BYTES,
    QWEN4EXP_PLE_TABLE_Q8_0_BYTES,
};
pub use perf::{NATIVE_MTP_MULTI_LAYER_SPEEDUP_X, NATIVE_MTP_SINGLE_LAYER_SPEEDUP_X};
pub use solver::{
    BYTES_PER_GIB, BYTES_PER_MIB_U64, ClusterPerfEstimate, ClusterPlanError, ClusterPlanOptions,
    DEFAULT_PHONE_LINK_MBPS, DEFAULT_PHONE_LINK_RTT_MS, DEFAULT_PHONE_MEM_BW_GBPS,
    DEFAULT_PLAN_CONTEXT_LEN, DEFAULT_PLAN_KV_ELEM_BYTES, DEFAULT_PLAN_PROMPT_TOKENS,
    DEFAULT_PLAN_RUNTIME_OVERHEAD_BYTES, DEFAULT_PLAN_SPECULATIVE_DRAFT_K, HeadRoleMode,
    MAX_CLUSTER_PLAN_NODES, MOBILE_VULKAN_MAX_STORAGE_BUFFER_RANGE_BYTES, MultiPhoneClusterPlan,
    PhoneNodeSpec, PlannedNodeRole, PlannedPhoneAssignment, solve_multi_phone_cluster_plan,
};

/// Base last-octet IPv4 offset for placeholder LAN URLs produced by [`parse_phone_fleet_spec`].
const FLEET_PLACEHOLDER_BASE_OCTET: usize = 100;
/// Placeholder LAN subnet prefix for [`parse_phone_fleet_spec`].
const FLEET_PLACEHOLDER_SUBNET: &str = "192.168.1";
/// Placeholder worker HTTP port for [`parse_phone_fleet_spec`].
const FLEET_PLACEHOLDER_PORT: u16 = 8080;

/// Parses a compact heterogeneous phone fleet descriptor into ordered [`PhoneNodeSpec`]s.
///
/// Supported comma-separated group syntax:
/// - `"20x12G"` — 20 phones with 12 GiB usable RAM and default LPDDR5X bandwidth (`55 GB/s`).
/// - `"6x24G,10x16G,6x12G"` — 22 heterogeneous phones ordered as declared.
/// - `"20x16G@68gbps"` — 20 phones with 16 GiB usable RAM and `68.0 GB/s` memory bandwidth.
/// - Single size tokens like `"16G"` are treated as `1x16G`; `M` / `MB` / `MIB` and `G` / `GB` /
///   `GIB` units are accepted.
///
/// Generates canonical peer slugs `phone-00`..`phone-NN` and placeholder LAN endpoints
/// `http://192.168.1.100:8080`..`http://192.168.1.(100+NN):8080`.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if `spec` is empty, malformed, declares zero RAM or zero
/// bandwidth, or exceeds [`MAX_CLUSTER_PLAN_NODES`] (`64`).
pub fn parse_phone_fleet_spec(spec: &str) -> flm_common::Result<Vec<PhoneNodeSpec>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(flm_common::Error::Config(
            "phone fleet specification cannot be empty (example: '20x16G' or '6x24G,10x16G,6x12G')"
                .to_owned(),
        ));
    }

    let mut nodes = Vec::new();
    for raw_group in trimmed.split(',') {
        let group = raw_group.trim();
        if group.is_empty() {
            return Err(flm_common::Error::Config(format!(
                "empty group entry in phone fleet specification '{spec}'"
            )));
        }
        let (count_and_mem, mem_bw_gbps) = match group.split_once('@') {
            Some((lhs, rhs)) => (lhs.trim(), parse_bandwidth_gbps(rhs, spec)?),
            None => (group, DEFAULT_PHONE_MEM_BW_GBPS),
        };
        let lower_lhs = count_and_mem.to_ascii_lowercase();
        let (count, mem_part) = match lower_lhs.split_once('x') {
            Some((cnt_str, ram_str)) => {
                let cnt = cnt_str.trim().parse::<usize>().map_err(|err| {
                    flm_common::Error::Config(format!(
                        "invalid phone count '{cnt_str}' in fleet spec '{spec}': {err}"
                    ))
                })?;
                if cnt == 0 {
                    return Err(flm_common::Error::Config(format!(
                        "phone count must be >= 1 in fleet group '{group}'"
                    )));
                }
                (cnt, ram_str.trim())
            }
            None => (1usize, lower_lhs.as_str()),
        };

        let usable_ram_bytes = parse_ram_capacity_bytes(mem_part, spec)?;
        if nodes.len().saturating_add(count) > MAX_CLUSTER_PLAN_NODES {
            return Err(flm_common::Error::Config(format!(
                "phone fleet specification '{spec}' declares {} phones, exceeding maximum {MAX_CLUSTER_PLAN_NODES}",
                nodes.len().saturating_add(count)
            )));
        }

        for _ in 0..count {
            let idx = nodes.len();
            let host_octet = FLEET_PLACEHOLDER_BASE_OCTET.saturating_add(idx);
            let name = format!("phone-{idx:02}");
            let url =
                format!("http://{FLEET_PLACEHOLDER_SUBNET}.{host_octet}:{FLEET_PLACEHOLDER_PORT}");
            nodes.push(PhoneNodeSpec {
                name,
                url,
                token_ref: None,
                usable_ram_bytes,
                mem_bw_gbps,
                link_rtt_ms: DEFAULT_PHONE_LINK_RTT_MS,
                link_mbps: DEFAULT_PHONE_LINK_MBPS,
                is_head_candidate: true,
                ..PhoneNodeSpec::default()
            });
        }
    }

    if nodes.is_empty() {
        return Err(flm_common::Error::Config(format!(
            "phone fleet specification '{spec}' produced zero nodes"
        )));
    }
    Ok(nodes)
}

fn parse_bandwidth_gbps(raw: &str, full_spec: &str) -> flm_common::Result<f64> {
    let lower = raw.trim().to_ascii_lowercase();
    let num_str = lower
        .strip_suffix("gb/s")
        .or_else(|| lower.strip_suffix("gbps"))
        .or_else(|| lower.strip_suffix("gbs"))
        .or_else(|| lower.strip_suffix('g'))
        .unwrap_or(lower.as_str())
        .trim();
    let val = num_str.parse::<f64>().map_err(|err| {
        flm_common::Error::Config(format!(
            "invalid memory bandwidth '{raw}' in fleet spec '{full_spec}': {err}"
        ))
    })?;
    if !val.is_finite() || val <= 0.0 {
        return Err(flm_common::Error::Config(format!(
            "memory bandwidth must be positive and finite, got '{raw}' in '{full_spec}'"
        )));
    }
    Ok(val)
}

fn parse_ram_capacity_bytes(raw: &str, full_spec: &str) -> flm_common::Result<u64> {
    let lower = raw.trim().to_ascii_lowercase();
    let (num_str, unit_bytes) = if let Some(s) = lower
        .strip_suffix("gib")
        .or_else(|| lower.strip_suffix("gb"))
        .or_else(|| lower.strip_suffix('g'))
    {
        (s.trim(), BYTES_PER_GIB)
    } else if let Some(s) = lower
        .strip_suffix("mib")
        .or_else(|| lower.strip_suffix("mb"))
        .or_else(|| lower.strip_suffix('m'))
    {
        (s.trim(), BYTES_PER_MIB_U64)
    } else {
        return Err(flm_common::Error::Config(format!(
            "missing RAM unit (G/GB/GiB or M/MB/MiB) in '{raw}' within fleet spec '{full_spec}'"
        )));
    };

    let amount = num_str.parse::<f64>().map_err(|err| {
        flm_common::Error::Config(format!(
            "invalid RAM size '{raw}' in fleet spec '{full_spec}': {err}"
        ))
    })?;
    if !amount.is_finite() || amount <= 0.0 {
        return Err(flm_common::Error::Config(format!(
            "RAM size must be positive and finite, got '{raw}' in '{full_spec}'"
        )));
    }
    let scaled = amount * u64_to_f64(unit_bytes);
    if !scaled.is_finite() || scaled < 1.0 || scaled >= TWO_POW_64 {
        return Err(flm_common::Error::Config(format!(
            "RAM size '{raw}' out of representable u64 byte range"
        )));
    }
    Ok(f64_to_u64_ceil(scaled))
}

const TWO_POW_32: f64 = 4_294_967_296.0;
const TWO_POW_64: f64 = TWO_POW_32 * TWO_POW_32;

/// Converts `u64` to `f64` via exact high/low `u32` halves without lossy-cast lints.
#[must_use]
pub(crate) fn u64_to_f64(val: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = val.to_le_bytes();
    let lo = u32::from_le_bytes([b0, b1, b2, b3]);
    let hi = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(hi) * TWO_POW_32 + f64::from(lo)
}

/// Converts `usize` to `f64` via [`u64_to_f64`].
#[must_use]
pub(crate) fn usize_to_f64(val: usize) -> f64 {
    u64_to_f64(val as u64)
}

/// Converts a non-negative finite `f64` byte estimate into `u64` with ceiling rounding, clamping
/// to `u64::MAX` on saturation without suppressing float-to-int lints.
#[must_use]
pub(crate) fn f64_to_u64_ceil(val: f64) -> u64 {
    if !val.is_finite() || val <= 0.0 {
        return 0;
    }
    let ceiled = val.ceil();
    if ceiled >= TWO_POW_64 {
        return u64::MAX;
    }
    let hi_f = (ceiled / TWO_POW_32).floor();
    let lo_f = (ceiled - hi_f * TWO_POW_32).floor();
    let hi = match format!("{hi_f:.0}").parse::<u64>() {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::trace!(error = %err, "clamping upper u32 word in f64_to_u64_ceil");
            u64::from(u32::MAX)
        }
    };
    let lo = match format!("{lo_f:.0}").parse::<u64>() {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::trace!(error = %err, "clamping lower u32 word in f64_to_u64_ceil");
            0
        }
    };
    hi.saturating_mul(1_u64 << 32).saturating_add(lo)
}
