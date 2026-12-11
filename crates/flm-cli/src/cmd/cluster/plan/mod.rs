//! `flm cluster plan` CLI subcommand: heterogeneous 1..=64 phone layer-range DP planning,
//! selective shard listing, TOML `[placement]` emission, and per-phone bootstrap commands.

#![forbid(unsafe_code)]

mod profile;

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use clap::Args;
use flm_common::{Error, Result, plan::VULKAN_SSBO_LIMIT_SDK37_BYTES};
use flm_config::placement::{
    DEFAULT_PIPELINE_PREFILL_MICROBATCH_TOKENS, PipelineTopology, WireActivationDType,
};
use flm_runtime::cluster_planner::{
    BYTES_PER_MIB_U64, ClusterPlanError, ClusterPlanOptions, DEFAULT_PHONE_LINK_MBPS,
    DEFAULT_PHONE_LINK_RTT_MS, DEFAULT_PHONE_MEM_BW_GBPS, DEFAULT_PLAN_CONTEXT_LEN,
    DEFAULT_PLAN_KV_ELEM_BYTES, DEFAULT_PLAN_PROMPT_TOKENS, DEFAULT_PLAN_RUNTIME_OVERHEAD_BYTES,
    DEFAULT_PLAN_SPECULATIVE_DRAFT_K, HeadRoleMode, ModelShardingProfile, MultiPhoneClusterPlan,
    PhoneNodeSpec, PlannedNodeRole, PlannedPhoneAssignment, parse_phone_fleet_spec,
    plan_context_ladder, solve_multi_phone_cluster_plan,
};
use serde::{Deserialize, Serialize};

use self::profile::{format_bytes_compact, format_role_label, resolve_model_profile};
pub use self::profile::{format_cluster_plan_table, format_cluster_plan_toml_bundle};
use super::{
    adb_probe::{
        AdbFleetProbeReport, ProbedAdbPhone, probe_adb_fleet_live_report,
        probe_adb_fleet_rich_with_runner, probe_adb_fleet_with_runner,
        probed_phones_to_ranked_node_specs,
    },
    load_workspace_flm_config,
    probe::{PeerReachability, probe_all_peers_parallel},
};
use crate::cmd::assistant_cmd::resolve_workdir_or_current;

const DEFAULT_DTYPE_ARG: &str = "auto";
const DEFAULT_TOPOLOGY_ARG: &str = "auto";
const DEFAULT_HEAD_MODE_ARG: &str = "hybrid";
const DEFAULT_SERVE_BIND_HOST: &str = "0.0.0.0";
const DEFAULT_SERVE_PORT: u16 = 8080;

/// CLI flags for `flm cluster plan`.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct ClusterPlanCliArgs {
    /// Local model directory (safetensors / GGUF / Strata pack) or built-in preset name
    /// (`deepseek-v3-671b`, `qwen3-next-80b-a3b`, `qwen3.5-397b-a17b`).
    #[arg(long, value_name = "PATH_OR_PRESET")]
    pub model: String,
    /// Phone fleet specification (e.g. `20x16G`, `6x24G,8x16G,6x12G`, `20x16G@68gbps`).
    #[arg(long, value_name = "SPEC", conflicts_with_all = ["from_peers", "adb_probe"])]
    pub phones: Option<String>,
    /// Probe configured `[[placement.peers]]` in parallel for live device memory and RTT.
    #[arg(long, conflicts_with_all = ["phones", "adb_probe"])]
    pub from_peers: bool,
    /// Probe connected Android phones via `adb` for live `MemAvailable`, SDK level, disk, and USB speed.
    #[arg(long, conflicts_with_all = ["phones", "from_peers"])]
    pub adb_probe: bool,
    /// Explicit ADB device serials (comma-separated, repeatable) for `--adb-probe`.
    #[arg(long, value_name = "CSV")]
    pub serials: Vec<String>,
    /// ADB device serial(s) to exclude before any `adb -s` probe (repeatable or comma-separated).
    #[arg(long = "exclude-serial", value_name = "SERIAL")]
    pub exclude_serial: Vec<String>,
    /// Optional explicit model architecture identifier when `--model` points to a local directory.
    #[arg(long, value_name = "ARCH")]
    pub arch: Option<String>,
    /// Optional effective bits-per-weight override (e.g. `4.5`, `3.4`, `2.7`).
    #[arg(long, value_name = "F64")]
    pub bits: Option<String>,
    /// Target sequence context window in tokens.
    #[arg(long, default_value_t = DEFAULT_PLAN_CONTEXT_LEN, value_name = "TOKENS")]
    pub context: usize,
    /// Wire activation precision (`auto`, `q8_0`, `bf16`, `f16`, `f32`).
    #[arg(long, default_value = DEFAULT_DTYPE_ARG, value_name = "DTYPE")]
    pub activation_dtype: String,
    /// Multi-phone pipeline topology (`auto`, `ring`, `star`).
    #[arg(long, default_value = DEFAULT_TOPOLOGY_ARG, value_name = "TOPOLOGY")]
    pub topology: String,
    /// Head phone role (`hybrid` or `coordinator`).
    #[arg(long, default_value = DEFAULT_HEAD_MODE_ARG, value_name = "MODE")]
    pub head_mode: String,
    /// Wavefront prefill micro-batch size in tokens.
    #[arg(
        long,
        default_value_t = DEFAULT_PIPELINE_PREFILL_MICROBATCH_TOKENS,
        value_name = "TOKENS"
    )]
    pub microbatch: usize,
    /// Speculative draft token count `K` for batched `K + 1` ring verification.
    #[arg(long, default_value_t = DEFAULT_PLAN_SPECULATIVE_DRAFT_K, value_name = "K")]
    pub draft_k: usize,
    /// Prompt length in tokens for sequential vs wavefront TTFT estimation.
    #[arg(long, default_value_t = DEFAULT_PLAN_PROMPT_TOKENS, value_name = "N")]
    pub prompt_tokens: usize,
    /// Leave surplus phones unassigned instead of promoting them to hot-standby failover replicas.
    #[arg(long)]
    pub no_standby: bool,
    /// Sort phones by descending usable RAM then memory bandwidth before partitioning layers.
    #[arg(long)]
    pub sort_by_ram: bool,
    /// Emit ready-to-save head `agent.toml` (`[placement]`) with commented per-phone bootstrap commands.
    #[arg(long, conflicts_with = "emit_bootstrap")]
    pub emit_toml: bool,
    /// Emit a self-contained, zero-dependency Python 3 cluster manifest and fleet launcher script.
    #[arg(long, conflicts_with = "emit_toml")]
    pub emit_bootstrap: bool,
    /// Optional workspace directory override (used when `--from-peers` reads `agent.toml`).
    #[arg(long)]
    pub workdir: Option<PathBuf>,
}

/// Ready-to-run `flm pull` and `flm serve` commands for a single planned phone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhoneBootstrapCommand {
    /// Assigned phone slug (`phone-00`, `phone-01`, ...).
    pub name: String,
    /// Compact role label (`head+stage0`, `coordinator`, `worker[1]`, `standby(phone-XX)`).
    pub role: String,
    /// Selective partial-disk `flm pull --layers ... --shard-role ...` command.
    pub pull_command: String,
    /// Sparse-loading `flm serve ...` command for this phone.
    pub serve_command: String,
    /// Exact `.safetensors` / pack shard filenames required on this phone (empty for preset plans).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shard_files: Vec<String>,
    /// Probed ADB device serial mapped to this phone when planned via `--adb-probe`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adb_serial: Option<String>,
    /// Probed Android SDK API level (`ro.build.version.sdk`), if collected via `--adb-probe`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub android_sdk_level: Option<u32>,
    /// Host USB port identifier (`usb:<port>`), if collected via `--adb-probe`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usb_port: Option<String>,
    /// Host USB root-hub bus identifier (`"2"`, `"4"`, ...), if collected via `--adb-probe`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usb_bus: Option<String>,
    /// Measured USB link speed in Mbps (`480`, `5000`, `10000`), if collected via `--adb-probe`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usb_link_mbps: Option<u32>,
}

/// Structured output returned by `flm cluster plan` (and serialized directly for `--json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterPlanCommandReport {
    /// Solved placement assignments and analytical performance estimates.
    #[serde(flatten)]
    pub plan: MultiPhoneClusterPlan,
    /// Validated head-node `agent.toml` containing `[placement]` and all worker/standby peers.
    pub head_placement_toml: String,
    /// Ordered per-phone `flm pull --layers` and `flm serve` bootstrap commands.
    pub bootstrap_commands: Vec<PhoneBootstrapCommand>,
    /// Mapping from planned phone slug (`phone-00`, ...) to probed ADB serial (`--adb-probe`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub probed_serials: BTreeMap<String, String>,
    /// Full probed ADB device telemetry keyed by planned phone slug (`--adb-probe`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub probed_devices: BTreeMap<String, ProbedAdbPhone>,
}

fn parse_bits_override(raw: Option<&str>) -> Result<Option<f64>> {
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let val = text.parse::<f64>().map_err(|err| {
        Error::Config(format!(
            "invalid `--bits` value '{text}': expected positive float such as 4.5, 3.4, or 2.7 ({err})"
        ))
    })?;
    if !val.is_finite() || val <= 0.0 || val > 32.0 {
        return Err(Error::Config(format!(
            "`--bits` must be in (0.0, 32.0], got {val}"
        )));
    }
    Ok(Some(val))
}

fn parse_head_role_mode(raw: &str) -> Result<HeadRoleMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "hybrid" | "head_and_primary" => Ok(HeadRoleMode::Hybrid),
        "coordinator" | "coordinator_only" | "coordinator-only" | "thin" => {
            Ok(HeadRoleMode::CoordinatorOnly)
        }
        other => Err(Error::Config(format!(
            "invalid `--head-mode` value '{other}': expected `hybrid` or `coordinator`"
        ))),
    }
}

struct ResolvedFleetNodes {
    nodes: Vec<PhoneNodeSpec>,
    probed_serials: BTreeMap<String, String>,
    probed_devices: BTreeMap<String, ProbedAdbPhone>,
    advisories: Vec<String>,
}

enum AdbProbeSource<F, S> {
    Live,
    LegacyRunner(F),
    RichRunner { run_adb: F, usb_speed_lookup: S },
}

fn resolve_fleet_nodes_with_source<F, S>(
    args: &ClusterPlanCliArgs,
    workdir: &Path,
    source: AdbProbeSource<F, S>,
) -> Result<ResolvedFleetNodes>
where
    F: FnMut(&[&str]) -> Result<String>,
    S: FnMut(&str) -> Option<u32>,
{
    if !args.adb_probe && (!args.serials.is_empty() || !args.exclude_serial.is_empty()) {
        return Err(Error::Config(
            "`--serials` and `--exclude-serial` require `--adb-probe`".to_owned(),
        ));
    }

    if args.adb_probe {
        let probe_report: AdbFleetProbeReport = match source {
            AdbProbeSource::Live => {
                probe_adb_fleet_live_report(&args.serials, &args.exclude_serial)?
            }
            AdbProbeSource::LegacyRunner(runner) => AdbFleetProbeReport {
                phones: probe_adb_fleet_with_runner(&args.serials, &args.exclude_serial, runner)?,
                skipped: Vec::new(),
                foreign_forwards: Vec::new(),
                advisories: Vec::new(),
            },
            AdbProbeSource::RichRunner {
                run_adb,
                usb_speed_lookup,
            } => probe_adb_fleet_rich_with_runner(
                &args.serials,
                &args.exclude_serial,
                run_adb,
                usb_speed_lookup,
            )?,
        };
        let (nodes, probed_serials, probed_devices) =
            probed_phones_to_ranked_node_specs(&probe_report.phones, args.sort_by_ram);
        return Ok(ResolvedFleetNodes {
            nodes,
            probed_serials,
            probed_devices,
            advisories: probe_report.advisories,
        });
    }

    if args.from_peers {
        let (cfg_path, config) = load_workspace_flm_config(workdir)?;
        if config.placement.peers.is_empty() {
            return Err(Error::Config(format!(
                "`--from-peers` found zero configured peers in `{}`; pair phones with `flm pair` or pass `--phones 20x16G`",
                cfg_path.display()
            )));
        }
        let status = probe_all_peers_parallel(&config, workdir)?;
        let mut nodes = Vec::with_capacity(status.healthy_peers);
        for (peer_cfg, entry) in config.placement.peers.iter().zip(&status.peers) {
            if entry.reachability != PeerReachability::Healthy {
                continue;
            }
            let usable_mb = entry.vram_free_mb.or(entry.vram_total_mb).ok_or_else(|| {
                Error::Config(format!(
                    "healthy peer '{}' ({}) did not report `vram_free_mb` or `vram_total_mb` in /v1/flm/capabilities",
                    entry.name, entry.url
                ))
            })?;
            if usable_mb == 0 {
                continue;
            }
            let (prior_load_deaths, safe_pledge_cap_bytes) = match entry.load_crash_cap {
                Some(ref cap) => (cap.consecutive_deaths, cap.safe_pledge_cap_bytes),
                None => (0, None),
            };
            nodes.push(PhoneNodeSpec {
                name: entry.name.clone(),
                url: entry.url.clone(),
                token_ref: peer_cfg.token_ref.clone(),
                usable_ram_bytes: usable_mb.saturating_mul(BYTES_PER_MIB_U64),
                mem_bw_gbps: DEFAULT_PHONE_MEM_BW_GBPS,
                link_rtt_ms: entry
                    .latency_ms
                    .filter(|ms| ms.is_finite() && *ms > 0.0)
                    .unwrap_or(DEFAULT_PHONE_LINK_RTT_MS),
                link_mbps: DEFAULT_PHONE_LINK_MBPS,
                is_head_candidate: true,
                free_disk_bytes: entry.free_disk_bytes,
                max_storage_binding_bytes: entry.max_storage_binding_bytes,
                is_mobile_browser: None,
                prior_load_deaths,
                safe_pledge_cap_bytes,
            });
        }
        if nodes.is_empty() {
            return Err(Error::Config(format!(
                "`--from-peers` probed {} peers in `{}` but 0 healthy peers had positive memory",
                status.total_peers,
                cfg_path.display()
            )));
        }
        return Ok(ResolvedFleetNodes {
            nodes,
            probed_serials: BTreeMap::new(),
            probed_devices: BTreeMap::new(),
            advisories: Vec::new(),
        });
    }

    let spec = args
        .phones
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            Error::Config(
                "`flm cluster plan` requires `--phones <SPEC>` (e.g. `20x16G` or `6x24G,8x16G,6x12G`), `--from-peers`, or `--adb-probe`".to_owned(),
            )
        })?;
    Ok(ResolvedFleetNodes {
        nodes: parse_phone_fleet_spec(spec)?,
        probed_serials: BTreeMap::new(),
        probed_devices: BTreeMap::new(),
        advisories: Vec::new(),
    })
}

fn port_from_url(url: &str) -> u16 {
    let without_scheme = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .unwrap_or(url);
    let authority = without_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or(without_scheme);
    let port_part = if let Some((_v6, rest)) = authority.rsplit_once(']') {
        rest.strip_prefix(':')
    } else {
        authority.rsplit_once(':').map(|(_host, port)| port)
    };
    match port_part {
        Some(raw) => match raw.parse::<u16>() {
            Ok(port) => port,
            Err(err) => {
                tracing::trace!(url, %err, "Falling back to default worker port 8080");
                DEFAULT_SERVE_PORT
            }
        },
        None => DEFAULT_SERVE_PORT,
    }
}

/// Minimum RAM bytes required for any phone to host runtime overhead plus at least one minimum
/// decoder layer at `options.context_len`.
#[must_use]
pub fn min_viable_node_ram_bytes(
    profile: &ModelShardingProfile,
    options: &ClusterPlanOptions,
) -> u64 {
    let kv_elem = options.kv_bytes_per_elem.max(1);
    let sessions = options.max_sessions.max(1);
    let mut min_layer_bytes = u64::MAX;
    for layer in &profile.layers {
        let layer_total = layer
            .resident_weight_bytes
            .saturating_add(layer.state_bytes_for_context(options.context_len, kv_elem, sessions));
        min_layer_bytes = min_layer_bytes.min(layer_total);
    }
    let min_layer_bytes = if profile.layers.is_empty() {
        0
    } else {
        min_layer_bytes
    };
    options
        .runtime_overhead_bytes_per_node
        .saturating_add(min_layer_bytes)
}

fn partition_viable_and_starved_nodes(
    profile: &ModelShardingProfile,
    fleet: &[PhoneNodeSpec],
    options: &ClusterPlanOptions,
) -> (Vec<PhoneNodeSpec>, Vec<PhoneNodeSpec>, u64) {
    let min_viable = min_viable_node_ram_bytes(profile, options);
    let mut viable = Vec::with_capacity(fleet.len());
    let mut starved = Vec::new();
    for node in fleet {
        if !node.is_excluded_by_load_crashes() && node.effective_usable_ram_bytes() < min_viable {
            starved.push(node.clone());
        } else {
            viable.push(node.clone());
        }
    }
    let min_required_nodes = if options.head_mode == HeadRoleMode::CoordinatorOnly {
        2
    } else {
        1
    };
    let has_head_candidate = viable
        .iter()
        .any(|node| node.is_head_candidate && !node.is_excluded_by_load_crashes());
    if starved.is_empty() || viable.len() < min_required_nodes || !has_head_candidate {
        return (fleet.to_vec(), Vec::new(), min_viable);
    }
    (viable, starved, min_viable)
}

fn build_bootstrap_commands(
    plan: &MultiPhoneClusterPlan,
    model_ref: &str,
    probed_serials: &BTreeMap<String, String>,
    probed_devices: &BTreeMap<String, ProbedAdbPhone>,
) -> Vec<PhoneBootstrapCommand> {
    let ctx = plan.options.context_len;
    let dtype = plan.options.activation_dtype.as_str();
    let topo = plan.options.topology.as_str();
    let microbatch = plan.options.prefill_microbatch_tokens;
    let ple_flag = if plan.ple_layers.is_empty() {
        String::new()
    } else {
        let csv = plan
            .ple_layers
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        format!(" --ple-layers {csv}")
    };
    let mut cmds = Vec::new();
    for node in &plan.assignments {
        let port = port_from_url(&node.url);
        let role_label = format_role_label(&node.role);
        let (pull_cmd, serve_cmd) = match (&node.role, node.layers) {
            (PlannedNodeRole::HeadAndPrimary { .. }, Some(range)) => (
                format!("flm pull {model_ref} --layers {range} --shard-role head{ple_flag}"),
                format!(
                    "flm serve {model_ref} --host {DEFAULT_SERVE_BIND_HOST} --port {port} --ctx-size {ctx} --activation-dtype {dtype} --topology {topo} --prefill-microbatch {microbatch}"
                ),
            ),
            (PlannedNodeRole::HeadCoordinator, _) => (
                format!("flm pull {model_ref} --layers 0..0 --shard-role coordinator{ple_flag}"),
                format!(
                    "flm serve {model_ref} --host {DEFAULT_SERVE_BIND_HOST} --port {port} --ctx-size {ctx} --activation-dtype {dtype} --topology {topo} --prefill-microbatch {microbatch}"
                ),
            ),
            (
                PlannedNodeRole::PrimaryWorker { .. } | PlannedNodeRole::StandbyReplica { .. },
                Some(range),
            ) => (
                format!("flm pull {model_ref} --layers {range} --shard-role worker{ple_flag}"),
                format!(
                    "flm serve {model_ref} --host {DEFAULT_SERVE_BIND_HOST} --port {port} --layers {range} --ctx-size {ctx} --pair-listen --node-name {}",
                    node.name
                ),
            ),
            _ => continue,
        };
        let probed_meta = probed_devices.get(&node.name);
        cmds.push(PhoneBootstrapCommand {
            name: node.name.clone(),
            role: role_label,
            pull_command: pull_cmd,
            serve_command: serve_cmd,
            shard_files: node.shard_files.clone(),
            adb_serial: probed_serials.get(&node.name).cloned(),
            android_sdk_level: probed_meta.and_then(|m| m.android_sdk_level),
            usb_port: probed_meta.and_then(|m| m.usb_port.clone()),
            usb_bus: probed_meta.and_then(|m| m.usb_bus.clone()),
            usb_link_mbps: probed_meta.and_then(|m| m.usb_link_mbps),
        });
    }
    cmds
}

fn enforce_sdk_and_idle_head_priority(
    profile: &ModelShardingProfile,
    options: &ClusterPlanOptions,
    viable_fleet: &mut [PhoneNodeSpec],
    probed_devices: &BTreeMap<String, ProbedAdbPhone>,
) {
    if probed_devices.is_empty() {
        return;
    }
    let head_min_bytes = profile
        .embed_weight_bytes
        .saturating_add(profile.head_weight_bytes)
        .saturating_add(options.runtime_overhead_bytes_per_node);

    let is_idle = |node: &PhoneNodeSpec| -> bool {
        probed_devices
            .get(&node.name)
            .is_none_or(|meta| !meta.active_flm_serve)
    };
    let has_modern_ssbo = |node: &PhoneNodeSpec| -> bool {
        node.max_storage_binding_bytes
            .is_some_and(|limit| limit >= VULKAN_SSBO_LIMIT_SDK37_BYTES)
    };
    let fits_head = |node: &PhoneNodeSpec| -> bool {
        node.is_head_candidate
            && !node.is_excluded_by_load_crashes()
            && node.effective_usable_ram_bytes() >= head_min_bytes
    };

    let has_idle_modern_head = viable_fleet
        .iter()
        .any(|node| fits_head(node) && is_idle(node) && has_modern_ssbo(node));
    if has_idle_modern_head {
        for node in viable_fleet.iter_mut() {
            if !is_idle(node) || !has_modern_ssbo(node) {
                node.is_head_candidate = false;
            }
        }
        return;
    }

    let has_idle_head = viable_fleet
        .iter()
        .any(|node| fits_head(node) && is_idle(node));
    if has_idle_head {
        for node in viable_fleet.iter_mut() {
            if !is_idle(node) {
                node.is_head_candidate = false;
            }
        }
    }
}

struct PrimaryReplicaTemplate {
    primary_name: String,
    layers: flm_config::placement::LayerRangeSpec,
    resident_weight_bytes: u64,
    state_bytes: u64,
    overhead_bytes: u64,
    total_used_bytes: u64,
    headroom_bytes: u64,
    shard_files: Vec<String>,
}

fn promote_excess_viable_spares_to_standby(plan: &mut MultiPhoneClusterPlan) {
    let mut primaries: Vec<PrimaryReplicaTemplate> = plan
        .assignments
        .iter()
        .filter_map(|a| match (&a.role, a.layers) {
            (PlannedNodeRole::PrimaryWorker { .. }, Some(range)) => Some(PrimaryReplicaTemplate {
                primary_name: a.name.clone(),
                layers: range,
                resident_weight_bytes: a.resident_weight_bytes,
                state_bytes: a.state_bytes,
                overhead_bytes: a.overhead_bytes,
                total_used_bytes: a.total_used_bytes,
                headroom_bytes: a.headroom_bytes,
                shard_files: a.shard_files.clone(),
            }),
            _ => None,
        })
        .collect();
    if primaries.is_empty() {
        return;
    }
    primaries.sort_by_key(|p| p.headroom_bytes);

    let mut promoted = 0usize;
    for node in &mut plan.assignments {
        if !matches!(node.role, PlannedNodeRole::Spare) {
            continue;
        }
        if let Some(target) = primaries
            .iter()
            .find(|p| p.total_used_bytes <= node.usable_ram_bytes)
        {
            node.role = PlannedNodeRole::StandbyReplica {
                primary_name: target.primary_name.clone(),
            };
            node.layers = Some(target.layers);
            node.resident_weight_bytes = target.resident_weight_bytes;
            node.state_bytes = target.state_bytes;
            node.overhead_bytes = target.overhead_bytes;
            node.total_used_bytes = target.total_used_bytes;
            node.headroom_bytes = node
                .usable_ram_bytes
                .saturating_sub(target.total_used_bytes);
            node.shard_files = target.shard_files.clone();
            promoted = promoted.saturating_add(1);
        }
    }
    if promoted > 0 {
        plan.perf.standby_replica_count = plan.perf.standby_replica_count.saturating_add(promoted);
    }
}

/// Executes `flm cluster plan` with default fewest-hops ring packing and returns the report.
///
/// # Errors
/// Returns [`flm_common::Error`] if CLI flags, model metadata, peer probes, or DP solving fail.
pub fn execute_cluster_plan_command(args: &ClusterPlanCliArgs) -> Result<ClusterPlanCommandReport> {
    execute_cluster_plan_command_with_use_all_nodes(args, false)
}

/// Executes `flm cluster plan` with explicit `--use-all-nodes` (`true` spreads active layers across
/// every viable phone; `false` packs onto fewest hops and promotes surplus phones to standbys).
///
/// # Errors
/// Returns [`flm_common::Error`] if CLI flags, model metadata, peer probes, or DP solving fail.
pub fn execute_cluster_plan_command_with_use_all_nodes(
    args: &ClusterPlanCliArgs,
    use_all_nodes: bool,
) -> Result<ClusterPlanCommandReport> {
    execute_cluster_plan_internal::<fn(&[&str]) -> Result<String>, fn(&str) -> Option<u32>>(
        args,
        use_all_nodes,
        AdbProbeSource::Live,
    )
}

/// Executes `flm cluster plan` using an injectable legacy ADB command runner for deterministic
/// testing of `--adb-probe` without touching live USB devices.
///
/// # Errors
/// Returns [`flm_common::Error`] if CLI flags, model metadata, ADB probing, or DP solving fail.
pub fn execute_cluster_plan_with_adb_runner<F>(
    args: &ClusterPlanCliArgs,
    use_all_nodes: bool,
    run_adb: F,
) -> Result<ClusterPlanCommandReport>
where
    F: FnMut(&[&str]) -> Result<String>,
{
    execute_cluster_plan_internal::<F, fn(&str) -> Option<u32>>(
        args,
        use_all_nodes,
        AdbProbeSource::LegacyRunner(run_adb),
    )
}

/// Executes `flm cluster plan` using an injectable rich ADB runner (`devices -l`, `forward --list`,
/// batched shell probe) plus USB sysfs speed lookup for deterministic heterogeneous fleet testing.
///
/// # Errors
/// Returns [`flm_common::Error`] if CLI flags, model metadata, ADB probing, or DP solving fail.
pub fn execute_cluster_plan_with_rich_adb_runner<F, S>(
    args: &ClusterPlanCliArgs,
    use_all_nodes: bool,
    run_adb: F,
    usb_speed_lookup: S,
) -> Result<ClusterPlanCommandReport>
where
    F: FnMut(&[&str]) -> Result<String>,
    S: FnMut(&str) -> Option<u32>,
{
    execute_cluster_plan_internal(
        args,
        use_all_nodes,
        AdbProbeSource::RichRunner {
            run_adb,
            usb_speed_lookup,
        },
    )
}

fn execute_cluster_plan_internal<F, S>(
    args: &ClusterPlanCliArgs,
    use_all_nodes: bool,
    source: AdbProbeSource<F, S>,
) -> Result<ClusterPlanCommandReport>
where
    F: FnMut(&[&str]) -> Result<String>,
    S: FnMut(&str) -> Option<u32>,
{
    if args.context == 0 {
        return Err(Error::Config(
            "`--context` must be at least 1 token".to_owned(),
        ));
    }
    if args.microbatch == 0 {
        return Err(Error::Config(
            "`--microbatch` must be at least 1 token".to_owned(),
        ));
    }
    if args.prompt_tokens == 0 {
        return Err(Error::Config(
            "`--prompt-tokens` must be at least 1 token".to_owned(),
        ));
    }
    let bits_override = parse_bits_override(args.bits.as_deref())?;
    let activation_dtype = WireActivationDType::parse(&args.activation_dtype)
        .map_err(|e| Error::Config(e.to_string()))?;
    let topology =
        PipelineTopology::parse(&args.topology).map_err(|e| Error::Config(e.to_string()))?;
    let head_mode = parse_head_role_mode(&args.head_mode)?;

    let workdir = resolve_workdir_or_current(args.workdir.as_deref());
    let profile = resolve_model_profile(&args.model, args.arch.as_deref(), bits_override)?;
    let resolved_fleet = resolve_fleet_nodes_with_source(args, &workdir, source)?;
    let fleet = resolved_fleet.nodes;
    let probed_serials = resolved_fleet.probed_serials;
    let probed_devices = resolved_fleet.probed_devices;

    // Crucial: when `--use-all-nodes` is set, pass `assign_spare_nodes_as_standbys: false` to the
    // DP solver so `choose_optimal_stage_count` picks `max_feasible_k = min(viable_nodes, layers)`
    // instead of stopping early at an 8-stage plateau and demoting healthy phones to standbys.
    let options = ClusterPlanOptions {
        context_len: args.context,
        kv_bytes_per_elem: DEFAULT_PLAN_KV_ELEM_BYTES,
        max_sessions: 1,
        runtime_overhead_bytes_per_node: DEFAULT_PLAN_RUNTIME_OVERHEAD_BYTES,
        head_mode,
        activation_dtype,
        topology,
        prefill_microbatch_tokens: args.microbatch,
        speculative_draft_k: args.draft_k,
        prompt_tokens_estimate: args.prompt_tokens,
        assign_spare_nodes_as_standbys: !args.no_standby && !use_all_nodes,
        sort_nodes_by_ram: args.sort_by_ram,
        minimize_hops: !use_all_nodes,
    };

    let (mut viable_fleet, starved_nodes, min_viable_bytes) =
        partition_viable_and_starved_nodes(&profile, &fleet, &options);
    enforce_sdk_and_idle_head_priority(&profile, &options, &mut viable_fleet, &probed_devices);
    let mut plan = match solve_multi_phone_cluster_plan(&profile, &viable_fleet, &options) {
        Ok(direct) => direct,
        Err(
            ClusterPlanError::InsufficientClusterMemory { .. }
            | ClusterPlanError::StorageBindingExceeded { .. },
        ) => plan_context_ladder(&profile, &viable_fleet, &options)?.plan,
        Err(other) => return Err(other.into()),
    };

    if use_all_nodes && !args.no_standby {
        promote_excess_viable_spares_to_standby(&mut plan);
    }
    plan.advisories.extend(resolved_fleet.advisories);

    for starved in &starved_nodes {
        let usable = starved.effective_usable_ram_bytes();
        let serial_suffix = probed_serials
            .get(&starved.name)
            .map_or_else(String::new, |s| format!(" ({s})"));
        plan.assignments.push(PlannedPhoneAssignment {
            name: starved.name.clone(),
            url: starved.url.clone(),
            token_ref: starved.token_ref.clone(),
            role: PlannedNodeRole::Spare,
            layers: None,
            next_ring_hop_url: None,
            usable_ram_bytes: usable,
            resident_weight_bytes: 0,
            ple_disk_bytes: 0,
            state_bytes: 0,
            overhead_bytes: 0,
            total_used_bytes: 0,
            headroom_bytes: usable,
            active_bytes_per_token: 0,
            estimated_compute_ms_per_token: 0.0,
            shard_files: Vec::new(),
        });
        plan.advisories.push(format!(
            "Left '{}'{serial_suffix} as spare: usable RAM ({}) is below minimum 1-layer + runtime overhead requirement ({}).",
            starved.name,
            format_bytes_compact(usable),
            format_bytes_compact(min_viable_bytes),
        ));
    }

    let head_placement_toml = plan.to_head_placement_toml()?;
    let bootstrap_commands =
        build_bootstrap_commands(&plan, &plan.model_name, &probed_serials, &probed_devices);

    Ok(ClusterPlanCommandReport {
        plan,
        head_placement_toml,
        bootstrap_commands,
        probed_serials,
        probed_devices,
    })
}

/// Runs `flm cluster plan` and prints `--json`, `--emit-bootstrap`, `--emit-toml`, or a summary table.
///
/// # Errors
/// Returns [`flm_common::Error`] if [`execute_cluster_plan_command`] fails.
pub fn run_cluster_plan_cmd(
    args: &ClusterPlanCliArgs,
    json: bool,
) -> Result<ClusterPlanCommandReport> {
    run_cluster_plan_cmd_with_use_all_nodes(args, false, json)
}

/// Runs `flm cluster plan` honoring `--use-all-nodes` and formats output.
///
/// # Errors
/// Returns [`flm_common::Error`] if [`execute_cluster_plan_command_with_use_all_nodes`] fails.
pub fn run_cluster_plan_cmd_with_use_all_nodes(
    args: &ClusterPlanCliArgs,
    use_all_nodes: bool,
    json: bool,
) -> Result<ClusterPlanCommandReport> {
    let report = execute_cluster_plan_command_with_use_all_nodes(args, use_all_nodes)?;
    if json {
        crate::out_json!(&report);
    } else if args.emit_bootstrap {
        let script = super::bootstrap::format_cluster_bootstrap_python(&report)?;
        crate::out_print!("{script}");
    } else if args.emit_toml {
        let bundle = format_cluster_plan_toml_bundle(&report);
        crate::out_print!("{bundle}");
    } else {
        let table = format_cluster_plan_table(&report);
        crate::out_println!("{table}");
    }
    Ok(report)
}
