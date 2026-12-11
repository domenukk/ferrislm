#![forbid(unsafe_code)]
//! Unified cluster peer pairing, parallel status probing, and multi-phone placement planner CLI
//! (`L162.A.1`, `docs/design/serve.md` §16.17).
//!
//! Implements `flm pair <uri>`, `flm serve --pair-listen`, and `flm cluster` (`status`, `peers`,
//! `pair`, `remove`, `plan`).

use std::{
    net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket},
    path::{Path, PathBuf},
};

use clap::{Args, Subcommand};
use flm_chat::universal_mesh::{
    MeshPairingUri, normalize_mesh_node_slug, register_cluster_peer_in_config,
};
use flm_common::{Error, Result};
use flm_config::{
    CONFIG_FILE_NAME, FlmConfig,
    placement::{ClusterPeerRoles, LayerRangeSpec},
};
use serde::{Deserialize, Serialize};

pub mod adb_probe;
pub mod bench;
pub mod bootstrap;
pub mod plan;
pub mod probe;
mod secrets;

pub use adb_probe::{
    ADB_BATCHED_PROBE_SHELL_CMD, ADB_PROBE_DEVICE_TIMEOUT_SECS, AdbDeviceDescriptor,
    AdbFleetProbeReport, ForeignAdbForward, MAX_CONCURRENT_ADB_PROBES, ProbedAdbPhone,
    SkippedAdbPhone, compute_adb_usable_ram_bytes, normalize_adb_serial_list,
    parse_adb_devices_long_output, parse_adb_devices_output, parse_adb_forward_list_output,
    parse_batched_adb_probe_output, parse_linux_usb_sysfs_speed_mbps, parse_proc_meminfo_bytes,
    probe_adb_fleet_live, probe_adb_fleet_live_report, probe_adb_fleet_rich_with_runner,
    probe_adb_fleet_with_runner, probed_phones_to_node_specs, probed_phones_to_ranked_node_specs,
    read_linux_usb_speed_mbps, resolve_adb_probe_serials,
};
pub use bench::{
    ClusterBenchCliArgs, ClusterBenchReport, LiveRingForwardReport, PhoneBenchEntry,
    WirePayloadSummary, execute_cluster_bench_command, format_cluster_bench_table,
    run_cluster_bench_cmd,
};
pub use bootstrap::format_cluster_bootstrap_python;
pub use plan::{
    ClusterPlanCliArgs, ClusterPlanCommandReport, PhoneBootstrapCommand,
    execute_cluster_plan_command, execute_cluster_plan_command_with_use_all_nodes,
    execute_cluster_plan_with_adb_runner, execute_cluster_plan_with_rich_adb_runner,
    format_cluster_plan_table, format_cluster_plan_toml_bundle, min_viable_node_ram_bytes,
    run_cluster_plan_cmd, run_cluster_plan_cmd_with_use_all_nodes,
};
use probe::list_peers_without_probing;
pub use probe::{
    ClusterPeerStatusEntry, ClusterStatusReport, MAX_PARALLEL_PEER_PROBES, PeerReachability,
    format_cluster_status_table, format_peer_device_power, probe_all_peers_parallel,
};
pub(crate) use secrets::upsert_secret_in_local_toml;
use secrets::{
    peer_secret_env_var_name, persist_local_secret_in_workdir, remove_local_secret_from_workdir,
};

use super::assistant_cmd::resolve_workdir_or_current;

/// Local secrets override filename in a workspace.
pub(super) const AGENT_LOCAL_TOML_FILENAME: &str = "agent.local.toml";
/// Optional `.flm` workspace config directory name.
const FLM_DIR_NAME: &str = ".flm";
/// Optional `.ferrislm` workspace config directory name.
const FERRISLM_DIR_NAME: &str = ".ferrislm";
/// Prefix for randomly generated `flm serve --pair-listen` pairing tokens.
const GENERATED_PAIR_TOKEN_PREFIX: &str = "flm_pair_";
/// Prefix for environment variable names storing paired peer tokens.
pub(super) const ENV_PEER_TOKEN_PREFIX: &str = "FLM_PEER_TOKEN_";
/// RFC 5737 TEST-NET-1 target used only for routing-table interface selection (`UdpSocket::connect`).
const ROUTING_PROBE_SOCKET_ADDR: SocketAddr =
    SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)), 80);

/// Arguments for `flm pair <uri>` and `flm cluster pair <uri>` (`L162.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct PairCliArgs {
    /// `flm-node://pair?url=...&token=...&name=...` pairing URI.
    pub uri: String,
    /// Optional role comma-list override (`routing,pipeline,mcp`).
    #[arg(long)]
    pub roles: Option<String>,
    /// Optional workspace directory override.
    #[arg(long)]
    pub workdir: Option<PathBuf>,
}

/// Arguments for `flm cluster` (`L162.A.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Args)]
pub struct ClusterCliArgs {
    /// Optional cluster subcommand (`status` when omitted).
    #[command(subcommand)]
    pub command: Option<ClusterSubcommand>,
    /// Optional workspace directory override.
    #[arg(long, global = true)]
    pub workdir: Option<PathBuf>,
}

/// Subcommands under `flm cluster` (`L162.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Subcommand)]
pub enum ClusterSubcommand {
    /// Probe and display status of all configured cluster peers (`GET /v1/flm/capabilities`, `GET /v1/flm/stats`).
    Status,
    /// List configured cluster peers without network probing.
    Peers,
    /// Pair a cluster peer from a `flm-node://pair?...` URI.
    Pair(PairCliArgs),
    /// Remove a paired cluster peer by name.
    Remove {
        /// Peer name to remove.
        name: String,
    },
    /// Solve an optimal layer-range sharding plan across 1..=64 heterogeneous phones.
    Plan {
        /// Planner model, fleet, context, topology, and output options.
        #[command(flatten)]
        args: Box<ClusterPlanCliArgs>,
        /// Spread active decoder layers across every available phone instead of packing onto the
        /// fewest ring hops and promoting surplus phones to hot-standby replicas.
        #[arg(long)]
        use_all_nodes: bool,
    },
    /// Benchmark per-phone RTT/jitter, detect straggler phones, and time live ring forwards.
    Bench(Box<ClusterBenchCliArgs>),
}

/// Structured report emitted by `flm pair <uri>` (`L162.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairCommandReport {
    /// Sanitized peer name registered in `[placement].peers`.
    pub peer_name: String,
    /// Base HTTP/HTTPS URL registered in `[placement].peers`.
    pub peer_url: String,
    /// Registered `[mcp.servers.<id>]` identifier when the `mcp` role is enabled.
    pub mcp_server_id: Option<String>,
    /// Enabled role tokens (`routing`, `pipeline`, `mcp`).
    pub roles: Vec<String>,
    /// Workspace `agent.toml` path where the peer was persisted.
    pub config_path: PathBuf,
}

/// Selects the highest-priority non-loopback LAN host string from `(iface_name, ip)` pairs.
///
/// Orders wired Ethernet (`eth*`, `enx*`) before USB-LAN (`usb*`, `rndis*`, `ncm*`),
/// Wi-Fi (`wlan*`, `en*`), and overlay networks while skipping loopback, link-local,
/// cellular (`rmnet*`, `pdp_ip*`), and tunnel (`tun*`) interfaces.
#[must_use]
pub fn select_preferred_lan_host(interfaces: &[(String, IpAddr)]) -> Option<String> {
    use flm_serve::embedded::{
        IFACE_PRIORITY_CELLULAR_OR_TUNNEL, IFACE_PRIORITY_SKIP, network_interface_priority,
    };

    let best = interfaces
        .iter()
        .enumerate()
        .filter_map(|(idx, (name, ip))| {
            if ip.is_loopback() || ip.is_unspecified() {
                return None;
            }
            let is_link_local = match *ip {
                IpAddr::V4(v4) => v4.is_link_local(),
                IpAddr::V6(v6) => (v6.segments()[0] & 0xffc0) == 0xfe80,
            };
            if is_link_local {
                return None;
            }
            let priority = network_interface_priority(name);
            if priority == IFACE_PRIORITY_SKIP || priority >= IFACE_PRIORITY_CELLULAR_OR_TUNNEL {
                return None;
            }
            Some((priority, u8::from(ip.is_ipv6()), idx, *ip))
        })
        .min_by_key(|&(priority, family_rank, idx, _ip)| (priority, family_rank, idx));

    best.map(|(_priority, _family, _idx, ip)| match ip {
        IpAddr::V4(v4) => v4.to_string(),
        IpAddr::V6(v6) => format!("[{v6}]"),
    })
}

fn resolve_routable_or_loopback_host(bind_host: &str) -> String {
    let trimmed = bind_host.trim();
    if trimmed.is_empty() || trimmed == "0.0.0.0" || trimmed == "::" || trimmed == "[::]" {
        let discovered = flm_serve::embedded::discover_host_network_interfaces();
        if let Some(preferred_lan) = select_preferred_lan_host(&discovered) {
            return preferred_lan;
        }
        match UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)) {
            Ok(sock) => match sock.connect(ROUTING_PROBE_SOCKET_ADDR) {
                Ok(()) => match sock.local_addr() {
                    Ok(local_addr) => {
                        let ip = local_addr.ip();
                        if !ip.is_unspecified() {
                            return match ip {
                                IpAddr::V4(v4) => v4.to_string(),
                                IpAddr::V6(v6) => format!("[{v6}]"),
                            };
                        }
                    }
                    Err(err) => {
                        tracing::debug!(%err, "UDP probe local_addr fallback to localhost");
                    }
                },
                Err(err) => {
                    tracing::debug!(%err, "UDP probe connect fallback to localhost");
                }
            },
            Err(err) => {
                tracing::debug!(%err, "UDP probe bind fallback to localhost");
            }
        }
        return Ipv4Addr::LOCALHOST.to_string();
    }
    if trimmed.contains(':') && !trimmed.starts_with('[') && !trimmed.ends_with(']') {
        format!("[{trimmed}]")
    } else {
        trimmed.to_owned()
    }
}

fn generate_random_pair_token() -> std::result::Result<String, String> {
    use ring::rand::{SecureRandom as _, SystemRandom};
    let mut random_bytes = [0u8; 32];
    SystemRandom::new()
        .fill(&mut random_bytes)
        .map_err(|_unspecified| {
            "OS CSPRNG failed generating 256-bit cluster pairing token".to_owned()
        })?;
    Ok(format!(
        "{GENERATED_PAIR_TOKEN_PREFIX}{}",
        hex::encode(random_bytes)
    ))
}

/// Constructs a unified [`MeshPairingUri`] for `flm serve --pair-listen` (`L162.A.1`, `L162.E.1`).
///
/// # Errors
/// Returns an error string if CSPRNG generation, the node name, or resulting endpoint fails validation.
pub fn build_serve_pairing_uri(
    host: &str,
    port: u16,
    node_name: &str,
    token: Option<&str>,
    worker_layer_range: Option<LayerRangeSpec>,
) -> std::result::Result<MeshPairingUri, String> {
    let advertise_host = resolve_routable_or_loopback_host(host);
    let endpoint = format!("http://{advertise_host}:{port}/mcp");
    let effective_token = match token.map(str::trim).filter(|s| !s.is_empty()) {
        Some(explicit) => explicit.to_owned(),
        None => generate_random_pair_token()?,
    };
    let effective_name = match normalize_mesh_node_slug(node_name) {
        Ok(slug) if !slug.is_empty() => node_name.trim(),
        Ok(_empty) => "flm-node",
        Err(err) => {
            tracing::debug!(%err, "normalize_mesh_node_slug fallback to flm-node");
            "flm-node"
        }
    };
    let roles = if worker_layer_range.is_some() {
        ClusterPeerRoles::pipeline_only()
    } else {
        ClusterPeerRoles::all()
    };
    MeshPairingUri::new(effective_name, endpoint, effective_token)
        .map(|uri| uri.with_roles(roles).with_layer_range(worker_layer_range))
}

/// Inspects process argv for `--pair-listen` and `--node-name <slug>` flags (`L162.A.1`).
#[must_use]
pub fn detect_serve_pair_listen_flags() -> (bool, Option<String>) {
    detect_serve_pair_listen_flags_from_iter(std::env::args())
}

/// Inspects an arbitrary argument iterator for `--pair-listen` and `--node-name <slug>` (`L162.A.1`).
#[must_use]
pub fn detect_serve_pair_listen_flags_from_iter<I, S>(iter: I) -> (bool, Option<String>)
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let args: Vec<String> = iter.into_iter().map(|s| s.as_ref().to_owned()).collect();
    let mut pair_listen = false;
    let mut node_name = None;
    let mut idx = 0usize;
    while let Some(arg_str) = args.get(idx) {
        let arg = arg_str.as_str();
        if arg == "--" {
            break;
        }
        if arg == "--pair-listen" {
            pair_listen = true;
        } else if let Some(val) = arg.strip_prefix("--pair-listen=") {
            pair_listen = !matches!(
                val.trim().to_ascii_lowercase().as_str(),
                "false" | "0" | "no" | "off"
            );
        } else if arg == "--node-name" {
            if let Some(next_val) = args.get(idx + 1) {
                let trimmed = next_val.trim();
                if !trimmed.is_empty() {
                    node_name = Some(trimmed.to_owned());
                }
                idx += 2;
                continue;
            }
        } else if let Some(val) = arg.strip_prefix("--node-name=") {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                node_name = Some(trimmed.to_owned());
            }
        }
        idx += 1;
    }
    (pair_listen, node_name)
}

/// Prints the `flm serve --pair-listen` pairing banner when `--pair-listen` is active (`L162.A.1`, `L162.E.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if the pairing URI cannot be constructed.
pub fn maybe_print_serve_pairing_banner(
    host: &str,
    port: u16,
    model_name: &str,
    pair_listen: bool,
    node_name: Option<&str>,
    token: Option<&str>,
    worker_layer_range: Option<LayerRangeSpec>,
) -> Result<Option<MeshPairingUri>> {
    let (env_pair_listen, env_node_name) = detect_serve_pair_listen_flags();
    if !pair_listen && !env_pair_listen {
        return Ok(None);
    }
    let effective_name = node_name.or(env_node_name.as_deref()).unwrap_or(model_name);
    let uri = build_serve_pairing_uri(host, port, effective_name, token, worker_layer_range)
        .map_err(Error::Config)?;
    let uri_str = uri.to_uri_string();
    crate::out_println!("  Mesh Pairing URI: {uri_str}");
    crate::out_println!("  Pair from another node: flm pair \"{uri_str}\"");
    Ok(Some(uri))
}

fn resolve_workspace_agent_toml_path(workdir: &Path) -> PathBuf {
    let plain = workdir.join(CONFIG_FILE_NAME);
    if plain.is_file() {
        return plain;
    }
    let dot_flm = workdir.join(FLM_DIR_NAME).join(CONFIG_FILE_NAME);
    if dot_flm.is_file() {
        return dot_flm;
    }
    let dot_ferrislm = workdir.join(FERRISLM_DIR_NAME).join(CONFIG_FILE_NAME);
    if dot_ferrislm.is_file() {
        return dot_ferrislm;
    }
    plain
}

pub(super) fn load_workspace_flm_config(workdir: &Path) -> Result<(PathBuf, FlmConfig)> {
    let config_path = resolve_workspace_agent_toml_path(workdir);
    if config_path.is_file() {
        let raw = std::fs::read_to_string(&config_path).map_err(Error::Io)?;
        let cfg = FlmConfig::from_toml(&raw).map_err(|e| {
            Error::Config(format!(
                "failed parsing workspace config `{}`: {e}",
                config_path.display()
            ))
        })?;
        return Ok((config_path, cfg));
    }
    Ok((config_path, FlmConfig::default()))
}

fn save_workspace_flm_config(config_path: &Path, config: &FlmConfig) -> Result<()> {
    config
        .placement
        .validate()
        .map_err(|e| Error::Config(e.to_string()))?;
    let serialized = config
        .to_toml()
        .map_err(|e| Error::Config(format!("failed serializing agent.toml: {e}")))?;
    if let Some(parent) = config_path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        std::fs::create_dir_all(parent).map_err(Error::Io)?;
    }
    std::fs::write(config_path, serialized).map_err(Error::Io)
}

/// Executes `flm pair <uri>` and persists the unified peer into `<workdir>/agent.toml` (`L162.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if the URI or `--roles` override is invalid, or
/// [`flm_common::Error::Io`] if writing `<workdir>/agent.toml` fails.
pub fn execute_pair_command(args: &PairCliArgs) -> Result<PairCommandReport> {
    let mut parsed = MeshPairingUri::parse(&args.uri).map_err(Error::Config)?;
    if let Some(ref roles_raw) = args.roles {
        parsed.roles = ClusterPeerRoles::parse_query_value(roles_raw).map_err(Error::Config)?;
    }
    let workdir = resolve_workdir_or_current(args.workdir.as_deref());
    let (config_path, mut config) = load_workspace_flm_config(&workdir)?;
    let peer_cfg = register_cluster_peer_in_config(&mut config, &parsed).map_err(Error::Config)?;
    save_workspace_flm_config(&config_path, &config)?;

    let raw_token = parsed.token.trim();
    if !raw_token.starts_with("env:") && !raw_token.starts_with("keychain:") {
        let env_var = peer_secret_env_var_name(&peer_cfg.name);
        persist_local_secret_in_workdir(&workdir, &env_var, raw_token)?;
    }

    let mcp_server_id = peer_cfg
        .roles
        .mcp_tools
        .then(|| format!("node_{}", peer_cfg.name));
    let roles = peer_cfg
        .roles
        .enabled_tokens()
        .into_iter()
        .map(str::to_owned)
        .collect();
    Ok(PairCommandReport {
        peer_name: peer_cfg.name,
        peer_url: peer_cfg.url,
        mcp_server_id,
        roles,
        config_path,
    })
}

/// Runs `flm pair <uri>` and prints human-readable or `--json` output (`L162.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if [`execute_pair_command`] fails.
pub fn run_pair_cmd(args: &PairCliArgs, json: bool) -> Result<PairCommandReport> {
    let report = execute_pair_command(args)?;
    if json {
        crate::out_json!(&report);
    } else {
        let roles_joined = report.roles.join(",");
        let mcp_note = report
            .mcp_server_id
            .as_deref()
            .map_or_else(String::new, |id| format!(" (MCP server `{id}`)"));
        crate::out_println!(
            "Paired cluster peer `{}` at `{}` [roles={}]{} in `{}`.",
            report.peer_name,
            report.peer_url,
            roles_joined,
            mcp_note,
            report.config_path.display()
        );
    }
    Ok(report)
}

/// Executes `flm cluster` asynchronously (`status`, `peers`, `pair`, `remove`) (`L162.A.1`).
///
/// Uses bounded 16-way parallel probing via `spawn_blocking` so 20..=64 phones complete in ~1 RTT.
///
/// # Errors
/// Returns [`flm_common::Error`] if workspace config loading/saving fails or a peer to remove does
/// not exist. Individual unreachable peers during `status` do not fail the command.
pub async fn execute_cluster_command_async(args: &ClusterCliArgs) -> Result<ClusterStatusReport> {
    let args_owned = args.clone();
    tokio::task::spawn_blocking(move || execute_cluster_command(&args_owned))
        .await
        .map_err(|err| Error::Config(format!("cluster command task join failed: {err}")))?
}

/// Synchronously executes `flm cluster` (`status`, `peers`, `pair`, `remove`) with bounded
/// 16-thread parallel HTTP peer probing (`L162.A.1`).
///
/// Safe to invoke both outside and inside an active Tokio runtime.
///
/// # Errors
/// Returns [`flm_common::Error`] if config I/O fails, a removed peer is absent, or `Plan` is passed
/// (use [`execute_cluster_plan_command`] / [`run_cluster_plan_cmd`] for `Plan`).
pub fn execute_cluster_command(args: &ClusterCliArgs) -> Result<ClusterStatusReport> {
    let workdir = resolve_workdir_or_current(args.workdir.as_deref());
    match args.command.clone().unwrap_or(ClusterSubcommand::Status) {
        ClusterSubcommand::Pair(mut pair_args) => {
            if pair_args.workdir.is_none() {
                pair_args.workdir = Some(workdir.clone());
            }
            let pair_report = execute_pair_command(&pair_args)?;
            tracing::debug!(peer = %pair_report.peer_name, "Paired cluster peer");
            let (_cfg_path, config) = load_workspace_flm_config(&workdir)?;
            probe_all_peers_parallel(&config, &workdir)
        }
        ClusterSubcommand::Remove { name } => {
            let (config_path, mut config) = load_workspace_flm_config(&workdir)?;
            if !super::mcp::client::remove_cluster_peer(&mut config, &name) {
                return Err(Error::Config(format!(
                    "cluster peer `{name}` not found in `{}`",
                    config_path.display()
                )));
            }
            save_workspace_flm_config(&config_path, &config)?;
            let sanitized = match normalize_mesh_node_slug(&name) {
                Ok(slug) => slug,
                Err(err) => {
                    tracing::debug!(%name, %err, "Peer name was not a canonical slug during remove");
                    name.trim().to_owned()
                }
            };
            let env_var = peer_secret_env_var_name(&sanitized);
            remove_local_secret_from_workdir(&workdir, &env_var)?;
            Ok(list_peers_without_probing(&config))
        }
        ClusterSubcommand::Peers => {
            let (_cfg_path, config) = load_workspace_flm_config(&workdir)?;
            Ok(list_peers_without_probing(&config))
        }
        ClusterSubcommand::Status => {
            let (_cfg_path, config) = load_workspace_flm_config(&workdir)?;
            probe_all_peers_parallel(&config, &workdir)
        }
        ClusterSubcommand::Plan {
            args: mut plan_args,
            use_all_nodes,
        } => {
            if plan_args.workdir.is_none() {
                plan_args.workdir = Some(workdir);
            }
            let solved =
                execute_cluster_plan_command_with_use_all_nodes(&plan_args, use_all_nodes)?;
            let placement = solved
                .plan
                .to_head_placement_config()
                .map_err(|e| Error::Config(e.to_string()))?;
            let synthetic_cfg = FlmConfig {
                placement,
                ..FlmConfig::default()
            };
            Ok(list_peers_without_probing(&synthetic_cfg))
        }
        ClusterSubcommand::Bench(mut bench_args) => {
            if bench_args.workdir.is_none() {
                bench_args.workdir = Some(workdir.clone());
            }
            let bench_report = execute_cluster_bench_command(&bench_args)?;
            tracing::debug!(
                healthy = bench_report.healthy_peers,
                stragglers = bench_report.straggler_count,
                "Completed flm cluster bench"
            );
            let (_cfg_path, config) = load_workspace_flm_config(&workdir)?;
            Ok(list_peers_without_probing(&config))
        }
    }
}

/// Runs `flm cluster` and prints human-readable or `--json` output (`L162.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if [`execute_cluster_command`], [`run_cluster_plan_cmd`], or
/// [`run_cluster_bench_cmd`] fails.
pub fn run_cluster_cmd(args: &ClusterCliArgs, json: bool) -> Result<ClusterStatusReport> {
    if let Some(ClusterSubcommand::Bench(ref bench_box)) = args.command {
        let mut bench_args = (**bench_box).clone();
        if bench_args.workdir.is_none() {
            bench_args.workdir.clone_from(&args.workdir);
        }
        let bench_report = run_cluster_bench_cmd(&bench_args, json)?;
        tracing::debug!(
            healthy = bench_report.healthy_peers,
            stragglers = bench_report.straggler_count,
            "Printed flm cluster bench report"
        );
        let workdir = resolve_workdir_or_current(bench_args.workdir.as_deref());
        let (_cfg_path, cfg) = load_workspace_flm_config(&workdir)?;
        return Ok(list_peers_without_probing(&cfg));
    }
    if let Some(ClusterSubcommand::Plan {
        args: ref plan_box,
        use_all_nodes,
    }) = args.command
    {
        let mut plan_args = (**plan_box).clone();
        if plan_args.workdir.is_none() {
            plan_args.workdir.clone_from(&args.workdir);
        }
        let solved = run_cluster_plan_cmd_with_use_all_nodes(&plan_args, use_all_nodes, json)?;
        let placement = solved
            .plan
            .to_head_placement_config()
            .map_err(|e| Error::Config(e.to_string()))?;
        let cfg = FlmConfig {
            placement,
            ..FlmConfig::default()
        };
        return Ok(list_peers_without_probing(&cfg));
    }
    let report = execute_cluster_command(args)?;
    if json {
        crate::out_json!(&report);
    } else {
        let table = format_cluster_status_table(&report);
        crate::out_println!("{table}");
    }
    Ok(report)
}

#[derive(Debug, clap::Parser)]
#[command(name = "flm", disable_help_subcommand = true)]
struct StandalonePairOrClusterCli {
    #[arg(long, global = true)]
    json: bool,
    #[arg(short, long, global = true)]
    quiet: bool,
    #[command(subcommand)]
    command: StandalonePairOrClusterCommand,
}

#[derive(Debug, Subcommand)]
enum StandalonePairOrClusterCommand {
    /// Pair a peer node from an `flm-node://pair?...` URI (`L162.A.1`).
    Pair(PairCliArgs),
    /// Inspect, plan, and manage distributed cluster peers (`L162.A.1`).
    Cluster(ClusterCliArgs),
}

fn is_value_taking_global_flag(flag: &str) -> bool {
    matches!(
        flag,
        "--backend"
            | "--store-dir"
            | "--log-level"
            | "--log-file"
            | "--moe-prefetch"
            | "--memory-mode"
            | "--max-ram"
            | "--leave-free-ram"
            | "-r"
            | "--resume-id"
            | "--agent-profile"
            | "--command"
            | "--format"
            | "--worktree"
    )
}

/// Intercepts `flm pair ...` and `flm cluster ...` invocations before top-level CLI dispatch (`L162.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if argument parsing or command execution fails.
pub fn try_dispatch_cluster_or_pair_cli<I, S>(iter: I) -> Result<Option<()>>
where
    I: IntoIterator<Item = S>,
    S: Into<std::ffi::OsString> + Clone,
{
    let raw_args: Vec<std::ffi::OsString> = iter.into_iter().map(Into::into).collect();
    let mut subcmd_idx: Option<usize> = None;
    let mut idx = 1usize;
    while let Some(os) = raw_args.get(idx) {
        let Some(tok) = os.to_str() else {
            idx += 1;
            continue;
        };
        if tok == "--" {
            break;
        }
        if is_value_taking_global_flag(tok) {
            idx += 2;
            continue;
        }
        if tok.starts_with('-') {
            idx += 1;
            continue;
        }
        subcmd_idx = Some(idx);
        break;
    }
    let Some(found_idx) = subcmd_idx else {
        return Ok(None);
    };
    let subcmd_token = raw_args.get(found_idx).and_then(|os| os.to_str());
    if !matches!(subcmd_token, Some("pair" | "cluster")) {
        return Ok(None);
    }
    let mut standalone_args = Vec::with_capacity(raw_args.len());
    if let Some(arg0) = raw_args.first() {
        standalone_args.push(arg0.clone());
    }
    for pre_arg in raw_args.get(1..found_idx).unwrap_or(&[]) {
        if matches!(pre_arg.to_str(), Some("--json" | "-q" | "--quiet")) {
            standalone_args.push(pre_arg.clone());
        }
    }
    if let Some(tail) = raw_args.get(found_idx..) {
        standalone_args.extend_from_slice(tail);
    }
    let parsed = <StandalonePairOrClusterCli as clap::Parser>::try_parse_from(standalone_args)
        .map_err(|e| Error::Config(e.to_string()))?;
    crate::output::init(parsed.quiet, parsed.json);
    match parsed.command {
        StandalonePairOrClusterCommand::Pair(pair_args) => {
            let report = run_pair_cmd(&pair_args, parsed.json)?;
            tracing::debug!(peer = %report.peer_name, "Dispatched flm pair command");
            Ok(Some(()))
        }
        StandalonePairOrClusterCommand::Cluster(cluster_args) => {
            let report = run_cluster_cmd(&cluster_args, parsed.json)?;
            tracing::debug!(
                total_peers = report.total_peers,
                "Dispatched flm cluster command"
            );
            Ok(Some(()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_PORT: u16 = 8080;
    const TEST_LAYER_START: usize = 12;
    const TEST_LAYER_END: usize = 24;

    #[test]
    fn test_build_serve_pairing_uri_propagates_worker_layer_range()
    -> std::result::Result<(), String> {
        let worker_uri = build_serve_pairing_uri(
            "127.0.0.1",
            TEST_PORT,
            "worker-node",
            Some("tok_worker"),
            Some(LayerRangeSpec {
                start: TEST_LAYER_START,
                end: TEST_LAYER_END,
            }),
        )?;
        assert_eq!(
            worker_uri.layer_range,
            Some(LayerRangeSpec {
                start: TEST_LAYER_START,
                end: TEST_LAYER_END,
            })
        );
        assert_eq!(worker_uri.roles, ClusterPeerRoles::pipeline_only());
        let rendered = worker_uri.to_uri_string();
        assert!(
            rendered.contains("layers=12..24"),
            "expected layers=12..24 in pairing URI, got: {rendered}"
        );
        assert!(
            rendered.contains("roles=pipeline"),
            "expected roles=pipeline in pairing URI, got: {rendered}"
        );

        let full_uri =
            build_serve_pairing_uri("127.0.0.1", TEST_PORT, "full-node", Some("tok_full"), None)?;
        assert_eq!(full_uri.layer_range, None);
        assert_eq!(full_uri.roles, ClusterPeerRoles::all());
        assert!(!full_uri.to_uri_string().contains("layers="));
        Ok(())
    }
}
