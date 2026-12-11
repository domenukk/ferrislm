//! Turnkey zero-dependency typed Python 3 fleet bootstrap emitter for
//! `flm cluster plan --emit-bootstrap`.
//!
//! Embeds the exact Rust-solved [`MultiPhoneClusterPlan`], validated head `agent.toml`, per-phone
//! `O(1)` ring-neighbor worker `agent.toml` files, selective `flm pull --layers` commands, and
//! `flm serve --layers` worker commands alongside `--dry-run`, `--output-dir`, `--model-url`,
//! `--host-map`, `--transport {lan,usb-adb}`, `--serials`, `--exclude-serial`,
//! `--max-parallel-pushes`, `--pack-http-port`, `--expose-gateway`, `--stop`, and `--adb`
//! RAM/thermal verification + config push modes.

#![forbid(unsafe_code)]

mod py_cli;
mod py_core;
mod py_deploy;
mod py_preamble;
mod py_usb_gateway;

use flm_common::{Error, Result};
use flm_config::FlmConfig;
use flm_runtime::cluster_planner::{MultiPhoneClusterPlan, PlannedNodeRole};
use serde::Serialize;

use self::{
    py_cli::PYTHON_BOOTSTRAP_CLI, py_core::PYTHON_BOOTSTRAP_CORE,
    py_deploy::PYTHON_BOOTSTRAP_DEPLOY, py_preamble::PYTHON_BOOTSTRAP_PREAMBLE,
    py_usb_gateway::PYTHON_BOOTSTRAP_USB_GATEWAY,
};
use super::plan::{ClusterPlanCommandReport, PhoneBootstrapCommand};

const PY_LITERAL_EXTRA_CAPACITY: usize = 16;
const PY_DOUBLE_QUOTE: char = '"';
const PY_ESCAPED_BACKSLASH: &str = "\\\\";
const PY_ESCAPED_DOUBLE_QUOTE: &str = "\\\"";
const PY_ESCAPED_NEWLINE: &str = "\\n";
const PY_ESCAPED_CARRIAGE_RETURN: &str = "\\r";
const PY_ESCAPED_TAB: &str = "\\t";

#[derive(Debug, Serialize)]
struct EmbeddedWorkerNode {
    name: String,
    url: String,
    role: String,
    is_head: bool,
    layers: Option<String>,
    next_ring_hop_url: Option<String>,
    usable_ram_bytes: u64,
    total_used_bytes: u64,
    resident_weight_bytes: u64,
    state_bytes: u64,
    agent_toml: String,
    pull_command: String,
    serve_command: String,
    shard_files: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    adb_serial: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    android_sdk_level: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    usb_port: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    usb_bus: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    usb_link_mbps: Option<u32>,
}

#[derive(Debug, Serialize)]
struct EmbeddedBootstrapManifest<'a> {
    plan: &'a MultiPhoneClusterPlan,
    head_node_name: &'a str,
    head_agent_toml: &'a str,
    nodes: Vec<EmbeddedWorkerNode>,
}

fn find_bootstrap_cmd<'a>(
    cmds: &'a [PhoneBootstrapCommand],
    node_name: &str,
) -> Option<&'a PhoneBootstrapCommand> {
    cmds.iter().find(|cmd| cmd.name == node_name)
}

fn build_worker_toml(plan: &MultiPhoneClusterPlan, node_name: &str) -> Result<String> {
    let placement = plan
        .to_worker_placement_config(node_name)
        .map_err(|err| Error::Config(err.to_string()))?;
    let cfg = FlmConfig {
        placement,
        ..FlmConfig::default()
    };
    cfg.to_toml()
        .map_err(|err| Error::Config(format!("failed serializing worker agent.toml: {err}")))
}

fn format_python_double_quoted_literal(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().saturating_add(PY_LITERAL_EXTRA_CAPACITY));
    out.push(PY_DOUBLE_QUOTE);
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str(PY_ESCAPED_BACKSLASH),
            '"' => out.push_str(PY_ESCAPED_DOUBLE_QUOTE),
            '\n' => out.push_str(PY_ESCAPED_NEWLINE),
            '\r' => out.push_str(PY_ESCAPED_CARRIAGE_RETURN),
            '\t' => out.push_str(PY_ESCAPED_TAB),
            c if c.is_control() => {
                use std::fmt::Write as _;
                let code = u32::from(c);
                if let Err(err) = write!(out, "\\u{code:04x}") {
                    tracing::trace!(error = %err, "unexpected control-char escape error");
                }
            }
            c => out.push(c),
        }
    }
    out.push(PY_DOUBLE_QUOTE);
    out
}

/// Renders a self-contained, zero-dependency Python 3 cluster bootstrap script.
///
/// Embeds the solved [`ClusterPlanCommandReport`], head `agent.toml`, per-phone `O(1)`
/// ring-neighbor worker `agent.toml` files, selective `flm pull --layers` and `flm serve --layers`
/// commands, RFC 7335 464XLAT-safe LAN discovery, USB 3.20 ADB loopback ring tunneling, bounded
/// parallel `adb push -z none` transfers, bearer-authenticated `OpenAI` HTTP reverse proxy, and
/// `--stop` teardown for non-excluded swarm serials.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if generating any worker `agent.toml` or serializing the
/// embedded JSON manifest fails.
pub fn format_cluster_bootstrap_python(report: &ClusterPlanCommandReport) -> Result<String> {
    let plan = &report.plan;
    let mut nodes = Vec::with_capacity(plan.assignments.len());

    for assignment in &plan.assignments {
        if matches!(assignment.role, PlannedNodeRole::Spare) {
            continue;
        }
        let Some(cmd) = find_bootstrap_cmd(&report.bootstrap_commands, &assignment.name) else {
            continue;
        };
        let is_head = matches!(
            assignment.role,
            PlannedNodeRole::HeadAndPrimary { .. } | PlannedNodeRole::HeadCoordinator
        );
        let agent_toml = if is_head {
            report.head_placement_toml.clone()
        } else {
            build_worker_toml(plan, &assignment.name)?
        };
        let probed_dev = report.probed_devices.get(&assignment.name);
        nodes.push(EmbeddedWorkerNode {
            name: assignment.name.clone(),
            url: assignment.url.clone(),
            role: cmd.role.clone(),
            is_head,
            layers: assignment.layers.map(|r| r.to_string()),
            next_ring_hop_url: assignment.next_ring_hop_url.clone(),
            usable_ram_bytes: assignment.usable_ram_bytes,
            total_used_bytes: assignment.total_used_bytes,
            resident_weight_bytes: assignment.resident_weight_bytes,
            state_bytes: assignment.state_bytes,
            agent_toml,
            pull_command: cmd.pull_command.clone(),
            serve_command: cmd.serve_command.clone(),
            shard_files: assignment.shard_files.clone(),
            adb_serial: cmd
                .adb_serial
                .clone()
                .or_else(|| report.probed_serials.get(&assignment.name).cloned()),
            android_sdk_level: cmd
                .android_sdk_level
                .or_else(|| probed_dev.and_then(|d| d.android_sdk_level)),
            usb_port: cmd
                .usb_port
                .clone()
                .or_else(|| probed_dev.and_then(|d| d.usb_port.clone())),
            usb_bus: cmd
                .usb_bus
                .clone()
                .or_else(|| probed_dev.and_then(|d| d.usb_bus.clone())),
            usb_link_mbps: cmd
                .usb_link_mbps
                .or_else(|| probed_dev.and_then(|d| d.usb_link_mbps)),
        });
    }

    let embedded = EmbeddedBootstrapManifest {
        plan,
        head_node_name: &plan.head_node_name,
        head_agent_toml: &report.head_placement_toml,
        nodes,
    };
    let manifest_json = serde_json::to_string(&embedded)
        .map_err(|err| Error::Config(format!("failed encoding bootstrap manifest JSON: {err}")))?;
    let manifest_py_literal = format_python_double_quoted_literal(&manifest_json);

    let total_len = PYTHON_BOOTSTRAP_PREAMBLE.len()
        + manifest_py_literal.len()
        + PYTHON_BOOTSTRAP_CORE.len()
        + PYTHON_BOOTSTRAP_USB_GATEWAY.len()
        + PYTHON_BOOTSTRAP_DEPLOY.len()
        + PYTHON_BOOTSTRAP_CLI.len();
    let mut script = String::with_capacity(total_len);
    script.push_str(PYTHON_BOOTSTRAP_PREAMBLE);
    script.push_str(&manifest_py_literal);
    script.push_str(PYTHON_BOOTSTRAP_CORE);
    script.push_str(PYTHON_BOOTSTRAP_USB_GATEWAY);
    script.push_str(PYTHON_BOOTSTRAP_DEPLOY);
    script.push_str(PYTHON_BOOTSTRAP_CLI);
    Ok(script)
}
