// verification-level: V5
//! Gate R integration tests for 16-phone heterogeneous fleet cluster planning, rich `--adb-probe`,
//! text-only GGUF `FitPlan` sizing (lazy `mmproj` exclusion), Strata 6/12/15-phone plans, and
//! coexistence-safe, screen-off, USB-bus-aware `bootstrap.py` deployment.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{path::Path, process::Command};

use flm_cli::{
    backend::fit_planner::compute_fit_plan_for_model_with_caps,
    cmd::cluster::{
        ClusterPlanCliArgs, execute_cluster_plan_command_with_use_all_nodes,
        execute_cluster_plan_with_rich_adb_runner, format_cluster_bootstrap_python,
    },
};
use flm_common::{HostCapabilities, memory_budget::FitStatus};
use flm_config::FlmConfig;
use flm_runtime::cluster_planner::PlannedNodeRole;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const KIB_PER_MIB: u64 = 1024;
const KIB_PER_GIB: u64 = 1024 * KIB_PER_MIB;
const BYTES_PER_GIB: u64 = 1_073_741_824;
const PIXEL_FOLD_AVAIL_7_3_GIB: u64 = 7_838_315_315;
const TARGET_CTX_8K: usize = 8_192;
const TARGET_CTX_4K: usize = 4_096;
const PRESET_QWEN3_NEXT_80B: &str = "qwen3-next-80b-a3b";
const REL_GIGACHAT4_DIR: &str = "../../models/gigachat4-37b-a4b-4bit";
const REL_GPT_OSS_20B_DIR: &str = "../../models/gpt-oss-20b-q4km";
const REL_QWEN35_9B_DIR: &str = "../../models/qwen3.5-9b-q4km";
const REL_QWEN38_27B_DIR: &str = "../../models/qwen3.8-27b-q6k";
const REL_EDGE0_120B_DIR: &str = "../../models/edge0-120b";
const REL_EDGE0_145B_DIR: &str = "../../models/edge0-145b";
const SCRIPT_FILENAME: &str = "bootstrap_fleet16.py";

fn base_plan_args(model: &str) -> ClusterPlanCliArgs {
    ClusterPlanCliArgs {
        model: model.to_owned(),
        phones: None,
        from_peers: false,
        adb_probe: false,
        serials: Vec::new(),
        exclude_serial: Vec::new(),
        arch: None,
        bits: None,
        context: TARGET_CTX_8K,
        activation_dtype: "auto".to_owned(),
        topology: "ring".to_owned(),
        head_mode: "hybrid".to_owned(),
        microbatch: 256,
        draft_k: 4,
        prompt_tokens: 2_048,
        no_standby: false,
        sort_by_ram: false,
        emit_toml: false,
        emit_bootstrap: true,
        workdir: None,
    }
}

fn count_active_stages(
    assignments: &[flm_runtime::cluster_planner::PlannedPhoneAssignment],
) -> usize {
    assignments
        .iter()
        .filter(|a| {
            matches!(
                a.role,
                PlannedNodeRole::HeadAndPrimary { .. }
                    | PlannedNodeRole::HeadCoordinator
                    | PlannedNodeRole::PrimaryWorker { .. }
            )
        })
        .count()
}

fn count_standbys(assignments: &[flm_runtime::cluster_planner::PlannedPhoneAssignment]) -> usize {
    assignments
        .iter()
        .filter(|a| matches!(a.role, PlannedNodeRole::StandbyReplica { .. }))
        .count()
}

fn count_spares(assignments: &[flm_runtime::cluster_planner::PlannedPhoneAssignment]) -> usize {
    assignments
        .iter()
        .filter(|a| matches!(a.role, PlannedNodeRole::Spare))
        .count()
}

#[test]
fn test_use_all_nodes_uses_all_14_healthy_phones_on_15_phone_fleet_with_starved_spare() -> TestResult
{
    // 8 healthy 7G + 1 starved 150M spare at phone-08 + 6 healthy 7G = 15 phones total (14 healthy).
    let fleet_spec = "8x7G,1x150M,6x7G";
    let mut args = base_plan_args(PRESET_QWEN3_NEXT_80B);
    args.phones = Some(fleet_spec.to_owned());
    args.bits = Some("4.5".to_owned());

    // 1. `--use-all-nodes`: ALL 14 healthy phones must get active layers (NOT capped at 8!).
    let all_nodes_report = execute_cluster_plan_command_with_use_all_nodes(&args, true)?;
    assert_eq!(
        count_active_stages(&all_nodes_report.plan.assignments),
        14,
        "expected all 14 healthy phones active under --use-all-nodes: {:?}",
        all_nodes_report
            .plan
            .assignments
            .iter()
            .map(|a| (&a.name, &a.role, a.layers))
            .collect::<Vec<_>>()
    );
    assert_eq!(count_standbys(&all_nodes_report.plan.assignments), 0);
    assert_eq!(count_spares(&all_nodes_report.plan.assignments), 1);
    let total_layers: usize = all_nodes_report
        .plan
        .assignments
        .iter()
        .filter_map(|a| a.layers)
        .map(|r| r.end.saturating_sub(r.start))
        .sum();
    assert_eq!(total_layers, all_nodes_report.plan.num_layers);

    // 2. Default optimal mode (`use_all_nodes = false`): packs onto minimum hops + promotes standbys.
    let optimal_report = execute_cluster_plan_command_with_use_all_nodes(&args, false)?;
    let opt_active = count_active_stages(&optimal_report.plan.assignments);
    let opt_standby = count_standbys(&optimal_report.plan.assignments);
    assert!(
        opt_active < 14 && opt_standby > 0,
        "default optimal mode must pack onto fewer hops ({opt_active}) and promote standbys ({opt_standby})"
    );
    assert_eq!(opt_active + opt_standby, 14);
    assert_eq!(count_spares(&optimal_report.plan.assignments), 1);

    // 3. Also verify on real local `models/gigachat4-37b-a4b-4bit` if checked out locally!
    let gigachat_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(REL_GIGACHAT4_DIR);
    if gigachat_dir.is_dir() {
        let mut g_args = base_plan_args(&gigachat_dir.display().to_string());
        g_args.phones = Some(fleet_spec.to_owned());
        let g_all = execute_cluster_plan_command_with_use_all_nodes(&g_args, true)?;
        assert_eq!(
            count_active_stages(&g_all.plan.assignments),
            14,
            "gigachat4-37b --use-all-nodes must use ALL 14 healthy phones (not 8!)"
        );
        assert_eq!(count_spares(&g_all.plan.assignments), 1);
        FlmConfig::from_toml(&g_all.head_placement_toml)?
            .placement
            .validate()?;

        // 16 healthy phones -> all 16 active stages under --use-all-nodes!
        let mut g16_args = base_plan_args(&gigachat_dir.display().to_string());
        g16_args.phones = Some("16x7G".to_owned());
        let g16 = execute_cluster_plan_command_with_use_all_nodes(&g16_args, true)?;
        assert_eq!(count_active_stages(&g16.plan.assignments), 16);
        assert_eq!(count_standbys(&g16.plan.assignments), 0);
    }
    Ok(())
}

#[test]
fn test_rich_adb_probe_sdk37_head_priority_midprobe_timeout_and_foreign_forwards() -> TestResult {
    let mut args = base_plan_args(PRESET_QWEN3_NEXT_80B);
    args.adb_probe = true;
    args.bits = Some("2.0".to_owned());
    args.exclude_serial = vec!["SER_RESERVED_EXCL".to_owned()];

    let mut invoked_serials: Vec<String> = Vec::new();
    let report = execute_cluster_plan_with_rich_adb_runner(
        &args,
        true,
        |cmd| {
            if cmd == ["devices", "-l"] {
                return Ok("\
List of devices attached
SER_SDK33_BIG    device usb:2-2.1 model:Pixel_Fold
SER_TIMEOUT      device usb:2-2.2 model:Pixel_Fold
SER_BUSY_SDK37   device usb:4-1.1 model:Pixel_Fold
SER_SDK37_A      device usb:4-1.2 model:Pixel_Fold
SER_SDK37_B      device usb:4-1.3 model:Pixel_Fold
SER_SDK37_C      device usb:2-2.3 model:Pixel_Fold
SER_RESERVED_EXCL device usb:4-1.4 model:Pixel_Fold
SER_OFFLINE      offline usb:4-1.5
"
                .to_owned());
            }
            if cmd == ["forward", "--list"] {
                return Ok(
                    "SER_SDK37_A tcp:19998 localabstract:chrome_devtools_remote\n".to_owned(),
                );
            }
            if cmd.len() == 4 && cmd[0] == "-s" && cmd[2] == "shell" {
                let ser = cmd[1];
                assert_ne!(
                    ser, "SER_RESERVED_EXCL",
                    "excluded serial must NEVER receive any adb -s probe"
                );
                invoked_serials.push(ser.to_owned());
                if ser == "SER_TIMEOUT" {
                    return Err(flm_common::Error::Config(
                        "device timed out after 6s".to_owned(),
                    ));
                }
                // Intentionally give SDK 33 slightly MORE MemAvailable (8.5 GiB) than SDK 37 (7.0 GiB)
                // to prove SDK 37 (2 GiB Vulkan SSBO) still wins head (stage 0) selection!
                let (avail_kib, sdk, pid) = match ser {
                    "SER_SDK33_BIG" => (8_912_896_u64, 33_u32, ""),
                    "SER_BUSY_SDK37" => (8_912_896_u64, 37_u32, "4410"),
                    _ => (7 * KIB_PER_GIB, 37_u32, ""),
                };
                return Ok(format!(
                    "MemTotal: {} kB\nMemAvailable: {avail_kib} kB\nSwapTotal: {} kB\nSwapFree: {} kB\n__FLM_SDK__={sdk}\n__FLM_DF__\n/dev/dm 240000000 20000000 200000000 9% /data/local/tmp\n__FLM_BATT__\n  temperature: 320\n__FLM_FLM__\n{pid}\n",
                    12 * KIB_PER_GIB,
                    3 * KIB_PER_GIB,
                    2 * KIB_PER_GIB,
                ));
            }
            Err(flm_common::Error::Config(format!(
                "unexpected adb cmd: {cmd:?}"
            )))
        },
        |port| {
            if port.starts_with("4-") {
                Some(10_000)
            } else {
                Some(5_000)
            }
        },
    )?;

    assert!(!invoked_serials.iter().any(|s| s == "SER_RESERVED_EXCL"));
    assert_eq!(count_active_stages(&report.plan.assignments), 5);
    let head_serial = report
        .probed_serials
        .get(&report.plan.head_node_name)
        .map(String::as_str);
    assert!(
        matches!(
            head_serial,
            Some("SER_SDK37_A" | "SER_SDK37_B" | "SER_SDK37_C")
        ),
        "head must be an idle SDK 37 phone over higher-RAM SDK 33 or busy peer, got {head_serial:?}"
    );
    assert!(
        report
            .plan
            .advisories
            .iter()
            .any(|a| a.contains("chrome_devtools_remote")),
        "missing foreign forward advisory: {:?}",
        report.plan.advisories
    );
    assert!(
        report
            .plan
            .advisories
            .iter()
            .any(|a| a.contains("SER_TIMEOUT")),
        "missing mid-probe timeout skip advisory: {:?}",
        report.plan.advisories
    );

    // 0 usable online phones must fail loudly.
    let zero_err = execute_cluster_plan_with_rich_adb_runner(
        &args,
        true,
        |cmd| {
            if cmd == ["devices", "-l"] {
                return Ok("List of devices attached\nSER_TIMEOUT device usb:2-2.1\n".to_owned());
            }
            if cmd == ["forward", "--list"] {
                return Ok(String::new());
            }
            Err(flm_common::Error::Config("timed out after 6s".to_owned()))
        },
        |_port| None,
    )
    .expect_err("0 usable online phones must fail loudly");
    assert!(zero_err.to_string().contains("zero usable"));
    Ok(())
}

#[test]
fn test_real_gguf_mxfp4_mmproj_q6k_and_strata_plans_and_text_only_fit_planner() -> TestResult {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));

    // 1. `models/gpt-oss-20b-q4km` (GGUF MXFP4 + BF16 config.json): 24 layers, ~4.25 bpw, ~11.6 GB.
    let gpt_oss_dir = manifest_dir.join(REL_GPT_OSS_20B_DIR);
    if gpt_oss_dir.is_dir() {
        let mut args_4 = base_plan_args(&gpt_oss_dir.display().to_string());
        args_4.phones = Some("4x7G".to_owned());
        args_4.context = TARGET_CTX_4K;
        let rep_4 = execute_cluster_plan_command_with_use_all_nodes(&args_4, true)?;
        assert_eq!(rep_4.plan.num_layers, 24);
        assert!(
            (3.5..=5.2).contains(&rep_4.plan.bits_per_weight),
            "gpt-oss-20b GGUF bpw must reflect MXFP4/Q4_K_M (~4.25), not BF16: {}",
            rep_4.plan.bits_per_weight
        );
        assert_eq!(count_active_stages(&rep_4.plan.assignments), 4);

        let mut args_16 = base_plan_args(&gpt_oss_dir.display().to_string());
        args_16.phones = Some("16x7G".to_owned());
        args_16.context = TARGET_CTX_4K;
        let rep_16 = execute_cluster_plan_command_with_use_all_nodes(&args_16, true)?;
        assert_eq!(count_active_stages(&rep_16.plan.assignments), 16);
    }

    // 2. `models/qwen3.5-9b-q4km` (5.68 GB text GGUF + 921 MB lazy mmproj-BF16.gguf, NO config.json).
    let qwen35_dir = manifest_dir.join(REL_QWEN35_9B_DIR);
    if qwen35_dir.is_dir() {
        let mut q_args = base_plan_args(&qwen35_dir.display().to_string());
        q_args.phones = Some("2x7G".to_owned());
        q_args.context = TARGET_CTX_4K;
        let q_rep = execute_cluster_plan_command_with_use_all_nodes(&q_args, true)?;
        assert_eq!(q_rep.plan.num_layers, 32);
        assert!(
            q_rep
                .plan
                .assignments
                .iter()
                .all(|a| !a.shard_files.iter().any(|s| s.contains("mmproj"))),
            "cluster sharding must never pull lazy mmproj into text layer weights"
        );

        // Text-only `FitPlan` on simulated 7.3 GiB `MemAvailable` Pixel Fold must FIT without mmproj inflation!
        let fold_caps = HostCapabilities::new(
            PIXEL_FOLD_AVAIL_7_3_GIB,
            2 * BYTES_PER_GIB,
            2 * BYTES_PER_GIB,
            true,
        );
        let (fit_plan, _spec) = compute_fit_plan_for_model_with_caps(
            &qwen35_dir,
            None,
            &fold_caps,
            (Some(TARGET_CTX_4K), None),
            None,
            None,
        )?;
        assert!(
            matches!(
                fit_plan.status,
                FitStatus::Fits | FitStatus::FitsReduced { .. }
            ),
            "5.68 GB Qwen3.5-9B GGUF must fit on 7.3 GiB MemAvailable Pixel Fold without lazy mmproj inflation, got {:?} (planned={} B, avail={} B)",
            fit_plan.status,
            fit_plan.total_planned_bytes,
            fit_plan.available_bytes
        );
    }

    // 3. `models/qwen3.8-27b-q6k` (22 GB Q6_K GGUF, 64 layers).
    let qwen38_dir = manifest_dir.join(REL_QWEN38_27B_DIR);
    if qwen38_dir.is_dir() {
        let mut q27_args = base_plan_args(&qwen38_dir.display().to_string());
        q27_args.phones = Some("16x7G".to_owned());
        q27_args.context = TARGET_CTX_4K;
        let q27_rep = execute_cluster_plan_command_with_use_all_nodes(&q27_args, true)?;
        assert_eq!(q27_rep.plan.num_layers, 64);
        assert!(
            (6.0..=7.2).contains(&q27_rep.plan.bits_per_weight),
            "expected Q6_K bpw ~6.56, got {}",
            q27_rep.plan.bits_per_weight
        );
        assert_eq!(count_active_stages(&q27_rep.plan.assignments), 16);
    }

    // 4. Strata packs `models/edge0-120b` and `models/edge0-145b` across 6, 12, and 15 phones.
    for (rel_dir, fleet_specs) in [
        (
            REL_EDGE0_120B_DIR,
            [("6x8G", 6_usize), ("12x7G", 12_usize), ("15x7G", 15_usize)],
        ),
        (
            REL_EDGE0_145B_DIR,
            [("6x10G", 6_usize), ("12x7G", 12_usize), ("15x7G", 15_usize)],
        ),
    ] {
        let strata_dir = manifest_dir.join(rel_dir);
        if !strata_dir.join("model-skeleton.gguf").is_file() {
            continue;
        }
        for (spec, expected_phones) in fleet_specs {
            let mut s_args = base_plan_args(&strata_dir.display().to_string());
            s_args.phones = Some(spec.to_owned());
            s_args.context = TARGET_CTX_4K;
            let s_rep = execute_cluster_plan_command_with_use_all_nodes(&s_args, true)?;
            assert_eq!(s_rep.plan.num_layers, 48);
            assert_eq!(
                count_active_stages(&s_rep.plan.assignments),
                expected_phones,
                "{rel_dir} on {spec} --use-all-nodes must activate all {expected_phones} phones"
            );
            FlmConfig::from_toml(&s_rep.head_placement_toml)?
                .placement
                .validate()?;
        }
    }
    Ok(())
}

const PYTHON_FLEET16_BOOTSTRAP_ASSERTIONS: &str = r##"
import importlib.util
import os
from pathlib import Path
import stat
import subprocess
import sys
import threading
import time

script_path = Path(sys.argv[1])
tmp_dir = Path(sys.argv[2])
script_text = script_path.read_text(encoding="utf-8")

# 1. Screen-off power safety static guard: ZERO stayon usb/true or KEYCODE_WAKEUP anywhere.
for forbidden in (
    "svc power stayon usb",
    '"stayon", "usb"',
    "svc power stayon true",
    '"stayon", "true"',
    "KEYCODE_WAKEUP",
):
    assert forbidden not in script_text, f"forbidden screen-on token {forbidden!r} in bootstrap.py"
for required in (
    "svc power stayon false",
    "stay_on_while_plugged_in",
    "screen_off_timeout",
    "KEYCODE_SLEEP",
):
    assert required in script_text, f"missing required screen-off safeguard {required!r}"

spec = importlib.util.spec_from_file_location("flm_boot_fleet16", script_path)
mod = importlib.util.module_from_spec(spec)
sys.modules["flm_boot_fleet16"] = mod
spec.loader.exec_module(mod)

# 2. Port-collision detection + --auto-port non-overlapping selection.
sample_nodes = [
    {"name": "phone-00", "url": "http://10.0.0.10:8080", "is_head": True, "layers": "0..12", "total_used_bytes": 100, "shard_files": ["a.safetensors"], "serve_command": "flm serve m --host 0.0.0.0 --port 8080 --ctx-size 8192"},
    {"name": "phone-01", "url": "http://10.0.0.11:8080", "is_head": False, "layers": "12..24", "total_used_bytes": 100, "shard_files": ["b.safetensors"], "serve_command": "flm serve m --host 0.0.0.0 --port 8080 --layers 12..24 --ctx-size 8192"},
]
ring = mod.build_usb_adb_ring_plan(sample_nodes, ["SER_0", "SER_1"], base_port=18080)
foreign_list = (
    "SER_0 tcp:18080 localabstract:chrome_devtools_remote\n"
    "SER_OTHER tcp:18081 tcp:18081\n"
)
conflicts = mod.detect_usb_ring_port_conflicts(ring, mod.parse_adb_forward_entries(foreign_list))
assert len(conflicts) == 2, f"expected 2 conflicts, got {conflicts}"
try:
    mod.apply_usb_adb_ring_tunnels(
        ring,
        dry_run=False,
        run_adb_fn=lambda args: foreign_list if args == ["forward", "--list"] else "",
    )
    raise AssertionError("expected RuntimeError on port collision")
except RuntimeError as exc:
    assert "port collision" in str(exc).lower() and "--auto-port" in str(exc)

free_base = mod.find_free_usb_base_port(
    node_count=2,
    existing_forwards=mod.parse_adb_forward_entries(foreign_list),
    start_port=18080,
    check_host_bind=False,
)
assert free_base >= 18100, f"expected free port >= 18100 avoiding 18080..=18081, got {free_base}"

# 3. Root-hub USB bus-aware bounded parallel push (max 4 total, max 2 per USB bus).
assert mod.DEFAULT_MAX_PARALLEL_ADB_PUSHES == 4
assert mod.DEFAULT_MAX_PARALLEL_PUSHES_PER_USB_BUS == 2
bus_map = mod.parse_adb_serial_usb_buses(
    "List of devices attached\n"
    "S2A device usb:2-2.1\nS2B device usb:2-2.2\nS2C device usb:2-2.3\nS2D device usb:2-2.4\n"
    "S4A device usb:4-1.1\nS4B device usb:4-1.2\nS4C device usb:4-1.3\nS4D device usb:4-1.4\n"
)
assert bus_map["S2A"] == "2" and bus_map["S4D"] == "4"
lock = threading.Lock()
state = {"total": 0, "peak_total": 0, "per_bus": {}, "peak_bus": {}}
def fake_bus_push(args):
    ser = args[1]
    bus = bus_map[ser]
    with lock:
        state["total"] += 1
        state["peak_total"] = max(state["peak_total"], state["total"])
        state["per_bus"][bus] = state["per_bus"].get(bus, 0) + 1
        state["peak_bus"][bus] = max(state["peak_bus"].get(bus, 0), state["per_bus"][bus])
    time.sleep(0.03)
    with lock:
        state["total"] -= 1
        state["per_bus"][bus] -= 1
    return "ok"

bus_tasks = [
    mod.AdbPushTask(ser, f"/tmp/{ser}.bin", f"/data/local/tmp/flm/{ser}.bin", True)
    for ser in ("S2A", "S2B", "S2C", "S2D", "S4A", "S4B", "S4C", "S4D")
]
res_list = mod.push_files_bounded_parallel(
    bus_tasks,
    max_parallel_pushes=4,
    max_parallel_per_bus=2,
    serial_usb_buses=bus_map,
    push_fn=fake_bus_push,
)
assert len(res_list) == 8
assert state["peak_total"] <= 4, f"global peak exceeded 4: {state}"
assert state["peak_bus"].get("2", 0) <= 2, f"bus 2 peak exceeded 2: {state}"
assert state["peak_bus"].get("4", 0) <= 2, f"bus 4 peak exceeded 2: {state}"

# 4. Pre-push remote free-disk check fails loudly before burning USB bandwidth.
tiny_model = tmp_dir / "disk_check_model"
tiny_model.mkdir()
(tiny_model / "config.json").write_text('{"model_type":"qwen3"}', encoding="utf-8")
(tiny_model / "a.safetensors").write_bytes(b"X" * 4096)
push_invoked = []
def low_disk_adb(args):
    if args[2:5] == ["shell", "df", "-k"]:
        return "Filesystem 1K-blocks Used Available Use% Mounted on\n/dev/dm 100000 99900 100 99% /data/local/tmp\n"
    return ""
try:
    mod.push_model_dir_selective(
        tiny_model,
        [sample_nodes[0]],
        ["SER_0"],
        "/data/local/tmp/flm",
        run_adb_fn=low_disk_adb,
        push_fn=lambda a: (push_invoked.append(a), "ok")[1],
    )
    raise AssertionError("expected RuntimeError on insufficient remote disk space")
except RuntimeError as exc:
    assert "insufficient free disk space" in str(exc).lower()
assert push_invoked == [], "must fail BEFORE invoking adb push when remote disk is full"

# 5. Graceful standby/spare failover during bootstrap when a primary drops.
def fake_probe(ser):
    if ser == "SER_DROPPED":
        raise OSError("usb disconnect mid-probe")
    return mod.AdbDeviceHealth(
        serial=ser,
        mem_total_bytes=12 * 1024**3,
        mem_avail_bytes=7 * 1024**3,
        battery_celsius=31.0,
        preferred_iface=None,
        preferred_ipv4=None,
    )
selected_devs, warnings = mod.probe_and_select_healthy_serials(
    discovered_serials=["SER_0", "SER_DROPPED", "SER_STANDBY", "SER_EXCL"],
    nodes=sample_nodes,
    preferred_serials=["SER_0", "SER_DROPPED"],
    excluded_serials=["SER_EXCL"],
    probe_fn=fake_probe,
)
assert [d.serial for d in selected_devs] == ["SER_0", "SER_STANDBY"]
assert any("FAILOVER:" in w and "SER_STANDBY" in w for w in warnings), warnings

# 6. Port-scoped `--stop --usb-base-port 18100`: preserves foreign chrome_devtools_remote + sibling 18080 cluster + puts awake screen to sleep!
if os.name == "posix":
    fake_bin = tmp_dir / "fake_scoped_stop"
    fake_bin.mkdir(exist_ok=True)
    log_file = tmp_dir / "scoped_stop.log"
    fake_adb = fake_bin / "adb"
    fake_adb.write_text(
        f"#!/usr/bin/env python3\nimport pathlib, sys\na = sys.argv[1:]\n"
        f"pathlib.Path({str(log_file)!r}).open('a').write(' '.join(a) + '\\n')\n"
        f"if a == ['devices']:\n"
        f"    print('List of devices attached\\nSWARM_0\\tdevice\\nSWARM_1\\tdevice\\nEXCL_KEEP\\tdevice')\n"
        f"elif a == ['forward', '--list']:\n"
        f"    print('SWARM_0 tcp:19998 localabstract:chrome_devtools_remote\\n"
        f"SWARM_0 tcp:18080 tcp:18080\\n"
        f"SWARM_0 tcp:18100 tcp:18100\\n"
        f"SWARM_1 tcp:18101 tcp:18101\\n"
        f"EXCL_KEEP tcp:18102 tcp:18102')\n"
        f"elif len(a) >= 4 and a[2:] == ['reverse', '--list']:\n"
        f"    print('(reverse) tcp:18081 tcp:18081\\n(reverse) tcp:18101 tcp:18101')\n"
        f"elif len(a) >= 6 and a[2:] == ['shell', 'ps', '-A', '-o', 'PID,ARGS']:\n"
        f"    print('PID ARGS\\n7001 /data/local/tmp/flm/flm serve m --port 18080\\n7002 /data/local/tmp/flm/flm serve m --port 18100')\n"
        f"elif len(a) >= 4 and a[2:] == ['shell', 'dumpsys', 'power']:\n"
        f"    print('  mWakefulness=Awake' if a[1] == 'SWARM_0' else '  mWakefulness=Asleep')\n",
        encoding="utf-8",
    )
    fake_adb.chmod(fake_adb.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '/usr/bin:/bin')}"
    res = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--stop",
            "--usb-base-port",
            "18100",
            "--exclude-serial",
            "EXCL_KEEP",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res.returncode == 0, res.stderr
    logged = log_file.read_text(encoding="utf-8")
    assert "EXCL_KEEP" not in logged, logged
    assert "tcp:19998" not in logged, f"foreign chrome_devtools_remote forward was touched:\n{logged}"
    assert "forward --remove tcp:18080" not in logged, f"sibling 18080 cluster forward removed:\n{logged}"
    assert "reverse --remove-all" not in logged, f"port-scoped stop must not run reverse --remove-all:\n{logged}"
    assert "reverse --remove tcp:18081" not in logged, f"sibling 18081 reverse removed:\n{logged}"
    assert "-s SWARM_0 forward --remove tcp:18100" in logged, logged
    assert "-s SWARM_0 reverse --remove tcp:18101" in logged, logged
    assert "-s SWARM_0 shell kill 7002" in logged and "7001" not in logged, logged
    assert "-s SWARM_0 shell svc power stayon false" in logged, logged
    assert "-s SWARM_0 shell settings put global stay_on_while_plugged_in 0" in logged, logged
    assert "-s SWARM_0 shell settings put system screen_off_timeout 30000" in logged, logged
    assert "-s SWARM_0 shell input keyevent KEYCODE_SLEEP" in logged, logged
    assert "-s SWARM_1 shell input keyevent KEYCODE_SLEEP" not in logged, "already-asleep phone should not receive redundant KEYCODE_SLEEP"
"##;

#[test]
fn test_bootstrap_screen_off_port_coexistence_bus_push_and_standby_failover() -> TestResult {
    let mut args = base_plan_args(PRESET_QWEN3_NEXT_80B);
    args.phones = Some("2x12G".to_owned());
    args.bits = Some("2.0".to_owned());
    let report = execute_cluster_plan_command_with_use_all_nodes(&args, true)?;
    let script = format_cluster_bootstrap_python(&report)?;
    let tmp = tempfile::tempdir()?;
    let script_path = tmp.path().join(SCRIPT_FILENAME);
    std::fs::write(&script_path, &script)?;

    let compile_out = Command::new("python3")
        .args(["-m", "py_compile"])
        .arg(&script_path)
        .output()?;
    assert!(
        compile_out.status.success(),
        "py_compile failed: {}",
        String::from_utf8_lossy(&compile_out.stderr)
    );

    let check = Command::new("python3")
        .args(["-c", PYTHON_FLEET16_BOOTSTRAP_ASSERTIONS])
        .arg(&script_path)
        .arg(tmp.path())
        .output()?;
    assert!(
        check.status.success(),
        "fleet16 bootstrap python assertions failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&check.stdout),
        String::from_utf8_lossy(&check.stderr)
    );
    Ok(())
}
