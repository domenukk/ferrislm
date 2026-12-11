// verification-level: V5
//! End-to-end Gate R verification for:
//! 1. `--ctx-size` end-to-end propagation across `flm cluster plan`, `bootstrap.py`, `flm` CLI
//!    normal execution, and distributed `serve` head + `--layers A..B` worker servers.
//! 2. `flm cluster plan --adb-probe` (`/proc/meminfo` leave-free safety margin, strict pre-probe
//!    `--exclude-serial` isolation, heterogeneous RAM filtering of starved nodes into
//!    `PlannedNodeRole::Spare` under `--use-all-nodes`, and `bootstrap.py` spare skipping + probed
//!    serial mapping preservation).
//! 3. `flm bench <inkling_dir> --pp <PP> --tg <TG>` bypassing generic `llama_bench`, synthesizing a
//!    clean templated `~pp` prompt, and stripping `<|...|>` control tags via
//!    `InklingCliStreamFilter::new(false)`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{collections::BTreeSet, process::Command, sync::Mutex};

use clap::Parser;
use flm_cli::{
    backend::{BackendKind, CliFitOverrides, set_cli_fit_overrides},
    cmd::{
        ServeArgs,
        bench::LlamaBenchFlags,
        cluster::{
            ClusterCliArgs, ClusterPlanCliArgs, ClusterSubcommand, compute_adb_usable_ram_bytes,
            execute_cluster_plan_command, execute_cluster_plan_command_with_use_all_nodes,
            execute_cluster_plan_with_adb_runner, format_cluster_bootstrap_python,
            format_cluster_plan_toml_bundle,
        },
        inkling_cmd::{
            filter_inkling_bench_generated_text, is_inkling_model,
            resolve_inkling_bench_prompt_with_counter, resolve_inkling_bench_sweep,
        },
        serve::prepare_serve_inference_backend,
        serve_layer_range::LayerRangeRole,
    },
};
use flm_config::{
    FlmConfig,
    placement::{
        ClusterPeerConfig, ClusterPeerRoles, ClusterRoutingMode, LayerRangeSpec, PlacementConfig,
    },
};
use flm_runtime::cluster_planner::{BYTES_PER_GIB, BYTES_PER_MIB_U64, PlannedNodeRole};
use flm_serve::ServeConfig;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

static FIT_OVERRIDE_LOCK: Mutex<()> = Mutex::new(());

struct FitOverrideResetGuard;
impl Drop for FitOverrideResetGuard {
    fn drop(&mut self) {
        set_cli_fit_overrides(None);
    }
}

#[derive(Debug, Parser)]
struct TestClusterParser {
    #[command(flatten)]
    cluster: ClusterCliArgs,
}

const PYTHON_ADB_PROBE_BOOTSTRAP_ASSERTIONS: &str = r##"
import importlib.util, json, os, stat, subprocess, sys
from pathlib import Path

script_path = Path(sys.argv[1])
tmp_dir = Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("boot_adb_probe", script_path)
mod = importlib.util.module_from_spec(spec)
sys.modules["boot_adb_probe"] = mod
spec.loader.exec_module(mod)

manifest = json.loads(mod.MANIFEST_JSON)
assert len(manifest["nodes"]) == 5, f"expected 5 active nodes, got {len(manifest['nodes'])}"
embedded_serials = [n["adb_serial"] for n in manifest["nodes"]]
assert set(embedded_serials) == {"SER_H0", "SER_H1", "SER_H2", "SER_H3", "SER_H4"}
assert "SER_3D_STARVED" not in embedded_serials
assert all("--ctx-size 8192" in n["serve_command"] for n in manifest["nodes"])

# Inject a synthetic spare node and verify bootstrap helpers still skip it.
manifest_with_spare = json.loads(mod.MANIFEST_JSON)
manifest_with_spare["nodes"].append({
    "name": "phone-99",
    "url": "http://192.168.1.199:8080",
    "role": "spare",
    "is_head": False,
    "layers": None,
    "next_ring_hop_url": None,
    "usable_ram_bytes": 160000000,
    "total_used_bytes": 0,
    "resident_weight_bytes": 0,
    "state_bytes": 0,
    "agent_toml": "",
    "pull_command": "",
    "serve_command": "",
    "shard_files": [],
    "adb_serial": "SER_3D_STARVED",
})
filtered_active = mod._active_nodes_head_first(manifest_with_spare)
assert len(filtered_active) == 5
assert all(n["name"] != "phone-99" for n in filtered_active)
assert mod._probed_serials_for_nodes(filtered_active) == [n["adb_serial"] for n in filtered_active]

# Dry-run uses the exact probed serials without requiring --serials and never issues `adb -s` to SER_3D_STARVED.
dry = subprocess.run(
    [sys.executable, str(script_path), "--transport", "usb-adb", "--adb", "--dry-run"],
    capture_output=True, text=True,
)
assert dry.returncode == 0, dry.stderr
assert "SER_3D_STARVED) as spare" in dry.stdout, f"expected spare advisory in dry-run:\n{dry.stdout}"
assert all(
    "SER_3D_STARVED" not in line
    for line in dry.stdout.splitlines()
    if "adb -s" in line or "serve [" in line
), f"spare phone must never appear in dry-run adb/serve commands:\n{dry.stdout}"
assert "EXCL_BENCH" not in dry.stdout
for ser in ("SER_H0", "SER_H1", "SER_H2", "SER_H3", "SER_H4"):
    assert f"adb -s {ser} " in dry.stdout, f"missing probed serial {ser} in dry-run:\n{dry.stdout}"
assert "--ctx-size 8192" in dry.stdout

# Fake adb live deploy verifies exact 1:1 probed serial mapping and zero commands to SER_3D_STARVED.
if os.name == "posix":
    fake_bin = tmp_dir / "fake_adb_bin"
    fake_bin.mkdir(exist_ok=True)
    log_path = tmp_dir / "adb_calls.log"
    fake_adb = fake_bin / "adb"
    fake_adb.write_text(
        f"#!/usr/bin/env python3\nimport pathlib, sys\na = sys.argv[1:]\n"
        f"pathlib.Path({str(log_path)!r}).open('a').write(' '.join(a) + '\\n')\n"
        f"if a == ['devices']:\n"
        f"    print('List of devices attached')\n"
        f"    for s in ('SER_3D_STARVED', 'SER_H4', 'SER_H2', 'SER_H0', 'EXCL_BENCH', 'SER_H3', 'SER_H1'):\n"
        f"        print(f'{{s}}\\tdevice')\n"
        f"elif len(a) >= 5 and a[0] == '-s' and a[2:] == ['shell', 'cat', '/proc/meminfo']:\n"
        f"    print('MemTotal: 12582912 kB\\nMemAvailable: 7340032 kB')\n"
        f"elif len(a) >= 4 and a[0] == '-s' and a[2:] == ['shell', 'dumpsys', 'battery']:\n"
        f"    print('  temperature: 300')\n",
        encoding="utf-8",
    )
    fake_adb.chmod(fake_adb.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '/usr/bin:/bin')}"
    out_dir = tmp_dir / "out_bundle"
    deploy = subprocess.run(
        [
            sys.executable, str(script_path),
            "--transport", "usb-adb", "--adb", "--no-power-tune",
            "--output-dir", str(out_dir),
        ],
        capture_output=True, text=True, env=env,
    )
    assert deploy.returncode == 0, deploy.stderr
    logged = log_path.read_text(encoding="utf-8")
    assert "SER_3D_STARVED" not in logged, f"spare phone must never be touched:\n{logged}"
    assert "EXCL_BENCH" not in logged, f"excluded phone must never be touched:\n{logged}"
    ring_json = json.loads((out_dir / "usb_adb_ring_plan.json").read_text(encoding="utf-8"))
    by_name = {n["node_name"]: n["serial"] for n in ring_json["nodes"]}
    expected_by_name = {n["name"]: n["adb_serial"] for n in manifest["nodes"]}
    assert by_name == expected_by_name, f"serial mapping drifted: {by_name} != {expected_by_name}"
"##;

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
        context: 8_192,
        activation_dtype: "auto".to_owned(),
        topology: "ring".to_owned(),
        head_mode: "hybrid".to_owned(),
        microbatch: 256,
        draft_k: 4,
        prompt_tokens: 2_048,
        no_standby: false,
        sort_by_ram: false,
        emit_toml: false,
        emit_bootstrap: false,
        workdir: None,
    }
}

#[test]
fn test_cluster_plan_emits_ctx_size_on_head_coordinator_worker_standby_and_usb_bootstrap()
-> TestResult {
    const TARGET_CTX: usize = 8_192;
    let expected_flag = format!("--ctx-size {TARGET_CTX}");

    for head_mode in ["hybrid", "coordinator"] {
        let mut args = base_plan_args("qwen3-next-80b-a3b");
        args.phones = Some("8x16G".to_owned());
        args.context = TARGET_CTX;
        args.head_mode = head_mode.to_owned();
        let report = execute_cluster_plan_command(&args)?;
        assert_eq!(report.plan.options.context_len, TARGET_CTX);
        assert_ne!(report.bootstrap_commands.len(), 0);

        for cmd in &report.bootstrap_commands {
            assert!(
                cmd.serve_command.contains(&expected_flag),
                "head_mode={head_mode}, role={} missing `{expected_flag}` in serve_command: {}",
                cmd.role,
                cmd.serve_command
            );
        }
        let toml_bundle = format_cluster_plan_toml_bundle(&report);
        assert!(toml_bundle.contains(&expected_flag));

        let py_script = format_cluster_bootstrap_python(&report)?;
        let tmp = tempfile::tempdir()?;
        let script_path = tmp.path().join("bootstrap_ctx.py");
        std::fs::write(&script_path, &py_script)?;
        let dry = Command::new("python3")
            .arg(&script_path)
            .args(["--transport", "usb-adb", "--adb", "--dry-run"])
            .output()?;
        assert!(
            dry.status.success(),
            "bootstrap dry-run failed: {}",
            String::from_utf8_lossy(&dry.stderr)
        );
        let stdout = String::from_utf8_lossy(&dry.stdout);
        assert!(
            stdout.contains(&expected_flag),
            "USB-ADB dry-run must preserve `{expected_flag}`, got:\n{stdout}"
        );
    }
    Ok(())
}

#[test]
fn test_cluster_plan_adb_probe_cli_conflicts_and_heterogeneous_phones_spare() -> TestResult {
    const TARGET_CTX: usize = 8_192;

    let parsed_ok = TestClusterParser::try_parse_from([
        "cluster",
        "plan",
        "--model",
        "qwen3-next-80b-a3b",
        "--adb-probe",
        "--serials",
        "SER_H0,SER_H1",
        "--exclude-serial",
        "EXCL_BUSY",
        "--use-all-nodes",
    ])?;
    match parsed_ok.cluster.command {
        Some(ClusterSubcommand::Plan {
            args,
            use_all_nodes,
        }) => {
            assert!(args.adb_probe);
            assert!(use_all_nodes);
            assert_eq!(args.serials, vec!["SER_H0,SER_H1".to_owned()]);
            assert_eq!(args.exclude_serial, vec!["EXCL_BUSY".to_owned()]);
        }
        other => return Err(format!("expected Plan subcommand, got {other:?}").into()),
    }

    let err_phones = TestClusterParser::try_parse_from([
        "cluster",
        "plan",
        "--model",
        "qwen3-next-80b-a3b",
        "--adb-probe",
        "--phones",
        "4x12G",
    ])
    .expect_err("`--adb-probe` must conflict with `--phones`");
    assert!(err_phones.to_string().contains("--phones"));

    let err_peers = TestClusterParser::try_parse_from([
        "cluster",
        "plan",
        "--model",
        "qwen3-next-80b-a3b",
        "--adb-probe",
        "--from-peers",
    ])
    .expect_err("`--adb-probe` must conflict with `--from-peers`");
    assert!(err_peers.to_string().contains("--from-peers"));

    let mut bad_excl = base_plan_args("qwen3-next-80b-a3b");
    bad_excl.phones = Some("6x12G".to_owned());
    bad_excl.exclude_serial = vec!["EXCL_BUSY".to_owned()];
    let excl_err = execute_cluster_plan_command(&bad_excl)
        .expect_err("`--exclude-serial` without `--adb-probe` must fail");
    assert!(excl_err.to_string().contains("--adb-probe"));

    // Heterogeneous `--phones 5x12G,1x1G --use-all-nodes` filters 1x1G as Spare without crashing!
    let mut phones_args = base_plan_args("qwen3-next-80b-a3b");
    phones_args.phones = Some("5x12G,1x1G".to_owned());
    phones_args.context = TARGET_CTX;
    let phones_report = execute_cluster_plan_command_with_use_all_nodes(&phones_args, true)?;
    let phones_active: Vec<_> = phones_report
        .plan
        .assignments
        .iter()
        .filter(|a| !matches!(a.role, PlannedNodeRole::Spare))
        .collect();
    let phones_spares: Vec<_> = phones_report
        .plan
        .assignments
        .iter()
        .filter(|a| matches!(a.role, PlannedNodeRole::Spare))
        .collect();
    assert_eq!(phones_active.len(), 5);
    assert_eq!(phones_spares.len(), 1);
    assert_eq!(phones_spares[0].name, "phone-05");
    assert_eq!(phones_spares[0].usable_ram_bytes, BYTES_PER_GIB);
    let phones_layers: usize = phones_active
        .iter()
        .filter_map(|a| a.layers.as_ref())
        .map(LayerRangeSpec::len)
        .sum();
    assert_eq!(phones_layers, 48);
    Ok(())
}

#[test]
fn test_cluster_plan_adb_probe_heterogeneous_memavailable_spares_and_serial_mapping() -> TestResult
{
    const KIB_PER_MIB: u64 = 1024;
    const KIB_PER_GIB: u64 = 1024 * 1024;
    const TARGET_CTX: usize = 8_192;

    let mut adb_args = base_plan_args("qwen3-next-80b-a3b");
    adb_args.adb_probe = true;
    adb_args.exclude_serial = vec!["EXCL_BENCH".to_owned()];
    adb_args.bits = Some("2.0".to_owned());
    adb_args.context = TARGET_CTX;
    adb_args.emit_bootstrap = true;

    let mut seen_adb_calls: Vec<Vec<String>> = Vec::new();
    let report = execute_cluster_plan_with_adb_runner(&adb_args, true, |cmd_args| {
        seen_adb_calls.push(cmd_args.iter().map(|s| (*s).to_owned()).collect());
        if cmd_args == ["devices"] {
            return Ok(concat!(
                "List of devices attached\n",
                "SER_H0\tdevice\n",
                "SER_H1\tdevice\n",
                "EXCL_BENCH\tdevice\n",
                "SER_3D_STARVED\tdevice\n",
                "SER_H2\tdevice\n",
                "SER_H3\tdevice\n",
                "SER_H4\tdevice\n",
            )
            .to_owned());
        }
        if cmd_args.len() == 5
            && cmd_args[0] == "-s"
            && cmd_args[2] == "shell"
            && cmd_args[3] == "cat"
            && cmd_args[4] == "/proc/meminfo"
        {
            let serial = cmd_args[1];
            assert_ne!(
                serial, "EXCL_BENCH",
                "excluded serial must NEVER be passed to `adb -s`"
            );
            let avail_kib = if serial == "SER_3D_STARVED" {
                665 * KIB_PER_MIB
            } else {
                7 * KIB_PER_GIB
            };
            return Ok(format!(
                "MemTotal:       {} kB\nMemAvailable:   {avail_kib} kB\n",
                12 * KIB_PER_GIB
            ));
        }
        Err(flm_common::Error::Config(format!(
            "unexpected adb invocation: {cmd_args:?}"
        )))
    })?;

    assert!(
        seen_adb_calls
            .iter()
            .all(|args| !args.iter().any(|tok| tok == "EXCL_BENCH")),
        "EXCL_BENCH must be excluded before any `adb -s` call"
    );

    let active: Vec<_> = report
        .plan
        .assignments
        .iter()
        .filter(|a| !matches!(a.role, PlannedNodeRole::Spare))
        .collect();
    let spares: Vec<_> = report
        .plan
        .assignments
        .iter()
        .filter(|a| matches!(a.role, PlannedNodeRole::Spare))
        .collect();
    assert_eq!(active.len(), 5, "all 5 healthy phones must be active");
    assert_eq!(spares.len(), 1, "the 665 MiB phone must be marked Spare");
    assert_eq!(
        report
            .probed_serials
            .get(&spares[0].name)
            .map(String::as_str),
        Some("SER_3D_STARVED")
    );
    assert_eq!(
        spares[0].usable_ram_bytes,
        compute_adb_usable_ram_bytes(12 * BYTES_PER_GIB, 665 * BYTES_PER_MIB_U64)
    );
    assert_eq!(spares[0].layers, None);
    assert_eq!(spares[0].total_used_bytes, 0);
    assert!(
        report
            .plan
            .advisories
            .iter()
            .any(|note| note.contains("SER_3D_STARVED") && note.contains("spare")),
        "plan advisories must explain why SER_3D_STARVED was left as spare: {:?}",
        report.plan.advisories
    );

    let covered_layers: usize = active
        .iter()
        .filter_map(|a| a.layers.as_ref())
        .map(LayerRangeSpec::len)
        .sum();
    assert_eq!(covered_layers, 48);

    let head_cfg = FlmConfig::from_toml(&report.head_placement_toml)?;
    head_cfg.placement.validate()?;
    assert_eq!(head_cfg.placement.peers.len(), 4);
    assert_eq!(report.bootstrap_commands.len(), 5);
    let active_serials: BTreeSet<&str> = report
        .bootstrap_commands
        .iter()
        .filter_map(|c| c.adb_serial.as_deref())
        .collect();
    assert_eq!(
        active_serials,
        BTreeSet::from(["SER_H0", "SER_H1", "SER_H2", "SER_H3", "SER_H4"])
    );
    assert!(!active_serials.contains("SER_3D_STARVED"));
    assert!(
        report
            .bootstrap_commands
            .iter()
            .all(|c| c.serve_command.contains("--ctx-size 8192"))
    );

    let py_script = format_cluster_bootstrap_python(&report)?;
    let tmp = tempfile::tempdir()?;
    let script_path = tmp.path().join("bootstrap_adb_probe.py");
    std::fs::write(&script_path, &py_script)?;

    let py_check = Command::new("python3")
        .args(["-c", PYTHON_ADB_PROBE_BOOTSTRAP_ASSERTIONS])
        .arg(&script_path)
        .arg(tmp.path())
        .output()?;
    assert!(
        py_check.status.success(),
        "bootstrap ADB probe python assertions failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&py_check.stdout),
        String::from_utf8_lossy(&py_check.stderr)
    );
    Ok(())
}

#[test]
fn test_serve_head_and_worker_enforce_ctx_size_and_cli_rejects_bad_ctx_size() -> TestResult {
    const TRAINED_MAX_POS: usize = 1_048_576;
    const TARGET_CTX: usize = 512;
    const NUM_LAYERS: usize = 4;

    let tmp = tempfile::tempdir()?;
    let spec = flm_testkit::tiny::TinyBailingSpec {
        vocab_size: 1024,
        hidden_size: 64,
        intermediate_size: 128,
        num_layers: NUM_LAYERS,
        num_experts: 4,
        ..Default::default()
    };
    spec.create_in_dir(tmp.path())?;
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(tmp.path(), spec.vocab_size)?;

    let cfg_path = tmp.path().join("config.json");
    let mut cfg_val: serde_json::Value = serde_json::from_slice(&std::fs::read(&cfg_path)?)?;
    cfg_val["max_position_embeddings"] = serde_json::Value::from(TRAINED_MAX_POS as u64);
    std::fs::write(&cfg_path, serde_json::to_string_pretty(&cfg_val)?)?;

    {
        let _lock = FIT_OVERRIDE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _reset = FitOverrideResetGuard;
        set_cli_fit_overrides(Some(CliFitOverrides {
            explicit_context: Some(TARGET_CTX),
            ..CliFitOverrides::default()
        }));

        let flm_cfg = FlmConfig::default();
        let serve_cfg = ServeConfig::default();
        let base_args = ServeArgs {
            model_dir: tmp.path(),
            arch: None,
            host: "127.0.0.1",
            port: 18_199,
            verbose: false,
            backend: BackendKind::Cpu,
            no_prerouter: true,
            slots: None,
            moe_prefetch: None,
            threads: Some(1),
            threads_batch: Some(1),
            layers: Some("2..4"),
            activation_dtype: None,
            topology: None,
            ring_transport: None,
            prefill_microbatch: None,
            mtp_draft_tokens: None,
            gpu_prewake: false,
            pair_listen: false,
            node_name: None,
            prefill_ondemand: false,
        };

        let worker = prepare_serve_inference_backend(
            &base_args,
            &flm_cfg,
            &serve_cfg,
            &LayerRangeRole::Worker(LayerRangeSpec { start: 2, end: 4 }),
        )?;
        let exec = worker
            .layer_range_executor()
            .ok_or("worker must expose layer_range_executor")?;
        assert_eq!(exec.fitted_max_context(), Some(TARGET_CTX));

        let head_placement = PlacementConfig {
            routing_mode: ClusterRoutingMode::LayerRangePipeline,
            peers: vec![ClusterPeerConfig {
                name: "worker-1".to_owned(),
                url: "http://127.0.0.1:18200".to_owned(),
                token_ref: None,
                tls_cert_fp: None,
                roles: ClusterPeerRoles::pipeline_only(),
                layer_range: Some(LayerRangeSpec { start: 2, end: 4 }),
            }],
            ..PlacementConfig::default()
        };
        let mut head_args = base_args;
        head_args.layers = None;
        let head = prepare_serve_inference_backend(
            &head_args,
            &flm_cfg,
            &serve_cfg,
            &LayerRangeRole::Head(head_placement),
        )?;
        assert_eq!(head.max_context_length(), Some(TARGET_CTX));
    }

    let flm_bin = env!("CARGO_BIN_EXE_flm");
    let bad_ctx = Command::new(flm_bin)
        .args([
            "serve",
            &tmp.path().display().to_string(),
            "--ctx-size",
            "0",
        ])
        .output()?;
    assert!(
        !bad_ctx.status.success(),
        "`--ctx-size 0` must fail loudly in `flm` binary"
    );

    let fit_out = Command::new(flm_bin)
        .args([
            "serve",
            &tmp.path().display().to_string(),
            "--backend",
            "cpu",
            "--ctx-size",
            "512",
            "--fit-print",
            "--json",
        ])
        .output()?;
    assert!(
        fit_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&fit_out.stderr)
    );
    let fit_json: serde_json::Value = serde_json::from_slice(&fit_out.stdout)?;
    assert_eq!(
        fit_json
            .get("context_len")
            .and_then(serde_json::Value::as_u64),
        Some(TARGET_CTX as u64)
    );
    Ok(())
}

#[test]
fn test_inkling_bench_pp_tg_bypass_prompt_synthesis_and_clean_output() -> TestResult {
    let flags = LlamaBenchFlags {
        pp: Some("128,512".to_owned()),
        tg: Some("16,64".to_owned()),
        ..LlamaBenchFlags::default()
    };
    let sweep = resolve_inkling_bench_sweep(&flags, 128)?;
    assert_eq!(sweep.n_pp, Some(128));
    assert_eq!(sweep.n_tg, 16);

    let default_wrapped = resolve_inkling_bench_prompt_with_counter(None, None, |s| {
        Ok(s.split_whitespace().count())
    })?;
    assert!(default_wrapped.contains("<|message_system|>"));
    assert!(default_wrapped.contains("Thinking effort level: 0"));
    assert!(default_wrapped.contains("<|message_user|>"));

    let pp_prompt = resolve_inkling_bench_prompt_with_counter(None, sweep.n_pp, |s| {
        Ok(s.split_whitespace().count())
    })?;
    let pp_words = pp_prompt.split_whitespace().count();
    assert!(
        (128..=134).contains(&pp_words),
        "synthesized ~128-token Inkling prompt had {pp_words} whitespace tokens"
    );
    assert!(pp_prompt.contains("<|message_system|>"));

    let cleaned = filter_inkling_bench_generated_text(
        "<|message_model|><|content_thinking|>Thinking...<|end_message|><|message_model|><|content_text|>Paris.<|end_message|><|content_model_end_sampling|>",
    );
    assert_eq!(cleaned, "Paris.");
    assert!(!cleaned.contains("<|"));

    let tmp = tempfile::tempdir()?;
    let cfg = r#"{
        "model_type": "inkling2_loop",
        "architectures": ["Inkling2LoopForCausalLM"],
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "vocab_size": 256
    }"#;
    std::fs::write(tmp.path().join("config.json"), cfg)?;
    std::fs::write(tmp.path().join("model.safetensors"), b"not-a-valid-st")?;
    assert!(is_inkling_model(tmp.path()));

    let flm_bin = env!("CARGO_BIN_EXE_flm");
    let out = Command::new(flm_bin)
        .args([
            "bench",
            &tmp.path().display().to_string(),
            "--backend",
            "cpu",
            "--pp",
            "64",
            "--tg",
            "8",
            "--json",
        ])
        .output()?;
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("llama-bench") && !stderr.contains("unsupported architecture"),
        "Inkling bench with --pp/--tg must bypass generic llama_bench; stderr was: {stderr}"
    );
    Ok(())
}
