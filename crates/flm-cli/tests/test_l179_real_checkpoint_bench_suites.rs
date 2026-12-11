// verification-level: V5
//! Track `L179.E` V5 Integration & Gate R Suite:
//! Verifies that `flm bench {tiers, stream-moe, scheduler, moe-prefetch, browser}` and
//! `crates/flm-engine/benches/prefill.rs` load real checkpoints via `load_engine_with_slots` /
//! `Engine::load` on physical GPU hardware, fail loudly on missing checkpoints or invalid
//! topologies when `allow_synthetic == false`, and report strictly counter-backed metrics
//! under `< 1 GiB` peak RSS without touching tracked `benches/mpr/*.json`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    process::Command,
};

use flm_cli::{
    backend::BackendKind,
    cmd::{
        BenchSchedulerArgs, BenchStreamMoeArgs, BenchTiersArgs, BrowserBenchOptions,
        DEFAULT_BROWSER_ADAPTER, MoePrefetchBenchOptions, run_bench_scheduler,
        run_bench_scheduler_with_prefix_len, run_bench_stream_moe, run_bench_tiers,
        run_browser_benchmark, run_moe_prefetch_benchmark, run_moe_prefetch_benchmark_with_backend,
    },
    rusage::get_peak_rss_bytes,
};

const MAX_TEST_RSS_BYTES: u64 = 1024 * 1024 * 1024;
const WORKSPACE_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
const PREFILL_BENCH_TARGET: &str = "prefill";
const PREFILL_BINARY_PREFIX: &str = "prefill-";
const CARGO_REASON_COMPILER_ARTIFACT: &str = "compiler-artifact";
const CARGO_MESSAGE_FORMAT_JSON_ARG: &str = "--message-format=json";
const CARGO_PROFILES: [&str; 2] = ["release", "debug"];
const CARGO_DEPS_DIR_NAME: &str = "deps";
const CARGO_BUILD_DIR_NAME: &str = "build";
const CARGO_BUILD_OUT_DIR_NAME: &str = "out";
static L179_BENCH_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct CargoArtifactTarget {
    name: String,
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct CargoArtifactMessage {
    reason: String,
    #[serde(default)]
    target: Option<CargoArtifactTarget>,
    #[serde(default)]
    executable: Option<PathBuf>,
}

fn lock_l179_bench() -> std::sync::MutexGuard<'static, ()> {
    L179_BENCH_SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn assert_rss_within_one_gib(stage: &str) {
    let rss = get_peak_rss_bytes();
    assert!(
        rss < MAX_TEST_RSS_BYTES,
        "peak RSS at stage '{stage}' ({rss} B) exceeded 1 GiB ({MAX_TEST_RSS_BYTES} B)"
    );
}

fn create_real_dense_checkpoint_dir(prefix: &str) -> tempfile::TempDir {
    let tmp = tempfile::Builder::new()
        .prefix(prefix)
        .tempdir()
        .expect("create dense checkpoint tempdir");
    let spec = flm_testkit::tiny::TinyBailingSpec {
        num_layers: 2,
        num_experts: 0,
        hidden_size: 64,
        intermediate_size: 128,
        vocab_size: 320,
        ..Default::default()
    };
    spec.create_in_dir(tmp.path())
        .expect("write TinyBailingSpec dense checkpoint");
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(tmp.path(), spec.vocab_size)
        .expect("write tiny_tokenizer");
    tmp
}

fn create_real_moe_checkpoint_dir(prefix: &str) -> tempfile::TempDir {
    let tmp = tempfile::Builder::new()
        .prefix(prefix)
        .tempdir()
        .expect("create MoE checkpoint tempdir");
    let spec = flm_testkit::tiny::TinyBailingSpec {
        num_layers: 4,
        num_experts: 128,
        hidden_size: 64,
        intermediate_size: 128,
        vocab_size: 512,
        ..Default::default()
    };
    spec.create_in_dir(tmp.path())
        .expect("write TinyBailingSpec MoE checkpoint");
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(tmp.path(), spec.vocab_size)
        .expect("write tiny_tokenizer");
    tmp
}

fn is_executable_metadata(meta: &std::fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.is_file() && (meta.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}

fn has_expected_executable_extension(path: &Path) -> bool {
    let expected = std::env::consts::EXE_EXTENSION;
    match path.extension() {
        None => expected.is_empty(),
        Some(ext) => !expected.is_empty() && ext.eq_ignore_ascii_case(expected),
    }
}

fn collect_prefill_binaries_in_dir(
    dir: &Path,
    candidates: &mut Vec<(std::time::SystemTime, PathBuf)>,
) {
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::debug!(error = %err, dir = %dir.display(), "artifact dir not present yet");
            return;
        }
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::debug!(error = %err, dir = %dir.display(), "skipping unreadable artifact entry");
                continue;
            }
        };
        let path = entry.path();
        if !has_expected_executable_extension(&path) {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !name.starts_with(PREFILL_BINARY_PREFIX) {
            continue;
        }
        let meta = match std::fs::metadata(&path) {
            Ok(m) => m,
            Err(err) => {
                tracing::debug!(error = %err, path = %path.display(), "metadata read failed");
                continue;
            }
        };
        if !is_executable_metadata(&meta) {
            continue;
        }
        let mtime = match meta.modified() {
            Ok(ts) => ts,
            Err(err) => {
                tracing::debug!(error = %err, path = %path.display(), "mtime read failed");
                continue;
            }
        };
        candidates.push((mtime, path));
    }
}

fn collect_cargo_build_out_prefill_binaries(
    profile_dir: &Path,
    candidates: &mut Vec<(std::time::SystemTime, PathBuf)>,
) {
    let build_dir = profile_dir.join(CARGO_BUILD_DIR_NAME);
    let crate_entries = match std::fs::read_dir(&build_dir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::debug!(error = %err, dir = %build_dir.display(), "build dir not present yet");
            return;
        }
    };
    for crate_res in crate_entries {
        let crate_entry = match crate_res {
            Ok(e) => e,
            Err(err) => {
                tracing::debug!(error = %err, dir = %build_dir.display(), "skipping unreadable build crate entry");
                continue;
            }
        };
        let crate_path = crate_entry.path();
        if !crate_path.is_dir() {
            continue;
        }
        let hash_entries = match std::fs::read_dir(&crate_path) {
            Ok(rd) => rd,
            Err(err) => {
                tracing::debug!(error = %err, dir = %crate_path.display(), "skipping unreadable build crate dir");
                continue;
            }
        };
        for hash_res in hash_entries {
            let hash_entry = match hash_res {
                Ok(e) => e,
                Err(err) => {
                    tracing::debug!(error = %err, dir = %crate_path.display(), "skipping unreadable build hash entry");
                    continue;
                }
            };
            let out_dir = hash_entry.path().join(CARGO_BUILD_OUT_DIR_NAME);
            if out_dir.is_dir() {
                collect_prefill_binaries_in_dir(&out_dir, candidates);
            }
        }
    }
}

fn find_built_prefill_bench_binary_in(
    target_root: &Path,
) -> Option<(std::time::SystemTime, PathBuf)> {
    let mut candidates: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
    for profile in CARGO_PROFILES {
        let profile_dir = target_root.join(profile);
        collect_prefill_binaries_in_dir(&profile_dir.join(CARGO_DEPS_DIR_NAME), &mut candidates);
        collect_cargo_build_out_prefill_binaries(&profile_dir, &mut candidates);
    }
    candidates.sort_by_key(|b| std::cmp::Reverse(b.0));
    candidates.into_iter().next()
}

fn find_built_prefill_bench_binary() -> Option<(std::time::SystemTime, PathBuf)> {
    let target_root = match std::env::var_os("CARGO_TARGET_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => Path::new(WORKSPACE_ROOT).join("target"),
    };
    find_built_prefill_bench_binary_in(&target_root)
}

fn extract_cargo_executable(stdout: &str, target_name: &str) -> Option<PathBuf> {
    let mut matched: Option<PathBuf> = None;
    for raw_line in stdout.lines() {
        let line = raw_line.trim();
        if !line.starts_with('{') {
            continue;
        }
        let msg = match serde_json::from_str::<CargoArtifactMessage>(line) {
            Ok(parsed) => parsed,
            Err(err) => {
                tracing::debug!(error = %err, "ignoring non-artifact cargo json line");
                continue;
            }
        };
        if msg.reason != CARGO_REASON_COMPILER_ARTIFACT {
            continue;
        }
        let Some(target) = msg.target else {
            continue;
        };
        if target.name != target_name {
            continue;
        }
        let Some(exe) = msg.executable else {
            continue;
        };
        if exe.as_os_str().is_empty() {
            continue;
        }
        match std::fs::metadata(&exe) {
            Ok(meta) if is_executable_metadata(&meta) => {
                matched = Some(exe);
            }
            Ok(_) => {
                tracing::debug!(
                    path = %exe.display(),
                    "cargo artifact executable is not an executable regular file"
                );
            }
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    path = %exe.display(),
                    "cargo artifact executable metadata read failed"
                );
            }
        }
    }
    matched
}

fn ensure_prefill_bench_binary() -> PathBuf {
    let bench_src = Path::new(WORKSPACE_ROOT).join("crates/flm-engine/benches/prefill.rs");
    let src_mtime = std::fs::metadata(&bench_src)
        .and_then(|m| m.modified())
        .expect("read mtime of crates/flm-engine/benches/prefill.rs");
    if let Some((bin_mtime, existing)) = find_built_prefill_bench_binary()
        && bin_mtime >= src_mtime
    {
        return existing;
    }
    let cargo_bin = std::env::var("CARGO").unwrap_or_else(|err| {
        tracing::debug!(error = %err, "CARGO env var unset; falling back to cargo");
        "cargo".to_owned()
    });
    let output = Command::new(cargo_bin)
        .current_dir(WORKSPACE_ROOT)
        .args([
            "test",
            "-j",
            "2",
            "--bench",
            PREFILL_BENCH_TARGET,
            "--no-run",
            CARGO_MESSAGE_FORMAT_JSON_ARG,
            "-p",
            "flm-engine",
        ])
        .output()
        .expect("invoke cargo test --bench prefill --no-run --message-format=json");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "compiling prefill bench must succeed: stderr={stderr}"
    );
    if let Some(exe) = extract_cargo_executable(&stdout, PREFILL_BENCH_TARGET) {
        return exe;
    }
    find_built_prefill_bench_binary()
        .map(|(_, path)| path)
        .expect("locate compiled prefill-* binary in target/*/{deps,build/*/*/out}")
}

fn write_test_executable(path: &Path) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create fake artifact directory");
    }
    std::fs::write(path, b"#!/bin/sh\nexit 0\n").expect("write fake artifact binary");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod fake artifact binary");
    }
}

fn assert_prefill_discovery_supports_cargo_1100_and_json() {
    let tmp = tempfile::tempdir().expect("create tempdir for discovery verification");
    let cargo_1100_root = tmp.path().join("cargo1100");
    let exe_suffix = if std::env::consts::EXE_EXTENSION.is_empty() {
        String::new()
    } else {
        format!(".{}", std::env::consts::EXE_EXTENSION)
    };
    let build_out = cargo_1100_root.join("debug/build/flm-engine/a1b2c3d4e5f60718/out");
    let dep_file = build_out.join("prefill-a1b2c3d4e5f60718.d");
    write_test_executable(&dep_file);
    let cargo_1100_bin = build_out.join(format!("prefill-a1b2c3d4e5f60718{exe_suffix}"));
    write_test_executable(&cargo_1100_bin);

    let (_, found_1100) = find_built_prefill_bench_binary_in(&cargo_1100_root)
        .expect("discover prefill binary in Cargo 1.100 build/<crate>/<hash>/out/");
    assert_eq!(found_1100, cargo_1100_bin);

    let legacy_root = tmp.path().join("legacy");
    let legacy_bin = legacy_root.join(format!("release/deps/prefill-7c6b5a4938271605{exe_suffix}"));
    write_test_executable(&legacy_bin);
    let (_, found_legacy) = find_built_prefill_bench_binary_in(&legacy_root)
        .expect("discover prefill binary in legacy release/deps/");
    assert_eq!(found_legacy, legacy_bin);

    let wrong_target_msg = serde_json::to_string(&CargoArtifactMessage {
        reason: CARGO_REASON_COMPILER_ARTIFACT.to_owned(),
        target: Some(CargoArtifactTarget {
            name: "flm_engine".to_owned(),
        }),
        executable: Some(legacy_bin),
    })
    .expect("serialize non-matching target artifact");
    let matching_msg = serde_json::to_string(&CargoArtifactMessage {
        reason: CARGO_REASON_COMPILER_ARTIFACT.to_owned(),
        target: Some(CargoArtifactTarget {
            name: PREFILL_BENCH_TARGET.to_owned(),
        }),
        executable: Some(cargo_1100_bin.clone()),
    })
    .expect("serialize matching target artifact");
    let json_stdout = format!("plain line\n{{bad-json\n{wrong_target_msg}\n{matching_msg}\n");
    assert_eq!(
        extract_cargo_executable(&json_stdout, PREFILL_BENCH_TARGET),
        Some(cargo_1100_bin)
    );
    assert_eq!(
        extract_cargo_executable(&wrong_target_msg, PREFILL_BENCH_TARGET),
        None
    );
}

fn has_physical_vulkan_gpu() -> bool {
    match flm_cli::backend::init_context(BackendKind::Vulkan) {
        Ok(dev) => {
            flm_cli::backend::backend_kind_of(dev.as_ref()) == BackendKind::Vulkan
                && !flm_engine::device::is_software_rasterizer(dev.as_ref())
        }
        Err(err) => {
            tracing::debug!(error = %err, "Vulkan context unavailable; using software/synthetic device gate");
            false
        }
    }
}

#[test]
fn test_l179_all_five_suites_fail_loudly_on_missing_checkpoint_and_invalid_topology() {
    let _serial = lock_l179_bench();
    let physical_gpu = has_physical_vulkan_gpu();
    let allow_sw_gpu = !physical_gpu;
    let tmp = tempfile::tempdir().expect("create tempdir");
    let missing_path = tmp.path().join("nonexistent-l179-checkpoint");
    let missing_str = missing_path.display().to_string();

    if !physical_gpu {
        let sw_err = run_bench_tiers(
            &BenchTiersArgs {
                models: "flm-tiny".to_owned(),
                out_json: None,
                pp: 8,
                tg: 2,
                allow_synthetic: false,
            },
            BackendKind::Vulkan,
            false,
        )
        .expect_err("allow_synthetic=false must fail loudly on software rasterizer / missing GPU");
        assert_ne!(sw_err.to_string(), "");

        let browser_sw_err = run_browser_benchmark(&BrowserBenchOptions {
            model_dir: Some(PathBuf::from("flm-tiny")),
            allow_synthetic: false,
            ..BrowserBenchOptions::default()
        })
        .expect_err("browser allow_synthetic=false must fail loudly on software rasterizer");
        assert_ne!(browser_sw_err.to_string(), "");
    }

    // 1. tiers: missing checkpoint fails loudly
    let tiers_err = run_bench_tiers(
        &BenchTiersArgs {
            models: missing_str.clone(),
            out_json: None,
            pp: 8,
            tg: 2,
            allow_synthetic: false,
        },
        BackendKind::Vulkan,
        false,
    )
    .expect_err("tiers with allow_synthetic=false must fail loudly on missing checkpoint");
    assert_ne!(tiers_err.to_string(), "");

    // 2. stream-moe: missing checkpoint AND dense checkpoint both fail loudly
    let stream_missing_err = run_bench_stream_moe(
        &BenchStreamMoeArgs {
            model: missing_str.clone(),
            slot_budgets_mb: "1".to_owned(),
            out_json: None,
            allow_synthetic: false,
        },
        BackendKind::Vulkan,
        false,
    )
    .expect_err("stream-moe with allow_synthetic=false must fail loudly on missing checkpoint");
    assert_ne!(stream_missing_err.to_string(), "");

    let dense_ckpt = create_real_dense_checkpoint_dir("flm_l179_dense_ckpt_");
    let stream_dense_err = run_bench_stream_moe(
        &BenchStreamMoeArgs {
            model: dense_ckpt.path().display().to_string(),
            slot_budgets_mb: "1".to_owned(),
            out_json: None,
            allow_synthetic: allow_sw_gpu,
        },
        BackendKind::Cpu,
        false,
    )
    .expect_err("stream-moe must fail loudly when given a dense 0-expert checkpoint");
    assert!(
        stream_dense_err.to_string().contains("dense"),
        "{stream_dense_err}"
    );

    // 3. scheduler: missing checkpoint anywhere in roster fails loudly
    let sched_err = run_bench_scheduler(
        &BenchSchedulerArgs {
            roster: format!("flm-tiny,{missing_str}"),
            out_json: None,
            allow_synthetic: false,
        },
        BackendKind::Cpu,
        false,
    )
    .expect_err("scheduler must fail loudly when any roster model is missing");
    assert_ne!(sched_err.to_string(), "");

    // 4. moe-prefetch: missing checkpoint AND dense checkpoint both fail loudly
    let moe_missing_err = run_moe_prefetch_benchmark(&MoePrefetchBenchOptions {
        model_dir: missing_path.clone(),
        cold_cache: true,
        slot_budgets: vec![16],
        decode_steps: 2,
        json: false,
        allow_synthetic: false,
    })
    .expect_err("moe-prefetch with allow_synthetic=false must fail loudly on missing checkpoint");
    assert_ne!(moe_missing_err.to_string(), "");

    let moe_dense_err = run_moe_prefetch_benchmark_with_backend(
        &MoePrefetchBenchOptions {
            model_dir: PathBuf::from("flm-tiny"),
            cold_cache: true,
            slot_budgets: vec![16],
            decode_steps: 2,
            json: false,
            allow_synthetic: false,
        },
        BackendKind::Cpu,
    )
    .expect_err("moe-prefetch must fail loudly on dense checkpoint without >=2 MoE layers");
    assert!(moe_dense_err.to_string().contains("MoE"), "{moe_dense_err}");

    // 5. browser: missing checkpoint AND empty default options both fail loudly
    let browser_default_err = run_browser_benchmark(&BrowserBenchOptions::default())
        .expect_err("browser default options (allow_synthetic=false) must fail without model");
    assert_ne!(browser_default_err.to_string(), "");

    let browser_missing_err = run_browser_benchmark(&BrowserBenchOptions {
        model_dir: Some(missing_path),
        allow_synthetic: false,
        ..BrowserBenchOptions::default()
    })
    .expect_err("browser with allow_synthetic=false must fail loudly on missing model_dir");
    assert_ne!(browser_missing_err.to_string(), "");
}

#[test]
fn test_l179_real_checkpoint_tiers_vulkan_gpu_moves_with_workload() {
    let _serial = lock_l179_bench();
    let physical_gpu = has_physical_vulkan_gpu();
    let allow_sw_gpu = !physical_gpu;
    let tmp_out = tempfile::tempdir().expect("create tempdir");
    let out_small = tmp_out.path().join("tiers_flm_tiny_small.json");
    let out_large = tmp_out.path().join("tiers_flm_tiny_large.json");

    let rep_small = run_bench_tiers(
        &BenchTiersArgs {
            models: "flm-tiny".to_owned(),
            out_json: Some(out_small.clone()),
            pp: 16,
            tg: 4,
            allow_synthetic: allow_sw_gpu,
        },
        BackendKind::Vulkan,
        false,
    )
    .expect("run_bench_tiers on real flm-tiny over Vulkan must succeed");
    assert!(rep_small.mpr.is_complete());
    assert!(out_small.is_file());
    let gpu_lower = rep_small.mpr.device.device_name.to_ascii_lowercase();
    assert_ne!(gpu_lower, "cpu");
    if physical_gpu {
        assert!(
            !gpu_lower.contains("llvmpipe") && !gpu_lower.contains("lavapipe"),
            "expected physical GPU in MPR device.device_name, got '{}'",
            rep_small.mpr.device.device_name
        );
    }

    let rep_large = run_bench_tiers(
        &BenchTiersArgs {
            models: "flm-tiny".to_owned(),
            out_json: Some(out_large.clone()),
            pp: 64,
            tg: 12,
            allow_synthetic: allow_sw_gpu,
        },
        BackendKind::Vulkan,
        false,
    )
    .expect("run_bench_tiers --pp 64 --tg 12 on real flm-tiny must succeed");
    assert!(out_large.is_file());

    let row_s = rep_small.tiers.first().expect("small tier row");
    let row_l = rep_large.tiers.first().expect("large tier row");
    assert_eq!(row_s.prefill_tokens, 16);
    assert_eq!(row_s.decode_tokens, 4);
    assert_eq!(row_l.prefill_tokens, 64);
    assert_eq!(row_l.decode_tokens, 12);
    assert_eq!(row_s.warm_pipeline_compiles, 0);
    assert_eq!(row_l.warm_pipeline_compiles, 0);
    assert!(row_s.decode_replay_hit);
    assert_eq!(row_s.host_blocking_waits_per_step, 1);
    assert!(row_s.prefill_tok_per_s > 0.0 && row_s.decode_tok_per_s > 0.0);
    assert!(row_s.peak_rss_mib > 0.0 && row_s.peak_rss_mib < 1024.0);
    assert!(
        (row_s.ttft_ms - row_l.ttft_ms).abs() > f64::EPSILON,
        "ttft_ms must vary across pp=16 ({}) vs pp=64 ({})",
        row_s.ttft_ms,
        row_l.ttft_ms
    );

    // When a physical Vulkan GPU is present and FLM_TEST_REAL_WEIGHTS=1 is set (AGENTS.md §10),
    // also run full 597 MB qwen3.5-0.8b checkpoint (--pp 16 --tg 4 < 1 GiB RSS).
    if physical_gpu && flm_testkit::gpu::real_weights_enabled() {
        let out_qwen = tmp_out.path().join("tiers_qwen35_08b.json");
        let rep_qwen = run_bench_tiers(
            &BenchTiersArgs {
                models: "qwen3.5-0.8b".to_owned(),
                out_json: Some(out_qwen.clone()),
                pp: 16,
                tg: 4,
                allow_synthetic: false,
            },
            BackendKind::Vulkan,
            false,
        )
        .expect("run_bench_tiers on real qwen3.5-0.8b over physical Vulkan GPU must succeed");
        assert!(rep_qwen.mpr.is_complete());
        assert!(out_qwen.is_file());
        let qwen_row = rep_qwen.tiers.first().expect("qwen3.5-0.8b row");
        assert_eq!(qwen_row.warm_pipeline_compiles, 0);
        assert_eq!(qwen_row.host_blocking_waits_per_step, 1);
        assert!(qwen_row.prefill_tok_per_s > 0.0 && qwen_row.decode_tok_per_s > 0.0);
        drop(rep_qwen);
    }
    assert_rss_within_one_gib("tiers_real_checkpoint");
}

#[test]
fn test_l179_real_checkpoint_stream_moe_and_moe_prefetch_counter_backed() {
    let _serial = lock_l179_bench();
    let allow_sw_gpu = !has_physical_vulkan_gpu();
    let moe_ckpt = create_real_moe_checkpoint_dir("flm_l179_moe_ckpt_");
    let tmp_out = tempfile::tempdir().expect("create tempdir");
    let stream_json = tmp_out.path().join("stream_moe_real.json");

    // 1. Real checkpoint stream-moe: 1 MiB constrained Class S vs 8 MiB full-resident Class R
    let stream_rep = run_bench_stream_moe(
        &BenchStreamMoeArgs {
            model: moe_ckpt.path().display().to_string(),
            slot_budgets_mb: "1,8".to_owned(),
            out_json: Some(stream_json.clone()),
            allow_synthetic: allow_sw_gpu,
        },
        BackendKind::Vulkan,
        false,
    )
    .expect("run_bench_stream_moe on real MoE checkpoint over Vulkan must succeed");
    assert!(stream_rep.mpr.is_complete());
    assert!(stream_json.is_file());
    assert_eq!(stream_rep.budgets.len(), 2);
    let b_tight = &stream_rep.budgets[0];
    let b_full = &stream_rep.budgets[1];
    assert!(
        b_tight.slot_capacity < b_full.slot_capacity,
        "1 MiB slot capacity ({}) must be strictly smaller than 8 MiB full capacity ({})",
        b_tight.slot_capacity,
        b_full.slot_capacity
    );
    assert!(b_full.cache_hit_ratio >= b_tight.cache_hit_ratio);
    assert!((b_full.cache_hit_ratio - 1.0).abs() < 1e-6);
    assert_eq!(b_full.evictions, 0);
    assert!(b_tight.p50_decode_ms > 0.0 && b_tight.p99_decode_ms >= b_tight.p50_decode_ms);
    assert!(
        b_tight.rel_l2_vs_resident < 1e-3,
        "Class S vs Class R rel_l2 ({}) must stay tight on Vulkan",
        b_tight.rel_l2_vs_resident
    );
    assert!(b_tight.uma_within_budget && b_full.uma_within_budget);

    // 2. Real checkpoint moe-prefetch: cold-cache & warm-cache counter sensitivity
    let prefetch_cold = run_moe_prefetch_benchmark_with_backend(
        &MoePrefetchBenchOptions {
            model_dir: moe_ckpt.path().to_path_buf(),
            cold_cache: true,
            slot_budgets: vec![24, 64],
            decode_steps: 4,
            json: false,
            allow_synthetic: allow_sw_gpu,
        },
        BackendKind::Vulkan,
    )
    .expect("run_moe_prefetch_benchmark cold_cache=true on real MoE checkpoint must succeed");
    assert_eq!(prefetch_cold.rows.len(), 2);
    for row in &prefetch_cold.rows {
        assert!(
            row.disabled_sync_repairs > 0,
            "cold-cache Disabled strategy must record >0 synchronous repairs"
        );
        assert!(
            row.lookahead_prefetch_hits + row.lookahead_sync_repairs > 0,
            "LookaheadGate must record live prefetch_hits + sync_repairs counters"
        );
        assert!(
            row.lookahead_sync_repairs <= row.disabled_sync_repairs,
            "LookaheadGate sync_repairs ({}) must be <= Disabled sync_repairs ({})",
            row.lookahead_sync_repairs,
            row.disabled_sync_repairs
        );
        assert!(row.disabled_tpot_ms > 0.0 && row.lookahead_tpot_ms > 0.0);
    }

    let prefetch_warm = run_moe_prefetch_benchmark_with_backend(
        &MoePrefetchBenchOptions {
            model_dir: moe_ckpt.path().to_path_buf(),
            cold_cache: false,
            slot_budgets: vec![16, 384],
            decode_steps: 4,
            json: false,
            allow_synthetic: allow_sw_gpu,
        },
        BackendKind::Vulkan,
    )
    .expect("run_moe_prefetch_benchmark warm-cache on real MoE checkpoint must succeed");
    let warm_tight = &prefetch_warm.rows[0];
    let warm_resident = &prefetch_warm.rows[1];
    assert!(
        warm_tight.disabled_sync_repairs > warm_resident.disabled_sync_repairs,
        "16-slot constrained pool must incur more sync_repairs ({}) than 384-slot full pool ({})",
        warm_tight.disabled_sync_repairs,
        warm_resident.disabled_sync_repairs
    );
    assert_eq!(warm_resident.disabled_sync_repairs, 0);
    assert_rss_within_one_gib("stream_moe_and_moe_prefetch");
}

#[test]
fn test_l179_real_checkpoint_scheduler_and_browser_wgpu_counter_backed() {
    let _serial = lock_l179_bench();
    let allow_sw_gpu = !has_physical_vulkan_gpu();
    let tmp_out = tempfile::tempdir().expect("create tempdir");
    let sched_32_json = tmp_out.path().join("sched_32.json");
    let sched_96_json = tmp_out.path().join("sched_96.json");
    let moe_ckpt = create_real_moe_checkpoint_dir("flm_l179_sched_browser_moe_");
    let three_tier_roster = format!("flm-tiny,models/flm-tiny,{}", moe_ckpt.path().display());

    // 1. Real checkpoint scheduler: saved_prefix_tokens moves with shared_prefix_len via live Runtime
    let sched_32 = run_bench_scheduler_with_prefix_len(
        &BenchSchedulerArgs {
            roster: three_tier_roster.clone(),
            out_json: Some(sched_32_json.clone()),
            allow_synthetic: allow_sw_gpu,
        },
        BackendKind::Vulkan,
        32,
        false,
    )
    .expect("run_bench_scheduler_with_prefix_len(32) on real 3-tier roster must succeed");
    let sched_96 = run_bench_scheduler_with_prefix_len(
        &BenchSchedulerArgs {
            roster: three_tier_roster,
            out_json: Some(sched_96_json.clone()),
            allow_synthetic: allow_sw_gpu,
        },
        BackendKind::Vulkan,
        96,
        false,
    )
    .expect("run_bench_scheduler_with_prefix_len(96) on real 3-tier roster must succeed");

    assert!(sched_32.mpr.is_complete() && sched_96.mpr.is_complete());
    assert!(sched_32_json.is_file() && sched_96_json.is_file());
    assert!(sched_32.direct_reply_ttft_ms > 0.0 && sched_32.escalated_ttft_ms > 0.0);
    assert!(sched_32.dynamic_free_prefill_upgrades > 0);
    assert!(sched_32.zero_weight_swap_coalesced_turns > 0);
    assert!(sched_32.saved_prefix_tokens > 0);
    assert!(
        sched_96.saved_prefix_tokens > sched_32.saved_prefix_tokens,
        "96-token shared prefix must reuse strictly more runtime tokens ({}) than 32-token shared prefix ({})",
        sched_96.saved_prefix_tokens,
        sched_32.saved_prefix_tokens
    );

    // 2. Real checkpoint browser WgpuDevice + MultiChunkSlotPool: dense flm-tiny & MoE slot sensitivity
    let browser_md = tmp_out.path().join("browser_flm_tiny.md");
    let browser_dense = run_browser_benchmark(&BrowserBenchOptions {
        model_dir: Some(PathBuf::from("flm-tiny")),
        output_markdown: Some(browser_md.clone()),
        slot_budget: 8,
        allow_synthetic: allow_sw_gpu,
        ..BrowserBenchOptions::default()
    })
    .expect("run_browser_benchmark on real flm-tiny over WgpuDevice must succeed");
    assert!(browser_dense.is_valid());
    assert!(browser_md.is_file());
    assert_ne!(browser_dense.provenance.adapter, DEFAULT_BROWSER_ADAPTER);
    assert!(browser_dense.r_mb_per_sec > 0.0);
    assert!(browser_dense.r_bytes_transferred > 0);
    assert!(browser_dense.http_range_bytes > 0);
    assert!(browser_dense.e2e_roundtrip_ms > 0.0);

    let browser_moe_tight = run_browser_benchmark(&BrowserBenchOptions {
        model_dir: Some(moe_ckpt.path().to_path_buf()),
        slot_budget: 6,
        allow_synthetic: allow_sw_gpu,
        ..BrowserBenchOptions::default()
    })
    .expect("run_browser_benchmark 6-slot MoE on WgpuDevice must succeed");
    let browser_moe_wide = run_browser_benchmark(&BrowserBenchOptions {
        model_dir: Some(moe_ckpt.path().to_path_buf()),
        slot_budget: 128,
        allow_synthetic: allow_sw_gpu,
        ..BrowserBenchOptions::default()
    })
    .expect("run_browser_benchmark 128-slot MoE on WgpuDevice must succeed");
    assert!(browser_moe_tight.is_valid() && browser_moe_wide.is_valid());
    assert!(
        browser_moe_tight.h_cache_misses >= browser_moe_wide.h_cache_misses
            && browser_moe_wide.r_bytes_transferred != browser_moe_tight.r_bytes_transferred,
        "browser MoE residency and upload counters must respond to slot_budget (6 vs 128)"
    );
    assert_rss_within_one_gib("scheduler_and_browser");
}

#[test]
fn test_l179_prefill_bench_binary_real_checkpoint_and_fail_loud() {
    let _serial = lock_l179_bench();
    assert_prefill_discovery_supports_cargo_1100_and_json();
    let physical_gpu = has_physical_vulkan_gpu();
    let prefill_bin = ensure_prefill_bench_binary();
    let bench_src = Path::new(WORKSPACE_ROOT).join("crates/flm-engine/benches/prefill.rs");
    let src_mtime = std::fs::metadata(&bench_src)
        .and_then(|m| m.modified())
        .expect("read mtime of crates/flm-engine/benches/prefill.rs");
    let bin_mtime = std::fs::metadata(&prefill_bin)
        .and_then(|m| m.modified())
        .expect("read mtime of resolved prefill bench binary");
    assert!(
        bin_mtime >= src_mtime,
        "resolved prefill bench binary {} must be at least as new as {}",
        prefill_bin.display(),
        bench_src.display()
    );
    let tmp = tempfile::tempdir().expect("create tempdir");
    let missing_dir = tmp.path().join("missing-prefill-checkpoint");

    // 1. Fail-loud on nonexistent FLM_BENCH_MODEL_DIR (even when FLM_BENCH_ALLOW_SYNTHETIC=1)
    let fail_out = Command::new(&prefill_bin)
        .current_dir(WORKSPACE_ROOT)
        .arg("--nocapture")
        .env("FLM_BENCH_MODEL_DIR", &missing_dir)
        .env("FLM_BENCH_ALLOW_SYNTHETIC", "1")
        .output()
        .expect("execute prefill bench with nonexistent FLM_BENCH_MODEL_DIR");
    let fail_combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&fail_out.stdout),
        String::from_utf8_lossy(&fail_out.stderr)
    );
    assert!(
        !fail_out.status.success(),
        "prefill bench must fail loudly on nonexistent FLM_BENCH_MODEL_DIR"
    );
    assert!(
        fail_combined.contains("missing config.json / safetensors weights"),
        "expected explicit checkpoint validation error, got: {fail_combined}"
    );

    if !physical_gpu {
        let sw_fail = Command::new(&prefill_bin)
            .current_dir(WORKSPACE_ROOT)
            .env("FLM_BENCH_MODEL_DIR", "models/flm-tiny")
            .env_remove("FLM_BENCH_ALLOW_SYNTHETIC")
            .output()
            .expect("execute prefill bench on software GPU without --allow-synthetic");
        assert!(
            !sw_fail.status.success(),
            "prefill bench must fail loudly on software rasterizer without --allow-synthetic"
        );
    }

    // 2. Real checkpoint execution on models/flm-tiny
    let mut ok_cmd = Command::new(&prefill_bin);
    ok_cmd
        .current_dir(WORKSPACE_ROOT)
        .arg("--nocapture")
        .env("FLM_BENCH_MODEL_DIR", "models/flm-tiny")
        .env("FLM_BENCH_PP", "64");
    if physical_gpu {
        ok_cmd.env_remove("FLM_BENCH_ALLOW_SYNTHETIC");
    } else {
        ok_cmd.env("FLM_BENCH_ALLOW_SYNTHETIC", "1");
    }
    let ok_out = ok_cmd
        .output()
        .expect("execute prefill bench against real models/flm-tiny");
    let stdout = String::from_utf8_lossy(&ok_out.stdout);
    let stderr = String::from_utf8_lossy(&ok_out.stderr);
    assert!(
        ok_out.status.success(),
        "prefill bench on real models/flm-tiny failed: stdout={stdout}, stderr={stderr}"
    );
    assert!(
        stdout.contains("prefill_bench") && stdout.contains("prompt_tokens=64"),
        "expected structured prefill_bench telemetry line, got stdout={stdout}"
    );
    let ratio_val: f64 = stdout
        .split_whitespace()
        .find_map(|tok| tok.strip_prefix("weight_read_ratio="))
        .map(|v| v.parse::<f64>().expect("parse weight_read_ratio float"))
        .expect("locate weight_read_ratio= in prefill_bench stdout");
    assert!(
        ratio_val > 1.5,
        "batched prefill weight_read_ratio must exceed 1.5 on real flm-tiny, got {ratio_val}"
    );
    assert_rss_within_one_gib("prefill_bench_binary");
}
