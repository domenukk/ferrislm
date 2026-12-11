// verification-level: V5
//! Acceptance tests for multi-device placement reachability (`L140.A.2`).
//!
//! Verifies:
//! 1. `flm run --split-mode layer` over two device handles produces identical greedy tokens
//!    to single-device execution and records a `DeviceHop` per layer boundary.
//! 2. Mismatched `--tensor-split` weights count vs device count exits non-zero at startup.
//! 3. Specifying a missing/out-of-bounds device index exits non-zero at startup.
//! 4. Gate R: Ignoring `split_mode` in the loader leaves 0 `DeviceHop`s in the trace, failing the hop check.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{error::Error, process::Command, sync::Arc};

use flm_engine::{
    Engine, decode_step,
    device::{DevicePlacementPlan, LayerRange, SplitMode, Stage},
    state_machine::drivers::{build_seeded_random_model, decode_step_with_placement_plan},
};
use flm_model::ModelConfig;
use flm_ops::CpuDevice;
use flm_testkit::tiny::llama::{LlamaVariant, TinyLlamaSpec};
use flm_tokenizer::BpeTokenizer;

type TestResult = Result<(), Box<dyn Error>>;

const fn flm_bin() -> &'static str {
    env!("CARGO_BIN_EXE_flm")
}

fn create_test_model_fixture() -> Result<tempfile::TempDir, Box<dyn Error>> {
    let temp_dir = tempfile::Builder::new()
        .prefix("flm_test_l140_placement_")
        .tempdir()?;
    let spec = TinyLlamaSpec {
        num_layers: 4,
        hidden_size: 64,
        intermediate_size: 128,
        vocab_size: 1024,
        ..TinyLlamaSpec::new(LlamaVariant::Llama)
    };
    spec.create_in_dir(temp_dir.path())?;
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(temp_dir.path(), spec.vocab_size)?;
    let tok_cfg = serde_json::json!({
        "chat_template": "{{ messages[0]['content'] }}"
    });
    std::fs::write(
        temp_dir.path().join("tokenizer_config.json"),
        tok_cfg.to_string(),
    )?;
    Ok(temp_dir)
}

#[test]
fn test_l140_placement_plan_two_devices_parity_and_device_hop() -> TestResult {
    let fixture = create_test_model_fixture()?;
    let model_path = fixture.path().to_str().ok_or("utf-8 path")?;

    // 1. Single-device reference run on CPU
    let baseline_output = Command::new(flm_bin())
        .args([
            "run",
            model_path,
            "--backend",
            "cpu",
            "--prompt",
            "<|user|>hello<|end|>",
            "--max-tokens",
            "4",
            "--greedy",
            "--json",
        ])
        .output()?;

    assert!(
        baseline_output.status.success(),
        "baseline flm run must exit 0, stderr: {}",
        String::from_utf8_lossy(&baseline_output.stderr)
    );
    let baseline_stdout = String::from_utf8(baseline_output.stdout)?;
    let baseline_json: serde_json::Value = serde_json::from_str(&baseline_stdout)?;
    let baseline_text = baseline_json
        .get("text")
        .and_then(serde_json::Value::as_str)
        .ok_or("missing text in baseline JSON")?;
    let baseline_hops = match baseline_json
        .get("device_hops")
        .and_then(serde_json::Value::as_u64)
        .as_ref()
    {
        Some(&val) => val,
        None => 0,
    };
    assert_eq!(baseline_hops, 0, "single-device must record 0 device hops");

    // 2. Multi-device layer split run over two device handles
    let split_output = Command::new(flm_bin())
        .args([
            "run",
            model_path,
            "--backend",
            "cpu",
            "--prompt",
            "<|user|>hello<|end|>",
            "--max-tokens",
            "4",
            "--greedy",
            "--split-mode",
            "layer",
            "--devices",
            "0,1",
            "--json",
        ])
        .output()?;

    assert!(
        split_output.status.success(),
        "two-device flm run must exit 0, stderr: {}",
        String::from_utf8_lossy(&split_output.stderr)
    );
    let split_stdout = String::from_utf8(split_output.stdout)?;
    let split_stderr = String::from_utf8_lossy(&split_output.stderr);
    let split_json: serde_json::Value = serde_json::from_str(&split_stdout)?;
    let split_text = split_json
        .get("text")
        .and_then(serde_json::Value::as_str)
        .ok_or("missing text in split JSON")?;
    let split_hops = match split_json
        .get("device_hops")
        .and_then(serde_json::Value::as_u64)
        .as_ref()
    {
        Some(&val) => val,
        None => 0,
    };

    // Assert exact greedy token parity against single device
    assert_eq!(
        split_text, baseline_text,
        "two-device layer split must produce identical greedy tokens to single device"
    );

    // Assert DeviceHop was recorded per boundary in output trace
    assert!(
        split_hops > 0 || split_stdout.contains("DeviceHop") || split_stderr.contains("DeviceHop"),
        "two-device layer split must record DeviceHop in execution trace"
    );

    Ok(())
}

#[test]
fn test_l140_mismatched_tensor_split_exits_nonzero() -> TestResult {
    let fixture = create_test_model_fixture()?;
    let model_path = fixture.path().to_str().ok_or("utf-8 path")?;

    // Pass 3 split weights for 2 devices -> must fail at startup
    let output = Command::new(flm_bin())
        .args([
            "run",
            model_path,
            "--backend",
            "cpu",
            "--prompt",
            "<|user|>hello<|end|>",
            "--split-mode",
            "layer",
            "--devices",
            "0,1",
            "--tensor-split",
            "1,1,1",
        ])
        .output()?;

    assert!(
        !output.status.success(),
        "mismatched --tensor-split (3 weights for 2 devices) must exit non-zero"
    );
    let stderr_str = String::from_utf8_lossy(&output.stderr);
    let stdout_str = String::from_utf8_lossy(&output.stdout);
    assert!(
        stderr_str.contains("tensor_split") || stdout_str.contains("tensor_split"),
        "error message must describe tensor_split mismatch, got: {stderr_str}"
    );

    Ok(())
}

#[test]
fn test_l140_missing_device_exits_nonzero() -> TestResult {
    let fixture = create_test_model_fixture()?;
    let model_path = fixture.path().to_str().ok_or("utf-8 path")?;

    // Pass an out-of-range / missing device index -> must fail at startup
    let output = Command::new(flm_bin())
        .args([
            "run",
            model_path,
            "--backend",
            "cpu",
            "--prompt",
            "<|user|>hello<|end|>",
            "--split-mode",
            "layer",
            "--devices",
            "0,99",
        ])
        .output()?;

    assert!(
        !output.status.success(),
        "missing device index must exit non-zero"
    );
    let stderr_str = String::from_utf8_lossy(&output.stderr);
    let stdout_str = String::from_utf8_lossy(&output.stdout);
    assert!(
        stderr_str.contains("missing")
            || stderr_str.contains("unavailable")
            || stdout_str.contains("missing"),
        "error message must describe missing device, got: {stderr_str}"
    );

    Ok(())
}

#[test]
fn test_l140_split_mode_none_has_no_device_hop() -> TestResult {
    let fixture = create_test_model_fixture()?;
    let model_path = fixture.path().to_str().ok_or("utf-8 path")?;

    // When --split-mode is none (even if multiple devices are listed), no DeviceHop is recorded
    let output = Command::new(flm_bin())
        .args([
            "run",
            model_path,
            "--backend",
            "cpu",
            "--prompt",
            "<|user|>hello<|end|>",
            "--max-tokens",
            "4",
            "--greedy",
            "--split-mode",
            "none",
            "--devices",
            "0,1",
            "--json",
        ])
        .output()?;

    assert!(
        output.status.success(),
        "flm run --split-mode none must exit 0, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout_str = String::from_utf8(output.stdout)?;
    let json_val: serde_json::Value = serde_json::from_str(&stdout_str)?;
    let hops = match json_val
        .get("device_hops")
        .and_then(serde_json::Value::as_u64)
        .as_ref()
    {
        Some(&val) => val,
        None => 0,
    };

    assert_eq!(
        hops, 0,
        "when split_mode is none, 0 device hops must be recorded"
    );
    assert!(
        !stdout_str.contains("DeviceHop: transfer"),
        "output trace must not contain DeviceHop when split_mode is none"
    );

    Ok(())
}

#[test]
fn test_l140_in_memory_engine_placement_parity_and_device_hop() -> TestResult {
    let spec = TinyLlamaSpec {
        num_layers: 4,
        hidden_size: 64,
        intermediate_size: 128,
        vocab_size: 64,
        ..TinyLlamaSpec::new(LlamaVariant::Llama)
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())
        .map_err(|e| format!("TinyLlamaSpec config must parse: {e}"))?;

    let dev0: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(CpuDevice::new());
    let dev1: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(CpuDevice::new());
    let devices = vec![Arc::clone(&dev0), Arc::clone(&dev1)];

    let model = Arc::new(build_seeded_random_model(
        Arc::clone(&dev0),
        &config,
        0x140A_2001,
    ));
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let engine = Engine::new(
        Arc::clone(&model),
        tokenizer,
        flm_common::GenerationConfig::default(),
    )?
    .with_force_cpu(true);

    let two_dev_plan = DevicePlacementPlan::from_tensor_split_str(4, SplitMode::Layer, "1,1")
        .map_err(|e| format!("1:1 split plan failed: {e}"))?;
    assert_eq!(
        two_dev_plan.ranges,
        vec![
            LayerRange {
                start: 0,
                end: 2,
                device: 0,
            },
            LayerRange {
                start: 2,
                end: 4,
                device: 1,
            },
        ]
    );

    let expected_hop_bytes = config.hidden_size * size_of::<f32>();
    let expected_stages = vec![
        Stage::Embed { device: 0 },
        Stage::LayerRange {
            start: 0,
            end: 2,
            device: 0,
        },
        Stage::DeviceHop {
            from: 0,
            to: 1,
            bytes: expected_hop_bytes,
        },
        Stage::LayerRange {
            start: 2,
            end: 4,
            device: 1,
        },
        Stage::Head { device: 1 },
    ];
    assert_eq!(
        two_dev_plan.to_stages(config.hidden_size, 1),
        expected_stages
    );

    // 1. Single-device reference
    let mut single_state = engine.create_session()?;
    let mut single_logits = vec![0.0f32; config.vocab_size];
    decode_step(&model, 3, &mut single_state, &mut single_logits)?;

    // 2. Two-device placement plan forward
    let mut split_state = engine.create_session()?;
    let mut split_logits = vec![0.0f32; config.vocab_size];
    let executed_stages = decode_step_with_placement_plan(
        &model,
        &devices,
        &two_dev_plan,
        3,
        &mut split_state,
        &mut split_logits,
    )?;

    assert_eq!(executed_stages, expected_stages);
    assert!(executed_stages.contains(&Stage::DeviceHop {
        from: 0,
        to: 1,
        bytes: expected_hop_bytes,
    }));

    let max_diff = single_logits
        .iter()
        .zip(split_logits.iter())
        .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(
        max_diff < 1e-6,
        "Two-device layer-split logits diverged from single-device reference by {max_diff}"
    );

    Ok(())
}
