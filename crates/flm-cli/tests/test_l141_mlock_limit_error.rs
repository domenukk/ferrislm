// verification-level: V5
//! Acceptance test verifying `flm run --mlock` behavior under lowered and sufficient `RLIMIT_MEMLOCK` (`L141.C.2`).
#![cfg(test)]

use std::{error::Error, process::Command};

#[cfg(target_os = "linux")]
use flm_safetensors::source::ByteSource;
use flm_testkit::tiny::TinyBailingSpec;

type TestResult = Result<(), Box<dyn Error>>;

const fn flm_bin() -> &'static str {
    env!("CARGO_BIN_EXE_flm")
}

fn create_test_model_fixture() -> Result<tempfile::TempDir, Box<dyn Error>> {
    let temp_dir = tempfile::Builder::new()
        .prefix("flm_test_l141_mlock_")
        .tempdir()?;
    let spec = TinyBailingSpec {
        vocab_size: 1024,
        hidden_size: 64,
        intermediate_size: 128,
        num_layers: 2,
        num_experts: 8,
        ..Default::default()
    };
    spec.create_in_dir(temp_dir.path())?;
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(temp_dir.path(), spec.vocab_size)?;

    let tok_cfg = serde_json::json!({
        "chat_template": "<role>HUMAN</role>{{ messages[0]['content'] }}<|role_end|><role>ASSISTANT</role>"
    });
    std::fs::write(
        temp_dir.path().join("tokenizer_config.json"),
        tok_cfg.to_string(),
    )?;

    Ok(temp_dir)
}

#[cfg(unix)]
#[test]
fn test_mlock_lowered_limit_exits_nonzero_with_telemetry() -> TestResult {
    let fixture = create_test_model_fixture()?;
    let model_path = fixture.path();
    let weights_file = model_path.join("model.safetensors");
    let weights_len = usize::try_from(std::fs::metadata(&weights_file)?.len())?;

    let mut cmd = Command::new(flm_bin());
    cmd.arg("run")
        .arg(model_path)
        .arg("--prompt")
        .arg("Hello")
        .arg("--max-tokens")
        .arg("2")
        .arg("--mlock");

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Lower RLIMIT_MEMLOCK to 1024 bytes in child process so mlock fails with ENOMEM
        // SAFETY: setrlimit is an async-signal-safe POSIX syscall safe to run between fork and exec.
        unsafe {
            cmd.pre_exec(|| {
                let limit = rustix::process::Rlimit {
                    current: Some(1024),
                    maximum: Some(1024),
                };
                rustix::process::setrlimit(rustix::process::Resource::Memlock, limit)
                    .map_err(|err| std::io::Error::from_raw_os_error(err.raw_os_error()))
            });
        }
    }

    let output = cmd.output()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);

    // 1. Process must fail with non-zero exit status
    assert!(
        !output.status.success(),
        "flm run --mlock must exit non-zero when RLIMIT_MEMLOCK is lowered; stdout: {stdout}, stderr: {stderr}"
    );

    // 2. Stderr must name RLIMIT_MEMLOCK
    assert!(
        stderr.contains("RLIMIT_MEMLOCK"),
        "stderr must explicitly name 'RLIMIT_MEMLOCK', got: {stderr}"
    );

    // 3. Stderr must name the current limit (1024 bytes)
    assert!(
        stderr.contains("1024 bytes"),
        "stderr must name current limit '1024 bytes', got: {stderr}"
    );

    // 4. Stderr must name the requested bytes (weight file length)
    assert!(
        stderr.contains(&weights_len.to_string()),
        "stderr must name requested bytes '{weights_len}', got: {stderr}"
    );

    Ok(())
}

#[test]
fn test_mlock_sufficient_limit_succeeds() -> TestResult {
    let fixture = create_test_model_fixture()?;
    let model_path = fixture.path();

    let mut cmd = Command::new(flm_bin());
    cmd.arg("run")
        .arg(model_path)
        .arg("--prompt")
        .arg("Hello")
        .arg("--max-tokens")
        .arg("2")
        .arg("--mlock");

    let output = cmd.output()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);

    assert!(
        output.status.success(),
        "flm run --mlock must succeed when RLIMIT_MEMLOCK is sufficient; stdout: {stdout}, stderr: {stderr}"
    );

    Ok(())
}

#[cfg(unix)]
#[test]
fn test_mlock_config_file_trigger_lowered_limit() -> TestResult {
    let fixture = create_test_model_fixture()?;
    let model_path = fixture.path();
    let weights_file = model_path.join("model.safetensors");
    let weights_len = usize::try_from(std::fs::metadata(&weights_file)?.len())?;

    // Write [cpu] mlock = true to agent.toml in model dir
    let agent_toml = model_path.join("agent.toml");
    std::fs::write(&agent_toml, "[cpu]\nmlock = true\n")?;

    let mut cmd = Command::new(flm_bin());
    cmd.current_dir(model_path)
        .arg("run")
        .arg(model_path)
        .arg("--prompt")
        .arg("Hello")
        .arg("--max-tokens")
        .arg("2");

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: setrlimit is an async-signal-safe POSIX syscall safe to run between fork and exec.
        unsafe {
            cmd.pre_exec(|| {
                let limit = rustix::process::Rlimit {
                    current: Some(1024),
                    maximum: Some(1024),
                };
                rustix::process::setrlimit(rustix::process::Resource::Memlock, limit)
                    .map_err(|err| std::io::Error::from_raw_os_error(err.raw_os_error()))
            });
        }
    }

    let output = cmd.output()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);

    assert!(
        !output.status.success(),
        "flm run with [cpu] mlock = true must exit non-zero when limit is lowered; stdout: {stdout}, stderr: {stderr}"
    );
    assert!(
        stderr.contains("RLIMIT_MEMLOCK"),
        "stderr must explicitly name 'RLIMIT_MEMLOCK', got: {stderr}"
    );
    assert!(
        stderr.contains("1024 bytes"),
        "stderr must name current limit '1024 bytes', got: {stderr}"
    );
    assert!(
        stderr.contains(&weights_len.to_string()),
        "stderr must name requested bytes '{weights_len}', got: {stderr}"
    );

    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn test_mlock_reports_locked_in_smaps() -> TestResult {
    let fixture = create_test_model_fixture()?;
    let weights_file = fixture.path().join("model.safetensors");
    let source = flm_safetensors::source::MmapSource::open(&weights_file)
        .map_err(|e| format!("Failed opening MmapSource: {e}"))?;
    let slice = source.as_slice().ok_or("mmap slice missing")?;
    flm_safetensors::lock_slice(slice)?;

    let smaps = std::fs::read_to_string("/proc/self/smaps")?;
    let mut found_locked = false;
    for block in smaps.split("\n\n") {
        if block.contains("model.safetensors") {
            let has_lo_flag = block
                .lines()
                .any(|l| l.starts_with("VmFlags:") && l.split_whitespace().any(|f| f == "lo"));
            let has_locked_bytes = block
                .lines()
                .any(|l| l.starts_with("Locked:") && !l.contains("0 kB"));
            if has_lo_flag || has_locked_bytes {
                found_locked = true;
                break;
            }
        }
    }
    assert!(
        found_locked,
        "/proc/self/smaps must report model.safetensors weight region as locked"
    );
    Ok(())
}
