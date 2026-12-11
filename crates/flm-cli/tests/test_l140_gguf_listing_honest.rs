// verification-level: V5
//! Acceptance test suite for `L140.D.1`: "Stop listing what cannot run; check reachability mechanically."
//!
//! Asserts that:
//! 1. GGUF model checkpoints are listed with explicit `"import required"` status in `discover_installed_local_models`.
//! 2. Native safetensors checkpoints continue to be listed with `"ready"` status.
//! 3. Targeting a directory containing primary `.gguf` weights via `backend::load_engine_with_slots`
//!    or `backend::gguf::resolve_gguf_entry` resolves the primary `.gguf` checkpoint cleanly (`L190.A`)
//!    without the stale `"GGUF models are not supported yet"` rejection, while rejecting mmproj-only
//!    directories loudly.
//! 4. `python3 scripts/check_entrypoint_wiring.py` succeeds with transitive reachability for all §10.2 symbols.
#![cfg(test)]

use std::{path::Path, process::Command, sync::Arc};

use flm_cli::{
    backend::{
        BackendKind, compute_fit_plan_for_model, load_engine_with_context, load_engine_with_slots,
        validate_not_unsupported_gguf,
    },
    cmd::models_cmd::{discover_installed_local_models, discover_installed_local_models_in},
};
use flm_config::os_models::{GGUF_IMPORT_REQUIRED_STATUS, LocalModelStatus};

const GGUF_V3_MAGIC: &[u8] = b"GGUF\x03\x00\x00\x00";

fn create_mock_gguf_dir(parent: &Path, name: &str) -> std::path::PathBuf {
    let dir = parent.join(name);
    std::fs::create_dir_all(&dir).expect("create mock gguf dir");
    std::fs::write(
        dir.join("config.json"),
        br#"{"model_type": "llama", "hidden_size": 128}"#,
    )
    .expect("write mock config.json");
    let mut gguf_bytes = Vec::from(GGUF_V3_MAGIC);
    gguf_bytes.extend_from_slice(&[0u8; 1024]);
    std::fs::write(dir.join("model.gguf"), &gguf_bytes).expect("write mock model.gguf");
    dir
}

fn create_mock_safetensors_dir(parent: &Path, name: &str) -> std::path::PathBuf {
    let dir = parent.join(name);
    std::fs::create_dir_all(&dir).expect("create mock safetensors dir");
    std::fs::write(
        dir.join("config.json"),
        br#"{"model_type": "llama", "hidden_size": 128}"#,
    )
    .expect("write mock config.json");
    std::fs::write(dir.join("model.safetensors"), b"fake_safetensors_bytes")
        .expect("write mock model.safetensors");
    dir
}

#[test]
fn test_discover_installed_local_models_marks_gguf_as_import_required() {
    let temp_root = tempfile::tempdir().expect("create tempdir");
    let models_dir = temp_root.path().join("models");
    std::fs::create_dir_all(&models_dir).expect("create models dir");

    let _gguf_dir = create_mock_gguf_dir(&models_dir, "llama-3-8b-gguf");
    let _st_dir = create_mock_safetensors_dir(&models_dir, "llama-3-8b-safetensors");

    // Also place a standalone .gguf file directly in models_dir
    let standalone_gguf = models_dir.join("standalone-q4.gguf");
    std::fs::write(&standalone_gguf, GGUF_V3_MAGIC).expect("write standalone gguf");

    // Test direct discovery in models_dir
    let discovered = discover_installed_local_models_in(&models_dir);
    assert!(!discovered.is_empty(), "must discover models in directory");

    let gguf_entry = discovered
        .iter()
        .find(|m| m.name == "llama-3-8b-gguf")
        .expect("llama-3-8b-gguf must be discovered");
    assert_eq!(gguf_entry.status, GGUF_IMPORT_REQUIRED_STATUS);
    assert_eq!(gguf_entry.status, "import required");
    assert!(gguf_entry.is_import_required());
    assert!(!gguf_entry.is_runnable());

    let st_entry = discovered
        .iter()
        .find(|m| m.name == "llama-3-8b-safetensors")
        .expect("llama-3-8b-safetensors must be discovered");
    assert_eq!(st_entry.status, LocalModelStatus::Ready.as_str());
    assert_eq!(st_entry.status, "ready");
    assert!(!st_entry.is_import_required());
    assert!(st_entry.is_runnable());

    let standalone_entry = discovered
        .iter()
        .find(|m| m.name == "standalone-q4")
        .expect("standalone-q4 must be discovered");
    assert_eq!(standalone_entry.status, "import required");
    assert!(standalone_entry.is_import_required());

    // Test via FLM_MODELS_DIR environment variable and parameterless discover_installed_local_models()
    // SAFETY: Setting environment variable in single-threaded test context.
    unsafe {
        std::env::set_var("FLM_MODELS_DIR", &models_dir);
    }
    let env_discovered = discover_installed_local_models();
    let env_gguf = env_discovered
        .iter()
        .find(|m| m.name == "llama-3-8b-gguf")
        .expect("discovered via FLM_MODELS_DIR");
    assert_eq!(env_gguf.status, "import required");
    assert!(env_gguf.is_import_required());
}

#[test]
fn test_backend_resolves_gguf_directory_and_rejects_mmproj_only() {
    let temp_root = tempfile::tempdir().expect("create tempdir");
    let gguf_dir = create_mock_gguf_dir(temp_root.path(), "my-gguf-model");
    let gguf_file = gguf_dir.join("model.gguf");

    // 1. GGUF directory resolves cleanly to primary .gguf entry and passes validation (L190.A)
    assert!(flm_cli::backend::gguf::is_gguf_file(&gguf_dir));
    assert_eq!(
        flm_cli::backend::gguf::resolve_gguf_entry(&gguf_dir),
        Some(gguf_file.clone())
    );
    assert!(validate_not_unsupported_gguf(&gguf_dir, &gguf_dir).is_ok());
    assert!(validate_not_unsupported_gguf(&gguf_file, &gguf_file).is_ok());

    // 2. Calling load_engine_with_slots on a GGUF directory dispatches into the GGUF loader
    //    (failing on the mock zero-padded stub rather than the stale unsupported rejection).
    let load_err =
        load_engine_with_slots(&gguf_dir, Some("llama"), BackendKind::Cpu, true, None).unwrap_err();
    let load_msg = load_err.to_string();
    assert!(
        !load_msg.contains("GGUF models are not supported yet"),
        "GGUF directory must dispatch into GGUF loader instead of stale rejection, got: {load_msg}"
    );

    // 3. compute_fit_plan_for_model does not reject valid GGUF directories with the stale error
    let fit_res = compute_fit_plan_for_model(
        &gguf_dir,
        Some("llama"),
        BackendKind::Cpu,
        None,
        None,
        None,
        None,
    );
    if let Err(fit_err) = fit_res {
        let fit_msg = fit_err.to_string();
        assert!(
            !fit_msg.contains("GGUF models are not supported yet"),
            "fit plan must not emit stale GGUF rejection, got: {fit_msg}"
        );
    }

    // 4. Directory with ONLY mmproj-*.gguf fails validation with actionable error
    let mmproj_only = temp_root.path().join("mmproj-only");
    std::fs::create_dir_all(&mmproj_only).expect("create mmproj-only dir");
    std::fs::write(mmproj_only.join("mmproj-model-f16.gguf"), GGUF_V3_MAGIC)
        .expect("write mmproj stub");
    assert!(!flm_cli::backend::gguf::is_gguf_file(&mmproj_only));
    let mmproj_err = validate_not_unsupported_gguf(&mmproj_only, &mmproj_only).unwrap_err();
    assert!(
        mmproj_err.to_string().contains("mmproj"),
        "expected mmproj diagnostic, got: {mmproj_err}"
    );
}

#[test]
fn test_check_entrypoint_wiring_script_succeeds() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let script_path = repo_root.join("scripts").join("check_entrypoint_wiring.py");

    let output = Command::new("python3")
        .arg(&script_path)
        .current_dir(repo_root)
        .output()
        .expect("failed to execute python3 scripts/check_entrypoint_wiring.py");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    println!("STDOUT:\n{stdout}");
    if !stderr.is_empty() {
        eprintln!("STDERR:\n{stderr}");
    }

    assert!(
        output.status.success(),
        "scripts/check_entrypoint_wiring.py failed with status: {:?}",
        output.status
    );
    assert!(
        stdout.contains("All core subsystems and §10.2 symbols are transitively reachable"),
        "expected success confirmation in output"
    );
}

const GGUF_AUTO_PICK_CHILD_ENV: &str = "FLM_L190A_GGUF_AUTO_PICK_CHILD";

#[test]
fn test_default_dot_and_auto_route_to_gguf_loader_when_models_dir_has_only_gguf() {
    if std::env::var_os(GGUF_AUTO_PICK_CHILD_ENV).is_some() {
        let temp_root = tempfile::tempdir().expect("create child tempdir");
        let empty_workdir = temp_root.path().join("workdir");
        let models_dir = temp_root.path().join("models");
        let gguf_dir = models_dir.join("my-gguf");
        std::fs::create_dir_all(&empty_workdir).expect("create empty workdir");
        std::fs::create_dir_all(&gguf_dir).expect("create my-gguf dir");
        // Write ONLY model.gguf (NO config.json!) to mirror real GGUF-only directories
        let mut gguf_bytes = Vec::from(GGUF_V3_MAGIC);
        gguf_bytes.extend_from_slice(&[0u8; 512]);
        std::fs::write(gguf_dir.join("model.gguf"), &gguf_bytes).expect("write model.gguf");

        std::env::set_current_dir(&empty_workdir).expect("chdir empty workdir");
        // SAFETY: Isolated child process running a single test with no concurrent env readers.
        unsafe {
            std::env::set_var("FLM_MODELS_DIR", &models_dir);
        }

        for target in [Path::new("."), Path::new("auto")] {
            let err = load_engine_with_slots(target, Some("llama"), BackendKind::Cpu, true, None)
                .unwrap_err();
            let msg = err.to_string();
            assert!(
                !msg.contains("No local model found"),
                "target '{}' must auto-pick my-gguf instead of reporting missing local model; got: {msg}",
                target.display()
            );
            assert!(
                !msg.contains("config.json"),
                "target '{}' must route to GGUF loader instead of requiring config.json; got: {msg}",
                target.display()
            );
            assert!(
                msg.contains("GGUF") || msg.contains("model.gguf"),
                "target '{}' must reach GGUF loader diagnostics, got: {msg}",
                target.display()
            );
        }

        let ctx_err = load_engine_with_context(
            Path::new("."),
            Some("llama"),
            Arc::new(flm_ops::CpuDevice::new()),
        )
        .unwrap_err();
        let ctx_msg = ctx_err.to_string();
        assert!(
            !ctx_msg.contains("No local model found") && !ctx_msg.contains("config.json"),
            "load_engine_with_context('.') must route to GGUF loader, got: {ctx_msg}"
        );
        assert!(
            ctx_msg.contains("GGUF") || ctx_msg.contains("model.gguf"),
            "load_engine_with_context('.') must reach GGUF loader diagnostics, got: {ctx_msg}"
        );
        return;
    }

    let exe = std::env::current_exe().expect("current test exe");
    let output = Command::new(exe)
        .arg("--exact")
        .arg("test_default_dot_and_auto_route_to_gguf_loader_when_models_dir_has_only_gguf")
        .arg("--nocapture")
        .env(GGUF_AUTO_PICK_CHILD_ENV, "1")
        .output()
        .expect("spawn child test");
    assert!(
        output.status.success(),
        "child test failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
