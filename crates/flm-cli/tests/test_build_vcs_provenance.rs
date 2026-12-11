// verification-level: V5
//! End-to-end integration tests for `crates/flm-cli/build.rs` VCS provenance resolution.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{
    path::{Path, PathBuf},
    process::Command,
};

use tempfile::TempDir;

const ENV_CARGO: &str = "CARGO";
const DEFAULT_CARGO_BIN: &str = "cargo";
const CARGO_SUBCMD_BUILD: &str = "build";
const CARGO_ARG_MANIFEST_PATH: &str = "--manifest-path";
const CARGO_ARG_TARGET_DIR: &str = "--target-dir";
const CARGO_ARG_OFFLINE: &str = "--offline";
const CARGO_ARG_QUIET: &str = "--quiet";
const CARGO_MANIFEST_FILENAME: &str = "Cargo.toml";
const CARGO_TARGET_SUBDIR: &str = "target";
const CARGO_DEBUG_SUBDIR: &str = "debug";
const BUILD_RS_FILENAME: &str = "build.rs";
const COMPILED_BUILD_BIN_STEM: &str = "flm_cli_build_script_bin";

const ENV_CARGO_MANIFEST_DIR: &str = "CARGO_MANIFEST_DIR";
const ENV_VERGEN_GIT_SHA: &str = "VERGEN_GIT_SHA";
const NESTED_MANIFEST_REL_PATH: &str = "isolated_ws/crates/flm-cli";
const CARGO_VCS_INFO_FILENAME: &str = ".cargo_vcs_info.json";
const GIT_DIR_ENTRY: &str = ".git";
const CURRENT_DIR_REL: &str = ".";
const PARENT_REL_ONE: &str = "..";
const PARENT_REL_TWO: &str = "../..";

const VALID_VCS_SHA: &str = "0123456789abcdef0123456789abcdef01234567";
const VALID_VCS_INFO_JSON: &str = r#"{"git":{"sha1":"0123456789abcdef0123456789abcdef01234567"}}"#;
const EXPLICIT_ENV_SHA: &str = "deadbeef1234";
const MALFORMED_NON_HEX_VCS_JSON: &str = r#"{"git":{"sha1":"not-a-valid-hex-sha!"}}"#;
const MALFORMED_UNQUOTED_VCS_JSON: &str = r#"{"git":{"sha1":12345},"other":"0123456789abcdef"}"#;

const CARGO_WARNING_PREFIX: &str = "cargo:warning=";
const EXPECTED_RUSTC_ENV_PREFIX: &str = "cargo:rustc-env=VERGEN_GIT_SHA=";
const EXPECTED_RERUN_ENV_LINE: &str = "cargo:rerun-if-env-changed=VERGEN_GIT_SHA";
const EXPECTED_RELEASE_TARBALL_LINE: &str = "cargo:rustc-env=VERGEN_GIT_SHA=release-tarball";
const EXPECTED_DEV_BUILD_LINE: &str = "cargo:rustc-env=VERGEN_GIT_SHA=dev-build";
const WHITESPACE_ONLY_SHA: &str = "   ";

struct CompiledBuildScript {
    scratch_dir: TempDir,
    binary_path: PathBuf,
}

impl CompiledBuildScript {
    fn compile() -> Result<Self, Box<dyn std::error::Error>> {
        let cargo_bin = match std::env::var(ENV_CARGO) {
            Ok(val) if !val.trim().is_empty() => val,
            Ok(empty_val) => {
                assert_eq!(empty_val.trim(), "");
                DEFAULT_CARGO_BIN.to_owned()
            }
            Err(std::env::VarError::NotPresent) => DEFAULT_CARGO_BIN.to_owned(),
            Err(err) => return Err(Box::new(err)),
        };

        let scratch_dir = tempfile::tempdir()?;
        let build_rs_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(BUILD_RS_FILENAME);
        let escaped_build_rs = build_rs_path
            .to_string_lossy()
            .replace('\\', "/")
            .replace('"', "\\\"");
        let manifest_path = scratch_dir.path().join(CARGO_MANIFEST_FILENAME);
        let manifest_body = format!(
            "[package]\nname = \"{COMPILED_BUILD_BIN_STEM}\"\nversion = \"0.0.0\"\nedition = \"2024\"\n\n[workspace]\n\n[[bin]]\nname = \"{COMPILED_BUILD_BIN_STEM}\"\npath = \"{escaped_build_rs}\"\n"
        );
        std::fs::write(&manifest_path, manifest_body)?;

        let target_dir = scratch_dir.path().join(CARGO_TARGET_SUBDIR);
        let output = Command::new(&cargo_bin)
            .args([
                CARGO_SUBCMD_BUILD,
                CARGO_ARG_OFFLINE,
                CARGO_ARG_QUIET,
                CARGO_ARG_MANIFEST_PATH,
            ])
            .arg(&manifest_path)
            .arg(CARGO_ARG_TARGET_DIR)
            .arg(&target_dir)
            .output()?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "compiling {} with {cargo_bin} failed ({}): {stderr}",
                build_rs_path.display(),
                output.status
            )
            .into());
        }

        let mut binary_path = target_dir
            .join(CARGO_DEBUG_SUBDIR)
            .join(COMPILED_BUILD_BIN_STEM);
        if !std::env::consts::EXE_EXTENSION.is_empty() {
            let set_ok = binary_path.set_extension(std::env::consts::EXE_EXTENSION);
            assert!(set_ok);
        }

        Ok(Self {
            scratch_dir,
            binary_path,
        })
    }

    #[must_use]
    fn scratch_path(&self) -> &Path {
        self.scratch_dir.path()
    }

    fn run_in_manifest_dir(
        &self,
        manifest_dir: &Path,
        vergen_override: Option<&str>,
    ) -> Result<String, Box<dyn std::error::Error>> {
        let mut cmd = Command::new(&self.binary_path);
        cmd.current_dir(manifest_dir)
            .env(ENV_CARGO_MANIFEST_DIR, manifest_dir);
        match vergen_override {
            Some(sha) => {
                cmd.env(ENV_VERGEN_GIT_SHA, sha);
            }
            None => {
                cmd.env_remove(ENV_VERGEN_GIT_SHA);
            }
        }
        let output = cmd.output()?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "executing compiled build.rs failed ({}): {stderr}",
                output.status
            )
            .into());
        }
        Ok(String::from_utf8(output.stdout)?)
    }
}

fn create_isolated_manifest_dir() -> Result<(TempDir, PathBuf), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let manifest_dir = root.path().join(NESTED_MANIFEST_REL_PATH);
    std::fs::create_dir_all(&manifest_dir)?;
    for rel in [CURRENT_DIR_REL, PARENT_REL_ONE, PARENT_REL_TWO] {
        assert!(
            !manifest_dir.join(rel).join(GIT_DIR_ENTRY).exists(),
            "isolated manifest ancestor {rel} must not contain .git"
        );
    }
    Ok((root, manifest_dir))
}

#[test]
fn test_build_rs_vcs_provenance_all_modes() -> Result<(), Box<dyn std::error::Error>> {
    let compiled = CompiledBuildScript::compile()?;
    assert!(compiled.scratch_path().is_dir());

    // Case 1: Valid `.cargo_vcs_info.json`, `VERGEN_GIT_SHA` unset, no `.git` in `.`/`..`/`../..`.
    let (case1_guard, case1_manifest) = create_isolated_manifest_dir()?;
    assert!(case1_guard.path().is_dir());
    std::fs::write(
        case1_manifest.join(CARGO_VCS_INFO_FILENAME),
        VALID_VCS_INFO_JSON,
    )?;
    let stdout_valid = compiled.run_in_manifest_dir(&case1_manifest, None)?;
    let expected_valid_line = format!("{EXPECTED_RUSTC_ENV_PREFIX}{VALID_VCS_SHA}");
    assert!(
        stdout_valid.lines().any(|line| line == expected_valid_line),
        "expected `{expected_valid_line}` in stdout, got:\n{stdout_valid}"
    );
    assert!(
        stdout_valid
            .lines()
            .any(|line| line == EXPECTED_RERUN_ENV_LINE),
        "expected `{EXPECTED_RERUN_ENV_LINE}` in stdout, got:\n{stdout_valid}"
    );
    assert!(
        stdout_valid
            .lines()
            .all(|line| !line.starts_with(CARGO_WARNING_PREFIX)),
        "expected zero cargo:warning= lines for valid .cargo_vcs_info.json, got:\n{stdout_valid}"
    );

    // Case 2: Explicit `VERGEN_GIT_SHA=deadbeef1234` env override takes precedence over `.cargo_vcs_info.json`.
    let stdout_override = compiled.run_in_manifest_dir(&case1_manifest, Some(EXPLICIT_ENV_SHA))?;
    let expected_override_line = format!("{EXPECTED_RUSTC_ENV_PREFIX}{EXPLICIT_ENV_SHA}");
    assert!(
        stdout_override
            .lines()
            .any(|line| line == expected_override_line),
        "expected `{expected_override_line}` in stdout, got:\n{stdout_override}"
    );
    assert!(
        stdout_override
            .lines()
            .all(|line| !line.starts_with(CARGO_WARNING_PREFIX)),
        "expected zero cargo:warning= lines for explicit VERGEN_GIT_SHA override, got:\n{stdout_override}"
    );

    // Case 3: Malformed / non-hex `.cargo_vcs_info.json` + no `.git` falls back to `release-tarball` with zero warnings.
    for malformed_payload in [MALFORMED_NON_HEX_VCS_JSON, MALFORMED_UNQUOTED_VCS_JSON] {
        let (case3_guard, case3_manifest) = create_isolated_manifest_dir()?;
        assert!(case3_guard.path().is_dir());
        std::fs::write(
            case3_manifest.join(CARGO_VCS_INFO_FILENAME),
            malformed_payload,
        )?;
        let stdout_malformed = compiled.run_in_manifest_dir(&case3_manifest, None)?;
        assert!(
            stdout_malformed
                .lines()
                .any(|line| line == EXPECTED_RELEASE_TARBALL_LINE),
            "expected `{EXPECTED_RELEASE_TARBALL_LINE}` for payload `{malformed_payload}`, got:\n{stdout_malformed}"
        );
        assert!(
            stdout_malformed
                .lines()
                .all(|line| !line.starts_with(CARGO_WARNING_PREFIX)),
            "expected zero cargo:warning= lines for malformed .cargo_vcs_info.json, got:\n{stdout_malformed}"
        );
    }

    // Case 4: Neither `.cargo_vcs_info.json` nor `.git` in `.`/`..`/`../..` emits `release-tarball` with zero warnings.
    let (case4_guard, case4_manifest) = create_isolated_manifest_dir()?;
    assert!(case4_guard.path().is_dir());
    let stdout_tarball = compiled.run_in_manifest_dir(&case4_manifest, None)?;
    assert!(
        stdout_tarball
            .lines()
            .any(|line| line == EXPECTED_RELEASE_TARBALL_LINE),
        "expected `{EXPECTED_RELEASE_TARBALL_LINE}` in stdout, got:\n{stdout_tarball}"
    );
    assert!(
        stdout_tarball
            .lines()
            .all(|line| !line.starts_with(CARGO_WARNING_PREFIX)),
        "expected zero cargo:warning= lines for gitless tarball directory, got:\n{stdout_tarball}"
    );

    Ok(())
}

#[test]
fn test_build_rs_whitespace_vergen_override_falls_back_to_dev_build()
-> Result<(), Box<dyn std::error::Error>> {
    let compiled = CompiledBuildScript::compile()?;
    let (guard, manifest_dir) = create_isolated_manifest_dir()?;
    assert!(guard.path().is_dir());
    let stdout = compiled.run_in_manifest_dir(&manifest_dir, Some(WHITESPACE_ONLY_SHA))?;
    assert!(
        stdout.lines().any(|line| line == EXPECTED_DEV_BUILD_LINE),
        "expected `{EXPECTED_DEV_BUILD_LINE}` for whitespace VERGEN_GIT_SHA, got:\n{stdout}"
    );
    assert!(
        stdout
            .lines()
            .all(|line| !line.starts_with(CARGO_WARNING_PREFIX)),
        "expected zero cargo:warning= lines, got:\n{stdout}"
    );
    Ok(())
}
