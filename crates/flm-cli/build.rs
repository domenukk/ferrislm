#![forbid(unsafe_code)]
//! Build script for `flm-cli`: captures compile-time git commit SHA for provenance.

use std::path::{Path, PathBuf};

const ENV_VERGEN_GIT_SHA: &str = "VERGEN_GIT_SHA";
const ENV_CARGO_MANIFEST_DIR: &str = "CARGO_MANIFEST_DIR";
const CARGO_VCS_INFO_FILENAME: &str = ".cargo_vcs_info.json";
const GIT_DIR_ENTRY: &str = ".git";
const GIT_HEAD_FILE: &str = "HEAD";
const GIT_PACKED_REFS_FILE: &str = "packed-refs";
const GIT_DIR_FILE_PREFIX: &str = "gitdir:";
const GIT_REF_PREFIX: &str = "ref:";
const CURRENT_DIR_REL: &str = ".";
const PARENT_REL_ONE: &str = "..";
const PARENT_REL_TWO: &str = "../..";
const VCS_SHA1_KEY_MARKER: &str = "\"sha1\"";
const COLON_CHAR: char = ':';
const DOUBLE_QUOTE_CHAR: char = '"';
const GIT_EXECUTABLE: &str = "git";
const GIT_ARG_REV_PARSE: &str = "rev-parse";
const GIT_ARG_HEAD: &str = "HEAD";
const FALLBACK_DEV_BUILD: &str = "dev-build";
const FALLBACK_RELEASE_TARBALL: &str = "release-tarball";

/// Extract the hexadecimal `"sha1"` field from a Cargo `.cargo_vcs_info.json` payload.
#[must_use]
fn extract_vcs_info_sha1(contents: &str) -> Option<String> {
    let (_, after_key) = contents.split_once(VCS_SHA1_KEY_MARKER)?;
    let (_, after_colon) = after_key.split_once(COLON_CHAR)?;
    let after_open_quote = after_colon.trim_start().strip_prefix(DOUBLE_QUOTE_CHAR)?;
    let (sha, _) = after_open_quote.split_once(DOUBLE_QUOTE_CHAR)?;
    if !sha.is_empty() && sha.as_bytes().iter().all(u8::is_ascii_hexdigit) {
        Some(sha.to_owned())
    } else {
        None
    }
}

/// Resolves the `.git` directory for `manifest_dir` (handling linked worktrees whose `.git` is a
/// file containing `gitdir: <path>`), and returns `None` when outside a git checkout.
#[must_use]
fn find_git_dir(manifest_dir: &Path) -> Option<PathBuf> {
    for rel in [CURRENT_DIR_REL, PARENT_REL_ONE, PARENT_REL_TWO] {
        let base = manifest_dir.join(rel);
        let candidate = base.join(GIT_DIR_ENTRY);
        if candidate.is_dir() {
            return Some(candidate);
        }
        if candidate.is_file() {
            match std::fs::read_to_string(&candidate) {
                Ok(contents) => {
                    if let Some(raw_dir) = contents.trim().strip_prefix(GIT_DIR_FILE_PREFIX) {
                        let target = PathBuf::from(raw_dir.trim());
                        let resolved = if target.is_absolute() {
                            target
                        } else {
                            base.join(target)
                        };
                        if resolved.is_dir() {
                            return Some(resolved);
                        }
                    }
                }
                Err(io_err) => {
                    println!(
                        "cargo:warning=Failed to read gitdir file {}: {io_err}",
                        candidate.display()
                    );
                }
            }
        }
    }
    None
}

/// Emits `cargo:rerun-if-changed` directives for `HEAD` and the active branch ref so that
/// `VERGEN_GIT_SHA` refreshes automatically after every commit or branch switch.
fn emit_git_rerun_directives(git_dir: &Path) {
    let head_path = git_dir.join(GIT_HEAD_FILE);
    if head_path.is_file() {
        println!("cargo:rerun-if-changed={}", head_path.display());
        match std::fs::read_to_string(&head_path) {
            Ok(head_contents) => {
                if let Some(raw_ref) = head_contents.trim().strip_prefix(GIT_REF_PREFIX) {
                    let ref_path = git_dir.join(raw_ref.trim());
                    if ref_path.is_file() {
                        println!("cargo:rerun-if-changed={}", ref_path.display());
                    } else {
                        let packed_refs = git_dir.join(GIT_PACKED_REFS_FILE);
                        if packed_refs.is_file() {
                            println!("cargo:rerun-if-changed={}", packed_refs.display());
                        }
                    }
                }
            }
            Err(io_err) => {
                println!(
                    "cargo:warning=Failed to read {}: {io_err}",
                    head_path.display()
                );
            }
        }
    }
}

#[must_use]
fn resolve_git_sha_from_workspace(manifest_dir: &Path, env_err: &std::env::VarError) -> String {
    let vcs_info_path = manifest_dir.join(CARGO_VCS_INFO_FILENAME);
    if vcs_info_path.is_file() {
        println!("cargo:rerun-if-changed={}", vcs_info_path.display());
        return match std::fs::read_to_string(&vcs_info_path) {
            Ok(contents) => match extract_vcs_info_sha1(&contents) {
                Some(sha) => sha,
                None => FALLBACK_RELEASE_TARBALL.to_owned(),
            },
            Err(io_err) => {
                println!(
                    "cargo:warning=Failed to read {}: {io_err}",
                    vcs_info_path.display()
                );
                FALLBACK_RELEASE_TARBALL.to_owned()
            }
        };
    }

    let Some(git_dir) = find_git_dir(manifest_dir) else {
        return FALLBACK_RELEASE_TARBALL.to_owned();
    };
    emit_git_rerun_directives(&git_dir);

    match std::process::Command::new(GIT_EXECUTABLE)
        .args([GIT_ARG_REV_PARSE, GIT_ARG_HEAD])
        .current_dir(manifest_dir)
        .output()
    {
        Ok(output) if output.status.success() => match String::from_utf8(output.stdout) {
            Ok(stdout) => {
                let trimmed = stdout.trim();
                if trimmed.is_empty() {
                    FALLBACK_DEV_BUILD.to_owned()
                } else {
                    trimmed.to_owned()
                }
            }
            Err(utf8_err) => {
                println!("cargo:warning=Failed to parse git output as utf8: {utf8_err}");
                FALLBACK_DEV_BUILD.to_owned()
            }
        },
        Ok(output) => {
            println!(
                "cargo:warning=git rev-parse HEAD exited with non-zero status: {}",
                output.status
            );
            FALLBACK_DEV_BUILD.to_owned()
        }
        Err(cmd_err) => {
            println!(
                "cargo:warning=Failed to execute git command ({cmd_err}), fallback from {env_err}"
            );
            FALLBACK_DEV_BUILD.to_owned()
        }
    }
}

fn main() {
    let manifest_dir = match std::env::var(ENV_CARGO_MANIFEST_DIR) {
        Ok(dir) => PathBuf::from(dir),
        Err(dir_err) => {
            println!("cargo:warning=Missing {ENV_CARGO_MANIFEST_DIR}: {dir_err}");
            PathBuf::from(CURRENT_DIR_REL)
        }
    };

    let git_sha = match std::env::var(ENV_VERGEN_GIT_SHA) {
        Ok(sha) if !sha.trim().is_empty() => sha.trim().to_owned(),
        Ok(_) => FALLBACK_DEV_BUILD.to_owned(),
        Err(env_err) => resolve_git_sha_from_workspace(&manifest_dir, &env_err),
    };

    println!("cargo:rustc-env={ENV_VERGEN_GIT_SHA}={git_sha}");
    println!("cargo:rerun-if-env-changed={ENV_VERGEN_GIT_SHA}");
}
