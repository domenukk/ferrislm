// verification-level: V5
//! `flm serve --api-key-file` acceptance (`L84.A.10`).
//!
//! Proves that a bearer key read from a file lands in
//! [`flm_serve::ServeConfig::named_api_keys`] exactly like an inline `--api-key`, that the
//! flag is advertised by `flm serve --help`, and that malformed inputs (empty file, missing
//! file, both sources at once, comment-only specs) fail with a typed configuration error
//! instead of silently disabling authentication.
#![cfg(test)]

use std::{
    error::Error,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
};

use flm_cli::cmd::serve::{
    apply_api_key_override, read_api_key_file, resolve_cli_api_key_override,
};
use flm_serve::ServeConfig;
use tempfile::TempDir;

/// Key name used by the named quota spec written to the key file.
const FILE_KEY_NAME: &str = "ops";
/// Secret used by the named quota spec written to the key file.
const FILE_KEY_SECRET: &str = "s3cr3t-from-file";
/// Requests-per-minute quota attached to the spec written to the key file.
const FILE_KEY_RPM: u32 = 60;
/// Legacy bare secret (no `name:` prefix) used to check default naming.
const BARE_SECRET: &str = "bare-secret-token";
/// Inline `--api-key` value used in the conflict test.
const INLINE_KEY_SPEC: &str = "inline:inline-secret";
/// File name of the key file inside the temporary directory.
const KEY_FILE_NAME: &str = "flm-api-key.txt";
/// Long flag that must appear in `flm serve --help`.
const FLAG_API_KEY_FILE: &str = "--api-key-file";
/// Long flag that conflicts with [`FLAG_API_KEY_FILE`].
const FLAG_API_KEY: &str = "--api-key";
/// Fragment of clap's conflict diagnostic.
const CLAP_CONFLICT_FRAGMENT: &str = "cannot be used with";

/// Writes `contents` to a fresh key file inside a new temporary directory.
fn write_key_file(contents: &str) -> Result<(TempDir, PathBuf), Box<dyn Error>> {
    let dir = tempfile::Builder::new()
        .prefix("flm_api_key_file")
        .tempdir()?;
    let path = dir.path().join(KEY_FILE_NAME);
    let mut file = std::fs::File::create(&path)?;
    file.write_all(contents.as_bytes())?;
    file.flush()?;
    Ok((dir, path))
}

/// Resolves the override from `path` only (no inline key) and applies it to a default config.
fn config_from_key_file(path: &Path) -> Result<ServeConfig, Box<dyn Error>> {
    let raw = resolve_cli_api_key_override(None, Some(path))?
        .ok_or("--api-key-file must yield an override")?;
    let mut config = ServeConfig::default();
    apply_api_key_override(&mut config, &raw)?;
    Ok(config)
}

#[test]
fn test_api_key_file_named_spec_lands_in_named_api_keys() -> Result<(), Box<dyn Error>> {
    let spec = format!("{FILE_KEY_NAME}:{FILE_KEY_SECRET}:rpm={FILE_KEY_RPM}\n");
    let (_dir, path) = write_key_file(&spec)?;

    let config = config_from_key_file(&path)?;

    assert_eq!(
        config.named_api_keys.len(),
        1,
        "exactly one key expected from the file"
    );
    let key = config
        .named_api_keys
        .first()
        .ok_or("named_api_keys must not be empty")?;
    assert_eq!(key.name, FILE_KEY_NAME);
    assert_eq!(key.secret, FILE_KEY_SECRET);
    assert_eq!(key.quota.rpm, Some(FILE_KEY_RPM));
    assert!(
        config.has_api_key_auth(),
        "a key from --api-key-file must count as configured authentication"
    );
    assert!(
        config.key_ring()?.authenticate(FILE_KEY_SECRET).is_some(),
        "the secret read from the file must authenticate against the key ring"
    );
    assert!(
        config.api_key.is_none(),
        "legacy api_key must stay untouched"
    );
    Ok(())
}

#[test]
fn test_api_key_file_bare_secret_is_trimmed_and_named_by_default() -> Result<(), Box<dyn Error>> {
    let (_dir, path) = write_key_file(&format!("  {BARE_SECRET}\n\n"))?;

    assert_eq!(read_api_key_file(&path)?, BARE_SECRET);
    let config = config_from_key_file(&path)?;
    let key = config
        .named_api_keys
        .first()
        .ok_or("named_api_keys must not be empty")?;
    assert_eq!(key.secret, BARE_SECRET);
    assert!(!key.name.is_empty(), "bare secrets receive a default name");
    Ok(())
}

#[test]
fn test_api_key_file_accepts_multiple_specs_and_comments() -> Result<(), Box<dyn Error>> {
    let contents = "# keys for the ops team\nalice:alice-secret\nbob:bob-secret:rpm=10\n";
    let (_dir, path) = write_key_file(contents)?;

    let config = config_from_key_file(&path)?;
    let names: Vec<&str> = config
        .named_api_keys
        .iter()
        .map(|k| k.name.as_str())
        .collect();
    assert_eq!(names, vec!["alice", "bob"]);
    Ok(())
}

#[test]
fn test_api_key_file_appends_to_existing_named_keys() -> Result<(), Box<dyn Error>> {
    let (_dir, path) = write_key_file(&format!("{FILE_KEY_NAME}:{FILE_KEY_SECRET}\n"))?;
    let mut config = ServeConfig::default();
    apply_api_key_override(&mut config, INLINE_KEY_SPEC)?;

    let raw = read_api_key_file(&path)?;
    apply_api_key_override(&mut config, &raw)?;

    let names: Vec<&str> = config
        .named_api_keys
        .iter()
        .map(|k| k.name.as_str())
        .collect();
    assert_eq!(names, vec!["inline", FILE_KEY_NAME]);
    Ok(())
}

#[test]
fn test_api_key_file_empty_is_rejected() -> Result<(), Box<dyn Error>> {
    let (_dir, path) = write_key_file("   \n\t\n")?;

    let err = resolve_cli_api_key_override(None, Some(&path))
        .err()
        .ok_or("empty key file must be rejected")?;
    let text = err.to_string();
    assert!(text.contains("empty"), "unexpected error text: {text}");
    assert!(
        text.contains(KEY_FILE_NAME),
        "error must name the offending file: {text}"
    );
    Ok(())
}

#[test]
fn test_api_key_file_missing_is_rejected() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::Builder::new()
        .prefix("flm_api_key_file_missing")
        .tempdir()?;
    let path = dir.path().join(KEY_FILE_NAME);

    let err = read_api_key_file(&path)
        .err()
        .ok_or("missing key file must be rejected")?;
    assert!(
        matches!(err, flm_common::Error::Config(_)),
        "expected a typed Config error, got {err:?}"
    );
    Ok(())
}

#[test]
fn test_inline_key_and_key_file_together_are_rejected() -> Result<(), Box<dyn Error>> {
    let (_dir, path) = write_key_file(&format!("{FILE_KEY_NAME}:{FILE_KEY_SECRET}\n"))?;

    let err = resolve_cli_api_key_override(Some(INLINE_KEY_SPEC), Some(&path))
        .err()
        .ok_or("--api-key together with --api-key-file must be rejected")?;
    assert!(
        err.to_string().contains("mutually exclusive"),
        "unexpected error text: {err}"
    );
    Ok(())
}

#[test]
fn test_inline_key_without_file_passes_through() -> Result<(), Box<dyn Error>> {
    assert_eq!(
        resolve_cli_api_key_override(Some(INLINE_KEY_SPEC), None)?.as_deref(),
        Some(INLINE_KEY_SPEC)
    );
    assert_eq!(resolve_cli_api_key_override(None, None)?, None);
    Ok(())
}

#[test]
fn test_comment_only_override_is_rejected() -> Result<(), Box<dyn Error>> {
    let mut config = ServeConfig::default();
    let err = apply_api_key_override(&mut config, "# nothing here\n")
        .err()
        .ok_or("comment-only override must be rejected")?;
    assert!(
        err.to_string().contains("no key specification"),
        "unexpected error text: {err}"
    );
    assert_eq!(config.named_api_keys.len(), 0);
    Ok(())
}

#[test]
fn test_serve_help_advertises_api_key_file_flag() -> Result<(), Box<dyn Error>> {
    let output = Command::new(env!("CARGO_BIN_EXE_flm"))
        .args(["serve", "--help"])
        .output()?;
    let stdout = String::from_utf8(output.stdout)?;
    assert!(
        output.status.success(),
        "`flm serve --help` must exit 0, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        stdout.contains(FLAG_API_KEY_FILE),
        "`flm serve --help` must list {FLAG_API_KEY_FILE}, got:\n{stdout}"
    );
    assert!(
        stdout.contains(FLAG_API_KEY),
        "`flm serve --help` must still list {FLAG_API_KEY}, got:\n{stdout}"
    );
    Ok(())
}

#[test]
fn test_serve_rejects_api_key_and_api_key_file_together() -> Result<(), Box<dyn Error>> {
    let (_dir, path) = write_key_file(&format!("{FILE_KEY_NAME}:{FILE_KEY_SECRET}\n"))?;
    let output = Command::new(env!("CARGO_BIN_EXE_flm"))
        .arg("serve")
        .arg(FLAG_API_KEY)
        .arg(INLINE_KEY_SPEC)
        .arg(FLAG_API_KEY_FILE)
        .arg(&path)
        .arg("/nonexistent-model-dir")
        .output()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "passing both flags must fail before any model loading"
    );
    assert!(
        stderr.contains(CLAP_CONFLICT_FRAGMENT),
        "clap must report the flag conflict, got:\n{stderr}"
    );
    Ok(())
}
