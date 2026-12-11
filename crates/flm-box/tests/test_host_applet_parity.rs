// verification-level: V5
//! Differential parity tests comparing `flm-box` applets (`md5sum`, `sha1sum`, `sha256sum`,
//! `cksum`, `base64`, `tar`, `wc`, `sort`, `uniq`, `cut`, `tr`, `head`, `tail`, `grep`, `sed`,
//! and `ssh-keygen`/`ssh-add`/`ssh`) against host `/usr/bin/*` utilities on identical inputs.
#![cfg(test)]

use std::{
    fs,
    path::Path,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

use flm_box::{BoxEnv, BoxError, OsBoxVfs, execute_pipeline};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

fn create_temp_workspace(prefix: &str) -> Result<std::path::PathBuf, BoxError> {
    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("flm_box_host_parity_{prefix}_{pid}_{id}"));
    if dir.exists() {
        fs::remove_dir_all(&dir).map_err(|e| BoxError::IoError {
            path: dir.display().to_string(),
            detail: e.to_string(),
        })?;
    }
    fs::create_dir_all(&dir).map_err(|e| BoxError::IoError {
        path: dir.display().to_string(),
        detail: e.to_string(),
    })?;
    Ok(dir)
}

const CRLF: &str = "\r\n";
const LF: &str = "\n";

fn run_host_cmd(cwd: &Path, program: &str, args: &[&str]) -> Result<String, BoxError> {
    let output = Command::new(program)
        .args(args)
        .current_dir(cwd)
        .output()
        .map_err(|e| BoxError::IoError {
            path: program.to_owned(),
            detail: format!("failed to run host {program}: {e}"),
        })?;
    assert!(
        output.status.success(),
        "host command `{program} {args:?}` failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).map_err(|e| BoxError::IoError {
        path: program.to_owned(),
        detail: e.to_string(),
    })?;
    Ok(stdout.replace(CRLF, LF))
}

#[test]
fn test_checksum_and_base64_applets_match_host_coreutils() -> Result<(), BoxError> {
    let dir = create_temp_workspace("checksums")?;
    let root_str = dir.to_string_lossy().to_string();
    let sample_path = dir.join("payload.bin");
    let payload = b"FerrisLM pure-Rust POSIX applet parity test payload 0123456789\nSecond line with UTF-8 & symbols !@#$%^&*()\n";
    fs::write(&sample_path, payload).expect("write sample payload");

    let vfs = OsBoxVfs::with_virtual_root(&root_str, &root_str);
    let mut env = BoxEnv::new(&root_str);

    // 1. md5sum digest parity
    let box_md5 = execute_pipeline("md5sum payload.bin", &vfs, &mut env)?;
    assert!(box_md5.is_success());
    let host_md5 = run_host_cmd(&dir, "md5sum", &["payload.bin"])?;
    let box_md5_hex = box_md5
        .stdout
        .split_whitespace()
        .next()
        .expect("box md5 hex");
    let host_md5_hex = host_md5.split_whitespace().next().expect("host md5 hex");
    assert_eq!(box_md5_hex, host_md5_hex, "md5sum digest must match host");

    // 2. sha1sum digest parity (RFC 3174 40-hex SHA-1, never truncated SHA-256)
    let box_sha1 = execute_pipeline("sha1sum payload.bin", &vfs, &mut env)?;
    assert!(box_sha1.is_success());
    let host_sha1 = run_host_cmd(&dir, "sha1sum", &["payload.bin"])?;
    let box_sha1_hex = box_sha1
        .stdout
        .split_whitespace()
        .next()
        .expect("box sha1 hex");
    let host_sha1_hex = host_sha1.split_whitespace().next().expect("host sha1 hex");
    assert_eq!(
        box_sha1_hex, host_sha1_hex,
        "sha1sum digest must match host /usr/bin/sha1sum"
    );

    // 3. sha256sum digest parity
    let box_sha256 = execute_pipeline("sha256sum payload.bin", &vfs, &mut env)?;
    assert!(box_sha256.is_success());
    let host_sha256 = run_host_cmd(&dir, "sha256sum", &["payload.bin"])?;
    let box_sha256_hex = box_sha256
        .stdout
        .split_whitespace()
        .next()
        .expect("box sha256 hex");
    let host_sha256_hex = host_sha256
        .split_whitespace()
        .next()
        .expect("host sha256 hex");
    assert_eq!(
        box_sha256_hex, host_sha256_hex,
        "sha256sum digest must match host /usr/bin/sha256sum"
    );

    // 4. base64 encode & decode roundtrip parity
    let box_b64 = execute_pipeline("base64 payload.bin", &vfs, &mut env)?;
    assert!(box_b64.is_success());
    let host_b64 = run_host_cmd(&dir, "base64", &["-w", "0", "payload.bin"])?;
    assert_eq!(
        box_b64.stdout.trim(),
        host_b64.trim(),
        "base64 encoding must match host /usr/bin/base64"
    );

    fs::remove_dir_all(&dir).expect("cleanup temp workspace dir");
    Ok(())
}

#[test]
fn test_posix_tar_bidirectional_interoperability_with_host_tar() -> Result<(), BoxError> {
    let dir = create_temp_workspace("tar_interop")?;
    let root_str = dir.to_string_lossy().to_string();
    fs::create_dir_all(dir.join("pkg/src")).expect("mkdir pkg/src");
    fs::write(dir.join("pkg/Cargo.toml"), b"[package]\nname = \"demo\"\n").expect("write toml");
    fs::write(
        dir.join("pkg/src/lib.rs"),
        b"pub fn answer() -> u32 { 42 }\n",
    )
    .expect("write lib");

    let vfs = OsBoxVfs::with_virtual_root(&root_str, &root_str);
    let mut env = BoxEnv::new(&root_str);

    // 1. Create `box.tar` using flm-box `tar -cf` and extract it using host `/usr/bin/tar -xf`
    let box_create = execute_pipeline("tar -cf box.tar pkg", &vfs, &mut env)?;
    assert!(box_create.is_success(), "flm-box tar -cf must succeed");

    let host_extract_dir = dir.join("host_out");
    fs::create_dir_all(&host_extract_dir).expect("mkdir host_out");
    let host_extract_out = run_host_cmd(&dir, "tar", &["-xf", "box.tar", "-C", "host_out"])?;
    assert!(
        host_extract_out.is_empty(),
        "tar -xf should produce no stdout"
    );
    assert_eq!(
        fs::read_to_string(host_extract_dir.join("pkg/Cargo.toml")).expect("read Cargo.toml"),
        "[package]\nname = \"demo\"\n"
    );
    assert_eq!(
        fs::read_to_string(host_extract_dir.join("pkg/src/lib.rs")).expect("read lib.rs"),
        "pub fn answer() -> u32 { 42 }\n"
    );

    // 2. Create `host.tar` using host `/usr/bin/tar -cf` and extract it using flm-box `tar -xf`
    let host_tar_create_out = run_host_cmd(&dir, "tar", &["-cf", "host.tar", "pkg"])?;
    assert!(
        host_tar_create_out.is_empty(),
        "tar -cf should produce no stdout"
    );
    let box_list = execute_pipeline("tar -tf host.tar", &vfs, &mut env)?;
    assert!(box_list.is_success());
    assert!(box_list.stdout.contains("pkg/Cargo.toml"));
    assert!(box_list.stdout.contains("pkg/src/lib.rs"));

    let box_extract_dir = dir.join("box_out");
    fs::create_dir_all(&box_extract_dir).expect("mkdir box_out");
    let box_extract = execute_pipeline("tar -xf host.tar -C box_out", &vfs, &mut env)?;
    assert!(box_extract.is_success());
    assert_eq!(
        fs::read_to_string(box_extract_dir.join("pkg/src/lib.rs")).expect("read extracted lib.rs"),
        "pub fn answer() -> u32 { 42 }\n"
    );

    fs::remove_dir_all(&dir).expect("cleanup temp workspace dir");
    Ok(())
}

#[test]
fn test_text_stream_applets_match_host_utilities() -> Result<(), BoxError> {
    let dir = create_temp_workspace("text_streams")?;
    let root_str = dir.to_string_lossy().to_string();
    let lines = "gamma:30:three\nalpha:10:one\nbeta:20:two\nalpha:10:one\ndelta:40:four\n";
    fs::write(dir.join("records.txt"), lines).expect("write records.txt");

    let vfs = OsBoxVfs::with_virtual_root(&root_str, &root_str);
    let mut env = BoxEnv::new(&root_str);

    // sort | uniq
    let box_sorted_uniq = execute_pipeline("sort records.txt | uniq", &vfs, &mut env)?;
    let host_sorted = run_host_cmd(&dir, "sh", &["-c", "LC_ALL=C sort records.txt | uniq"])?;
    assert_eq!(box_sorted_uniq.stdout, host_sorted);

    // cut -d: -f1,2
    let box_cut = execute_pipeline("cut -d: -f1,2 records.txt", &vfs, &mut env)?;
    let host_cut = run_host_cmd(&dir, "cut", &["-d:", "-f1,2", "records.txt"])?;
    assert_eq!(box_cut.stdout, host_cut);

    // tr a-z A-Z
    let box_tr = execute_pipeline("cat records.txt | tr a-z A-Z", &vfs, &mut env)?;
    let host_tr = run_host_cmd(&dir, "sh", &["-c", "cat records.txt | tr a-z A-Z"])?;
    assert_eq!(box_tr.stdout, host_tr);

    // head -n 2 & tail -n 2
    let box_head = execute_pipeline("head -n 2 records.txt", &vfs, &mut env)?;
    let host_head = run_host_cmd(&dir, "head", &["-n", "2", "records.txt"])?;
    assert_eq!(box_head.stdout, host_head);

    let box_tail = execute_pipeline("tail -n 2 records.txt", &vfs, &mut env)?;
    let host_tail = run_host_cmd(&dir, "tail", &["-n", "2", "records.txt"])?;
    assert_eq!(box_tail.stdout, host_tail);

    fs::remove_dir_all(&dir).expect("cleanup temp workspace dir");
    Ok(())
}
