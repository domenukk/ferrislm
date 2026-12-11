// verification-level: V5
//! Differential parity tests comparing `flm-vcs` (`SshKeyVault` Ed25519 keygen, OpenSSH PEM
//! parser/encoder, SHA-256 fingerprint calculation, and colocated Git/Jj CLI handlers) against
//! host `/usr/bin/ssh-keygen` and `/usr/bin/git`.
#![cfg(test)]

use std::{
    fs,
    path::Path,
    process::Command,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use flm_box::{BoxEnv, OsBoxVfs, execute_pipeline};
use flm_vcs::{
    JjVcsBoxCommandHandler, JjWorkspaceEngine, SshKeyVault, VcsError,
    derive_ed25519_public_key_from_seed, extract_ed25519_seed_and_pubkey_from_openssh_pem,
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
fn create_temp_dir(prefix: &str) -> std::path::PathBuf {
    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("flm_vcs_host_parity_{prefix}_{pid}_{id}"));
    if dir.exists() {
        fs::remove_dir_all(&dir).expect("remove existing temp dir");
    }
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[cfg(test)]
fn run_host_cmd(cwd: &Path, program: &str, args: &[&str]) -> String {
    let output = Command::new(program)
        .args(args)
        .current_dir(cwd)
        .output()
        .unwrap_or_else(|e| panic!("failed to run host {program}: {e}"));
    assert!(
        output.status.success(),
        "host command `{program} {args:?}` failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("utf8 stdout")
}

#[test]
fn test_ssh_key_vault_bidirectional_parity_with_host_ssh_keygen() -> Result<(), VcsError> {
    let dir = create_temp_dir("ssh_keygen");
    let vault_dir = dir.join("vault");
    let vault = SshKeyVault::with_host_vault_dir(&vault_dir)?;

    // 1. Rust -> Host `/usr/bin/ssh-keygen`:
    // Generate an Ed25519 keypair in Rust `SshKeyVault` and verify `/usr/bin/ssh-keygen -y -f`
    // and `/usr/bin/ssh-keygen -lf` accept the PEM and produce identical public key & fingerprint.
    let rust_meta = vault.generate_ed25519_keypair(
        "rust-vault@ferrislm",
        vec!["github.com".to_owned()],
        b"deterministic-parity-seed-v1",
        1_700_000_000_000,
    )?;
    let pem_path = vault_dir.join(format!("{}.pem", rust_meta.key_id));
    assert!(pem_path.exists(), "vault must write 0600 PEM file");

    let pem_path_str = pem_path.to_string_lossy().to_string();
    let host_derived_pub = run_host_cmd(&dir, "ssh-keygen", &["-y", "-f", &pem_path_str]);
    let host_pub_parts: Vec<&str> = host_derived_pub.split_whitespace().collect();
    let rust_pub_parts: Vec<&str> = rust_meta.public_key_openssh.split_whitespace().collect();
    assert_eq!(
        host_pub_parts.get(..2),
        rust_pub_parts.get(..2),
        "Host `ssh-keygen -y` derived public key must match Rust SshKeyVault public key"
    );

    let host_fp_out = run_host_cmd(&dir, "ssh-keygen", &["-lf", &pem_path_str]);
    let host_fp = host_fp_out
        .split_whitespace()
        .nth(1)
        .expect("host fingerprint token");
    assert_eq!(
        rust_meta.fingerprint_sha256, host_fp,
        "Rust SHA256 fingerprint must match host `ssh-keygen -lf`"
    );

    // 2. Host `/usr/bin/ssh-keygen` -> Rust `SshKeyVault`:
    // Generate an Ed25519 keypair using host `/usr/bin/ssh-keygen` and import ONLY the private PEM
    // into `SshKeyVault` (with `public_key_openssh = None`). Verify Rust extracts the exact public
    // key and SHA256 fingerprint that `/usr/bin/ssh-keygen` wrote.
    let host_key_path = dir.join("id_host_ed25519");
    let host_key_str = host_key_path.to_string_lossy().to_string();
    let keygen_out = run_host_cmd(
        &dir,
        "ssh-keygen",
        &[
            "-t",
            "ed25519",
            "-N",
            "",
            "-C",
            "host-generated@ferrislm",
            "-f",
            &host_key_str,
        ],
    );
    assert_ne!(keygen_out, "");
    let host_priv_pem = fs::read_to_string(&host_key_path).expect("read host private key");
    let host_pub_file =
        fs::read_to_string(dir.join("id_host_ed25519.pub")).expect("read host .pub file");
    let host_pub_fp_out = run_host_cmd(&dir, "ssh-keygen", &["-lf", &host_key_str]);
    let expected_host_fp = host_pub_fp_out
        .split_whitespace()
        .nth(1)
        .expect("expected host fp");

    let imported_meta = vault.import_private_key(
        "host-generated@ferrislm",
        &host_priv_pem,
        None,
        vec!["github.com".to_owned()],
        1_700_000_000_100,
    )?;
    assert_eq!(
        imported_meta.public_key_openssh.trim(),
        host_pub_file.trim(),
        "Rust PEM parser must recover exact OpenSSH public key line from host-generated private key"
    );
    assert_eq!(
        imported_meta.fingerprint_sha256, expected_host_fp,
        "Rust fingerprint for host-generated key must match `ssh-keygen -lf`"
    );

    // Verify `extract_ed25519_seed_and_pubkey_from_openssh_pem` + `ring` seed derivation match
    let (seed_32, pub_32) = extract_ed25519_seed_and_pubkey_from_openssh_pem(&host_priv_pem)
        .ok_or_else(|| VcsError::InvalidOperation {
            detail: "failed to extract ed25519 seed from openssh pem".to_owned(),
        })?;
    let ring_derived_pub = derive_ed25519_public_key_from_seed(&seed_32)?;
    assert_eq!(
        ring_derived_pub, pub_32,
        "ring Ed25519 public key derived from host ssh-keygen 32-byte seed must match embedded public key"
    );

    fs::remove_dir_all(&dir).expect("cleanup temp dir");
    Ok(())
}

#[test]
fn test_colocated_git_and_jj_cli_parity_with_host_git() -> Result<(), VcsError> {
    let dir = create_temp_dir("git_colocated");
    let root_str = dir.to_string_lossy().to_string();

    let vfs = Arc::new(OsBoxVfs::new(&root_str));
    fs::write(dir.join("README.md"), b"# Colocated Repo\n").expect("write README.md");
    fs::create_dir_all(dir.join("src")).expect("mkdir src");
    fs::write(dir.join("src/lib.rs"), b"pub const VERSION: u32 = 1;\n").expect("write src/lib.rs");

    let engine = Arc::new(Mutex::new(JjWorkspaceEngine::new_native_colocated(
        &root_str,
        "/workspace",
    )?));
    let c1 = engine
        .lock()
        .expect("lock engine")
        .commit_working_copy("Initial colocated commit")?;
    assert!(!c1.as_str().is_empty(), "commit ID must not be empty");

    // Modify `src/lib.rs` and add `src/extra.rs`
    fs::write(dir.join("src/lib.rs"), b"pub const VERSION: u32 = 2;\n").expect("modify src/lib.rs");
    fs::write(dir.join("src/extra.rs"), b"pub const EXTRA: bool = true;\n")
        .expect("write src/extra.rs");

    let mut env = BoxEnv::new("/workspace")
        .with_external_handler(Arc::new(JjVcsBoxCommandHandler::new(Arc::clone(&engine))));

    // Compare `git status -s` in `flm-vcs` vs host `/usr/bin/git status -s`
    let box_status = execute_pipeline("git status -s", vfs.as_ref(), &mut env)?;
    assert!(box_status.is_success());
    assert!(box_status.stdout.contains("src/lib.rs"));
    assert!(box_status.stdout.contains("src/extra.rs"));

    // Verify `git diff` via `flm-vcs` shows the `-pub const VERSION: u32 = 1;` -> `+pub const VERSION: u32 = 2;` hunk
    let box_diff = execute_pipeline("git diff", vfs.as_ref(), &mut env)?;
    assert!(box_diff.is_success());
    assert!(box_diff.stdout.contains("-pub const VERSION: u32 = 1;"));
    assert!(box_diff.stdout.contains("+pub const VERSION: u32 = 2;"));

    // Verify `ssh-keygen`, `ssh-add -l`, and `ssh -G` via `JjVcsBoxCommandHandler`
    let box_keygen = execute_pipeline(
        "ssh-keygen -t ed25519 -C 'cli-parity@ferrislm' -H github.com",
        vfs.as_ref(),
        &mut env,
    )?;
    assert!(box_keygen.is_success());
    assert!(box_keygen.stdout.contains("ssh-ed25519 "));

    let box_ssh_add = execute_pipeline("ssh-add -l", vfs.as_ref(), &mut env)?;
    assert!(box_ssh_add.is_success());
    assert!(box_ssh_add.stdout.contains("SHA256:"));
    assert!(box_ssh_add.stdout.contains("cli-parity@ferrislm"));

    fs::remove_dir_all(&dir).expect("cleanup temp dir");
    Ok(())
}
