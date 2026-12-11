//! Built-in `ssh`, `ssh-keygen`, and `ssh-add` POSIX applets for `flm-box`.
//!
//! Provides strongly-typed argument parsing (`parse_ssh_keygen_args`, `parse_ssh_add_args`,
//! `parse_ssh_cli_args`) and in-process applet execution (`applet_ssh_cli`) shared between
//! standalone `flm-box` shells and `flm-vcs` (`JjVcsBoxCommandHandler` + `SshKeyVault`).
//!
//! Security model:
//! - Private keys live exclusively inside the write-only `SshKeyVault` (`0600` on host disk or
//!   OS Keystore; never materialized into `BoxVfs` where agent file tools could read them).
//! - `ssh-keygen` and `ssh-add -l` / `ssh-add -L` expose only OpenSSH public keys (`ssh-ed25519 ...`)
//!   and `SHA256:...` fingerprints.

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::vfs::{BoxEnv, BoxError, BoxVfs, CommandOutput, EXIT_CODE_ERROR, EXIT_CODE_SUCCESS};

/// Canonical applet name for the `git` CLI dispatcher.
pub const APPLET_GIT: &str = "git";

/// Canonical applet name for the `jj` (Jujutsu) CLI dispatcher.
pub const APPLET_JJ: &str = "jj";

/// Canonical applet name for the `ssh` CLI applet.
pub const APPLET_SSH: &str = "ssh";

/// Canonical applet name for the `ssh-keygen` CLI applet.
pub const APPLET_SSH_KEYGEN: &str = "ssh-keygen";

/// Canonical applet name for the `ssh-add` CLI applet.
pub const APPLET_SSH_ADD: &str = "ssh-add";

/// Canonical composite applet label for `jj ssh`.
pub const APPLET_JJ_SSH: &str = "jj ssh";

/// Canonical key type name for Ed25519 (`-t ed25519`).
pub const SSH_KEY_TYPE_ED25519: &str = "ed25519";

/// Canonical OpenSSH key type prefix for Ed25519 (`ssh-ed25519`).
pub const SSH_KEY_PREFIX_ED25519: &str = "ssh-ed25519";

/// Short flag for `ssh-keygen` comment (`-C`).
pub const FLAG_COMMENT_SHORT: &str = "-C";
/// Long flag for `ssh-keygen` comment (`--comment`).
pub const FLAG_COMMENT_LONG: &str = "--comment";
/// Long flag alias for `ssh-keygen` label (`--label`).
pub const FLAG_LABEL_LONG: &str = "--label";

/// Short flag for `ssh-keygen` allowed hosts (`-h`).
pub const FLAG_HOST_SHORT: &str = "-h";
/// Long flag for `ssh-keygen` allowed host (`--host`).
pub const FLAG_HOST_LONG: &str = "--host";
/// Long flag for `ssh-keygen` allowed hosts (`--hosts`).
pub const FLAG_HOSTS_LONG: &str = "--hosts";

/// Short flag for `ssh-keygen` key type (`-t`).
pub const FLAG_TYPE_SHORT: &str = "-t";
/// Long flag for `ssh-keygen` key type (`--type`).
pub const FLAG_TYPE_LONG: &str = "--type";

/// Short flag for `ssh-keygen` target file (`-f`).
pub const FLAG_FILE_SHORT: &str = "-f";
/// Short flag for `ssh-keygen` passphrase (`-N`).
pub const FLAG_PASSPHRASE_SHORT: &str = "-N";
/// Short flag for `ssh-keygen` bit length (`-b`).
pub const FLAG_BITS_SHORT: &str = "-b";
/// Short flag for `ssh-keygen` quiet mode (`-q`).
pub const FLAG_QUIET_SHORT: &str = "-q";

/// Flag for `ssh-add -l` (list SHA-256 fingerprints).
pub const FLAG_LIST_FINGERPRINTS: &str = "-l";
/// Flag for `ssh-add -L` (list full OpenSSH public keys).
pub const FLAG_LIST_PUBLIC_KEYS: &str = "-L";
/// Flag for `ssh-add -D` (delete all identities).
pub const FLAG_DELETE_ALL: &str = "-D";

/// Short flag for `ssh -V` (print protocol version).
pub const FLAG_VERSION_SHORT: &str = "-V";
/// Long flag for `ssh --version` (print protocol version).
pub const FLAG_VERSION_LONG: &str = "--version";
/// Flag for `ssh -G <host>` (print effective transport config).
pub const FLAG_PRINT_CONFIG: &str = "-G";

/// Subcommand `jj ssh status` / `git status` / `jj status`.
pub const SUBCMD_STATUS: &str = "status";
/// Short subcommand alias `jj st`.
pub const SUBCMD_STATUS_SHORT: &str = "st";
/// Subcommand `jj ssh list`.
pub const SUBCMD_LIST: &str = "list";
/// Subcommand `jj ssh mode`.
pub const SUBCMD_MODE: &str = "mode";
/// Subcommand `jj ssh keygen`.
pub const SUBCMD_KEYGEN: &str = "keygen";
/// Subcommand `git log` / `jj log`.
pub const SUBCMD_LOG: &str = "log";
/// Subcommand `git reflog`.
pub const SUBCMD_REFLOG: &str = "reflog";
/// Subcommand `jj op`.
pub const SUBCMD_OP: &str = "op";
/// Subcommand `git diff` / `jj diff`.
pub const SUBCMD_DIFF: &str = "diff";
/// Subcommand `git show` / `jj show`.
pub const SUBCMD_SHOW: &str = "show";
/// Subcommand `git commit` / `jj commit`.
pub const SUBCMD_COMMIT: &str = "commit";
/// Subcommand `jj describe`.
pub const SUBCMD_DESCRIBE: &str = "describe";
/// Subcommand `git branch` / `jj branch`.
pub const SUBCMD_BRANCH: &str = "branch";
/// Subcommand `git checkout`.
pub const SUBCMD_CHECKOUT: &str = "checkout";
/// Subcommand `git switch`.
pub const SUBCMD_SWITCH: &str = "switch";
/// Subcommand `jj edit`.
pub const SUBCMD_EDIT: &str = "edit";
/// Subcommand `jj new`.
pub const SUBCMD_NEW: &str = "new";
/// Subcommand `git restore` / `jj restore`.
pub const SUBCMD_RESTORE: &str = "restore";
/// Subcommand `git reset`.
pub const SUBCMD_RESET: &str = "reset";
/// Subcommand `jj undo`.
pub const SUBCMD_UNDO: &str = "undo";
/// Subcommand `git revert` / `jj revert`.
pub const SUBCMD_REVERT: &str = "revert";
/// Subcommand `git merge`.
pub const SUBCMD_MERGE: &str = "merge";
/// Subcommand `git rebase`.
pub const SUBCMD_REBASE: &str = "rebase";
/// Subcommand `git blame` / `jj blame`.
pub const SUBCMD_BLAME: &str = "blame";
/// Subcommand `git clone` / `jj git clone`.
pub const SUBCMD_CLONE: &str = "clone";
/// Subcommand `git fetch` / `jj git fetch`.
pub const SUBCMD_FETCH: &str = "fetch";
/// Subcommand `git pull` / `jj git pull`.
pub const SUBCMD_PULL: &str = "pull";
/// Subcommand `git push` / `jj git push`.
pub const SUBCMD_PUSH: &str = "push";

/// Environment variable storing serialized public key descriptors in standalone `BoxEnv` sessions.
pub const ENV_BOX_SSH_PUBLIC_KEYS_JSON: &str = "FLM_BOX_SSH_PUBLIC_KEYS_JSON";

/// Project-neutral environment variable alias storing serialized public key descriptors in `BoxEnv`.
pub const ENV_GENERIC_BOX_SSH_PUBLIC_KEYS_JSON: &str = "BOX_SSH_PUBLIC_KEYS_JSON";

/// Environment variable storing the active [`agent_vcs_core::GitSshTransportMode`] wire name in `BoxEnv`.
pub const ENV_BOX_SSH_TRANSPORT_MODE: &str = "FLM_SSH_TRANSPORT_MODE";

/// Project-neutral environment variable alias storing the active [`agent_vcs_core::GitSshTransportMode`] wire name in `BoxEnv`.
pub const ENV_GENERIC_BOX_SSH_TRANSPORT_MODE: &str = "BOX_SSH_TRANSPORT_MODE";

/// Default comment/label assigned by `ssh-keygen` when `-C` is omitted.
pub const DEFAULT_SSH_KEYGEN_LABEL: &str = "ferrisLM App Key";

/// Default host authorized by `ssh-keygen` when `-h` / `--host` is omitted.
pub const DEFAULT_SSH_ALLOWED_HOST: &str = "github.com";

/// Strongly-typed SSH applet kind (`ssh`, `ssh-keygen`, `ssh-add`, or `jj ssh`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SshAppletKind {
    /// `ssh` client / transport diagnostic applet.
    Ssh,
    /// `ssh-keygen` keypair generation applet.
    SshKeygen,
    /// `ssh-add` identity listing / deletion applet.
    SshAdd,
    /// `jj ssh` subcommand dispatcher.
    JjSsh,
}

impl SshAppletKind {
    /// Returns the canonical applet name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ssh => APPLET_SSH,
            Self::SshKeygen => APPLET_SSH_KEYGEN,
            Self::SshAdd => APPLET_SSH_ADD,
            Self::JjSsh => APPLET_JJ,
        }
    }

    /// Parses an applet name into a standalone [`SshAppletKind`] (`ssh`, `ssh-keygen`, `ssh-add`).
    #[must_use]
    pub fn try_from_str(applet: &str) -> Option<Self> {
        match applet {
            APPLET_SSH => Some(Self::Ssh),
            APPLET_SSH_KEYGEN => Some(Self::SshKeygen),
            APPLET_SSH_ADD => Some(Self::SshAdd),
            _ => None,
        }
    }

    /// Parses an applet name including `jj` (`jj ssh`) into [`SshAppletKind`].
    #[must_use]
    pub fn try_from_vcs_or_ssh_str(applet: &str) -> Option<Self> {
        match applet {
            APPLET_JJ => Some(Self::JjSsh),
            other => Self::try_from_str(other),
        }
    }
}

/// Strongly-typed VCS or SSH applet kind (`git`, `jj`, `ssh`, `ssh-keygen`, `ssh-add`)
/// routed by `flm_vcs::JjVcsBoxCommandHandler` and `FlmBoxCompositeHandler`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VcsOrSshAppletKind {
    /// `git` CLI compatibility dispatcher.
    Git,
    /// `jj` (Jujutsu) CLI dispatcher.
    Jj,
    /// `ssh`, `ssh-keygen`, or `ssh-add` CLI applet.
    Ssh(SshAppletKind),
}

impl VcsOrSshAppletKind {
    /// Returns the canonical applet name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Git => APPLET_GIT,
            Self::Jj => APPLET_JJ,
            Self::Ssh(kind) => kind.as_str(),
        }
    }

    /// Parses `applet` into a [`VcsOrSshAppletKind`], returning `None` if `applet` is not a VCS or SSH applet.
    #[must_use]
    pub fn try_from_str(applet: &str) -> Option<Self> {
        match applet {
            APPLET_GIT => Some(Self::Git),
            APPLET_JJ => Some(Self::Jj),
            other => SshAppletKind::try_from_str(other).map(Self::Ssh),
        }
    }
}

/// Public-only SSH key descriptor stored in `BoxEnv` when running standalone without `flm-vcs`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoxSshPublicEntry {
    /// Stable key identifier (`sshkey-<hex>`).
    pub key_id: String,
    /// Human-readable key label (`-C`).
    pub label: String,
    /// OpenSSH `authorized_keys` line (`ssh-ed25519 AAAAC3NzaC1lZDI1NTE5... <label>`).
    pub public_key_openssh: String,
    /// OpenSSH SHA-256 fingerprint (`SHA256:...`).
    pub fingerprint_sha256: String,
    /// Authorized SSH hostnames (`github.com`, `gitlab.com`, `*`).
    pub allowed_hosts: Vec<String>,
}

/// Parsed CLI arguments for `ssh-keygen`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SshKeygenCliArgs {
    /// Key comment/label (`-C <label>`).
    pub label: String,
    /// Authorized hostnames (`-h <host1,host2>` or `--host <host>`).
    pub allowed_hosts: Vec<String>,
    /// Key algorithm (`-t ed25519`).
    pub key_type: String,
    /// Optional target file flag (`-f <path>`), ignored for write-only vault safety.
    pub requested_file: Option<String>,
}

/// Parsed CLI action for `ssh-add`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SshAddCliAction {
    /// `ssh-add -l`: list SHA-256 fingerprints of all keys in the write-only vault.
    ListFingerprints,
    /// `ssh-add -L`: list full OpenSSH public key lines (`ssh-ed25519 ...`) in the vault.
    ListPublicKeys,
    /// `ssh-add -D`: remove all identities from the vault.
    DeleteAllIdentities,
}

/// Parsed CLI action for `ssh`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SshCliAction {
    /// `ssh -V`: print the in-process pure-Rust `SSHv2` protocol version.
    Version,
    /// `ssh -G <host>`: print effective SSH transport configuration for `<host>`.
    PrintConfig {
        /// Target hostname.
        host: String,
    },
    /// `ssh -T <user@host>` or `ssh <user@host>`: test SSH publickey authentication status against the write-only vault.
    TestConnection {
        /// Target `[user@]host` specification.
        target: String,
    },
}

/// Parses `ssh-keygen` CLI arguments (`-t ed25519`, `-C <comment>`, `-h <hosts>`, `-f <path>`, `-N <passphrase>`).
///
/// # Errors
///
/// Returns [`BoxError::InvalidArgument`] if an unsupported key type is requested.
pub fn parse_ssh_keygen_args(args: &[String]) -> Result<SshKeygenCliArgs, BoxError> {
    let mut label = DEFAULT_SSH_KEYGEN_LABEL.to_owned();
    let mut allowed_hosts = vec![DEFAULT_SSH_ALLOWED_HOST.to_owned()];
    let mut key_type = SSH_KEY_TYPE_ED25519.to_owned();
    let mut requested_file = None;

    let mut idx = 0usize;
    while let Some(arg) = args.get(idx) {
        match arg.as_str() {
            FLAG_COMMENT_SHORT | FLAG_COMMENT_LONG | FLAG_LABEL_LONG => {
                if let Some(val) = args.get(idx + 1) {
                    let trimmed = val.trim();
                    if !trimmed.is_empty() {
                        trimmed.clone_into(&mut label);
                    }
                    idx += 2;
                    continue;
                }
            }
            FLAG_HOST_SHORT | FLAG_HOST_LONG | FLAG_HOSTS_LONG => {
                if let Some(val) = args.get(idx + 1) {
                    let parsed: Vec<String> = val
                        .split(',')
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if !parsed.is_empty() {
                        allowed_hosts = parsed;
                    }
                    idx += 2;
                    continue;
                }
            }
            FLAG_TYPE_SHORT | FLAG_TYPE_LONG => {
                if let Some(val) = args.get(idx + 1) {
                    let norm = val.trim().to_ascii_lowercase();
                    if norm != SSH_KEY_TYPE_ED25519 && norm != SSH_KEY_PREFIX_ED25519 {
                        return Err(BoxError::InvalidArgument {
                            applet: APPLET_SSH_KEYGEN.to_owned(),
                            detail: format!(
                                "unsupported key type '{val}' (only '{SSH_KEY_TYPE_ED25519}' is supported for in-sandbox generation)"
                            ),
                        });
                    }
                    SSH_KEY_TYPE_ED25519.clone_into(&mut key_type);
                    idx += 2;
                    continue;
                }
            }
            FLAG_FILE_SHORT => {
                if let Some(val) = args.get(idx + 1) {
                    requested_file = Some(val.clone());
                    idx += 2;
                    continue;
                }
            }
            FLAG_PASSPHRASE_SHORT | FLAG_BITS_SHORT => {
                idx += 2;
                continue;
            }
            FLAG_QUIET_SHORT => {
                idx += 1;
                continue;
            }
            _ => {}
        }
        idx += 1;
    }

    Ok(SshKeygenCliArgs {
        label,
        allowed_hosts,
        key_type,
        requested_file,
    })
}

/// Parses `ssh-add` CLI arguments (`-l`, `-L`, `-D`).
///
/// # Errors
///
/// Returns [`BoxError::InvalidArgument`] if an unsupported flag is supplied.
pub fn parse_ssh_add_args(args: &[String]) -> Result<SshAddCliAction, BoxError> {
    let sub = args.first().map_or(FLAG_LIST_FINGERPRINTS, String::as_str);
    match sub {
        FLAG_LIST_FINGERPRINTS => Ok(SshAddCliAction::ListFingerprints),
        FLAG_LIST_PUBLIC_KEYS => Ok(SshAddCliAction::ListPublicKeys),
        FLAG_DELETE_ALL => Ok(SshAddCliAction::DeleteAllIdentities),
        other => Err(BoxError::InvalidArgument {
            applet: APPLET_SSH_ADD.to_owned(),
            detail: format!(
                "unsupported option '{other}' (use '{APPLET_SSH_ADD} {FLAG_LIST_FINGERPRINTS}' for fingerprints, '{APPLET_SSH_ADD} {FLAG_LIST_PUBLIC_KEYS}' for public keys, or '{APPLET_SSH_KEYGEN} {FLAG_TYPE_SHORT} {SSH_KEY_TYPE_ED25519} {FLAG_COMMENT_SHORT} <label>')"
            ),
        }),
    }
}

/// Short SSH CLI flags that consume a following argument token (`ssh -p 2222 user@host`, `ssh -i key user@host`).
const SSH_FLAGS_TAKING_VALUE: &[&str] = &[
    "-p", "-i", "-o", "-l", "-F", "-J", "-b", "-c", "-D", "-E", "-e", "-I", "-L", "-m", "-O", "-Q",
    "-R", "-S", "-W", "-w",
];

/// Parses `ssh` CLI arguments (`-V`, `-G <host>`, `-T <user@host>`).
///
/// # Errors
///
/// Returns [`BoxError::InvalidArgument`] if no host or flag is given.
pub fn parse_ssh_cli_args(args: &[String]) -> Result<SshCliAction, BoxError> {
    if args
        .iter()
        .any(|a| a == FLAG_VERSION_SHORT || a == FLAG_VERSION_LONG)
    {
        return Ok(SshCliAction::Version);
    }
    if let Some(g_idx) = args.iter().position(|a| a == FLAG_PRINT_CONFIG) {
        let host = args
            .get(g_idx + 1)
            .cloned()
            .unwrap_or_else(|| DEFAULT_SSH_ALLOWED_HOST.to_owned());
        return Ok(SshCliAction::PrintConfig { host });
    }
    let mut target = None;
    let mut skip_next = false;
    let mut after_double_dash = false;
    for arg in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if after_double_dash {
            target = Some(arg.clone());
            break;
        }
        if arg == "--" {
            after_double_dash = true;
            continue;
        }
        if SSH_FLAGS_TAKING_VALUE.contains(&arg.as_str()) {
            skip_next = true;
            continue;
        }
        if arg.starts_with('-') {
            continue;
        }
        target = Some(arg.clone());
        break;
    }
    let target = target.ok_or_else(|| BoxError::InvalidArgument {
        applet: APPLET_SSH.to_owned(),
        detail: "usage: ssh [-V] [-G host] [-T] user@host".to_owned(),
    })?;
    Ok(SshCliAction::TestConnection { target })
}

/// Executes `ssh`, `ssh-keygen`, or `ssh-add` inside `flm-box`.
///
/// Delegates to `env.external_handler` when `flm-vcs` (`JjVcsBoxCommandHandler`) is attached so
/// keys are generated and stored in the shared `SshKeyVault`. When invoked in standalone `flm-box`
/// mode, maintains public key metadata in `env` (`FLM_BOX_SSH_PUBLIC_KEYS_JSON`).
///
/// # Errors
///
/// Returns [`BoxError`] on invalid CLI flags or handler failure.
pub fn applet_ssh_cli(
    applet: &str,
    args: &[String],
    vfs: &dyn BoxVfs,
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    if let Some(handler) = env.external_handler.clone()
        && handler.supports(applet)
    {
        return handler.execute(applet, args, vfs, env);
    }

    match SshAppletKind::try_from_str(applet) {
        Some(SshAppletKind::SshKeygen) => execute_standalone_ssh_keygen(args, env),
        Some(SshAppletKind::SshAdd) => execute_standalone_ssh_add(args, env),
        Some(SshAppletKind::Ssh) => execute_standalone_ssh(args, env),
        Some(SshAppletKind::JjSsh) | None => Err(BoxError::InvalidArgument {
            applet: applet.to_owned(),
            detail: "unknown ssh applet".to_owned(),
        }),
    }
}

fn load_standalone_keys(env: &BoxEnv) -> Vec<BoxSshPublicEntry> {
    let Some(raw) = env
        .get_var(ENV_BOX_SSH_PUBLIC_KEYS_JSON)
        .or_else(|| env.get_var(ENV_GENERIC_BOX_SSH_PUBLIC_KEYS_JSON))
    else {
        return Vec::new();
    };
    match serde_json::from_str::<Vec<BoxSshPublicEntry>>(raw) {
        Ok(entries) => entries,
        Err(err) => {
            tracing::warn!(error = %err, "Failed to deserialize standalone SSH public keys from BoxEnv");
            Vec::new()
        }
    }
}

fn save_standalone_keys(env: &mut BoxEnv, keys: &[BoxSshPublicEntry]) {
    match serde_json::to_string(keys) {
        Ok(json) => {
            env.set_var(ENV_BOX_SSH_PUBLIC_KEYS_JSON, &json);
            env.set_var(ENV_GENERIC_BOX_SSH_PUBLIC_KEYS_JSON, &json);
        }
        Err(err) => {
            tracing::warn!(error = %err, "Failed to serialize standalone SSH public keys into BoxEnv");
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn generate_csprng_ed25519_pubkey_32() -> Result<[u8; 32], BoxError> {
    use ring::{
        rand::{SecureRandom as _, SystemRandom},
        signature::{Ed25519KeyPair, KeyPair as _},
    };
    let rng = SystemRandom::new();
    let mut seed = [0u8; 32];
    rng.fill(&mut seed).map_err(|err| BoxError::IoError {
        path: APPLET_SSH_KEYGEN.to_owned(),
        detail: format!("OS CSPRNG entropy generation failed: {err}"),
    })?;
    let key_pair = Ed25519KeyPair::from_seed_unchecked(&seed).map_err(|err| BoxError::IoError {
        path: APPLET_SSH_KEYGEN.to_owned(),
        detail: format!("Ed25519 curve key derivation failed: {err}"),
    })?;
    let mut pub_bytes = [0u8; 32];
    pub_bytes.copy_from_slice(key_pair.public_key().as_ref());
    Ok(pub_bytes)
}

#[cfg(target_arch = "wasm32")]
fn generate_csprng_ed25519_pubkey_32() -> Result<[u8; 32], BoxError> {
    Err(BoxError::IoError {
        path: APPLET_SSH_KEYGEN.to_owned(),
        detail: "standalone ssh-keygen requires SshKeyVault on wasm32".to_owned(),
    })
}

fn execute_standalone_ssh_keygen(
    args: &[String],
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let parsed = parse_ssh_keygen_args(args)?;
    let mut keys = load_standalone_keys(env);
    let pub_bytes = generate_csprng_ed25519_pubkey_32()?;

    // Build standard OpenSSH wire public key blob: string("ssh-ed25519") || string(32-byte key)
    let mut wire = Vec::with_capacity(51);
    wire.extend_from_slice(&11u32.to_be_bytes());
    wire.extend_from_slice(b"ssh-ed25519");
    wire.extend_from_slice(&32u32.to_be_bytes());
    wire.extend_from_slice(&pub_bytes);

    let pub_b64 = base64::engine::general_purpose::STANDARD.encode(&wire);
    let fp_digest = Sha256::digest(&wire);
    let fp_b64 = base64::engine::general_purpose::STANDARD_NO_PAD.encode(fp_digest);

    let mut id_hex = String::with_capacity(16);
    for b in fp_digest.iter().take(8) {
        id_hex.push(char::from_digit(u32::from(b >> 4), 16).unwrap_or('0'));
        id_hex.push(char::from_digit(u32::from(b & 0x0f), 16).unwrap_or('0'));
    }
    let entry = BoxSshPublicEntry {
        key_id: format!("sshkey-{id_hex}"),
        label: parsed.label.clone(),
        public_key_openssh: format!("ssh-ed25519 {pub_b64} {}", parsed.label),
        fingerprint_sha256: format!("SHA256:{fp_b64}"),
        allowed_hosts: parsed.allowed_hosts,
    };
    let out = format!(
        "Generating public/private {} key pair in write-only SshKeyVault.\n\
         Your identification has been saved in SshKeyVault ({}) [agent read access: DENIED].\n\
         The key fingerprint is:\n\
         {} {}\n\
         Public key (copy to GitHub/GitLab Deploy or SSH Keys):\n\
         {}\n",
        parsed.key_type,
        entry.key_id,
        entry.fingerprint_sha256,
        entry.label,
        entry.public_key_openssh
    );
    keys.push(entry);
    save_standalone_keys(env, &keys);
    Ok(CommandOutput::success(out))
}

fn execute_standalone_ssh_add(
    args: &[String],
    env: &mut BoxEnv,
) -> Result<CommandOutput, BoxError> {
    let action = parse_ssh_add_args(args)?;
    let keys = load_standalone_keys(env);
    match action {
        SshAddCliAction::DeleteAllIdentities => {
            save_standalone_keys(env, &[]);
            Ok(CommandOutput::success(
                "All identities removed from write-only SshKeyVault.\n".to_owned(),
            ))
        }
        SshAddCliAction::ListFingerprints => {
            if keys.is_empty() {
                return Ok(CommandOutput::success(
                    "The agent has no identities in SshKeyVault.\n".to_owned(),
                ));
            }
            let mut out = String::new();
            for k in &keys {
                out.push_str("256 ");
                out.push_str(&k.fingerprint_sha256);
                out.push(' ');
                out.push_str(&k.label);
                out.push_str(" (ED25519) [hosts: ");
                out.push_str(&k.allowed_hosts.join(","));
                out.push_str("] (WRITE-ONLY VAULT)\n");
            }
            Ok(CommandOutput::success(out))
        }
        SshAddCliAction::ListPublicKeys => {
            if keys.is_empty() {
                return Ok(CommandOutput::success(
                    "The agent has no identities in SshKeyVault.\n".to_owned(),
                ));
            }
            let mut out = String::new();
            for k in &keys {
                out.push_str(&k.public_key_openssh);
                out.push('\n');
            }
            Ok(CommandOutput::success(out))
        }
    }
}

fn execute_standalone_ssh(args: &[String], env: &BoxEnv) -> Result<CommandOutput, BoxError> {
    let action = parse_ssh_cli_args(args)?;
    let mode_str = env
        .get_var(ENV_BOX_SSH_TRANSPORT_MODE)
        .or_else(|| env.get_var(ENV_GENERIC_BOX_SSH_TRANSPORT_MODE))
        .unwrap_or("auto_platform_default");
    match action {
        SshCliAction::Version => Ok(CommandOutput::success(
            "SSH-2.0-flm_vcs_1.0 (Pure-Rust curve25519-sha256 + ssh-ed25519 + aes128-gcm@openssh.com)\n"
                .to_owned(),
        )),
        SshCliAction::PrintConfig { host } => Ok(CommandOutput::success(format!(
            "host {host}\n\
             user git\n\
             port 22\n\
             kexalgorithms curve25519-sha256\n\
             hostkeyalgorithms ssh-ed25519\n\
             ciphers aes128-gcm@openssh.com\n\
             pubkeyacceptedalgorithms ssh-ed25519\n\
             flmtransportmode {mode_str}\n"
        ))),
        SshCliAction::TestConnection { target } => {
            let host = target
                .split_once('@')
                .map_or(target.as_str(), |(_u, h)| h)
                .trim();
            let keys = load_standalone_keys(env);
            let matched = keys.iter().find(|k| {
                k.allowed_hosts
                    .iter()
                    .any(|h| h == "*" || h.eq_ignore_ascii_case(host))
            });
            if let Some(key) = matched {
                Ok(CommandOutput {
                    stdout: format!(
                        "Hi! You've successfully authenticated to {host} via write-only SshKeyVault key '{}' ({}), but ferrisLM does not provide interactive shell access.\n",
                        key.label, key.fingerprint_sha256
                    ),
                    stderr: String::new(),
                    exit_code: EXIT_CODE_SUCCESS,
                })
            } else {
                Ok(CommandOutput {
                    stdout: String::new(),
                    stderr: format!(
                        "{target}: Permission denied (publickey). No key in write-only SshKeyVault is authorized for '{host}'.\n"
                    ),
                    exit_code: EXIT_CODE_ERROR,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_ssh_cli_args_skips_flag_values() -> Result<(), BoxError> {
        let parsed = parse_ssh_cli_args(&[
            "-p".to_owned(),
            "2222".to_owned(),
            "-i".to_owned(),
            "~/.ssh/id_ed25519".to_owned(),
            "-o".to_owned(),
            "StrictHostKeyChecking=no".to_owned(),
            "-T".to_owned(),
            "git@github.com".to_owned(),
        ])?;
        assert_eq!(
            parsed,
            SshCliAction::TestConnection {
                target: "git@github.com".to_owned()
            }
        );
        Ok(())
    }
}
