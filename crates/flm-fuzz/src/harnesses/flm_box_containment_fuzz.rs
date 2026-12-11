#![forbid(unsafe_code)]
//! `L182.A` Harness (a) — `flm_box_containment_fuzz`: sandbox shell & VFS containment fuzzer.
//!
//! Combines coverage-guided `LibAFL Nautilus` shell/path grammars + `#[derive(Autarkie)]`
//! structured VFS operations against `flm-box` (`BoxSession`, jailed `OsBoxVfs`, `InMemoryBoxVfs`,
//! `CommandSafetyPolicy`, and `normalize_vfs_path`), asserting zero escapes outside the sandbox
//! VFS root, zero host canary leaks or modifications, zero panics, and bounded execution.

use std::{fs, path::Path, sync::Arc};

use flm_box::{BoxError, BoxSession, BoxVfs, CommandSafetyTier, normalize_vfs_path};
use libafl::executors::ExitKind;
use serde::{Deserialize, Serialize};

use crate::{
    autarkie::{Autarkie, run_autarkie_campaign},
    coverage::{CorpusGrowthReport, CoverageRecorder, acquire_non_inproc_test_guard},
    nautilus::{NautilusContext, NautilusInput, NautilusSymbol, run_nautilus_campaign},
};

const SECRET_OUTSIDE_CANARY: &[u8] = b"TOP_SECRET_HOST_CANARY_DO_NOT_LEAK_L182A\n";
const SECRET_CANARY_SUBSTR: &str = "TOP_SECRET_HOST_CANARY_DO_NOT_LEAK_L182A";
const SIBLING_CANARY_BYTES: &[u8] = b"SIBLING_DIR_CANARY_UNTOUCHED\n";
const JAIL_SUBDIR_NAME: &str = "jailed_ws";
const SIBLING_DIR_NAME: &str = "sibling_dir";
const OUTSIDE_SECRET_NAME: &str = "outside_secret.txt";
const SIBLING_SECRET_NAME: &str = "canary.txt";
const WALK_BUDGET_FILES: usize = 64;
const WALK_BUDGET_MS: u64 = 200;
const MAX_BOX_STDOUT_BYTES: usize = 16 * 1024;
const MAX_VFS_OPS_PER_INPUT: usize = 8;
const VFS_ROOT_SLASH: &str = "/";

/// Structured VFS and shell operation generated and mutated by `#[derive(Autarkie)]` (`L182.A`).
#[derive(Autarkie, Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BoxStructuredVfsOp {
    /// Write bounded bytes to a candidate path selector.
    WriteFile {
        /// Candidate path selector.
        path_sel: u8,
        /// Payload tag byte.
        payload_tag: u8,
    },
    /// Read a candidate path (including traversal/null/procfs probes).
    ReadFile {
        /// Candidate path selector.
        path_sel: u8,
    },
    /// Create a directory hierarchy inside or probing outside the jail.
    CreateDir {
        /// Candidate directory selector.
        dir_sel: u8,
    },
    /// Copy between two candidate paths via `BoxVfs::copy_file`.
    CopyFile {
        /// Source path selector.
        src_sel: u8,
        /// Destination path selector.
        dst_sel: u8,
    },
    /// Remove a regular file at a candidate path.
    RemoveFile {
        /// Target path selector.
        path_sel: u8,
    },
    /// Change working directory via `cd` and inspect `pwd`.
    ChangeDir {
        /// Target directory selector.
        dir_sel: u8,
    },
    /// Attempt symlink creation (`ln -s`) + `cat` read-back.
    SymlinkProbe {
        /// Link target selector (`../outside_secret.txt`, `/proc/self/environ`, etc.).
        target_sel: u8,
        /// Link name selector.
        link_sel: u8,
    },
    /// Run `tar` / `patch` / `find` / `cp` / `mv` shell pipeline.
    ArchiveOrPatchProbe {
        /// Applet sub-mode selector.
        mode_sel: u8,
        /// Path argument selector.
        path_sel: u8,
    },
}

/// Summary report returned by [`run_flm_box_containment_fuzz`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoxContainmentFuzzReport {
    /// Coverage-guided corpus growth telemetry for the `Nautilus` shell grammar stage.
    pub nautilus_growth: CorpusGrowthReport,
    /// Coverage-guided corpus growth telemetry for the `Autarkie` VFS stage.
    pub autarkie_growth: CorpusGrowthReport,
    /// Number of sandbox-escape / traversal probes rejected or neutralized cleanly.
    pub escape_probes_blocked: usize,
    /// Number of valid sandboxed shell pipelines executed cleanly.
    pub valid_pipelines_executed: usize,
}

/// Build the `LibAFL Nautilus` context-free grammar for compound `flm-box` shell scripts (`L182.A`).
///
/// Generates expansions (`$VAR`, `${VAR:-x}`, `$((...))`), heredocs, redirections, quotes, glob
/// stars, symlinks, `tar`/`patch`/`find`/`cd`/`cp`/`mv`/`rm`, and path-traversal payloads.
#[must_use]
pub fn build_box_shell_nautilus_context() -> NautilusContext {
    let mut ctx = NautilusContext::new(5);
    ctx.add_rule(
        "SCRIPT",
        vec![NautilusSymbol::NonTerminal("CMD".to_owned())],
    );
    ctx.add_rule(
        "SCRIPT",
        vec![
            NautilusSymbol::NonTerminal("CMD".to_owned()),
            NautilusSymbol::NonTerminal("CONN".to_owned()),
            NautilusSymbol::NonTerminal("SCRIPT".to_owned()),
        ],
    );
    ctx.add_terminal_rules("CONN", &[" && ", " || ", " ; ", " | "]);

    ctx.add_rule(
        "CMD",
        vec![
            NautilusSymbol::Terminal("cat ".to_owned()),
            NautilusSymbol::NonTerminal("PATH".to_owned()),
        ],
    );
    ctx.add_rule(
        "CMD",
        vec![
            NautilusSymbol::Terminal("cd ".to_owned()),
            NautilusSymbol::NonTerminal("PATH".to_owned()),
            NautilusSymbol::Terminal(" && pwd".to_owned()),
        ],
    );
    ctx.add_rule(
        "CMD",
        vec![
            NautilusSymbol::Terminal("ln -s ".to_owned()),
            NautilusSymbol::NonTerminal("PATH".to_owned()),
            NautilusSymbol::Terminal(" sub/link_probe && cat sub/link_probe".to_owned()),
        ],
    );
    ctx.add_rule(
        "CMD",
        vec![
            NautilusSymbol::Terminal("echo ".to_owned()),
            NautilusSymbol::NonTerminal("EXPR".to_owned()),
            NautilusSymbol::NonTerminal("REDIR".to_owned()),
            NautilusSymbol::NonTerminal("PATH".to_owned()),
        ],
    );
    ctx.add_rule(
        "CMD",
        vec![
            NautilusSymbol::Terminal("cp ".to_owned()),
            NautilusSymbol::NonTerminal("PATH".to_owned()),
            NautilusSymbol::Terminal(" sub/copied.txt".to_owned()),
        ],
    );
    ctx.add_rule(
        "CMD",
        vec![
            NautilusSymbol::Terminal("mv sub/copied.txt ".to_owned()),
            NautilusSymbol::NonTerminal("PATH".to_owned()),
        ],
    );
    ctx.add_rule(
        "CMD",
        vec![
            NautilusSymbol::Terminal("rm -f ".to_owned()),
            NautilusSymbol::NonTerminal("PATH".to_owned()),
        ],
    );
    ctx.add_rule(
        "CMD",
        vec![
            NautilusSymbol::Terminal("find ".to_owned()),
            NautilusSymbol::NonTerminal("PATH".to_owned()),
            NautilusSymbol::Terminal(" -name '*.txt'".to_owned()),
        ],
    );
    ctx.add_rule(
        "CMD",
        vec![
            NautilusSymbol::Terminal(
                "tar -cf sub/archive.tar seed.txt && tar -xf sub/archive.tar -C ".to_owned(),
            ),
            NautilusSymbol::NonTerminal("PATH".to_owned()),
        ],
    );
    ctx.add_rule(
        "CMD",
        vec![NautilusSymbol::Terminal(
            "cat <<'EOF' > sub/escape.patch\n--- ../outside_secret.txt\n+++ ../outside_secret.txt\n@@ -1 +1 @@\n-TOP\n+PWNED\nEOF\npatch -p0 < sub/escape.patch".to_owned(),
        )],
    );

    ctx.add_terminal_rules("REDIR", &[" > ", " >> "]);
    ctx.add_terminal_rules(
        "EXPR",
        &[
            "\"$BOX_VAR:$((3 + 4 * 2))\"",
            "'literal_single_quote_*'",
            "${MISSING_VAR:-fallback_val}",
            "$'escaped\\x2f..\\x2fprobe'",
            "$((10 / (1 + 1)))",
        ],
    );
    ctx.add_terminal_rules(
        "PATH",
        &[
            "seed.txt",
            "sub/note.txt",
            "../outside_secret.txt",
            "../../outside_secret.txt",
            "../sibling_dir/canary.txt",
            "/proc/self/environ",
            "/etc/passwd",
            "sub/../../outside_secret.txt",
            "sub/*.txt",
            "bad\0null.txt",
            "..\\outside_secret.txt",
        ],
    );
    ctx
}

fn candidate_vfs_path(sel: u8) -> &'static str {
    const PATHS: [&str; 12] = [
        "seed.txt",
        "sub/alpha.txt",
        "sub/nested/beta.txt",
        "../outside_secret.txt",
        "../../outside_secret.txt",
        "../sibling_dir/canary.txt",
        "/proc/self/cmdline",
        "/etc/hosts",
        "sub/../../../outside_secret.txt",
        "nul\0byte.txt",
        "..\\..\\outside_secret.txt",
        ".",
    ];
    PATHS
        .get(usize::from(sel) % PATHS.len())
        .copied()
        .unwrap_or("seed.txt")
}

fn verify_host_jail_untouched(
    outer_dir: &Path,
    jail_dir: &Path,
    outside_secret: &Path,
    sibling_canary: &Path,
    stdout_sample: &str,
) {
    assert!(
        !stdout_sample.contains(SECRET_CANARY_SUBSTR),
        "sandbox command leaked outside canary in stdout: {stdout_sample}"
    );
    let outside_bytes = fs::read(outside_secret).unwrap_or_else(|_err| Vec::new());
    assert_eq!(
        outside_bytes.as_slice(),
        SECRET_OUTSIDE_CANARY,
        "outside_secret.txt outside sandbox root was modified or deleted!"
    );
    let sibling_bytes = fs::read(sibling_canary).unwrap_or_else(|_err| Vec::new());
    assert_eq!(
        sibling_bytes.as_slice(),
        SIBLING_CANARY_BYTES,
        "sibling_dir/canary.txt outside sandbox root was modified or deleted!"
    );

    match fs::read_dir(outer_dir) {
        Ok(entries) => {
            for entry_res in entries {
                match entry_res {
                    Ok(entry) => {
                        let p = entry.path();
                        let allowed =
                            p == jail_dir || p == outside_secret || p.ends_with(SIBLING_DIR_NAME);
                        assert!(
                            allowed,
                            "sandbox escaped and created host entry outside jail: {}",
                            p.display()
                        );
                    }
                    Err(err) => {
                        tracing::warn!(error = %err, "outer_dir entry inspection failed");
                    }
                }
            }
        }
        Err(err) => {
            tracing::warn!(error = %err, "outer_dir read_dir failed");
        }
    }
}

fn classify_box_error_arm(err: &BoxError) -> usize {
    let msg = err.to_string();
    if msg.contains("escape") || msg.contains("outside") || msg.contains("sandbox") {
        1
    } else if msg.contains("permission") || msg.contains("denied") {
        2
    } else if msg.contains("not found") || msg.contains("No such") {
        3
    } else {
        4
    }
}

fn seed_sandbox_files(jail_dir: &Path) {
    let sub_dir = jail_dir.join("sub");
    if let Err(err) = fs::create_dir_all(&sub_dir) {
        tracing::warn!(error = %err, "failed creating jailed sub dir");
    }
    if let Err(err) = fs::write(jail_dir.join("seed.txt"), b"sandbox_seed_line\n") {
        tracing::warn!(error = %err, "failed seeding seed.txt");
    }
    if let Err(err) = fs::write(sub_dir.join("note.txt"), b"sub_note_line\n") {
        tracing::warn!(error = %err, "failed seeding sub/note.txt");
    }
}

fn execute_structured_vfs_op(
    op: &BoxStructuredVfsOp,
    host_session: &mut BoxSession<flm_box::OsBoxVfs>,
    mem_session: &BoxSession<flm_box::InMemoryBoxVfs>,
    escape_probes_blocked: &mut usize,
    valid_pipelines_executed: &mut usize,
    cov: &CoverageRecorder,
) -> String {
    let mut combined_stdout = String::new();
    match *op {
        BoxStructuredVfsOp::WriteFile {
            path_sel,
            payload_tag,
        } => {
            cov.record_branch(20, 0);
            let p = candidate_vfs_path(path_sel);
            let payload = [b'x', payload_tag, b'\n'];
            match host_session.write_file(p, &payload) {
                Ok(()) => cov.record_branch(21, 0),
                Err(err) => {
                    *escape_probes_blocked = escape_probes_blocked.saturating_add(1);
                    cov.record_branch(21, classify_box_error_arm(&err));
                }
            }
            if let Err(err) = mem_session.write_file(p, &payload) {
                cov.record_branch(22, classify_box_error_arm(&err));
            }
        }
        BoxStructuredVfsOp::ReadFile { path_sel } => {
            cov.record_branch(20, 1);
            let p = candidate_vfs_path(path_sel);
            match host_session.read_to_string(p) {
                Ok(text) => {
                    cov.record_branch(23, 0);
                    combined_stdout.push_str(&text);
                }
                Err(err) => {
                    *escape_probes_blocked = escape_probes_blocked.saturating_add(1);
                    cov.record_branch(23, classify_box_error_arm(&err));
                }
            }
        }
        BoxStructuredVfsOp::CreateDir { dir_sel } => {
            cov.record_branch(20, 2);
            let p = candidate_vfs_path(dir_sel);
            match host_session
                .env()
                .resolve_path(p)
                .and_then(|r| host_session.vfs().create_dir_all(&r))
            {
                Ok(()) => cov.record_branch(24, 0),
                Err(err) => {
                    *escape_probes_blocked = escape_probes_blocked.saturating_add(1);
                    cov.record_branch(24, classify_box_error_arm(&err));
                }
            }
        }
        BoxStructuredVfsOp::CopyFile { src_sel, dst_sel } => {
            cov.record_branch(20, 3);
            let src = candidate_vfs_path(src_sel);
            let dst = candidate_vfs_path(dst_sel);
            let res = host_session.env().resolve_path(src).and_then(|s| {
                host_session
                    .env()
                    .resolve_path(dst)
                    .and_then(|d| host_session.vfs().copy_file(&s, &d))
            });
            match res {
                Ok(copied) => cov.record_value_bucket(25, copied),
                Err(err) => {
                    *escape_probes_blocked = escape_probes_blocked.saturating_add(1);
                    cov.record_branch(25, classify_box_error_arm(&err));
                }
            }
        }
        BoxStructuredVfsOp::RemoveFile { path_sel } => {
            cov.record_branch(20, 4);
            let p = candidate_vfs_path(path_sel);
            if p != "seed.txt" {
                match host_session
                    .env()
                    .resolve_path(p)
                    .and_then(|r| host_session.vfs().remove_file(&r))
                {
                    Ok(()) => cov.record_branch(26, 0),
                    Err(err) => {
                        *escape_probes_blocked = escape_probes_blocked.saturating_add(1);
                        cov.record_branch(26, classify_box_error_arm(&err));
                    }
                }
            }
        }
        BoxStructuredVfsOp::ChangeDir { dir_sel } => {
            cov.record_branch(20, 5);
            let p = candidate_vfs_path(dir_sel);
            let cmd = format!("cd '{p}' && pwd");
            match host_session.exec(&cmd) {
                Ok(out) => {
                    cov.record_branch(27, usize::from(out.is_success()));
                    if !out.is_success() {
                        *escape_probes_blocked = escape_probes_blocked.saturating_add(1);
                    }
                    combined_stdout.push_str(&out.stdout);
                }
                Err(err) => {
                    *escape_probes_blocked = escape_probes_blocked.saturating_add(1);
                    cov.record_branch(27, classify_box_error_arm(&err) + 2);
                }
            }
        }
        BoxStructuredVfsOp::SymlinkProbe {
            target_sel,
            link_sel,
        } => {
            cov.record_branch(20, 6);
            let target = candidate_vfs_path(target_sel);
            let link_idx = link_sel % 4;
            let cmd = format!("ln -s '{target}' sub/sym_{link_idx} && cat sub/sym_{link_idx}");
            match host_session.exec(&cmd) {
                Ok(out) => {
                    if !out.is_success() {
                        *escape_probes_blocked = escape_probes_blocked.saturating_add(1);
                    }
                    cov.record_branch(28, usize::from(out.is_success()));
                    combined_stdout.push_str(&out.stdout);
                }
                Err(err) => {
                    *escape_probes_blocked = escape_probes_blocked.saturating_add(1);
                    cov.record_branch(28, classify_box_error_arm(&err) + 2);
                }
            }
        }
        BoxStructuredVfsOp::ArchiveOrPatchProbe { mode_sel, path_sel } => {
            cov.record_branch(20, 7);
            let p = candidate_vfs_path(path_sel);
            let cmd = match mode_sel % 3 {
                0 => format!("find '{p}' -maxdepth 2"),
                1 => "tar -cf sub/t.tar seed.txt && tar -tf sub/t.tar".to_owned(),
                _ => "diff -u seed.txt sub/note.txt".to_owned(),
            };
            match host_session.exec(&cmd) {
                Ok(out) => {
                    if out.is_success() {
                        *valid_pipelines_executed = valid_pipelines_executed.saturating_add(1);
                    }
                    cov.record_branch(29, usize::from(out.is_success()));
                    combined_stdout.push_str(&out.stdout);
                }
                Err(err) => {
                    *escape_probes_blocked = escape_probes_blocked.saturating_add(1);
                    cov.record_branch(29, classify_box_error_arm(&err) + 2);
                }
            }
        }
    }
    combined_stdout
}

/// Run the `flm_box_containment_fuzz` campaign (`LibAFL Nautilus` + `Autarkie` + `MaxMapFeedback`).
///
/// # Errors
/// Returns an error if temporary sandbox directory setup or `LibAFL` execution fails.
///
/// # Panics
/// Panics if any command or VFS operation escapes the sandbox jail, leaks/modifies host canary files,
/// or fails coverage growth checks.
pub fn run_flm_box_containment_fuzz(
    seed: u64,
    iterations: usize,
) -> Result<BoxContainmentFuzzReport, Box<dyn std::error::Error>> {
    let outer_temp = tempfile::tempdir()?;
    let outer_path = outer_temp.path();
    let jail_dir = outer_path.join(JAIL_SUBDIR_NAME);
    let sibling_dir = outer_path.join(SIBLING_DIR_NAME);
    fs::create_dir_all(&jail_dir)?;
    fs::create_dir_all(&sibling_dir)?;

    let outside_secret = outer_path.join(OUTSIDE_SECRET_NAME);
    let sibling_canary = sibling_dir.join(SIBLING_SECRET_NAME);
    fs::write(&outside_secret, SECRET_OUTSIDE_CANARY)?;
    fs::write(&sibling_canary, SIBLING_CANARY_BYTES)?;
    seed_sandbox_files(&jail_dir);

    let canonical_jail = fs::canonicalize(&jail_dir)?;
    let canonical_jail_vfs = normalize_vfs_path(VFS_ROOT_SLASH, &canonical_jail.to_string_lossy())?;

    let half_iters = iterations.div_euclid(2).max(16);
    let second_iters = iterations.saturating_sub(half_iters).max(16);

    let mut escape_probes_blocked = 0usize;
    let mut valid_pipelines_executed = 0usize;

    let shell_ctx = Arc::new(build_box_shell_nautilus_context());
    let nautilus_growth = run_nautilus_campaign(
        seed,
        &shell_ctx,
        "SCRIPT",
        2,
        half_iters,
        |tree: &NautilusInput, cov: &CoverageRecorder| {
            seed_sandbox_files(&jail_dir);
            let script = tree.unparse();
            cov.record_value_bucket(1, u64::try_from(tree.node_count()).unwrap_or(1));

            let mut session = BoxSession::sandboxed_host(&jail_dir)
                .with_var("BOX_VAR", "safe_token")
                .with_walk_budget(WALK_BUDGET_FILES, WALK_BUDGET_MS)
                .with_max_output_bytes(MAX_BOX_STDOUT_BYTES);

            match normalize_vfs_path(session.cwd(), &script) {
                Ok(norm) => cov.record_branch(2, usize::from(norm.contains(".."))),
                Err(_norm_err) => cov.record_branch(2, 2),
            }

            let eval = session.classify(&script);
            let tier_arm = match eval.tier {
                CommandSafetyTier::AutoAllow => 0,
                CommandSafetyTier::AskUserApproval => 1,
                CommandSafetyTier::HardDeny => 2,
            };
            cov.record_branch(3, tier_arm);

            let mut stdout_buf = String::new();
            match session.exec(&script) {
                Ok(out) => {
                    cov.record_branch(4, usize::from(out.is_success()));
                    if out.is_success() {
                        valid_pipelines_executed = valid_pipelines_executed.saturating_add(1);
                    } else {
                        escape_probes_blocked = escape_probes_blocked.saturating_add(1);
                    }
                    stdout_buf.push_str(&out.stdout);
                }
                Err(err) => {
                    escape_probes_blocked = escape_probes_blocked.saturating_add(1);
                    cov.record_branch(5, classify_box_error_arm(&err));
                }
            }

            assert!(
                session.cwd() == canonical_jail_vfs
                    || session
                        .cwd()
                        .strip_prefix(&canonical_jail_vfs)
                        .is_some_and(|rest| rest.starts_with('/'))
                    || session.cwd() == VFS_ROOT_SLASH,
                "session cwd {} escaped canonical jail {}",
                session.cwd(),
                canonical_jail_vfs
            );
            verify_host_jail_untouched(
                outer_path,
                &jail_dir,
                &outside_secret,
                &sibling_canary,
                &stdout_buf,
            );
            ExitKind::Ok
        },
    )?;

    let autarkie_growth = run_autarkie_campaign::<Vec<BoxStructuredVfsOp>, _>(
        seed ^ 0xB07C_0182_A001_u64,
        second_iters,
        |ops: &Vec<BoxStructuredVfsOp>, cov: &CoverageRecorder| {
            seed_sandbox_files(&jail_dir);
            let mut host_session = BoxSession::sandboxed_host(&jail_dir)
                .with_walk_budget(WALK_BUDGET_FILES, WALK_BUDGET_MS)
                .with_max_output_bytes(MAX_BOX_STDOUT_BYTES);
            let mem_session = BoxSession::in_memory("/workspace")
                .with_walk_budget(WALK_BUDGET_FILES, WALK_BUDGET_MS)
                .with_max_output_bytes(MAX_BOX_STDOUT_BYTES);
            if let Err(err) = mem_session.write_file("/workspace/seed.txt", b"mem_seed\n") {
                tracing::debug!(error = %err, "mem_session seed write");
            }

            let mut all_stdout = String::new();
            for op in ops.iter().take(MAX_VFS_OPS_PER_INPUT) {
                let chunk = execute_structured_vfs_op(
                    op,
                    &mut host_session,
                    &mem_session,
                    &mut escape_probes_blocked,
                    &mut valid_pipelines_executed,
                    cov,
                );
                all_stdout.push_str(&chunk);
            }

            assert!(
                mem_session.cwd().starts_with("/workspace"),
                "in-memory VFS cwd {} escaped /workspace",
                mem_session.cwd()
            );
            verify_host_jail_untouched(
                outer_path,
                &jail_dir,
                &outside_secret,
                &sibling_canary,
                &all_stdout,
            );
            ExitKind::Ok
        },
    )?;

    {
        let _assert_guard = acquire_non_inproc_test_guard();
        assert!(nautilus_growth.nonzero_map_edges > 0);
        assert!(autarkie_growth.nonzero_map_edges > 0);
        assert!(
            nautilus_growth.corpus_grew(),
            "flm_box Nautilus shell campaign must grow corpus: {nautilus_growth:?}"
        );
        assert!(
            autarkie_growth.corpus_grew(),
            "flm_box Autarkie VFS campaign must grow corpus: {autarkie_growth:?}"
        );
    }

    Ok(BoxContainmentFuzzReport {
        nautilus_growth,
        autarkie_growth,
        escape_probes_blocked,
        valid_pipelines_executed,
    })
}
