// verification-level: V2
//! Gate R tests for `L164.A.4`: [`WorkspaceContext::resolve`] follows host symlinks and rejects
//! escapes, [`HostFsVfs::write_bytes`] refuses a planted final-component symlink, and the
//! restricted shell confines a caller-supplied `cwd` even without a bound workspace context.
#![cfg(unix)]

use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_agent::sandbox::{
    BoxVfs, HostFsVfs, InMemoryBoxVfs, RelativePathBuf, SandboxEscape, WorkspaceContext,
    WorkspaceRoot,
};

const FIXTURE_SEED: u64 = 0x1640_A004_5711_E5CA;
const ESCAPE_LINK: &str = "escape";
const INNER_LINK: &str = "inner_link";
const REAL_DIR: &str = "real";
const NEW_FILE: &str = "new.txt";
const FINAL_LINK: &str = "final_link.txt";
const OUTSIDE_TARGET: &str = "outside_target.txt";
const MEMORY_ROOT: &str = "/memory-workspace";
const MEMORY_SUBDIR: &str = "nested";
const WORKSPACE_ID: &str = "memory";

fn seeded_payload() -> String {
    format!(
        "payload-{:016x}",
        RomuDuoJrRand::with_seed(FIXTURE_SEED).next()
    )
}

struct Fixture {
    _workspace: tempfile::TempDir,
    _outside: tempfile::TempDir,
    root: PathBuf,
    outside: PathBuf,
}

fn fixture() -> Result<Fixture, Box<dyn Error>> {
    let workspace = tempfile::tempdir()?;
    let outside_dir = tempfile::tempdir()?;
    let root = workspace.path().canonicalize()?;
    let outside = outside_dir.path().canonicalize()?;
    fs::create_dir(root.join(REAL_DIR))?;
    std::os::unix::fs::symlink(&outside, root.join(ESCAPE_LINK))?;
    std::os::unix::fs::symlink(root.join(REAL_DIR), root.join(INNER_LINK))?;
    Ok(Fixture {
        _workspace: workspace,
        _outside: outside_dir,
        root,
        outside,
    })
}

#[test]
fn test_resolve_rejects_symlink_escape_for_new_and_existing_targets() -> Result<(), Box<dyn Error>>
{
    let fx = fixture()?;
    fs::write(fx.outside.join(OUTSIDE_TARGET), seeded_payload())?;
    let ctx = WorkspaceContext::new(&fx.root)?;

    for target in [
        Path::new(ESCAPE_LINK).join(NEW_FILE),
        Path::new(ESCAPE_LINK).join(OUTSIDE_TARGET),
        PathBuf::from(ESCAPE_LINK),
        fx.root.join(ESCAPE_LINK).join(NEW_FILE),
    ] {
        match ctx.resolve(&target) {
            Err(SandboxEscape::EscapeDetected { .. }) => {}
            other => panic!(
                "'{}' must be rejected as an escape, got {other:?}",
                target.display()
            ),
        }
        match ctx.resolve_relative(&target) {
            Err(SandboxEscape::EscapeDetected { .. }) => {}
            other => panic!(
                "resolve_relative('{}') must reject, got {other:?}",
                target.display()
            ),
        }
    }
    Ok(())
}

#[test]
fn test_resolve_follows_internal_symlinks_to_canonical_paths() -> Result<(), Box<dyn Error>> {
    let fx = fixture()?;
    let ctx = WorkspaceContext::new(&fx.root)?;
    let resolved = ctx.resolve(Path::new(INNER_LINK).join(NEW_FILE))?;
    assert_eq!(resolved, fx.root.join(REAL_DIR).join(NEW_FILE));
    let (rel, abs) = ctx.resolve_relative(&Path::new(INNER_LINK).join(NEW_FILE))?;
    assert_eq!(rel.as_str(), format!("{INNER_LINK}/{NEW_FILE}"));
    assert_eq!(abs, resolved);
    Ok(())
}

#[test]
fn test_host_write_bytes_refuses_final_component_symlink() -> Result<(), Box<dyn Error>> {
    let fx = fixture()?;
    let outside_target = fx.outside.join(OUTSIDE_TARGET);
    let original = seeded_payload();
    fs::write(&outside_target, &original)?;
    let link = fx.root.join(FINAL_LINK);
    std::os::unix::fs::symlink(&outside_target, &link)?;

    let write = HostFsVfs.write_bytes(&link, b"overwritten-through-link");
    assert!(
        write.is_err(),
        "write through a final symlink must fail, got {write:?}"
    );
    assert_eq!(fs::read_to_string(&outside_target)?, original);

    let regular = fx.root.join(NEW_FILE);
    HostFsVfs.write_bytes(&regular, original.as_bytes())?;
    assert_eq!(fs::read_to_string(&regular)?, original);
    Ok(())
}

#[test]
fn test_in_memory_vfs_keeps_lexical_confinement() -> Result<(), Box<dyn Error>> {
    let root = PathBuf::from(MEMORY_ROOT);
    let vfs = InMemoryBoxVfs::new(root.clone());
    let ctx = WorkspaceContext::with_vfs(
        WorkspaceRoot::from_canonical_path(WORKSPACE_ID, root.clone()),
        RelativePathBuf::root(),
        Arc::new(vfs),
    );
    assert_eq!(
        ctx.resolve(Path::new(MEMORY_SUBDIR).join(NEW_FILE))?,
        root.join(MEMORY_SUBDIR).join(NEW_FILE)
    );
    match ctx.resolve(Path::new("..").join(NEW_FILE)) {
        Err(SandboxEscape::EscapeDetected { .. }) => {}
        other => panic!("lexical traversal must still be rejected, got {other:?}"),
    }
    Ok(())
}

#[cfg(all(feature = "tool-shell", target_os = "linux"))]
mod shell_cwd {
    use flm_agent::{
        AgentConfig,
        config::SessionExecutionMode,
        names::{ARG_COMMAND, ARG_CWD},
        tool::{Tool, ToolError},
        tools::ShellTool,
    };
    use serde_json::json;

    use super::{ESCAPE_LINK, Error, fixture};

    const PWD_COMMAND: &str = "pwd";

    fn restricted_config(app_local_root: &std::path::Path) -> AgentConfig {
        let mut config = AgentConfig::default();
        config.shell.full_shell = false;
        config.shell.use_internal_shell = false;
        config.shell.termux_bridge_enabled = false;
        config.sandbox.app_local_root = app_local_root.to_string_lossy().into_owned();
        config
    }

    #[tokio::test]
    async fn test_shell_cwd_outside_default_root_is_rejected_without_workspace_context()
    -> Result<(), Box<dyn Error>> {
        let fx = fixture()?;
        let shell = ShellTool::new(restricted_config(&fx.root))
            .with_execution_mode(SessionExecutionMode::Yolo);
        assert!(
            shell.workspace_root().is_none(),
            "fixture: no workspace context bound"
        );

        let outside = fx.outside.to_string_lossy().into_owned();
        let res = shell
            .execute(&json!({ ARG_COMMAND: PWD_COMMAND, ARG_CWD: outside }))
            .await;
        assert!(
            matches!(res, Err(ToolError::PermissionDenied { .. })),
            "absolute cwd outside the default root must be denied, got {res:?}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_shell_cwd_symlink_escape_is_rejected_with_workspace_context()
    -> Result<(), Box<dyn Error>> {
        let fx = fixture()?;
        let shell = ShellTool::new(restricted_config(&fx.root))
            .with_execution_mode(SessionExecutionMode::Yolo)
            .with_workspace_root(&fx.root);

        let res = shell
            .execute(&json!({ ARG_COMMAND: PWD_COMMAND, ARG_CWD: ESCAPE_LINK }))
            .await;
        assert!(
            matches!(res, Err(ToolError::PermissionDenied { .. })),
            "cwd through an escaping symlink must be denied, got {res:?}"
        );
        Ok(())
    }
}
