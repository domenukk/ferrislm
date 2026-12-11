// verification-level: V5
//! Integration tests for `L126.D.1`:
//! 1. `IosSecurityScopedVfs` real host directory persistence (`std::fs` / `OsBoxVfs` delegation) and security-scope lease enforcement.
//! 2. `applet_free`, `applet_uptime`, `applet_df`, and `applet_lsof` live `/proc` and `statvfs` host telemetry on Linux/Unix.
#![cfg(test)]

#[cfg(target_os = "linux")]
use flm_box::{BoxEnv, InMemoryBoxVfs, execute_pipeline};
use flm_box::{BoxError, BoxVfs, IosSecurityScopedVfs, VfsNodeKind};

#[test]
fn test_ios_security_scoped_vfs_persists_to_host_disk_and_enforces_lease() -> Result<(), BoxError> {
    let tmp = tempfile::tempdir().map_err(|err| BoxError::IoError {
        path: "tempdir".to_owned(),
        detail: err.to_string(),
    })?;
    let host_root_str = tmp.path().to_string_lossy().into_owned();

    // 1. Construct IosSecurityScopedVfs backed by a real host directory
    let vfs = IosSecurityScopedVfs::new(
        "group.ai.ferrislm.container",
        "security-scoped-bookmark-v1",
        &host_root_str,
    );
    assert!(vfs.is_host_backed());
    assert_eq!(vfs.host_root_path(), Some(tmp.path()));

    // Write via BoxVfs::write_file and verify real file exists on disk via std::fs
    vfs.write_file("docs/architecture.md", b"# Security Scoped Persistence\n")?;
    let on_disk_arch =
        std::fs::read_to_string(tmp.path().join("docs/architecture.md")).map_err(|err| {
            BoxError::IoError {
                path: "docs/architecture.md".to_owned(),
                detail: err.to_string(),
            }
        })?;
    assert_eq!(on_disk_arch, "# Security Scoped Persistence\n");

    // Write via /workspace prefix translation and verify on disk
    vfs.write_file("/workspace/config.json", b"{\"persisted\":true}\n")?;
    let on_disk_cfg = std::fs::read_to_string(tmp.path().join("config.json")).map_err(|err| {
        BoxError::IoError {
            path: "config.json".to_owned(),
            detail: err.to_string(),
        }
    })?;
    assert_eq!(on_disk_cfg, "{\"persisted\":true}\n");

    // 2. Construct a fresh IosSecurityScopedVfs instance over the same directory and verify persistence across instances
    let vfs_reopened = IosSecurityScopedVfs::new(
        "group.ai.ferrislm.container",
        "security-scoped-bookmark-v2",
        &host_root_str,
    );
    assert_eq!(
        vfs_reopened.read_to_string("docs/architecture.md")?,
        "# Security Scoped Persistence\n"
    );
    assert_eq!(
        vfs_reopened.read_to_string("config.json")?,
        "{\"persisted\":true}\n"
    );
    let entries = vfs_reopened.list_dir(vfs_reopened.root_path())?;
    assert!(
        entries
            .iter()
            .any(|e| e.name == "config.json" && e.kind == VfsNodeKind::File)
    );
    assert!(
        entries
            .iter()
            .any(|e| e.name == "docs" && e.kind == VfsNodeKind::Directory)
    );

    // Rename and remove on disk
    vfs_reopened.rename_path("config.json", "config.bak.json")?;
    assert!(!tmp.path().join("config.json").exists());
    assert!(tmp.path().join("config.bak.json").exists());

    let snap = vfs_reopened.snapshot_files()?;
    assert!(snap.keys().any(|k| k.ends_with("/config.bak.json")));

    // 3. Revoking security-scoped lease blocks all operations even when backed by disk
    vfs_reopened.set_security_scope_active(false)?;
    assert!(!vfs_reopened.exists("config.bak.json"));
    assert!(matches!(
        vfs_reopened.read_file("config.bak.json"),
        Err(BoxError::PermissionDenied { .. })
    ));
    assert!(matches!(
        vfs_reopened.write_file("blocked.txt", b"no"),
        Err(BoxError::PermissionDenied { .. })
    ));

    // Re-activating lease restores access
    vfs_reopened.set_security_scope_active(true)?;
    assert!(vfs_reopened.exists("config.bak.json"));
    vfs_reopened.remove_file("config.bak.json")?;
    assert!(!tmp.path().join("config.bak.json").exists());

    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn test_sys_applets_read_real_proc_meminfo_uptime_mounts_and_fd() -> Result<(), BoxError> {
    let vfs = InMemoryBoxVfs::new("/workspace");
    let mut env = BoxEnv::new("/workspace");

    // 1. `free` reads real `/proc/meminfo` MemTotal on Linux DesktopSandbox
    let proc_meminfo =
        std::fs::read_to_string("/proc/meminfo").map_err(|err| BoxError::IoError {
            path: "/proc/meminfo".to_owned(),
            detail: err.to_string(),
        })?;
    let expected_total_kib = proc_meminfo
        .lines()
        .find_map(|l| l.strip_prefix("MemTotal:"))
        .and_then(|rest| rest.split_whitespace().next())
        .ok_or_else(|| BoxError::IoError {
            path: "/proc/meminfo".to_owned(),
            detail: "missing MemTotal in /proc/meminfo".to_owned(),
        })?;

    let free_kib_out = execute_pipeline("free", &vfs, &mut env)?;
    assert!(
        free_kib_out.stdout.contains(expected_total_kib),
        "expected free output to contain real /proc/meminfo MemTotal '{expected_total_kib}', got:\n{}",
        free_kib_out.stdout
    );

    // 2. `uptime` reads real `/proc/uptime` and `/proc/loadavg`
    let uptime_out = execute_pipeline("uptime", &vfs, &mut env)?;
    assert!(
        uptime_out.stdout.contains("s),  1 user,  load average:"),
        "expected uptime to include real /proc/uptime seconds and /proc/loadavg, got: {}",
        uptime_out.stdout
    );

    // 3. `df -k` and `df -h` report real statvfs capacity and `/proc/mounts` root entry instead of hardcoded 100G/12G/88G
    let df_out = execute_pipeline("df -h", &vfs, &mut env)?;
    assert!(df_out.stdout.contains("/workspace"));
    assert!(
        !df_out.stdout.contains("100G   12G   88G  12%"),
        "expected df -h to query real host statvfs rather than static 100G/12G/88G fallback, got:\n{}",
        df_out.stdout
    );

    // 4. `lsof` (in UnsandboxedHost mode) reads `/proc/self/fd` and reports open files in the current process
    let tmp_file = tempfile::NamedTempFile::new().map_err(|err| BoxError::IoError {
        path: "NamedTempFile".to_owned(),
        detail: err.to_string(),
    })?;
    let tmp_file_path = tmp_file.path().to_string_lossy().into_owned();
    let mut host_env = env.with_sandboxed(false);
    let lsof_out = execute_pipeline("lsof", &vfs, &mut host_env)?;
    let pid_str = std::process::id().to_string();
    assert!(
        lsof_out.stdout.contains(&pid_str) && lsof_out.stdout.contains(&tmp_file_path),
        "expected lsof to list open NamedTempFile '{}' under PID {}, got:\n{}",
        tmp_file_path,
        pid_str,
        lsof_out.stdout
    );

    Ok(())
}
