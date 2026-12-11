// verification-level: V5
#![forbid(unsafe_code)]
//! Behavioral tests for Windows `\\?\UNC\` and `\\?\C:\` verbatim path normalization in `flm-box` (`L177.A.2`).

use flm_box::{
    BoxEnv, BoxError, normalize_vfs_path,
    vfs::{is_windows_drive_prefix, strip_windows_verbatim_prefix},
};

#[test]
fn test_box_vfs_normalizes_windows_verbatim_unc_and_wsl_shares() -> Result<(), BoxError> {
    assert_eq!(
        strip_windows_verbatim_prefix(r"\\?\UNC\wsl.localhost\Ubuntu\workspace\Cargo.toml"),
        r"\UNC\wsl.localhost\Ubuntu\workspace\Cargo.toml"
    );
    assert_eq!(
        strip_windows_verbatim_prefix("//?/UNC/smb-server/builds/out.tar"),
        "/UNC/smb-server/builds/out.tar"
    );
    assert!(!is_windows_drive_prefix(strip_windows_verbatim_prefix(
        r"\\?\UNC\wsl.localhost\Ubuntu"
    )));

    // Never corrupts into `/?/UNC/...` or joins relative to `/workspace`
    let wsl_norm = normalize_vfs_path(
        "/workspace",
        r"\\?\UNC\wsl.localhost\Ubuntu\projects\ferrislm\src\lib.rs",
    )?;
    assert_eq!(
        wsl_norm,
        "/UNC/wsl.localhost/Ubuntu/projects/ferrislm/src/lib.rs"
    );
    assert!(!wsl_norm.contains("/?/"));

    // Case-insensitive `\\?\unc\...` canonicalizes leading segment to `/UNC/...`
    assert_eq!(
        normalize_vfs_path("/workspace", r"\\?\unc\nas01\datasets\train.jsonl")?,
        "/UNC/nas01/datasets/train.jsonl"
    );
    assert_eq!(
        normalize_vfs_path("/workspace", "//?/UNC/nas01/datasets/train.jsonl")?,
        "/UNC/nas01/datasets/train.jsonl"
    );

    // Relative resolution against a `\\?\UNC\...` working directory
    let env = BoxEnv::new(r"\\?\UNC\wsl.localhost\Ubuntu\projects\ferrislm\crates\flm-box");
    assert_eq!(
        env.cwd,
        "/UNC/wsl.localhost/Ubuntu/projects/ferrislm/crates/flm-box"
    );
    assert_eq!(
        env.resolve_path(r"..\flm-config\src\store.rs")?,
        "/UNC/wsl.localhost/Ubuntu/projects/ferrislm/crates/flm-config/src/store.rs"
    );

    // Traversal escaping above `/` must still fail closed with `BoxError::InvalidPath`
    let escape_err = normalize_vfs_path("/workspace", r"\\?\UNC\wsl.localhost\Ubuntu\..\..\..\..")
        .expect_err("traversal above VFS root must fail");
    assert!(matches!(escape_err, BoxError::InvalidPath { .. }));

    // Standard POSIX double-slash paths remain `/workspace/...`
    assert_eq!(
        normalize_vfs_path("/", "//workspace/src/main.rs")?,
        "/workspace/src/main.rs"
    );
    Ok(())
}
