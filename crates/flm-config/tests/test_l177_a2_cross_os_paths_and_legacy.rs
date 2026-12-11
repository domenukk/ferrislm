// verification-level: V5
#![forbid(unsafe_code)]
//! Behavioral tests for cross-OS Windows `\\?\UNC\` / `\\?\C:\` verbatim stripping and
//! legacy `~/.config/edge0/agent.toml` fail-loud detection (`L177.A.2`).

use std::{borrow::Cow, fs, path::PathBuf};

use flm_config::{
    ConfigError, ConfigLayer, DEFAULT_LEGACY_CONFIG_RELATIVE_PATH, FsConfigStore,
    LEGACY_EDGE0_USER_CONFIG_PATH,
    security::{normalize_shell_path, strip_windows_verbatim, strip_windows_verbatim_str},
};

#[test]
fn test_reject_legacy_detects_tilde_prefixed_edge0_and_flm_user_configs() {
    let temp = tempfile::tempdir().expect("create tempdir");
    let fake_home = temp.path().join("synthetic_home");
    let primary = temp.path().join("ferrislm_store").join("agent.toml");

    // 1. Clean home + absent primary -> Ok(())
    FsConfigStore::reject_legacy_with_home(ConfigLayer::User, &primary, &fake_home)
        .expect("no legacy files present");

    // 2. Legacy `~/.config/edge0/agent.toml` (constant starts with `~/`) must NOT double-tilde
    assert!(
        LEGACY_EDGE0_USER_CONFIG_PATH.starts_with("~/"),
        "precondition: LEGACY_EDGE0_USER_CONFIG_PATH starts with ~/ ({LEGACY_EDGE0_USER_CONFIG_PATH})"
    );
    let edge0_file = fake_home.join(".config/edge0/agent.toml");
    fs::create_dir_all(edge0_file.parent().expect("edge0 parent")).expect("mkdir edge0");
    fs::write(&edge0_file, "schema_version = 1\n").expect("write legacy edge0 config");

    let err = FsConfigStore::reject_legacy_with_home(ConfigLayer::User, &primary, &fake_home)
        .expect_err("legacy ~/.config/edge0/agent.toml must fail loud when primary is absent");
    match err {
        ConfigError::LegacyPathFound {
            old_path,
            new_path,
            mv_command,
        } => {
            assert_eq!(old_path, edge0_file.display().to_string());
            assert!(
                !old_path.contains("~/~"),
                "legacy path must never produce doubled tilde: {old_path}"
            );
            assert_eq!(new_path, primary.display().to_string());
            assert_eq!(mv_command, "mv ~/.config/edge0 ~/.config/ferrislm");
        }
        other => panic!("expected LegacyPathFound, got {other:?}"),
    }

    // 3. Once primary exists, legacy check succeeds without dual-read error
    fs::create_dir_all(primary.parent().expect("primary parent")).expect("mkdir primary");
    fs::write(&primary, "schema_version = 1\n").expect("write primary config");
    FsConfigStore::reject_legacy_with_home(ConfigLayer::User, &primary, &fake_home)
        .expect("populated primary supersedes legacy directory");

    // 4. Relative `.config/flm/agent.toml` (no leading `~/`) also fails loud when primary is absent
    fs::remove_file(&primary).expect("remove primary");
    fs::remove_file(&edge0_file).expect("remove edge0 legacy");
    let flm_legacy_file = fake_home.join(DEFAULT_LEGACY_CONFIG_RELATIVE_PATH);
    fs::create_dir_all(flm_legacy_file.parent().expect("flm legacy parent"))
        .expect("mkdir flm legacy");
    fs::write(&flm_legacy_file, "schema_version = 1\n").expect("write flm legacy");

    let flm_err = FsConfigStore::reject_legacy_with_home(ConfigLayer::User, &primary, &fake_home)
        .expect_err("legacy ~/.config/flm/agent.toml must fail loud");
    match flm_err {
        ConfigError::LegacyPathFound {
            old_path,
            mv_command,
            ..
        } => {
            assert_eq!(old_path, flm_legacy_file.display().to_string());
            assert_eq!(mv_command, "mv ~/.config/flm ~/.config/ferrislm");
        }
        other => panic!("expected LegacyPathFound for .config/flm, got {other:?}"),
    }
}

#[test]
fn test_strip_windows_verbatim_unc_wsl_and_drive_paths() {
    // Verbatim UNC (WSL + SMB) rewrites `\\?\UNC\<server>\<share>\...` -> `\\<server>\<share>\...`
    assert_eq!(
        strip_windows_verbatim_str(r"\\?\UNC\wsl.localhost\Ubuntu\root\ferrislm"),
        Cow::<str>::Owned(r"\\wsl.localhost\Ubuntu\root\ferrislm".to_owned())
    );
    assert_eq!(
        strip_windows_verbatim_str(r"\\?\unc\fileserver\teamshare\models\qwen"),
        Cow::<str>::Owned(r"\\fileserver\teamshare\models\qwen".to_owned())
    );
    assert_eq!(
        strip_windows_verbatim_str("//?/UNC/fileserver/teamshare/models"),
        Cow::<str>::Owned("//fileserver/teamshare/models".to_owned())
    );
    assert_eq!(
        strip_windows_verbatim(PathBuf::from(r"\\?\UNC\wsl.localhost\Ubuntu\root\repo")),
        PathBuf::from(r"\\wsl.localhost\Ubuntu\root\repo")
    );
    assert_eq!(
        normalize_shell_path(r"  \\?\UNC\wsl.localhost\Ubuntu\root\repo  "),
        PathBuf::from(r"\\wsl.localhost\Ubuntu\root\repo")
    );

    // Verbatim drive letter (`\\?\C:\...`) strips zero-copy to `C:\...`
    let drive_stripped = strip_windows_verbatim_str(r"\\?\C:\Users\test\Projects\flm");
    assert!(matches!(drive_stripped, Cow::Borrowed(_)));
    assert_eq!(drive_stripped, r"C:\Users\test\Projects\flm");
    assert_eq!(
        strip_windows_verbatim(PathBuf::from(r"\\?\D:\Models")),
        PathBuf::from(r"D:\Models")
    );

    // Device pipes, volume GUIDs, already-clean UNC paths, and POSIX paths remain untouched
    assert_eq!(
        strip_windows_verbatim_str(r"\\.\pipe\flm-daemon"),
        Cow::Borrowed(r"\\.\pipe\flm-daemon")
    );
    assert_eq!(
        strip_windows_verbatim_str(r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\"),
        Cow::Borrowed(r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\")
    );
    assert_eq!(
        strip_windows_verbatim_str(r"\\wsl.localhost\Ubuntu\root\repo"),
        Cow::Borrowed(r"\\wsl.localhost\Ubuntu\root\repo")
    );
    assert_eq!(
        strip_windows_verbatim_str("/workspace/crates/flm-config"),
        Cow::Borrowed("/workspace/crates/flm-config")
    );
}
