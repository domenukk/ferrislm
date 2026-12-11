// verification-level: V5
//! Integration tests for the sandboxed multi-root workspace service.
#![cfg(test)]

use std::{fs, path::Path};

use flm_chat::workspace::{
    DEFAULT_READ_MAX_BYTES, MIME_APPLICATION_OCTET_STREAM, MIME_INODE_DIRECTORY,
    SANDBOX_WORKSPACE_ROOT_ID, VcsMetadataDir, WorkspaceError, WorkspaceService, derive_root_id,
    is_vcs_metadata_dir,
};
use flm_config::workspace::{WorkspaceRootAccess, WorkspaceRootKind, WorkspaceRootsConfig};

fn service_in(dir: &Path) -> WorkspaceService {
    WorkspaceService::for_store_dir(dir).expect("workspace service")
}

#[test]
fn roots_always_include_writable_sandbox_first() {
    let dir = tempfile::tempdir().expect("tempdir");
    let service = service_in(dir.path());
    let roots = service.roots().expect("roots");
    assert_eq!(roots.len(), 1);
    let sandbox = roots.first().expect("sandbox root");
    assert_eq!(sandbox.id, SANDBOX_WORKSPACE_ROOT_ID);
    assert_eq!(sandbox.kind, WorkspaceRootKind::SandboxWorkspace);
    assert_eq!(sandbox.access, WorkspaceRootAccess::NativeFs);
    assert!(sandbox.writable);
    assert!(Path::new(&sandbox.path_or_uri).is_dir());
    assert_eq!(Path::new(&sandbox.path_or_uri), service.sandbox_root());
}

#[test]
fn write_list_read_delete_round_trip_in_sandbox() {
    let dir = tempfile::tempdir().expect("tempdir");
    let service = service_in(dir.path());

    let created = service
        .mkdir(SANDBOX_WORKSPACE_ROOT_ID, "notes")
        .expect("mkdir");
    assert!(created.is_dir);
    assert_eq!(created.rel_path, "notes");
    assert_eq!(created.mime, MIME_INODE_DIRECTORY);

    let written = service
        .write_file(SANDBOX_WORKSPACE_ROOT_ID, "/notes/hello.md", "# hi\n")
        .expect("write");
    assert_eq!(written.rel_path, "notes/hello.md");
    assert_eq!(written.name, "hello.md");
    assert_eq!(written.size_bytes, 5);
    assert_eq!(written.mime, "text/markdown");
    assert!(written.modified_at_ms.is_some());

    let root_listing = service
        .list_dir(SANDBOX_WORKSPACE_ROOT_ID, "")
        .expect("list root");
    assert_eq!(root_listing.len(), 1);
    assert_eq!(root_listing.first().map(|e| e.name.as_str()), Some("notes"));

    let notes_listing = service
        .list_dir(SANDBOX_WORKSPACE_ROOT_ID, "notes/")
        .expect("list notes");
    assert_eq!(notes_listing.len(), 1);

    let content = service
        .read_file(SANDBOX_WORKSPACE_ROOT_ID, "notes/hello.md", None)
        .expect("read");
    assert_eq!(content.text.as_deref(), Some("# hi\n"));
    assert!(content.bytes_base64.is_none());
    assert!(!content.truncated);
    assert_eq!(content.mime, "text/markdown");

    service
        .delete(SANDBOX_WORKSPACE_ROOT_ID, "notes")
        .expect("delete dir");
    let err = service
        .read_file(SANDBOX_WORKSPACE_ROOT_ID, "notes/hello.md", None)
        .expect_err("deleted");
    assert!(matches!(err, WorkspaceError::NotFound { .. }), "{err:?}");
}

#[test]
fn binary_files_are_base64_and_truncation_is_reported() {
    let dir = tempfile::tempdir().expect("tempdir");
    let service = service_in(dir.path());
    let bytes: Vec<u8> = (0..=255u8).collect();
    fs::write(service.sandbox_root().join("blob.bin"), &bytes).expect("write blob");

    let full = service
        .read_file(SANDBOX_WORKSPACE_ROOT_ID, "blob.bin", None)
        .expect("read");
    assert!(full.text.is_none());
    assert_eq!(full.mime, MIME_APPLICATION_OCTET_STREAM);
    assert!(!full.truncated);
    let decoded = full.bytes_base64.expect("base64 payload");
    assert_ne!(decoded, "");

    let capped = service
        .read_file(SANDBOX_WORKSPACE_ROOT_ID, "blob.bin", Some(16))
        .expect("capped read");
    assert!(capped.truncated);

    let text_cap = service
        .write_file(SANDBOX_WORKSPACE_ROOT_ID, "big.txt", "abcdefgh")
        .and_then(|_entry| service.read_file(SANDBOX_WORKSPACE_ROOT_ID, "big.txt", Some(4)))
        .expect("capped text read");
    assert_eq!(text_cap.text.as_deref(), Some("abcd"));
    assert!(text_cap.truncated);
    const { assert!(DEFAULT_READ_MAX_BYTES > 4) };
}

#[test]
fn traversal_and_symlink_escapes_are_typed_errors() {
    let dir = tempfile::tempdir().expect("tempdir");
    let service = service_in(dir.path());
    let outside = dir.path().join("outside.txt");
    fs::write(&outside, "secret").expect("write outside");

    let err = service
        .read_file(SANDBOX_WORKSPACE_ROOT_ID, "../outside.txt", None)
        .expect_err("traversal must fail");
    assert!(matches!(err, WorkspaceError::PathEscape { .. }), "{err:?}");

    let err = service
        .list_dir(SANDBOX_WORKSPACE_ROOT_ID, "..")
        .expect_err("traversal list must fail");
    assert!(matches!(err, WorkspaceError::PathEscape { .. }), "{err:?}");

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside, service.sandbox_root().join("link.txt"))
            .expect("symlink");
        let err = service
            .read_file(SANDBOX_WORKSPACE_ROOT_ID, "link.txt", None)
            .expect_err("symlink escape must fail");
        assert!(matches!(err, WorkspaceError::PathEscape { .. }), "{err:?}");
        let err = service
            .write_file(SANDBOX_WORKSPACE_ROOT_ID, "link.txt", "x")
            .expect_err("symlink write must fail");
        assert!(matches!(err, WorkspaceError::PathEscape { .. }), "{err:?}");
        assert_eq!(
            fs::read_to_string(&outside).expect("outside intact"),
            "secret"
        );
    }

    let err = service
        .read_file(SANDBOX_WORKSPACE_ROOT_ID, "bad\0name", None)
        .expect_err("NUL must fail");
    assert!(matches!(err, WorkspaceError::InvalidPath { .. }), "{err:?}");

    let err = service
        .delete(SANDBOX_WORKSPACE_ROOT_ID, "/")
        .expect_err("root delete must fail");
    assert!(matches!(err, WorkspaceError::InvalidPath { .. }), "{err:?}");
}

#[test]
fn user_granted_roots_register_persist_and_are_sandboxed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let granted = tempfile::tempdir().expect("granted dir");
    fs::write(granted.path().join("a.txt"), "A").expect("write a");
    let service = service_in(dir.path());

    let root = service
        .register_root(
            WorkspaceRootKind::UserGrantedFolder,
            &granted.path().display().to_string(),
            "  Granted  ",
            true,
        )
        .expect("register");
    assert_eq!(root.kind, WorkspaceRootKind::UserGrantedFolder);
    assert_eq!(root.display_name, "Granted");
    assert!(root.writable);
    let canonical = flm_config::security::canonicalize_clean(granted.path()).expect("canonical");
    assert_eq!(
        root.id,
        derive_root_id(
            WorkspaceRootKind::UserGrantedFolder,
            &canonical.display().to_string()
        )
    );

    let again = service
        .register_root(
            WorkspaceRootKind::UserGrantedFolder,
            &granted.path().display().to_string(),
            "Granted",
            true,
        )
        .expect("re-register");
    assert_eq!(again.id, root.id);
    assert_eq!(service.roots().expect("roots").len(), 2);

    let persisted =
        WorkspaceRootsConfig::load(&WorkspaceRootsConfig::path_in(dir.path())).expect("registry");
    assert_eq!(persisted.roots.len(), 1);

    let listing = service.list_dir(&root.id, "").expect("list granted");
    assert_eq!(listing.first().map(|e| e.name.as_str()), Some("a.txt"));
    let err = service
        .read_file(&root.id, "../", None)
        .expect_err("escape from granted root");
    assert!(matches!(err, WorkspaceError::PathEscape { .. }), "{err:?}");

    let read_only = service
        .register_root(
            WorkspaceRootKind::UserGrantedFolder,
            &granted.path().display().to_string(),
            "Granted",
            false,
        )
        .expect("register read-only");
    assert!(!read_only.writable);
    let err = service
        .write_file(&read_only.id, "b.txt", "B")
        .expect_err("read-only write");
    assert!(
        matches!(err, WorkspaceError::RootReadOnly { .. }),
        "{err:?}"
    );

    service.unregister_root(&root.id).expect("unregister");
    assert_eq!(service.roots().expect("roots").len(), 1);
    let err = service
        .list_dir(&root.id, "")
        .expect_err("unregistered root");
    assert!(
        matches!(err, WorkspaceError::RootNotFound { .. }),
        "{err:?}"
    );
}

#[test]
fn invalid_roots_and_platform_trees_are_rejected_or_not_walkable() {
    let dir = tempfile::tempdir().expect("tempdir");
    let service = service_in(dir.path());

    let err = service
        .register_root(
            WorkspaceRootKind::UserGrantedFolder,
            &dir.path().join("does-not-exist").display().to_string(),
            "Missing",
            true,
        )
        .expect_err("missing dir");
    assert!(matches!(err, WorkspaceError::InvalidRoot { .. }), "{err:?}");

    let err = service
        .register_root(
            WorkspaceRootKind::SandboxWorkspace,
            &dir.path().display().to_string(),
            "Sandbox",
            true,
        )
        .expect_err("implicit sandbox");
    assert!(matches!(err, WorkspaceError::InvalidRoot { .. }), "{err:?}");

    let err = service
        .register_root(
            WorkspaceRootKind::UserGrantedFolder,
            &service.sandbox_root().display().to_string(),
            "Dup",
            true,
        )
        .expect_err("sandbox path duplicate");
    assert!(matches!(err, WorkspaceError::InvalidRoot { .. }), "{err:?}");

    let tree = service
        .register_root(
            WorkspaceRootKind::ExternalStorage,
            "content://com.android.externalstorage.documents/tree/1234-5678%3A",
            "SD card",
            true,
        )
        .expect("register SAF tree");
    assert_eq!(tree.access, WorkspaceRootAccess::PlatformDocumentTree);
    let err = service
        .list_dir(&tree.id, "")
        .expect_err("SAF tree not walkable");
    assert!(
        matches!(err, WorkspaceError::RootNotWalkable { .. }),
        "{err:?}"
    );

    let err = service.list_dir("nope", "").expect_err("unknown root");
    assert!(
        matches!(err, WorkspaceError::RootNotFound { .. }),
        "{err:?}"
    );

    let err = service
        .mkdir(SANDBOX_WORKSPACE_ROOT_ID, "")
        .expect_err("empty mkdir");
    assert!(matches!(err, WorkspaceError::InvalidPath { .. }), "{err:?}");
    service
        .mkdir(SANDBOX_WORKSPACE_ROOT_ID, "dup")
        .expect("mkdir");
    let err = service
        .mkdir(SANDBOX_WORKSPACE_ROOT_ID, "dup")
        .expect_err("duplicate mkdir");
    assert!(
        matches!(err, WorkspaceError::AlreadyExists { .. }),
        "{err:?}"
    );
    let err = service
        .write_file(SANDBOX_WORKSPACE_ROOT_ID, "dup", "x")
        .expect_err("write onto dir");
    assert!(matches!(err, WorkspaceError::NotAFile { .. }), "{err:?}");
    let err = service
        .list_dir(SANDBOX_WORKSPACE_ROOT_ID, "missing")
        .expect_err("list missing");
    assert!(matches!(err, WorkspaceError::NotFound { .. }), "{err:?}");
}

#[test]
fn listings_hide_vcs_metadata_but_keep_other_dotfiles() {
    let dir = tempfile::tempdir().expect("tempdir");
    let service = service_in(dir.path());
    let sandbox = service.sandbox_root().to_path_buf();
    for vcs in VcsMetadataDir::ALL {
        assert!(is_vcs_metadata_dir(vcs.dir_name()), "{vcs:?}");
        fs::create_dir_all(sandbox.join(vcs.dir_name()).join("store")).expect("vcs dir");
    }
    fs::write(sandbox.join(".gitignore"), "target/\n").expect("dotfile");
    fs::write(sandbox.join("main.rs"), "fn main() {}\n").expect("file");
    assert!(!is_vcs_metadata_dir(".gitignore"));
    assert!(!is_vcs_metadata_dir("git"));

    let names: Vec<String> = service
        .list_dir(SANDBOX_WORKSPACE_ROOT_ID, "")
        .expect("list root")
        .into_iter()
        .map(|entry| entry.name)
        .collect();
    assert_eq!(names, vec![".gitignore".to_owned(), "main.rs".to_owned()]);

    // Hidden from listings only; direct access inside the store still resolves.
    let nested = service
        .list_dir(
            SANDBOX_WORKSPACE_ROOT_ID,
            VcsMetadataDir::Jujutsu.dir_name(),
        )
        .expect("list .jj");
    assert_eq!(nested.len(), 1);
    assert_eq!(nested.first().map(|e| e.name.as_str()), Some("store"));
}
