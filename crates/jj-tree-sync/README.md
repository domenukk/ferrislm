# `jj-tree-sync`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Pure-Rust colocated Jujutsu (`.jj`) and Git (`.git`) workspace synchronization and recovery engine.

Provides `fdatasync`-backed atomic file writes (`write_file_atomic_synced`), two-tier re-entrant advisory locking (`with_workspace_vcs_lock`), stale lockfile cleanup (`reap_orphan_vcs_locks`), pure-Rust Git loose object and reflog persistence (`write_colocated_git_commit_pure_rust`), nested `.git` cleanup (`clean_nested_git_dirs`), and crash-truncation self-healing (`heal_corrupt_vcs_state`).

## Example

```rust
use jj_tree_sync::{compute_git_object_sha1, is_valid_sha1_hex, split_sha1_fanout};

let digest = compute_git_object_sha1("blob", b"hello\n");
let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();

assert!(is_valid_sha1_hex(&hex));
assert_eq!(hex, "ce013625030ba8dba906f756967f9e9ca394464a");
assert_eq!(split_sha1_fanout(&hex), ("ce", "013625030ba8dba906f756967f9e9ca394464a"));
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.
