# `flm-vcs`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

In-process Jujutsu (`jj`) and colocated Git workspace version control, turn checkpointing, and remote sync engine for `ferrisLM` (`TurnVcsGuard` per-turn snapshots, Merkle tree diffing, turn rollback, N-way branch merge, and pure-Rust `SSHv2` + Smart-HTTP `PACKv2` remote sync over colocated `.jj`/`.git` or `BoxVfs`).

## Overview

`flm-vcs` snapshots mutating agent turns and manages colocated `.jj` + `.git` or virtual `BoxVfs` workspaces without shelling out to host `git` or `jj` binaries:

- **`JjWorkspaceEngine` & `TurnVcsGuard`**: Wraps mutating tool turns in a 4-phase snapshot sandwich for instant per-turn `/undo`, `/diff`, `/rewind`, and algebraic N-way branch merging (`agent-vcs-core` + `jj-tree-sync`).
- **Pure-Rust Git transport (`git_smart_http.rs`, `ssh_transport/`)**: Clones, fetches, pulls, and pushes `PACKv2` objects over `rustls`-enforced HTTPS Smart-HTTP and `SSHv2` (`ed25519-dalek` / `ssh-key` `SshKeyVault` with `known_hosts` verification).
- **OS containment (`sandbox.rs`)**: Configures workspace containment rules (including escaped macOS Seatbelt SBPL profiles and Linux Landlock helpers).

## Getting Started

```rust
use flm_vcs::{ROOT_COMMIT_ID_HEX, is_mutating_tool};

assert_eq!(ROOT_COMMIT_ID_HEX.len(), 32);
assert!(is_mutating_tool("file_write"));
assert!(!is_mutating_tool("read_file"));
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.
