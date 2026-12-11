# `flm-box`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Pure-Rust cross-platform POSIX applet engine, virtual filesystem (`BoxVfs`), and multi-tier command safety policy (`CommandSafetyPolicy`) for `ferrisLM`.

## Overview

`flm-box` runs standard UNIX pipelines (`grep`, `rg`, `fd`, `sed`, `awk`, `find`, `patch`, `diff`, `head`, `tail`, `wc`, `sort`, `uniq`, `cat`, `ls`, `cp`, `mv`, `rm`, `mkdir`, `touch`, `tar`, `zip`, `xargs`, `wget`, `curl`, and `sh` control flow) in-process under `#![forbid(unsafe_code)]` across all six target platforms:

- **Desktop (`Linux`, `macOS`, `Windows`)**: Operates over `OsBoxVfs` against workspace directories with `.gitignore`/`.jjignore`-pruned traversal and stat-cached snapshotting.
- **Android**: Executes in-process over `OsBoxVfs` on shared storage / SAF directories without `fork()` or `noexec` mount failures.
- **iOS**: Executes in-process over `IosSecurityScopedVfs` inside security-scoped document containers without spawning child processes.
- **Web (`wasm32-unknown-unknown`)**: Executes inside Web Workers over `InMemoryBoxVfs` and `BrowserLocalDirVfs` (`FileSystemDirectoryHandle` / `OPFS`).
- **Command governance (`policy.rs`)**: Enforces canonical path containment (blocking `..` escapes and sensitive dotfiles) and 3-tier command policies (`AutoAllow`, `AskUserApproval`, `HardDeny`).

## Lineage

The POSIX text and file applets trace their lineage to upstream [`armybox`](https://github.com/PegasusHeavyIndustries/armybox) (`v0.5.0`, `MIT OR Apache-2.0`), adapted to remove OS-specific syscalls (`SYS_getdents64`, `libc::__errno_location`, `RB_AUTOBOOT`), enforce `#![forbid(unsafe_code)]`, add POSIX shell control flow and `.gitignore`-pruned `rg`/`fd` search, and operate over `BoxVfs` and `BoxEnv`.

## Getting Started

```rust
use flm_box::{BoxVfs, InMemoryBoxVfs, tokenize_shell_words};

let vfs = InMemoryBoxVfs::new("/workspace");
vfs.write_file("/workspace/hello.txt", b"ferrisLM").unwrap();
assert_eq!(vfs.read_file("/workspace/hello.txt").unwrap(), b"ferrisLM");
let words = tokenize_shell_words("rg -n ferrisLM /workspace");
assert_eq!(words, vec!["rg", "-n", "ferrisLM", "/workspace"]);
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.
