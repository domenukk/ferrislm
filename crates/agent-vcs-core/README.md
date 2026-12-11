# `agent-vcs-core`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Cross-platform version control primitives for agent workspaces.

Provides binary and file-size filtering (`BloatGuard`), hierarchical `.gitignore` and `.jjignore` matching (`IgnoreMatcher`), Histogram line diffing (`compute_histogram_edit_hunks`), 3-way conflict merging (`three_way_merge_lines`), content-addressed blob manifests (`TreeManifest`), deleted-path commit lookup, and multi-actor attribution trailers (`VcsAttribution`).

## Example

```rust
use agent_vcs_core::three_way_merge_lines;

let base = "fn alpha() {}\nfn beta() {}\n";
let side_one = "fn alpha_v2() {}\nfn beta() {}\n";
let side_two = "fn alpha() {}\nfn beta_v2() {}\n";

let (merged, conflicts) = three_way_merge_lines("src/lib.rs", base, side_one, side_two);
assert!(conflicts.is_empty());
assert_eq!(merged, "fn alpha_v2() {}\nfn beta_v2() {}\n");
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.
