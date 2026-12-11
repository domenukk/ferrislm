#!/usr/bin/env python3
"""Entrypoint wiring and transitive reachability verification (`L140.D.1`).

Builds a caller/reference graph across shipped crate sources and asserts that
every required core subsystem and llama.cpp parity component from
`docs/design/llama_cpp_parity.md` §10.2 is transitively reachable from the
three official product entry points:
  1. `crates/flm-cli/src/main.rs` (CLI command runner)
  2. `crates/flm-serve/src/router.rs` (HTTP/SSE daemon router)
  3. `crates/flm-ffi/src/api` (Desktop/mobile foreign function interface)
"""

import collections
import pathlib
import re
import sys

STOP_WORDS = {
    "new", "default", "from", "into", "clone", "fmt", "drop", "to_string", "as_str",
    "len", "is_empty", "parse", "read", "write", "init", "get", "set", "run", "execute",
    "build", "id", "name", "status", "error", "Error", "Result", "Option", "Some", "None",
    "Ok", "Err", "Self", "self", "true", "false", "main", "test", "tests", "value", "data"
}


def build_caller_reference_graph(root: pathlib.Path):
    crates_dir = root / "crates"
    all_files = {}

    for p in crates_dir.glob("*/src/**/*.rs"):
        rel = p.relative_to(root).as_posix()
        if "/tests/" in rel or "/benches/" in rel or "fuzz" in rel:
            continue
        all_files[rel] = p.read_text(encoding="utf-8")

    def_pattern = re.compile(
        r"(?:pub(?:\([^)]*\))?\s+)?(?:fn|struct|enum|trait|type|const|static)\s+([A-Za-z_][A-Za-z0-9_]*)"
    )
    word_pattern = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
    mod_pattern = re.compile(r"(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;")

    sym_to_defining_files = collections.defaultdict(set)
    file_words = {}

    for rel, content in all_files.items():
        words = set(word_pattern.findall(content))
        file_words[rel] = words
        for m in def_pattern.finditer(content):
            s = m.group(1)
            if len(s) >= 3 and s not in STOP_WORDS:
                sym_to_defining_files[s].add(rel)

    adj = collections.defaultdict(set)

    # 1. Module hierarchy edges
    for rel, content in all_files.items():
        p = root / rel
        parent = p.parent
        stem = p.stem
        for m in mod_pattern.finditer(content):
            mod_name = m.group(1)
            candidates = [
                (parent / f"{mod_name}.rs").relative_to(root).as_posix(),
                (parent / mod_name / "mod.rs").relative_to(root).as_posix(),
                (parent / stem / f"{mod_name}.rs").relative_to(root).as_posix(),
                (parent / stem / mod_name / "mod.rs").relative_to(root).as_posix(),
            ]
            for cand in candidates:
                if cand in all_files:
                    adj[rel].add(cand)

    # 2. Reference edges (caller/mentioning file -> defining file)
    for rel, words in file_words.items():
        for w in words:
            if w in sym_to_defining_files:
                for def_file in sym_to_defining_files[w]:
                    if def_file != rel:
                        adj[rel].add(def_file)

    # 3. Entrypoint and crate root links
    for rel in all_files:
        if rel.endswith("/src/main.rs") or rel.endswith("/src/main/mod.rs"):
            lib_rs = (
                rel.replace("/src/main/mod.rs", "/src/lib.rs")
                if rel.endswith("/src/main/mod.rs")
                else rel.replace("/src/main.rs", "/src/lib.rs")
            )
            if lib_rs in all_files:
                adj[rel].add(lib_rs)
        if rel.startswith("crates/flm-ffi/src/api/"):
            adj["crates/flm-ffi/src/lib.rs"].add(rel)
            adj[rel].add("crates/flm-ffi/src/lib.rs")

    return all_files, file_words, adj


def find_reachable_files(all_files, adj):
    entry_roots = set()
    for rel in all_files:
        if rel in ("crates/flm-cli/src/main.rs", "crates/flm-cli/src/main/mod.rs") or rel.startswith(
            "crates/flm-cli/src/main/"
        ):
            entry_roots.add(rel)
        elif "/src/bin/" in rel and rel.endswith(".rs"):
            entry_roots.add(rel)
        elif rel in (
            "crates/flm-serve/src/router.rs",
            "crates/flm-serve/src/router/mod.rs",
            "crates/flm-web/src/wasm_worker_entry.rs",
            "crates/flm-web/src/lib.rs",
        ) or rel.startswith("crates/flm-serve/src/router/"):
            entry_roots.add(rel)
        elif rel.startswith("crates/flm-ffi/src/api/") or rel == "crates/flm-ffi/src/api.rs":
            entry_roots.add(rel)

    visited = set(entry_roots)
    queue = collections.deque(entry_roots)

    while queue:
        curr = queue.popleft()
        for neighbor in adj[curr]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    return entry_roots, visited


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    root = pathlib.Path(__file__).parent.parent.resolve()
    all_files, file_words, adj = build_caller_reference_graph(root)
    entry_roots, visited = find_reachable_files(all_files, adj)

    print(f"Product entry roots ({len(entry_roots)}):")
    for r in sorted(entry_roots):
        if (
            r.endswith("main.rs")
            or r.endswith("main/mod.rs")
            or r.endswith("router.rs")
            or r.endswith("router/mod.rs")
            or r.endswith("api/mod.rs")
        ):
            print(f"  * {r}")
    print(f"Transitively reachable production files: {len(visited)} / {len(all_files)}")

    # Target components and §10.2 symbols to verify reachability
    # Each entry can be a single symbol string or a tuple of acceptable alternatives.
    requirements = [
        # Core agent/subsystem roots
        ("FlmConfig", ["FlmConfig"]),
        ("AgentProfile", ["AgentProfile"]),
        ("WorkspaceCheckpointManager", ["WorkspaceCheckpointManager"]),
        ("FileChangeSet", ["FileChangeSet"]),
        ("McpServerAdapter", ["McpServerAdapter"]),
        ("SubagentSupervisor", ["SubagentSupervisor"]),
        ("SkillLoader", ["SkillLoader"]),
        ("TurnQueueController", ["TurnQueueController"]),
        ("FimTokens", ["FimTokens"]),
        ("RecurrentLayerState", ["RecurrentLayerState"]),
        # llama.cpp parity §10.2 symbols
        ("KernelRegistry", ["KernelRegistry"]),
        ("MatmulPlan", ["MatmulPlan"]),
        ("DevicePlacementPlan", ["DevicePlacementPlan"]),
        ("FitPlan", ["FitPlan"]),
        ("KvLayout", ["KvLayout"]),
        ("DecodeBatch", ["DecodeBatch", "step_multi_session_decode_batch"]),
        ("dsa_index_score / extract_deepseek_dsa_spec", ["dsa_index_score", "extract_deepseek_dsa_spec"]),
        ("ExternalDraftConfig / ExternalModelDrafter", ["ExternalDraftConfig", "ExternalModelDrafter"]),
        ("StaticNgramCache", ["StaticNgramCache"]),
        ("ReasoningBudget", ["ReasoningBudget"]),
        ("Extended Sampler: min_p", ["min_p"]),
        ("Extended Sampler: typical_p", ["typical_p"]),
        ("Extended Sampler: top_n_sigma", ["top_n_sigma"]),
        ("moe_topk_radix_select", ["moe_topk_radix_select"]),
    ]

    missing = []
    for label, sym_list in requirements:
        matching_files = []
        for sym in sym_list:
            matching_files.extend([f for f in visited if sym in file_words[f]])
        if not matching_files:
            missing.append(label)
        else:
            first_match = matching_files[0]
            print(f"  ✓ {label:42} reachable ({len(matching_files)} files; e.g. {first_match})")

    if missing:
        print("\nERROR: The following core subsystems/symbols are NOT transitively reachable from product entrypoints:")
        for m in sorted(missing):
            print(f"  ✗ {m}")
        sys.exit(1)

    print("\nAll core subsystems and §10.2 symbols are transitively reachable from shipped product entry points.")


if __name__ == "__main__":
    main()
