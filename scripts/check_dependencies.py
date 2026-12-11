#!/usr/bin/env python3
"""Dependency invariants: pinned first-party crates, hermetic paths, and no banned crate anywhere.

Banned crates are rejected in *every* manifest section, including dev-dependencies and the
lockfile: "only a dev-dependency" is how a banned crate comes back. Path dependencies must
stay strictly inside the workspace root (`..` escaping the repository root is forbidden).
"""
from collections.abc import Iterator, Mapping
import os
import pathlib
import sys
import tomllib
from typing import Any

from _repo_files import repo_files

PINNED_CRATES = ("md-tmpl", "llm-tool", "llm-tool-macros", "llm-tool-mcp")
PINNED_SERIES = "0.10"
PARENT_DIR_PART = ".."
CURRENT_DIR_PART = "."
CARGO_TOML_FILENAME = "Cargo.toml"
CARGO_LOCK_FILENAME = "Cargo.lock"
BANNED_MANIFEST_CRATES = {
    "minijinja": "chat templates are rendered with md-tmpl, converted offline at repack time; no Jinja engine ships or builds here (docs/design/conformance_and_benchmarks.md, question 3). The golden renders in crates/flm-tokenizer/tests/fixtures/ replaced the differential oracle.",
    "handlebars": "templating is handled exclusively by md-tmpl and wgsl-tmpl (AGENTS.md Rule 25).",
    "tera": "templating is handled exclusively by md-tmpl and wgsl-tmpl (AGENTS.md Rule 25).",
    "askama": "templating is handled exclusively by md-tmpl and wgsl-tmpl (AGENTS.md Rule 25).",
    "tinytemplate": "templating is handled exclusively by md-tmpl and wgsl-tmpl (AGENTS.md Rule 25).",
    "liquid": "templating is handled exclusively by md-tmpl and wgsl-tmpl (AGENTS.md Rule 25).",
    "fastrand": "use fast_rands for all non-cryptographic RNG per AGENTS.md Rule 25.",
    "turborand": "use fast_rands for all non-cryptographic RNG per AGENTS.md Rule 25.",
    "oorandom": "use fast_rands for all non-cryptographic RNG per AGENTS.md Rule 25.",
}

BANNED_LOCKFILE_CRATES = {
    "minijinja": BANNED_MANIFEST_CRATES["minijinja"],
    "handlebars": BANNED_MANIFEST_CRATES["handlebars"],
    "tera": BANNED_MANIFEST_CRATES["tera"],
    "askama": BANNED_MANIFEST_CRATES["askama"],
    "liquid": BANNED_MANIFEST_CRATES["liquid"],
    "turborand": BANNED_MANIFEST_CRATES["turborand"],
}
DEPENDENCY_SECTIONS = ("dependencies", "dev-dependencies", "build-dependencies")


def version_of(spec: Any) -> str:
    """Extracts a version string from either a bare version or a table spec."""
    if isinstance(spec, Mapping):
        if spec.get("workspace"):
            return ""
        return str(spec.get("version", ""))
    return str(spec)


def is_pinned(version: str) -> bool:
    """True when the version names the required series, with or without a range operator."""
    return version.lstrip("=~^").startswith(PINNED_SERIES)


def path_escapes_workspace_root(
    workspace_root: pathlib.Path,
    manifest_dir: pathlib.Path,
    raw_dep_path: str,
) -> bool:
    """Returns True if resolving `raw_dep_path` from `manifest_dir` leaves `workspace_root`."""
    pure = pathlib.PurePath(raw_dep_path)
    if pure.is_absolute() or raw_dep_path.startswith(("/", "\\")):
        return True
    root_norm = pathlib.Path(os.path.normpath(workspace_root.resolve()))
    cursor = pathlib.Path(os.path.normpath(manifest_dir.resolve()))
    if not cursor.is_relative_to(root_norm):
        return True
    for part in raw_dep_path.replace("\\", "/").split("/"):
        if not part or part == CURRENT_DIR_PART:
            continue
        if part == PARENT_DIR_PART:
            cursor = cursor.parent
            if not cursor.is_relative_to(root_norm):
                return True
        else:
            cursor = cursor / part
    return not cursor.is_relative_to(root_norm)


def iter_manifest_dependency_tables(
    data: Mapping[str, Any],
) -> Iterator[tuple[str, Mapping[str, Any]]]:
    """Yields (label, table) for every dependency and patch table in a manifest, targets included."""
    for section in DEPENDENCY_SECTIONS:
        table = data.get(section)
        if isinstance(table, Mapping):
            yield section, table
    workspace = data.get("workspace")
    if isinstance(workspace, Mapping):
        ws_deps = workspace.get("dependencies")
        if isinstance(ws_deps, Mapping):
            yield "workspace.dependencies", ws_deps
    targets = data.get("target")
    if isinstance(targets, Mapping):
        for target_cfg, target_body in targets.items():
            if isinstance(target_body, Mapping):
                for section in DEPENDENCY_SECTIONS:
                    t_table = target_body.get(section)
                    if isinstance(t_table, Mapping):
                        yield f"target.{target_cfg}.{section}", t_table
    patches = data.get("patch")
    if isinstance(patches, Mapping):
        for source_name, patch_table in patches.items():
            if isinstance(patch_table, Mapping):
                yield f"patch.{source_name}", patch_table


dependency_tables = iter_manifest_dependency_tables


def check_workspace_dependencies(root: pathlib.Path) -> list[str]:
    """Validates all Cargo.toml manifests and Cargo.lock under `root`, returning any errors."""
    errors: list[str] = []

    manifests = [
        p for p in repo_files(root, suffixes={".toml"}) if p.name == CARGO_TOML_FILENAME
    ]
    for manifest in manifests:
        rel = manifest.relative_to(root)
        with manifest.open("rb") as handle:
            try:
                data = tomllib.load(handle)
            except tomllib.TOMLDecodeError as err:
                errors.append(f"{rel}: unparsable manifest: {err}")
                continue

        for label, table in iter_manifest_dependency_tables(data):
            if not isinstance(table, Mapping):
                continue
            for name, spec in table.items():
                if name in BANNED_MANIFEST_CRATES:
                    errors.append(
                        f"{rel} [{label}] depends on banned crate {name}: {BANNED_MANIFEST_CRATES[name]}"
                    )
                if name in PINNED_CRATES:
                    version = version_of(spec)
                    if version and not is_pinned(version):
                        errors.append(
                            f"{rel} [{label}]: {name} is {version}, expected the {PINNED_SERIES} series"
                        )
                if isinstance(spec, Mapping):
                    dep_path = spec.get("path")
                    if isinstance(dep_path, str) and path_escapes_workspace_root(
                        root,
                        manifest.parent,
                        dep_path,
                    ):
                        errors.append(
                            f"{rel} [{label}]: {name} path '{dep_path}' escapes workspace root"
                        )

    lock = root / CARGO_LOCK_FILENAME
    if lock.exists():
        with lock.open("rb") as handle:
            locked = tomllib.load(handle)
        for package in locked.get("package", []):
            name = package.get("name", "")
            if name in BANNED_LOCKFILE_CRATES:
                errors.append(
                    f"Cargo.lock still resolves banned crate {name}: {BANNED_LOCKFILE_CRATES[name]}"
                )

    return errors


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    errors = check_workspace_dependencies(root)

    if errors:
        print("ERROR: dependency invariants violated:")
        for error in errors:
            print(f"  - {error}")
        return 1

    print("All dependency invariants passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
