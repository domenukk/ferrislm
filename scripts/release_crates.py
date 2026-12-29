#!/usr/bin/env python3
"""Verify ferrisLM workspace crates for local/offline packaging in topological dependency order (live crates.io publishing is disabled)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterator, Mapping
import contextlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from typing import Any
import urllib.error
import urllib.request

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from check_dependencies import (
    CARGO_LOCK_FILENAME,
    CARGO_TOML_FILENAME,
    DEPENDENCY_SECTIONS,
    iter_manifest_dependency_tables,
    path_escapes_workspace_root,
)

KIB_BYTES = 1024
MIB_BYTES = 1024 * 1024
MAX_CRATE_ARCHIVE_BYTES = 10 * MIB_BYTES
CRATES_IO_INDEX_BASE = "https://index.crates.io"
USER_AGENT = "ferrislm-release-crates/0.2.5"
HTTP_TIMEOUT_SECONDS = 8
HTTP_NOT_FOUND = 404
CARGO_EXECUTABLE = "cargo"
CARGO_BUILD_JOBS_ENV = "CARGO_BUILD_JOBS"
DEFAULT_CARGO_BUILD_JOBS = "2"
WORKSPACE_RESOLVER = "3"
README_FILENAME = "README.md"
WILDCARD_VERSION_REQ = "*"
MAX_CRATES_IO_TAXONOMY_ITEMS = 5
TAXONOMY_LIST_FIELDS = frozenset(("keywords", "categories"))
REPOSITORY_METADATA_FIELD = "repository"
HOMEPAGE_METADATA_FIELD = "homepage"
REQUIRED_PACKAGE_METADATA_FIELDS = (
    "license",
    REPOSITORY_METADATA_FIELD,
    "keywords",
    "categories",
    "readme",
)


def _bounded_cargo_env() -> dict[str, str]:
    env = dict(os.environ)
    env[CARGO_BUILD_JOBS_ENV] = DEFAULT_CARGO_BUILD_JOBS
    return env


def crates_io_index_path(name: str) -> str:
    n = len(name)
    if n == 1:
        return f"1/{name}"
    if n == 2:
        return f"2/{name}"
    if n == 3:
        return f"3/{name[0]}/{name}"
    return f"{name[:2]}/{name[2:4]}/{name}"


def is_version_on_crates_io(name: str, version: str) -> bool:
    url = f"{CRATES_IO_INDEX_BASE}/{crates_io_index_path(name)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SECONDS) as resp:
            for raw in resp.read().decode("utf-8").splitlines():
                if raw.strip():
                    rec = json.loads(raw)
                    if rec.get("vers") == version:
                        return True
        return False
    except urllib.error.HTTPError as err:
        if err.code == HTTP_NOT_FOUND:
            return False
        raise


SEMVER_TRIPLE_LEN = 3


def _semver_tuple(raw: str) -> tuple[int, int, int]:
    core = raw.strip().split("-", 1)[0].split("+", 1)[0]
    parts = core.split(".")
    if len(parts) != SEMVER_TRIPLE_LEN or not all(part.isdigit() for part in parts):
        raise RuntimeError(f"Invalid SemVer workspace crate version: {raw!r}")
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def _version_series(raw: str) -> tuple[int, int]:
    major, minor, _patch = _semver_tuple(raw)
    return (major, minor)


def resolve_crate_versions(
    repo: pathlib.Path,
    default_version: str,
    manifest_dirs: Mapping[str, pathlib.Path],
) -> dict[str, str]:
    """Return each publishable crate's declared SemVer version (falling back to `default_version`)."""
    root_manifest = repo / CARGO_TOML_FILENAME
    ws_pkg: Mapping[str, Any] = {}
    if root_manifest.is_file():
        ws_toml = tomllib.loads(root_manifest.read_text(encoding="utf-8"))
        ws_pkg = ws_toml.get("workspace", {}).get("package", {})

    resolved: dict[str, str] = {}
    for crate_name, cdir in manifest_dirs.items():
        crate_manifest = cdir / CARGO_TOML_FILENAME
        if not crate_manifest.is_file():
            resolved[crate_name] = default_version
            continue
        pkg = tomllib.loads(crate_manifest.read_text(encoding="utf-8")).get("package", {})
        resolved[crate_name] = _resolve_string_metadata_field(pkg, ws_pkg, "version") or default_version
    return resolved


def parse_workspace_metadata(
    meta: Mapping[str, Any],
) -> tuple[str, list[list[str]], dict[str, pathlib.Path]]:
    ws_ids = set(meta["workspace_members"])
    pkgs = {p["id"]: p for p in meta["packages"] if p["id"] in ws_ids}
    names = {p["name"] for p in pkgs.values()}
    manifest_dirs: dict[str, pathlib.Path] = {}
    deps_by_name: dict[str, set[str]] = defaultdict(set)
    versions: set[str] = set()

    for pkg in pkgs.values():
        publish_targets = pkg.get("publish")
        if publish_targets is False or publish_targets == []:
            continue
        name = pkg["name"]
        versions.add(pkg["version"])
        manifest_dirs[name] = pathlib.Path(pkg["manifest_path"]).parent
        for dep in pkg["dependencies"]:
            dep_kind = dep.get("kind")
            dep_name = dep["name"]
            if dep_kind in (None, "build") and dep_name in names and dep_name != name:
                deps_by_name[name].add(dep_name)
            elif (
                dep_kind == "dev"
                and dep_name in names
                and dep.get("req", WILDCARD_VERSION_REQ) != WILDCARD_VERSION_REQ
            ):
                raise RuntimeError(
                    f"{name}: workspace dev-dependency '{dep_name}' has version req '{dep.get('req')}'; "
                    'use path-only `{ path = "..." }` so cargo package strips cyclic dev-dependencies'
                )

    series = {_version_series(ver) for ver in versions}
    if len(series) != 1:
        raise RuntimeError(f"Workspace crates have mismatched versions: {sorted(versions)}")

    remaining = set(manifest_dirs.keys())
    placed: set[str] = set()
    waves: list[list[str]] = []
    while remaining:
        ready = sorted(n for n in remaining if deps_by_name[n].issubset(placed))
        if not ready:
            raise RuntimeError(f"Dependency cycle among workspace crates: {sorted(remaining)}")
        waves.append(ready)
        placed.update(ready)
        remaining.difference_update(ready)

    return min(versions, key=_semver_tuple), waves, manifest_dirs


def load_workspace_graph(
    repo: pathlib.Path,
) -> tuple[str, list[list[str]], dict[str, pathlib.Path]]:
    meta_raw = subprocess.check_output(
        [CARGO_EXECUTABLE, "metadata", "--no-deps", "--format-version", "1"],
        cwd=str(repo),
        text=True,
    )
    meta = json.loads(meta_raw)
    return parse_workspace_metadata(meta)


def _audit_manifest_dependency_paths(
    workspace_root: pathlib.Path,
    manifest_path: pathlib.Path,
    manifest_toml: Mapping[str, Any],
) -> None:
    rel_manifest = manifest_path.resolve().relative_to(workspace_root.resolve())
    manifest_dir = manifest_path.parent
    for section, table in iter_manifest_dependency_tables(manifest_toml):
        for dep_name, dep_spec in table.items():
            if isinstance(dep_spec, Mapping):
                dep_path = dep_spec.get("path")
                if isinstance(dep_path, str) and path_escapes_workspace_root(
                    workspace_root,
                    manifest_dir,
                    dep_path,
                ):
                    raise RuntimeError(
                        f"{rel_manifest} [{section}].{dep_name} path '{dep_path}' escapes workspace root"
                    )


def _has_valid_package_metadata_field(pkg: Mapping[str, Any], field: str) -> bool:
    val = pkg.get(field)
    if isinstance(val, Mapping) and val.get("workspace") is True:
        return True
    if field in TAXONOMY_LIST_FIELDS:
        return (
            isinstance(val, list)
            and 1 <= len(val) <= MAX_CRATES_IO_TAXONOMY_ITEMS
            and all(isinstance(item, str) and bool(item.strip()) for item in val)
        )
    return isinstance(val, str) and bool(val.strip())


def _resolve_string_metadata_field(
    pkg: Mapping[str, Any],
    ws_pkg: Mapping[str, Any],
    field: str,
) -> str | None:
    val = pkg.get(field)
    if isinstance(val, Mapping) and val.get("workspace") is True:
        val = ws_pkg.get(field)
    if isinstance(val, str) and val.strip():
        return val
    return None


def audit_manifests(
    repo: pathlib.Path,
    version: str,
    manifest_dirs: dict[str, pathlib.Path],
) -> None:
    root_manifest = repo / CARGO_TOML_FILENAME
    ws_toml = tomllib.loads(root_manifest.read_text(encoding="utf-8"))
    _audit_manifest_dependency_paths(repo, root_manifest, ws_toml)
    ws_pkg = ws_toml.get("workspace", {}).get("package", {})
    ws_deps = ws_toml.get("workspace", {}).get("dependencies", {})
    for crate_name, cdir in sorted(manifest_dirs.items()):
        crate_manifest = cdir / CARGO_TOML_FILENAME
        ct = tomllib.loads(crate_manifest.read_text(encoding="utf-8"))
        _audit_manifest_dependency_paths(repo, crate_manifest, ct)
        pkg = ct.get("package", {})
        expected_ver = _resolve_string_metadata_field(pkg, ws_pkg, "version") or version
        dep_spec = ws_deps.get(crate_name)
        if isinstance(dep_spec, dict) and dep_spec.get("version") != expected_ver:
            raise RuntimeError(
                f"[workspace.dependencies].{crate_name} version={dep_spec.get('version')} != {expected_ver}"
            )
        if isinstance(dep_spec, str) and dep_spec != expected_ver:
            raise RuntimeError(
                f"[workspace.dependencies].{crate_name} version={dep_spec} != {expected_ver}"
            )
        description = pkg.get("description")
        if not isinstance(description, str) or not description.strip():
            raise RuntimeError(f"{crate_name}: missing package.description")
        for field in REQUIRED_PACKAGE_METADATA_FIELDS:
            if not _has_valid_package_metadata_field(pkg, field):
                raise RuntimeError(f"{crate_name}: missing or invalid package.{field}")
        repository = _resolve_string_metadata_field(pkg, ws_pkg, REPOSITORY_METADATA_FIELD)
        if repository is None:
            raise RuntimeError(
                f"{crate_name}: missing or invalid package.{REPOSITORY_METADATA_FIELD}"
            )
        if HOMEPAGE_METADATA_FIELD in pkg:
            homepage = _resolve_string_metadata_field(pkg, ws_pkg, HOMEPAGE_METADATA_FIELD)
            if homepage is None:
                raise RuntimeError(
                    f"{crate_name}: missing or invalid package.{HOMEPAGE_METADATA_FIELD}"
                )
            if homepage.strip().rstrip("/") == repository.strip().rstrip("/"):
                raise RuntimeError(
                    f"{crate_name}: package.homepage duplicates package.repository "
                    "(triggers cargo::redundant_homepage)"
                )
        if not (cdir / README_FILENAME).is_file():
            raise RuntimeError(f"{crate_name}: missing crate-local README.md")


@contextlib.contextmanager
def cargo_packaging_root(repo: pathlib.Path) -> Iterator[tuple[pathlib.Path, dict[str, str]]]:
    """Yield `(cwd, env)` for `cargo package`/`cargo publish`.

    Git 2.45+ `reftable` repositories write `ref: refs/heads/.invalid` to `.git/HEAD`, which
    Cargo's embedded `gix` VCS status walker cannot yet instantiate. Staging a symlink view
    without `.git` lets Cargo walk `.gitignore` rules cleanly while writing archives to `repo/target`.
    """
    git_head = repo / ".git" / "HEAD"
    base_env = os.environ.copy()
    if not (git_head.is_file() and git_head.read_text(encoding="utf-8", errors="replace").strip() == "ref: refs/heads/.invalid"):
        yield repo, base_env
        return

    with tempfile.TemporaryDirectory(prefix="flm_reftable_pkg_") as tmp_str:
        tmp_dir = pathlib.Path(tmp_str)
        for entry in repo.iterdir():
            if entry.name not in (".git", "target"):
                (tmp_dir / entry.name).symlink_to(entry)
        pkg_target = tmp_dir / "target"
        base_env["CARGO_TARGET_DIR"] = str(pkg_target)
        yield tmp_dir, base_env


def verify_packages(
    repo: pathlib.Path,
    version: str,
    waves: list[list[str]],
    verify_unpacked_build: bool,
    *,
    crate_versions: Mapping[str, str] | None = None,
) -> None:
    pkg_out_dir = repo / "target" / "package"
    pkg_out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = repo / CARGO_LOCK_FILENAME
    orig_lock_bytes = lock_path.read_bytes() if lock_path.is_file() else None
    print(
        f"=== Verifying {sum(len(w) for w in waves)} crates at v{version} across {len(waves)} waves ==="
    )
    try:
        with (
            cargo_packaging_root(repo) as (pkg_cwd, pkg_env),
            tempfile.TemporaryDirectory(prefix="flm_crate_stage_") as stage_str,
        ):
            pkg_env[CARGO_BUILD_JOBS_ENV] = DEFAULT_CARGO_BUILD_JOBS
            stage_pkg_dir = (
                pathlib.Path(pkg_env.get("CARGO_TARGET_DIR", str(repo / "target"))) / "package"
            )
            stage = pathlib.Path(stage_str)
            members: list[str] = []
            prior_patches: list[str] = []

            for wave_idx, wave in enumerate(waves):
                print(f"Wave {wave_idx}: {', '.join(wave)}")
                patch_toml = stage / f"wave_{wave_idx}_patch.toml"
                if prior_patches:
                    patch_toml.write_text(
                        "[patch.crates-io]\n" + "\n".join(prior_patches) + "\n",
                        encoding="utf-8",
                    )

                wave_patches: list[str] = []
                for name in wave:
                    cmd = [CARGO_EXECUTABLE, "package", "-j", DEFAULT_CARGO_BUILD_JOBS]
                    if prior_patches:
                        cmd.extend(["--config", str(patch_toml)])
                    cmd.extend(["-p", name, "--allow-dirty"])
                    if wave_idx > 0:
                        cmd.append("--no-verify")
                    subprocess.run(cmd, cwd=str(pkg_cwd), env=pkg_env, check=True)
                    crate_ver = crate_versions.get(name, version) if crate_versions is not None else version
                    staged_archive = stage_pkg_dir / f"{name}-{crate_ver}.crate"
                    archive = pkg_out_dir / f"{name}-{crate_ver}.crate"
                    if staged_archive != archive and staged_archive.is_file():
                        shutil.copy2(staged_archive, archive)
                    if not archive.is_file():
                        raise RuntimeError(f"Expected package archive missing: {archive}")
                    sz = archive.stat().st_size
                    if sz > MAX_CRATE_ARCHIVE_BYTES:
                        raise RuntimeError(
                            f"{archive.name} is {sz / MIB_BYTES:.2f} MiB (> 10 MiB crates.io limit)"
                        )
                    print(f"  packaged {name}-{crate_ver}.crate ({sz / KIB_BYTES:.1f} KiB)")

                    with tarfile.open(archive, "r:gz") as tf:
                        tf.extractall(stage, filter="data")
                    rel_dir = f"{name}-{crate_ver}"
                    unpacked_abs = (stage / rel_dir).as_posix()
                    members.append(f'  "{rel_dir}",')
                    wave_patches.append(f'{name} = {{ path = "{unpacked_abs}" }}')

                prior_patches.extend(wave_patches)

            if orig_lock_bytes is not None and lock_path.read_bytes() != orig_lock_bytes:
                lock_path.write_bytes(orig_lock_bytes)

            if not verify_unpacked_build:
                return

            print("=== Prefetching locked workspace dependencies for offline unpacked check ===")
            subprocess.run(
                [CARGO_EXECUTABLE, "fetch", "--locked"],
                cwd=str(pkg_cwd),
                env=pkg_env,
                check=True,
            )

            ws_manifest = (
                f'[workspace]\nresolver = "{WORKSPACE_RESOLVER}"\nmembers = [\n'
                + "\n".join(members)
                + "\n]\n\n[patch.crates-io]\n"
                + "\n".join(prior_patches)
                + "\n"
            )
            (stage / CARGO_TOML_FILENAME).write_text(ws_manifest, encoding="utf-8")
            shutil.copy2(lock_path, stage / CARGO_LOCK_FILENAME)
            if (repo / "rust-toolchain.toml").is_file():
                shutil.copy2(repo / "rust-toolchain.toml", stage / "rust-toolchain.toml")
            print("=== Running cargo check across all unpacked .crate tarballs ===")
            subprocess.run(
                [
                    CARGO_EXECUTABLE,
                    "check",
                    "--workspace",
                    "--offline",
                    "-j",
                    DEFAULT_CARGO_BUILD_JOBS,
                ],
                cwd=str(stage),
                env=_bounded_cargo_env(),
                check=True,
            )
    finally:
        if orig_lock_bytes is not None and lock_path.read_bytes() != orig_lock_bytes:
            lock_path.write_bytes(orig_lock_bytes)


def publish_waves(
    repo: pathlib.Path,
    version: str,
    waves: list[list[str]],
    manifest_dirs: Mapping[str, pathlib.Path] | None = None,
    *,
    dry_run: bool = True,
    crate_versions: Mapping[str, str] | None = None,
) -> None:
    if not dry_run:
        raise RuntimeError(
            "Live crates.io publishing is disabled; only --dry-run verification is permitted"
        )
    lock_path = repo / CARGO_LOCK_FILENAME
    orig_lock_bytes = lock_path.read_bytes() if lock_path.is_file() else None
    try:
        with (
            cargo_packaging_root(repo) as (pkg_cwd, pkg_env),
            tempfile.TemporaryDirectory(prefix="flm_publish_stage_") as stage_str,
        ):
            pkg_env[CARGO_BUILD_JOBS_ENV] = DEFAULT_CARGO_BUILD_JOBS
            stage = pathlib.Path(stage_str)
            prior_patches: list[str] = []

            for wave_idx, wave in enumerate(waves):
                print(f"=== Dry-Run Wave {wave_idx}: {', '.join(wave)} ===")
                patch_toml = stage / f"publish_wave_{wave_idx}_patch.toml"
                if prior_patches:
                    patch_toml.write_text(
                        "[patch.crates-io]\n" + "\n".join(prior_patches) + "\n",
                        encoding="utf-8",
                    )

                for name in wave:
                    crate_ver = crate_versions.get(name, version) if crate_versions is not None else version
                    if is_version_on_crates_io(name, crate_ver):
                        print(f"  [skip] {name} v{crate_ver} is already published on crates.io")
                        continue
                    cmd = [CARGO_EXECUTABLE, "publish", "-j", DEFAULT_CARGO_BUILD_JOBS]
                    if prior_patches:
                        cmd.extend(["--config", str(patch_toml)])
                    cmd.extend(["-p", name, "--dry-run", "--allow-dirty"])
                    if wave_idx > 0:
                        cmd.append("--no-verify")
                    subprocess.run(cmd, cwd=str(pkg_cwd), env=pkg_env, check=True)

                if manifest_dirs is not None:
                    for name in wave:
                        if name in manifest_dirs:
                            cpath = manifest_dirs[name].resolve().as_posix()
                            prior_patches.append(f'{name} = {{ path = "{cpath}" }}')
    finally:
        if orig_lock_bytes is not None and lock_path.read_bytes() != orig_lock_bytes:
            lock_path.write_bytes(orig_lock_bytes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Print topological publish waves only.")
    parser.add_argument(
        "--check-unpacked",
        action="store_true",
        help="Also compile all unpacked .crate tarballs in an isolated staging workspace.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run cargo publish --dry-run per wave.")
    args = parser.parse_args()

    repo = pathlib.Path(__file__).resolve().parent.parent
    version, waves, manifest_dirs = load_workspace_graph(repo)
    audit_manifests(repo, version, manifest_dirs)
    crate_versions = resolve_crate_versions(repo, version, manifest_dirs)

    for idx, wave in enumerate(waves):
        print(f"Wave {idx}: {', '.join(wave)}")
    if args.plan:
        return 0

    verify_packages(
        repo,
        version,
        waves,
        verify_unpacked_build=args.check_unpacked,
        crate_versions=crate_versions,
    )
    if args.dry_run:
        publish_waves(
            repo,
            version,
            waves,
            manifest_dirs,
            dry_run=True,
            crate_versions=crate_versions,
        )
    print(f"=== All {sum(len(w) for w in waves)} crates verified ready for v{version} release ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
