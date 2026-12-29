#!/usr/bin/env python3
"""Unit and Gate-R tests for `scripts/release_crates.py` and `scripts/check_dependencies.py`."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tarfile
from types import ModuleType
from typing import Any

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SCRIPTS_DIR.parent


def _load_script_modules() -> tuple[ModuleType, ModuleType]:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import check_dependencies
    import release_crates

    return release_crates, check_dependencies


rc, cd = _load_script_modules()

EXPECTED_VERSION = "0.2.2"
MISMATCHED_VERSION = "0.1.0"
EXTRA_VERSION = "0.3.0"
EXPECTED_REPO_CRATE_COUNT = 32
EXPECTED_REPO_WAVE_COUNT = 12
SUBPROCESS_TIMEOUT_SECONDS = 30
EXPECTED_BOUNDED_JOBS = "2"
AMBIENT_UNBOUNDED_JOBS = "64"


SYNTHETIC_REPOSITORY_URL = "https://github.com/domenukk/ferrislm"
DISTINCT_HOMEPAGE_URL = "https://ferrislm.dev"


def _write_synthetic_crate(
    workspace_root: Path,
    rel_dir: str,
    name: str,
    *,
    version: str = EXPECTED_VERSION,
    description: str | None = "Synthetic test crate.",
    homepage: str | None = None,
    homepage_workspace: bool = False,
    create_readme: bool = True,
    publish: bool | None = None,
    omit_metadata_field: str | None = None,
    deps_toml: str = "",
) -> Path:
    crate_dir = workspace_root / rel_dir
    src_dir = crate_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "lib.rs").write_text("//! Synthetic crate.\n", encoding="utf-8")

    lines = [
        "[package]",
        f'name = "{name}"',
        f'version = "{version}"',
        'edition = "2024"',
    ]
    metadata_lines = {
        "license": 'license = "MIT OR Apache-2.0"',
        "repository": f'repository = "{SYNTHETIC_REPOSITORY_URL}"',
        "keywords": 'keywords = ["llm", "inference"]',
        "categories": 'categories = ["science"]',
        "readme": 'readme = "./README.md"',
    }
    for field, field_line in metadata_lines.items():
        if field != omit_metadata_field:
            lines.append(field_line)
    if homepage_workspace:
        lines.append("homepage = { workspace = true }")
    elif homepage is not None:
        lines.append(f'homepage = "{homepage}"')
    if description is not None:
        lines.append(f'description = "{description}"')
    if publish is not None:
        lines.append(f"publish = {'true' if publish else 'false'}")
    if deps_toml:
        lines.append("")
        lines.append(deps_toml.strip())

    (crate_dir / "Cargo.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if create_readme:
        (crate_dir / "README.md").write_text(f"# {name}\n", encoding="utf-8")
    return crate_dir


def test_crates_io_index_path_all_length_buckets() -> None:
    assert rc.crates_io_index_path("a") == "1/a"
    assert rc.crates_io_index_path("z") == "1/z"
    assert rc.crates_io_index_path("ab") == "2/ab"
    assert rc.crates_io_index_path("io") == "2/io"
    assert rc.crates_io_index_path("abc") == "3/a/abc"
    assert rc.crates_io_index_path("flm") == "3/f/flm"
    assert rc.crates_io_index_path("abcd") == "ab/cd/abcd"
    assert rc.crates_io_index_path("libc") == "li/bc/libc"
    assert rc.crates_io_index_path("flm-common") == "fl/m-/flm-common"
    assert rc.crates_io_index_path("autarkie-derive") == "au/ta/autarkie-derive"


def test_release_crates_reuses_check_dependencies_ssot_helpers() -> None:
    assert rc.iter_manifest_dependency_tables is cd.iter_manifest_dependency_tables
    assert rc.path_escapes_workspace_root is cd.path_escapes_workspace_root
    assert rc.DEPENDENCY_SECTIONS is cd.DEPENDENCY_SECTIONS
    assert rc.CARGO_TOML_FILENAME == cd.CARGO_TOML_FILENAME
    assert rc.CARGO_LOCK_FILENAME == cd.CARGO_LOCK_FILENAME


def test_audit_manifests_passes_valid_workspace_including_intra_workspace_rel_path(
    tmp_path: Path,
) -> None:
    beta_dir = _write_synthetic_crate(
        tmp_path,
        "crates/beta",
        "beta",
        description="Beta synthetic crate.",
        create_readme=True,
    )
    alpha_dir = _write_synthetic_crate(
        tmp_path,
        "crates/alpha",
        "alpha",
        description="Alpha synthetic crate.",
        create_readme=True,
        deps_toml=f'[dependencies]\nbeta = {{ version = "{EXPECTED_VERSION}", path = "../beta" }}',
    )
    (tmp_path / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/alpha", "crates/beta"]\nresolver = "3"\n\n'
        "[workspace.dependencies]\n"
        f'alpha = {{ version = "{EXPECTED_VERSION}", path = "crates/alpha" }}\n'
        f'beta = {{ version = "{EXPECTED_VERSION}", path = "crates/beta" }}\n',
        encoding="utf-8",
    )
    rc.audit_manifests(tmp_path, EXPECTED_VERSION, {"alpha": alpha_dir, "beta": beta_dir})
    assert cd.check_workspace_dependencies(tmp_path) == []


@pytest.mark.parametrize(
    "missing_field",
    ["license", "repository", "keywords", "categories", "readme"],
)
def test_audit_manifests_rejects_missing_crates_io_metadata_fields(
    tmp_path: Path,
    missing_field: str,
) -> None:
    ws_root = tmp_path / f"ws_{missing_field}"
    crate_dir = _write_synthetic_crate(
        ws_root,
        "crates/alpha",
        "alpha",
        omit_metadata_field=missing_field,
    )
    (ws_root / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/alpha"]\nresolver = "3"\n\n'
        "[workspace.dependencies]\n"
        f'alpha = {{ version = "{EXPECTED_VERSION}", path = "crates/alpha" }}\n',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match=rf"alpha: missing or invalid package\.{missing_field}"):
        rc.audit_manifests(ws_root, EXPECTED_VERSION, {"alpha": crate_dir})


def test_audit_manifests_rejects_redundant_or_invalid_homepage(tmp_path: Path) -> None:
    ws_manifest_base = (
        '[workspace]\nmembers = ["crates/alpha"]\nresolver = "3"\n\n'
        "[workspace.dependencies]\n"
        f'alpha = {{ version = "{EXPECTED_VERSION}", path = "crates/alpha" }}\n'
    )

    for idx, redundant_url in enumerate(
        (SYNTHETIC_REPOSITORY_URL, f"{SYNTHETIC_REPOSITORY_URL}/")
    ):
        ws_dup = tmp_path / f"ws_dup_{idx}"
        crate_dir = _write_synthetic_crate(
            ws_dup,
            "crates/alpha",
            "alpha",
            homepage=redundant_url,
        )
        (ws_dup / "Cargo.toml").write_text(ws_manifest_base, encoding="utf-8")
        with pytest.raises(RuntimeError, match="duplicates package.repository"):
            rc.audit_manifests(ws_dup, EXPECTED_VERSION, {"alpha": crate_dir})

    ws_inherited_dup = tmp_path / "ws_inherited_dup"
    crate_inherited_dup = _write_synthetic_crate(
        ws_inherited_dup,
        "crates/alpha",
        "alpha",
        homepage_workspace=True,
    )
    (ws_inherited_dup / "Cargo.toml").write_text(
        f"{ws_manifest_base}\n[workspace.package]\n"
        f'homepage = "{SYNTHETIC_REPOSITORY_URL}/"\n',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="duplicates package.repository"):
        rc.audit_manifests(ws_inherited_dup, EXPECTED_VERSION, {"alpha": crate_inherited_dup})

    ws_inherited_missing = tmp_path / "ws_inherited_missing"
    crate_inherited_missing = _write_synthetic_crate(
        ws_inherited_missing,
        "crates/alpha",
        "alpha",
        homepage_workspace=True,
    )
    (ws_inherited_missing / "Cargo.toml").write_text(ws_manifest_base, encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"alpha: missing or invalid package\.homepage"):
        rc.audit_manifests(
            ws_inherited_missing,
            EXPECTED_VERSION,
            {"alpha": crate_inherited_missing},
        )

    ws_empty = tmp_path / "ws_empty_homepage"
    crate_empty = _write_synthetic_crate(
        ws_empty,
        "crates/alpha",
        "alpha",
        homepage="  ",
    )
    (ws_empty / "Cargo.toml").write_text(ws_manifest_base, encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"alpha: missing or invalid package\.homepage"):
        rc.audit_manifests(ws_empty, EXPECTED_VERSION, {"alpha": crate_empty})

    ws_distinct = tmp_path / "ws_distinct_homepage"
    crate_distinct = _write_synthetic_crate(
        ws_distinct,
        "crates/alpha",
        "alpha",
        homepage=DISTINCT_HOMEPAGE_URL,
    )
    (ws_distinct / "Cargo.toml").write_text(ws_manifest_base, encoding="utf-8")
    rc.audit_manifests(ws_distinct, EXPECTED_VERSION, {"alpha": crate_distinct})


@pytest.mark.parametrize(
    "bad_ws_dep",
    [
        'sibling = { version = "0.16.7", path = "../agy-bridge/crates/agy-bridge" }',
        'bounce = { version = "0.2.0", path = "../ws/crates/alpha" }',
        'abs_dep = { version = "0.2.0", path = "/tmp/outside-crate" }',
    ],
)
def test_audit_manifests_and_check_dependencies_reject_escaping_root_path(
    tmp_path: Path,
    bad_ws_dep: str,
) -> None:
    ws_root = tmp_path / "ws"
    crate_dir = _write_synthetic_crate(ws_root, "crates/alpha", "alpha")
    (ws_root / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/alpha"]\nresolver = "3"\n\n'
        "[workspace.dependencies]\n"
        f'alpha = {{ version = "{EXPECTED_VERSION}", path = "crates/alpha" }}\n'
        f"{bad_ws_dep}\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="escapes workspace root"):
        rc.audit_manifests(ws_root, EXPECTED_VERSION, {"alpha": crate_dir})

    dep_errors = cd.check_workspace_dependencies(ws_root)
    assert any("escapes workspace root" in err for err in dep_errors), dep_errors


def test_audit_manifests_and_check_dependencies_reject_escaping_crate_and_patch_paths(
    tmp_path: Path,
) -> None:
    ws_root = tmp_path / "ws"
    crate_dir = _write_synthetic_crate(
        ws_root,
        "crates/alpha",
        "alpha",
        deps_toml='[dependencies]\noutside = { version = "0.1.0", path = "../../../outside" }',
    )
    (ws_root / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/alpha"]\nresolver = "3"\n\n'
        "[workspace.dependencies]\n"
        f'alpha = {{ version = "{EXPECTED_VERSION}", path = "crates/alpha" }}\n',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="escapes workspace root"):
        rc.audit_manifests(ws_root, EXPECTED_VERSION, {"alpha": crate_dir})
    assert any("escapes workspace root" in err for err in cd.check_workspace_dependencies(ws_root))

    healthy_dir = _write_synthetic_crate(ws_root, "crates/alpha", "alpha")
    (ws_root / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/alpha"]\nresolver = "3"\n\n'
        "[workspace.dependencies]\n"
        f'alpha = {{ version = "{EXPECTED_VERSION}", path = "crates/alpha" }}\n\n'
        "[patch.crates-io]\n"
        'agy-bridge = { path = "../agy-bridge/crates/agy-bridge" }\n',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="escapes workspace root"):
        rc.audit_manifests(ws_root, EXPECTED_VERSION, {"alpha": healthy_dir})
    assert any("escapes workspace root" in err for err in cd.check_workspace_dependencies(ws_root))


def test_audit_manifests_rejects_mismatched_workspace_dependency_version(tmp_path: Path) -> None:
    crate_dir = _write_synthetic_crate(tmp_path, "crates/alpha", "alpha")
    (tmp_path / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/alpha"]\nresolver = "3"\n\n'
        "[workspace.dependencies]\n"
        f'alpha = {{ version = "{MISMATCHED_VERSION}", path = "crates/alpha" }}\n',
        encoding="utf-8",
    )
    with pytest.raises(
        RuntimeError,
        match=rf"\[workspace\.dependencies\]\.alpha version={MISMATCHED_VERSION} != {EXPECTED_VERSION}",
    ):
        rc.audit_manifests(tmp_path, EXPECTED_VERSION, {"alpha": crate_dir})

    (tmp_path / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/alpha"]\nresolver = "3"\n\n'
        "[workspace.dependencies]\n"
        f'alpha = "{MISMATCHED_VERSION}"\n',
        encoding="utf-8",
    )
    with pytest.raises(
        RuntimeError,
        match=rf"\[workspace\.dependencies\]\.alpha version={MISMATCHED_VERSION} != {EXPECTED_VERSION}",
    ):
        rc.audit_manifests(tmp_path, EXPECTED_VERSION, {"alpha": crate_dir})


@pytest.mark.parametrize("bad_description", [None, "", "   "])
def test_audit_manifests_rejects_missing_or_empty_description(
    tmp_path: Path,
    bad_description: str | None,
) -> None:
    crate_dir = _write_synthetic_crate(
        tmp_path,
        "crates/alpha",
        "alpha",
        description=bad_description,
        create_readme=True,
    )
    (tmp_path / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/alpha"]\nresolver = "3"\n\n'
        "[workspace.dependencies]\n"
        f'alpha = {{ version = "{EXPECTED_VERSION}", path = "crates/alpha" }}\n',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="alpha: missing package.description"):
        rc.audit_manifests(tmp_path, EXPECTED_VERSION, {"alpha": crate_dir})


def test_audit_manifests_rejects_missing_crate_local_readme(tmp_path: Path) -> None:
    # Even when a root workspace README.md exists, crate-local README.md is mandatory.
    (tmp_path / "README.md").write_text("# Root README\n", encoding="utf-8")
    crate_dir = _write_synthetic_crate(
        tmp_path,
        "crates/alpha",
        "alpha",
        description="Alpha crate with missing local README.",
        create_readme=False,
    )
    (tmp_path / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/alpha"]\nresolver = "3"\n\n'
        "[workspace.dependencies]\n"
        f'alpha = {{ version = "{EXPECTED_VERSION}", path = "crates/alpha" }}\n',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="alpha: missing crate-local README.md"):
        rc.audit_manifests(tmp_path, EXPECTED_VERSION, {"alpha": crate_dir})


def test_load_workspace_graph_orders_waves_and_allows_path_only_dev_deps(tmp_path: Path) -> None:
    _write_synthetic_crate(
        tmp_path,
        "crates/leaf-a",
        "leaf-a",
        deps_toml='[dev-dependencies]\nmid-c = { path = "../mid-c" }',
    )
    _write_synthetic_crate(tmp_path, "crates/leaf-b", "leaf-b")
    _write_synthetic_crate(
        tmp_path,
        "crates/mid-c",
        "mid-c",
        deps_toml=(
            f'[dependencies]\nleaf-a = {{ version = "{EXPECTED_VERSION}", path = "../leaf-a" }}\n\n'
            f'[build-dependencies]\nleaf-b = {{ version = "{EXPECTED_VERSION}", path = "../leaf-b" }}'
        ),
    )
    _write_synthetic_crate(
        tmp_path,
        "crates/top-d",
        "top-d",
        deps_toml=f'[dependencies]\nmid-c = {{ version = "{EXPECTED_VERSION}", path = "../mid-c" }}',
    )
    _write_synthetic_crate(
        tmp_path,
        "crates/internal-unpub",
        "internal-unpub",
        publish=False,
    )
    (tmp_path / "Cargo.toml").write_text(
        "[workspace]\n"
        "members = [\n"
        '  "crates/leaf-a",\n'
        '  "crates/leaf-b",\n'
        '  "crates/mid-c",\n'
        '  "crates/top-d",\n'
        '  "crates/internal-unpub",\n'
        "]\n"
        'resolver = "3"\n',
        encoding="utf-8",
    )

    version, waves, manifest_dirs = rc.load_workspace_graph(tmp_path)
    assert version == EXPECTED_VERSION
    assert waves == [["leaf-a", "leaf-b"], ["mid-c"], ["top-d"]]
    assert set(manifest_dirs.keys()) == {"leaf-a", "leaf-b", "mid-c", "top-d"}


def test_load_workspace_graph_rejects_versioned_workspace_dev_dependency(tmp_path: Path) -> None:
    _write_synthetic_crate(
        tmp_path,
        "crates/leaf-a",
        "leaf-a",
        deps_toml=f'[dev-dependencies]\nmid-c = {{ version = "{EXPECTED_VERSION}", path = "../mid-c" }}',
    )
    _write_synthetic_crate(
        tmp_path,
        "crates/mid-c",
        "mid-c",
        deps_toml=f'[dependencies]\nleaf-a = {{ version = "{EXPECTED_VERSION}", path = "../leaf-a" }}',
    )
    (tmp_path / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["crates/leaf-a", "crates/mid-c"]\nresolver = "3"\n',
        encoding="utf-8",
    )

    with pytest.raises(
        RuntimeError,
        match=r"leaf-a: workspace dev-dependency 'mid-c' has version req",
    ):
        rc.load_workspace_graph(tmp_path)


def test_parse_workspace_metadata_detects_cycles_and_mismatched_versions(tmp_path: Path) -> None:
    cyclic_meta: dict[str, Any] = {
        "workspace_members": ["id-base", "id-cycle-a", "id-cycle-b"],
        "packages": [
            {
                "id": "id-base",
                "name": "base",
                "version": EXPECTED_VERSION,
                "publish": None,
                "manifest_path": str(tmp_path / "crates" / "base" / "Cargo.toml"),
                "dependencies": [],
            },
            {
                "id": "id-cycle-a",
                "name": "cycle-a",
                "version": EXPECTED_VERSION,
                "publish": None,
                "manifest_path": str(tmp_path / "crates" / "cycle-a" / "Cargo.toml"),
                "dependencies": [
                    {"name": "base", "kind": None, "req": f"^{EXPECTED_VERSION}"},
                    {"name": "cycle-b", "kind": None, "req": f"^{EXPECTED_VERSION}"},
                ],
            },
            {
                "id": "id-cycle-b",
                "name": "cycle-b",
                "version": EXPECTED_VERSION,
                "publish": None,
                "manifest_path": str(tmp_path / "crates" / "cycle-b" / "Cargo.toml"),
                "dependencies": [
                    {"name": "cycle-a", "kind": "build", "req": f"^{EXPECTED_VERSION}"},
                ],
            },
        ],
    }
    with pytest.raises(
        RuntimeError,
        match=r"Dependency cycle among workspace crates: \['cycle-a', 'cycle-b'\]",
    ):
        rc.parse_workspace_metadata(cyclic_meta)

    mismatched_meta: dict[str, Any] = {
        "workspace_members": ["id-one", "id-two"],
        "packages": [
            {
                "id": "id-one",
                "name": "one",
                "version": EXPECTED_VERSION,
                "publish": None,
                "manifest_path": str(tmp_path / "crates" / "one" / "Cargo.toml"),
                "dependencies": [],
            },
            {
                "id": "id-two",
                "name": "two",
                "version": EXTRA_VERSION,
                "publish": None,
                "manifest_path": str(tmp_path / "crates" / "two" / "Cargo.toml"),
                "dependencies": [],
            },
        ],
    }
    with pytest.raises(RuntimeError, match="Workspace crates have mismatched versions"):
        rc.parse_workspace_metadata(mismatched_meta)

    patch_bump_meta: dict[str, Any] = {
        "workspace_members": ["id-base", "id-bumped"],
        "packages": [
            {
                "id": "id-base",
                "name": "base",
                "version": EXPECTED_VERSION,
                "publish": None,
                "manifest_path": str(tmp_path / "crates" / "base" / "Cargo.toml"),
                "dependencies": [],
            },
            {
                "id": "id-bumped",
                "name": "bumped",
                "version": "0.2.3",
                "publish": None,
                "manifest_path": str(tmp_path / "crates" / "bumped" / "Cargo.toml"),
                "dependencies": [],
            },
        ],
    }
    base_version, waves, _ = rc.parse_workspace_metadata(patch_bump_meta)
    assert base_version == EXPECTED_VERSION
    assert waves == [["base", "bumped"]]


def test_verify_packages_enforces_bounded_cargo_jobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(rc.CARGO_BUILD_JOBS_ENV, AMBIENT_UNBOUNDED_JOBS)
    pkg_dir = tmp_path / "target" / "package"
    pkg_dir.mkdir(parents=True)
    lock_path = tmp_path / "Cargo.lock"
    original_lock_content = "# synthetic lockfile\n"
    lock_path.write_text(original_lock_content, encoding="utf-8")

    for crate_name in ("wave0-crate", "wave1-crate"):
        unpacked_src = tmp_path / "src_tar" / f"{crate_name}-{EXPECTED_VERSION}"
        unpacked_src.mkdir(parents=True)
        (unpacked_src / "Cargo.toml").write_text(
            f'[package]\nname = "{crate_name}"\nversion = "{EXPECTED_VERSION}"\n',
            encoding="utf-8",
        )
        archive_path = pkg_dir / f"{crate_name}-{EXPECTED_VERSION}.crate"
        with tarfile.open(archive_path, "w:gz") as tf:
            tf.add(unpacked_src, arcname=f"{crate_name}-{EXPECTED_VERSION}")

    recorded_calls: list[tuple[list[str], str]] = []

    def fake_run(
        cmd: list[str],
        *,
        cwd: str,
        env: dict[str, str],
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        assert check is True
        assert cwd
        if "--config" in cmd:
            lock_path.write_text(
                original_lock_content + '\n[[patch.unused]]\nname = "wave0-crate"\n',
                encoding="utf-8",
            )
        elif cmd[:3] == ["cargo", "check", "--workspace"]:
            stage_lock = Path(cwd) / "Cargo.lock"
            assert stage_lock.read_text(encoding="utf-8") == original_lock_content
        recorded_calls.append((list(cmd), env[rc.CARGO_BUILD_JOBS_ENV]))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(rc.subprocess, "run", fake_run)
    rc.verify_packages(
        tmp_path,
        EXPECTED_VERSION,
        [["wave0-crate"], ["wave1-crate"]],
        verify_unpacked_build=True,
    )

    assert lock_path.read_text(encoding="utf-8") == original_lock_content
    assert len(recorded_calls) == 4
    wave0_cmd, wave0_jobs = recorded_calls[0]
    wave1_cmd, wave1_jobs = recorded_calls[1]
    fetch_cmd, fetch_jobs = recorded_calls[2]
    check_cmd, check_jobs = recorded_calls[3]

    assert wave0_cmd[:4] == ["cargo", "package", "-j", EXPECTED_BOUNDED_JOBS]
    assert "--no-verify" not in wave0_cmd
    assert wave0_jobs == EXPECTED_BOUNDED_JOBS

    assert wave1_cmd[:4] == ["cargo", "package", "-j", EXPECTED_BOUNDED_JOBS]
    assert "--no-verify" in wave1_cmd
    assert "--config" in wave1_cmd
    assert wave1_jobs == EXPECTED_BOUNDED_JOBS

    assert fetch_cmd == ["cargo", "fetch", "--locked"]
    assert fetch_jobs == EXPECTED_BOUNDED_JOBS

    assert check_cmd == [
        "cargo",
        "check",
        "--workspace",
        "--offline",
        "-j",
        EXPECTED_BOUNDED_JOBS,
    ]
    assert check_jobs == EXPECTED_BOUNDED_JOBS


def test_verify_packages_wave0_never_injects_sibling_local_patches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "ferrislm"
    pkg_dir = repo / "target" / "package"
    pkg_dir.mkdir(parents=True)
    sibling = tmp_path / "agy-bridge" / "crates" / "agy-bridge"
    sibling.mkdir(parents=True)
    (sibling / "Cargo.toml").write_text(
        '[package]\nname = "agy-bridge"\nversion = "0.16.7"\n',
        encoding="utf-8",
    )

    unpacked_src = tmp_path / "src_tar" / f"flm-agy-bridge-{EXPECTED_VERSION}"
    unpacked_src.mkdir(parents=True)
    (unpacked_src / "Cargo.toml").write_text(
        f'[package]\nname = "flm-agy-bridge"\nversion = "{EXPECTED_VERSION}"\n',
        encoding="utf-8",
    )
    archive_path = pkg_dir / f"flm-agy-bridge-{EXPECTED_VERSION}.crate"
    with tarfile.open(archive_path, "w:gz") as tf:
        tf.add(unpacked_src, arcname=f"flm-agy-bridge-{EXPECTED_VERSION}")

    captured_cmds: list[list[str]] = []

    def fake_run(
        cmd: list[str],
        *,
        cwd: str,
        env: dict[str, str],
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        assert check is True
        assert cwd == str(repo)
        assert env[rc.CARGO_BUILD_JOBS_ENV] == EXPECTED_BOUNDED_JOBS
        captured_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(rc.subprocess, "run", fake_run)
    rc.verify_packages(repo, EXPECTED_VERSION, [["flm-agy-bridge"]], verify_unpacked_build=False)

    assert len(captured_cmds) == 1
    assert "--config" not in captured_cmds[0]


def test_real_repository_plan_and_manifest_audit() -> None:
    version, waves, manifest_dirs = rc.load_workspace_graph(REPO_ROOT)
    assert version == EXPECTED_VERSION
    assert len(waves) == EXPECTED_REPO_WAVE_COUNT
    assert sum(len(w) for w in waves) == EXPECTED_REPO_CRATE_COUNT
    rc.audit_manifests(REPO_ROOT, version, manifest_dirs)
    assert cd.check_workspace_dependencies(REPO_ROOT) == []

    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "release_crates.py"), "--plan"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=SUBPROCESS_TIMEOUT_SECONDS,
        env={**os.environ, rc.CARGO_BUILD_JOBS_ENV: EXPECTED_BOUNDED_JOBS},
    )
    plan_lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(plan_lines) == EXPECTED_REPO_WAVE_COUNT
    for idx, line in enumerate(plan_lines):
        assert line.startswith(f"Wave {idx}: ")
        assert " -> " not in line


def test_publish_waves_dry_run_forwards_prior_wave_patches_and_restores_lockfile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "ferrislm"
    repo.mkdir(parents=True)
    sibling = tmp_path / "agy-bridge" / "crates" / "agy-bridge"
    sibling.mkdir(parents=True)
    (sibling / "Cargo.toml").write_text(
        '[package]\nname = "agy-bridge"\nversion = "0.16.7"\n',
        encoding="utf-8",
    )
    lock_path = repo / "Cargo.lock"
    orig_lock = "# original lock\n"
    lock_path.write_text(orig_lock, encoding="utf-8")

    w0_dir = repo / "crates" / "wave0-a"
    w1_dir = repo / "crates" / "wave1-b"
    w0_dir.mkdir(parents=True)
    w1_dir.mkdir(parents=True)

    calls: list[tuple[list[str], str | None]] = []

    def fake_run(
        cmd: list[str],
        *,
        cwd: str,
        env: dict[str, str],
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        assert check is True
        assert cwd == str(repo)
        assert env[rc.CARGO_BUILD_JOBS_ENV] == EXPECTED_BOUNDED_JOBS
        patch_txt = None
        if "--config" in cmd:
            cfg_idx = cmd.index("--config")
            patch_txt = Path(cmd[cfg_idx + 1]).read_text(encoding="utf-8")
            lock_path.write_text(orig_lock + "# mutated\n", encoding="utf-8")
        calls.append((list(cmd), patch_txt))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(rc, "is_version_on_crates_io", lambda _name, _ver: False)
    monkeypatch.setattr(rc.subprocess, "run", fake_run)

    rc.publish_waves(
        repo,
        EXPECTED_VERSION,
        [["wave0-a"], ["wave1-b"]],
        {"wave0-a": w0_dir, "wave1-b": w1_dir},
        dry_run=True,
    )

    assert lock_path.read_text(encoding="utf-8") == orig_lock
    assert len(calls) == 2
    assert "--config" not in calls[0][0]
    assert "--no-verify" not in calls[0][0]
    assert "--no-verify" in calls[1][0]
    assert calls[1][1] is not None
    assert "agy-bridge" not in calls[1][1]
    assert f'wave0-a = {{ path = "{w0_dir.resolve().as_posix()}" }}' in calls[1][1]


def test_live_publish_is_forbidden_in_api_and_cli(tmp_path: Path) -> None:
    with pytest.raises(
        RuntimeError,
        match="Live crates.io publishing is disabled; only --dry-run verification is permitted",
    ):
        rc.publish_waves(
            tmp_path,
            EXPECTED_VERSION,
            [["wave0-a"]],
            dry_run=False,
        )

    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "release_crates.py"), "--publish"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=SUBPROCESS_TIMEOUT_SECONDS,
    )
    assert proc.returncode != 0
    assert "unrecognized arguments: --publish" in proc.stderr
