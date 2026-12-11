#!/usr/bin/env python3
"""Unit and Gate-R tests for `scripts/_repo_files.py` (`L174.F.1`)."""

from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SCRIPTS_DIR.parent


def _load_repo_files_module() -> ModuleType:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import _repo_files

    return _repo_files


rf = _load_repo_files_module()

GIT_EXECUTABLE = "git"
MD_SUFFIX = ".md"
NUL_BYTE = b"\0"
CANONICAL_DOC_NAME = "AGENTS.md"
SYMLINK_DOC_NAME = "AGENT.md"
UNTRACKED_SYMLINK_NAME = "UNTRACKED_AGENT.md"
BROKEN_SYMLINK_NAME = "BROKEN_LINK.md"
MISSING_TARGET_NAME = "DOES_NOT_EXIST.md"
SYMLINK_DIR_NAME = "linked_docs"
EXTERNAL_DOC_NAME = "EXTERNAL.md"
EXCLUDED_DIR_NAME = "node_modules"
IGNORED_DOC_NAME = "ignored.md"
TRACKED_REPO_SYMLINKS = (
    "AGENT.md",
    "crates/LICENSE",
    "fuzz/Cargo.lock",
)
TRACKED_REPO_CANONICAL_TARGETS = (
    "AGENTS.md",
    "LICENSE",
    "Cargo.lock",
)
SUBPROCESS_TIMEOUT_SECONDS = 30


def _run_git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [GIT_EXECUTABLE, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
        timeout=SUBPROCESS_TIMEOUT_SECONDS,
    )


class TestRepoFilesSymlinkExclusion(unittest.TestCase):
    def test_is_regular_non_symlink_file_helper(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            scratch = Path(raw_tmp)
            regular_file = scratch / CANONICAL_DOC_NAME
            regular_file.write_text("# Regular\n", encoding="utf-8")
            valid_symlink = scratch / SYMLINK_DOC_NAME
            valid_symlink.symlink_to(CANONICAL_DOC_NAME)
            broken_symlink = scratch / BROKEN_SYMLINK_NAME
            broken_symlink.symlink_to(MISSING_TARGET_NAME)
            regular_dir = scratch / "subdir"
            regular_dir.mkdir()
            symlink_dir = scratch / SYMLINK_DIR_NAME
            symlink_dir.symlink_to(regular_dir, target_is_directory=True)

            self.assertTrue(rf._is_regular_non_symlink_file(regular_file))
            self.assertFalse(rf._is_regular_non_symlink_file(valid_symlink))
            self.assertFalse(rf._is_regular_non_symlink_file(broken_symlink))
            self.assertFalse(rf._is_regular_non_symlink_file(regular_dir))
            self.assertFalse(rf._is_regular_non_symlink_file(symlink_dir))

    def test_git_backed_repo_excludes_tracked_untracked_and_broken_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp_root = Path(raw_tmp) / "git_repo"
            tmp_root.mkdir()
            init_res = _run_git(tmp_root, "init", "-q")
            self.assertEqual(init_res.returncode, 0)

            canonical_doc = tmp_root / CANONICAL_DOC_NAME
            canonical_doc.write_text("# Canonical Agents Guide\n", encoding="utf-8")
            (tmp_root / SYMLINK_DOC_NAME).symlink_to(CANONICAL_DOC_NAME)
            (tmp_root / BROKEN_SYMLINK_NAME).symlink_to(MISSING_TARGET_NAME)

            add_res = _run_git(
                tmp_root,
                "add",
                CANONICAL_DOC_NAME,
                SYMLINK_DOC_NAME,
                BROKEN_SYMLINK_NAME,
            )
            self.assertEqual(add_res.returncode, 0)

            # Also place an untracked symlink (`--others --exclude-standard`) in the work tree.
            (tmp_root / UNTRACKED_SYMLINK_NAME).symlink_to(CANONICAL_DOC_NAME)

            git_found = rf._git_tracked_and_untracked(tmp_root)
            self.assertIsNotNone(git_found)
            self.assertEqual(git_found, [canonical_doc])
            self.assertEqual(
                rf.repo_files(tmp_root, suffixes={MD_SUFFIX}),
                [canonical_doc],
            )

    def test_walk_fallback_excludes_file_broken_and_directory_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as raw_tmp:
            scratch = Path(raw_tmp)
            tmp_root = scratch / "plain_checkout"
            external_dir = scratch / "external_docs"
            tmp_root.mkdir()
            external_dir.mkdir()

            canonical_doc = tmp_root / CANONICAL_DOC_NAME
            canonical_doc.write_text("# Canonical Agents Guide\n", encoding="utf-8")
            (external_dir / EXTERNAL_DOC_NAME).write_text("# External\n", encoding="utf-8")

            (tmp_root / SYMLINK_DOC_NAME).symlink_to(CANONICAL_DOC_NAME)
            (tmp_root / BROKEN_SYMLINK_NAME).symlink_to(MISSING_TARGET_NAME)
            (tmp_root / SYMLINK_DIR_NAME).symlink_to(external_dir, target_is_directory=True)

            excluded_dir = tmp_root / EXCLUDED_DIR_NAME
            excluded_dir.mkdir()
            (excluded_dir / IGNORED_DOC_NAME).write_text("# Ignored\n", encoding="utf-8")

            captured_out = io.StringIO()
            captured_err = io.StringIO()
            with redirect_stdout(captured_out), redirect_stderr(captured_err):
                self.assertIsNone(rf._git_tracked_and_untracked(tmp_root))
                self.assertEqual(rf._walk(tmp_root), [canonical_doc])
                self.assertEqual(
                    rf.repo_files(tmp_root, suffixes={MD_SUFFIX}),
                    [canonical_doc],
                )
            self.assertEqual(captured_out.getvalue(), "")
            self.assertIn("falling back to directory walk", captured_err.getvalue())

    def test_cli_suffix_md_nul_excludes_symlinks_on_real_repo(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "_repo_files.py"),
                "--suffix",
                MD_SUFFIX,
                "--nul",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            check=True,
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
        raw_output = completed.stdout
        self.assertTrue(raw_output.endswith(NUL_BYTE))
        rel_paths = [
            segment.decode("utf-8")
            for segment in raw_output.split(NUL_BYTE)
            if segment
        ]
        rel_path_set = set(rel_paths)
        self.assertTrue(
            CANONICAL_DOC_NAME in rel_path_set,
            f"Expected {CANONICAL_DOC_NAME} in CLI --suffix .md --nul output",
        )
        self.assertFalse(
            SYMLINK_DOC_NAME in rel_path_set,
            f"Symbolic link {SYMLINK_DOC_NAME} must be excluded from CLI --suffix .md --nul output",
        )
        for rel_path in rel_paths:
            full_path = REPO_ROOT / rel_path
            self.assertFalse(
                full_path.is_symlink(),
                f"CLI output included symbolic link: {rel_path}",
            )
            self.assertTrue(full_path.is_file())

    def test_real_repo_excludes_all_tracked_symlinks_and_retains_targets(self) -> None:
        all_rel_paths = {
            path.relative_to(REPO_ROOT).as_posix()
            for path in rf.repo_files(REPO_ROOT)
        }
        for canonical_target in TRACKED_REPO_CANONICAL_TARGETS:
            self.assertTrue(
                canonical_target in all_rel_paths,
                f"Expected canonical file {canonical_target} in repo_files(REPO_ROOT)",
            )
        for symlink_rel in TRACKED_REPO_SYMLINKS:
            self.assertTrue((REPO_ROOT / symlink_rel).is_symlink())
            self.assertFalse(
                symlink_rel in all_rel_paths,
                f"Tracked symlink {symlink_rel} must be excluded from repo_files(REPO_ROOT)",
            )


if __name__ == "__main__":
    unittest.main()
