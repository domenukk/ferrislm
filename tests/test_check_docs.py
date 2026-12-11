"""Unit tests for ``scripts/check_docs.py`` — the doc/link/path drift gate.

The checker treats a Markdown link target and a backtick span that looks like a repository path as a
claim that the path exists.  These tests pin the classification rules and run the gate end-to-end on a
throw-away tree so a regression in the rules is caught without touching the real docs.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_docs  # noqa: E402  (path set up above)


@pytest.mark.parametrize(
    ("span", "expected"),
    [
        ("`crates/flm-common/src/lib.rs`", "crates/flm-common/src/lib.rs"),
        ("`crates/flm-common/src/lib.rs:12-14`", "crates/flm-common/src/lib.rs"),
        ("`crates/flm-common/src/lib.rs#L7`", "crates/flm-common/src/lib.rs"),
        ("`src/lib.rs`", "src/lib.rs"),
        ("`docs/design/serve.md`", "docs/design/serve.md"),
        ("`./design/serve.md`", "./design/serve.md"),
        ("`../crates/flm-common/`", "../crates/flm-common"),
    ],
)
def test_classify_code_span_accepts_path_like_spans(span: str, expected: str) -> None:
    candidate = check_docs.classify_code_span(span)
    assert candidate is not None
    assert candidate.normalized == expected
    assert candidate.anchored == expected.startswith((".", ".."))


@pytest.mark.parametrize(
    "span",
    [
        "`lib.rs`",  # single segment: never a claim
        "`worker/slice.rs`",  # first segment is not a conventional root and not anchored
        "`flm_common::spec::AttentionSpec`",  # Rust path
        "`crates/flm-web/shaders/*.wgsl`",  # glob
        "`crates/{flm-common,flm-ops}/src`",  # brace expansion
        "`crates/flm-common/src/…`",  # ellipsis
        "`https://example.com/docs/x.md`",  # URL
        "`/usr/share/vulkan/icd.d/lvp_icd.json`",  # absolute host path
        "`target/debug/flm`",  # build output
        "`ls app/rust_builder`",  # shell command (contains a space)
    ],
)
def test_classify_code_span_rejects_non_claims(span: str) -> None:
    assert check_docs.classify_code_span(span) is None


def test_mask_inline_code_keeps_links_and_length() -> None:
    line = "see [`Model`](design/model_architecture.md) and `crates/x/y.rs`"
    masked = check_docs.mask_inline_code(line)
    assert len(masked) == len(line)
    assert "(design/model_architecture.md)" in masked
    assert "crates/x/y.rs" not in masked
    assert check_docs.LINK_RE.search(masked) is not None
    assert check_docs.LINK_RE.search(check_docs.strip_inline_code(line)) is None


def _make_repo(tmp_path: pathlib.Path) -> pathlib.Path:
    (tmp_path / "crates" / "flm-common" / "src").mkdir(parents=True)
    (tmp_path / "crates" / "flm-common" / "src" / "lib.rs").write_text("", encoding="utf-8")
    (tmp_path / "docs" / "design").mkdir(parents=True)
    (tmp_path / "docs" / "roadmap").mkdir(parents=True)
    (tmp_path / "docs" / "design" / "serve.md").write_text("# serve\n", encoding="utf-8")
    return tmp_path


def test_path_index_and_resolution(tmp_path: pathlib.Path) -> None:
    root = _make_repo(tmp_path)
    index = check_docs.PathIndex.build(root)
    assert index.has_suffix(("src", "lib.rs"))
    assert index.has_suffix(("flm-common", "src", "lib.rs"))
    assert not index.has_suffix(("src", "main.rs"))
    doc_dir = root / "docs" / "design"

    def resolves(span: str) -> bool:
        candidate = check_docs.classify_code_span(span)
        assert candidate is not None
        return check_docs.code_path_resolves(candidate, root, doc_dir, index)

    assert resolves("`crates/flm-common/src/lib.rs`")  # root-relative
    assert resolves("`src/lib.rs`")  # crate-relative suffix
    assert resolves("`../design/serve.md`")  # anchored, document-relative
    assert not resolves("`crates/flm-common/src/main.rs`")
    assert not resolves("`./sub/missing.md`")
    assert check_docs.classify_code_span("`./missing.md`") is None  # below MIN_PATH_SEGMENTS: not a claim


def test_check_markdown_links_end_to_end(tmp_path: pathlib.Path) -> None:
    root = _make_repo(tmp_path)
    clean = "Read [`serve`](design/serve.md) and `crates/flm-common/src/lib.rs`.\n"
    fenced = "```text\n`crates/nope/x.rs` inside a fence is ignored\n```\n"
    (root / "docs" / "clean.md").write_text(clean + fenced, encoding="utf-8")
    assert check_docs.check_markdown_links(root) is False

    (root / "docs" / "drift.md").write_text(
        "Phantom `crates/flm-common/src/gone.rs` and [broken](design/missing.md).\n", encoding="utf-8"
    )
    assert check_docs.check_markdown_links(root) is True

    (root / "docs" / "drift.md").unlink()
    (root / "docs" / "roadmap" / "archive.md").write_text(
        "Historical `crates/flm-common/src/gone.rs` is exempt, but [links](missing.md) are not.\n",
        encoding="utf-8",
    )
    assert check_docs.check_markdown_links(root) is True
    (root / "docs" / "roadmap" / "archive.md").write_text(
        "Historical `crates/flm-common/src/gone.rs` is exempt.\n", encoding="utf-8"
    )
    assert check_docs.check_markdown_links(root) is False
