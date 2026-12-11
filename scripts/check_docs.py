#!/usr/bin/env python3
"""Enforce AGENTS.md documentation integrity: links, inline-code paths, crate parity, script/gate parity.

Link and path rules (top-level ``*.md`` and ``docs/**/*.md``; ``TODO*.md`` excluded):

* Every relative Markdown link must resolve inside the repository. Inline code is *masked*, not
  stripped, before links are extracted, so ``[`symbol`](path)`` links are checked like any other.
* An inline-code span that reads like a repository path — its first segment is one of
  ``CONVENTIONAL_PATH_ROOTS`` or it starts with ``./`` / ``../`` — must name something that exists:
  relative to the repository root, relative to the document, or as a path suffix of a real
  repository path (so crate-relative ``src/lib.rs`` / ``tests/test_x.rs`` mentions keep passing).
  ``HISTORICAL_DOC_DIRS`` archives describe past tree states and are exempt from this rule only.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

TODO_FILE_RE = re.compile(r"^TODO.*\.md$")
FENCE_RE = re.compile(r"^\s*`{3,}")
INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
HTML_IMG_SRC_RE = re.compile(r"""<img\b[^>]*\bsrc=["']([^"']+)["']""", re.IGNORECASE)
EXTERNAL_LINK_PREFIXES = ("http://", "https://", "mailto:", "#", "file://")
PATH_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.@+-]+$")
LINE_SUFFIX_RE = re.compile(r":L?\d+(?:-L?\d+)?$")
ANCHOR_SUFFIX_RE = re.compile(r"#.*$")
CONVENTIONAL_PATH_ROOTS = frozenset(
    {
        "app",
        "assets",
        "benches",
        "crates",
        "docs",
        "examples",
        "landing",
        "prompts",
        "scripts",
        "shaders",
        "src",
        "tests",
    }
)
GENERATED_OUTPUT_SEGMENTS = frozenset({"build", "major_screens_audit", "node_modules", "target"})
INDEX_SKIP_DIRS = frozenset(
    {
        ".dart_tool",
        ".git",
        ".gradle",
        ".pytest_cache",
        ".venv",
        "__pycache__",
        "build",
        "ephemeral",
        "major_screens_audit",
        "models",
        "node_modules",
        "playwright-report",
        "target",
        "target_test",
        "test-results",
        "venv",
    }
)
HISTORICAL_DOC_DIRS = ("docs/roadmap/",)
NON_PATH_CHARS = frozenset("*?{}<>$~|\"'\\`, ")
ELLIPSIS = "…"
MIN_PATH_SEGMENTS = 2
MASK_CHAR = "x"


@dataclass(frozen=True)
class DocIssue:
    """One broken link or phantom path found in a Markdown file."""

    file: Path
    line: int
    detail: str
    reason: str

    def render(self) -> str:
        """Format the issue as a gate failure line."""
        return f"FAIL: ./{self.file}:{self.line}: {self.detail} ({self.reason})"


@dataclass(frozen=True)
class CodePathCandidate:
    """An inline-code span that reads like a repository-relative path."""

    raw: str
    normalized: str
    anchored: bool


@dataclass(frozen=True)
class PathIndex:
    """Every file and directory of the repository, keyed by basename, as root-relative part tuples."""

    by_basename: dict[str, list[tuple[str, ...]]]

    @classmethod
    def build(cls, root: Path) -> PathIndex:
        """Walk the repository once, skipping VCS metadata and build outputs."""
        by_basename: dict[str, list[tuple[str, ...]]] = {}
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in INDEX_SKIP_DIRS]
            rel_parts = Path(dirpath).relative_to(root).parts
            for name in dirnames + filenames:
                by_basename.setdefault(name, []).append(rel_parts + (name,))
        return cls(by_basename)

    def has_suffix(self, parts: tuple[str, ...]) -> bool:
        """Return whether some real repository path ends with ``parts``."""
        return any(
            len(full) >= len(parts) and full[-len(parts) :] == parts
            for full in self.by_basename.get(parts[-1], ())
        )


def extract_section(text: str, start_pattern: str, end_pattern: str) -> str:
    """Extract lines between start_pattern and end_pattern inclusive."""
    lines = text.splitlines()
    collecting = False
    collected: list[str] = []
    start_re = re.compile(start_pattern)
    end_re = re.compile(end_pattern)
    for line in lines:
        if start_re.match(line):
            collecting = True
        if collecting:
            collected.append(line)
            if end_re.match(line) and len(collected) > 1:
                break
    return "\n".join(collected)


def markdown_files(root: Path) -> list[Path]:
    """Top-level and docs/ Markdown files subject to the link and path checks."""
    md_files: list[Path] = sorted(root.glob("*.md"))
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        md_files.extend(sorted(docs_dir.rglob("*.md")))
    return [f for f in md_files if not TODO_FILE_RE.match(f.name)]


def prose_lines(text: str) -> list[tuple[int, str]]:
    """Numbered lines outside fenced code blocks."""
    kept: list[tuple[int, str]] = []
    in_fence = False
    for idx, line in enumerate(text.splitlines(), 1):
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence:
            kept.append((idx, line))
    return kept


def mask_inline_code(line: str) -> str:
    """Replace inline code spans with same-length filler so link structure around them survives."""
    return INLINE_CODE_RE.sub(lambda m: MASK_CHAR * len(m.group(0)), line)


def strip_inline_code(line: str) -> str:
    """Drop inline code spans entirely (legacy behaviour kept for historical archives)."""
    return INLINE_CODE_RE.sub("", line)


def link_issues(root: Path, doc: Path, line_no: int, line: str, historical: bool) -> list[DocIssue]:
    """Broken relative links on one prose line."""
    issues: list[DocIssue] = []
    source = strip_inline_code(line) if historical else mask_inline_code(line)
    candidates = [m.group(1).strip() for m in LINK_RE.finditer(source)]
    candidates.extend(m.group(1).strip() for m in HTML_IMG_SRC_RE.finditer(source))
    for link in candidates:
        if not link or link.startswith(EXTERNAL_LINK_PREFIXES):
            continue
        clean_link = link.split("#", 1)[0]
        if not clean_link:
            continue
        target = (doc.parent / clean_link).resolve()
        if not target.is_relative_to(root):
            issues.append(DocIssue(doc.relative_to(root), line_no, link, "link escapes the repository"))
        elif not target.exists():
            issues.append(DocIssue(doc.relative_to(root), line_no, link, f"link target does not exist: {target}"))
    return issues


def classify_code_span(span: str) -> CodePathCandidate | None:
    """Decide whether an inline-code span claims a repository path, and normalise it if so."""
    text = span.strip("`").strip()
    if not text or "://" in text or "::" in text or text.startswith("/") or ELLIPSIS in text:
        return None
    if any(ch in NON_PATH_CHARS for ch in text):
        return None
    text = LINE_SUFFIX_RE.sub("", ANCHOR_SUFFIX_RE.sub("", text)).rstrip("/")
    if "/" not in text:
        return None
    anchored = text.startswith(("./", "../"))
    body = [s for s in text.split("/") if s not in (".", "..")]
    if len(body) < MIN_PATH_SEGMENTS or any(not PATH_SEGMENT_RE.match(s) for s in body):
        return None
    if any(set(s) <= {"."} or s in GENERATED_OUTPUT_SEGMENTS for s in body):
        return None
    if anchored or body[0] in CONVENTIONAL_PATH_ROOTS:
        return CodePathCandidate(raw=span, normalized=text, anchored=anchored)
    return None


def code_path_resolves(candidate: CodePathCandidate, root: Path, doc_dir: Path, index: PathIndex) -> bool:
    """Whether a claimed path exists root-relative, document-relative, or as a suffix of a real path."""
    if candidate.anchored:
        target = (doc_dir / candidate.normalized).resolve()
        return not target.is_relative_to(root) or target.exists()
    if (root / candidate.normalized).exists() or (doc_dir / candidate.normalized).exists():
        return True
    return index.has_suffix(tuple(candidate.normalized.split("/")))


def code_path_issues(root: Path, doc: Path, line_no: int, line: str, index: PathIndex) -> list[DocIssue]:
    """Phantom repository paths written inside backticks on one prose line."""
    issues: list[DocIssue] = []
    for match in INLINE_CODE_RE.finditer(line):
        candidate = classify_code_span(match.group(0))
        if candidate is not None and not code_path_resolves(candidate, root, doc.parent, index):
            issues.append(DocIssue(doc.relative_to(root), line_no, candidate.raw, "path does not exist in the repository"))
    return issues


def check_markdown_links(root: Path) -> bool:
    """Verify relative links and inline-code paths in top-level and docs/ markdown files."""
    print("Checking markdown links and inline-code paths...")
    index = PathIndex.build(root)
    issues: list[DocIssue] = []
    for doc in markdown_files(root):
        historical = doc.relative_to(root).as_posix().startswith(HISTORICAL_DOC_DIRS)
        for line_no, line in prose_lines(doc.read_text(encoding="utf-8")):
            issues.extend(link_issues(root, doc, line_no, line, historical))
            if not historical:
                issues.extend(code_path_issues(root, doc, line_no, line, index))
    for issue in issues:
        print(issue.render())
    return bool(issues)


def check_crates(root: Path, agents_text: str, design_text: str) -> bool:
    """Verify crate tables in AGENTS.md and DESIGN.md match crates/ directory."""
    print("Checking crates in AGENTS.md and DESIGN.md...")
    failed = False
    agents_sec = extract_section(agents_text, r"^## 2\.", r"^## 3\.")
    design_sec = extract_section(design_text, r"^### 3\.1", r"^### 3\.4")

    row_re = re.compile(r"^\s*\|\s*\[?`([a-z0-9-]+)/?`?\]?")
    crates_mentioned: set[str] = set()
    for line in (agents_sec + "\n" + design_sec).splitlines():
        m = row_re.match(line)
        if m:
            crate_name = m.group(1)
            if crate_name != "app":
                crates_mentioned.add(crate_name)

    for c in sorted(crates_mentioned):
        crate_dir = root / "crates" / c
        if not crate_dir.is_dir() or not (crate_dir / "Cargo.toml").is_file():
            print(f"FAIL: Crate {c} is mentioned in table but has no crates/{c}/Cargo.toml")
            failed = True

    crates_dir = root / "crates"
    if crates_dir.is_dir():
        for item in sorted(crates_dir.iterdir()):
            if not item.is_dir() or not (item / "Cargo.toml").is_file():
                continue
            c = item.name
            pat = re.compile(rf"\b{re.escape(c)}\b")
            if not pat.search(agents_sec):
                print(f"FAIL: Crate {c} found in crates/ but not in AGENTS.md §2 table")
                failed = True
            if not pat.search(design_sec):
                print(f"FAIL: Crate {c} found in DESIGN.md §3.1/3.3 table")
                failed = True

    return failed


def check_scripts_and_gates(root: Path, agents_text: str, justfile_text: str) -> bool:
    """Verify scripts/*.py and justfile lint gates are documented in AGENTS.md."""
    print("Checking scripts in AGENTS.md...")
    failed = False

    scripts_dir = root / "scripts"
    for s in sorted(scripts_dir.glob("*.py")):
        if s.name.startswith("_") or "_lib" in s.name:
            continue
        base = s.name
        if base not in agents_text and f"scripts/{base}" not in justfile_text:
            print(f"FAIL: Script scripts/{base} is not mentioned in AGENTS.md or justfile")
            failed = True

    script_ref_re = re.compile(r"\bscripts/[a-z0-9_-]+\.py\b")
    for s_rel in sorted(set(script_ref_re.findall(agents_text))):
        if not (root / s_rel).is_file():
            print(f"FAIL: Script {s_rel} mentioned in AGENTS.md but does not exist")
            failed = True

    for line in justfile_text.splitlines():
        if line.startswith("lint:"):
            gates_str = line.split(":", 1)[1].strip()
            for gate in gates_str.split():
                if gate.startswith("flutter-"):
                    continue
                if not re.search(rf"\b{re.escape(gate)}\b", agents_text):
                    print(f"FAIL: lint gate '{gate}' not mentioned in AGENTS.md")
                    failed = True
            break

    for s_rel in sorted(set(script_ref_re.findall(justfile_text))):
        if not (root / s_rel).is_file():
            print(f"FAIL: Script {s_rel} mentioned in justfile but does not exist")
            failed = True

    return failed


def check_included_markdown_fences(root: Path) -> bool:
    print("Checking markdown fences in doc strings...")
    failed = False
    doc_re = re.compile(r'#!?\[doc\s*=\s*include_str!\s*\(\s*"([^"]+)"\s*\)\s*\]')
    crates_dir = root / "crates"
    
    if not crates_dir.is_dir():
        return failed
        
    for rust_file in crates_dir.rglob("*.rs"):
        content = rust_file.read_text(encoding="utf-8")
        for match in doc_re.finditer(content):
            target_path = match.group(1)
            target = rust_file.parent / target_path
            
            if not target.is_file():
                continue
                
            md_content = target.read_text(encoding="utf-8")
            for i, line in enumerate(md_content.splitlines()):
                if line.strip().startswith("````"):
                    print(f"FAIL: {target} contains four-backtick fence at line {i+1} (included by {rust_file.relative_to(root)})")
                    failed = True
    return failed

def check_markdown_doc_fences(root: Path) -> bool:
    """Verify markdown files close all fenced code blocks and never put info strings on closing fences."""
    print("Checking markdown code fence integrity across docs...")
    failed = False
    md_files: list[Path] = sorted(root.glob("*.md"))
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        md_files.extend(sorted(docs_dir.rglob("*.md")))

    fence_re = re.compile(r"^(\s*)(`{3,})(.*)$")
    for f in md_files:
        rel = f.relative_to(root)
        in_fence = False
        open_ticks = 0
        open_line = 0
        for idx, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            m = fence_re.match(line)
            if not m:
                continue
            ticks = len(m.group(2))
            info = m.group(3).strip()
            if not in_fence:
                in_fence = True
                open_ticks = ticks
                open_line = idx
            elif ticks >= open_ticks:
                if info:
                    print(f"FAIL: Closing fence has info string '{info}' in ./{rel}:{idx} (opened at L{open_line})")
                    failed = True
                in_fence = False
                open_ticks = 0
        if in_fence:
            print(f"FAIL: Unclosed code fence in ./{rel} (opened at L{open_line})")
            failed = True
    return failed


def check_duplicate_heading_numbers(root: Path) -> bool:
    """Verify no Markdown file repeats the same numbered section heading (L97.C.4)."""
    print("Checking for duplicate numbered headings in Markdown files...")
    failed = False
    heading_re = re.compile(r"^#{2,6}\s+(\d+\.\d+(?:\.\d+)*)\b")
    for doc in markdown_files(root):
        rel = doc.relative_to(root)
        seen: dict[str, int] = {}
        for line_no, line in prose_lines(doc.read_text(encoding="utf-8")):
            m = heading_re.match(line)
            if not m:
                continue
            sec = m.group(1)
            if sec in seen:
                print(
                    f"FAIL: ./{rel}:{line_no}: duplicate heading number '§{sec}' "
                    f"(first defined at line {seen[sec]})"
                )
                failed = True
            else:
                seen[sec] = line_no
    return failed



def check_git_conflict_markers(root: Path) -> bool:
    print("Checking for git merge conflict markers...")
    ok = True
    candidate_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in INDEX_SKIP_DIRS and not d.startswith("target")
        )
        for fname in sorted(filenames):
            candidate_files.append(Path(dirpath) / fname)
    for p in candidate_files:
        if p.suffix not in (".rs", ".dart", ".md", ".toml", ".py", ".wgsl", ".json", ".yaml", ".yml", ".js", ".ts"):
            continue
        if p.name in ("check_docs.py", "lint_hygiene.py") or "subagent-safety" in p.name:
            continue
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
        except Exception:
            continue
        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if (
                line.startswith("<<<<<<< ")
                or line == "======="
                or stripped == "\\======="
                or line.startswith(">>>>>>> ")
                or stripped.startswith("> > > > > > > ")
            ):
                print(f"FAIL: {p.relative_to(root)}:{idx}: unresolved git conflict marker: {line[:40]}")
                ok = False
    return ok

def main() -> int:
    root = Path(__file__).resolve().parent.parent
    agents_text = (root / "AGENTS.md").read_text(encoding="utf-8")
    design_text = (root / "DESIGN.md").read_text(encoding="utf-8")
    justfile_text = (root / "justfile").read_text(encoding="utf-8")

    failed = False
    if not check_git_conflict_markers(root):
        failed = True
    if check_markdown_links(root):
        failed = True
    if check_duplicate_heading_numbers(root):
        failed = True
    if check_crates(root, agents_text, design_text):
        failed = True
    if check_scripts_and_gates(root, agents_text, justfile_text):
        failed = True
    if check_included_markdown_fences(root):
        failed = True
    if check_markdown_doc_fences(root):
        failed = True


    if failed:
        print("Check docs failed.")
        return 1

    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
