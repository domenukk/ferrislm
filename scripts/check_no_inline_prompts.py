#!/usr/bin/env python3
"""Enforce docs/design/engineering_standards.md §13.9 / TODO L30.6: no prompt-shaped string literals in crates/**/*.rs."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

# Tracked open offenders from L30.8 pending extraction to prompts/.
# Once L30.8 extracts them, remove them from this set to ratchet down to zero.
TRACKED_L30_8_FILES = set()

# Explicit allowlist per L30.6 / L30.9:
# - tests/fixtures/
# - crates/flm-tokenizer/src/chat_template_dialects/harmony.rs (canonical OpenAI Harmony wire header)
ALLOWLIST_PREFIXES = (
    "tests/fixtures/",
    "crates/flm-testkit/",
    "crates/flm-tokenizer/src/chat_template_dialects/harmony.rs",
)


def is_allowlisted(rel_path: str) -> bool:
    """Return True if path is allowlisted or inside tests/."""
    if "/tests/" in rel_path or rel_path.startswith(ALLOWLIST_PREFIXES):
        return True
    return False


def scan_file(file_path: Path, root: Path) -> list[str]:
    """Scan a single .rs file for prompt-shaped literals. Return list of hit descriptions."""
    rel = file_path.relative_to(root).as_posix()
    if is_allowlisted(rel) or "frb_generated" in rel:
        return []

    text = file_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    comment_re = re.compile(r"^\s*(//|/\*|\*)")
    cfg_test_re = re.compile(r"^\s*#\[cfg\(test\)\]")
    prompt_sentence_re = re.compile(
        r'"(You are [A-Za-z0-9 ,.\'-]{10,}|Summarize the following[^"]+|To invoke tools, output[^"]+|You have access to tools\.[^"]+)"'
    )
    sys_prompt_field_re = re.compile(r'system_prompt\s*:\s*"[^"]{15,}"')
    const_prompt_re = re.compile(
        r'const\s+([A-Z0-9_]*PROMPT[A-Z0-9_]*)\s*:\s*&str\s*=\s*"([^"]{25,})"'
    )
    fn_render_re = re.compile(r"fn\s+render_default_system_prompt\b")

    hits: list[str] = []
    for idx, line in enumerate(lines, start=1):
        if cfg_test_re.match(line):
            # Stop scanning once inline unit test module starts
            break
        if comment_re.match(line):
            continue

        if prompt_sentence_re.search(line):
            hits.append(f"{rel}:{idx}: prompt sentence literal: {line.strip()}")
        elif sys_prompt_field_re.search(line):
            hits.append(f"{rel}:{idx}: inline system_prompt field: {line.strip()}")
        elif fn_render_re.search(line):
            hits.append(f"{rel}:{idx}: duplicate system prompt renderer: {line.strip()}")
        else:
            m_const = const_prompt_re.search(line)
            if m_const:
                name, val = m_const.group(1), m_const.group(2)
                if not name.startswith(("ERR_", "MSG_", "METRIC_", "BENCHMARK_", "STANDARD_")) and " " in val:
                    hits.append(f"{rel}:{idx}: const {name} prompt sentence: {line.strip()}")

    return hits


def check_unreferenced_prompts(root: Path) -> int:
    """Verify that every prompts/**/*.tmpl.md file is include_template!'d and rendered by production Rust code (L75.K.2)."""
    prompts_dir = root / "crates" / "flm-agent" / "prompts"
    tmpl_files = sorted(prompts_dir.rglob("*.tmpl.md"))
    src_files = sorted((root / "crates").glob("*/src/**/*.rs"))

    src_contents: dict[str, str] = {}
    for sf in src_files:
        rel_sf = sf.relative_to(root).as_posix()
        src_contents[rel_sf] = sf.read_text(encoding="utf-8")

    include_re = re.compile(
        r'include_template!\(\s*"[^"]*prompts/([^"]+)"\s*=>\s*([A-Za-z0-9_]+)\s*\)'
    )
    included_map: dict[str, tuple[str, str]] = {}
    for rel_sf, content in src_contents.items():
        for m in include_re.finditer(content):
            tmpl_rel, module_ident = m.group(1), m.group(2)
            included_map[tmpl_rel] = (module_ident, rel_sf)

    unreferenced: list[str] = []
    for tf in tmpl_files:
        rel_tf = tf.relative_to(prompts_dir).as_posix()
        if rel_tf not in included_map:
            unreferenced.append(f"prompts/{rel_tf} (missing include_template! in crates/*/src/)")
            continue

        module_ident, def_file = included_map[rel_tf]
        # Verify the generated module is instantiated via `<module_ident>::Params` or macro in crate sources
        macro_re = re.compile(rf"[,\(]\s*{re.escape(module_ident)}\s*,")
        direct_call = f"{module_ident}::Params"
        is_rendered = any(
            macro_re.search(content) or direct_call in content
            for content in src_contents.values()
        )
        if not is_rendered:
            unreferenced.append(
                f"prompts/{rel_tf} ({module_ident} included in {def_file} but never rendered)"
            )
            continue

        # For tool templates (`tools/<tool>.tmpl.md`), verify renderer is called outside tool_prompts*.rs / prompts/mod.rs
        if rel_tf.startswith("tools/"):
            stem = tf.name[: -len(".tmpl.md")]
            renderer_name = (
                "render_tool_result_cancelled"
                if stem == "tool_result_cancelled"
                else f"render_tool_{stem}_description"
            )
            caller_found = any(
                renderer_name in content
                for path, content in src_contents.items()
                if not path.endswith(
                    (
                        "tool_prompts.rs",
                        "tool_prompts_tail.rs",
                        "prompts/mod.rs",
                        "prompts.rs",
                        "lib.rs",
                    )
                )
            )
            if not caller_found:
                unreferenced.append(
                    f"prompts/{rel_tf} ({renderer_name} has no production caller outside tool_prompts.rs)"
                )

    if unreferenced:
        print("FAILED (--unreferenced): Unreferenced prompt template files found:")
        for item in unreferenced:
            print(f"    {item}")
        return 1

    print(
        f"=== Unreferenced-prompt check PASSED: 0 unreferenced prompt files across {len(tmpl_files)} templates ==="
    )
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    root = Path(__file__).resolve().parent.parent
    strict = "--strict" in sys.argv or os.environ.get("FLM_STRICT_PROMPTS") == "1"
    check_unref = "--unreferenced" in sys.argv

    if check_unref:
        rc = check_unreferenced_prompts(root)
        if rc != 0:
            return rc

    print("=== Checking for inline prompts in Rust sources (docs/design/engineering_standards.md §13.9, L30.6) ===")

    untracked_hits: list[str] = []
    tracked_hits: list[str] = []

    for f in sorted((root / "crates").rglob("*.rs")):
        rel = f.relative_to(root).as_posix()
        file_hits = scan_file(f, root)
        if not file_hits:
            continue
        if rel in TRACKED_L30_8_FILES:
            tracked_hits.extend(file_hits)
        else:
            untracked_hits.extend(file_hits)

    if untracked_hits:
        print("FAILED: Untracked inline prompt literals found in Rust sources:")
        for h in untracked_hits:
            print(f"    {h}")
        print("Move prompt templates to prompts/*.tmpl.md (see docs/design/engineering_standards.md §13.9).")
        return 1

    if tracked_hits:
        if strict:
            print("FAILED (--strict): L30.8 inline prompt literals still present in crates/:")
            for h in tracked_hits:
                print(f"    {h}")
            return 1
        print(
            f"=== Inline-prompt check PASSED (0 untracked inline prompts; {len(tracked_hits)} tracked L30.8 items pending extraction) ==="
        )
        return 0

    print("=== Inline-prompt check PASSED: 0 inline prompts in crates/**/*.rs ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
