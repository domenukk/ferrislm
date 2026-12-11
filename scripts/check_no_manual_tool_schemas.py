#!/usr/bin/env python3
"""Enforce derived tool schemas via #[derive(schemars::JsonSchema)] + ToolSpec::from_schema."""

from __future__ import annotations

import os
import re
import sys

CRATES_DIR = "crates"
RUST_EXT = ".rs"
FORBIDDEN_MANUAL_SCHEMA_TOKENS = ("ParametersSchema", "PropertySchema")
INLINE_TOOL_SCHEMA_SUBPATH = "flm-agent/src/tools"
POST_EDIT_HOOK_SUFFIX = "post_edit_hook.rs"
INLINE_OBJECT_TYPE_LITERAL = '"type": "object"'
INLINE_PROPERTIES_LITERAL = '"properties":'
DIRECT_SCHEMA_FOR_MACRO = "schemars::schema_for!"

# Genuine non-tool JSON Schema emitters:
# - crates/flm-config/src/loader/loader_schema.rs (`agent.toml` configuration schema)
# - crates/flm-agent/src/parsing/grammar_automaton.rs (dynamic runtime grammar envelope synthesizer)
NON_TOOL_SCHEMA_ALLOWLIST: frozenset[str] = frozenset(
    {
        "crates/flm-agent/src/parsing/grammar_automaton.rs",
        "crates/flm-config/src/loader/loader_schema.rs",
    }
)

LINE_COMMENT_RE = re.compile(r"//[^\n]*")
BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
MANUAL_SCHEMA_STRUCT_RE = re.compile(
    r"\bstruct\s+"
    r"(?="
    r"\w*(?:Schema|Property|Properties|ObjectType|EmptyObject)\w*\b"
    r"|\w+\b[^{;]*\{[^}]*(?:\b(?:schema_type|properties|required|items|additional_properties)\s*:|"
    r"\"(?:\$schema|\$defs|definitions|additionalProperties|oneOf|anyOf|allOf)\")"
    r")"
    r"(?P<name>\w+)\b[^{;]*\{[^}]*#\[serde\([^\]]*\brename\s*=\s*\"type\"",
    re.DOTALL,
)


def strip_rust_comments(source: str) -> str:
    without_block = BLOCK_COMMENT_RE.sub("", source)
    return LINE_COMMENT_RE.sub("", without_block)


def check() -> int:
    errors = 0
    for root, _, files in sorted(os.walk(CRATES_DIR)):
        for file in sorted(files):
            if not file.endswith(RUST_EXT):
                continue
            path = os.path.join(root, file).replace("\\", "/")
            with open(path, "r", encoding="utf-8") as handle:
                content = handle.read()

            code = strip_rust_comments(content)

            if any(token in code for token in FORBIDDEN_MANUAL_SCHEMA_TOKENS):
                print(f"ERROR: {path} contains ParametersSchema or PropertySchema")
                errors += 1

            if path not in NON_TOOL_SCHEMA_ALLOWLIST:
                for match in MANUAL_SCHEMA_STRUCT_RE.finditer(code):
                    struct_name = match.group("name")
                    print(
                        f"ERROR: {path} defines manual schema struct '{struct_name}' with "
                        '#[serde(rename = "type")]; derive schemars::JsonSchema and use '
                        "ToolSpec::from_schema instead"
                    )
                    errors += 1

            if INLINE_TOOL_SCHEMA_SUBPATH in path or path.endswith(POST_EDIT_HOOK_SUFFIX):
                if INLINE_OBJECT_TYPE_LITERAL in code and INLINE_PROPERTIES_LITERAL in code:
                    print(f"ERROR: {path} contains inline json schema for a tool")
                    errors += 1
                if DIRECT_SCHEMA_FOR_MACRO in code:
                    print(
                        f"ERROR: {path} calls schemars::schema_for! directly; use "
                        "ToolSpec::for_rust_tool / ToolSpec::from_rust_tool / ToolSpec::from_schema instead"
                    )
                    errors += 1

    return 1 if errors > 0 else 0


if __name__ == "__main__":
    sys.exit(check())
