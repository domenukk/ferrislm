#!/usr/bin/env python3
"""Enforce Gate F (Fabricated Constants), Gate H (Hardware Honesty), D1-D8, and L38.I3 (TODO L39.4, L39.5)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from _repo_files import repo_files
from check_citations import (
    DESIGN_CHAIN_RE,
    DOC_CHAIN_RE,
    SEC_TOKEN_RE,
    parse_doc_sections,
)

# Rule D1: Known empty/trivial digests forbidden as content/model hashes.
FORBIDDEN_DIGEST_PREFIXES = (
    ("e3b0c44298fc1c14", 'SHA-256 of empty string ""'),
    ("ca978112ca1bbdca", 'SHA-256 of "a"'),
    ("185f8db32271fe25", 'SHA-256 of "Hello"'),
    ("da39a3ee5e6b4b0d", 'SHA-1 of empty string ""'),
    ("d41d8cd98f00b204", 'MD5 of empty string ""'),
)

# Rule D2: Placeholder provenance strings in benchmark records.
PLACEHOLDER_PROVENANCE_PATTERNS = (
    (re.compile(r"\bStandard Baseline Host\b", re.IGNORECASE), "placeholder host 'Standard Baseline Host'"),
    (re.compile(r"\b0123456789abcdef[0-9a-f]*\b", re.IGNORECASE), "placeholder hex commit '0123456789abcdef...'"),
    (re.compile(r"\b([0-9a-f])\1{39}\b", re.IGNORECASE), "all-same-digit 40-hex commit"),
    (re.compile(r"\bexample\.com\b", re.IGNORECASE), "placeholder domain 'example.com'"),
    (re.compile(r"\bPLACEHOLDER\b"), "placeholder token 'PLACEHOLDER'"),
    (re.compile(r"\bCHANGEME\b"), "placeholder token 'CHANGEME'"),
    (re.compile(r"\bUnknown CPU\b", re.IGNORECASE), "placeholder CPU model 'Unknown CPU'"),
    (re.compile(r"\bMock Compute Device\b", re.IGNORECASE), "placeholder device 'Mock Compute Device'"),
    (re.compile(r"\{\{[^}]+\}\}"), "unresolved template marker '{{...}}'"),
)

# Rule D5: Hardware names impossible on a software rasterizer / CPU host.
PHYSICAL_GPU_NAMES_RE = re.compile(
    r"\b(RTX\s*\d+|GeForce|Radeon|A100|H100|Arc\s+A\d+|Apple\s+M[1-4]|M[1-4]\s+(?:Pro|Max|Ultra)|MoltenVK|Snapdragon|Adreno|Mali-G\d+|Dimensity)\b"
)
SOFTWARE_ICD_RE = re.compile(r"\b(llvmpipe|lavapipe|swiftshader|Cpu)\b", re.IGNORECASE)

PENDING_OR_UNVERIFIED_RE = re.compile(
    r"\[(Pending[^\]]*|UNVERIFIED[^\]]*|Specified[^\]]*|Unmeasured[^\]]*)\]|N/A",
    re.IGNORECASE,
)
MPR_HEADER_RE = re.compile(r"(?:MPR:\s*([a-zA-Z0-9_./-]+)|<!--\s*measured:\s*([a-zA-Z0-9_./-]+)\s*-->)")

EMPIRICAL_OR_MEASURED_RE = re.compile(r"\b(empirical|measured)\b", re.IGNORECASE)
PUB_CONST_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?const\s+[A-Z0-9_]+\s*:")

RULE_EXPLANATIONS = {
    "D1": (
        "Digests of well-known inputs presented as content digests (SHA-256 of '', 'a', 'Hello', "
        "SHA-1 of '', MD5 of ''). Suppressed only by a FIXTURE-DIGEST: <reason> comment on the same or preceding line."
    ),
    "D2": (
        "Placeholder identities in a provenance position (e.g. 'Standard Baseline Host', "
        "'0123456789abcdef...', 'example.com', 'PLACEHOLDER', 'CHANGEME', 'Unknown CPU', 'Mock Compute Device')."
    ),
    "D3": (
        "Round-number literals (multiples of 100 >= 100 or short binary fractions 0 < v < 1 where v*64 is integer) "
        "or duplicated columns (expert_cache_hit_rate == prerouter_hit_rate) in results tables or benches/*.json "
        "without a [Pending Physical GPU Target] / [UNVERIFIED] marker."
    ),
    "D4": (
        "A results table in Markdown containing performance units without an MPR header resolving to "
        "benches/mpr/* or a [Pending ...]/[Specified]/[Unmeasured] marker within the 15 preceding lines."
    ),
    "D5": (
        "Hardware name contradicting the recorded ICD: claiming physical GPU/SoC silicon (RTX, Radeon, A100, H100, "
        "Apple M1-M4, Snapdragon, Adreno, Mali) alongside performance numbers when the device is llvmpipe/lavapipe/Cpu "
        "without a [Pending ...] or N/A marker."
    ),
    "D6": (
        "Hardcoded numeric literal assigned to a metric field (*_hit_rate, *_tok_per_sec, *_latency_ms, "
        "cached_tokens: Some(0), dummy_tool) inside a *Report/*Metrics/*Telemetry/*Stats struct in production Rust code "
        "outside #[cfg(test)] and impl Default."
    ),
    "D7": (
        "Zero-weight model (Model::zeros) used in a test function asserting on output identity/values derived from "
        "a forward pass (LOOP.md §5.3)."
    ),
    "D8": (
        "Claimed-but-absent symbols: a backtick-quoted PascalCase identifier on a Markdown line claiming "
        "Implemented/exists/wired/[x] with zero matches in crates/**/*.rs or app/lib/**/*.dart."
    ),
    "L38.I3": (
        "A const or pub const claiming 'Empirical' or 'Measured' in its doc comment cites a nonexistent "
        "DESIGN § or docs/ section."
    ),
    "L114.DART_CONST": (
        "Dart numeric static const whose identifier matches the measurement vocabulary "
        "(*Tokens, *TokensPerSec, *Budget, *LatencyMs, *PerToken) outside pure layout/theme/constants files."
    ),
    "L114.SENTINEL_EQ": (
        "Dart equality comparison against an .initial()/.empty()/.zero() factory result used to choose "
        "a data source (e.g. stats.contextBudget == NerdStatsData.initial().contextBudget)."
    ),
    "L114.RUST_FALLBACK": (
        "Rust map_or/unwrap_or/unwrap_or_default numeric or string literal fallback on a measurement binding "
        "(*_tokens, *_budget, temperature, top_p, token_id, *_ms) or hardcoded context/adapter token budget const."
    ),
    "L153.MPR_PROVENANCE": (
        "Concrete numeric TTFT measurement in an L153 TTFT results table in docs/design/benchmarks_results.md "
        "without citing an existing benches/mpr/*.json MPR record file on disk (or using [Pending Physical GPU Target] / N/A)."
    ),
}

L153_SECTION_RE = re.compile(r"\bL153(?:\.[A-Z0-9]+)*\b")
L153_TTFT_TABLE_HEADER_RE = re.compile(
    r"\b(Cold\s+Launch|Warm\s+Launch|Turn\s*1|Turn\s*5|Tool\s+Loop|Paste\s*16k|TTFT|MPR\s+Record)\b",
    re.IGNORECASE,
)
L153_MEASUREMENT_COL_RE = re.compile(
    r"\b(Cold\s+Launch|Warm\s+Launch|Turn\s*\d+|Tool\s+Loop|Paste|TTFT|Prefill|Restore|Prepare|Lookup|Latency|ms|tok/s)\b",
    re.IGNORECASE,
)
L153_MPR_JSON_RE = re.compile(r"(benches/mpr/[A-Za-z0-9_./-]+\.json)")
L153_CONCRETE_NUM_RE = re.compile(
    r"(?:\b\d+\.\d+\b|\b\d+(?:\.\d+)?\s*(?:ms|µs|us|ns|tok/s)\b)"
)

DART_ALLOWED_CONST_PATHS = (
    "app/lib/src/core/constants/",
    "app/lib/src/features/ferris_game/constants/",
    "app/lib/src/core/services/mock_",
)

DART_MEASUREMENT_CONST_RE = re.compile(
    r"\bstatic\s+const\s+(?:(?:int|double|num)\s+)?([A-Za-z0-9_]*(?:Tokens|TokensPerSec|Budget|LatencyMs|PerToken))\s*=\s*(-?[0-9]+(?:\.[0-9]+)?)\s*;"
)

DART_SENTINEL_EQ_RE = re.compile(
    r"(?:\b[A-Za-z0-9_.]+\s*[!=]=\s*[A-Za-z0-9_]+\.(?:initial|empty|zero)\(\)\.[A-Za-z0-9_.]+|[A-Za-z0-9_]+\.(?:initial|empty|zero)\(\)\.[A-Za-z0-9_.]+\s*[!=]=\s*[A-Za-z0-9_.]+)"
)

RUST_BANNED_BUDGET_CONST_RE = re.compile(
    r"\bconst\s+(DEFAULT_CONTEXT_BUDGET_TOKENS|DEFAULT_MAX_CONTEXT_LENGTH|DEFAULT_ADAPTER_MAX_TOKENS|FABRICATED_[A-Z0-9_]*)\s*:\s*[A-Za-z0-9_]+\s*=\s*([0-9_]+|u32::MAX|usize::MAX)\s*;"
)

RUST_MEASUREMENT_FALLBACK_RE = re.compile(
    r"(?:"
    r"\blet\s+(?:mut\s+)?([A-Za-z0-9_]*(?:_tokens|_budget|temperature|top_p|token_id|_ms))\b[^;\n]*\.\s*(?:map_or|unwrap_or)\s*\(\s*([0-9_]+(?:\.[0-9_]+)?|u32::MAX|usize::MAX|\"[^\"]*\")"
    r"|\bconfig\s*\.\s*(?:map_or|unwrap_or)\s*\(\s*([0-9_]+(?:\.[0-9_]+)?|\"[^\"]*\")\s*,\s*\|[^|]*\|\s*[^)]*(?:temperature|top_p|max_new_tokens|max_tokens)"
    r"|\bTokenCount::new\s*\([^;\n]*\.\s*(?:map_or|unwrap_or)\s*\(\s*(u32::MAX|usize::MAX|[0-9_]+)"
    r"|\.\s*bytes\(\)\s*\.\s*next\(\)\s*\.\s*map_or\s*\([^,]+,\s*u32::from\s*\)"
    r"|\.\s*map_or\s*\(\s*\"flm_sk_token\""
    r")"
)

RUST_L114_ENFORCED_PREFIXES = (
    "crates/flm-ffi/src/",
    "crates/flm-common/src/context_ledger.rs",
    "crates/flm-common/src/sampling/",
    "crates/flm-chat/src/turn/stats.rs",
    "crates/flm-chat/src/turn/nerd_stats.rs",
    "crates/flm-chat/src/types/",
    "crates/flm-agent/src/backend.rs",
    "crates/flm-runtime/src/backend/",
)


def check_l114_file(rel: str, lines: list[str]) -> list[dict]:
    """Check a single Dart or Rust file for L114.E.1 fabrication violations."""
    findings: list[dict] = []
    if rel.endswith(".dart"):
        is_allowed_const_file = any(rel.startswith(p) for p in DART_ALLOWED_CONST_PATHS)
        for lineno, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("//"):
                continue
            if not is_allowed_const_file:
                if m_const := DART_MEASUREMENT_CONST_RE.search(line):
                    ident, val = m_const.group(1), m_const.group(2)
                    findings.append(
                        {
                            "id": "L114.DART_CONST",
                            "path": rel,
                            "line": lineno,
                            "message": f"Frontend measurement estimate constant `{ident} = {val}` is forbidden outside layout/theme constants",
                        }
                    )
            if m_sent := DART_SENTINEL_EQ_RE.search(line):
                findings.append(
                    {
                        "id": "L114.SENTINEL_EQ",
                        "path": rel,
                        "line": lineno,
                        "message": f"Sentinel-comparison reconciliation `{m_sent.group(0).strip()}` is forbidden (Golden Rule 7)",
                    }
                )
    elif rel.endswith(".rs") and "/tests/" not in rel:
        non_test_lines = strip_cfg_test_blocks(lines)
        for lineno, line in non_test_lines:
            stripped = line.strip()
            if stripped.startswith("//"):
                continue
            if m_bconst := RUST_BANNED_BUDGET_CONST_RE.search(line):
                cname, cval = m_bconst.group(1), m_bconst.group(2)
                findings.append(
                    {
                        "id": "L114.RUST_FALLBACK",
                        "path": rel,
                        "line": lineno,
                        "message": f"Hardcoded token budget constant `{cname} = {cval}` is forbidden (L114.E.1)",
                    }
                )
                continue
            if m_fb := RUST_MEASUREMENT_FALLBACK_RE.search(line):
                findings.append(
                    {
                        "id": "L114.RUST_FALLBACK",
                        "path": rel,
                        "line": lineno,
                        "message": f"Measurement fallback literal in `{m_fb.group(0).strip()}` is forbidden (L114.E.1)",
                    }
                )
    return findings


def strip_cfg_test_blocks(lines: list[str]) -> list[tuple[int, str]]:
    """Return (1-based lineno, line) for lines outside #[cfg(test)] modules."""
    result: list[tuple[int, str]] = []
    in_cfg_test = False
    brace_depth = 0
    pending_cfg_test = False

    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("#[cfg(test)]"):
            pending_cfg_test = True
            continue
        if pending_cfg_test:
            if "mod " in stripped or "{" in stripped:
                in_cfg_test = True
                brace_depth = line.count("{") - line.count("}")
                pending_cfg_test = False
                if brace_depth <= 0:
                    in_cfg_test = False
                continue
        if in_cfg_test:
            brace_depth += line.count("{") - line.count("}")
            if brace_depth <= 0:
                in_cfg_test = False
            continue
        result.append((lineno, line))
    return result


def is_short_binary_fraction(val: float) -> bool:
    """Return True if 0 < val < 1 and val * 64 is an exact integer (e.g. 0.9375, 0.5, 0.25)."""
    if not (0.0 < val < 1.0):
        return False
    scaled = val * 64.0
    return abs(scaled - round(scaled)) < 1e-9


def check_json_benchmark_file(rel: str, text: str, lines: list[str]) -> list[dict[str, object]]:
    """Apply D2, D3, D5 checks to JSON files under benches/."""
    findings: list[dict[str, object]] = []
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return findings

    if not isinstance(data, dict):
        return findings

    has_pending_marker = bool(PENDING_OR_UNVERIFIED_RE.search(text))

    # D2: Check provenance object for placeholder identities
    prov = data.get("provenance")
    if isinstance(prov, dict):
        prov_str = json.dumps(prov)
        for pat, desc in PLACEHOLDER_PROVENANCE_PATTERNS:
            if pat.search(prov_str):
                # Find line number
                lineno = 1
                for idx, l in enumerate(lines, 1):
                    if pat.search(l):
                        lineno = idx
                        break
                findings.append(
                    {
                        "id": "D2",
                        "path": rel,
                        "line": lineno,
                        "message": f"Placeholder provenance identity detected: {desc}",
                    }
                )
        # Also check literal "TODO" in provenance values
        for k, v in prov.items():
            if isinstance(v, str) and "TODO" in v:
                findings.append(
                    {
                        "id": "D2",
                        "path": rel,
                        "line": 1,
                        "message": f"Placeholder 'TODO' in provenance field '{k}'",
                    }
                )

    # D3c: Check expert_cache_hit_rate == prerouter_hit_rate identity
    ec_rate = data.get("expert_cache_hit_rate")
    pr_rate = data.get("prerouter_hit_rate")
    if (
        isinstance(ec_rate, (int, float))
        and isinstance(pr_rate, (int, float))
        and ec_rate == pr_rate
        and not has_pending_marker
    ):
        lineno = 1
        for idx, l in enumerate(lines, 1):
            if "prerouter_hit_rate" in l:
                lineno = idx
                break
        findings.append(
            {
                "id": "D3",
                "path": rel,
                "line": lineno,
                "message": (
                    f"Duplicated hit-rate counters: expert_cache_hit_rate ({ec_rate}) == "
                    f"prerouter_hit_rate ({pr_rate}) without [Pending Physical GPU Target] / [UNVERIFIED] marker"
                ),
            }
        )

    # D3a / D3b on float leaves in benches/*.json
    if not has_pending_marker:
        for idx, l in enumerate(lines, 1):
            m_kv = re.search(r'"([a-z0-9_]+)"\s*:\s*([0-9]+\.[0-9]+)\b', l)
            if m_kv:
                key, val_str = m_kv.group(1), m_kv.group(2)
                if key in ("expert_cache_hit_rate", "prerouter_hit_rate", "mb_read_per_token"):
                    continue
                val = float(val_str)
                if val >= 100.0 and val % 100.0 == 0.0:
                    findings.append(
                        {
                            "id": "D3",
                            "path": rel,
                            "line": idx,
                            "message": f"Suspicious round multiple of 100 ({val_str}) in benchmark field '{key}'",
                        }
                    )

    # D5: Hardware contradiction in JSON benchmark file
    driver_str = ""
    if isinstance(prov, dict):
        driver_str = str(prov.get("vulkan_driver_name", "")) + " " + str(prov.get("cpu_model", ""))
    is_software_icd = bool(SOFTWARE_ICD_RE.search(driver_str)) or not driver_str.strip()
    if is_software_icd and not has_pending_marker:
        for idx, l in enumerate(lines, 1):
            m_hw = PHYSICAL_GPU_NAMES_RE.search(l)
            if m_hw and not PENDING_OR_UNVERIFIED_RE.search(l):
                findings.append(
                    {
                        "id": "D5",
                        "path": rel,
                        "line": idx,
                        "message": f"Hardware name '{m_hw.group(1)}' contradicts software/CPU ICD ({driver_str.strip() or 'default llvmpipe'})",
                    }
                )

    return findings


def check_markdown_tables(root: Path, rel: str, lines: list[str]) -> list[dict[str, object]]:
    """Apply D3, D4, D5 checks to Markdown results tables."""
    findings: list[dict[str, object]] = []
    in_code_block = False
    table_start = -1
    table_lines: list[tuple[int, str]] = []

    def process_table(t_start: int, t_lines: list[tuple[int, str]]) -> None:
        if len(t_lines) < 3:
            return
        header_line = t_lines[0][1]
        # Skip audit tables quoting raw JSON fields (e.g. "Value in `benches/...`")
        if "Value in `" in header_line or "Attribution" in header_line:
            return
        # Determine if this table is a benchmark results table
        is_bench_file = rel.startswith("benches/")
        has_unit_col = bool(re.search(r"\|\s*Unit\s*\|", header_line, re.IGNORECASE))
        has_perf_units = bool(
            re.search(r"\b(tok/s|MB/tok|J/token|Prefill\s+Latency|Decode\s+Throughput)\b", "\n".join(x[1] for x in t_lines))
        )
        if not (is_bench_file or (has_unit_col and has_perf_units)):
            return

        # Check preceding 15 lines (and table lines) for MPR or Pending marker
        lookback_start = max(0, t_start - 16)
        preceding_text = "\n".join(lines[lookback_start:t_start])
        table_text = "\n".join(x[1] for x in t_lines)

        mpr_match = MPR_HEADER_RE.search(preceding_text)
        valid_mpr = False
        if mpr_match:
            mpr_id = mpr_match.group(1) or mpr_match.group(2)
            mpr_path = root / "benches" / "mpr" / mpr_id
            if mpr_path.exists() or (root / mpr_id).exists():
                valid_mpr = True
            else:
                findings.append(
                    {
                        "id": "D4",
                        "path": rel,
                        "line": t_start,
                        "message": f"Results table cites nonexistent MPR record '{mpr_id}' under benches/mpr/",
                    }
                )

        has_pending = bool(PENDING_OR_UNVERIFIED_RE.search(preceding_text)) or bool(
            PENDING_OR_UNVERIFIED_RE.search(header_line)
        )
        if not valid_mpr and not has_pending:
            findings.append(
                {
                    "id": "D4",
                    "path": rel,
                    "line": t_start,
                    "message": "Results table missing MPR header or [Pending ...]/[Specified]/[Unmeasured] marker within 15 preceding lines",
                }
            )

        if valid_mpr:
            return

        # D3 & D5 checks on cells of results table
        expert_lru_cells: list[str] = []
        prerouter_cells: list[str] = []
        for lineno, row_text in t_lines[2:]:
            cells = [c.strip() for c in row_text.strip().strip("|").split("|")]
            if not cells:
                continue
            row_label = cells[0]
            if "Expert LRU Hit Rate" in row_label:
                expert_lru_cells = cells[1:]
            elif "Prerouter Hit Rate" in row_label:
                prerouter_cells = cells[1:]

            for cell in cells[1:]:
                if PENDING_OR_UNVERIFIED_RE.search(cell) or PENDING_OR_UNVERIFIED_RE.search(row_text):
                    continue
                # Check D3a: round multiple of 100 float literal (e.g. 20000.00, 3000.00, 1500.0)
                for m_num in re.finditer(r"\b([0-9]+\.[0-9]+)\b", cell):
                    num_str = m_num.group(1)
                    val = float(num_str)
                    if val >= 100.0 and val % 100.0 == 0.0:
                        findings.append(
                            {
                                "id": "D3",
                                "path": rel,
                                "line": lineno,
                                "message": f"Suspicious round number '{num_str}' (multiple of 100) in results table cell",
                            }
                        )
                    # Check D3d: > 6 decimal digits in markdown table
                    decimals = num_str.split(".")[1]
                    if len(decimals) > 6:
                        findings.append(
                            {
                                "id": "D3",
                                "path": rel,
                                "line": lineno,
                                "message": f"Implausible precision ({len(decimals)} decimal places) in prose table cell '{num_str}'",
                            }
                        )

            # Check D5: Hardware contradiction in row
            m_hw = PHYSICAL_GPU_NAMES_RE.search(row_text)
            if m_hw and not PENDING_OR_UNVERIFIED_RE.search(row_text):
                if re.search(r"\b[0-9]+\.[0-9]+\b", row_text):
                    findings.append(
                        {
                            "id": "D5",
                            "path": rel,
                            "line": lineno,
                            "message": f"Hardware name '{m_hw.group(1)}' in results row with numeric measurement contradicts host software ICD",
                        }
                    )

        # D3c: Check duplicated hit rate rows in comparison table
        if expert_lru_cells and prerouter_cells:
            for col_idx, (c1, c2) in enumerate(zip(expert_lru_cells, prerouter_cells)):
                if (
                    re.match(r"^[0-9]+\.[0-9]+$", c1)
                    and c1 == c2
                    and float(c1) > 0.0
                    and not PENDING_OR_UNVERIFIED_RE.search(c1)
                    and not PENDING_OR_UNVERIFIED_RE.search(c2)
                ):
                    findings.append(
                        {
                            "id": "D3",
                            "path": rel,
                            "line": t_start,
                            "message": f"Duplicated hit-rate column {col_idx + 2}: Expert LRU Hit Rate ({c1}) == Prerouter Hit Rate ({c2})",
                        }
                    )

    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            if table_lines:
                process_table(table_start, table_lines)
                table_lines = []
            continue
        if in_code_block:
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            if not table_lines:
                table_start = lineno
            table_lines.append((lineno, stripped))
        else:
            if table_lines:
                process_table(table_start, table_lines)
                table_lines = []
    if table_lines:
        process_table(table_start, table_lines)

    return findings


def check_l153_ttft_mpr_provenance(root: Path, rel: str, lines: list[str]) -> list[dict[str, object]]:
    """Enforce L153.G.3 MPR provenance gate on L153 TTFT results tables."""
    findings: list[dict[str, object]] = []
    in_code_block = False
    current_heading = ""
    table_start = -1
    table_lines: list[tuple[int, str]] = []

    def process_l153_table(t_start: int, t_lines: list[tuple[int, str]], heading: str) -> None:
        if len(t_lines) < 3:
            return
        header_line = t_lines[0][1]
        lookback_start = max(0, t_start - 20)
        preceding_text = "\n".join(lines[lookback_start:t_start])
        has_l153_ctx = bool(
            L153_SECTION_RE.search(heading)
            or L153_SECTION_RE.search(preceding_text)
            or L153_SECTION_RE.search(header_line)
        )
        if not (has_l153_ctx and L153_TTFT_TABLE_HEADER_RE.search(header_line)):
            return

        headers = [c.strip() for c in header_line.strip().strip("|").split("|")]
        meas_col_indices = {
            idx
            for idx, h in enumerate(headers)
            if idx > 0
            and L153_MEASUREMENT_COL_RE.search(h)
            and "MPR" not in h.upper()
            and "PHASE" not in h.upper()
            and "CHECKPOINT" not in h.upper()
        }

        for lineno, row_text in t_lines[2:]:
            cells = [c.strip() for c in row_text.strip().strip("|").split("|")]
            if not cells or all(re.match(r"^:?-{2,}:?$", c) for c in cells if c):
                continue

            mpr_refs = L153_MPR_JSON_RE.findall(row_text)
            valid_mpr_files: list[tuple[str, Path]] = []
            for mpr_rel in dict.fromkeys(mpr_refs):
                mpr_file = root / mpr_rel
                if not mpr_file.is_file():
                    findings.append(
                        {
                            "id": "L153.MPR_PROVENANCE",
                            "path": rel,
                            "line": lineno,
                            "message": f"L153 TTFT results row cites nonexistent MPR record `{mpr_rel}`",
                        }
                    )
                else:
                    valid_mpr_files.append((mpr_rel, mpr_file))

            concrete_cells: list[str] = []
            for col_idx, cell in enumerate(cells):
                if col_idx == 0:
                    continue
                cell_without_mpr = L153_MPR_JSON_RE.sub("", cell)
                if col_idx in meas_col_indices:
                    if L153_CONCRETE_NUM_RE.search(cell_without_mpr):
                        concrete_cells.append(cell)
                    elif not PENDING_OR_UNVERIFIED_RE.search(cell_without_mpr) and re.search(
                        r"\d", cell_without_mpr
                    ):
                        concrete_cells.append(cell)
                elif L153_CONCRETE_NUM_RE.search(cell_without_mpr) and not PENDING_OR_UNVERIFIED_RE.search(
                    cell_without_mpr
                ):
                    concrete_cells.append(cell)

            if concrete_cells and not valid_mpr_files:
                findings.append(
                    {
                        "id": "L153.MPR_PROVENANCE",
                        "path": rel,
                        "line": lineno,
                        "message": (
                            f"Concrete TTFT measurement `{concrete_cells[0]}` in L153 results table row "
                            "without citing an existing `benches/mpr/*.json` MPR record"
                        ),
                    }
                )
            elif concrete_cells and valid_mpr_files:
                m_hw = PHYSICAL_GPU_NAMES_RE.search(row_text)
                if m_hw:
                    for mpr_rel, mpr_file in valid_mpr_files:
                        try:
                            mpr_obj = json.loads(mpr_file.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError):
                            continue
                        dev = mpr_obj.get("mpr", {}).get("device", {})
                        dev_str = f"{dev.get('device_name', '')} {dev.get('device_kind', '')}"
                        if SOFTWARE_ICD_RE.search(dev_str):
                            findings.append(
                                {
                                    "id": "L153.MPR_PROVENANCE",
                                    "path": rel,
                                    "line": lineno,
                                    "message": (
                                        f"L153 TTFT row attributes software/CPU MPR `{mpr_rel}` "
                                        f"to physical hardware `{m_hw.group(1)}`"
                                    ),
                                }
                            )

    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            if table_lines:
                process_l153_table(table_start, table_lines, current_heading)
                table_lines = []
            continue
        if in_code_block:
            continue
        if stripped.startswith("#"):
            if table_lines:
                process_l153_table(table_start, table_lines, current_heading)
                table_lines = []
            current_heading = stripped
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            if not table_lines:
                table_start = lineno
            table_lines.append((lineno, stripped))
        else:
            if table_lines:
                process_l153_table(table_start, table_lines, current_heading)
                table_lines = []
    if table_lines:
        process_l153_table(table_start, table_lines, current_heading)

    return findings


def check_d7_zero_weight_identity(rel: str, lines: list[str]) -> list[dict[str, object]]:
    """Flag Model::zeros in output-identity test functions that don't randomize weights."""
    findings: list[dict[str, object]] = []
    fn_re = re.compile(r"\bfn\s+([a-zA-Z0-9_]+)\s*\(")
    in_fn = False
    fn_name = ""
    fn_depth = 0
    fn_lines: list[tuple[int, str]] = []

    def inspect_fn(name: str, body: list[tuple[int, str]]) -> None:
        body_text = "\n".join(l for _, l in body)
        if "Model::zeros(" not in body_text or "randomize_quant_linear" in body_text:
            return
        if "output_identity" in name or "output_identity" in body_text:
            for lno, ltxt in body:
                if "Model::zeros(" in ltxt and "FIXTURE-ZEROS:" not in ltxt:
                    findings.append(
                        {
                            "id": "D7",
                            "path": rel,
                            "line": lno,
                            "message": f"`Model::zeros` used in output-identity test `{name}` without weight randomization (LOOP.md §5.3)",
                        }
                    )

    for lineno, line in enumerate(lines, 1):
        if not in_fn:
            m = fn_re.search(line)
            if m and "{" in line:
                in_fn = True
                fn_name = m.group(1)
                fn_depth = line.count("{") - line.count("}")
                fn_lines = [(lineno, line)]
                if fn_depth <= 0:
                    inspect_fn(fn_name, fn_lines)
                    in_fn = False
        else:
            fn_lines.append((lineno, line))
            fn_depth += line.count("{") - line.count("}")
            if fn_depth <= 0:
                inspect_fn(fn_name, fn_lines)
                in_fn = False

    return findings


def check_fabrication(
    root: Path,
    strict: bool = False,
    emit_json: bool = False,
) -> int:
    _ = strict  # Strict and default modes both enforce 100% of repository files
    findings: list[dict[str, object]] = []

    doc_sections = parse_doc_sections(root)
    suffixes = {".rs", ".dart", ".py", ".ts", ".md", ".json", ".toml"}
    excluded_prefixes = (
        "target/",
        ".git/",
        "node_modules/",
        ".dart_tool/",
        "build/",
        "models/",
        "docs/roadmap/",
    )
    excluded_files = {
        "LOOP.md",
        "AGENTS.md",
        "TODO.md",
        "DESIGN.md",
        "scripts/check_fabrication.py",
        "scripts/check_citations.py",
    }

    # Collect all Rust & Dart source text for Rule D8 symbol verification
    code_symbol_corpus = ""
    for f_code in repo_files(root, suffixes={".rs", ".dart"}):
        rel_code = f_code.relative_to(root).as_posix()
        if rel_code.startswith(excluded_prefixes):
            continue
        try:
            code_symbol_corpus += f_code.read_text(encoding="utf-8") + "\n"
        except UnicodeDecodeError:
            continue

    d8_ident_re = re.compile(r"`([A-Z][a-zA-Z0-9]{3,})`")
    d8_status_re = re.compile(r"\b(Implemented|implemented|exists|wired)\b|\[x\]")
    d8_neg_re = re.compile(
        r"\b(not\s+implemented|not\s+wired|neither|no\s+`?[A-Z][^`]*`?\s+(?:type\s+)?exists|does\s+not\s+exist|absent)\b",
        re.IGNORECASE,
    )
    d8_external_types = {"ArrayBuffer", "SharedPreferences", "Metal", "Vulkan", "WebGPU"}

    for f in repo_files(root, suffixes=suffixes):
        rel = f.relative_to(root).as_posix()
        if rel.startswith(excluded_prefixes) or rel in excluded_files:
            continue
        if "/frb_generated" in rel or "freezed" in rel or rel.endswith(".g.dart"):
            continue
        try:
            text = f.read_text(encoding="utf-8")
            lines = text.splitlines()
        except UnicodeDecodeError:
            continue

        file_findings: list[dict[str, object]] = []

        # 1. Rule D1: Known trivial digests used as content/model hashes
        for lineno, line in enumerate(lines, 1):
            prev_line = lines[lineno - 2] if lineno >= 2 else ""
            if "FIXTURE-DIGEST:" in prev_line or "FIXTURE-DIGEST:" in line:
                continue
            lower_line = line.lower()
            for prefix, desc in FORBIDDEN_DIGEST_PREFIXES:
                if prefix in lower_line:
                    file_findings.append(
                        {
                            "id": "D1",
                            "path": rel,
                            "line": lineno,
                            "message": f"Trivial digest prefix '{prefix}' ({desc}) forbidden without FIXTURE-DIGEST: marker",
                        }
                    )

        # 2. Rule D2, D3, D5 on benches/*.json
        if rel.startswith("benches/") and rel.endswith(".json"):
            file_findings.extend(check_json_benchmark_file(rel, text, lines))

        # 3. Rule D3, D4, D5, and L153.MPR_PROVENANCE on Markdown results tables
        if rel.endswith(".md"):
            file_findings.extend(check_markdown_tables(root, rel, lines))
            file_findings.extend(check_l153_ttft_mpr_provenance(root, rel, lines))

        # 4. Rule D8: Claimed-but-absent symbols in Markdown docs
        if rel.endswith(".md") and not rel.startswith("benches/"):
            for lineno, line in enumerate(lines, 1):
                if d8_status_re.search(line) and not d8_neg_re.search(line):
                    for m in d8_ident_re.finditer(line):
                        sym = m.group(1)
                        if not any(c.islower() for c in sym) or sym in d8_external_types:
                            continue
                        if sym not in code_symbol_corpus:
                            file_findings.append(
                                {
                                    "id": "D8",
                                    "path": rel,
                                    "line": lineno,
                                    "message": f"Symbol `{sym}` claimed as implemented/wired but has zero matches in Rust/Dart sources",
                                }
                            )

        # 5. Rule D6: Production Rust code hardcoded metric literals or dummy_tool
        if rel.startswith("crates/") and "/src/" in rel and rel.endswith(".rs"):
            prod_lines = strip_cfg_test_blocks(lines)
            in_default = False
            default_depth = 0
            in_report_struct = False
            struct_depth = 0
            struct_start_re = re.compile(r"\b([A-Za-z0-9_]*(?:Report|Metrics|Telemetry|Stats))\s*\{")
            metric_field_re = re.compile(
                r"\b([a-z0-9_]*(?:hit_rate|_rate|_tok_per_sec|_latency_ms|_ms|_bytes|_per_token|cached_tokens|eta_secs|bytes_per_s))\s*:\s*(?:Some\s*\(\s*)?([0-9]+(?:\.[0-9]+)?)\b"
            )

            for lineno, line in prod_lines:
                stripped = line.strip()
                if stripped.startswith("//"):
                    continue
                if re.search(r"impl(?:<[^>]+>)?\s+Default\s+for\b", line):
                    in_default = True
                    default_depth = line.count("{") - line.count("}")
                    continue
                if in_default:
                    default_depth += line.count("{") - line.count("}")
                    if default_depth <= 0:
                        in_default = False
                    continue

                if re.search(r"expert_cache_hit_rate\s*:\s*0\.9375\b", line):
                    file_findings.append(
                        {
                            "id": "D6",
                            "path": rel,
                            "line": lineno,
                            "message": "Hardcoded fabricated metric `expert_cache_hit_rate: 0.9375` in production code",
                        }
                    )
                if re.search(r"prerouter_hit_rate\s*:\s*0\.85\b", line):
                    file_findings.append(
                        {
                            "id": "D6",
                            "path": rel,
                            "line": lineno,
                            "message": "Hardcoded fabricated metric `prerouter_hit_rate: 0.85` in production code",
                        }
                    )
                if re.search(r"cached_tokens\s*:\s*Some\s*\(\s*0\s*\)", line):
                    file_findings.append(
                        {
                            "id": "D6",
                            "path": rel,
                            "line": lineno,
                            "message": "Hardcoded fabricated metric `cached_tokens: Some(0)` in production code",
                        }
                    )
                if "dummy_tool" in line:
                    file_findings.append(
                        {
                            "id": "D6",
                            "path": rel,
                            "line": lineno,
                            "message": "Fabricated `dummy_tool` in production code (`crates/**/src/**`)",
                        }
                    )

                m_st = struct_start_re.search(line)
                if m_st:
                    in_report_struct = True
                    struct_depth = line.count("{") - line.count("}")
                elif in_report_struct:
                    struct_depth += line.count("{") - line.count("}")

                if in_report_struct:
                    for m_f in metric_field_re.finditer(line):
                        fname, fval = m_f.group(1), m_f.group(2)
                        if float(fval) != 0.0:
                            file_findings.append(
                                {
                                    "id": "D6",
                                    "path": rel,
                                    "line": lineno,
                                    "message": f"Numeric literal `{fval}` assigned to metric field `{fname}` outside impl Default",
                                }
                            )
                    if struct_depth <= 0:
                        in_report_struct = False

        # 6. Rule D7: Model::zeros in output-identity tests
        if rel.startswith("crates/") and rel.endswith(".rs") and ("/tests/" in rel or "#[cfg(test)]" in text):
            file_findings.extend(check_d7_zero_weight_identity(rel, lines))

        # 7. Rule L38.I3: `const` claiming "Empirical" or "Measured" with dangling citation
        if rel.endswith(".rs"):
            doc_accum: list[tuple[int, str]] = []
            for lineno, line in enumerate(lines, 1):
                stripped = line.strip()
                if stripped.startswith("///") or stripped.startswith("//!"):
                    doc_accum.append((lineno, stripped))
                elif stripped.startswith("#[") or stripped.startswith("//"):
                    continue
                elif PUB_CONST_RE.match(line):
                    doc_text = "\n".join(t for _, t in doc_accum)
                    if EMPIRICAL_OR_MEASURED_RE.search(doc_text):
                        dangling: list[str] = []
                        for m in DESIGN_CHAIN_RE.finditer(doc_text):
                            chain_str = m.group(1) or m.group(2)
                            for sec in SEC_TOKEN_RE.findall(chain_str):
                                if sec not in doc_sections["DESIGN.md"]:
                                    dangling.append(f"DESIGN §{sec}")
                        for m in DOC_CHAIN_RE.finditer(doc_text):
                            target_doc = m.group(1) or m.group(2)
                            chain_str = m.group(3)
                            known = doc_sections.get(target_doc, set())
                            for sec in SEC_TOKEN_RE.findall(chain_str):
                                if sec not in known:
                                    dangling.append(f"{target_doc} §{sec}")
                        if dangling:
                            file_findings.append(
                                {
                                    "id": "L38.I3",
                                    "path": rel,
                                    "line": lineno,
                                    "message": f"`const` claims Empirical/Measured but cites nonexistent section(s): {', '.join(dangling)}",
                                }
                            )
                    doc_accum.clear()
                else:
                    doc_accum.clear()

        # 8. Rules L114.DART_CONST, L114.SENTINEL_EQ, L114.RUST_FALLBACK (L114.E.1)
        if (rel.startswith("app/lib/") and rel.endswith(".dart")) or (
            rel.endswith(".rs") and any(rel.startswith(p) for p in RUST_L114_ENFORCED_PREFIXES)
        ):
            file_findings.extend(check_l114_file(rel, lines))

        findings.extend(file_findings)

    if emit_json:
        print(json.dumps(findings, indent=2))
        return 1 if findings else 0

    if findings:
        print(f"=== Fabrication check FAILED ({len(findings)} finding(s)) ===")
        for item in findings:
            print(f"{item['path']}:{item['line']}: [{item['id']}] {item['message']}")
        return 1

    print("=== Fabrication check PASSED (0 findings) ===")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit findings as JSON array")
    parser.add_argument(
        "--explain",
        metavar="ID",
        help="Explain a rule ID (D1, D2, D3, D4, D5, D6, D7, D8, L38.I3)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Do not defer findings in Wave-1 concurrent agent owned files",
    )
    args = parser.parse_args()

    if args.explain:
        rule_id = args.explain.upper()
        if rule_id in RULE_EXPLANATIONS:
            print(f"{rule_id}: {RULE_EXPLANATIONS[rule_id]}")
            return 0
        print(f"Unknown rule ID: {args.explain}", file=sys.stderr)
        return 2

    try:
        root = Path(__file__).resolve().parent.parent
        return check_fabrication(
            root,
            strict=args.strict,
            emit_json=args.json,
        )
    except Exception as exc:
        print(f"Operational error in check_fabrication.py: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
