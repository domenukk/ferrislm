#!/usr/bin/env python3
"""Acceptance and Gate-R test suite for `scripts/check_fabrication.py` (`L114.E.1`)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_fabrication as cf  # noqa: E402


class TestCheckFabricationL114(unittest.TestCase):
    def test_rule_dart_const_positive_and_negative(self) -> None:
        # Positive fixture: numeric measurement constant outside layout/theme constants
        bad_lines = [
            "class ContextBudget {",
            "  static const int defaultSystemPromptTokens = 520;",
            "}",
        ]
        findings = cf.check_l114_file(
            "app/lib/src/features/composer/models/context_budget.dart",
            bad_lines,
        )
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["id"], "L114.DART_CONST")
        self.assertEqual(
            findings[0]["path"],
            "app/lib/src/features/composer/models/context_budget.dart",
        )
        self.assertEqual(findings[0]["line"], 2)

        # Negative fixture: pure layout/theme constants file or String label constant
        clean_lines = [
            "class StringConstants {",
            "  static const String statPromptTokens = 'Prompt Tokens';",
            "}",
        ]
        self.assertEqual(
            cf.check_l114_file(
                "app/lib/src/features/composer/models/context_budget.dart",
                clean_lines,
            ),
            [],
        )
        self.assertEqual(
            cf.check_l114_file(
                "app/lib/src/core/constants/layout_constants.dart",
                bad_lines,
            ),
            [],
        )

    def test_rule_sentinel_eq_positive_and_negative(self) -> None:
        # Positive fixture: sentinel equality comparison against .initial()
        bad_lines = [
            "Widget build(BuildContext context) {",
            "  final useFallback = stats.contextBudget == NerdStatsData.initial().contextBudget;",
            "  return const SizedBox();",
            "}",
        ]
        findings = cf.check_l114_file(
            "app/lib/src/features/nerd_stats/widgets/nerd_stats_panel.dart",
            bad_lines,
        )
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["id"], "L114.SENTINEL_EQ")
        self.assertEqual(
            findings[0]["path"],
            "app/lib/src/features/nerd_stats/widgets/nerd_stats_panel.dart",
        )
        self.assertEqual(findings[0]["line"], 2)

        # Negative fixture: exhaustive pattern matching on ContextBudget tri-state
        clean_lines = [
            "final label = switch (budget) {",
            "  ContextBudgetKnown(:final maxTokens) => '$maxTokens',",
            "  ContextBudgetUnavailable() => 'unavailable',",
            "  ContextBudgetLoading() => 'loading',",
            "};",
        ]
        self.assertEqual(
            cf.check_l114_file(
                "app/lib/src/features/composer/presentation/context_budget_bar.dart",
                clean_lines,
            ),
            [],
        )

    def test_rule_rust_fallback_positive_and_negative(self) -> None:
        # Positive fixture: map_or numeric default on temperature / token_id
        bad_lines = [
            "pub fn sample_adapter() {",
            "    let temperature = config.map_or(0.0, |c| c.temperature as f32);",
            "}",
        ]
        findings = cf.check_l114_file(
            "crates/flm-ffi/src/api/embedded_server.rs",
            bad_lines,
        )
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["id"], "L114.RUST_FALLBACK")
        self.assertEqual(
            findings[0]["path"],
            "crates/flm-ffi/src/api/embedded_server.rs",
        )
        self.assertEqual(findings[0]["line"], 2)

        # Negative fixture: SamplingPolicy::resolve
        clean_lines = [
            "pub fn sample_adapter() {",
            "    let resolved = flm_common::SamplingPolicy::resolve(&defaults, &user, &overrides);",
            "}",
        ]
        self.assertEqual(
            cf.check_l114_file(
                "crates/flm-ffi/src/api/embedded_server.rs",
                clean_lines,
            ),
            [],
        )

    def test_gate_r_all_six_l114_literals_report_file_and_line(self) -> None:
        cases = [
            (
                "520",
                "app/lib/src/features/composer/models/context_budget.dart",
                ["// line 1", "// line 2", "static const int defaultSystemPromptTokens = 520;"],
                3,
                "L114.DART_CONST",
            ),
            (
                "8192",
                "crates/flm-chat/src/turn/stats.rs",
                ["// line 1", "pub const DEFAULT_CONTEXT_BUDGET_TOKENS: u32 = 8192;"],
                2,
                "L114.RUST_FALLBACK",
            ),
            (
                "4096",
                "crates/flm-agent/src/backend.rs",
                ["// line 1", "// line 2", "// line 3", "pub const DEFAULT_MAX_CONTEXT_LENGTH: u32 = 4096;"],
                4,
                "L114.RUST_FALLBACK",
            ),
            (
                "256",
                "app/lib/src/features/chat/widgets/attachment_tray.dart",
                ["// line 1", "static const int wireAttachmentImageTokens = 256;"],
                2,
                "L114.DART_CONST",
            ),
            (
                "128",
                "crates/flm-ffi/src/api/embedded_server.rs",
                ["// line 1", "const DEFAULT_ADAPTER_MAX_TOKENS: u32 = 128;"],
                2,
                "L114.RUST_FALLBACK",
            ),
            (
                "u32::MAX",
                "crates/flm-common/src/context_ledger.rs",
                ["// line 1", "let cap = TokenCount::new(u32::try_from(v).map_or(u32::MAX, |v| v));"],
                2,
                "L114.RUST_FALLBACK",
            ),
        ]
        for literal, path, lines, expected_line, expected_id in cases:
            with self.subTest(literal=literal):
                findings = cf.check_l114_file(path, lines)
                self.assertEqual(
                    len(findings),
                    1,
                    f"Re-inserting literal {literal} in {path} must produce a finding",
                )
                self.assertEqual(findings[0]["id"], expected_id)
                self.assertEqual(findings[0]["path"], path)
                self.assertEqual(findings[0]["line"], expected_line)

    def test_rule_l153_mpr_provenance_positive_and_negative(self) -> None:
        # 1. Negative fixture: valid Lavapipe row citing existing benches/mpr/ttft_lavapipe_tiny_mpr.json
        #    and physical GPU rows marked [Pending Physical GPU Target] / N/A (requires Apple Silicon)
        clean_lines = [
            "### 9.31 Track L153.G.3 — Time-to-First-Token (`flm bench ttft`) Benchmarks",
            "",
            "| Device / Target | Checkpoint | Phase Scope | MPR Record | Cold Launch (ms) | Warm Launch (ms) | Turn 1 (ms) | Turn 5 (ms) |",
            "| :-------------- | :--------- | :---------- | :--------- | :--------------- | :--------------- | :---------- | :---------- |",
            "| **Mesa Lavapipe (`llvmpipe` CPU Vulkan)** | `TinyBailingSpec` | Post-`L153.A–E` | `benches/mpr/ttft_lavapipe_tiny_mpr.json` | `506.29 ms` | `122.19 ms` | `119.59 ms` | `131.30 ms` |",
            "| **Unified-Memory macOS Laptop (`MoltenVK`)** | `edge0-8b` | Pre/Post-`L153` | `[Pending Physical GPU Target]` | `N/A (requires Apple Silicon)` | `N/A (requires Apple Silicon)` | `N/A (requires Apple Silicon)` | `N/A (requires Apple Silicon)` |",
            "| **Linux Discrete GPU (`Vulkan` dGPU)** | `edge0-35b` | Pre/Post-`L153` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` |",
        ]
        self.assertEqual(
            cf.check_l153_ttft_mpr_provenance(
                REPO_ROOT,
                "docs/design/benchmarks_results.md",
                clean_lines,
            ),
            [],
        )

        # 2. Positive fixture A: concrete numeric TTFT measurement without an MPR record
        no_mpr_lines = [
            "### 9.31 Track L153.G.3 — Time-to-First-Token (`flm bench ttft`) Benchmarks",
            "",
            "| Device / Target | Checkpoint | Phase Scope | MPR Record | Cold Launch (ms) | Warm Launch (ms) |",
            "| :-------------- | :--------- | :---------- | :--------- | :--------------- | :--------------- |",
            "| **Linux Discrete GPU (`Vulkan` dGPU)** | `edge0-8b` | Post-`L153` | `[Pending Physical GPU Target]` | `42.50 ms` | `[Pending Physical GPU Target]` |",
        ]
        findings_no_mpr = cf.check_l153_ttft_mpr_provenance(
            REPO_ROOT,
            "docs/design/benchmarks_results.md",
            no_mpr_lines,
        )
        self.assertEqual(len(findings_no_mpr), 1)
        self.assertEqual(findings_no_mpr[0]["id"], "L153.MPR_PROVENANCE")
        self.assertEqual(findings_no_mpr[0]["path"], "docs/design/benchmarks_results.md")
        self.assertEqual(findings_no_mpr[0]["line"], 5)

        # 3. Positive fixture B: citing a nonexistent benches/mpr/*.json file
        missing_mpr_lines = [
            "### 9.31 Track L153.G.3 — Time-to-First-Token (`flm bench ttft`) Benchmarks",
            "",
            "| Device / Target | Checkpoint | Phase Scope | MPR Record | Cold Launch (ms) | Warm Launch (ms) |",
            "| :-------------- | :--------- | :---------- | :--------- | :--------------- | :--------------- |",
            "| **Mesa Lavapipe (`llvmpipe` CPU Vulkan)** | `TinyBailingSpec` | Post-`L153` | `benches/mpr/nonexistent_ttft.json` | `506.29 ms` | `122.19 ms` |",
        ]
        findings_missing = cf.check_l153_ttft_mpr_provenance(
            REPO_ROOT,
            "docs/design/benchmarks_results.md",
            missing_mpr_lines,
        )
        self.assertGreaterEqual(len(findings_missing), 1)
        self.assertTrue(all(f["id"] == "L153.MPR_PROVENANCE" for f in findings_missing))
        self.assertEqual(findings_missing[0]["line"], 5)

        # 4. Positive fixture C: attributing a software/CPU Lavapipe MPR to physical GPU hardware
        contradict_hw_lines = [
            "### 9.31 Track L153.G.3 — Time-to-First-Token (`flm bench ttft`) Benchmarks",
            "",
            "| Device / Target | Checkpoint | Phase Scope | MPR Record | Cold Launch (ms) | Warm Launch (ms) |",
            "| :-------------- | :--------- | :---------- | :--------- | :--------------- | :--------------- |",
            "| **Apple M3 Max (`MoltenVK`)** | `edge0-8b` | Post-`L153` | `benches/mpr/ttft_lavapipe_tiny_mpr.json` | `506.29 ms` | `122.19 ms` |",
        ]
        findings_hw = cf.check_l153_ttft_mpr_provenance(
            REPO_ROOT,
            "docs/design/benchmarks_results.md",
            contradict_hw_lines,
        )
        self.assertEqual(len(findings_hw), 1)
        self.assertEqual(findings_hw[0]["id"], "L153.MPR_PROVENANCE")
        self.assertEqual(findings_hw[0]["line"], 5)

    def test_rust_l114_enforced_prefixes_exist_on_disk_and_match_canonical_paths(self) -> None:
        for prefix in cf.RUST_L114_ENFORCED_PREFIXES:
            target = REPO_ROOT / prefix
            if prefix.endswith("/"):
                self.assertTrue(
                    target.is_dir(),
                    f"Enforced L114 directory prefix {prefix} must exist on disk",
                )
            else:
                self.assertTrue(
                    target.is_file(),
                    f"Enforced L114 file path {prefix} must exist on disk",
                )

        canonical_targets = (
            "crates/flm-chat/src/turn/stats.rs",
            "crates/flm-chat/src/turn/nerd_stats.rs",
            "crates/flm-chat/src/types/mod.rs",
            "crates/flm-common/src/sampling/numeric.rs",
        )
        for rel in canonical_targets:
            with self.subTest(rel=rel):
                self.assertTrue((REPO_ROOT / rel).is_file())
                self.assertTrue(
                    any(rel.startswith(p) for p in cf.RUST_L114_ENFORCED_PREFIXES),
                    f"{rel} must match RUST_L114_ENFORCED_PREFIXES",
                )
                findings = cf.check_l114_file(
                    rel,
                    ["pub const DEFAULT_CONTEXT_BUDGET_TOKENS: u32 = 8192;"],
                )
                self.assertEqual(len(findings), 1)
                self.assertEqual(findings[0]["id"], "L114.RUST_FALLBACK")
                self.assertEqual(findings[0]["path"], rel)


if __name__ == "__main__":
    unittest.main()
