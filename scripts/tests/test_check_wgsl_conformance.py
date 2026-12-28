#!/usr/bin/env python3
"""Unit tests for the host-independent MSL lint in `scripts/check_wgsl_conformance.py`."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from check_wgsl_conformance import unused_msl_symbols  # noqa: E402

USED_MSL = """
constant uint TILE = 8u;
constant uint STEPS = 32u / TILE;
static inline float2 unpack(uint sb) { return float2(sb); }
kernel void k(constant Params& params [[buffer(0)]]) { float2 v = unpack(STEPS); }
"""


class UnusedMslSymbolsTest(unittest.TestCase):
    def test_accepts_constants_and_functions_that_are_read(self) -> None:
        self.assertEqual(unused_msl_symbols(USED_MSL), [])

    def test_reports_unread_symbols_even_when_a_comment_names_them(self) -> None:
        source = USED_MSL + (
            "// MODE selects the kernel; helper() is gone.\n"
            "constant bool MODE = true;\n"
            "static inline float helper(float x) { return x; }\n"
        )
        self.assertEqual(unused_msl_symbols(source), ["MODE", "helper"])


if __name__ == "__main__":
    unittest.main()
