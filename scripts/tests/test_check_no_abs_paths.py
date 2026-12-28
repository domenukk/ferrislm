#!/usr/bin/env python3
"""Unit and Gate-R tests for `scripts/check_no_abs_paths.py`."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_no_abs_paths  # noqa: E402


class CheckNoAbsPathsTest(unittest.TestCase):
    def test_rejects_fqdn_host_machine_and_vendor_kernel_in_json(self) -> None:
        bad_json = "\n".join(
            [
                "{",
                '  "os_kernel": "linux 7.1.6-1custom1-amd64",',
                '  "host_machine": "workstation.internal.example.test"',
                "}",
            ]
        )
        paths, secrets, prov = check_no_abs_paths.scan_text_violations(
            "benches/mpr/sample.json", bad_json
        )
        self.assertEqual(paths, [])
        self.assertEqual(secrets, [])
        self.assertEqual(len(prov), 2)

    def test_allows_sanitized_short_host_ipv4_and_standard_kernels(self) -> None:
        clean_json = "\n".join(
            [
                "{",
                '  "os_kernel": "linux 7.1.6-amd64",',
                '  "os_kernel_version": "linux 6.12.0-28-generic",',
                '  "host_machine": "linux-x86_64-dev"',
                "}",
            ]
        )
        ipv4_json = '{"host_machine": "127.0.0.1", "os_kernel": "android unix"}'
        for payload in (clean_json, ipv4_json):
            paths, secrets, prov = check_no_abs_paths.scan_text_violations(
                "benches/mpr/clean.json", payload
            )
            self.assertEqual((paths, secrets, prov), ([], [], []))

    def test_rejects_hardware_udid_and_factory_serial_even_in_excluded_docs(self) -> None:
        synthetic_udid = "00008140-" + "0123456789ABCDEF"
        synthetic_serial = "41081" + "FDAP999ZZ"
        doc_text = f"Verified on phone ({synthetic_udid}) and handset ({synthetic_serial}).\n"
        paths, secrets, prov = check_no_abs_paths.scan_text_violations(
            "TODO.md", doc_text, check_paths_and_secrets=False
        )
        self.assertEqual(paths, [])
        self.assertEqual(secrets, [])
        self.assertEqual(len(prov), 1)

    def test_rejects_abs_paths_and_api_key_prefixes_in_prod_sources(self) -> None:
        home_path = "/" + "home/" + "dev/project"
        dot_gemini = "." + "gemini/config"
        fake_key = "sk-" + "a" * 24
        src = f'let p = "{home_path}";\nlet g = "{dot_gemini}";\nlet k = "{fake_key}";\n'
        paths, secrets, prov = check_no_abs_paths.scan_text_violations(
            "crates/flm-common/src/lib.rs", src
        )
        self.assertEqual(len(paths), 2)
        self.assertEqual(len(secrets), 1)
        self.assertEqual(prov, [])

    def test_rejects_internal_corp_fqdn_even_in_dart_tests_while_allowing_example(self) -> None:
        leaked = "Uri.parse('https://box01.dc1.corp.acme.com:8443/')"
        paths, secrets, prov = check_no_abs_paths.scan_text_violations(
            "app/test/sample_test.dart", leaked, check_paths_and_secrets=False
        )
        self.assertEqual((paths, secrets), ([], []))
        self.assertEqual(len(prov), 1)

        safe = (
            "Uri.parse('https://devbox.example.com:8443/')\n"
            "Uri.parse('https://mirror.corp.example/v1')\n"
            "Uri.parse('https://mirror.corp.internal/v1')\n"
        )
        self.assertEqual(
            check_no_abs_paths.scan_text_violations(
                "app/test/sample_test.dart", safe, check_paths_and_secrets=False
            ),
            ([], [], []),
        )

    def test_rejects_lockfile_tarballs_outside_the_public_npm_registry(self) -> None:
        public = '      "resolved": "https://registry.npmjs.org/ws/-/ws-8.0.0.tgz",'
        mirror = '      "resolved": "http://mirror.example.test:999/npm/ws/-/ws-8.0.0.tgz",'
        workspace_link = '      "resolved": "packages/local",'
        text = "\n".join([public, mirror, workspace_link])
        _, _, prov = check_no_abs_paths.scan_text_violations("web/package-lock.json", text)
        self.assertEqual(prov, [f"2:{mirror}"])
        _, _, other = check_no_abs_paths.scan_text_violations("web/data.json", text)
        self.assertEqual(other, [])


if __name__ == "__main__":
    unittest.main()
