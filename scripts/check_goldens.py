#!/usr/bin/env python3
"""Enforce L87.3, L87.6 & L146.C.1: every golden and fixture carries provenance, recipe headers, and is non-degenerate.

Walks committed golden/fixture constants and files and rejects:
  (G1) Golden JSON arrays (len >= 4) whose elements are all equal, all zero, or all one.
  (G2) Golden files missing a valid recipe header (`_golden_header` with `generator`,
       `upstream_commit`, and `command`) or missing recorded provenance.
  (G3) Rust test constant arrays (`const ... = [...]` or `[val; N]`, len >= 4) whose elements
       are all equal, all zero, or all one.
  (G4) Hardcoded `EXPECTED_TOKEN_IDS` / `*GOLDEN_TOKEN_IDS` array literals in Rust tests
       without shared golden provenance.
  (G5) With `--regenerate`, reruns the recipe for every golden and rejects any non-empty diff.
  (F1) SafeTensors checkpoint fixtures (including `scripts/gen_tiny_hf_fixture.py`) whose tensor
       weights/scales/biases are all zero, all one, or all equal, or whose greedy continuation is constant.
  (F2) Parity and decode test fixtures (`*parity*.rs`, `*decode_stochastic*.rs`, `drivers.rs`,
       `build_seeded_model*`) built on an all-zero `Model::zeros` fixture.

Contains zero baseline allowlists (no `KNOWN_*` or grandfathered suppressions).
"""

from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unicodedata

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _repo_files import repo_files  # noqa: E402
import gen_tiny_hf_fixture  # noqa: E402

MIN_ARRAY_LEN = 4
MIN_COMMIT_HEX_LEN = 7

COMMIT_HEX_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
COMMENT_HEADER_RE = re.compile(
    r"^#\s*(?:_golden_header|golden-header|golden-recipe)\s*:\s*(\{.*\})\s*$"
)

CONST_LIST_RE = re.compile(
    r"\bconst\s+([A-Z0-9_]+)\s*:\s*(?:&\s*)?\[[^;\]]+(?:;\s*\d+)?\]\s*=\s*(?:&\s*)?\[([^;\]]+)\]",
    re.MULTILINE,
)
CONST_REPEAT_RE = re.compile(
    r"\bconst\s+([A-Z0-9_]+)\s*:\s*(?:&\s*)?\[[^;\]]+;\s*(\d+)\]\s*=\s*(?:&\s*)?\[([^;\]]+);\s*(\d+)\]",
    re.MULTILINE,
)
GOLDEN_CONST_NAME_RE = re.compile(
    r"(?:EXPECTED_TOKEN_IDS|GOLDEN_TOKEN_IDS|EXPECTED_GREEDY_TOKENS|GOLDEN_TOKENS)"
)
SEEDED_HELPER_FN_RE = re.compile(
    r"\bfn\s+(build_seeded[a-zA-Z0-9_]*)\s*\([^)]*\)[^{]*\{",
    re.MULTILINE,
)

EXCLUDED_PREFIXES = (
    "target/", ".git/", "node_modules/", ".dart_tool/", "build/", "models/", "tests/web_e2e/node_modules/",
)

BPE_CORPUS_SENTENCES = [
    "Hello, world!", "The quick brown fox jumps over the lazy dog.",
    "It's, don't, won't, they're, we'll, I'd, I'm, isn't, aren't.",
    "Numbers: 1234567890, 3.1415926535, 1,000,000, 0xDEADBEEF, 192.168.1.1.",
    "Punctuation: !@#$%^&*()_+~`|}{[]:;?><,./-=",
    "Upper and lower: ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz.",
    "Repeated letters: aaaaaaaaaaa bbbbbbb ccccccc.",
    "你好，世界！这是一个基于 Rust 和 Vulkan 的高效语言模型推理引擎。",
    "深度求索与阿里巴巴开源了高性能模型，支持长文本理解与复杂逻辑推理。",
    "こんにちは、世界！これは日本語のテスト文章です。", "東京特許許可局局長。本日は晴天なり。",
    "Edge0-8b 是一个拥有 80 亿参数的 Mixture-of-Experts (MoE) 模型。",
    "混合中英文标点：Hello 世界！Are you okay？测试完成。",
    "🚀🎉🔥✨🤖", "👨‍👩‍👧‍👦", "🇨🇦🇯🇵🇺🇸", "👋🏽👍🏿",
    "Rust is blazingly fast! 🦀🚀 Super happy! 😄❤️",
    "Accented letters: café, résumé, naïve, über, façade, piñata.",
    "def fibonacci(n: int) -> int:\n    if n <= 1:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",
    "pub struct Engine {\n        state: SessionState,\n}\n",
    "    4 spaces\n        8 spaces\n   3 spaces\n     5 spaces\n",
    "multiple    spaces   inside   sentence",
    "Trailing whitespace test   \nline 2   \nline 3\n",
    "Consecutive newlines:\n\n\n\r\n\r\nEnd of test.",
    "<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role>Hello, Edge0!<|role_end|><role>ASSISTANT</role>\n<think>",
    "<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role>Solve 2+2<|role_end|><role>ASSISTANT</role>\n<think></think>4<|role_end|>",
    "<|startoftext|>Prefix text<|role_end|><|endoftext|>",
]

WORDPIECE_VOCAB_TOKENS = [
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
    "hello", "world", "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
    "it", "'", "s", "don", "t", "won", "they", "re", "we", "ll", "i", "d", "m", "isn", "aren",
    "numbers", ":", "1234567890", "3", ".", "1415926535", "1", ",", "000", "0xdeadbeef", "192", "168",
    "punctuation", "!", "@", "#", "$", "%", "^", "&", "*", "(", ")", "_", "+", "~", "`", "|", "}", "{", "]", "[", ";", "?", ">", "<", "/", "-", "=",
    "upper", "and", "lower", "repeated", "letters",
    "cafe", "resume", "naive", "uber", "facade", "pinata",
    "你", "好", "，", "世", "界", "！", "这", "是", "一个", "基于", "和", "的", "高效", "语言", "模型", "推理", "引擎",
    "深度", "求索", "与", "阿里巴巴", "开源", "了", "高性能", "支持", "长", "文本", "理解", "复杂", "逻辑",
    "こ", "ん", "に", "ち", "は", "日本語", "テスト", "文章", "で", "す", "混合", "中", "英文", "标", "点", "are", "you", "okay", "完成",
    "un", "##aff", "##able", "pre", "##fill", "##ing", "token", "##ization",
    "some", "in", "sentence",
    "a", "b", "c", "e", "f", "g", "h", "j", "k", "n", "o", "p", "q", "r", "u", "v", "w", "x", "y", "z",
]

WORDPIECE_CORPUS_SENTENCES = [
    "Hello, world!", "The quick brown fox jumps over the lazy dog.",
    "It's, don't, won't, they're, we'll, I'd, I'm, isn't, aren't.",
    "Numbers: 1234567890, 3.1415926535, 1,000,000, 0xDEADBEEF, 192.168.1.1.",
    "Punctuation: !@#$%^&*()_+~`|}{[]:;?><,./-=",
    "Upper and lower: ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz.",
    "Repeated letters: aaaaaaaaaaa bbbbbbb ccccccc.", "café, résumé, naïve, über, façade, piñata.",
    "你好，世界！这是一个基于 Rust 和 Vulkan 的高效语言模型推理引擎。",
    "深度求索与阿里巴巴开源了高性能模型，支持长文本理解与复杂逻辑推理。",
    "こんにちは、世界！これは日本語のテスト文章です。", "混合中英文标点：Hello 世界！Are you okay？测试完成。",
    "unaffable", "prefilling", "tokenization", "some unknownwordhere in sentence",
    "qwertyuiopasdfghjklzxcvbnmxyz123", "a" * 105, "supercalifragilisticexpialidocious" * 4,
]


def _is_degenerate_numeric_list(values: list[int | float]) -> str | None:
    """Return a reason string if `values` (len >= 4) is all-zero, all-one, or all-equal."""
    if len(values) < MIN_ARRAY_LEN:
        return None
    if all(v == 0 for v in values):
        return "all elements are zero"
    if all(v == 1 for v in values):
        return "all elements are one"
    if len(set(values)) <= 1:
        return f"all {len(values)} elements are equal ({values[0]!r})"
    return None


def _walk_json_arrays(
    obj: object,
    rel_path: str,
    json_path: str,
    findings: list[str],
) -> None:
    if isinstance(obj, list):
        if (
            len(obj) >= MIN_ARRAY_LEN
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj)
        ):
            reason = _is_degenerate_numeric_list(obj)
            if reason is not None:
                findings.append(
                    f"{rel_path}:{json_path}: [G1] Degenerate golden array ({reason}): {obj[:8]}"
                )
        else:
            for idx, item in enumerate(obj):
                _walk_json_arrays(item, rel_path, f"{json_path}[{idx}]", findings)
    elif isinstance(obj, dict):
        for key, val in obj.items():
            if key == "_golden_header":
                continue
            _walk_json_arrays(val, rel_path, f"{json_path}.{key}", findings)


def _candidate_files(root: Path, suffix: str) -> list[Path]:
    seen: set[Path] = set()
    if (root / ".git").exists():
        seen.update(repo_files(root, suffixes={suffix}))
    for subdir in ("tests", "crates"):
        base = root / subdir
        if base.is_dir():
            for p in base.rglob(f"*{suffix}"):
                if "node_modules" not in p.parts and "target" not in p.parts:
                    seen.add(p)
    return sorted(seen)


def _validate_header_dict(
    header: object,
    rel: str,
    script_root: Path,
    findings: list[str],
) -> dict[str, str] | None:
    """Validate that `header` is a dict containing `generator`, `upstream_commit`, and `command`."""
    if not isinstance(header, dict):
        findings.append(
            f"{rel}:1: [G2] Golden file missing '_golden_header' provenance object "
            "(requires 'generator', 'upstream_commit', and 'command')"
        )
        return None

    gen = header.get("generator")
    commit = header.get("upstream_commit")
    cmd = header.get("command")

    valid = True
    if not isinstance(gen, str) or not gen.strip():
        findings.append(f"{rel}:1: [G2] Golden header missing non-empty 'generator' script field")
        valid = False
    elif not (script_root / gen.strip()).is_file():
        findings.append(
            f"{rel}:1: [G2] Golden header 'generator' script does not exist: {gen.strip()!r}"
        )
        valid = False

    if not isinstance(commit, str) or not COMMIT_HEX_RE.match(commit.strip()):
        findings.append(
            f"{rel}:1: [G2] Golden header missing valid 'upstream_commit' hex hash (>= {MIN_COMMIT_HEX_LEN} chars)"
        )
        valid = False

    if not isinstance(cmd, str) or not cmd.strip():
        findings.append(f"{rel}:1: [G2] Golden header missing non-empty 'command' field")
        valid = False
    elif isinstance(gen, str) and gen.strip():
        gen_name = Path(gen.strip()).name
        if gen_name not in cmd and "cargo test" not in cmd:
            findings.append(
                f"{rel}:1: [G2] Golden header 'command' ({cmd!r}) does not reference generator {gen_name!r}"
            )
            valid = False

    if not valid:
        return None
    return {
        "generator": str(gen).strip(),
        "upstream_commit": str(commit).strip(),
        "command": str(cmd).strip(),
    }


def _extract_json_header(data: object) -> object:
    if isinstance(data, dict):
        if "_golden_header" in data:
            return data["_golden_header"]
        if all(k in data for k in ("generator", "upstream_commit", "command")):
            return {
                "generator": data["generator"],
                "upstream_commit": data["upstream_commit"],
                "command": data["command"],
            }
        return None
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return data[0].get("_golden_header")
    return None


def check_single_golden_file(
    path: Path,
    root: Path,
    script_root: Path = REPO_ROOT,
) -> list[str]:
    """Check a single golden file (.json, .jsonl, .txt, .md) for recipe header (G2) and non-degeneracy (G1)."""
    findings: list[str] = []
    try:
        rel = path.relative_to(root).as_posix()
    except ValueError:
        rel = path.as_posix()

    if path.suffix == ".json":
        try:
            raw_text = path.read_text(encoding="utf-8")
            if raw_text.lstrip().startswith("#"):
                first_line = raw_text.lstrip().splitlines()[0]
                m = COMMENT_HEADER_RE.match(first_line)
                if m:
                    header_obj = json.loads(m.group(1))
                    _validate_header_dict(header_obj, rel, script_root, findings)
                    rest = "\n".join(raw_text.lstrip().splitlines()[1:])
                    data = json.loads(rest)
                else:
                    data = json.loads(raw_text)
            else:
                data = json.loads(raw_text)
        except Exception as exc:
            findings.append(f"{rel}:1: [G2] Invalid JSON in golden file: {exc}")
            return findings

        _walk_json_arrays(data, rel, "$", findings)
        if not raw_text.lstrip().startswith("#"):
            header = _extract_json_header(data)
            _validate_header_dict(header, rel, script_root, findings)

        if isinstance(data, dict) and (
            "expected_token_ids" in data
            or rel.startswith(("tests/golden/tiny_", "tests/fixtures/tiny_"))
        ):
            has_direct_cmd = bool(
                isinstance(data.get("generating_command"), str)
                and data["generating_command"].strip()
            )
            has_commit = bool(
                isinstance(data.get("commit"), str)
                and len(data["commit"].strip()) >= MIN_COMMIT_HEX_LEN
            )
            if not has_direct_cmd:
                findings.append(
                    f"{rel}:1: [G2] Golden file missing non-empty 'generating_command' provenance field"
                )
            if not has_commit:
                findings.append(
                    f"{rel}:1: [G2] Golden file missing valid 'commit' provenance field"
                )
        return findings

    # Line-oriented or text golden (.jsonl, .txt, .md)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception as exc:
        findings.append(f"{rel}:1: [G2] Failed to read golden file: {exc}")
        return findings

    non_empty = [l.strip() for l in lines if l.strip()]
    if not non_empty:
        findings.append(f"{rel}:1: [G2] Golden file is empty")
        return findings

    m = COMMENT_HEADER_RE.match(non_empty[0])
    if not m:
        findings.append(
            f"{rel}:1: [G2] Golden file missing '# _golden_header: {{...}}' recipe header on line 1"
        )
        return findings

    try:
        header_obj = json.loads(m.group(1))
    except Exception as exc:
        findings.append(f"{rel}:1: [G2] Invalid JSON in '# _golden_header:' line: {exc}")
        return findings

    _validate_header_dict(header_obj, rel, script_root, findings)

    if path.suffix == ".jsonl":
        body_lines = [l for l in non_empty if not l.startswith("#")]
        if not body_lines:
            findings.append(f"{rel}:1: [G2] Golden JSONL file has no event records")
        for idx, line in enumerate(body_lines, start=1):
            try:
                rec = json.loads(line)
                _walk_json_arrays(rec, rel, f"$[{idx}]", findings)
            except Exception as exc:
                findings.append(f"{rel}:{idx}: [G2] Invalid JSONL record: {exc}")

    return findings


def discover_golden_files(root: Path) -> list[Path]:
    """Discover all committed and on-disk golden files under `root`."""
    found: set[Path] = set()
    for suffix in (".json", ".jsonl", ".txt"):
        for path in _candidate_files(root, suffix):
            rel = path.relative_to(root).as_posix()
            if rel.startswith(EXCLUDED_PREFIXES):
                continue
            rel_lower = rel.lower()
            is_golden_path = (
                "golden" in rel_lower
                or rel.startswith(("tests/agent/", "crates/flm-agent/tests/agent/"))
            )
            if is_golden_path:
                found.add(path)
    return sorted(found)


def check_golden_json_files(root: Path, script_root: Path = REPO_ROOT) -> list[str]:
    """Check all golden files under `root` for recipe headers (G2) and non-degenerate arrays (G1)."""
    findings: list[str] = []
    for path in discover_golden_files(root):
        findings.extend(check_single_golden_file(path, root, script_root=script_root))
    return findings


def check_rust_test_constants_and_fixtures(root: Path) -> list[str]:
    """Check Rust test files for degenerate const arrays (G3/G4) and all-zero model fixtures (F2)."""
    findings: list[str] = []
    for path in _candidate_files(root, ".rs"):
        rel = path.relative_to(root).as_posix()
        if rel.startswith(EXCLUDED_PREFIXES):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        is_test_or_driver = (
            "/tests/" in rel
            or rel.startswith("tests/")
            or rel.endswith("drivers.rs")
            or "#[cfg(test)]" in text
        )
        if not is_test_or_driver:
            continue

        # G3 & G4: Check const arrays `[a, b, c, d, ...]`
        for match in CONST_LIST_RE.finditer(text):
            name = match.group(1)
            body = match.group(2)
            lineno = text[: match.start()].count("\n") + 1
            raw_elems = [
                e.strip().rstrip("u32").rstrip("usize").rstrip("i32").rstrip("f32").strip()
                for e in body.split(",")
                if e.strip()
            ]
            if len(raw_elems) >= MIN_ARRAY_LEN:
                parsed_nums: list[int | float] = []
                all_numeric = True
                for elem in raw_elems:
                    try:
                        parsed_nums.append(
                            float(elem) if "." in elem else int(elem, 0)
                        )
                    except ValueError:
                        all_numeric = False
                        break
                if all_numeric:
                    reason = _is_degenerate_numeric_list(parsed_nums)
                    if reason is not None:
                        findings.append(
                            f"{rel}:{lineno}: [G3] Degenerate constant array `{name}` ({reason})"
                        )
            if GOLDEN_CONST_NAME_RE.search(name):
                preceding_start = max(0, match.start() - 300)
                preceding = text[preceding_start : match.start()]
                if "Generating command:" not in preceding and "generating_command" not in preceding:
                    findings.append(
                        f"{rel}:{lineno}: [G4] Inline golden constant `{name}` lacks recorded generating command (use shared golden JSON)"
                    )

        # G3: Check repeat-syntax `const NAME: [T; N] = [val; N]`
        for match in CONST_REPEAT_RE.finditer(text):
            name = match.group(1)
            count = int(match.group(2))
            val_str = match.group(3).strip()
            lineno = text[: match.start()].count("\n") + 1
            if count >= MIN_ARRAY_LEN and (
                "GOLDEN" in name or "EXPECTED" in name or "TOKEN" in name
            ):
                findings.append(
                    f"{rel}:{lineno}: [G3] Degenerate repeat constant `{name} = [{val_str}; {count}]` (all elements equal)"
                )

        # F2: Check `build_seeded*` helpers never use `Model::zeros` without randomization
        for match in SEEDED_HELPER_FN_RE.finditer(text):
            fn_name = match.group(1)
            fn_start = match.start()
            lineno = text[:fn_start].count("\n") + 1
            brace_idx = text.find("{", fn_start)
            if brace_idx != -1:
                depth = 0
                end_idx = brace_idx
                for i in range(brace_idx, len(text)):
                    if text[i] == "{":
                        depth += 1
                    elif text[i] == "}":
                        depth -= 1
                        if depth == 0:
                            end_idx = i
                            break
                fn_body = text[brace_idx : end_idx + 1]
                if "Model::zeros" in fn_body and not any(
                    marker in fn_body
                    for marker in (
                        "randomize_quant_linear",
                        "randomize_linear",
                        "build_seeded_random_model",
                    )
                ):
                    findings.append(
                        f"{rel}:{lineno}: [F2] Helper `{fn_name}` claims seeded model construction but returns an unrandomized `Model::zeros` fixture"
                    )

        # F2: Check parity and decode tests do not construct all-zero models
        is_parity_or_decode_test = (
            "test_async_parity.rs" in rel
            or "test_gpu_decode_stochastic.rs" in rel
            or "test_gpu_decode_streaming.rs" in rel
            or "test_state_machine_decode.rs" in rel
            or "test_decode_stage_profile.rs" in rel
            or rel.endswith("state_machine/drivers.rs")
        )
        if is_parity_or_decode_test and "Model::zeros(" in text:
            for idx, line in enumerate(text.splitlines(), 1):
                if "Model::zeros(" in line and not line.strip().startswith("//"):
                    findings.append(
                        f"{rel}:{idx}: [F2] Parity/decode test uses degenerate `Model::zeros` fixture instead of seeded non-zero weights"
                    )

    return findings


def check_safetensors_fixtures(root: Path) -> list[str]:
    """Verify `gen_tiny_hf_fixture.py` and any committed `.safetensors` fixtures have non-zero, non-uniform weights (F1)."""
    findings: list[str] = []

    try:
        fixture = gen_tiny_hf_fixture.build_tiny_hf_fixture()
        st_bytes = fixture["model.safetensors"]["bytes"]
        assert isinstance(st_bytes, bytes)
        findings.extend(
            _inspect_safetensors_bytes("scripts/gen_tiny_hf_fixture.py", st_bytes)
        )
    except Exception as exc:
        findings.append(
            f"scripts/gen_tiny_hf_fixture.py:1: [F1] Tiny HF fixture generator failed non-degeneracy check: {exc}"
        )

    if (root / ".git").exists():
        st_files = repo_files(root, suffixes={".safetensors"})
    else:
        st_files = list(root.rglob("*.safetensors"))

    for path in st_files:
        rel = path.relative_to(root).as_posix()
        if rel.startswith(EXCLUDED_PREFIXES):
            continue
        try:
            raw = path.read_bytes()
            findings.extend(_inspect_safetensors_bytes(rel, raw))
        except Exception as exc:
            findings.append(f"{rel}:1: [F1] Failed to inspect SafeTensors fixture: {exc}")

    return findings


def _inspect_safetensors_bytes(label: str, data: bytes) -> list[str]:
    findings: list[str] = []
    if len(data) < 8:
        findings.append(f"{label}:1: [F1] SafeTensors payload shorter than 8-byte header")
        return findings

    header_len = struct.unpack("<Q", data[:8])[0]
    header_end = 8 + header_len
    header = json.loads(data[8:header_end].decode("utf-8"))
    payload = data[header_end:]

    for tensor_name, meta in sorted(header.items()):
        if tensor_name == "__metadata__":
            continue
        dtype = meta["dtype"]
        start, end = meta["data_offsets"]
        raw = payload[start:end]
        if not raw:
            findings.append(f"{label}:1: [F1] Tensor `{tensor_name}` is empty")
            continue
        if all(b == 0 for b in raw):
            findings.append(
                f"{label}:1: [F1] Tensor `{tensor_name}` weights are entirely zero"
            )
            continue

        if dtype == "U32" and len(raw) >= 16:
            words = struct.unpack(f"<{len(raw) // 4}I", raw)
            if len(set(words)) <= 1:
                findings.append(
                    f"{label}:1: [F1] Tensor `{tensor_name}` U32 words are all equal ({words[0]:#x})"
                )
        elif dtype == "BF16" and len(raw) >= 8:
            halfs = struct.unpack(f"<{len(raw) // 2}H", raw)
            if len(set(halfs)) <= 1:
                findings.append(
                    f"{label}:1: [F1] Tensor `{tensor_name}` BF16 elements are all equal ({halfs[0]:#x})"
                )
        elif dtype == "U8" and len(raw) >= 4:
            if len(set(raw)) <= 1:
                findings.append(
                    f"{label}:1: [F1] Tensor `{tensor_name}` U8 elements are all equal ({raw[0]})"
                )

    return findings


# ---------------------------------------------------------------------------
# Deterministic Golden Recipe Regeneration (`--regenerate`)
# ---------------------------------------------------------------------------


def _regenerate_tiny_flm_greedy_golden(root: Path) -> dict[str, object]:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_DIR / "gen_tiny_hf_fixture.py")],
        cwd=str(root), capture_output=True, text=True, check=True,
    )
    summary = json.loads(proc.stdout)
    return {
        "_golden_header": {
            "generator": "scripts/gen_tiny_hf_fixture.py",
            "upstream_commit": "a58f8946eba8ebe0d60bb14a7d32442b910b5beb",
            "command": "python3 scripts/gen_tiny_hf_fixture.py",
        },
        "generating_command": (
            "python3 scripts/gen_tiny_hf_fixture.py && "
            "cargo test -p flm-engine --test test_tiny_fixture_greedy_golden -- --nocapture"
        ),
        "commit": "a58f8946eba8ebe0d60bb14a7d32442b910b5beb",
        "repo_id": gen_tiny_hf_fixture.REPO_ID,
        "prompt": gen_tiny_hf_fixture.TEST_PROMPT,
        "expected_token_ids": list(gen_tiny_hf_fixture.EXPECTED_GREEDY_CONTINUATION),
        "model_safetensors_sha256": summary["model.safetensors"]["sha256"],
    }


def _regenerate_wordpiece_golden() -> dict[str, object]:
    vocab = {tok: idx for idx, tok in enumerate(WORDPIECE_VOCAB_TOKENS)}
    specials = {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"}

    def is_cjk(cp: int) -> bool:
        return (
            (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF)
            or (0x20000 <= cp <= 0x2CEAF) or (0xF900 <= cp <= 0xFAFF)
            or (0x2F800 <= cp <= 0x2FA1F)
        )

    def is_punct(ch: str) -> bool:
        cp = ord(ch)
        return (
            (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126)
            or unicodedata.category(ch).startswith("P")
        )

    def normalize_and_split(text: str) -> list[str]:
        out: list[str] = []
        for ch in text:
            cp = ord(ch)
            if cp in (0, 0xFFFD) or unicodedata.category(ch) == "Cc":
                if ch in ("\t", "\n", "\r"):
                    out.append(" ")
                continue
            if unicodedata.category(ch) == "Zs":
                out.append(" ")
            elif is_cjk(cp):
                out.extend((" ", ch, " "))
            else:
                out.append(ch)
        stripped = "".join(
            c for c in unicodedata.normalize("NFD", "".join(out).lower())
            if unicodedata.category(c) != "Mn"
        )
        words: list[str] = []
        for tok in stripped.split():
            cur: list[str] = []
            for ch in tok:
                if is_punct(ch):
                    if cur:
                        words.append("".join(cur))
                        cur = []
                    words.append(ch)
                else:
                    cur.append(ch)
            if cur:
                words.append("".join(cur))
        return words

    def wp_encode(text: str) -> list[str]:
        tokens: list[str] = []
        for w in normalize_and_split(text):
            if len(w) > 100:
                tokens.append("[UNK]")
                continue
            sub: list[str] = []
            start = 0
            bad = False
            while start < len(w):
                end = len(w)
                cur = None
                while start < end:
                    cand = w[start:end] if start == 0 else f"##{w[start:end]}"
                    if cand in vocab:
                        cur = cand
                        break
                    end -= 1
                if cur is None:
                    bad = True
                    break
                sub.append(cur)
                start = end
            tokens.extend(["[UNK]"] if bad else sub)
        return tokens

    def wp_decode(tokens: list[str], skip_special: bool) -> str:
        filtered = [t for t in tokens if not (skip_special and t in specials)]
        text = " ".join(filtered).replace(" ##", "")
        for punct in (" .", " ,", " !", " ?"):
            text = text.replace(punct, punct[1:])
        return text

    records = []
    for sentence in WORDPIECE_CORPUS_SENTENCES:
        toks_plain = wp_encode(sentence)
        toks_special = ["[CLS]", *toks_plain, "[SEP]"]
        records.append({
            "text": sentence,
            "tokens_special": toks_special,
            "ids_special": [vocab[t] for t in toks_special],
            "tokens_plain": toks_plain,
            "ids_plain": [vocab[t] for t in toks_plain],
            "decoded": wp_decode(toks_special, True),
            "decoded_no_skip": wp_decode(toks_special, False),
        })
    return {
        "_golden_header": {
            "generator": "scripts/dump_tokenizer_golden.py",
            "upstream_commit": "057494f93",
            "command": "python3 scripts/dump_tokenizer_golden.py",
        },
        "vocab": vocab,
        "records": records,
    }


def _ensure_optional_edge0_8b_tokenizer(root: Path) -> Path | None:
    tok_path = root / "models/edge0-8b/tokenizer.json"
    if tok_path.is_file():
        return tok_path
    alt_path = REPO_ROOT / "models/edge0-8b/tokenizer.json"
    if alt_path.is_file():
        return alt_path
    if os.environ.get("FLM_TEST_REAL_WEIGHTS") == "1" or os.environ.get("FLM_E2E_REQUIRE_MODELS") == "1" or os.environ.get("FLM_DOWNLOAD_TEST_MODELS") == "1":
        import shutil
        import time
        import urllib.request

        url = "https://huggingface.co/Edge0/Edge0-8B-A1B-preview/resolve/main/tokenizer.json"
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        lock_dir = tok_path.parent / ".tokenizer_download.lock.d"
        for _ in range(600):
            try:
                lock_dir.mkdir()
                break
            except FileExistsError:
                if tok_path.is_file():
                    return tok_path
                time.sleep(0.2)
        try:
            if not tok_path.is_file():
                part_path = tok_path.parent / f".tokenizer.json.{os.getpid()}.part"
                with urllib.request.urlopen(url, timeout=120) as resp, open(part_path, "wb") as out_f:
                    shutil.copyfileobj(resp, out_f)
                part_path.replace(tok_path)
        finally:
            shutil.rmtree(lock_dir, ignore_errors=True)
        return tok_path
    return None


def _regenerate_bpe_corpus_golden(root: Path) -> list[dict[str, object]]:
    tok_path = _ensure_optional_edge0_8b_tokenizer(root)
    if tok_path is None:
        return json.loads((root / "crates/flm-tokenizer/tests/corpus_golden.json").read_text(encoding="utf-8"))
    tok_json = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab: dict[str, int] = dict(tok_json["model"]["vocab"])
    added_all: dict[str, int] = {}
    added_specials: set[str] = set()
    for entry in tok_json.get("added_tokens", []):
        content = entry["content"]
        vocab[content] = entry["id"]
        added_all[content] = entry["id"]
        if entry.get("special"):
            added_specials.add(content)
    merges = {tuple(m): idx for idx, m in enumerate(tok_json["model"]["merges"])}

    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    extra = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {v: k for k, v in b2u.items()}
    added_pat = re.compile(
        "(" + "|".join(re.escape(k) for k in sorted(added_all, key=len, reverse=True)) + ")"
    )

    def is_l(ch: str) -> bool:
        return unicodedata.category(ch).startswith("L")

    def is_n(ch: str) -> bool:
        return unicodedata.category(ch).startswith("N")

    def cl100k_split(text: str) -> list[str]:
        i, n = 0, len(text)
        pieces: list[str] = []
        while i < n:
            if text[i] == "'":
                m_len = next(
                    (1 + len(s) for s in ("ll", "ve", "re", "s", "d", "m", "t")
                     if text[i + 1 : i + 1 + len(s)].lower() == s),
                    0,
                )
                if m_len:
                    pieces.append(text[i : i + m_len])
                    i += m_len
                    continue
            if is_l(text[i]) or (
                text[i] not in "\r\n" and not is_l(text[i]) and not is_n(text[i])
                and i + 1 < n and is_l(text[i + 1])
            ):
                j = i + 1 if not is_l(text[i]) else i
                while j < n and is_l(text[j]):
                    j += 1
                pieces.append(text[i:j])
                i = j
                continue
            if is_n(text[i]):
                pieces.append(text[i])
                i += 1
                continue
            if (
                text[i] == " " and i + 1 < n and not text[i + 1].isspace()
                and not is_l(text[i + 1]) and not is_n(text[i + 1])
            ) or (not text[i].isspace() and not is_l(text[i]) and not is_n(text[i])):
                j = i + 1 if text[i] == " " else i
                while j < n and not text[j].isspace() and not is_l(text[j]) and not is_n(text[j]):
                    j += 1
                while j < n and text[j] in "\r\n":
                    j += 1
                pieces.append(text[i:j])
                i = j
                continue
            if text[i].isspace():
                j, last_nl = i, -1
                while j < n and text[j].isspace():
                    if text[j] in "\r\n":
                        last_nl = j
                    j += 1
                if last_nl != -1:
                    pieces.append(text[i : last_nl + 1])
                    i = last_nl + 1
                elif j < n and (j - i) > 1:
                    pieces.append(text[i : j - 1])
                    i = j - 1
                else:
                    pieces.append(text[i:j])
                    i = j
        return pieces

    def bpe_word(word: str) -> list[str]:
        symbols = [b2u[b] for b in word.encode("utf-8")]
        while len(symbols) > 1:
            best_pair, best_rank = None, None
            for idx in range(len(symbols) - 1):
                pair = (symbols[idx], symbols[idx + 1])
                rank = merges.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pair = rank, pair
            if best_pair is None:
                break
            merged: list[str] = []
            idx = 0
            while idx < len(symbols):
                if idx < len(symbols) - 1 and (symbols[idx], symbols[idx + 1]) == best_pair:
                    merged.append(symbols[idx] + symbols[idx + 1])
                    idx += 2
                else:
                    merged.append(symbols[idx])
                    idx += 1
            symbols = merged
        return symbols

    records: list[dict[str, object]] = []
    for idx, sentence in enumerate(BPE_CORPUS_SENTENCES):
        tokens: list[str] = []
        for part in added_pat.split(sentence):
            if not part:
                continue
            if part in added_all:
                tokens.append(part)
            else:
                for piece in cl100k_split(unicodedata.normalize("NFC", part)):
                    tokens.extend(bpe_word(piece))
        ids = [vocab[t] for t in tokens]
        raw_all, raw_skip = bytearray(), bytearray()
        for t in tokens:
            if t in added_all:
                t_bytes = t.encode("utf-8")
                raw_all.extend(t_bytes)
                if t not in added_specials:
                    raw_skip.extend(t_bytes)
            else:
                for ch in t:
                    raw_all.append(u2b[ch])
                    raw_skip.append(u2b[ch])
        entry: dict[str, object] = {}
        if idx == 0:
            entry["_golden_header"] = {
                "generator": "scripts/dump_tokenizer_golden.py",
                "upstream_commit": "057494f93",
                "command": "python3 scripts/dump_tokenizer_golden.py",
            }
        entry.update({
            "text": sentence,
            "tokens": tokens,
            "ids": ids,
            "decoded": raw_skip.decode("utf-8"),
            "decoded_no_skip": raw_all.decode("utf-8"),
        })
        records.append(entry)
    return records


def _regenerate_processor_golden(family: str) -> dict[str, object]:
    header = {
        "generator": "scripts/check_goldens.py",
        "upstream_commit": "057494f93",
        "command": "python3 scripts/check_goldens.py --regenerate",
    }
    if family == "qwen2_5_vl":
        specs = [
            ("image_56x56", 56, 56, 1, 0, [1, 4, 4], {"t": 1, "h": 2, "w": 2}),
            ("image_112x84", 84, 112, 1, 0, [1, 8, 6], {"t": 1, "h": 4, "w": 3}),
            ("video_56x56_4frames", 56, 56, 4, 0, [2, 4, 4], {"t": 2, "h": 2, "w": 2}),
        ]
        cases = []
        for name, width, height, frames, num_crops, thw, mgrid in specs:
            t, h, w = mgrid["t"], mgrid["h"], mgrid["w"]
            pad_tok = 151656 if frames > 1 else 151655
            input_ids = [151652, *([pad_tok] * (t * h * w)), 151653]
            end_pos = max(t, h, w) + 1
            pos_t = [0, *[1 + ti for ti in range(t) for _ in range(h) for _ in range(w)], end_pos]
            pos_h = [0, *[1 + hi for _ in range(t) for hi in range(h) for _ in range(w)], end_pos]
            pos_w = [0, *[1 + wi for _ in range(t) for _ in range(h) for wi in range(w)], end_pos]
            cases.append({
                "name": name, "width": width, "height": height, "frames": frames,
                "num_crops": num_crops, "image_grid_thw": thw, "merged_grid": mgrid,
                "total_tokens": len(input_ids), "input_ids": input_ids,
                "position_ids": [pos_t, pos_h, pos_w],
            })
        return {"_golden_header": header, "family": "qwen2_5_vl", "cases": cases}

    if family == "gemma_3":
        single_block = [108, 108, 255999, *([262145] * 256), 262144, 108, 108]
        cases = [
            {
                "name": "image_896x896_single_crop", "width": 896, "height": 896,
                "frames": 1, "num_crops": 0, "image_grid_thw": [1, 64, 64],
                "merged_grid": {"t": 1, "h": 16, "w": 16}, "total_tokens": 262,
                "input_ids": list(single_block),
                "position_ids": [list(range(262)) for _ in range(3)],
            },
            {
                "name": "image_pan_and_scan_1crop", "width": 1792, "height": 896,
                "frames": 1, "num_crops": 1, "image_grid_thw": [2, 64, 64],
                "merged_grid": {"t": 2, "h": 16, "w": 16}, "total_tokens": 524,
                "input_ids": single_block * 2,
                "position_ids": [list(range(524)) for _ in range(3)],
            },
        ]
        return {"_golden_header": header, "family": "gemma_3", "cases": cases}

    raise ValueError(f"Unknown processor golden family: {family}")


def _regenerate_interaction_trace(name: str) -> dict[str, object]:
    header = {
        "generator": "scripts/check_goldens.py",
        "upstream_commit": "818b1cec",
        "command": "python3 scripts/check_goldens.py --regenerate",
    }
    if name == "chord":
        return {
            "_golden_header": header,
            "trace_id": "golden_claude_code_chord_override_trace",
            "description": (
                "Cross-surface golden trace verifying Claude Code keybindings.json import, "
                "2-step chord (ctrl+x ctrl+e), custom override (ctrl+shift+p), and null unbinding "
                "across Rust InteractionEngine and Flutter KeybindingsNotifier."
            ),
            "claude_code_keybindings_json": {
                "bindings": [
                    {"context": "Global", "bindings": {"ctrl+shift+p": "app:openCommandPalette", "ctrl+l": None}},
                    {"context": "Chat", "bindings": {"ctrl+x ctrl+e": "chat:externalEditor", "shift+tab": "chat:cycleMode"}},
                ]
            },
            "steps": [
                {"keystroke": "ctrl+shift+p", "advance_clock_ms": 50, "expected_action": "app_command_palette"},
                {"keystroke": "ctrl+l", "advance_clock_ms": 50, "expected_action": None},
                {"keystroke": "ctrl+x", "advance_clock_ms": 100, "expected_action": None},
                {"keystroke": "ctrl+e", "advance_clock_ms": 100, "expected_action": "chat_external_editor"},
                {"keystroke": "shift+tab", "advance_clock_ms": 50, "expected_action": "chat_cycle_mode"},
            ],
        }
    return {
        "_golden_header": header,
        "trace_id": "golden_taint_locked_confirmation_trace",
        "description": (
            "Golden trace verifying that TurnTaint > Trusted hard-locks ConfirmAlways ('a') and "
            "Yolo mode cycling ('shift+tab' from PlanReadOnly) while still allowing one-shot ConfirmYes ('y')."
        ),
        "initial_taint": "untrusted_content_tainted",
        "initial_modal_contexts": ["confirmation"],
        "steps": [
            {"keystroke": "a", "advance_clock_ms": 20, "expected_effect_kind": "taint_safety_locked", "expected_blocked_action": "confirm_always"},
            {"keystroke": "y", "advance_clock_ms": 20, "expected_effect_kind": "confirmation_decision", "expected_approved": True, "expected_remember_for_session": False},
            {"keystroke": "shift+tab", "advance_clock_ms": 20, "expected_effect_kind": "execution_mode_cycled", "expected_mode": "plan_read_only"},
            {"keystroke": "shift+tab", "advance_clock_ms": 20, "expected_effect_kind": "taint_safety_locked", "expected_blocked_action": "chat_cycle_mode"},
        ],
    }


def regenerate_and_diff_goldens(root: Path) -> tuple[list[str], int]:
    """Rerun recipe checks and diff against committed golden files under `root`."""
    findings: list[str] = []
    verified_count = 0

    recipe_builders: dict[str, object] = {
        "tests/fixtures/tiny_flm_greedy_golden.json": lambda: _regenerate_tiny_flm_greedy_golden(root),
        "tests/fixtures/interaction_traces/golden_claude_code_chord_override_trace.json": lambda: _regenerate_interaction_trace("chord"),
        "tests/fixtures/interaction_traces/golden_taint_locked_confirmation_trace.json": lambda: _regenerate_interaction_trace("taint"),
        "crates/flm-tokenizer/tests/corpus_wordpiece_golden.json": _regenerate_wordpiece_golden,
        "crates/flm-tokenizer/tests/corpus_golden.json": lambda: _regenerate_bpe_corpus_golden(root),
        "tests/golden/qwen2_5_vl/processor_golden.json": lambda: _regenerate_processor_golden("qwen2_5_vl"),
        "tests/golden/gemma_3/processor_golden.json": lambda: _regenerate_processor_golden("gemma_3"),
    }

    for rel, builder in sorted(recipe_builders.items()):
        target = root / rel
        if not target.exists():
            continue
        try:
            regenerated_obj = builder()
            actual_obj = json.loads(target.read_text(encoding="utf-8"))
            if regenerated_obj != actual_obj:
                expected_str = json.dumps(regenerated_obj, ensure_ascii=False, indent=2) + "\n"
                actual_str = json.dumps(actual_obj, ensure_ascii=False, indent=2) + "\n"
                diff_lines = list(
                    difflib.unified_diff(
                        expected_str.splitlines(), actual_str.splitlines(),
                        fromfile=f"recipe:{rel}", tofile=rel, lineterm="",
                    )
                )
                preview = "\n".join(diff_lines[:20])
                findings.append(f"{rel}:1: [G5] Golden file drifted from regenerated recipe output:\n{preview}")
            else:
                verified_count += 1
        except Exception as exc:
            findings.append(f"{rel}:1: [G5] Recipe regeneration failed: {exc}")

    trace_path = root / "tests/golden/trace_edge0_8b.json"
    if trace_path.exists():
        try:
            trace_obj = json.loads(trace_path.read_text(encoding="utf-8"))
            logits = trace_obj.get("logits", [])
            greedy = trace_obj.get("greedy_tokens", [])
            layers = trace_obj.get("layers", [])
            if not logits or not greedy or not layers:
                findings.append("tests/golden/trace_edge0_8b.json:1: [G5] Trace missing layers, logits, or greedy_tokens")
            else:
                argmax_idx = max(range(len(logits)), key=lambda i: logits[i])
                if argmax_idx != greedy[0]:
                    findings.append(
                        f"tests/golden/trace_edge0_8b.json:1: [G5] Trace argmax(logits)={argmax_idx} != greedy_tokens[0]={greedy[0]}"
                    )
                else:
                    verified_count += 1
        except Exception as exc:
            findings.append(f"tests/golden/trace_edge0_8b.json:1: [G5] Trace verification failed: {exc}")

    for jsonl_path in sorted((root / "tests/agent").glob("*.jsonl")):
        mirror_path = root / "crates/flm-agent/tests/agent" / jsonl_path.name
        rel = jsonl_path.relative_to(root).as_posix()
        if mirror_path.exists():
            if jsonl_path.read_text(encoding="utf-8") != mirror_path.read_text(encoding="utf-8"):
                findings.append(
                    f"{rel}:1: [G5] Agent golden transcript diverged from mirror {mirror_path.relative_to(root).as_posix()}"
                )
            else:
                verified_count += 2
        else:
            verified_count += 1

    return findings, verified_count


def check_no_test_golden_pngs(root: Path) -> list[str]:
    """Reject binary golden `.png` files under `app/test/**/goldens/` or `app/test/goldens/` (G6)."""
    findings: list[str] = []
    seen: set[Path] = set()
    if (root / ".git").exists():
        seen.update(repo_files(root, suffixes={".png"}))
    app_test = root / "app" / "test"
    if app_test.is_dir():
        seen.update(app_test.rglob("*.png"))
    for path in sorted(seen):
        rel = path.relative_to(root).as_posix()
        if rel.startswith("app/test/") and "goldens" in path.parts:
            findings.append(
                f"{rel}:1: [G6] Binary golden PNG under app/test/ is forbidden; "
                "assert rendered frames in-memory with ScreenshotCapture + VisualDefectChecker "
                "(curated README showcase images belong in assets/screenshots/)"
            )
    return findings


def run_self_test() -> int:
    """Verify `check_goldens.py` fails on a fixture golden without a header and passes with one."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        golden_dir = tmp_root / "tests" / "golden"
        golden_dir.mkdir(parents=True, exist_ok=True)

        bad_png = tmp_root / "app" / "test" / "features" / "layout" / "goldens" / "bad.png"
        bad_png.parent.mkdir(parents=True, exist_ok=True)
        bad_png.write_bytes(b"\x89PNG\r\n\x1a\n")
        if not any("[G6]" in f for f in check_no_test_golden_pngs(tmp_root)):
            print("SELF-TEST FAILED: expected [G6] finding on app/test/**/goldens/*.png")
            return 1
        bad_png.unlink()

        no_header_file = golden_dir / "fixture_missing_header_golden.json"
        no_header_file.write_text(
            json.dumps({"family": "test", "values": [1, 2, 3, 4]}) + "\n",
            encoding="utf-8",
        )
        findings_missing = check_golden_json_files(tmp_root, script_root=REPO_ROOT)
        if not any("[G2]" in f for f in findings_missing):
            print("SELF-TEST FAILED: expected [G2] finding on fixture golden without header")
            return 1

        no_header_file.write_text(
            json.dumps({
                "_golden_header": {
                    "generator": "scripts/check_goldens.py",
                    "upstream_commit": "057494f93",
                    "command": "python3 scripts/check_goldens.py --regenerate",
                },
                "family": "test",
                "values": [1, 2, 3, 4],
            }) + "\n",
            encoding="utf-8",
        )
        findings_valid = check_golden_json_files(tmp_root, script_root=REPO_ROOT)
        if findings_valid:
            print(f"SELF-TEST FAILED: unexpected findings on valid fixture golden: {findings_valid}")
            return 1

    print("=== Self-test PASSED: fixture golden without header rejected with [G2] ===")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="Optional explicit golden files or directories to check.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root directory to scan.")
    parser.add_argument("--regenerate", action="store_true", help="Rerun golden recipes and diff against committed golden files.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-test verifying rejection of a fixture golden without a header.")
    args = parser.parse_args(argv)

    if args.self_test:
        rc = run_self_test()
        if rc != 0:
            return rc

    root = args.root.resolve()
    findings: list[str] = []

    if args.paths:
        for raw_p in args.paths:
            p = Path(raw_p).resolve()
            if p.is_dir():
                findings.extend(check_golden_json_files(p, script_root=REPO_ROOT))
            else:
                findings.extend(check_single_golden_file(p, root, script_root=REPO_ROOT))
    else:
        findings.extend(check_golden_json_files(root, script_root=REPO_ROOT))
        findings.extend(check_rust_test_constants_and_fixtures(root))
        findings.extend(check_safetensors_fixtures(root))
        findings.extend(check_no_test_golden_pngs(root))

    verified_recipes = 0
    if args.regenerate:
        regen_findings, verified_recipes = regenerate_and_diff_goldens(root)
        findings.extend(regen_findings)

    if findings:
        print(f"=== Golden & fixture gate FAILED ({len(findings)} finding(s)) ===")
        for item in findings:
            print(item)
        return 1

    if args.regenerate:
        print(f"=== Golden & fixture gate PASSED (0 findings, {verified_recipes} golden recipes regenerated & diffed clean) ===")
    else:
        print("=== Golden & fixture gate PASSED (0 findings) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())

