#!/usr/bin/env python3
"""Generate the Dart known-hub-alias table from crates/flm-chat/src/app/models/mod.rs and crates/flm-get/src/constants.rs."""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

from gen_worker_protocol import format_dart_source

MODELS_RS = Path("crates/flm-chat/src/app/models/mod.rs")
CONSTANTS_RS = Path("crates/flm-get/src/constants.rs")
TARGET_DART = Path("app/lib/src/core/services/known_hub_aliases_generated.dart")

_ALIAS_TABLE_RE = re.compile(
    r"pub const KNOWN_HUB_ALIASES: \[KnownHubAlias; (\d+)\] = \[(.*?)\];",
    re.DOTALL,
)
_ALIAS_ENTRY_RE = re.compile(
    r"KnownHubAlias\s*\{\s*alias:\s*([A-Z0-9_]+)\s*,\s*repo:\s*([A-Z0-9_]+)\s*,?\s*\}",
    re.DOTALL,
)
_STR_CONST_RE = re.compile(r'pub const ([A-Z0-9_]+): &str = "([^"]+)";')
_EXISTING_DART_ROW_RE = re.compile(
    r"KnownHubAlias\(\s*alias:\s*'([^']+)'\s*,\s*repo:\s*'([^']+)'\s*,\s*weightBytes:\s*(\d+)",
    re.DOTALL,
)


def suggested_size_tag_from_weight_bytes(weight_bytes: int) -> str:
    """Mirror `flm_get::search::suggested_size_tag_from_weight_bytes`."""
    if weight_bytes <= 1_288_490_188:
        return "<1B · Tiny (<1.2 GB)"
    if weight_bytes <= 2_362_232_012:
        return "1B–3B · Small (1–2 GB)"
    if weight_bytes <= 4_080_218_931:
        return "4B · Small (2–4 GB)"
    if weight_bytes <= 7_301_444_403:
        return "8B · Medium (4–7 GB)"
    if weight_bytes <= 12_884_901_888:
        return "10B–20B · Large (7–12 GB)"
    return "20B+ · XLarge (12+ GB)"


def _parse_existing_dart_weights(root: Path) -> dict[str, int]:
    target = root / TARGET_DART
    if not target.exists():
        return {}
    text = target.read_text(encoding="utf-8")
    return {
        repo: int(weight_str)
        for _alias, repo, weight_str in _EXISTING_DART_ROW_RE.findall(text)
    }


def _fetch_hub_safetensors_weight_bytes(repo: str) -> int | None:
    url = f"https://huggingface.co/api/models/{repo}?blobs=true"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ferrisLM-codegen/1.0"})
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        siblings = data.get("siblings") or []
        file_sizes = {
            str(s.get("rfilename") or ""): int(s.get("size") or (s.get("lfs") or {}).get("size") or 0)
            for s in siblings
        }
        st_total = sum(sz for name, sz in file_sizes.items() if name.endswith(".safetensors"))
        if st_total > 0:
            return st_total
        # Multi-file StrataPack (`model-skeleton.gguf` + `experts.bin` + `latent_dense_q4.bin` + `ple-fp8.gguf`)
        if "model-skeleton.gguf" in file_sizes and "experts.bin" in file_sizes:
            strata_core = ("model-skeleton.gguf", "experts.bin", "latent_dense_q4.bin", "ple-fp8.gguf")
            strata_total = sum(file_sizes.get(k, 0) for k in strata_core)
            if strata_total > 0:
                return strata_total
        # Single-quant or multi-quant GGUF repository: prefer Q4_K_M / UD-Q4_K_M, else smallest >= 4-bit GGUF
        ggufs = [
            (name, sz)
            for name, sz in file_sizes.items()
            if name.lower().endswith(".gguf") and "mmproj" not in name.lower() and sz > 0
        ]
        for pref in ("q4_k_m", "ud-q4_k_m", "q4_k_xl", "q4_0"):
            for name, sz in ggufs:
                if pref in name.lower():
                    return sz
        if ggufs:
            return sorted(sz for _n, sz in ggufs)[len(ggufs) // 2]
    except Exception:
        return None
    return None


def extract_known_aliases(
    models_rs: str,
    constants_rs: str,
    existing_weights: dict[str, int] | None = None,
) -> list[tuple[str, str, int, str]]:
    """Return `(alias, repo, weight_bytes, size_tag)` tuples in declaration order."""
    consts = dict(_STR_CONST_RE.findall(constants_rs))
    table = _ALIAS_TABLE_RE.search(models_rs)
    if table is None:
        raise RuntimeError(f"KNOWN_HUB_ALIASES not found in {MODELS_RS}")
    declared_len = int(table.group(1))
    entries = _ALIAS_ENTRY_RE.findall(table.group(2))
    if len(entries) != declared_len:
        raise RuntimeError(
            f"KNOWN_HUB_ALIASES declares {declared_len} entries but {len(entries)} were parsed"
        )
    weights_map = existing_weights or {}
    resolved: list[tuple[str, str, int, str]] = []
    for alias_const, repo_const in entries:
        try:
            alias = consts[alias_const]
            repo = consts[repo_const]
        except KeyError as missing:
            raise RuntimeError(
                f"{missing} referenced by KNOWN_HUB_ALIASES is not a string const in {CONSTANTS_RS}"
            ) from missing
        weight_bytes = weights_map.get(repo) or _fetch_hub_safetensors_weight_bytes(repo) or 0
        size_tag = suggested_size_tag_from_weight_bytes(weight_bytes)
        resolved.append((alias, repo, weight_bytes, size_tag))
    return resolved


def render_dart_source(aliases: list[tuple[str, str, int, str]]) -> str:
    """Render the Dart alias table; the output is `dart format`ted."""
    rows = "\n".join(
        f"    KnownHubAlias(alias: '{alias}', repo: '{repo}', weightBytes: {weight_bytes}, sizeTag: '{size_tag}'),"
        for alias, repo, weight_bytes, size_tag in aliases
    )
    return format_dart_source(
        f"""// GENERATED CODE - DO NOT MODIFY BY HAND.
// Source of truth: {MODELS_RS.as_posix()} (KNOWN_HUB_ALIASES)
//                  {CONSTANTS_RS.as_posix()} (alias / repo string consts)
// Regenerate with: python3 scripts/gen_known_hub_aliases.py
// Checked in CI by: python3 scripts/check_generated.py
import 'package:flutter/foundation.dart';

/// Known `flm-get` short alias paired with its canonical hub repository and weight-size metadata.
@immutable
class KnownHubAlias {{
  /// Short alias accepted by `flm_get::HubSource::parse` (e.g. the 8B alias).
  final String alias;

  /// Canonical `owner/name` hub repository the alias resolves to.
  final String repo;

  /// Estimated weight footprint in bytes.
  final int weightBytes;

  /// Suggested weight-size category tag.
  final String sizeTag;

  const KnownHubAlias({{
    required this.alias,
    required this.repo,
    required this.weightBytes,
    required this.sizeTag,
  }});

  /// Repository name without the owner prefix, used as a display label.
  String get repoName {{
    final int slash = repo.lastIndexOf('/');
    return slash < 0 ? repo : repo.substring(slash + 1);
  }}

  /// Widget-key-safe form of [alias] (`[^a-z0-9]` runs collapsed to `_`).
  String get widgetKeySuffix =>
      alias.toLowerCase().replaceAll(RegExp(r'[^a-z0-9]+'), '_');

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is KnownHubAlias &&
          other.alias == alias &&
          other.repo == repo &&
          other.weightBytes == weightBytes &&
          other.sizeTag == sizeTag);

  @override
  int get hashCode => Object.hash(alias, repo, weightBytes, sizeTag);
}}

/// Alias table mirrored from Rust `KNOWN_HUB_ALIASES`, in declaration order.
abstract final class KnownHubAliases {{
  static const int maxBytesSub1B = 1288490188;
  static const int maxBytes1BTo3B = 2362232012;
  static const int maxBytes4B = 4080218931;
  static const int maxBytes8B = 7301444403;
  static const int maxBytes10BTo20B = 12884901888;

  static const String sizeTagSub1B = '<1B · Tiny (<1.2 GB)';
  static const String sizeTag1BTo3B = '1B–3B · Small (1–2 GB)';
  static const String sizeTag4B = '4B · Small (2–4 GB)';
  static const String sizeTag8B = '8B · Medium (4–7 GB)';
  static const String sizeTag10BTo20B = '10B–20B · Large (7–12 GB)';
  static const String sizeTag20BPlus = '20B+ · XLarge (12+ GB)';

  static const List<KnownHubAlias> all = <KnownHubAlias>[
{rows}
  ];

  /// Mirrors `flm_get::search::suggested_size_tag_from_weight_bytes`.
  static String suggestedSizeTagFromWeightBytes(int weightBytes) {{
    if (weightBytes <= maxBytesSub1B) return sizeTagSub1B;
    if (weightBytes <= maxBytes1BTo3B) return sizeTag1BTo3B;
    if (weightBytes <= maxBytes4B) return sizeTag4B;
    if (weightBytes <= maxBytes8B) return sizeTag8B;
    if (weightBytes <= maxBytes10BTo20B) return sizeTag10BTo20B;
    return sizeTag20BPlus;
  }}

  /// Resolves [aliasOrRepo] (case-insensitive short alias or full repo) to a known alias.
  static KnownHubAlias? tryResolve(String aliasOrRepo) {{
    final String normalized = aliasOrRepo.trim().toLowerCase();
    if (normalized.isEmpty) return null;
    for (final KnownHubAlias entry in all) {{
      if (entry.alias.toLowerCase() == normalized ||
          entry.repo.toLowerCase() == normalized) {{
        return entry;
      }}
    }}
    return null;
  }}
}}
"""
    )


def render_from_repo(root: Path) -> str:
    """Render the Dart source for the repository rooted at [root]."""
    return render_dart_source(
        extract_known_aliases(
            (root / MODELS_RS).read_text(encoding="utf-8"),
            (root / CONSTANTS_RS).read_text(encoding="utf-8"),
            _parse_existing_dart_weights(root),
        )
    )


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    generated = render_from_repo(root)
    (root / TARGET_DART).write_text(generated, encoding="utf-8")
    print(f"Generated {TARGET_DART} ({len(generated.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
