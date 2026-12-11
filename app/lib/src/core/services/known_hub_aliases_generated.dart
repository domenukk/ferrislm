// GENERATED CODE - DO NOT MODIFY BY HAND.
// Source of truth: crates/flm-chat/src/app/models/mod.rs (KNOWN_HUB_ALIASES)
//                  crates/flm-get/src/constants.rs (alias / repo string consts)
// Regenerate with: python3 scripts/gen_known_hub_aliases.py
// Checked in CI by: python3 scripts/check_generated.py
import 'package:flutter/foundation.dart';

/// Known `flm-get` short alias paired with its canonical hub repository and weight-size metadata.
@immutable
class KnownHubAlias {
  /// Short alias accepted by `flm_get::HubSource::parse` (e.g. the 8B alias).
  final String alias;

  /// Canonical `owner/name` hub repository the alias resolves to.
  final String repo;

  /// Estimated weight footprint in bytes.
  final int weightBytes;

  /// Suggested weight-size category tag.
  final String sizeTag;

  const KnownHubAlias({
    required this.alias,
    required this.repo,
    required this.weightBytes,
    required this.sizeTag,
  });

  /// Repository name without the owner prefix, used as a display label.
  String get repoName {
    final int slash = repo.lastIndexOf('/');
    return slash < 0 ? repo : repo.substring(slash + 1);
  }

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
}

/// Alias table mirrored from Rust `KNOWN_HUB_ALIASES`, in declaration order.
abstract final class KnownHubAliases {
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
    KnownHubAlias(
        alias: 'qwen3.5-0.8b',
        repo: 'mlx-community/Qwen3.5-0.8B-MLX-4bit',
        weightBytes: 625229487,
        sizeTag: '<1B · Tiny (<1.2 GB)'),
    KnownHubAlias(
        alias: 'qwen3.5-2b',
        repo: 'mlx-community/Qwen3.5-2B-MLX-4bit',
        weightBytes: 1722271785,
        sizeTag: '1B–3B · Small (1–2 GB)'),
    KnownHubAlias(
        alias: 'gemma-4-e2b',
        repo: 'mlx-community/gemma-4-e2b-it-4bit',
        weightBytes: 3550670554,
        sizeTag: '4B · Small (2–4 GB)'),
    KnownHubAlias(
        alias: 'qwen3.5-4b',
        repo: 'mlx-community/Qwen3.5-4B-MLX-4bit',
        weightBytes: 3034300695,
        sizeTag: '4B · Small (2–4 GB)'),
    KnownHubAlias(
        alias: 'edge0-8b',
        repo: 'Edge0/Edge0-8B-A1B-preview',
        weightBytes: 4500000000,
        sizeTag: '8B · Medium (4–7 GB)'),
    KnownHubAlias(
        alias: 'gemma-4-e4b',
        repo: 'lmstudio-community/gemma-4-E4B-it-MLX-4bit',
        weightBytes: 6829300498,
        sizeTag: '8B · Medium (4–7 GB)'),
    KnownHubAlias(
        alias: 'qwen3.5-9b',
        repo: 'lmstudio-community/Qwen3.5-9B-MLX-4bit',
        weightBytes: 5950221142,
        sizeTag: '8B · Medium (4–7 GB)'),
    KnownHubAlias(
        alias: 'inkling-2-mini',
        repo: 'unsloth/Inkling-2-Mini-GGUF',
        weightBytes: 16610544608,
        sizeTag: '20B+ · XLarge (12+ GB)'),
    KnownHubAlias(
        alias: 'edge0-35b',
        repo: 'Edge0/Edge0-35B-A3B-preview',
        weightBytes: 19250000000,
        sizeTag: '20B+ · XLarge (12+ GB)'),
    KnownHubAlias(
        alias: 'qwen3.8-27b',
        repo: 'lmstudio-community/Qwen3.8-27B-MLX-4bit',
        weightBytes: 16054541599,
        sizeTag: '20B+ · XLarge (12+ GB)'),
    KnownHubAlias(
        alias: 'gigachat4-37b',
        repo: 'Xylolabs/GigaChat4-37B-A4B-MLX-4bit',
        weightBytes: 22286232120,
        sizeTag: '20B+ · XLarge (12+ GB)'),
    KnownHubAlias(
        alias: 'edge0-120b',
        repo: 'Edge0/Edge0-120B-q3k',
        weightBytes: 87233517760,
        sizeTag: '20B+ · XLarge (12+ GB)'),
    KnownHubAlias(
        alias: 'edge0-145b',
        repo: 'Edge0/Edge0-145B-q3k',
        weightBytes: 99250198720,
        sizeTag: '20B+ · XLarge (12+ GB)'),
  ];

  /// Mirrors `flm_get::search::suggested_size_tag_from_weight_bytes`.
  static String suggestedSizeTagFromWeightBytes(int weightBytes) {
    if (weightBytes <= maxBytesSub1B) return sizeTagSub1B;
    if (weightBytes <= maxBytes1BTo3B) return sizeTag1BTo3B;
    if (weightBytes <= maxBytes4B) return sizeTag4B;
    if (weightBytes <= maxBytes8B) return sizeTag8B;
    if (weightBytes <= maxBytes10BTo20B) return sizeTag10BTo20B;
    return sizeTag20BPlus;
  }

  /// Resolves [aliasOrRepo] (case-insensitive short alias or full repo) to a known alias.
  static KnownHubAlias? tryResolve(String aliasOrRepo) {
    final String normalized = aliasOrRepo.trim().toLowerCase();
    if (normalized.isEmpty) return null;
    for (final KnownHubAlias entry in all) {
      if (entry.alias.toLowerCase() == normalized ||
          entry.repo.toLowerCase() == normalized) {
        return entry;
      }
    }
    return null;
  }
}
