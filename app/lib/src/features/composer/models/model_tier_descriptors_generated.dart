// GENERATED CODE - DO NOT MODIFY BY HAND.
// Source of truth:
//   - crates/flm-config/src/tiers/descriptors.rs (ALL_MODEL_TIER_DESCRIPTORS)
// Regenerate with: python3 scripts/gen_slash_commands.py
// Checked in CI by: python3 scripts/check_generated.py
import 'package:flutter/foundation.dart';

/// Canonical model tier capability and selection descriptor mirrored from Rust SSOT.
///
/// Shared directly with the pre-agent auto-routing triage prompt and CLI `flm models`.
@immutable
class CanonicalModelTierDescriptor {
  final String id;
  final String shortLabel;
  final String label;
  final String rangeLabel;
  final String roleTitle;
  final String bestFor;
  final bool isCloud;

  const CanonicalModelTierDescriptor({
    required this.id,
    required this.shortLabel,
    required this.label,
    required this.rangeLabel,
    required this.roleTitle,
    required this.bestFor,
    required this.isCloud,
  });

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is CanonicalModelTierDescriptor &&
          other.id == id &&
          other.shortLabel == shortLabel &&
          other.label == label &&
          other.rangeLabel == rangeLabel &&
          other.roleTitle == roleTitle &&
          other.bestFor == bestFor &&
          other.isCloud == isCloud);

  @override
  int get hashCode => Object.hash(
        id,
        shortLabel,
        label,
        rangeLabel,
        roleTitle,
        bestFor,
        isCloud,
      );
}

/// Canonical table of model routing tiers generated from Rust backend SSOT.
abstract final class GeneratedModelTiers {
  static const List<CanonicalModelTierDescriptor> all =
      <CanonicalModelTierDescriptor>[
    CanonicalModelTierDescriptor(
      id: 'tiny',
      shortLabel: 'Tiny',
      label: 'Tiny (0.5B–2B)',
      rangeLabel: '0.5B–2B',
      roleTitle: 'Quick Q&A',
      bestFor: 'Instant replies, quick Q&A, and 1-step file lookups',
      isCloud: false,
    ),
    CanonicalModelTierDescriptor(
      id: 'small',
      shortLabel: 'Small',
      label: 'Small (2B–4B)',
      rangeLabel: '2B–4B',
      roleTitle: 'Light Text',
      bestFor: 'Light prose, translation, and short summaries',
      isCloud: false,
    ),
    CanonicalModelTierDescriptor(
      id: 'medium',
      shortLabel: 'Medium',
      label: 'Medium (6B–9B)',
      rangeLabel: '6B–9B',
      roleTitle: 'Everyday Coding',
      bestFor:
          'Single-file coding, scripts, webpages, unit tests, and debugging',
      isCloud: false,
    ),
    CanonicalModelTierDescriptor(
      id: 'large',
      shortLabel: 'Large',
      label: 'Large (12B–35B)',
      rangeLabel: '12B–35B',
      roleTitle: 'Multi-File & Agents',
      bestFor:
          'Multi-file web and server apps, subagent workflows, refactors, and complex debugging',
      isCloud: false,
    ),
    CanonicalModelTierDescriptor(
      id: 'xlarge',
      shortLabel: 'XLarge',
      label: 'XLarge (70B+)',
      rangeLabel: '70B+',
      roleTitle: 'Deep Reasoning',
      bestFor: 'Formal proofs, distributed systems design, and deep synthesis',
      isCloud: false,
    ),
    CanonicalModelTierDescriptor(
      id: 'small_cloud',
      shortLabel: 'Cloud Small',
      label: 'Cloud Small',
      rangeLabel: 'API',
      roleTitle: 'Fast Cloud',
      bestFor: 'Fast cloud coding, multi-file apps, and tool workflows',
      isCloud: true,
    ),
    CanonicalModelTierDescriptor(
      id: 'large_cloud',
      shortLabel: 'Cloud Large',
      label: 'Cloud Large',
      rangeLabel: 'API',
      roleTitle: 'Frontier Cloud',
      bestFor:
          'Frontier cloud reasoning, formal proofs, and system architecture',
      isCloud: true,
    ),
  ];

  /// Resolves [id] (`tiny`, `small`, `medium`, `large`, `xlarge`, `small_cloud`, `large_cloud`)
  /// to its canonical descriptor.
  static CanonicalModelTierDescriptor resolve(String id) {
    final String normalized = id.trim().toLowerCase();
    for (final CanonicalModelTierDescriptor entry in all) {
      if (entry.id == normalized) {
        return entry;
      }
    }
    throw ArgumentError.value(id, 'id', 'Unknown model tier id');
  }
}
