import 'package:flutter/material.dart';

import 'slash_command_descriptors_generated.dart';

/// Strongly-typed reasoning mode selector matching Rust SSOT
/// (`flm_chat::types::ThinkingMode` and `flm_agent::commands::SlashThinkingMode`).
enum ThinkingMode {
  auto('auto', Icons.psychology_outlined),
  on('on', Icons.psychology_rounded),
  compact('compact', Icons.compress_rounded),
  off('off', Icons.bolt_rounded);

  const ThinkingMode(this.wireName, this.icon);

  /// Canonical wire identifier matching Rust SSOT (`flm_chat::types::ThinkingMode`).
  final String wireName;

  /// Icon representing this thinking mode.
  final IconData icon;

  /// Canonical metadata descriptor mirrored from the Rust backend SSOT.
  CanonicalThinkingModeDescriptor get descriptor =>
      GeneratedThinkingModes.all.firstWhere((d) => d.id == wireName);

  /// Human-readable label shown in menus.
  String get displayName => descriptor.title;

  /// Compact label shown on composer pill.
  String get shortLabel => switch (this) {
        ThinkingMode.auto => 'Think: Auto',
        _ => descriptor.shortLabel,
      };

  /// Descriptive tooltip for accessibility.
  String get tooltip => descriptor.description;

  /// Backward-compatibility alias for [on].
  static const ThinkingMode deepThink = ThinkingMode.on;

  /// Backward-compatibility alias for [off].
  static const ThinkingMode fastNoThink = ThinkingMode.off;

  /// Whether this mode enables `<think>` chain-of-thought generation.
  bool get isThinkingEnabled => this != ThinkingMode.off;

  /// Explicit boolean override passed to backend (`true` = thinking enabled, `false` = fast no-think, `null` = auto/preset default).
  bool? get enableThinking => switch (this) {
        ThinkingMode.auto => null,
        ThinkingMode.on => true,
        ThinkingMode.compact => true,
        ThinkingMode.off => false,
      };

  /// Cycles to the next thinking mode (`Auto -> On -> Compact -> Off -> Auto`).
  ThinkingMode get next => switch (this) {
        ThinkingMode.auto => ThinkingMode.on,
        ThinkingMode.on => ThinkingMode.compact,
        ThinkingMode.compact => ThinkingMode.off,
        ThinkingMode.off => ThinkingMode.auto,
      };
}
