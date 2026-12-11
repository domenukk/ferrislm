import 'package:flutter/material.dart';

import '../../../core/constants/string_constants.dart';

/// Navigation tabs available within the Studio Workbench surface.
enum StudioTab {
  preview(
    label: StringConstants.studioPreviewTab,
    shortLabel: StringConstants.studioPreviewTab,
    icon: Icons.visibility_outlined,
    activeIcon: Icons.visibility,
  ),
  source(
    label: StringConstants.studioSourceTab,
    shortLabel: StringConstants.studioSourceTab,
    icon: Icons.code_outlined,
    activeIcon: Icons.code,
  ),
  activityConsole(
    label: StringConstants.studioActivityTab,
    shortLabel: StringConstants.studioActivityShort,
    icon: Icons.terminal_outlined,
    activeIcon: Icons.terminal,
  ),
  files(
    label: StringConstants.studioFilesTab,
    shortLabel: StringConstants.studioFilesShort,
    icon: Icons.folder_open_outlined,
    activeIcon: Icons.folder_open,
  );

  final String label;
  final String shortLabel;
  final IconData icon;
  final IconData activeIcon;

  const StudioTab({
    required this.label,
    required this.shortLabel,
    required this.icon,
    required this.activeIcon,
  });

  /// Human-readable tab label.
  String get displayName => label;

  /// Material icon code point.
  int get iconCodePoint => icon.codePoint;

  /// Alias for `source`.
  static const StudioTab content = StudioTab.source;

  /// Alias for `activityConsole`.
  static const StudioTab activity = StudioTab.activityConsole;

  /// Alias for `activityConsole` representing the interactive terminal drawer (`L92.D.1`, `L92.D.2`).
  static const StudioTab terminal = StudioTab.activityConsole;
}
