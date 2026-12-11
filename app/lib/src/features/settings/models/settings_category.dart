import 'package:flutter/material.dart';

import '../../../core/constants/string_constants.dart';

/// Top-level Settings categories. Each category is the single home of the
/// features it lists, rendered as one page in the two-pane [SettingsScreen].
enum SettingsCategory {
  appearance(
    title: StringConstants.settingsCategoryAppearance,
    subtitle: StringConstants.settingsCategoryAppearanceSubtitle,
    icon: Icons.palette_outlined,
    selectedIcon: Icons.palette,
  ),
  modelsAndBackend(
    title: StringConstants.settingsCategoryModels,
    subtitle: StringConstants.settingsCategoryModelsSubtitle,
    icon: Icons.memory_outlined,
    selectedIcon: Icons.memory,
  ),
  assistant(
    title: StringConstants.settingsCategoryAssistant,
    subtitle: StringConstants.settingsCategoryAssistantSubtitle,
    icon: Icons.smart_toy_outlined,
    selectedIcon: Icons.smart_toy,
  ),
  toolsAndAgents(
    title: StringConstants.settingsCategoryTools,
    subtitle: StringConstants.settingsCategoryToolsSubtitle,
    icon: Icons.extension_outlined,
    selectedIcon: Icons.extension,
  ),
  securityAndPrivacy(
    title: StringConstants.settingsCategorySecurity,
    subtitle: StringConstants.settingsCategorySecuritySubtitle,
    icon: Icons.security_outlined,
    selectedIcon: Icons.security,
  ),
  developer(
    title: StringConstants.settingsCategoryDeveloper,
    subtitle: StringConstants.settingsCategoryDeveloperSubtitle,
    icon: Icons.developer_mode_outlined,
    selectedIcon: Icons.developer_mode,
  );

  const SettingsCategory({
    required this.title,
    required this.subtitle,
    required this.icon,
    required this.selectedIcon,
  });

  /// Human-readable category name shown in the pane and as the page title.
  final String title;

  /// One-line summary of what the category configures.
  final String subtitle;

  /// Icon shown when the category is not selected.
  final IconData icon;

  /// Icon shown when the category is selected.
  final IconData selectedIcon;

  /// Stable widget key for the category entry in the pane.
  Key get tileKey => Key('settings_category_$name');
}
