import 'package:flutter/material.dart';

import '../constants/string_constants.dart';
import '../constants/theme_constants.dart';
import 'app_theme.dart';

/// Strongly typed application theme mode with associated metadata and theme builders.
///
/// The persisted value lives in the Rust-owned `agent.toml` (`[ext] ui.theme_mode`) and is
/// exchanged with the FFI as [wireName].
enum AppThemeMode {
  system(
    wireName: ThemeConstants.themeWireSystem,
    displayName: StringConstants.themeModeSystem,
    icon: Icons.brightness_auto_outlined,
    description: StringConstants.themeDescriptionSystem,
    materialThemeMode: ThemeMode.system,
  ),
  light(
    wireName: ThemeConstants.themeWireLight,
    displayName: StringConstants.themeModeLight,
    icon: Icons.light_mode_outlined,
    description: StringConstants.themeDescriptionLight,
    materialThemeMode: ThemeMode.light,
  ),
  dark(
    wireName: ThemeConstants.themeWireDark,
    displayName: StringConstants.themeModeDark,
    icon: Icons.dark_mode_outlined,
    description: StringConstants.themeDescriptionDark,
    materialThemeMode: ThemeMode.dark,
  ),
  lightsOut(
    wireName: ThemeConstants.themeWireLightsOut,
    displayName: StringConstants.themeModeLightsOut,
    icon: Icons.nightlight_round,
    description: StringConstants.themeDescriptionLightsOut,
    materialThemeMode: ThemeMode.dark,
  );

  const AppThemeMode({
    required this.wireName,
    required this.displayName,
    required this.icon,
    required this.description,
    required this.materialThemeMode,
  });

  /// Theme used when `[ext] ui.theme_mode` is not set in the Rust configuration.
  static const AppThemeMode unsetDefault = AppThemeMode.dark;

  /// Wire format identifier used in query parameters and configuration.
  final String wireName;

  /// Human-readable display label.
  final String displayName;

  /// Associated Material icon.
  final IconData icon;

  /// One-line description of the mode, shown for the active selection in Settings.
  final String description;

  /// Underlying Flutter Material [ThemeMode].
  final ThemeMode materialThemeMode;

  /// Returns the next theme in the forward cycle (Light -> Dark -> Lights Out -> System -> Light).
  AppThemeMode get next => switch (this) {
        AppThemeMode.light => AppThemeMode.dark,
        AppThemeMode.dark => AppThemeMode.lightsOut,
        AppThemeMode.lightsOut => AppThemeMode.system,
        AppThemeMode.system => AppThemeMode.light,
      };

  /// Constructs the effective [ThemeData] for dark themes (Dark vs Lights Out).
  ThemeData get effectiveDarkThemeData => switch (this) {
        AppThemeMode.lightsOut => AppTheme.lightsOut(),
        AppThemeMode.system ||
        AppThemeMode.light ||
        AppThemeMode.dark =>
          AppTheme.dark(),
      };

  /// Parses a wire identifier (including the legacy `lightsout` / `black` spellings).
  ///
  /// Returns `null` for an unknown identifier so callers can surface the problem instead of
  /// silently picking a theme.
  static AppThemeMode? tryParseWire(String raw) {
    final String normalized = raw.toLowerCase().trim();
    for (final AppThemeMode mode in AppThemeMode.values) {
      if (mode.wireName == normalized) {
        return mode;
      }
    }
    if (normalized == ThemeConstants.themeWireLightsOutAlt ||
        normalized == ThemeConstants.themeWireBlackAlt) {
      return AppThemeMode.lightsOut;
    }
    return null;
  }
}
