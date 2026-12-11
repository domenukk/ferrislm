import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../features/settings/providers/settings_provider.dart';
import '../constants/theme_constants.dart';
import 'app_theme_mode.dart';

export 'app_theme_mode.dart';

/// Writes a theme choice to its store of record; completes when the write settled.
typedef ThemePersistCallback = Future<void> Function(AppThemeMode mode);

/// Live [AppThemeMode] driving `MaterialApp`, kept in lock-step with `[ext] ui.theme_mode`.
///
/// The Rust configuration is the store of record. [initialMode] is only a first-frame cache
/// (the settings projection as it stands when the provider is created); as soon as the Rust
/// snapshot is projected, [syncFromConfig] overwrites it. Every user change goes through
/// [ThemePersistCallback], which is [ConfigProjectionNotifier.setThemeMode] in production, so a
/// rejected patch rolls this notifier back together with the settings projection.
///
/// On web builds an explicit `?theme=` query parameter previews a theme for this page load; it
/// is not persisted and an unknown value is ignored in favour of [initialMode].
class ThemeModeNotifier extends StateNotifier<AppThemeMode> {
  ThemeModeNotifier({
    required ThemePersistCallback onPersistTheme,
    AppThemeMode initialMode = AppThemeMode.unsetDefault,
  })  : _onPersistTheme = onPersistTheme,
        super(_startupThemeMode(initialMode));

  final ThemePersistCallback _onPersistTheme;

  static AppThemeMode _startupThemeMode(AppThemeMode initial) {
    if (!kIsWeb) {
      return initial;
    }
    final String? themeParam =
        Uri.base.queryParameters[ThemeConstants.themeQueryParam];
    if (themeParam == null) {
      return initial;
    }
    return AppThemeMode.tryParseWire(themeParam) ?? initial;
  }

  /// Applies [mode] immediately and persists it through the Rust configuration.
  Future<void> setThemeMode(AppThemeMode mode) {
    state = mode;
    return _onPersistTheme(mode);
  }

  /// Cycles to the next theme mode ([AppThemeMode.next]).
  Future<void> toggleTheme() => setThemeMode(state.next);

  /// Adopts the theme the Rust snapshot carries (initial load, external edit or rollback).
  void syncFromConfig(AppThemeMode mode) {
    if (state != mode) {
      state = mode;
    }
  }
}

/// Global provider for the application [AppThemeMode].
final themeModeProvider =
    StateNotifierProvider<ThemeModeNotifier, AppThemeMode>((ref) {
  final ConfigProjectionNotifier settings = ref.read(
    settingsProvider.notifier,
  );
  final ThemeModeNotifier notifier = ThemeModeNotifier(
    initialMode: ref.read(settingsProvider).themeMode,
    onPersistTheme: settings.setThemeMode,
  );
  ref.listen<AppThemeMode>(
    settingsProvider.select((state) => state.themeMode),
    (AppThemeMode? previous, AppThemeMode next) =>
        notifier.syncFromConfig(next),
  );
  return notifier;
});
