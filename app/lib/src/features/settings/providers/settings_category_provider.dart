import 'dart:async';

import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../data/settings_config_error.dart';
import '../models/settings_category.dart';
import 'settings_provider.dart';

/// Dotted `agent.toml` key behind the remembered Settings page.
const String _settingsLastCategoryKey = 'ext.ui.settings.last_category';

/// Parses the persisted `[ext] ui.settings.last_category` value.
///
/// Returns `null` when the key is unset (fresh install); throws
/// [ConfigSnapshotInvalid] for a value no [SettingsCategory] is named after.
SettingsCategory? _categoryFromWire(String? wire) {
  if (wire == null) {
    return null;
  }
  for (final SettingsCategory category in SettingsCategory.values) {
    if (category.name == wire) {
      return category;
    }
  }
  throw ConfigSnapshotInvalid(key: _settingsLastCategoryKey, value: wire);
}

/// Persists the selected category through the settings gateway.
///
/// Resolves to `null` once Rust accepted the change, otherwise to the typed error.
typedef SettingsCategoryPersistCallback = Future<SettingsConfigError?> Function(
  SettingsCategory category,
);

/// Selected [SettingsCategory] of the two-pane Settings shell.
///
/// Every user selection is persisted via [onPersist]; the selection itself is
/// live navigation state and is kept even when Rust rejects the write (the
/// failure is recorded in the settings load state and rendered by the banner).
class SettingsCategoryNotifier extends StateNotifier<SettingsCategory> {
  SettingsCategoryNotifier({
    required SettingsCategoryPersistCallback onPersist,
    SettingsCategory initial = SettingsCategory.appearance,
  })  : _onPersist = onPersist,
        super(initial);

  final SettingsCategoryPersistCallback _onPersist;

  /// Selects [category] and persists it; resolves to the persistence outcome.
  Future<SettingsConfigError?> select(SettingsCategory category) {
    super.state = category;
    return _onPersist(category);
  }

  /// Assignment form of [select] for call sites that cannot await; the outcome
  /// is still surfaced through the settings load state.
  @override
  set state(SettingsCategory value) {
    unawaited(select(value));
  }

  /// Mirrors a category read from the Rust snapshot; never writes back.
  void syncFromSnapshot(SettingsCategory category) {
    if (super.state != category) {
      super.state = category;
    }
  }
}

/// Currently selected [SettingsCategory] in the two-pane Settings shell.
///
/// Callers that deep-link into Settings (e.g. "Manage models") set this before
/// navigating so the shell opens on the right page. Every change is persisted
/// to Rust configuration via `[ext] ui.settings.last_category`; an unknown
/// persisted value is reported through the settings load state.
final settingsCategoryProvider =
    StateNotifierProvider<SettingsCategoryNotifier, SettingsCategory>((ref) {
  final ConfigProjectionNotifier settings = ref.read(
    settingsProvider.notifier,
  );

  SettingsCategory? readCategory(String? wire) {
    try {
      return _categoryFromWire(wire);
    } on ConfigSnapshotInvalid catch (error, stackTrace) {
      debugPrint(
        '[SettingsCategoryProvider] readCategory($wire) failed: $error\n$stackTrace',
      );
      settings.loadState.markApplyFailed(error);
      return null;
    }
  }

  final SettingsCategory? initial = readCategory(
    ref.read(settingsProvider).overviewDto?.settingsLastCategory,
  );
  final SettingsCategoryNotifier notifier = SettingsCategoryNotifier(
    onPersist: settings.setSettingsLastCategory,
    initial: initial ?? SettingsCategory.appearance,
  );
  ref.listen<String?>(
    settingsProvider.select((s) => s.overviewDto?.settingsLastCategory),
    (previous, next) {
      final SettingsCategory? category = readCategory(next);
      if (category != null) {
        notifier.syncFromSnapshot(category);
      }
    },
  );
  return notifier;
});
