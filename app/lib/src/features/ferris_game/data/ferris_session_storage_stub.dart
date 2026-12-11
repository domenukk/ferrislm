import 'dart:async';
import 'dart:convert';

import 'package:flutter/widgets.dart';

import '../../settings/data/browser_config_storage.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import 'ferris_session_storage_lifecycle_stub.dart'
    if (dart.library.js_interop) 'ferris_session_storage_lifecycle_web.dart';

/// Browser storage implementation storing Ferris Sanctuary autosaves and named save
/// slots via [BrowserConfigStorage].
final class FerrisSessionStoragePlatform {
  final String? customSessionDirectoryPath;
  final String? legacySessionDirectoryPathOverride;
  static const BrowserConfigStorage _browserStorage = BrowserConfigStorage();
  static const Duration _autosaveDebounceDuration = Duration(milliseconds: 250);
  static Timer? _autosaveTimer;
  static Map<String, Object?>? _pendingAutosaveJson;

  const FerrisSessionStoragePlatform({
    this.customSessionDirectoryPath,
    this.legacySessionDirectoryPathOverride,
  });

  static void clearInMemoryCacheForTesting() {
    _autosaveTimer?.cancel();
    _autosaveTimer = null;
    _pendingAutosaveJson = null;
  }

  /// Whether a debounced autosave timer is currently active (for Gate R tests).
  @visibleForTesting
  static bool get hasActiveDebounceTimerForTesting =>
      _autosaveTimer?.isActive ?? false;

  /// Triggers the same flush path invoked by `window.pagehide` on web builds.
  @visibleForTesting
  void handlePageHideForTesting() => _flushPendingAutosaveNow();

  /// Browser storage hydrates synchronously; no pending disk hydration.
  bool hasPendingDiskHydration() => false;

  /// Flushes buffered autosave state and cancels any pending debounce timer.
  void dispose() {
    _flushPendingAutosaveNow();
  }

  /// Completes immediately on in-memory/browser storage backends.
  Future<void> flushPendingWrites() => flush();

  String resolveSessionDirectoryPath() {
    final custom = customSessionDirectoryPath?.trim();
    if (custom != null && custom.isNotEmpty) {
      return '$custom/${FerrisGameConstants.sessionSubdirectoryName}';
    }
    return 'opfs://sessions/${FerrisGameConstants.sessionSubdirectoryName}';
  }

  static Map<String, Object?> _salvagePartialJsonObject(String raw) {
    final Map<String, Object?> salvaged = <String, Object?>{};
    final RegExp pairPattern = RegExp(
      r'"([A-Za-z0-9_]+)"\s*:\s*("(?:\\.|[^"\\])*"|true|false|null|-?\d+(?:\.\d+)?|\[[^\]]*\]|\{[^}]*\})',
    );
    for (final RegExpMatch match in pairPattern.allMatches(raw)) {
      final String key = match.group(1)!;
      final String rawVal = match.group(2)!;
      try {
        salvaged[key] = jsonDecode(rawVal);
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[FerrisSessionStorageWeb] Skipping unsalvageable field "$key": $err\n$stackTrace',
        );
      }
    }
    return salvaged;
  }

  static bool get _isTestBinding {
    try {
      return WidgetsBinding.instance.runtimeType.toString().contains('Test');
    } on Object catch (err) {
      debugPrint('[FerrisSessionStorageWeb] binding check fallback: $err');
      return true;
    }
  }

  static void _flushPendingAutosaveNow() {
    _autosaveTimer?.cancel();
    _autosaveTimer = null;
    final Map<String, Object?>? pending = _pendingAutosaveJson;
    if (pending == null) return;
    _pendingAutosaveJson = null;
    try {
      _browserStorage.write(
        FerrisGameConstants.webAutosaveStorageKey,
        jsonEncode(pending),
      );
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[FerrisSessionStorageWeb] flush autosave failed: $err\n$stackTrace',
      );
    }
  }

  void writeAutosave(
    Map<String, Object?> stateJson, {
    @visibleForTesting bool forceDebounceForTest = false,
  }) {
    registerFerrisAutosavePageHideHook(_flushPendingAutosaveNow);
    if (_isTestBinding && !forceDebounceForTest) {
      _pendingAutosaveJson = stateJson;
      _flushPendingAutosaveNow();
      return;
    }
    _pendingAutosaveJson = stateJson;
    _autosaveTimer?.cancel();
    _autosaveTimer = Timer(_autosaveDebounceDuration, _flushPendingAutosaveNow);
  }

  Map<String, Object?>? readAutosave() {
    _flushPendingAutosaveNow();
    final raw = _browserStorage.read(FerrisGameConstants.webAutosaveStorageKey);
    if (raw == null || raw.isEmpty) return null;
    try {
      final decoded = jsonDecode(raw);
      if (decoded is Map) {
        return decoded.cast<String, Object?>();
      }
      debugPrint(
        '[FerrisSessionStorageWeb] readAutosave expected Map, got ${decoded.runtimeType}',
      );
      _browserStorage.quarantine(
        FerrisGameConstants.webAutosaveStorageKey,
        raw,
      );
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[FerrisSessionStorageWeb] readAutosave failed: $err\n$stackTrace',
      );
      _browserStorage.quarantine(
        FerrisGameConstants.webAutosaveStorageKey,
        raw,
      );
      final Map<String, Object?> salvaged = _salvagePartialJsonObject(raw);
      if (salvaged.isNotEmpty) {
        return salvaged;
      }
      return null;
    }
    return null;
  }

  FerrisSaveSlotSummary saveNamedSlot({
    required String slotId,
    required String displayName,
    required FerrisGameState gameState,
  }) {
    final sanitizedId = slotId.replaceAll(RegExp(r'[^a-zA-Z0-9_-]'), '_');
    final dirPath = resolveSessionDirectoryPath();
    final fileName =
        '${FerrisGameConstants.saveSlotFilePrefix}$sanitizedId${FerrisGameConstants.saveSlotFileExtension}';
    final fullFilePath = '$dirPath/$fileName';

    final summary = FerrisSaveSlotSummary(
      slotId: sanitizedId,
      displayName: displayName.trim().isEmpty
          ? FerrisGameConstants.defaultQuickSaveName
          : displayName.trim(),
      savedAtIso: DateTime.now().toUtc().toIso8601String(),
      level: gameState.level,
      xp: gameState.xp,
      computeTokens: gameState.computeTokens,
      goldenSparks: gameState.goldenSparks,
      happiness: gameState.happiness,
      energy: gameState.energy,
      resonance: gameState.resonance,
      cosmetics: gameState.equippedCosmetics,
      filePath: fullFilePath,
      stateSnapshot: gameState.toPersistentJson(),
    );

    final existing = listSavedSlots()
        .where((s) => s.slotId != sanitizedId)
        .toList(growable: true)
      ..insert(0, summary);
    _browserStorage.write(
      FerrisGameConstants.webSaveSlotsStorageKey,
      jsonEncode(existing.map((e) => e.toJson()).toList(growable: false)),
    );
    return summary;
  }

  List<FerrisSaveSlotSummary> listSavedSlots() {
    final raw =
        _browserStorage.read(FerrisGameConstants.webSaveSlotsStorageKey);
    if (raw == null || raw.isEmpty) return const <FerrisSaveSlotSummary>[];
    final list = <FerrisSaveSlotSummary>[];
    bool quarantined = false;
    void quarantineOnce() {
      if (!quarantined) {
        _browserStorage.quarantine(
          FerrisGameConstants.webSaveSlotsStorageKey,
          raw,
        );
        quarantined = true;
      }
    }

    try {
      final decoded = jsonDecode(raw);
      if (decoded is List) {
        for (int i = 0; i < decoded.length; i++) {
          final Object? item = decoded[i];
          try {
            if (item is Map) {
              list.add(
                FerrisSaveSlotSummary.fromJson(item.cast<String, Object?>()),
              );
            } else {
              debugPrint(
                '[FerrisSessionStorageWeb] Skipping non-map save slot at index $i: $item',
              );
              quarantineOnce();
            }
          } on Object catch (slotErr, slotSt) {
            debugPrint(
              '[FerrisSessionStorageWeb] Skipping corrupted save slot at index $i: $slotErr\n$slotSt',
            );
            quarantineOnce();
          }
        }
        list.sort((a, b) => b.savedAtIso.compareTo(a.savedAtIso));
        return list;
      }
      debugPrint(
        '[FerrisSessionStorageWeb] Expected JSON List for save slots, got ${decoded.runtimeType}',
      );
      quarantineOnce();
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[FerrisSessionStorageWeb] listSavedSlots decode failed: $err\n$stackTrace',
      );
      quarantineOnce();
      final RegExp objectPattern = RegExp(r'\{[^{}]+\}');
      for (final RegExpMatch match in objectPattern.allMatches(raw)) {
        try {
          final Object? item = jsonDecode(match.group(0)!);
          if (item is Map) {
            list.add(
              FerrisSaveSlotSummary.fromJson(item.cast<String, Object?>()),
            );
          }
        } on Object catch (salvageErr, salvageSt) {
          debugPrint(
            '[FerrisSessionStorageWeb] Slot fragment salvage failed: $salvageErr\n$salvageSt',
          );
        }
      }
      list.sort((a, b) => b.savedAtIso.compareTo(a.savedAtIso));
      return list;
    }
    return const <FerrisSaveSlotSummary>[];
  }

  void deleteSlot(String slotId) {
    final sanitizedId = slotId.replaceAll(RegExp(r'[^a-zA-Z0-9_-]'), '_');
    final filtered = listSavedSlots()
        .where((s) => s.slotId != sanitizedId)
        .map((s) => s.toJson())
        .toList(growable: false);
    _browserStorage.write(
      FerrisGameConstants.webSaveSlotsStorageKey,
      jsonEncode(filtered),
    );
  }

  Future<void> flush() async {
    _flushPendingAutosaveNow();
  }

  Future<Map<String, Object?>?> readAutosaveAsync() async => readAutosave();

  Future<List<FerrisSaveSlotSummary>> listSavedSlotsAsync() async =>
      listSavedSlots();
}
