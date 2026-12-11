import 'package:flutter/foundation.dart' show visibleForTesting;

import '../models/ferris_game_models.dart';
import 'ferris_session_storage_stub.dart'
    if (dart.library.io) 'ferris_session_storage_io.dart';

/// Platform-adaptive session directory storage for Ferris Companion Sanctuary
/// and MoE Reef Foundry game sessions.
final class FerrisSessionStorage {
  final FerrisSessionStoragePlatform _platform;

  FerrisSessionStorage({
    String? customSessionDirectoryPath,
    @visibleForTesting String? legacySessionDirectoryPathOverride,
  }) : _platform = FerrisSessionStoragePlatform(
          customSessionDirectoryPath: customSessionDirectoryPath,
          legacySessionDirectoryPathOverride:
              legacySessionDirectoryPathOverride,
        );

  /// Clears in-memory write-through caches so tests can verify cold-disk hydration (`L181.D`).
  @visibleForTesting
  static void clearInMemoryCacheForTesting() =>
      FerrisSessionStoragePlatform.clearInMemoryCacheForTesting();

  /// Whether cold-boot async disk hydration may still have unread persisted
  /// session data (autosave, save slots, or legacy directory entries) on disk.
  bool hasPendingDiskHydration() => _platform.hasPendingDiskHydration();

  /// Cancels any pending debounced autosave timers and flushes buffered state.
  void dispose() => _platform.dispose();

  /// Returns the resolved session directory path where game saves are stored.
  String resolveSessionDirectoryPath() =>
      _platform.resolveSessionDirectoryPath();

  /// Writes the current game state as an autosave JSON file in the session directory.
  void writeAutosave(FerrisGameState state) =>
      _platform.writeAutosave(state.toPersistentJson());

  /// Awaits completion of all queued asynchronous autosave and slot I/O operations (`L181.D`).
  Future<void> flush() => _platform.flush();

  /// Reads the autosave JSON payload from the coherent session cache, if present.
  Map<String, Object?>? readAutosave() => _platform.readAutosave();

  /// Asynchronously reads the autosave JSON payload from disk/browser storage (`L181.D`).
  Future<Map<String, Object?>?> readAutosaveAsync() =>
      _platform.readAutosaveAsync();

  /// Writes a named save slot file (`ferris_save_<slotId>.json`) into the session directory.
  FerrisSaveSlotSummary saveNamedSlot({
    required String slotId,
    required String displayName,
    required FerrisGameState gameState,
  }) =>
      _platform.saveNamedSlot(
        slotId: slotId,
        displayName: displayName,
        gameState: gameState,
      );

  /// Lists all saved game slots from the coherent session cache, ordered newest-first.
  List<FerrisSaveSlotSummary> listSavedSlots() => _platform.listSavedSlots();

  /// Asynchronously lists all saved game slots from disk/browser storage (`L181.D`).
  Future<List<FerrisSaveSlotSummary>> listSavedSlotsAsync() =>
      _platform.listSavedSlotsAsync();

  /// Deletes a named save slot from the session directory.
  void deleteSlot(String slotId) => _platform.deleteSlot(slotId);

  /// Waits for all in-flight asynchronous disk writes to settle.
  Future<void> flushPendingWrites() => _platform.flushPendingWrites();
}
