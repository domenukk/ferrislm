import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage_io.dart';
import 'package:ferrislm_app/src/features/layout/providers/keybindings_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/browser_config_storage.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';

void main() {
  group('Dart Corruption Quarantine & Granular Salvage', () {
    test(
        'BrowserSettingsConfigGateway quarantines corrupted JSON and salvages valid fields',
        () async {
      const storage = BrowserConfigStorage();
      storage.write(
        'flm_browser_config_v1',
        '{"remoteEndpoint": "http://127.0.0.1:9001", "maxContextLength": 16384, "temperature": 0.42, CORRUPTED_TAIL',
      );

      final gateway = BrowserSettingsConfigGateway(storage: storage);
      final recovered = await gateway.snapshot();

      expect(recovered.remoteEndpoint, equals('http://127.0.0.1:9001'));
      expect(recovered.maxContextLength, equals(16384));
      expect(recovered.temperature, closeTo(0.42, 1e-6));
      expect(
        storage.read('flm_browser_config_v1.corrupt'),
        contains('CORRUPTED_TAIL'),
      );
    });

    test(
        'KeybindingsState.fromSnapshotJson salvages valid keybinding entries from broken JSON',
        () {
      const brokenJson =
          '{"vim_mode": true, "entries": [{"context": "global", "action": "app_command_palette", "chords": ["ctrl+shift+p"]}, {BROKEN_ITEM}';

      final state = KeybindingsState.fromSnapshotJson(
        brokenJson,
        isMacOs: false,
      );

      final globalEntries = state.entriesForContext(KeyContextKind.global);
      final paletteEntry = globalEntries
          .where((e) => e.action == KeyActionKind.appCommandPalette)
          .toList();
      expect(paletteEntry, isNotEmpty);
      expect(paletteEntry.first.chords, contains('ctrl+shift+p'));
    });

    test(
        'FerrisSessionStoragePlatform quarantines broken save slot to .corrupt and salvages summary',
        () async {
      final tempDir =
          await Directory.systemTemp.createTemp('ferris_session_salvage_');
      try {
        final sessionSubdir = Directory(
          '${tempDir.path}/${FerrisGameConstants.sessionSubdirectoryName}',
        )..createSync(recursive: true);
        final slotFile = File(
          '${sessionSubdir.path}/${FerrisGameConstants.saveSlotFilePrefix}slot1${FerrisGameConstants.saveSlotFileExtension}',
        );
        await slotFile.writeAsString(
          '{"slotId": "slot1", "displayName": "Salvaged Sanctuary", "savedAtIso": "2026-09-23T12:00:00Z", "level": 5, "xp": 420, TRUNCATED!',
        );

        final storage = FerrisSessionStoragePlatform(
          customSessionDirectoryPath: tempDir.path,
        );
        final slots = await storage.listSavedSlotsAsync();

        expect(slots, isNotEmpty);
        expect(slots.first.slotId, equals('slot1'));
        expect(slots.first.displayName, equals('Salvaged Sanctuary'));
        expect(slots.first.level, equals(5));
        expect(slots.first.xp, equals(420));
        await storage.flushPendingWrites();
        expect(File('${slotFile.path}.corrupt').existsSync(), isTrue);
      } finally {
        await tempDir.delete(recursive: true);
      }
    });
  });
}
