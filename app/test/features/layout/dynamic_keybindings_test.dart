import 'dart:convert';

import 'package:ferrislm_app/src/features/layout/presentation/shortcuts_help_dialog.dart';
import 'package:ferrislm_app/src/features/layout/providers/keybindings_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Dynamic Keybindings Provider & ShortcutsHelpDialog (Track L84.J.4)',
      () {
    test(
        'resolves platform-aware PrimaryMod, 2-step chords, overrides, and none unbindings',
        () {
      final container = ProviderContainer(
        overrides: <Override>[
          keybindingsProvider.overrideWith(_LinuxTestKeybindingsNotifier.new),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(keybindingsProvider.notifier);

      // Default PrimaryMod+K on Linux resolves to ctrl+k -> appCommandPalette
      expect(
        notifier.resolveKeystrokeString('ctrl+k'),
        equals(KeyActionKind.appCommandPalette),
      );

      // Default 2-step chord Ctrl+X Ctrl+E resolves to chatExternalEditor
      expect(notifier.resolveKeystrokeString('ctrl+x'), isNull);
      expect(
        notifier.resolveKeystrokeString('ctrl+e'),
        equals(KeyActionKind.chatExternalEditor),
      );

      // Override appCommandPalette to ctrl+shift+p
      notifier.setActionOverride(
        KeyActionKind.appCommandPalette,
        const <String>['ctrl+shift+p'],
      );
      expect(notifier.resolveKeystrokeString('ctrl+k'), isNull);
      expect(
        notifier.resolveKeystrokeString('ctrl+shift+p'),
        equals(KeyActionKind.appCommandPalette),
      );

      // Unbind appCommandPalette via "none"
      notifier.setActionOverride(
        KeyActionKind.appCommandPalette,
        const <String>['none'],
      );
      expect(notifier.resolveKeystrokeString('ctrl+shift+p'), isNull);
    });

    testWidgets(
      'ShortcutsHelpDialog renders dynamic overrides and hides unbound actions',
      (WidgetTester tester) async {
        final container = ProviderContainer(
          overrides: <Override>[
            keybindingsProvider.overrideWith(_LinuxTestKeybindingsNotifier.new),
          ],
        );
        addTearDown(container.dispose);

        container.read(keybindingsProvider.notifier).setActionOverride(
          KeyActionKind.appCommandPalette,
          const <String>['ctrl+shift+p'],
        );
        container.read(keybindingsProvider.notifier).setActionOverride(
          KeyActionKind.chatStashPush,
          const <String>['none'],
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: ShortcutsHelpDialog()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Custom override "Ctrl + Shift + P" is rendered dynamically
        expect(find.text('Ctrl + Shift + P'), findsOneWidget);
        expect(find.text('Open Command Palette'), findsOneWidget);

        // Unbound action "Stash current prompt draft" is omitted from the dialog
        expect(find.text('Stash current prompt draft'), findsNothing);
      },
    );

    test('loads Rust KeybindingsSnapshot JSON losslessly', () {
      final snapshotJson = jsonEncode(<String, Object>{
        'platform': 'linux_or_windows_gui',
        'vim_mode': true,
        'entries': <Map<String, Object>>[
          <String, Object>{
            'context': 'global',
            'action': 'app_command_palette',
            'label': 'Open Command Palette',
            'chords': <String>['ctrl+p'],
          },
          <String, Object>{
            'context': 'chat',
            'action': 'chat_external_editor',
            'label': 'Edit prompt in external editor / Markdown modal',
            'chords': <String>['ctrl+x ctrl+e'],
          },
        ],
      });

      final state = KeybindingsState.fromSnapshotJson(
        snapshotJson,
        isMacOs: false,
      );
      expect(state.vimMode, isTrue);
      expect(state.entries.length, equals(2));
      expect(
        state.entries.first.formattedPrimaryChord(isMacOs: false),
        equals('Ctrl + P'),
      );
      expect(
        state.entries.last.formattedPrimaryChord(isMacOs: false),
        equals('Ctrl + X then Ctrl + E'),
      );
    });
  });
}

class _LinuxTestKeybindingsNotifier extends KeybindingsNotifier {
  @override
  KeybindingsState build() {
    return KeybindingsState.defaults(isMacOs: false);
  }
}
