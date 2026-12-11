import 'dart:convert';
import 'dart:io';

import 'package:ferrislm_app/src/features/layout/providers/keybindings_provider.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test(
      'replays golden_claude_code_chord_override_trace.json identically to Rust InteractionEngine (Track L84.J.5)',
      () {
    final traceFile = File(
      '../tests/fixtures/interaction_traces/golden_claude_code_chord_override_trace.json',
    );
    expect(traceFile.existsSync(), isTrue);

    final decoded =
        jsonDecode(traceFile.readAsStringSync()) as Map<String, dynamic>;
    final claudeConfig =
        decoded['claude_code_keybindings_json'] as Map<String, dynamic>;
    final blocks = claudeConfig['bindings'] as List<dynamic>;

    final container = ProviderContainer(
      overrides: <Override>[
        keybindingsProvider.overrideWith(_LinuxTraceNotifier.new),
      ],
    );
    addTearDown(container.dispose);

    final notifier = container.read(keybindingsProvider.notifier);

    // Apply Claude Code JSON overrides onto the Dart KeybindingsNotifier
    for (final rawBlock in blocks) {
      final block = rawBlock as Map<String, dynamic>;
      final bindings = block['bindings'] as Map<String, dynamic>;
      for (final entry in bindings.entries) {
        final chord = entry.key;
        final actionId = entry.value as String?;
        if (actionId == null) {
          // Null unbinds any action currently bound to `chord`
          for (final existing in container.read(keybindingsProvider).entries) {
            if (existing.chords.contains(chord)) {
              notifier.setActionOverride(existing.action, const <String>[
                'none',
              ]);
            }
          }
        } else {
          final kind = KeyActionKind.fromWire(actionId);
          if (kind != null) {
            notifier.setActionOverride(kind, <String>[chord]);
          }
        }
      }
    }

    final steps = decoded['steps'] as List<dynamic>;
    for (final rawStep in steps) {
      final step = rawStep as Map<String, dynamic>;
      final stroke = step['keystroke'] as String;
      final expectedActionWire = step['expected_action'] as String?;

      final resolved = notifier.resolveKeystrokeString(stroke);
      expect(
        resolved?.wireId,
        equals(expectedActionWire),
        reason: 'Mismatch on stroke $stroke in golden cross-surface trace',
      );
    }
  });
}

class _LinuxTraceNotifier extends KeybindingsNotifier {
  @override
  KeybindingsState build() {
    return KeybindingsState.defaults(isMacOs: false);
  }
}
