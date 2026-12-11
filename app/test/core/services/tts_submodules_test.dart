import 'package:ferrislm_app/src/core/services/tts_models.dart';
import 'package:ferrislm_app/src/core/services/tts_speech_sanitizer.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('TtsPlaybackSpeed', () {
    test('values and display labels match expected scale', () {
      expect(TtsPlaybackSpeed.speed0_75.value, 0.75);
      expect(TtsPlaybackSpeed.speed0_75.label, '0.75x');

      expect(TtsPlaybackSpeed.speed1_0.value, 1.0);
      expect(TtsPlaybackSpeed.speed1_0.label, '1.0x');

      expect(TtsPlaybackSpeed.speed1_25.value, 1.25);
      expect(TtsPlaybackSpeed.speed1_25.label, '1.25x');

      expect(TtsPlaybackSpeed.speed1_5.value, 1.5);
      expect(TtsPlaybackSpeed.speed1_5.label, '1.5x');

      expect(TtsPlaybackSpeed.speed2_0.value, 2.0);
      expect(TtsPlaybackSpeed.speed2_0.label, '2.0x');
    });
  });

  group('TtsResponseMode', () {
    test(
        'wire name parsing and TOML conversions match expected canonical names',
        () {
      expect(
        TtsResponseMode.fromWireName('always_enabled'),
        TtsResponseMode.alwaysEnabled,
      );
      expect(
        TtsResponseMode.fromWireName('always_disabled'),
        TtsResponseMode.alwaysDisabled,
      );
      expect(
        TtsResponseMode.fromWireName('when_input_was_stt'),
        TtsResponseMode.whenInputWasStt,
      );
      expect(
        TtsResponseMode.fromWireName(null),
        TtsResponseMode.whenInputWasStt,
      );
      expect(
        TtsResponseMode.fromWireName('unknown_mode'),
        TtsResponseMode.whenInputWasStt,
      );

      expect(
        TtsResponseMode.fromTomlString('always'),
        TtsResponseMode.alwaysEnabled,
      );
      expect(
        TtsResponseMode.fromTomlString('never'),
        TtsResponseMode.alwaysDisabled,
      );
      expect(
        TtsResponseMode.fromTomlString('disabled'),
        TtsResponseMode.alwaysDisabled,
      );
      expect(
        TtsResponseMode.fromTomlString('when_input_was_stt'),
        TtsResponseMode.whenInputWasStt,
      );
    });

    test('cyclic transition next advances properly', () {
      expect(
          TtsResponseMode.whenInputWasStt.next, TtsResponseMode.alwaysEnabled);
      expect(
          TtsResponseMode.alwaysEnabled.next, TtsResponseMode.alwaysDisabled);
      expect(
          TtsResponseMode.alwaysDisabled.next, TtsResponseMode.whenInputWasStt);
    });

    test('shouldAutoSpeak truth table adheres to voice and typing policy', () {
      expect(
        TtsResponseMode.whenInputWasStt.shouldAutoSpeak(inputWasStt: true),
        isTrue,
      );
      expect(
        TtsResponseMode.whenInputWasStt.shouldAutoSpeak(inputWasStt: false),
        isFalse,
      );

      expect(
        TtsResponseMode.alwaysEnabled.shouldAutoSpeak(inputWasStt: true),
        isTrue,
      );
      expect(
        TtsResponseMode.alwaysEnabled.shouldAutoSpeak(inputWasStt: false),
        isTrue,
      );

      expect(
        TtsResponseMode.alwaysDisabled.shouldAutoSpeak(inputWasStt: true),
        isFalse,
      );
      expect(
        TtsResponseMode.alwaysDisabled.shouldAutoSpeak(inputWasStt: false),
        isFalse,
      );
    });

    test('displayName and description are descriptive and non-empty', () {
      for (final mode in TtsResponseMode.values) {
        expect(mode.displayName.isNotEmpty, isTrue);
        expect(mode.description.isNotEmpty, isTrue);
        expect(mode.wireName, mode.tomlValue);
      }
    });
  });

  group('TtsState', () {
    test('default state has sensible idle values', () {
      const state = TtsState();
      expect(state.responseMode, TtsResponseMode.whenInputWasStt);
      expect(state.isSpeaking, isFalse);
      expect(state.isPaused, isFalse);
      expect(state.speed, TtsPlaybackSpeed.speed1_0);
      expect(state.activeMessageId, isNull);
      expect(state.activeSentenceIndex, -1);
      expect(state.activeSentences, isEmpty);
      expect(state.lastSpokenText, isNull);
      expect(state.spokenHistory, isEmpty);
      expect(state.autoSpeakVoiceResponses, isTrue);
      expect(state.hasActiveSession, isFalse);
      expect(state.currentSentenceText, isNull);
    });

    test(
        'currentSentenceText returns active sentence or lastSpokenText fallback',
        () {
      const stateWithSentences = TtsState(
        activeSentences: ['First sentence.', 'Second sentence.'],
        activeSentenceIndex: 1,
        lastSpokenText: 'Fallback text',
      );
      expect(stateWithSentences.currentSentenceText, 'Second sentence.');

      const stateWithoutSentences = TtsState(
        activeSentences: [],
        activeSentenceIndex: -1,
        lastSpokenText: 'Fallback text',
      );
      expect(stateWithoutSentences.currentSentenceText, 'Fallback text');
    });

    test(
        'copyWith updates state fields and clears active message when requested',
        () {
      const state = TtsState();
      final updated = state.copyWith(
        isSpeaking: true,
        activeMessageId: 'msg_42',
        activeSentenceIndex: 0,
        activeSentences: ['Hello world.'],
        speed: TtsPlaybackSpeed.speed1_5,
      );

      expect(updated.isSpeaking, isTrue);
      expect(updated.activeMessageId, 'msg_42');
      expect(updated.speed, TtsPlaybackSpeed.speed1_5);
      expect(updated.hasActiveSession, isTrue);

      final cleared = updated.copyWith(clearActiveMessage: true);
      expect(cleared.activeMessageId, isNull);
      expect(cleared.activeSentenceIndex, -1);
      expect(cleared.activeSentences, isEmpty);
      expect(cleared.isPaused, isFalse);
    });
  });

  group('TtsSpeechSanitizer', () {
    test(
        'cleanTextForSpeech strips think blocks, system blocks, and code blocks',
        () {
      const raw = '''
<think>Internal deliberation that should not be spoken</think>
<SYSTEM>Instruction prompt</SYSTEM>
<flm-artifact id="test">Artifact payload</flm-artifact>
Hello from **Ferris**!
```bash
echo "do not read code verbatim"
```
Enjoy your day.
''';
      final cleaned = TtsSpeechSanitizer.cleanTextForSpeech(raw);
      expect(cleaned.contains('Internal deliberation'), isFalse);
      expect(cleaned.contains('Instruction prompt'), isFalse);
      expect(cleaned.contains('Artifact payload'), isFalse);
      expect(cleaned.contains('**Ferris**'), isFalse);
      expect(cleaned.contains('Ferris'), isTrue);
      expect(cleaned.contains('code block'), isTrue);
      expect(cleaned.contains('echo "do not read'), isFalse);
      expect(cleaned.contains('Enjoy your day.'), isTrue);
    });

    test('splitSpeechSentences breaks on sentence boundaries accurately', () {
      const raw =
          'First thought. Second sentence! Third question? Fourth final piece.';
      final sentences = TtsSpeechSanitizer.splitSpeechSentences(raw);

      expect(sentences.length, 4);
      expect(sentences[0], 'First thought.');
      expect(sentences[1], 'Second sentence!');
      expect(sentences[2], 'Third question?');
      expect(sentences[3], 'Fourth final piece.');
    });

    test(
        'ffiSpeechCleanerOverride overrides sanitizer behavior when registered',
        () {
      TtsSpeechSanitizer.ffiSpeechCleanerOverride = (raw) => 'Sanitized: $raw';

      expect(
        TtsSpeechSanitizer.cleanTextForSpeech('Test message'),
        'Sanitized: Test message',
      );

      TtsSpeechSanitizer.ffiSpeechCleanerOverride = null;
    });
  });
}
