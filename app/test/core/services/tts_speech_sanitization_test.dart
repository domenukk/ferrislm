import 'package:ferrislm_app/src/core/services/tts_service.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  tearDown(() {
    TtsNotifier.ffiSpeechCleanerOverride = null;
  });

  group('Unified TTS speech sanitization (L150.E.3)', () {
    test(
      'cleanTextForSpeech strips <think>, unclosed <think>, <SYSTEM>, <flm-artifact>, unclosed <flm-artifact>, fenced code blocks, and markdown symbols',
      () {
        const String raw = '<think>\nInternal chain of thought.\n</think>\n'
            '<SYSTEM>Hidden system instruction.</SYSTEM>\n'
            '# Heading *bold* _italic_ `inline` ~strike~ > quote\n'
            '<flm-artifact id="art_1" title="Widget">const x = 42;</flm-artifact>\n'
            'Here is ```dart\nvoid main() {}\n``` in action.';

        final String cleaned = TtsNotifier.cleanTextForSpeech(raw);
        expect(
          cleaned,
          'Heading bold italic inline strike quote Here is code block in action.',
        );

        const String unclosedThink =
            'Spoken prefix. <think>unclosed reasoning that must never be spoken';
        expect(
          TtsNotifier.cleanTextForSpeech(unclosedThink),
          'Spoken prefix.',
        );

        const String unclosedArtifact =
            'Intro text. <flm-artifact id="a2" type="code">unclosed artifact body';
        expect(
          TtsNotifier.cleanTextForSpeech(unclosedArtifact),
          'Intro text.',
        );

        const String unclosedCodeFence =
            'Before code ```python\nprint("unclosed")';
        expect(
          TtsNotifier.cleanTextForSpeech(unclosedCodeFence),
          'Before code code block',
        );
      },
    );

    test(
      'splitSpeechSentences segments sanitized text and excludes <think>, <SYSTEM>, and <flm-artifact>',
      () {
        const String raw = '<think>Step 1. Step 2!</think>'
            '<SYSTEM>System rule.</SYSTEM>'
            'First sentence is spoken! '
            '<flm-artifact id="a1">Ignore this sentence.</flm-artifact>'
            'Second sentence has ```fn test() {}``` inside. '
            'Third question?';

        final List<String> sentences = TtsNotifier.splitSpeechSentences(raw);
        expect(
          sentences,
          equals(<String>[
            'First sentence is spoken!',
            'Second sentence has code block inside.',
            'Third question?',
          ]),
        );
      },
    );

    test(
      'TtsNotifier.speak sanitizes <think>, <SYSTEM>, <flm-artifact>, and markdown before speaking',
      () async {
        final TtsNotifier notifier = TtsNotifier();
        addTearDown(notifier.dispose);

        await notifier.speak(
          '<think>Hidden thought</think><SYSTEM>Sys</SYSTEM>'
          'Hello **Ferris**! <flm-artifact id="x">secret</flm-artifact>'
          'Check ```cargo test``` now.',
        );

        expect(notifier.state.isSpeaking, isFalse);
        expect(
          notifier.state.lastSpokenText,
          'Hello Ferris! Check code block now.',
        );
        expect(
          notifier.state.spokenHistory,
          contains('Hello Ferris! Check code block now.'),
        );
      },
    );

    test(
      'ffiSpeechCleanerOverride delegation is invoked by cleanTextForSpeech, splitSpeechSentences, and speak()',
      () async {
        final List<String> capturedInputs = <String>[];
        TtsNotifier.ffiSpeechCleanerOverride = (String raw) {
          capturedInputs.add(raw);
          return 'FFI sanitized sentence one. FFI sanitized sentence two!';
        };

        final String directCleaned = TtsNotifier.cleanTextForSpeech(
          '<think>raw</think>input_1',
        );
        expect(
          directCleaned,
          'FFI sanitized sentence one. FFI sanitized sentence two!',
        );

        final List<String> sentences = TtsNotifier.splitSpeechSentences(
          '<flm-artifact id="1">raw</flm-artifact>input_2',
        );
        expect(
          sentences,
          equals(<String>[
            'FFI sanitized sentence one.',
            'FFI sanitized sentence two!',
          ]),
        );

        final TtsNotifier notifier = TtsNotifier();
        addTearDown(notifier.dispose);
        await notifier.speak('<SYSTEM>sys</SYSTEM>input_3');

        expect(
          notifier.state.lastSpokenText,
          'FFI sanitized sentence one. FFI sanitized sentence two!',
        );
        expect(
          capturedInputs,
          containsAll(<String>[
            '<think>raw</think>input_1',
            '<flm-artifact id="1">raw</flm-artifact>input_2',
            '<SYSTEM>sys</SYSTEM>input_3',
          ]),
        );
      },
    );
  });
}
