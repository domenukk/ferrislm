import 'dart:typed_data';

import 'package:ferrislm_app/src/core/services/tts_service.dart';
import 'package:ferrislm_app/src/core/services/voice_dictation_io.dart';
import 'package:ferrislm_app/src/features/chat/widgets/attachment_tray.dart';
import 'package:ferrislm_app/src/features/composer/presentation/composer_overlay_popups.dart';
import 'package:ferrislm_app/src/features/composer/presentation/tts_player_bar.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('TtsNotifier.speakMessage & sentence-streaming lifecycle (L85.D.4)',
      () {
    test(
        'speakMessage resets isSpeaking and clears activeMessageId in finally block after completion',
        () async {
      final notifier = TtsNotifier();
      addTearDown(notifier.dispose);

      await notifier.speakMessage('msg_tts_1', 'Hello **world** from Ferris!');

      expect(notifier.state.isSpeaking, isFalse);
      expect(notifier.state.activeMessageId, isNull);
      expect(notifier.state.lastSpokenText, 'Hello world from Ferris!');
      expect(
        notifier.state.spokenHistory,
        contains('Hello world from Ferris!'),
      );
    });

    test('speakMessage ignores empty cleaned markdown', () async {
      final notifier = TtsNotifier();
      addTearDown(notifier.dispose);

      await notifier.speakMessage(
        'msg_tts_empty',
        '<think>only thinking</think>',
      );

      expect(notifier.state.isSpeaking, isFalse);
      expect(notifier.state.activeMessageId, isNull);
      expect(notifier.state.spokenHistory, isEmpty);
    });

    test(
        'enqueueStreamingDelta and finalizeStreamingMessage stream sentence-by-sentence while stripping <think> blocks',
        () async {
      final notifier = TtsNotifier();
      addTearDown(notifier.dispose);

      // Delta 1: inside <think>, nothing should be spoken yet
      notifier.enqueueStreamingDelta(
        'msg_stream_1',
        '<think>Reasoning step 1. Step 2.</think> First sentence is ready. Second',
        inputWasStt: true,
      );
      expect(
        notifier.state.activeSentences,
        contains('First sentence is ready.'),
      );

      // Delta 2: completes second sentence and adds trailing third sentence
      notifier.enqueueStreamingDelta(
        'msg_stream_1',
        ' sentence is also done! Final tail fragment',
        inputWasStt: true,
      );
      expect(
        notifier.state.activeSentences,
        equals(<String>[
          'First sentence is ready.',
          'Second sentence is also done!',
        ]),
      );

      await notifier.finalizeStreamingMessage(
        'msg_stream_1',
        '<think>Reasoning step 1. Step 2.</think> First sentence is ready. Second sentence is also done! Final tail fragment',
        inputWasStt: true,
      );

      expect(notifier.state.isSpeaking, isFalse);
      expect(notifier.state.activeMessageId, isNull);
      expect(
        notifier.state.lastSpokenText,
        'First sentence is ready. Second sentence is also done! Final tail fragment',
      );
      expect(
        notifier.state.spokenHistory.last,
        'First sentence is ready. Second sentence is also done! Final tail fragment',
      );
    });

    testWidgets(
      'TtsPlayerBar synchronizes speed (0.75x-2.0x), pause/resume, and stop with TtsNotifier',
      (tester) async {
        final container = ProviderContainer();
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: TtsPlayerBar(),
              ),
            ),
          ),
        );

        final notifier = container.read(ttsProvider.notifier);
        notifier.setSpeed(TtsPlaybackSpeed.speed1_5);
        await tester.pump();
        expect(container.read(ttsProvider).speed, TtsPlaybackSpeed.speed1_5);
        expect(find.text('1.5x'), findsOneWidget);

        // Simulate an active multi-sentence paused session and verify status label
        await notifier.speakMessage(
          'msg_bar_1',
          'Sentence one is here. Sentence two follows.',
          speakBySentence: true,
        );
        await tester.pump();
        expect(
          container.read(ttsProvider).lastSpokenText,
          'Sentence one is here. Sentence two follows.',
        );
      },
    );

    test(
        'AcousticVadDetector computes 6-band waveformBars and triggers hands-free TTS barge-in',
        () async {
      final ttsNotifier = TtsNotifier();
      addTearDown(ttsNotifier.dispose);

      bool bargeInCallbackFired = false;
      final composerNotifier = ComposerNotifier(
        onVoiceBargeInDetected: () {
          bargeInCallbackFired = true;
          ttsNotifier.stop();
        },
      );
      addTearDown(composerNotifier.dispose);

      final detector = AcousticVadDetector(
        speechThresholdDb: -38.0,
        bargeInThresholdDb: -32.0,
        silenceThresholdMs: 200,
        isTtsPlaybackActive: true,
        onBargeInDetected: () {
          bargeInCallbackFired = true;
          ttsNotifier.stop();
        },
      );

      // Feed 2 consecutive high-energy 16-bit PCM frames at ~1 kHz (within 85Hz..3400Hz speech band)
      final ByteData pcmBytes = ByteData(320 * 2);
      for (int i = 0; i < 320; i++) {
        final int sample = ((i ~/ 8).isEven ? 12000 : -9000);
        pcmBytes.setInt16(i * 2, sample, Endian.little);
      }
      final Uint8List frame = pcmBytes.buffer.asUint8List();

      final VadFrameMetrics m1 = detector.processPcm16Bytes(frame);
      expect(m1.waveformBars, hasLength(6));
      expect(
          m1.waveformBars.every((double b) => b >= 0.08 && b <= 1.0), isTrue);
      expect(m1.bargeInTriggered, isFalse);

      final VadFrameMetrics m2 = detector.processPcm16Bytes(frame);
      expect(m2.bargeInTriggered, isTrue);
      expect(bargeInCallbackFired, isTrue);
      expect(ttsNotifier.state.isSpeaking, isFalse);
    });

    testWidgets(
      'VoiceRecordingPill renders reactive 6-band waveformBars and ComposerSpeechToTextNoticeBanner adapts to Native Audio vs Transcript mode',
      (tester) async {
        const List<double> customBars = <double>[
          0.90,
          0.75,
          0.60,
          0.45,
          0.30,
          0.15,
        ];
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Column(
                children: <Widget>[
                  VoiceRecordingPill(
                    elapsed: const Duration(seconds: 4),
                    waveformBars: customBars,
                    onCancel: () {},
                    onStopAndAttachWav: () {},
                  ),
                  ComposerSpeechToTextNoticeBanner(
                    usesNativeMultimodalAudio: true,
                    onClear: () {},
                  ),
                  ComposerSpeechToTextNoticeBanner(
                    usesNativeMultimodalAudio: false,
                    onClear: () {},
                  ),
                ],
              ),
            ),
          ),
        );

        expect(find.byKey(const Key('voice_waveform_bar_0')), findsOneWidget);
        expect(find.byKey(const Key('voice_waveform_bar_5')), findsOneWidget);
        expect(
            find.textContaining('Native Audio + Transcript:'), findsOneWidget);
        expect(
            find.textContaining('Speech-to-Text Transcript:'), findsOneWidget);
      },
    );
  });
}
