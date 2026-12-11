import 'dart:async';

import 'package:ferrislm_app/src/core/constants/composer_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/runtime_permission_service.dart';
import 'package:ferrislm_app/src/core/services/tts_service.dart';
import 'package:ferrislm_app/src/core/services/voice_dictation_service.dart';
import 'package:ferrislm_app/src/core/services/voice_transcript_accumulator.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/models/line_review_comment.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';

class _GrantedMicPermissions implements RuntimePermissionService {
  const _GrantedMicPermissions();

  @override
  Future<RuntimePermissionOutcome> checkPermission(
    RuntimePermissionKind kind,
  ) async =>
      RuntimePermissionOutcome(
        kind: kind,
        status: RuntimePermissionGrantStatus.granted,
        surface: RuntimePermissionSurface.desktopNative,
      );

  @override
  Future<RuntimePermissionOutcome> ensurePermission(
    RuntimePermissionKind kind,
  ) =>
      checkPermission(kind);
}

Uint8List _minimalWav16k() => Uint8List.fromList(<int>[
      0x52, 0x49, 0x46, 0x46, 0x28, 0x00, 0x00, 0x00, // RIFF
      0x57, 0x41, 0x56, 0x45, 0x66, 0x6d, 0x74, 0x20, // WAVEfmt
      0x10, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, // PCM mono
      0x80, 0x3e, 0x00, 0x00, 0x00, 0x7d, 0x00, 0x00, // 16kHz
      0x02, 0x00, 0x10, 0x00, 0x64, 0x61, 0x74, 0x61, // data
      0x04, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0xf0,
    ]);

Future<void> _sendPlatformVoiceCallback(
  WidgetTester tester,
  String method,
  Object? arguments,
) async {
  final ByteData encoded = const StandardMethodCodec().encodeMethodCall(
    MethodCall(method, arguments),
  );
  await tester.binding.defaultBinaryMessenger.handlePlatformMessage(
    'com.ferrislm.app/voice_dictation',
    encoded,
    (ByteData? _) {},
  );
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUp(() {
    VoiceDictationService.debugSimulatedTranscript = null;
    VoiceDictationService.debugSimulatedAudioAttachment = null;
  });

  group('Voice Input & Output Gate R Regressions', () {
    testWidgets(
      'deduplicates cumulative interim STT hypotheses, syncs ChatComposer live while speaking, and ignores duplicate stopRecording transcript',
      (WidgetTester tester) async {
        const MethodChannel voiceChannel =
            MethodChannel('com.ferrislm.app/voice_dictation');
        String stopTranscript = 'Hello world today';

        tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          voiceChannel,
          (MethodCall call) async {
            if (call.method == 'startRecording') {
              return true;
            }
            if (call.method == 'stopRecording') {
              return <String, Object>{
                'transcript': stopTranscript,
                'wavBytes': _minimalWav16k(),
                'filename': 'voice_recording.wav',
              };
            }
            return null;
          },
        );
        addTearDown(() {
          tester.binding.defaultBinaryMessenger
              .setMockMethodCallHandler(voiceChannel, null);
        });

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            runtimePermissionServiceProvider
                .overrideWithValue(const _GrantedMicPermissions()),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 64,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Pre-populate an existing draft prefix before starting dictation.
        container.read(composerProvider.notifier).updateText('Prefix:');
        await tester.pumpAndSettle();

        await container
            .read(composerProvider.notifier)
            .toggleVoiceRecording(supportsNativeAudio: false);
        await tester.pump();
        expect(container.read(composerProvider).isRecordingVoice, isTrue);

        // Emit cumulative interim hypotheses like Android SpeechRecognizer / Web SpeechRecognition.
        await _sendPlatformVoiceCallback(tester, 'onTranscriptDelta', 'Hello');
        await tester.pump();
        final TextField tf = tester.widget<TextField>(
          find.byKey(const Key(ComposerConstants.textFieldKey)),
        );
        expect(tf.controller!.text, 'Prefix: Hello');

        await _sendPlatformVoiceCallback(
          tester,
          'onTranscriptDelta',
          'Hello world',
        );
        await tester.pump();
        expect(tf.controller!.text, 'Prefix: Hello world');

        await _sendPlatformVoiceCallback(
          tester,
          'onTranscriptDelta',
          'Hello world today',
        );
        await tester.pump();
        expect(tf.controller!.text, 'Prefix: Hello world today');

        // Emit final identical transcript + stopRecording returning identical transcript.
        await _sendPlatformVoiceCallback(
          tester,
          'onTranscriptDelta',
          'Hello world today',
        );
        await container
            .read(composerProvider.notifier)
            .toggleVoiceRecording(supportsNativeAudio: false);
        await tester.pumpAndSettle();

        expect(
          container.read(composerProvider).displayText,
          'Prefix: Hello world today',
        );
        expect(tf.controller!.text, 'Prefix: Hello world today');
        expect(container.read(composerProvider).isFromSpeechToText, isTrue);

        // Now start a second recording and click Cancel -> restores 'Prefix: Hello world today' with zero leaked audio/text!
        stopTranscript = 'Should be discarded on cancel';
        await container
            .read(composerProvider.notifier)
            .toggleVoiceRecording(supportsNativeAudio: true);
        await tester.pump();
        await _sendPlatformVoiceCallback(
          tester,
          'onTranscriptDelta',
          'Cancelled partial',
        );
        await tester.pump();

        await container.read(composerProvider.notifier).cancelVoiceRecording();
        await tester.pumpAndSettle();

        expect(container.read(composerProvider).isRecordingVoice, isFalse);
        expect(container.read(composerProvider).attachments, isEmpty);
        expect(
          container.read(composerProvider).displayText,
          'Prefix: Hello world today',
        );
        expect(tf.controller!.text, 'Prefix: Hello world today');

        // Platform STT onError callback propagates clearly to composer errorMessage.
        await container
            .read(composerProvider.notifier)
            .toggleVoiceRecording(supportsNativeAudio: false);
        await tester.pump();
        await _sendPlatformVoiceCallback(
          tester,
          'onError',
          'No speech recognized. Please speak clearly and try again.',
        );
        await tester.pump();
        expect(container.read(composerProvider).isRecordingVoice, isFalse);
        expect(
          container.read(composerProvider).errorMessage,
          contains('No speech recognized'),
        );
      },
    );

    testWidgets(
      'TtsNotifier resets setSpeechRate back to 1.0x, restarts active utterance on speed change, and TtsPlayerBar avoids duplicate legacy channel speak',
      (WidgetTester tester) async {
        const MethodChannel ttsChannel = MethodChannel('flutter_tts');
        const MethodChannel namespacedChannel =
            MethodChannel('com.ferrislm.app/flutter_tts');
        final List<MethodCall> primaryCalls = <MethodCall>[];
        final List<MethodCall> namespacedCalls = <MethodCall>[];
        Completer<void>? activeUtterance;

        tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          ttsChannel,
          (MethodCall call) async {
            primaryCalls.add(call);
            if (call.method == 'speak') {
              if (activeUtterance != null && !activeUtterance!.isCompleted) {
                activeUtterance!.complete();
              }
              final Completer<void> next = Completer<void>();
              activeUtterance = next;
              await next.future;
            } else if (call.method == 'stop') {
              if (activeUtterance != null && !activeUtterance!.isCompleted) {
                activeUtterance!.complete();
              }
            }
            return 1;
          },
        );
        tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          namespacedChannel,
          (MethodCall call) async {
            namespacedCalls.add(call);
            return 1;
          },
        );
        addTearDown(() {
          if (activeUtterance != null && !activeUtterance!.isCompleted) {
            activeUtterance!.complete();
          }
          tester.binding.defaultBinaryMessenger
              .setMockMethodCallHandler(ttsChannel, null);
          tester.binding.defaultBinaryMessenger
              .setMockMethodCallHandler(namespacedChannel, null);
        });

        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);
        final TtsReadAloudController localCtrl = TtsReadAloudController();
        addTearDown(localCtrl.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: TtsPlayerBar(controller: localCtrl),
              ),
            ),
          ),
        );

        final TtsNotifier tts = container.read(ttsProvider.notifier);

        // 1. Start speaking at 1.5x -> verify setSpeechRate(1.5) is invoked.
        tts.setSpeed(TtsPlaybackSpeed.speed1_5);
        final Future<void> firstSpeak =
            tts.speakMessage('msg_1', 'Sentence one. Sentence two.');
        await tester.pump();
        expect(
          primaryCalls
              .where((MethodCall c) => c.method == 'setSpeechRate')
              .map((MethodCall c) => c.arguments)
              .toList(),
          equals(<Object>[1.5]),
        );

        // 2. While speaking, switch speed back to 1.0x -> MUST emit setSpeechRate(1.0) and restart utterance!
        tts.setSpeed(TtsPlaybackSpeed.speed1_0);
        await tester.pump();
        expect(
          primaryCalls
              .where((MethodCall c) => c.method == 'setSpeechRate')
              .map((MethodCall c) => c.arguments)
              .toList(),
          equals(<Object>[1.5, 1.0]),
        );

        // 3. Clicking Pause then Resume on TtsPlayerBar routes solely via ttsProvider (0 duplicate namespacedChannel calls!).
        await tester.tap(find.byKey(const Key('tts_player_play_pause_button')));
        await tester.pump();
        expect(container.read(ttsProvider).isPaused, isTrue);

        await tester.tap(find.byKey(const Key('tts_player_play_pause_button')));
        await tester.pump();
        expect(container.read(ttsProvider).isSpeaking, isTrue);
        expect(namespacedCalls, isEmpty);

        await tts.stop();
        await firstSpeak;
        expect(container.read(ttsProvider).isSpeaking, isFalse);
      },
    );

    test(
      'audio/webm voice clips are classified strictly as audio (not video) and STT <SYSTEM> tags are stripped from conversation titles',
      () {
        const AttachmentItem webmVoice = AttachmentItem(
          id: 'att_voice_1',
          name: 'voice_recording_123.webm',
          mimeType: 'audio/webm',
          sizeBytes: 2048,
          contentHash: 'abc123',
        );
        expect(webmVoice.isAudio, isTrue);
        expect(webmVoice.isVideo, isFalse);

        const AttachmentItem webmVideo = AttachmentItem(
          id: 'att_video_1',
          name: 'screencast.webm',
          mimeType: 'video/webm',
          sizeBytes: 4096,
          contentHash: 'def456',
        );
        expect(webmVideo.isAudio, isFalse);
        expect(webmVideo.isVideo, isTrue);

        expect(
          LineReviewComment.stripPromptEnvelopesForTitle(
            '<SYSTEM> The following text is from speech to text and may be misheard. </SYSTEM>\nVerify live voice roundtrip',
          ),
          'Verify live voice roundtrip',
        );
      },
    );

    test(
      'VoiceTranscriptAccumulator collapses Chrome Android cumulative results, duplicates, punctuation/contraction revisions, and restart overlaps',
      () {
        // 1. Chrome-for-Android continuous=true cumulative results[] bug
        expect(
          VoiceTranscriptAccumulator.assembleWebSpeechResults(
            const <SpeechRecognitionSegment>[
              SpeechRecognitionSegment(transcript: 'hello', isFinal: true),
              SpeechRecognitionSegment(
                transcript: 'hello world',
                isFinal: true,
              ),
              SpeechRecognitionSegment(
                transcript: 'hello world how are you',
                isFinal: false,
              ),
            ],
          ),
          equals('hello world how are you'),
        );

        // 2. Identical repeated results never concatenate into "test test test"
        expect(
          VoiceTranscriptAccumulator.assembleWebSpeechResults(
            const <SpeechRecognitionSegment>[
              SpeechRecognitionSegment(transcript: 'test', isFinal: true),
              SpeechRecognitionSegment(transcript: 'test', isFinal: true),
              SpeechRecognitionSegment(transcript: 'Test.', isFinal: true),
            ],
          ),
          equals('Test.'),
        );

        // 3. Punctuation / capitalization revision across cumulative entries
        expect(
          VoiceTranscriptAccumulator.assembleWebSpeechResults(
            const <SpeechRecognitionSegment>[
              SpeechRecognitionSegment(
                transcript: 'hello how are',
                isFinal: false,
              ),
              SpeechRecognitionSegment(
                transcript: 'Hello, how are you?',
                isFinal: true,
              ),
            ],
          ),
          equals('Hello, how are you?'),
        );

        // 4. First-word revision with >= 60% ordered word overlap
        expect(
          VoiceTranscriptAccumulator.assembleWebSpeechResults(
            const <SpeechRecognitionSegment>[
              SpeechRecognitionSegment(
                transcript: 'hi how are you doing',
                isFinal: false,
              ),
              SpeechRecognitionSegment(
                transcript: 'high how are you doing today',
                isFinal: true,
              ),
            ],
          ),
          equals('high how are you doing today'),
        );

        // 5. Contraction revision inside a single result list ("i am" -> "I'm")
        expect(
          VoiceTranscriptAccumulator.assembleWebSpeechResults(
            const <SpeechRecognitionSegment>[
              SpeechRecognitionSegment(
                transcript: 'i am testing the audio',
                isFinal: false,
              ),
              SpeechRecognitionSegment(
                transcript: "I'm testing the audio input",
                isFinal: true,
              ),
            ],
          ),
          equals("I'm testing the audio input"),
        );

        // 6. Multi-word suffix/prefix overlap stitch after recognition restart
        expect(
          VoiceTranscriptAccumulator.appendCommittedSegment(
            'the quick brown fox',
            'brown fox jumps over the lazy dog',
            nextIsFinal: true,
          ),
          equals('the quick brown fox jumps over the lazy dog'),
        );

        // 7. Distinct sequential sentences without leading space get single-space separation
        expect(
          VoiceTranscriptAccumulator.assembleWebSpeechResults(
            const <SpeechRecognitionSegment>[
              SpeechRecognitionSegment(
                transcript: 'Hello there.',
                isFinal: true,
              ),
              SpeechRecognitionSegment(
                transcript: 'How are you?',
                isFinal: true,
              ),
            ],
          ),
          equals('Hello there. How are you?'),
        );

        // 8. Stale shorter trailing interim inside the same result list does not duplicate
        expect(
          VoiceTranscriptAccumulator.assembleWebSpeechResults(
            const <SpeechRecognitionSegment>[
              SpeechRecognitionSegment(
                transcript: 'hello world today',
                isFinal: true,
              ),
              SpeechRecognitionSegment(
                transcript: 'hello world',
                isFinal: false,
              ),
            ],
          ),
          equals('hello world today'),
        );

        // 9. Distinct multi-sentence dictation sharing scattered stopwords ("the", "audio" = 2/3 >= 60%)
        //    must NEVER erase the earlier finalized sentence (both intra-event and post-restart/SAPI).
        expect(
          VoiceTranscriptAccumulator.assembleWebSpeechResults(
            const <SpeechRecognitionSegment>[
              SpeechRecognitionSegment(
                transcript: 'Fix the audio.',
                isFinal: true,
              ),
              SpeechRecognitionSegment(
                transcript: 'Make sure the new audio input works.',
                isFinal: true,
              ),
            ],
          ),
          equals('Fix the audio. Make sure the new audio input works.'),
        );
        expect(
          VoiceTranscriptAccumulator.appendCommittedSegment(
            'Fix the audio.',
            'Make sure the new audio input works.',
            nextIsFinal: true,
          ),
          equals('Fix the audio. Make sure the new audio input works.'),
        );

        // 10. Post-pause new sentence starting with the same words as the first sentence
        //     must NOT be suppressed while interim or once finalized.
        expect(
          VoiceTranscriptAccumulator.appendCommittedSegment(
            'Fix the audio.',
            'Fix the',
            nextIsFinal: false,
          ),
          equals('Fix the audio. Fix the'),
        );
        expect(
          VoiceTranscriptAccumulator.appendCommittedSegment(
            'Fix the audio.',
            'Fix the video too.',
            nextIsFinal: true,
          ),
          equals('Fix the audio. Fix the video too.'),
        );
        expect(
          VoiceTranscriptAccumulator.assembleWebSpeechResults(
            const <SpeechRecognitionSegment>[
              SpeechRecognitionSegment(
                transcript: 'Fix the audio.',
                isFinal: true,
              ),
              SpeechRecognitionSegment(
                transcript: 'Fix the',
                isFinal: true,
              ),
            ],
          ),
          equals('Fix the audio. Fix the'),
        );

        // 11. Same-head interior word insertion inside an unclosed result list collapses,
        //     while a different unclosed clause missing a prior word is preserved.
        expect(
          VoiceTranscriptAccumulator.assembleWebSpeechResults(
            const <SpeechRecognitionSegment>[
              SpeechRecognitionSegment(
                transcript: "I'm testing audio",
                isFinal: true,
              ),
              SpeechRecognitionSegment(
                transcript: "I'm testing, live audio.",
                isFinal: true,
              ),
            ],
          ),
          equals("I'm testing, live audio."),
        );
        expect(
          VoiceTranscriptAccumulator.assembleWebSpeechResults(
            const <SpeechRecognitionSegment>[
              SpeechRecognitionSegment(
                transcript: 'Fix the audio',
                isFinal: true,
              ),
              SpeechRecognitionSegment(
                transcript: 'Fix the video too',
                isFinal: true,
              ),
            ],
          ),
          equals('Fix the audio Fix the video too'),
        );
      },
    );

    testWidgets(
      'ComposerNotifier replaces session transcript on punctuation, contraction, first-word, and shorter revisions and blocks double-start re-entrancy',
      (WidgetTester tester) async {
        const MethodChannel voiceChannel =
            MethodChannel('com.ferrislm.app/voice_dictation');
        int startCalls = 0;

        tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          voiceChannel,
          (MethodCall call) async {
            if (call.method == 'startRecording') {
              startCalls++;
              return true;
            }
            if (call.method == 'stopRecording') {
              return <String, Object>{
                'transcript': "I'm testing, audio input today!",
                'wavBytes': _minimalWav16k(),
                'filename': 'voice_recording.wav',
              };
            }
            return null;
          },
        );
        addTearDown(() {
          tester.binding.defaultBinaryMessenger
              .setMockMethodCallHandler(voiceChannel, null);
        });

        final Completer<void> permGate = Completer<void>();
        final _DelayedMicPermissions delayedPerms =
            _DelayedMicPermissions(permGate.future);

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            runtimePermissionServiceProvider.overrideWithValue(delayedPerms),
          ],
        );
        addTearDown(container.dispose);

        final ComposerNotifier notifier =
            container.read(composerProvider.notifier);
        notifier.updateText('Note:');

        // Trigger two overlapping toggleVoiceRecording calls while permission prompt is pending.
        final Future<void> firstStart =
            notifier.toggleVoiceRecording(supportsNativeAudio: false);
        final Future<void> duplicateStart =
            notifier.toggleVoiceRecording(supportsNativeAudio: false);
        permGate.complete();
        await Future.wait(<Future<void>>[firstStart, duplicateStart]);
        expect(startCalls, equals(1));

        // Emit realistic noisy interim hypotheses that previously triggered repeated copy-pasting.
        for (final String hypothesis in const <String>[
          'hi',
          'high',
          'i am',
          'i am testing',
          "I'm testing",
          "I'm testing, audio",
          'to day',
          'today',
          "I'm testing, audio input today!",
        ]) {
          await _sendPlatformVoiceCallback(
            tester,
            'onTranscriptDelta',
            hypothesis,
          );
          await tester.pump();
          expect(
            container.read(composerProvider).displayText,
            equals('Note: $hypothesis'),
          );
        }

        await notifier.toggleVoiceRecording(supportsNativeAudio: false);
        await tester.pump();
        expect(
          container.read(composerProvider).displayText,
          equals("Note: I'm testing, audio input today!"),
        );
      },
    );
  });
}

class _DelayedMicPermissions implements RuntimePermissionService {
  final Future<void> _gate;

  const _DelayedMicPermissions(this._gate);

  @override
  Future<RuntimePermissionOutcome> checkPermission(
    RuntimePermissionKind kind,
  ) async =>
      RuntimePermissionOutcome(
        kind: kind,
        status: RuntimePermissionGrantStatus.granted,
        surface: RuntimePermissionSurface.desktopNative,
      );

  @override
  Future<RuntimePermissionOutcome> ensurePermission(
    RuntimePermissionKind kind,
  ) async {
    await _gate;
    return checkPermission(kind);
  }
}
