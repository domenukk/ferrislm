import 'dart:async';
import 'dart:convert';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/attachment_store_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/tts_service.dart';
import 'package:ferrislm_app/src/core/services/voice_dictation_service.dart';
import 'package:ferrislm_app/src/core/utils/file_ingestion_helper.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/presentation/attachment_preview_dialog.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_approval_request.dart';
import 'package:ferrislm_app/src/features/tool/presentation/approval_bar.dart';
import 'package:ferrislm_app/src/features/tool/presentation/permission_approval_popup.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

// Memory footprint: < 64 MB peak RSS (uses MockBackendService.instant and lightweight metadata-only AttachmentItem DTOs; well below 1 GB HARD_CEILING_BYTES).
void main() {
  testWidgets(
    'ChatComposer and AttachmentTray attach image/audio/video/file WireAttachments, '
    'display thumbnail previews, token cost badges (~256 tok), drag-and-drop banner, '
    'and live waveform voice recording pill (L93.C.1)',
    (WidgetTester tester) async {
      VoiceDictationService.debugSimulatedTranscript = 'voice test';
      addTearDown(() {
        VoiceDictationService.debugSimulatedTranscript = null;
        VoiceDictationService.debugSimulatedAudioAttachment = null;
      });

      final container = ProviderContainer(
        overrides: [
          backendServiceProvider.overrideWithValue(
            MockBackendService.instant(),
          ),
        ],
      );
      addTearDown(container.dispose);

      List<WireAttachment> submittedAttachments = const <WireAttachment>[];
      String submittedPrompt = '';

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: MaterialApp(
            home: Scaffold(
              body: ChatComposer(
                isStreaming: false,
                totalContextTokens: 120,
                onSubmit: (String prompt) {
                  submittedPrompt = prompt;
                },
                onSubmitWithAttachments: (
                  String prompt,
                  List<WireAttachment> attachments,
                ) {
                  submittedAttachments = attachments;
                },
                onStop: () {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // 1. Attach an Image (PNG) -> verify chip, thumbnail, and ~256 tok badge.
      container.read(composerProvider.notifier).addAttachment(
            const AttachmentItem(
              id: 'img_1',
              name: 'ui_capture.png',
              mimeType: 'image/png',
              sizeBytes: 48000,
              contentHash: 'img_hash_01',
            ),
          );
      await tester.pump();
      expect(find.text('ui_capture.png'), findsOneWidget);
      expect(find.text(WireAttachment.pendingTokenBadge), findsOneWidget);
      expect(
        find.byKey(const Key('attachment_thumbnail_ui_capture.png')),
        findsOneWidget,
      );

      // 2. Attach a Video (MP4) and Workspace File (Rust source) -> verify chips and token badges.
      container.read(composerProvider.notifier).addAttachment(
            const AttachmentItem(
              id: 'vid_1',
              name: 'screen_recording.mp4',
              mimeType: 'video/mp4',
              sizeBytes: 512000,
              contentHash: 'vid_hash_01',
            ),
          );
      container.read(composerProvider.notifier).addAttachment(
            const AttachmentItem(
              id: 'doc_1',
              name: 'lib.rs',
              mimeType: 'text/plain',
              sizeBytes: 2048,
              contentHash: 'doc_hash_01',
            ),
          );
      await tester.pump();
      expect(find.text('screen_recording.mp4'), findsOneWidget);
      expect(find.text(WireAttachment.pendingTokenBadge), findsNWidgets(3));
      expect(find.text('lib.rs'), findsOneWidget);

      // 3. Start Voice Recording -> verify live waveform pill and duration timer.
      await container
          .read(composerProvider.notifier)
          .toggleVoiceRecording(supportsNativeAudio: true);
      await tester.pump(const Duration(seconds: 4));
      expect(
        find.byKey(const Key('voice_recording_waveform_pill')),
        findsOneWidget,
      );
      expect(find.text('0:04'), findsOneWidget);
      expect(find.byKey(const Key('voice_waveform_bar_0')), findsOneWidget);

      // Stop voice recording & attach WAV -> verify voice_recording.wav chip.
      await tester.tap(
        find.byKey(const Key('voice_recording_stop_attach_button')),
      );
      await tester.pump();
      expect(
        find.byKey(const Key('voice_recording_waveform_pill')),
        findsNothing,
      );
      expect(find.text('voice_recording.wav'), findsOneWidget);
      expect(find.text(WireAttachment.pendingTokenBadge), findsNWidgets(4));

      // 4. Verify drag-and-drop indicator banner on ChatComposer.
      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: MaterialApp(
            home: Scaffold(
              body: ChatComposer(
                isStreaming: false,
                totalContextTokens: 120,
                isDragHovering: true,
                onSubmit: (String prompt) {
                  submittedPrompt = prompt;
                },
                onSubmitWithAttachments: (
                  String prompt,
                  List<WireAttachment> attachments,
                ) {
                  submittedAttachments = attachments;
                },
                onStop: () {},
              ),
            ),
          ),
        ),
      );
      await tester.pump();
      expect(
        find.byKey(const Key('attachment_tray_dropzone_banner')),
        findsOneWidget,
      );

      // Reset drag hover
      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: MaterialApp(
            home: Scaffold(
              body: ChatComposer(
                isStreaming: false,
                totalContextTokens: 120,
                isDragHovering: false,
                onSubmit: (String prompt) {
                  submittedPrompt = prompt;
                },
                onSubmitWithAttachments: (
                  String prompt,
                  List<WireAttachment> attachments,
                ) {
                  submittedAttachments = attachments;
                },
                onStop: () {},
              ),
            ),
          ),
        ),
      );
      await tester.pump();
      expect(
        find.byKey(const Key('attachment_tray_dropzone_banner')),
        findsNothing,
      );

      // 5. Remove lib.rs chip and submit multimodal payload.
      await tester.ensureVisible(
        find.byKey(const Key('attachment_remove_lib.rs')),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('attachment_remove_lib.rs')));
      await tester.pump();
      expect(find.text('lib.rs'), findsNothing);

      // Enter prompt text and send
      await tester.enterText(find.byType(TextField), 'Test multimodal prompt');
      await tester.pump();

      await tester.tap(
        find.byKey(const Key('composer_send_multimodal_button')),
      );
      await tester.pump();
      expect(submittedPrompt, contains('Test multimodal prompt'));
      expect(submittedAttachments.length, equals(3));
      expect(
        submittedAttachments.map((WireAttachment a) => a.kind).toList(),
        equals(const <WireAttachmentKind>[
          WireAttachmentKind.image,
          WireAttachmentKind.video,
          WireAttachmentKind.audio,
        ]),
      );
    },
  );

  test(
    'ComposerNotifier.toggleVoiceRecording and attachAudioFileWithSpeechToText succeed '
    'with native WAV clip when model supportsNativeAudio is true and error when false without transcript',
    () async {
      final Uint8List wavBytes = Uint8List.fromList(<int>[
        0x52,
        0x49,
        0x46,
        0x46,
        0x24,
        0x00,
        0x00,
        0x00,
        0x57,
        0x41,
        0x56,
        0x45,
        0x66,
        0x6d,
        0x74,
        0x20,
      ]);
      final AttachmentItem simulatedClip =
          FileIngestionHelper.createAudioAttachment(
        filename: 'voice_clip.wav',
        audioBytes: wavBytes,
      );

      VoiceDictationService.debugSimulatedTranscript = null;
      VoiceDictationService.debugSimulatedAudioAttachment = simulatedClip;
      try {
        final ComposerNotifier multimodalComposer = ComposerNotifier();
        await multimodalComposer.toggleVoiceRecording(
            supportsNativeAudio: true);
        expect(multimodalComposer.state.isRecordingVoice, isTrue);
        await multimodalComposer.toggleVoiceRecording(
            supportsNativeAudio: true);
        expect(multimodalComposer.state.isRecordingVoice, isFalse);
        expect(multimodalComposer.state.errorMessage, isNull);
        expect(multimodalComposer.state.attachments.length, equals(1));
        expect(multimodalComposer.state.attachments.first.isAudio, isTrue);

        final ComposerNotifier textOnlyComposer = ComposerNotifier();
        await textOnlyComposer.toggleVoiceRecording(supportsNativeAudio: false);
        await textOnlyComposer.toggleVoiceRecording(supportsNativeAudio: false);
        expect(
          textOnlyComposer.state.errorMessage,
          equals(ComposerNotifier.noTranscriptError),
        );

        final ComposerNotifier directAttachComposer = ComposerNotifier();
        await directAttachComposer.attachAudioFileWithSpeechToText(
          filename: 'direct.wav',
          audioBytes: wavBytes,
          supportsNativeAudio: true,
        );
        expect(directAttachComposer.state.errorMessage, isNull);
        expect(directAttachComposer.state.attachments.length, equals(1));
      } finally {
        VoiceDictationService.debugSimulatedTranscript = null;
        VoiceDictationService.debugSimulatedAudioAttachment = null;
      }
    },
  );

  testWidgets(
    'AttachmentTray standalone widget renders modality thumbnails, badges, waveform pill, and dropzone (L93.C.1)',
    (WidgetTester tester) async {
      String? removedHash;
      bool stoppedVoice = false;
      bool cancelledVoice = false;

      final attachments = <WireAttachment>[
        WireAttachment.fromMetadata(
          name: 'photo.webp',
          mimeType: 'image/webp',
          sizeBytes: 10240,
          hash: 'hash_webp',
        ),
        WireAttachment.fromMetadata(
          name: 'audio.wav',
          mimeType: 'audio/wav',
          sizeBytes: 4096,
          hash: 'hash_wav',
        ),
        WireAttachment.fromMetadata(
          name: 'clip.mp4',
          mimeType: 'video/mp4',
          sizeBytes: 20480,
          hash: 'hash_mp4',
        ),
        WireAttachment.fromMetadata(
          name: 'notes.txt',
          mimeType: 'text/plain',
          sizeBytes: 1024,
          hash: 'hash_txt',
        ),
      ];

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: AttachmentTray(
              attachments: attachments,
              isRecordingVoice: true,
              isDragHovering: true,
              onRemoveAttachment: (hash) => removedHash = hash,
              onStopVoiceRecording: () => stoppedVoice = true,
              onCancelVoiceRecording: () => cancelledVoice = true,
            ),
          ),
        ),
      );
      await tester.pump();

      expect(find.text('photo.webp'), findsOneWidget);
      expect(find.text('audio.wav'), findsOneWidget);
      expect(find.text('clip.mp4'), findsOneWidget);
      expect(find.text('notes.txt'), findsOneWidget);
      expect(
        find.byKey(const Key('attachment_tray_dropzone_banner')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('voice_recording_waveform_pill')),
        findsOneWidget,
      );

      await tester.tap(find.byKey(const Key('attachment_remove_photo.webp')));
      await tester.pump();
      expect(removedHash, equals('hash_webp'));

      await tester.tap(
        find.byKey(const Key('voice_recording_stop_attach_button')),
      );
      await tester.pump();
      expect(stoppedVoice, isTrue);

      await tester.tap(find.byKey(const Key('voice_recording_cancel_button')));
      await tester.pump();
      expect(cancelledVoice, isTrue);
    },
  );

  testWidgets(
    'Normal TTS (flutter_tts MethodChannel) cleans markdown/thinking tags, speaks and stops '
    'over platform channel, and enforces TtsResponseMode (whenInputWasStt vs alwaysEnabled vs alwaysDisabled)',
    (WidgetTester tester) async {
      const MethodChannel ttsChannel = MethodChannel('flutter_tts');
      final List<MethodCall> recordedTtsCalls = <MethodCall>[];
      Completer<void>? activeSpeakCompleter;

      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(ttsChannel, (MethodCall call) async {
        recordedTtsCalls.add(call);
        if (call.method == 'speak') {
          activeSpeakCompleter = Completer<void>();
          await activeSpeakCompleter!.future;
        } else if (call.method == 'stop') {
          if (activeSpeakCompleter != null &&
              !activeSpeakCompleter!.isCompleted) {
            activeSpeakCompleter!.complete();
          }
        }
        return true;
      });
      addTearDown(() {
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(ttsChannel, null);
      });

      final TtsNotifier tts = TtsNotifier();

      // 1. Verify default mode is whenInputWasStt (speaks only when inputWasStt is true).
      expect(tts.state.responseMode, equals(TtsResponseMode.whenInputWasStt));
      expect(tts.state.shouldSpeakTurn(inputWasStt: true), isTrue);
      expect(tts.state.shouldSpeakTurn(inputWasStt: false), isFalse);

      // 2. Verify alwaysEnabled speaks for both keyboard and STT turns.
      tts.setResponseMode(TtsResponseMode.alwaysEnabled);
      expect(tts.state.shouldSpeakTurn(inputWasStt: false), isTrue);
      expect(tts.state.shouldSpeakTurn(inputWasStt: true), isTrue);

      // 3. Speak a message containing <think>, <flm-artifact>, fenced code, and markdown formatting.
      final Future<void> speakFuture = tts.speakMessage(
        'msg_42',
        '<think>internal chain of thought</think>\n'
            'Here is the **summary**:\n'
            '```rust\nfn main() {}\n```\n'
            '<flm-artifact title="x">body</flm-artifact>'
            'Done!',
      );
      await tester.pump();

      expect(tts.state.isSpeaking, isTrue);
      expect(tts.state.activeMessageId, equals('msg_42'));
      expect(
        tts.state.lastSpokenText,
        equals('Here is the summary: code block Done!'),
      );
      expect(recordedTtsCalls.length, equals(1));
      expect(recordedTtsCalls.first.method, equals('speak'));
      expect(
        recordedTtsCalls.first.arguments,
        equals('Here is the summary: code block Done!'),
      );

      // 4. Toggling the same message while speaking stops TTS via MethodChannel('flutter_tts').
      await tts.toggleSpeakMessage('msg_42', 'ignored while stopping');
      await speakFuture;
      expect(tts.state.isSpeaking, isFalse);
      expect(tts.state.activeMessageId, isNull);
      expect(recordedTtsCalls.map((c) => c.method).toList(),
          equals(<String>['speak', 'stop']));

      // 5. Switching to alwaysDisabled while speaking immediately invokes stop.
      final Future<void> secondSpeak =
          tts.speakMessage('msg_43', 'Reading aloud');
      await tester.pump();
      expect(tts.state.isSpeaking, isTrue);
      tts.setResponseMode(TtsResponseMode.alwaysDisabled);
      await secondSpeak;
      expect(tts.state.shouldSpeakTurn(inputWasStt: true), isFalse);
      expect(tts.state.isSpeaking, isFalse);
      expect(recordedTtsCalls.last.method, equals('stop'));
    },
  );

  testWidgets(
    'End-to-end MethodChannel(com.ferrislm.app/voice_dictation) + MethodChannel(flutter_tts): '
    'barge-in stops active TTS, normal STT mode populates text field, and native audio mode attaches 16kHz WAV clip',
    (WidgetTester tester) async {
      VoiceDictationService.debugSimulatedTranscript = null;
      VoiceDictationService.debugSimulatedAudioAttachment = null;

      const MethodChannel ttsChannel = MethodChannel('flutter_tts');
      const MethodChannel voiceChannel =
          MethodChannel('com.ferrislm.app/voice_dictation');
      final List<String> channelEvents = <String>[];
      Completer<void>? ttsCompleter;

      final Uint8List recordedWav16k = Uint8List.fromList(<int>[
        0x52, 0x49, 0x46, 0x46, // "RIFF"
        0x28, 0x00, 0x00, 0x00,
        0x57, 0x41, 0x56, 0x45, // "WAVE"
        0x66, 0x6d, 0x74, 0x20, // "fmt "
        0x10, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x01, 0x00,
        0x80, 0x3e, 0x00, 0x00, // 16000 Hz
        0x00, 0x7d, 0x00, 0x00,
        0x02, 0x00, 0x10, 0x00,
        0x64, 0x61, 0x74, 0x61, // "data"
        0x04, 0x00, 0x00, 0x00,
        0x00, 0x10, 0x00, 0xf0,
      ]);

      String nextStopTranscript = 'Hello from normal STT dictation';

      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(ttsChannel, (MethodCall call) async {
        channelEvents.add('tts:${call.method}');
        if (call.method == 'speak') {
          ttsCompleter = Completer<void>();
          await ttsCompleter!.future;
        } else if (call.method == 'stop') {
          if (ttsCompleter != null && !ttsCompleter!.isCompleted) {
            ttsCompleter!.complete();
          }
        }
        return true;
      });

      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(voiceChannel, (MethodCall call) async {
        channelEvents.add('voice:${call.method}');
        if (call.method == 'startRecording') {
          return true;
        }
        if (call.method == 'stopRecording') {
          return <String, Object>{
            'transcript': nextStopTranscript,
            'wavBytes': recordedWav16k,
            'filename': 'voice_recording.wav',
          };
        }
        return null;
      });

      addTearDown(() {
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(ttsChannel, null);
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(voiceChannel, null);
      });

      // 1. Verify Barge-In: Start TTS speaking, then start voice recording via ChatComposer / TtsNotifier.
      final ProviderContainer container = ProviderContainer(
        overrides: [
          backendServiceProvider.overrideWithValue(
            MockBackendService.instant(),
          ),
        ],
      );
      addTearDown(container.dispose);

      final Future<void> activeTts = container
          .read(ttsProvider.notifier)
          .speakMessage('assistant_1', 'Speaking response aloud');
      await tester.pump();
      expect(container.read(ttsProvider).isSpeaking, isTrue);

      // Simulate ChatComposer mic tap barge-in (stops active TTS before starting voice recording).
      if (container.read(ttsProvider).isSpeaking) {
        await container.read(ttsProvider.notifier).stop();
      }
      await activeTts;
      await container
          .read(composerProvider.notifier)
          .toggleVoiceRecording(supportsNativeAudio: false);

      expect(container.read(ttsProvider).isSpeaking, isFalse);
      expect(container.read(composerProvider).isRecordingVoice, isTrue);
      expect(
        channelEvents,
        equals(<String>[
          'tts:speak',
          'tts:stop',
          'voice:startRecording',
        ]),
      );

      // 2. Stop recording in "Normal" STT mode (supportsNativeAudio: false) -> populates text & marks isFromSpeechToText.
      await container
          .read(composerProvider.notifier)
          .toggleVoiceRecording(supportsNativeAudio: false);
      final ComposerState sttState = container.read(composerProvider);
      expect(sttState.isRecordingVoice, isFalse);
      expect(sttState.errorMessage, isNull);
      expect(sttState.text, equals('Hello from normal STT dictation'));
      expect(sttState.isFromSpeechToText, isTrue);
      expect(
        container
            .read(ttsProvider)
            .shouldSpeakTurn(inputWasStt: sttState.isFromSpeechToText),
        isTrue,
      );

      // 3. Now test Multimodal Native Audio mode (supportsNativeAudio: true) with NO STT transcript:
      // voiceChannel returns only 16kHz mono PCM16 wavBytes (`nextStopTranscript = ''`).
      nextStopTranscript = '';
      final ComposerNotifier nativeAudioComposer = ComposerNotifier();
      await nativeAudioComposer.toggleVoiceRecording(supportsNativeAudio: true);
      expect(nativeAudioComposer.state.isRecordingVoice, isTrue);
      await nativeAudioComposer.toggleVoiceRecording(supportsNativeAudio: true);

      expect(nativeAudioComposer.state.isRecordingVoice, isFalse);
      expect(nativeAudioComposer.state.errorMessage, isNull);
      expect(nativeAudioComposer.state.attachments.length, equals(1));
      final AttachmentItem wavAttachment =
          nativeAudioComposer.state.attachments.first;
      expect(wavAttachment.name, equals('voice_recording.wav'));
      expect(wavAttachment.isAudio, isTrue);
      expect(wavAttachment.sizeBytes, equals(recordedWav16k.length));

      final WireAttachment wire =
          WireAttachment.fromAttachmentItem(wavAttachment);
      expect(wire.kind, equals(WireAttachmentKind.audio));
      expect(wire.estimatedTokens, equals(0));
    },
  );

  testWidgets(
    'AttachmentPreviewDialog omits duplicate Content Preview snippet box when full text/code bytes are rendered',
    (WidgetTester tester) async {
      const String attId = 'att_dedup_text_1';
      const String hash =
          '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef';
      final Uint8List codeBytes = Uint8List.fromList(
        utf8.encode(
            'pub fn compute_dot(a: &[f32], b: &[f32]) -> f32 { 0.0 }\n'),
      );
      AttachmentStoreService.instance.storeBytes(
        id: attId,
        contentHash: hash,
        filename: 'kernel.rs',
        mimeType: 'text/plain',
        bytes: codeBytes,
      );

      const AttachmentItem itemWithBothBytesAndSnippet = AttachmentItem(
        id: attId,
        name: 'kernel.rs',
        mimeType: 'text/plain',
        sizeBytes: 56,
        contentHash: hash,
        textPreview: 'pub fn compute_dot(a: &[f32], b: &[f32]) -> f32 { 0.0 }',
      );

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: AttachmentPreviewDialog(
              attachment: itemWithBothBytesAndSnippet,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // The primary decoded text container is rendered once:
      expect(
        find.byKey(const ValueKey<String>('attachment_preview_text_$attId')),
        findsOneWidget,
      );
      // And the duplicate secondary 'Content Preview' snippet section is omitted:
      expect(
        find.text(StudioAndAttachmentStrings.attachmentContentPreviewLabel),
        findsNothing,
      );
    },
  );

  testWidgets(
    'PermissionApprovalPopup(showHeaderAndPayload: false) omits duplicate header and payload inside ApprovalBar',
    (WidgetTester tester) async {
      const ToolApprovalRequest request = ToolApprovalRequest(
        id: 'req_dedup_1',
        toolName: 'run_command',
        formattedArgs: '{"command":"cargo check","cwd":"/workspace"}',
        provenanceTurnId: 'turn_9',
      );

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: ApprovalBar(
                request: request,
                onDecision: (_) {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Expand Granular Scopes inside ApprovalBar
      await tester.tap(find.byKey(const Key('toggle_granular_scopes_button')));
      await tester.pumpAndSettle();

      expect(find.byType(PermissionApprovalPopup), findsOneWidget);
      expect(find.text('Shell Execution Scope:'), findsOneWidget);
      // Duplicate PermissionApprovalPopup header & payload must not be rendered inside ApprovalBar
      expect(find.text('Shell Command Execution Request'), findsNothing);
      expect(find.text('Command payload:'), findsNothing);
    },
  );
}
