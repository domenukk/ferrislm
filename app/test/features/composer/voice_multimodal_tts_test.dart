import 'dart:typed_data';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import '../../helpers/mock_inference_script.dart';
import 'package:ferrislm_app/src/core/services/runtime_permission_service.dart';
import 'package:ferrislm_app/src/core/services/tts_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/voice_dictation_service.dart';
import 'package:ferrislm_app/src/core/utils/file_ingestion_helper.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _GrantedPermissionService implements RuntimePermissionService {
  const _GrantedPermissionService();

  @override
  Future<RuntimePermissionOutcome> checkPermission(
    RuntimePermissionKind kind,
  ) async {
    return RuntimePermissionOutcome(
      kind: kind,
      status: RuntimePermissionGrantStatus.granted,
      surface: RuntimePermissionSurface.desktopNative,
    );
  }

  @override
  Future<RuntimePermissionOutcome> ensurePermission(
    RuntimePermissionKind kind,
  ) async {
    return RuntimePermissionOutcome(
      kind: kind,
      status: RuntimePermissionGrantStatus.granted,
      surface: RuntimePermissionSurface.desktopNative,
    );
  }
}

class _CapturingMockBackend extends MockBackendService {
  final List<UserInput> capturedInputs = <UserInput>[];

  _CapturingMockBackend()
      : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  @override
  Stream<TurnEvent> send(String convId, UserInput input) {
    capturedInputs.add(input);
    return super.send(convId, input);
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  tearDown(() {
    VoiceDictationService.debugSimulatedTranscript = null;
    VoiceDictationService.debugSimulatedAudioAttachment = null;
  });

  group('Capability-aware microphone input (Native Audio vs STT fallback)', () {
    test(
      'when active model supports native audio, voice recording attaches WAV clip directly without STT tag pollution and emits InputProvenance.nativeMultimodalAudio',
      () async {
        final backend = _CapturingMockBackend();
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            runtimePermissionServiceProvider
                .overrideWithValue(const _GrantedPermissionService()),
          ],
        );
        addTearDown(container.dispose);

        await container.read(modelManagerProvider.notifier).refreshCatalogue();
        container
            .read(modelManagerProvider.notifier)
            .selectActiveModel(MockModelCatalogue.installedMultimodalId);
        expect(
          container.read(modelManagerProvider).activeModel.supportsAudio,
          isTrue,
        );

        VoiceDictationService.debugSimulatedTranscript =
            'Explain this audio waveform';
        VoiceDictationService.debugSimulatedAudioAttachment =
            FileIngestionHelper.createAudioAttachment(
          filename: 'mic_clip.wav',
          audioBytes: Uint8List.fromList(List<int>.generate(64, (i) => i + 1)),
        );

        final composerNotifier = container.read(composerProvider.notifier);
        // Start recording with supportsNativeAudio: true
        await composerNotifier.toggleVoiceRecording(supportsNativeAudio: true);
        expect(container.read(composerProvider).isRecordingVoice, isTrue);

        // Stop recording
        await composerNotifier.toggleVoiceRecording(supportsNativeAudio: true);
        final composerState = container.read(composerProvider);

        expect(composerState.isRecordingVoice, isFalse);
        expect(composerState.isFromMicrophone, isTrue);
        expect(
          composerState.isFromSpeechToText,
          isFalse,
          reason:
              'Native audio models receive the recorded WAV clip directly without injecting noisy STT text or <SYSTEM> STT tags',
        );
        expect(composerState.text, isEmpty);
        expect(composerState.attachments, hasLength(1));
        expect(composerState.attachments.first.isAudio, isTrue);
        expect(
          composerState.buildSubmissionPrompt(),
          isNot(contains(ComposerState.speechToTextSystemTag)),
        );

        // Send turn and verify InputProvenance.nativeMultimodalAudio + TTS speaks the response
        final chatNotifier = container.read(chatProvider.notifier);
        await chatNotifier.sendMessage(
          composerState.buildSubmissionPrompt(),
          composerState.attachments,
          inputWasMicrophone: composerState.isFromMicrophone ||
              composerState.isFromSpeechToText,
        );
        await Future<void>.delayed(const Duration(milliseconds: 50));

        expect(backend.capturedInputs, hasLength(1));
        expect(
          backend.capturedInputs.single.inputProvenance,
          InputProvenance.nativeMultimodalAudio,
        );
        expect(backend.capturedInputs.single.attachments, hasLength(1));
        expect(
          container.read(ttsProvider).spokenHistory,
          isNotEmpty,
          reason:
              'Microphone-originated native audio turn should still speak the response aloud under whenInputWasStt',
        );
      },
    );

    test(
      'when active model is text-only, voice recording falls back to Speech-to-Text with <SYSTEM> STT tag and InputProvenance.speechToText',
      () async {
        final backend = _CapturingMockBackend();
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            runtimePermissionServiceProvider
                .overrideWithValue(const _GrantedPermissionService()),
          ],
        );
        addTearDown(container.dispose);

        await container.read(modelManagerProvider.notifier).refreshCatalogue();
        container
            .read(modelManagerProvider.notifier)
            .selectActiveModel(MockModelCatalogue.installedTextOnlyId);
        expect(
          container.read(modelManagerProvider).activeModel.supportsAudio,
          isFalse,
        );

        VoiceDictationService.debugSimulatedTranscript =
            'Write a binary search in Rust';

        final composerNotifier = container.read(composerProvider.notifier);
        await composerNotifier.toggleVoiceRecording(supportsNativeAudio: false);
        await composerNotifier.toggleVoiceRecording(supportsNativeAudio: false);

        final composerState = container.read(composerProvider);
        expect(composerState.isRecordingVoice, isFalse);
        expect(composerState.isFromMicrophone, isTrue);
        expect(composerState.isFromSpeechToText, isTrue);
        expect(composerState.text, 'Write a binary search in Rust');
        expect(
          composerState.buildSubmissionPrompt(),
          startsWith(ComposerState.speechToTextSystemTag),
        );

        final chatNotifier = container.read(chatProvider.notifier);
        await chatNotifier.sendMessage(
          composerState.buildSubmissionPrompt(),
          composerState.attachments,
          inputWasMicrophone: composerState.isFromMicrophone ||
              composerState.isFromSpeechToText,
        );
        await Future<void>.delayed(const Duration(milliseconds: 50));

        expect(backend.capturedInputs, hasLength(1));
        expect(
          backend.capturedInputs.single.inputProvenance,
          InputProvenance.speechToText,
        );
        expect(
          container.read(ttsProvider).spokenHistory,
          isNotEmpty,
        );
      },
    );

    test(
      'when active model supports native audio but platform only yields STT transcript (no audio clip), falls back to buffered STT transcript',
      () async {
        final container = ProviderContainer(
          overrides: <Override>[
            runtimePermissionServiceProvider
                .overrideWithValue(const _GrantedPermissionService()),
          ],
        );
        addTearDown(container.dispose);

        VoiceDictationService.debugSimulatedTranscript =
            'Fallback transcript from browser speech API';
        VoiceDictationService.debugSimulatedAudioAttachment = null;

        final composerNotifier = container.read(composerProvider.notifier);
        await composerNotifier.toggleVoiceRecording(supportsNativeAudio: true);
        await composerNotifier.toggleVoiceRecording(supportsNativeAudio: true);

        final composerState = container.read(composerProvider);
        expect(composerState.isFromMicrophone, isTrue);
        expect(composerState.isFromSpeechToText, isTrue);
        expect(
          composerState.text,
          'Fallback transcript from browser speech API',
        );
      },
    );
  });

  group('Per-turn and per-chat spoken response scoping (whenInputWasStt)', () {
    test(
      'microphone input on Turn 1 speaks Turn 1, but subsequent typed Turn 2, other chats, and disk audio uploads stay silent',
      () async {
        final backend = _CapturingMockBackend();
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            runtimePermissionServiceProvider
                .overrideWithValue(const _GrantedPermissionService()),
          ],
        );
        addTearDown(container.dispose);

        expect(
          container.read(ttsProvider).responseMode,
          TtsResponseMode.whenInputWasStt,
        );

        final chatNotifier = container.read(chatProvider.notifier);

        // Turn 1 (Chat A): Microphone input -> should speak
        await chatNotifier.sendMessage(
          '${ComposerState.speechToTextSystemTag} Hello via microphone',
          const <AttachmentItem>[],
          inputWasMicrophone: true,
        );
        await Future<void>.delayed(const Duration(milliseconds: 50));
        final int spokenAfterTurn1 =
            container.read(ttsProvider).spokenHistory.length;
        expect(
          spokenAfterTurn1,
          greaterThan(0),
          reason: 'Turn 1 used microphone input and must speak its response',
        );

        // Turn 2 (Chat A): Typed input -> must NOT speak!
        await chatNotifier.sendMessage(
          'Now I am typing a follow-up question',
          const <AttachmentItem>[],
          inputWasMicrophone: false,
        );
        await Future<void>.delayed(const Duration(milliseconds: 50));
        expect(
          container.read(ttsProvider).spokenHistory.length,
          equals(spokenAfterTurn1),
          reason:
              'Typed Turn 2 in the same chat must not speak after Turn 1 used the microphone',
        );

        // Turn 3 (Chat A): Disk audio file attached via file picker (not microphone) -> must NOT speak!
        final diskAudio = FileIngestionHelper.createAudioAttachment(
          filename: 'podcast_sample.wav',
          audioBytes: Uint8List.fromList(List<int>.generate(32, (i) => i + 1)),
        );
        await chatNotifier.sendMessage(
          'Summarize this uploaded audio file',
          <AttachmentItem>[diskAudio],
          inputWasMicrophone: false,
        );
        await Future<void>.delayed(const Duration(milliseconds: 50));
        expect(
          container.read(ttsProvider).spokenHistory.length,
          equals(spokenAfterTurn1),
          reason:
              'Uploading an audio file from disk (inputWasMicrophone: false) must not trigger TTS',
        );

        // Switch to a second conversation (Chat B) and send a typed turn -> must NOT speak!
        final convB = await backend.createConversation('default');
        await chatNotifier.loadConversation(convB);
        await chatNotifier.sendMessage(
          'Typed message in Chat B',
          const <AttachmentItem>[],
          inputWasMicrophone: false,
        );
        await Future<void>.delayed(const Duration(milliseconds: 50));
        expect(
          container.read(ttsProvider).spokenHistory.length,
          equals(spokenAfterTurn1),
          reason: 'Other conversations must not inherit microphone TTS state',
        );
      },
    );

    test(
      'text-only model does not attach raw WAV clip on normal toggleVoiceRecording, and regenerate / editAndBranch after a microphone turn do not re-trigger TTS',
      () async {
        final backend = _CapturingMockBackend();
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            runtimePermissionServiceProvider
                .overrideWithValue(const _GrantedPermissionService()),
          ],
        );
        addTearDown(container.dispose);

        await container.read(modelManagerProvider.notifier).refreshCatalogue();
        container
            .read(modelManagerProvider.notifier)
            .selectActiveModel(MockModelCatalogue.installedTextOnlyId);

        VoiceDictationService.debugSimulatedTranscript =
            'Explain ownership in Rust';
        VoiceDictationService.debugSimulatedAudioAttachment =
            FileIngestionHelper.createAudioAttachment(
          filename: 'text_only_mic.wav',
          audioBytes: Uint8List.fromList(List<int>.generate(48, (i) => i + 1)),
        );

        final composerNotifier = container.read(composerProvider.notifier);
        await composerNotifier.toggleVoiceRecording(supportsNativeAudio: false);
        await composerNotifier.toggleVoiceRecording(supportsNativeAudio: false);

        final composerState = container.read(composerProvider);
        expect(
          composerState.attachments,
          isEmpty,
          reason:
              'Text-only models must not receive raw .wav attachments during normal STT dictation',
        );
        expect(composerState.text, 'Explain ownership in Rust');
        expect(composerState.isFromMicrophone, isTrue);
        expect(composerState.isFromSpeechToText, isTrue);

        final chatNotifier = container.read(chatProvider.notifier);
        await chatNotifier.sendMessage(
          composerState.buildSubmissionPrompt(),
          composerState.attachments,
          inputWasMicrophone: true,
        );
        await Future<void>.delayed(const Duration(milliseconds: 50));
        final int spokenAfterMicTurn =
            container.read(ttsProvider).spokenHistory.length;
        expect(spokenAfterMicTurn, greaterThan(0));

        // Regenerating the assistant response must NOT re-speak under whenInputWasStt
        final asstMsgId = container
            .read(chatProvider)
            .messages
            .lastWhere((m) => m.role.isAssistant)
            .id;
        await chatNotifier.regenerate(asstMsgId);
        await Future<void>.delayed(const Duration(milliseconds: 50));
        expect(
          container.read(ttsProvider).spokenHistory.length,
          equals(spokenAfterMicTurn),
          reason: 'Regenerate must not re-trigger automatic TTS speaking',
        );

        // Editing and branching the user message via typed edit must NOT speak
        final userMsgId = container
            .read(chatProvider)
            .messages
            .firstWhere((m) => m.role.isUser)
            .id;
        await chatNotifier.editAndBranch(
          userMsgId,
          'Edited typed follow-up question',
        );
        await Future<void>.delayed(const Duration(milliseconds: 50));
        expect(
          container.read(ttsProvider).spokenHistory.length,
          equals(spokenAfterMicTurn),
          reason: 'Typed editAndBranch must not trigger automatic TTS speaking',
        );
      },
    );
  });

  group('ChatComposer UI widget integration for Native Audio vs STT', () {
    testWidgets(
      'ChatComposer displays Native Audio notice banner when active model supportsAudio and submits audio-only turn with microphone provenance',
      (WidgetTester tester) async {
        final backend = _CapturingMockBackend();
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            runtimePermissionServiceProvider
                .overrideWithValue(const _GrantedPermissionService()),
          ],
        );
        addTearDown(container.dispose);

        await container.read(modelManagerProvider.notifier).refreshCatalogue();
        container
            .read(modelManagerProvider.notifier)
            .selectActiveModel(MockModelCatalogue.installedMultimodalId);

        VoiceDictationService.debugSimulatedTranscript = 'Audio prompt';
        VoiceDictationService.debugSimulatedAudioAttachment =
            FileIngestionHelper.createAudioAttachment(
          filename: 'ui_native_audio.wav',
          audioBytes: Uint8List.fromList(List<int>.generate(64, (i) => i + 1)),
        );

        bool? capturedInputWasMic;
        String? capturedPrompt;

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 0,
                  onSubmit: (String prompt) {
                    final comp = container.read(composerProvider);
                    capturedPrompt = prompt;
                    capturedInputWasMic =
                        comp.isFromMicrophone || comp.isFromSpeechToText;
                  },
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        // Start & stop voice recording with supportsNativeAudio: true
        await container
            .read(composerProvider.notifier)
            .toggleVoiceRecording(supportsNativeAudio: true);
        await tester.pump();
        await container
            .read(composerProvider.notifier)
            .toggleVoiceRecording(supportsNativeAudio: true);
        await tester.pump();

        // Verify the Native Audio notice banner is rendered even though isFromSpeechToText is false
        expect(
          find.byKey(const ValueKey<String>('stt_system_notice_banner')),
          findsOneWidget,
        );
        expect(
          find.textContaining('Native Audio + Transcript:'),
          findsOneWidget,
        );

        // Tap Send button with empty text field (audio-only native multimodal turn)
        await tester.tap(
          find.byKey(const Key('composer_send_multimodal_button')),
        );
        await tester.pump();

        expect(capturedPrompt, isNotNull);
        expect(
          capturedPrompt,
          isNot(contains(ComposerState.speechToTextSystemTag)),
        );
        expect(capturedInputWasMic, isTrue);
      },
    );
  });
}
