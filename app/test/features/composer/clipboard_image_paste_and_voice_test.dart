import 'package:ferrislm_app/src/core/services/attachment_store_service.dart';
import 'package:ferrislm_app/src/core/services/runtime_permission_service.dart';
import 'package:ferrislm_app/src/core/services/voice_dictation_service.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/presentation/multimodal_attachment_sheet.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/platform/clipboard_service.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_approval_request.dart';
import 'package:ferrislm_app/src/features/tool/presentation/approval_bar.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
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

void main() {
  final Uint8List samplePngBytes = Uint8List.fromList(<int>[
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, // PNG signature
    0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
    0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4,
    0x89,
  ]);

  tearDown(() {
    PlatformClipboardService.debugClipboardImageBytes = null;
    VoiceDictationService.debugSimulatedTranscript = null;
    VoiceDictationService.debugSimulatedAudioAttachment = null;
  });

  testWidgets('Ctrl+V pastes clipboard image into ChatComposer and stores blob',
      (WidgetTester tester) async {
    PlatformClipboardService.debugClipboardImageBytes = samplePngBytes;

    late WidgetRef capturedRef;
    await tester.pumpWidget(
      ProviderScope(
        overrides: <Override>[
          runtimePermissionServiceProvider
              .overrideWithValue(const _GrantedPermissionService()),
        ],
        child: MaterialApp(
          home: Scaffold(
            body: Consumer(
              builder: (BuildContext context, WidgetRef ref, Widget? _) {
                capturedRef = ref;
                return ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 0,
                  onSubmit: (_) {},
                  onStop: () {},
                );
              },
            ),
          ),
        ),
      ),
    );
    await tester.pump();

    final Finder textField = find.byType(TextField);
    expect(textField, findsOneWidget);
    await tester.tap(textField);
    await tester.pump();

    await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
    await tester.sendKeyDownEvent(LogicalKeyboardKey.keyV);
    await tester.sendKeyUpEvent(LogicalKeyboardKey.keyV);
    await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
    await tester.pump();

    final attachments = capturedRef.read(composerProvider).attachments;
    expect(attachments.length, 1);
    expect(attachments.first.mimeType, 'image/png');
    expect(attachments.first.contentHash.length, 64);

    final storedBytes =
        AttachmentStoreService.instance.tryGetBytesFor(attachments.first);
    expect(storedBytes, isNotNull);
    expect(storedBytes, equals(samplePngBytes));
  });

  testWidgets(
      'MultimodalAttachmentSheet Paste Image from Clipboard tile attaches PNG',
      (WidgetTester tester) async {
    PlatformClipboardService.debugClipboardImageBytes = samplePngBytes;

    final container = ProviderContainer(
      overrides: <Override>[
        runtimePermissionServiceProvider
            .overrideWithValue(const _GrantedPermissionService()),
      ],
    );
    addTearDown(container.dispose);

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: const MaterialApp(
          home: Scaffold(
            body: MultimodalAttachmentSheet(),
          ),
        ),
      ),
    );
    await tester.pump();

    final Finder pasteTile =
        find.byKey(const ValueKey<String>('paste_clipboard_image_tile'));
    expect(pasteTile, findsOneWidget);
    await tester.tap(pasteTile);
    await tester.pumpAndSettle();

    final attachments = container.read(composerProvider).attachments;
    expect(attachments.length, 1);
    expect(attachments.first.mimeType, 'image/png');
    expect(
      AttachmentStoreService.instance.tryGetBytesFor(attachments.first),
      equals(samplePngBytes),
    );
  });

  testWidgets(
      'Voice recording stopVoiceRecordingAndAttachWav stores valid RIFF WAV with 64-hex SHA-256',
      (WidgetTester tester) async {
    VoiceDictationService.debugSimulatedTranscript = 'Hello multimodal world';

    late WidgetRef capturedRef;
    await tester.pumpWidget(
      ProviderScope(
        overrides: <Override>[
          runtimePermissionServiceProvider
              .overrideWithValue(const _GrantedPermissionService()),
        ],
        child: MaterialApp(
          home: Scaffold(
            body: Consumer(
              builder: (BuildContext context, WidgetRef ref, Widget? _) {
                capturedRef = ref;
                return const SizedBox.shrink();
              },
            ),
          ),
        ),
      ),
    );
    await tester.pump();

    final notifier = capturedRef.read(composerProvider.notifier);
    await notifier.toggleVoiceRecording();
    expect(capturedRef.read(composerProvider).isRecordingVoice, isTrue);

    await notifier.stopVoiceRecordingAndAttachWav();
    final state = capturedRef.read(composerProvider);
    expect(state.isRecordingVoice, isFalse);
    expect(state.text, contains('Hello multimodal world'));
    expect(state.attachments.length, 1);
    final wavAtt = state.attachments.first;
    expect(wavAtt.mimeType, 'audio/wav');
    expect(RegExp(r'^[0-9a-f]{64}$').hasMatch(wavAtt.contentHash), isTrue);

    final wavBytes = AttachmentStoreService.instance.tryGetBytesFor(wavAtt);
    expect(wavBytes, isNotNull);
    expect(wavBytes!.sublist(0, 4), equals(<int>[0x52, 0x49, 0x46, 0x46]));
  });

  testWidgets('ApprovalBar granular scopes drawer handles Abort Script',
      (WidgetTester tester) async {
    ApprovalDecision? recordedDecision;
    const request = ToolApprovalRequest(
      id: 'req-shell-1',
      toolName: 'shell',
      formattedArgs: '{"command":"rm -rf build"}',
      provenanceTurnId: 'turn-1',
    );

    await tester.pumpWidget(
      ProviderScope(
        child: MaterialApp(
          home: Scaffold(
            body: ApprovalBar(
              request: request,
              onDecision: (ApprovalDecision dec) {
                recordedDecision = dec;
              },
            ),
          ),
        ),
      ),
    );
    await tester.pump();

    await tester.tap(find.byKey(const Key('toggle_granular_scopes_button')));
    await tester.pumpAndSettle();

    final Finder stopBtn = find.byKey(
      const Key('permission_popup_stop_python_script_shell_btn'),
    );
    await tester.ensureVisible(stopBtn);
    await tester.pumpAndSettle();
    await tester.tap(stopBtn);
    await tester.pumpAndSettle();

    expect(recordedDecision, ApprovalDecision.deny);
  });
}
