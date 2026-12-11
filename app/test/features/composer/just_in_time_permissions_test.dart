import 'package:ferrislm_app/src/core/services/attachment_file_picker.dart';
import 'package:ferrislm_app/src/core/services/attachment_store_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/runtime_permission_service.dart';
import 'package:ferrislm_app/src/core/services/runtime_permission_service_io.dart';
import 'package:ferrislm_app/src/core/services/voice_dictation_service.dart';
import 'package:ferrislm_app/src/core/utils/file_ingestion_helper.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/permissions_onboarding_panel.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

final Uint8List _fixtureAudioBytes = Uint8List.fromList(
  List<int>.generate(64, (int i) => i),
);

final Uint8List _fixtureVideoBytes = Uint8List.fromList(
  List<int>.generate(96, (int i) => (i * 5) & 0xff),
);

class _FakeAttachmentFilePicker implements AttachmentFilePicker {
  final List<AttachmentPickKind> requests = <AttachmentPickKind>[];

  @override
  Future<AttachmentPickOutcome> pick(AttachmentPickKind kind) async {
    requests.add(kind);
    return switch (kind) {
      AttachmentPickKind.audio => AttachmentPicked(
          PickedAttachmentFile(
            name: 'picked_clip.wav',
            bytes: _fixtureAudioBytes,
          ),
        ),
      AttachmentPickKind.image => AttachmentPicked(
          PickedAttachmentFile(
            name: 'picked_photo.png',
            bytes: AttachmentStoreService.buildValidPreviewPng(),
          ),
        ),
      AttachmentPickKind.cameraPhoto => AttachmentPicked(
          PickedAttachmentFile(
            name: 'camera_capture.jpg',
            bytes: AttachmentStoreService.buildValidPreviewPng(),
          ),
        ),
      AttachmentPickKind.video => AttachmentPicked(
          PickedAttachmentFile(
            name: 'picked_clip.mp4',
            bytes: _fixtureVideoBytes,
          ),
        ),
      AttachmentPickKind.cameraVideo => AttachmentPicked(
          PickedAttachmentFile(
            name: 'camera_recording.webm',
            bytes: _fixtureVideoBytes,
          ),
        ),
    };
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group(
      'Just-In-Time (JIT) Runtime Permissions across Android, iOS, Desktop Browser & Android Mobile Browser',
      () {
    setUp(() {
      VoiceDictationService.debugSimulatedTranscript =
          'JIT voice dictation transcript';
      VoiceDictationService.debugSimulatedAudioAttachment =
          FileIngestionHelper.createAudioAttachment(
        filename: 'jit_dictation.wav',
        audioBytes: _fixtureAudioBytes,
      );
    });

    tearDown(() {
      VoiceDictationService.debugSimulatedTranscript = null;
      VoiceDictationService.debugSimulatedAudioAttachment = null;
    });

    testWidgets(
        'Android Native: zero permissions requested at cold start; Microphone, Camera Photo, Camera Video & Media Library ask JIT and handle grant/denial',
        (WidgetTester tester) async {
      final List<MethodCall> channelCalls = <MethodCall>[];
      final Map<String, String> grantResponses = <String, String>{
        'microphone': 'granted',
        'camera': 'granted',
        'camera_with_microphone': 'denied',
        'photo_library': 'granted',
      };

      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(runtimePermissionChannel,
              (MethodCall call) async {
        channelCalls.add(call);
        final Map<Object?, Object?> args =
            (call.arguments as Map<Object?, Object?>?) ?? <Object?, Object?>{};
        final String kind = (args['kind'] as String?) ?? '';
        final String status = grantResponses[kind] ?? 'granted';
        return <String, Object?>{
          'kind': kind,
          'status': status,
          'surface': 'android',
          'message': status == 'granted'
              ? null
              : 'Android permission denied for $kind',
        };
      });
      addTearDown(() {
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(runtimePermissionChannel, null);
      });

      final _FakeAttachmentFilePicker fakePicker = _FakeAttachmentFilePicker();
      const IoRuntimePermissionService androidPermService =
          IoRuntimePermissionService(
        platformOverride: TargetPlatform.android,
      );

      final ProviderContainer container = ProviderContainer(
        overrides: [
          backendServiceProvider
              .overrideWithValue(MockBackendService.instant()),
          attachmentFilePickerProvider.overrideWithValue(fakePicker),
          runtimePermissionServiceProvider
              .overrideWithValue(androidPermService),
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
                totalContextTokens: 120,
                onSubmit: (_) {},
                onStop: () {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // 1. Verify NO permissions were requested at startup / mount time.
      expect(channelCalls, isEmpty);

      // 2. Tap Microphone button -> requests android.permission.RECORD_AUDIO JIT.
      await tester.tap(
        find.byKey(const ValueKey<String>('composer_voice_input_button')),
      );
      await tester.pumpAndSettle();

      expect(channelCalls, hasLength(1));
      expect(channelCalls.last.method, equals('requestPermission'));
      expect(
        (channelCalls.last.arguments as Map<Object?, Object?>)['kind'],
        equals('microphone'),
      );
      expect(
        (channelCalls.last.arguments
            as Map<Object?, Object?>)['androidPermissions'],
        equals(<String>['android.permission.RECORD_AUDIO']),
      );

      expect(container.read(composerProvider).isRecordingVoice, isTrue);
      expect(
        container.read(settingsProvider).microphonePermissionGranted,
        isTrue,
      );

      // Stop recording and clear transcript so leading actions remain unfolded
      await tester.tap(
        find.byKey(const ValueKey<String>('composer_voice_input_button')),
      );
      await tester.pumpAndSettle();
      container.read(composerProvider.notifier).clear();
      await tester.pumpAndSettle();

      // 3. Tap Attachment (+) -> Take a Photo (Camera) -> requests android.permission.CAMERA JIT.
      await tester.tap(
        find.byKey(const ValueKey<String>('composer_attach_file_button')),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('attach_camera_photo_tile')));
      await tester.pumpAndSettle();

      expect(channelCalls, hasLength(2));
      expect(
        (channelCalls.last.arguments as Map<Object?, Object?>)['kind'],
        equals('camera'),
      );
      expect(
        (channelCalls.last.arguments
            as Map<Object?, Object?>)['androidPermissions'],
        equals(<String>['android.permission.CAMERA']),
      );
      expect(fakePicker.requests, contains(AttachmentPickKind.cameraPhoto));
      expect(
        container.read(composerProvider).attachments.any((a) => a.isImage),
        isTrue,
      );

      // 4. Tap Attachment (+) -> Record Video (Camera) when denied -> requests CAMERA + RECORD_AUDIO,
      //    does NOT open picker, and displays error banner.
      await tester.tap(
        find.byKey(const ValueKey<String>('composer_attach_file_button')),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('attach_camera_video_tile')));
      await tester.pumpAndSettle();

      expect(channelCalls, hasLength(3));
      expect(
        (channelCalls.last.arguments as Map<Object?, Object?>)['kind'],
        equals('camera_with_microphone'),
      );
      expect(
        (channelCalls.last.arguments
            as Map<Object?, Object?>)['androidPermissions'],
        equals(<String>[
          'android.permission.CAMERA',
          'android.permission.RECORD_AUDIO',
        ]),
      );
      expect(
        fakePicker.requests,
        isNot(contains(AttachmentPickKind.cameraVideo)),
      );
      expect(
        container.read(composerProvider).errorMessage,
        contains('Android permission denied for camera_with_microphone'),
      );
    });

    testWidgets(
        'iOS Native: requests AVAudioSession, AVCaptureDevice, PHPhotoLibrary & UNUserNotificationCenter JIT',
        (WidgetTester tester) async {
      final List<MethodCall> iosCalls = <MethodCall>[];
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(runtimePermissionChannel,
              (MethodCall call) async {
        iosCalls.add(call);
        final Map<Object?, Object?> args =
            (call.arguments as Map<Object?, Object?>?) ?? <Object?, Object?>{};
        return <String, Object?>{
          'kind': args['kind'],
          'status': 'granted',
          'surface': 'ios',
        };
      });
      addTearDown(() {
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(runtimePermissionChannel, null);
      });

      const IoRuntimePermissionService iosPermService =
          IoRuntimePermissionService(
        platformOverride: TargetPlatform.iOS,
      );

      final ProviderContainer container = ProviderContainer(
        overrides: [
          backendServiceProvider
              .overrideWithValue(MockBackendService.instant()),
          runtimePermissionServiceProvider.overrideWithValue(iosPermService),
        ],
      );
      addTearDown(container.dispose);

      // Start from strict read-only posture so clicking Recommended triggers the transition
      await container
          .read(settingsProvider.notifier)
          .applyStrictReadOnlyPermissions();

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: PermissionsOnboardingPanel(),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(iosCalls, isEmpty);

      // Click "Recommended" posture chip in PermissionsOnboardingPanel -> triggers JIT microphone & notifications on iOS.
      await tester.tap(
        find.byKey(const Key('onboarding_posture_recommendedBalanced')),
      );
      await tester.pumpAndSettle();

      expect(iosCalls, hasLength(2));
      expect(
        (iosCalls[0].arguments as Map<Object?, Object?>)['iosPermissionKey'],
        equals('microphone'),
      );
      expect(
        (iosCalls[1].arguments as Map<Object?, Object?>)['iosPermissionKey'],
        equals('notifications'),
      );

      expect(
        container.read(settingsProvider).microphonePermissionGranted,
        isTrue,
      );
      expect(
        container.read(settingsProvider).backgroundServicePermissionGranted,
        isTrue,
      );
    });

    testWidgets(
        'Web Browser (Unified W3C surface across all desktop & mobile browsers): getUserMedia soft facingMode constraint + denial handling',
        (WidgetTester tester) async {
      final SimulatedBrowserRuntimePermissionService browserPerms =
          SimulatedBrowserRuntimePermissionService();
      final _FakeAttachmentFilePicker fakePicker = _FakeAttachmentFilePicker();

      final ProviderContainer container = ProviderContainer(
        overrides: [
          backendServiceProvider
              .overrideWithValue(MockBackendService.instant()),
          attachmentFilePickerProvider.overrideWithValue(fakePicker),
          runtimePermissionServiceProvider.overrideWithValue(browserPerms),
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
                totalContextTokens: 120,
                onSubmit: (_) {},
                onStop: () {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Zero browser prompts before user interaction
      expect(browserPerms.promptCalls, isEmpty);

      // 1. Browser Voice Dictation -> getUserMedia({audio: true})
      await tester.tap(
        find.byKey(const ValueKey<String>('composer_voice_input_button')),
      );
      await tester.pumpAndSettle();
      expect(browserPerms.promptCalls, hasLength(1));
      expect(
        browserPerms.promptCalls.last.surface,
        equals(RuntimePermissionSurface.browser),
      );
      expect(
        browserPerms.promptCalls.last.mediaConstraints,
        equals(<String, Object?>{'audio': true}),
      );
      // Stop dictation and clear transcript so leading actions remain unfolded
      await tester.tap(
        find.byKey(const ValueKey<String>('composer_voice_input_button')),
      );
      await tester.pumpAndSettle();
      container.read(composerProvider.notifier).clear();
      await tester.pumpAndSettle();

      // 2. Browser Take a Photo (Camera) -> getUserMedia({video: {facingMode: {ideal: 'environment'}}})
      await tester.tap(
        find.byKey(const ValueKey<String>('composer_attach_file_button')),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('attach_camera_photo_tile')));
      await tester.pumpAndSettle();

      expect(browserPerms.promptCalls, hasLength(2));
      final BrowserPermissionPromptCall photoCall =
          browserPerms.promptCalls.last;
      expect(photoCall.kind, equals(RuntimePermissionKind.camera));
      expect(
        photoCall.surface,
        equals(RuntimePermissionSurface.browser),
      );
      expect(
        photoCall.mediaConstraints,
        equals(<String, Object?>{
          'video': <String, Object?>{
            'facingMode': <String, Object?>{'ideal': 'environment'},
          },
        }),
      );
      expect(photoCall.htmlInputAccept, equals('image/*'));
      expect(photoCall.htmlInputCapture, equals('environment'));
      expect(fakePicker.requests, contains(AttachmentPickKind.cameraPhoto));

      // 3. Browser Record Video (Camera) -> getUserMedia({video: {facingMode: {ideal: 'environment'}}, audio: true})
      await tester.tap(
        find.byKey(const ValueKey<String>('composer_attach_file_button')),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('attach_camera_video_tile')));
      await tester.pumpAndSettle();

      expect(browserPerms.promptCalls, hasLength(3));
      final BrowserPermissionPromptCall videoCall =
          browserPerms.promptCalls.last;
      expect(
        videoCall.kind,
        equals(RuntimePermissionKind.cameraWithMicrophone),
      );
      expect(
        videoCall.mediaConstraints,
        equals(<String, Object?>{
          'video': <String, Object?>{
            'facingMode': <String, Object?>{'ideal': 'environment'},
          },
          'audio': true,
        }),
      );
      expect(videoCall.htmlInputAccept, equals('video/*'));
      expect(videoCall.htmlInputCapture, equals('environment'));
      expect(fakePicker.requests, contains(AttachmentPickKind.cameraVideo));

      // 4. Simulate Browser site-settings permission denial for Microphone
      browserPerms.setGrantStatus(
        RuntimePermissionKind.microphone,
        RuntimePermissionGrantStatus.denied,
      );
      await tester.tap(
        find.byKey(const ValueKey<String>('composer_voice_input_button')),
      );
      await tester.pumpAndSettle();

      expect(container.read(composerProvider).isRecordingVoice, isFalse);
      expect(
        container.read(composerProvider).errorMessage,
        contains('access denied in browser'),
      );
    });
  });
}
