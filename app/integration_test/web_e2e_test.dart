import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/constants/composer_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/worker_protocol_generated.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';

import 'harness/determinism_harness.dart';

const String _kWebE2eModelRepoId = 'test-org/tiny-flm';
const int _kWebE2eModelTotalBytes = 54589;
const int _kWebE2eModelVerifiedFiles = 4;
const String _kWebE2ePrompt = 'Hello Web E2E';
const String _kWebE2eReply = 'Hello from WebGPU worker integration test.';
const String _kWebE2eFinishReasonStop = 'stop';
const String _kWireFieldRequestId = 'request_id';
const String _kWireFieldText = 'text';
const Size _kWebE2eViewportSize = Size(1280, 800);
const int _kMaxStartupPumpTicks = 200;
const Duration _kStartupPumpStep = Duration(milliseconds: 50);

InMemoryWorkerRpcTransport _createWebE2eWorkerTransport() {
  return InMemoryWorkerRpcTransport(
    onRequest: (
      Map<String, dynamic> request,
      void Function(Map<String, dynamic> response) emit,
    ) {
      final Object? rawType = request[kWorkerProtocolTypeKey];
      if (rawType is! String) {
        return;
      }
      final int requestId =
          (request[_kWireFieldRequestId] as num?)?.toInt() ?? 0;
      if (rawType == WorkerRequestWireType.probe.wireName) {
        Future<void>.microtask(() {
          emit(
            const WorkerResponseMessage.probeResult(
              WorkerCapabilityProbeStatus.supported(),
            ).toJson(),
          );
        });
        return;
      }
      if (rawType == WorkerRequestWireType.listCachedOpfsModels.wireName) {
        Future<void>.microtask(() {
          emit(
            const WorkerResponseMessage.cachedModelsList(
              requestId: 0,
              models: <WorkerOpfsCachedModelEntry>[
                WorkerOpfsCachedModelEntry(
                  repoId: _kWebE2eModelRepoId,
                  totalBytes: _kWebE2eModelTotalBytes,
                  verifiedFiles: _kWebE2eModelVerifiedFiles,
                ),
              ],
            ).toJson()
              ..[_kWireFieldRequestId] = requestId,
          );
        });
        return;
      }
      if (rawType == WorkerRequestWireType.initialize.wireName) {
        Future<void>.microtask(() {
          emit(const WorkerResponseMessage.initResult(success: true).toJson());
        });
        return;
      }
      if (rawType == WorkerRequestWireType.generate.wireName) {
        Future<void>.microtask(() {
          emit(
            WorkerResponseMessage.tokenChunk(
              requestId: requestId,
              text: _kWebE2eReply,
              isReasoning: false,
            ).toJson(),
          );
          emit(
            WorkerResponseMessage.finish(
              requestId: requestId,
              reason: _kWebE2eFinishReasonStop,
            ).toJson(),
          );
        });
        return;
      }
      if (rawType == WorkerRequestWireType.renderMarkdown.wireName) {
        final String markdown = (request[_kWireFieldText] as String?) ?? '';
        Future<void>.microtask(() {
          emit(
            WorkerResponseMessage.markdownDocument(
              requestId: requestId,
              documentJson: <String, dynamic>{
                'blocks': <Map<String, dynamic>>[
                  <String, dynamic>{
                    'type': 'paragraph',
                    'inlines': <Map<String, dynamic>>[
                      <String, dynamic>{'type': 'text', 'text': markdown},
                    ],
                  },
                ],
              },
            ).toJson(),
          );
        });
      }
    },
  );
}

/// Web E2E integration test suite for Flm / ferrisLM (docs/design/application_surface.md §20.1 Level F, TODO L19.4).
void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  group('L19.4 Web E2E Suite', () {
    final DeterminismHarness harness = DeterminismHarness();

    testWidgets('web app renders initial view and processes prompt stream', (
      WidgetTester tester,
    ) async {
      final InMemoryWorkerRpcTransport transport =
          _createWebE2eWorkerTransport();
      final WebGpuWorkerBackendService backend = WebGpuWorkerBackendService(
        transport: transport,
        storage: <String, Object?>{},
        defaultModelId: _kWebE2eModelRepoId,
        enableOpfsChatStore: false,
      )..selectVerifiedModel(
          _kWebE2eModelRepoId,
          sizeBytes: _kWebE2eModelTotalBytes,
        );
      addTearDown(backend.dispose);
      addTearDown(transport.dispose);

      harness.configureViewport(
        tester,
        size: _kWebE2eViewportSize,
        textScale: 1.0,
      );

      final Widget rootWidget = ProviderScope(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(backend),
          webGpuWorkerBackendServiceProvider.overrideWithValue(backend),
          webWorkerRpcTransportProvider.overrideWithValue(transport),
        ],
        child: const FlmApp(),
      );

      await tester.pumpWidget(rootWidget);
      await tester.pumpAndSettle();

      expect(find.byType(ChatScreen), findsOneWidget);
      expect(find.text(StringConstants.appTitle), findsWidgets);

      final ProviderContainer container = ProviderScope.containerOf(
        tester.element(find.byType(ChatScreen)),
      );
      for (int tick = 0; tick < _kMaxStartupPumpTicks; tick++) {
        if (container.read(modelManagerProvider).hasActiveModel) {
          break;
        }
        await tester.pump(_kStartupPumpStep);
      }
      expect(
        container.read(modelManagerProvider).hasActiveModel,
        isTrue,
        reason:
            'Timed out waiting for WebGpuWorkerBackendService catalogue refresh',
      );

      final Finder composerFinder = find.byType(ChatComposer);
      expect(composerFinder, findsOneWidget);

      final Finder textFieldFinder =
          find.byKey(const Key(ComposerConstants.textFieldKey));
      expect(textFieldFinder, findsOneWidget);

      if (!tester.testTextInput.isRegistered) {
        tester.testTextInput.register();
        addTearDown(tester.testTextInput.unregister);
      }
      await tester.tap(textFieldFinder);
      await tester.pump();
      await tester.enterText(textFieldFinder, _kWebE2ePrompt);
      await harness.settleUI(tester);
      expect(
        container.read(composerProvider).text,
        _kWebE2ePrompt,
        reason: 'Composer text did not update after enterText on web harness',
      );

      final Finder sendButtonFinder =
          find.byKey(const Key(ComposerConstants.submitButtonKey));
      expect(sendButtonFinder, findsOneWidget);
      await tester.ensureVisible(sendButtonFinder);
      await tester.tap(sendButtonFinder);
      for (int tick = 0; tick < _kMaxStartupPumpTicks; tick++) {
        await tester.pump(_kStartupPumpStep);
        final bool hasGenerate = transport.sentRequests.any(
          (Map<String, dynamic> req) =>
              req[kWorkerProtocolTypeKey] ==
              WorkerRequestWireType.generate.wireName,
        );
        final bool hasReply = container.read(chatProvider).messages.any(
              (m) => m.content.contains(_kWebE2eReply),
            );
        if (backend.conversations.isNotEmpty && hasGenerate && hasReply) {
          break;
        }
      }
      await tester.pumpAndSettle();

      final ComposerState composerAfterTap = container.read(composerProvider);
      final ChatState chatAfterTap = container.read(chatProvider);
      final ModelManagerState modelAfterTap = container.read(
        modelManagerProvider,
      );
      expect(
        backend.conversations,
        isNotEmpty,
        reason:
            'composerText=${composerAfterTap.text} canSubmit=${composerAfterTap.canSubmit} '
            'activeModel=${modelAfterTap.activeModelId} hasActive=${modelAfterTap.hasActiveModel} '
            'chatConv=${chatAfterTap.conversationId} chatErr=${chatAfterTap.errorMessage} '
            'sentTypes=${transport.sentRequests.map((Map<String, dynamic> r) => r[kWorkerProtocolTypeKey]).toList()}',
      );
      expect(
        transport.sentRequests.any(
          (Map<String, dynamic> req) =>
              req[kWorkerProtocolTypeKey] ==
              WorkerRequestWireType.generate.wireName,
        ),
        isTrue,
      );
      expect(find.textContaining(_kWebE2ePrompt), findsWidgets);
      expect(
        chatAfterTap.messages.any((m) => m.content.contains(_kWebE2eReply)),
        isTrue,
        reason: 'Expected streamed worker reply in chat state',
      );
    });
  });
}
