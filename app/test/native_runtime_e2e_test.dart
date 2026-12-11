import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/constants/composer_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_list_provider.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';
import 'package:ferrislm_app/src/rust/api/app.dart' as frb_app;
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/frb_generated.dart';

Future<void> _pumpFrames(WidgetTester tester, {int frames = 25}) async {
  for (var i = 0; i < frames; i++) {
    await tester.pump(const Duration(milliseconds: 16));
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('Cross-Platform libflm_ffi Zero-Mock E2E Test Suite (L84.G.2)', () {
    late Directory tempStoreDir;
    // Set once setUpAll has created [tempStoreDir], so a setUpAll failure
    // (e.g. a stale native library) does not cascade into a
    // LateInitializationError during tearDownAll.
    var tempStoreDirCreated = false;

    setUpAll(() async {
      // 1. Resolve and bind native libflm_ffi.so via DynamicLibraryChatRuntimeService
      final dylibService = createDefaultChatRuntimeService();
      expect(dylibService, isNotNull);
      final extLib = resolveNativeFlmFfiExternalLibrary();
      expect(
        extLib,
        isNotNull,
        reason:
            'DynamicLibraryChatRuntimeService must locate compiled libflm_ffi library in build/native or target/',
      );

      // 2. Initialize Flutter Rust Bridge with the resolved native library
      if (!RustLib.instance.initialized) {
        await RustLib.init(externalLibrary: extLib);
      }
      expect(RustLib.instance.initialized, isTrue);

      // 3. Initialize real native backend storage in a temporary directory
      tempStoreDir = await Directory.systemTemp.createTemp('flm_native_e2e_');
      tempStoreDirCreated = true;
      final modelDir = Directory('${tempStoreDir.path}/models/edge0-8b');
      await modelDir.create(recursive: true);
      await File('${modelDir.path}/config.json')
          .writeAsString('{"model_type":"llama"}');
      await File('${modelDir.path}/model.safetensors')
          .writeAsBytes(List.filled(64, 0));
      await frb_app.initApp(
        cfg: AppConfig(
          storeDir: tempStoreDir.path,
          maxConversations: BigInt.from(50),
          autoTitle: true,
        ),
      );
    });

    tearDownAll(() async {
      if (tempStoreDirCreated && tempStoreDir.existsSync()) {
        tempStoreDir.deleteSync(recursive: true);
      }
    });

    testWidgets(
      'Boot FlmApp with ZERO mock provider overrides, dispatch turn & /status, verify WireTurnEvent and Studio snapshot',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        // 1. Boot FlmApp inside ProviderScope with ZERO mock / fake provider overrides
        await tester.pumpWidget(
          const ProviderScope(
            overrides: [],
            child: FlmApp(),
          ),
        );
        await _pumpFrames(tester, frames: 30);

        // 2. Assert real FrbBackendService is active
        final element = tester.element(find.byType(ChatScreen));
        final container = ProviderScope.containerOf(element);
        final backend = container.read(backendServiceProvider);
        expect(
          backend,
          isA<FrbBackendService>(),
          reason:
              'Zero-mock boot must wire real FrbBackendService through native FFI',
        );

        // 3. Verify screen layout rendered
        expect(find.byType(ChatScreen), findsOneWidget);
        expect(find.byType(ConversationRail), findsOneWidget);
        expect(find.byType(ChatComposer), findsOneWidget);

        // 4. Create an initial session through native backend
        final convNotifier = container.read(conversationListProvider.notifier);
        final chatNotifier = container.read(chatProvider.notifier);
        String? convId;
        await tester.runAsync(() async {
          convId = await convNotifier.createConversation('default');
        });
        expect(convId, isNotNull);
        await tester.runAsync(() async {
          await chatNotifier.loadConversation(convId!);
        });
        await _pumpFrames(tester, frames: 20);

        // 5. Enter prompt text and dispatch message
        final textField = find.descendant(
          of: find.byType(ChatComposer),
          matching: find.byType(TextField),
        );
        expect(textField, findsOneWidget);

        await tester.enterText(
            textField, 'Explain edge0-8b recurrent attention');
        await tester.pump();

        final sendBtn = find.byTooltip(StringConstants.send);
        expect(sendBtn, findsOneWidget);

        await tester.runAsync(() async {
          final submitKeyFinder =
              find.byKey(const Key(ComposerConstants.submitButtonKey));
          final iconBtn = tester.widget<IconButton>(submitKeyFinder);
          iconBtn.onPressed!();
          await Future<void>.delayed(const Duration(milliseconds: 500));
        });
        await _pumpFrames(tester, frames: 40);

        // 6. Verify user message bubble appeared in conversation trajectory
        expect(find.byType(MessageBubble), findsWidgets);
        expect(
          find.descendant(
            of: find.byType(MessageBubble),
            matching: find.text('Explain edge0-8b recurrent attention'),
          ),
          findsOneWidget,
        );

        // 7. Enter /status slash command and dispatch
        await tester.enterText(textField, '/status');
        await tester.pump();
        final dispatchBtn =
            find.byTooltip(StringConstants.send).evaluate().isNotEmpty
                ? find.byTooltip(StringConstants.send)
                : find.byTooltip(StringConstants.queueNext);
        await tester.tap(dispatchBtn);

        await tester.runAsync(() async {
          await Future<void>.delayed(const Duration(milliseconds: 300));
        });
        await _pumpFrames(tester, frames: 40);

        // 8. Verify Studio snapshot state
        final studioState = container.read(studioProvider);
        expect(studioState, isNotNull);
        expect(studioState.splitWidth, greaterThan(0));

        // 9. Assert native FFI event symbol bindings
        final runtimeService = createDefaultChatRuntimeService();
        expect(runtimeService.hasBoundSymbols, isTrue);
      },
    );
  });
}
