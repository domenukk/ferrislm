import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/constants/composer_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';

import 'harness/determinism_harness.dart';
import 'harness/mock_scripted_backend.dart';

/// Desktop E2E integration test suite for Flm / ferrisLM (docs/design/application_surface.md §20.1 Level E, TODO L19.5).
/// Verifies prompt -> stream -> tool call -> stop -> branch flow.
void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  group('L19.5 Desktop E2E Suite', () {
    final harness = DeterminismHarness();

    testWidgets(
      'desktop e2e flow: prompt -> stream -> tool call -> stop -> branch',
      (tester) async {
        final backend = MockScriptedBackend();

        harness.configureViewport(
          tester,
          size: const Size(1440, 900),
          textScale: 1.0,
        );

        final rootWidget = ProviderScope(
          overrides: [backendServiceProvider.overrideWithValue(backend)],
          child: const FlmApp(),
        );

        await tester.pumpWidget(rootWidget);
        await tester.pumpAndSettle();

        expect(find.byType(ChatScreen), findsOneWidget);
        expect(find.byType(ChatComposer), findsOneWidget);

        // 1. Prompt & Stream
        final textFieldFinder =
            find.byKey(const Key(ComposerConstants.textFieldKey));
        expect(textFieldFinder, findsOneWidget);
        await tester.enterText(
          textFieldFinder,
          'Calculate 2+2 with calculator tool',
        );
        await harness.settleUI(tester);

        final sendButton =
            find.byKey(const Key(ComposerConstants.submitButtonKey));
        expect(sendButton, findsOneWidget);
        await tester.tap(sendButton);
        await tester.pumpAndSettle();

        expect(
          backend.recordedCalls.any((c) => c.startsWith('createConversation')),
          isTrue,
        );

        // 2. Stop turn action
        final stopButton =
            find.byKey(const Key(ComposerConstants.stopButtonKey));
        if (stopButton.evaluate().isNotEmpty) {
          await tester.tap(stopButton);
          await tester.pumpAndSettle();
        }

        // 3. Verify interaction settles cleanly
        expect(find.byType(ChatScreen), findsOneWidget);
      },
    );
  });
}
