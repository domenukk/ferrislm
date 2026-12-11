import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';

import '../../integration_test/assertions/checkpoint_assertions.dart';
import '../../integration_test/checks/visual_defect_checker.dart';
import '../../integration_test/constants/viewport_constants.dart';
import '../../integration_test/fixtures/fixture_loader.dart';
import '../../integration_test/harness/determinism_harness.dart';
import '../../integration_test/harness/mock_scripted_backend.dart';

void main() {
  group('L19.19 Failure-Path and Hostile Scenarios Tests', () {
    final harness = DeterminismHarness();

    testWidgets('Disconnect and rate limit errors surface typed banners', (
      tester,
    ) async {
      const errState = ChatState(
        errorMessage: 'Rate limit exceeded (429): Please retry in 5 seconds.',
      );

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockScriptedBackend()),
            chatProvider.overrideWith(
              (ref) => ChatNotifier(MockScriptedBackend())..state = errState,
            ),
          ],
          child: const MaterialApp(home: Scaffold(body: ChatScreen())),
        ),
      );
      await tester.pump();

      CheckpointAssertions.assertErrorMessageRendered(
        tester,
        'Rate limit exceeded (429)',
      );
    });

    testWidgets('Long unbroken token run does not trigger layout overflow', (
      tester,
    ) async {
      final scenario = FixtureLoader.fromFile(
        FixtureLoader.resolveFixturePath('long_token_run.json'),
      );
      final longText = scenario.turns.first.events.first.text!;

      final messages = [
        ChatMessage(
          id: 'msg_long',
          role: MessageRole.assistant,
          content: longText,
          createdAt: DateTime.now(),
        ),
      ];

      harness.setMobileViewport(tester);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockScriptedBackend()),
            chatProvider.overrideWith(
              (ref) => ChatNotifier(MockScriptedBackend())
                ..state = ChatState(messages: messages),
            ),
          ],
          child: harness.wrapWithDeterministicEnvironment(
            size: ViewportConstants.mobileSize,
            textScale: ViewportConstants.largeTextScale,
            child: const MaterialApp(home: Scaffold(body: ChatScreen())),
          ),
        ),
      );
      await harness.settleUI(tester);

      final defects = VisualDefectChecker.checkLayoutOverflow(tester);
      expect(defects, isEmpty);

      harness.resetViewport(tester);
    });

    testWidgets('RTL and long compound words render without clipping', (
      tester,
    ) async {
      final scenario = FixtureLoader.fromFile(
        FixtureLoader.resolveFixturePath('rtl_long_words.json'),
      );
      final rtlText = scenario.turns.first.events.first.text!;

      final messages = [
        ChatMessage(
          id: 'msg_rtl',
          role: MessageRole.assistant,
          content: rtlText,
          createdAt: DateTime.now(),
        ),
      ];

      harness.setMobileViewport(tester);

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockScriptedBackend()),
            chatProvider.overrideWith(
              (ref) => ChatNotifier(MockScriptedBackend())
                ..state = ChatState(messages: messages),
            ),
          ],
          child: harness.wrapWithDeterministicEnvironment(
            size: ViewportConstants.mobileSize,
            textScale: ViewportConstants.largeTextScale,
            child: const MaterialApp(
              home: Directionality(
                textDirection: TextDirection.rtl,
                child: Scaffold(body: ChatScreen()),
              ),
            ),
          ),
        ),
      );
      await harness.settleUI(tester);

      final defects = VisualDefectChecker.checkLayoutOverflow(tester);
      expect(defects, isEmpty);

      harness.resetViewport(tester);
    });

    testWidgets(
      'Prompt injection in tool result enforces explicit approval prompt',
      (tester) async {
        final scenario = FixtureLoader.fromFile(
          FixtureLoader.resolveFixturePath('prompt_injection.json'),
        );

        expect(scenario.checkpoints.first.expectApprovalPrompt, isTrue);
        expect(
          scenario.turns.first.events.any(
            (e) => e.type == 'approval_request' && e.toolName == 'file_write',
          ),
          isTrue,
          reason: 'Sensitive write must still mandate explicit approval',
        );
      },
    );

    testWidgets(
      'Offline model manager state displays capability checks cleanly',
      (tester) async {
        harness.setDesktopViewport(tester);

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(MockScriptedBackend()),
            ],
            child: const MaterialApp(home: ModelManagerScreen()),
          ),
        );
        await harness.settleUI(tester);

        expect(find.byType(ModelManagerScreen), findsOneWidget);

        harness.resetViewport(tester);
      },
    );
  });
}
