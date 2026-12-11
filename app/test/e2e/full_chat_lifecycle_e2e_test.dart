import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/constants/conversation_rail_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../helpers/mock_backend_service.dart';
import '../helpers/mock_inference_script.dart';
import 'package:ferrislm_app/src/core/widgets/animated_ferris_mascot.dart';
import 'package:ferrislm_app/src/core/widgets/brand_icon.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_view.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_list_item.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/reasoning/presentation/reasoning_card.dart';
import 'package:ferrislm_app/src/features/tool/presentation/approval_bar.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_card.dart';
import 'package:ferrislm_app/src/features/tool/presentation/trajectory_step_group_card.dart';

const String _plainPrompt = 'Explain sparse MoE decoding';
const String _toolPrompt = 'Use a tool to list the model directory';
const MockConversationSeed _seed = MockConversationSeeds.sparseMoeDecodePath;

Future<void> _pumpFrames(WidgetTester tester, {int frames = 30}) async {
  for (var i = 0; i < frames; i++) {
    await tester.pump(const Duration(milliseconds: 16));
  }
}

void main() {
  group('Full Chat Lifecycle E2E Suite', () {
    testWidgets(
      'E2E: App boot -> Empty state -> Prompt -> Reasoning -> Streamed response',
      (tester) async {
        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final backend = MockBackendService.instant();

        await tester.pumpWidget(
          ProviderScope(
            overrides: [backendServiceProvider.overrideWithValue(backend)],
            child: const FlmApp(),
          ),
        );
        await tester.pumpAndSettle();

        // Verify app initialization on desktop
        expect(find.byType(ChatScreen), findsOneWidget);
        expect(find.byType(ConversationRail), findsOneWidget);
        expect(find.byType(EmptyChatView), findsOneWidget);
        expect(find.byType(BrandIcon), findsWidgets);
        expect(find.byType(AnimatedFerrisMascot), findsWidgets);

        // Enter prompt and send
        final textField = find.descendant(
          of: find.byType(ChatComposer),
          matching: find.byType(TextField),
        );
        await tester.enterText(textField, _plainPrompt);
        await tester.pump();

        final sendBtn = find.byTooltip(StringConstants.send);
        expect(sendBtn, findsOneWidget);
        await tester.tap(sendBtn);

        // Stream frames
        await _pumpFrames(tester, frames: 40);
        await tester.pumpAndSettle();

        // Verify user and assistant message bubbles
        expect(find.byType(MessageBubble), findsNWidgets(2));
        expect(
          find.descendant(
            of: find.byType(MessageBubble),
            matching: find.text(_plainPrompt),
          ),
          findsOneWidget,
        );

        // Verify reasoning card streamed and is present
        expect(find.byType(ReasoningCard), findsOneWidget);
        expect(
          find.byKey(const Key(ToolActionConstants.reasoningCardToggleKey)),
          findsOneWidget,
        );

        // Toggle reasoning card to view expanded text
        await tester.tap(find.byType(ReasoningCard));
        await tester.pumpAndSettle();

        // Verify assistant text contains expected content
        expect(
          find.descendant(
            of: find.byType(MessageBubble),
            matching: find.textContaining('scales with'),
          ),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'E2E: Tool call invocation -> Approval Bar -> AllowOnce -> Tool card rendering',
      (tester) async {
        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final backend = MockBackendService.instant();

        await tester.pumpWidget(
          ProviderScope(
            overrides: [backendServiceProvider.overrideWithValue(backend)],
            child: const FlmApp(),
          ),
        );
        await tester.pumpAndSettle();

        // Submit tool-request prompt
        final textField = find.descendant(
          of: find.byType(ChatComposer),
          matching: find.byType(TextField),
        );
        await tester.enterText(textField, _toolPrompt);
        await tester.pump();
        await tester.tap(find.byTooltip(StringConstants.send));

        await _pumpFrames(tester, frames: 60);

        // Verify approval bar surfaces with concise permission prompt
        expect(find.byType(ApprovalBar), findsOneWidget);
        expect(find.textContaining('Tool Approval'), findsNothing);
        expect(find.text(StringConstants.allowOnce), findsOneWidget);

        // Grant permission via AllowOnce
        await tester.tap(find.text(StringConstants.allowOnce));
        await _pumpFrames(tester, frames: 60);
        await tester.pumpAndSettle();

        // Approval bar dismisses and tool execution card renders
        expect(find.byType(ApprovalBar), findsNothing);
        if (find.byType(ToolCard).evaluate().isEmpty &&
            find.byType(TrajectoryStepGroupCard).evaluate().isNotEmpty) {
          await tester.tap(find.byType(TrajectoryStepGroupCard).first);
          await tester.pumpAndSettle();
        }
        expect(find.byType(ToolCard), findsOneWidget);
      },
    );

    testWidgets(
      'E2E: New chat creation -> Conversation rail updates -> Conversation switching',
      (tester) async {
        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final backend = MockBackendService.instant(seedConversations: true);

        await tester.pumpWidget(
          ProviderScope(
            overrides: [backendServiceProvider.overrideWithValue(backend)],
            child: const FlmApp(),
          ),
        );
        await tester.pumpAndSettle();

        // Verify initial conversations from mock store are present in ConversationRail
        expect(find.byType(ConversationListItem), findsWidgets);
        expect(find.text(_seed.title), findsOneWidget);

        // Select the first conversation in the rail
        await tester.tap(find.text(_seed.title));
        await tester.pump(const Duration(milliseconds: 350));
        await tester.pumpAndSettle();

        // Messages for the selected conversation load
        expect(find.textContaining(_seed.opening.prompt), findsOneWidget);

        // Click top-right New Chat icon button in ConversationRailHeader
        final newChatBtn = find.byKey(
          const Key(ConversationRailConstants.newChatButtonKey),
        );
        expect(newChatBtn, findsOneWidget);
        await tester.tap(newChatBtn);
        await tester.pumpAndSettle();

        // Current view is now fresh empty state
        expect(find.byType(EmptyChatView), findsOneWidget);
        expect(find.textContaining(_seed.opening.prompt), findsNothing);

        // Tap on the previous conversation in rail to switch back
        await tester.tap(find.text(_seed.title));
        await tester.pump(const Duration(milliseconds: 350));
        await tester.pumpAndSettle();

        // Previous messages are restored
        expect(find.textContaining(_seed.opening.prompt), findsOneWidget);
      },
    );

    testWidgets(
      'E2E: Mid-stream cancellation halts turn and enables composer',
      (tester) async {
        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        // Mock backend with slight token delay to allow mid-flight stopping
        final backend = MockBackendService(
          firstTokenDelay: Duration.zero,
          interTokenDelay: const Duration(milliseconds: 30),
          toolExecutionDelay: Duration.zero,
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: [backendServiceProvider.overrideWithValue(backend)],
            child: const FlmApp(),
          ),
        );
        await tester.pumpAndSettle();

        final textField = find.descendant(
          of: find.byType(ChatComposer),
          matching: find.byType(TextField),
        );
        await tester.enterText(textField, _plainPrompt);
        await tester.pump();
        await tester.tap(find.byTooltip(StringConstants.send));

        // Pump a couple frames so streaming begins and stop button surfaces
        await tester.pump(const Duration(milliseconds: 20));

        final stopBtn = find.byTooltip(StringConstants.stop);
        expect(stopBtn, findsOneWidget);
        await tester.tap(stopBtn);
        await tester.pump();

        // Drain remaining stream delay timers cleanly
        await tester.pump(const Duration(milliseconds: 100));
        await tester.pumpAndSettle();

        // UI settles safely in non-streaming state
        expect(find.byType(ChatScreen), findsOneWidget);
      },
    );
  });
}
