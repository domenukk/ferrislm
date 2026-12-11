import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import '../../helpers/mock_inference_script.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/reasoning/presentation/reasoning_card.dart';
import 'package:ferrislm_app/src/features/tool/presentation/approval_bar.dart';
import 'package:ferrislm_app/src/features/tool/presentation/trajectory_step_group_card.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

/// Prompt that selects the plain scripted answer.
const String _plainPrompt = 'Explain sparse MoE decoding';

/// Prompt that selects the scripted answer requiring tool authorization.
const String _toolPrompt = 'Use a tool to list the model directory';

/// Builds a provider container wired to an instant scripted mock backend.
ProviderContainer _container(MockBackendService backend) {
  final container = ProviderContainer(
    overrides: <Override>[backendServiceProvider.overrideWithValue(backend)],
  );
  addTearDown(container.dispose);
  return container;
}

/// Drains the microtask/timer queue until the active turn finishes.
///
/// Fails the test rather than hanging if the turn never completes.
Future<void> _settleTurn(ProviderContainer container) async {
  const int maxPumps = 400;
  for (var i = 0; i < maxPumps; i++) {
    if (!container.read(chatProvider).isStreaming) return;
    await pumpEventQueue(times: 10);
  }
  fail('Turn did not finish after $maxPumps event queue pumps');
}

Widget _app(MockBackendService backend) {
  return ProviderScope(
    overrides: <Override>[backendServiceProvider.overrideWithValue(backend)],
    child: const MaterialApp(home: ChatScreen()),
  );
}

/// Pumps repeatedly for [steps] frames, which streaming animations never settle.
Future<void> _pumpFrames(WidgetTester tester, {int steps = 40}) async {
  for (var i = 0; i < steps; i++) {
    await tester.pump(const Duration(milliseconds: 16));
  }
}

Future<void> _sendPrompt(WidgetTester tester, String prompt) async {
  await tester.enterText(find.byType(TextField).first, prompt);
  await tester.pump();
  await tester.tap(find.byTooltip(StringConstants.send));
  await _pumpFrames(tester);
}

void main() {
  group('Mock inference turn streaming', () {
    test('streams reasoning, answer text and reported usage', () async {
      final container = _container(MockBackendService.instant());
      final notifier = container.read(chatProvider.notifier);

      await notifier.sendMessage(_plainPrompt, const <AttachmentItem>[]);
      await _settleTurn(container);

      final state = container.read(chatProvider);
      expect(state.messages, hasLength(2));
      expect(state.messages.first.role, MessageRole.user);

      final assistant = state.messages.last;
      expect(assistant.role, MessageRole.assistant);
      expect(assistant.isStreaming, isFalse);
      expect(assistant.content, contains('sparse'));
      expect(assistant.content, contains('top_k'));
      expect(assistant.reasoning.text, isNotEmpty);
      expect(assistant.reasoning.isGenerating, isFalse);
      final stats = assistant.stats;
      expect(stats, isNotNull);
      expect(
        stats!.tokensPerSecond,
        MockInferenceTiming.reportedTokensPerSecond,
      );
      expect(stats.ttftMs, MockInferenceTiming.reportedTtftMs);
      expect(stats.completionTokens, greaterThan(0));
      expect(state.isStreaming, isFalse);
      expect(state.errorMessage, isNull);
    });

    test('regeneration streams the alternative scripted answer', () async {
      final container = _container(MockBackendService.instant());
      final notifier = container.read(chatProvider.notifier);

      await notifier.sendMessage(_plainPrompt, const <AttachmentItem>[]);
      await _settleTurn(container);
      final firstAnswer = container.read(chatProvider).messages.last.content;

      await notifier.regenerate(container.read(chatProvider).messages.last.id);
      await _settleTurn(container);
      final regenerated = container.read(chatProvider).messages.last.content;

      expect(regenerated, isNot(equals(firstAnswer)));
      expect(regenerated, contains('routing is what makes it sparse'));
    });

    test('stopping a turn halts the stream and offers continuation', () async {
      final container = _container(
        MockBackendService(
          firstTokenDelay: Duration.zero,
          interTokenDelay: const Duration(milliseconds: 5),
          toolExecutionDelay: Duration.zero,
        ),
      );
      final notifier = container.read(chatProvider.notifier);

      await notifier.sendMessage(_plainPrompt, const <AttachmentItem>[]);
      await Future<void>.delayed(const Duration(milliseconds: 20));
      await notifier.stopTurn();
      final truncated = container.read(chatProvider).messages.last.content;

      await Future<void>.delayed(const Duration(milliseconds: 60));
      final state = container.read(chatProvider);
      expect(state.isStreaming, isFalse);
      expect(state.canContinue, isTrue);
      expect(state.messages.last.content, truncated);
    });

    test('denied tool authorization aborts the turn with an error', () async {
      final container = _container(MockBackendService.instant());
      final notifier = container.read(chatProvider.notifier);

      await notifier.sendMessage(_toolPrompt, const <AttachmentItem>[]);
      await pumpEventQueue();

      expect(container.read(chatProvider).pendingApproval, isNotNull);
      await notifier.respondToApproval(ApprovalDecision.deny);
      await _settleTurn(container);

      final state = container.read(chatProvider);
      expect(state.errorMessage, MockTurnMessages.toolDeniedFailure);
      expect(state.messages.last.tools, isEmpty);
      expect(state.isStreaming, isFalse);
    });
  });

  group('Mock inference chat screen', () {
    testWidgets('renders the streamed answer and its reasoning card', (
      tester,
    ) async {
      await tester.pumpWidget(_app(MockBackendService.instant()));
      await tester.pump();

      await _sendPrompt(tester, _plainPrompt);

      expect(find.byType(MessageBubble), findsNWidgets(2));
      expect(find.byType(ReasoningCard), findsOneWidget);
      expect(
        find.descendant(
          of: find.byType(MessageBubble),
          matching: find.text(_plainPrompt),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byType(AppBar),
          matching: find.text(_plainPrompt),
        ),
        findsOneWidget,
      );
    });

    testWidgets('surfaces the approval bar and runs the authorized tool', (
      tester,
    ) async {
      await tester.pumpWidget(_app(MockBackendService.instant()));
      await tester.pump();

      await _sendPrompt(tester, _toolPrompt);
      expect(find.byType(ApprovalBar), findsOneWidget);
      expect(find.textContaining('Tool Approval'), findsNothing);

      await tester.tap(find.text(StringConstants.allowOnce));
      await _pumpFrames(tester);

      expect(find.byType(ApprovalBar), findsNothing);
      expect(find.byType(TrajectoryStepGroupCard), findsOneWidget);
    });
  });
}
