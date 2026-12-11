import 'dart:async';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_model_binding.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_list_view.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_state_reducer.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_turn_helpers.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/presentation/context_inspector_sheet.dart';
import 'package:ferrislm_app/src/features/composer/providers/context_budget_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';

const int _kStreamChunkCount = 25;
const int _kMaxAllowedChatScreenBuilds = 3;
const int _kSamplePromptTokens = 14;
const int _kSampleCompletionTokens = 8;
const double _kSampleTtftMs = 19.5;
const double _kSampleTokPerSec = 58.0;
const String _kFabricatedWeightsFormat = '4-bit affine';

final class _ControlledStreamBackendService extends MockBackendService {
  final Stream<TurnEvent> Function(String conv, UserInput input) _onSend;

  _ControlledStreamBackendService({
    required Stream<TurnEvent> Function(String conv, UserInput input) onSend,
  })  : _onSend = onSend,
        super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  @override
  Stream<TurnEvent> send(String conv, UserInput input) => _onSend(conv, input);
}

Future<void> _waitForStreamingComplete(ProviderContainer container) async {
  const int maxPumps = 200;
  for (int i = 0; i < maxPumps; i++) {
    if (!container.read(chatProvider).isStreaming) {
      return;
    }
    await pumpEventQueue(times: 5);
  }
  fail('Streaming turn did not finish within $maxPumps event-queue pumps.');
}

void main() {
  group('L174.E.2 — Split-Chunk <think> Holdback', () {
    test(
      'heldTagPrefixLength computes exact longest proper prefix lengths for <think> and </think>',
      () {
        expect(
          ChatTurnHelpers.heldTagPrefixLength('Hello', insideThink: false),
          equals(0),
        );
        expect(
          ChatTurnHelpers.heldTagPrefixLength('Hello <', insideThink: false),
          equals(1),
        );
        expect(
          ChatTurnHelpers.heldTagPrefixLength('Hello <thi', insideThink: false),
          equals(4),
        );
        expect(
          ChatTurnHelpers.heldTagPrefixLength('<think', insideThink: false),
          equals(6),
        );
        expect(
          ChatTurnHelpers.heldTagPrefixLength('plan </th', insideThink: true),
          equals(4),
        );
        expect(
          ChatTurnHelpers.heldTagPrefixLength('plan </think',
              insideThink: true),
          equals(7),
        );
        expect(
          ChatTurnHelpers.heldTagPrefixLength('plan <thi', insideThink: true),
          equals(0),
        );
      },
    );

    test(
      'routes split-chunk <think> and </think> strictly into reasoning vs content with zero leaked tags',
      () async {
        const List<String> splitChunks = <String>[
          '<thi',
          'nk>secret plan',
          '</th',
          'ink>Visible answer',
        ];
        final backend = _ControlledStreamBackendService(
          onSend: (String conv, UserInput input) async* {
            yield const TurnStarted(turnId: 't_split', messageId: 'm_split');
            for (final String chunk in splitChunks) {
              yield TextDelta(chunk);
            }
            yield const TurnCompleted(
              promptTokens: _kSamplePromptTokens,
              completionTokens: _kSampleCompletionTokens,
              ttftMs: _kSampleTtftMs,
              tokensPerSecond: _kSampleTokPerSec,
            );
          },
        );
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
        );
        addTearDown(container.dispose);

        await container
            .read(chatProvider.notifier)
            .sendMessage('Test split think tags', const <AttachmentItem>[]);
        await _waitForStreamingComplete(container);

        final ChatMessage assistant =
            container.read(chatProvider).messages.last;
        expect(assistant.reasoning.text, equals('secret plan'));
        expect(assistant.content, equals('Visible answer'));
        expect(assistant.content.contains('<think'), isFalse);
        expect(assistant.content.contains('</think'), isFalse);
        expect(assistant.reasoning.text.contains('<think'), isFalse);
        expect(assistant.reasoning.text.contains('</think'), isFalse);
      },
    );

    test(
      'holds back trailing partial tag prefix mid-stream and flushes non-tag EOF text on finalization',
      () async {
        final Completer<void> releaseCompletion = Completer<void>();
        addTearDown(() {
          if (!releaseCompletion.isCompleted) {
            releaseCompletion.complete();
          }
        });
        final backend = _ControlledStreamBackendService(
          onSend: (String conv, UserInput input) async* {
            yield const TurnStarted(turnId: 't_eof', messageId: 'm_eof');
            yield const TextDelta('Hello <thi');
            await releaseCompletion.future;
            yield const TurnCompleted(
              promptTokens: _kSamplePromptTokens,
              completionTokens: _kSampleCompletionTokens,
              ttftMs: _kSampleTtftMs,
              tokensPerSecond: _kSampleTokPerSec,
            );
          },
        );
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
        );
        addTearDown(container.dispose);

        await container
            .read(chatProvider.notifier)
            .sendMessage('Test EOF partial prefix', const <AttachmentItem>[]);
        await pumpEventQueue(times: 20);

        final ChatMessage midStream =
            container.read(chatProvider).messages.last;
        expect(midStream.isStreaming, isTrue);
        expect(midStream.content, equals('Hello '));
        expect(midStream.reasoning.text, isEmpty);

        releaseCompletion.complete();
        await _waitForStreamingComplete(container);

        final ChatMessage finalized =
            container.read(chatProvider).messages.last;
        expect(finalized.isStreaming, isFalse);
        expect(finalized.content, equals('Hello <thi'));
        expect(finalized.reasoning.text, isEmpty);
        expect(
          finalized.executionStatus,
          equals(TurnExecutionStatus.completed),
        );
      },
    );
  });

  group('L174.E.2 — Honest Unmeasured Metrics & Context Budget', () {
    test(
      'finalizeActiveAssistant with reportedStats: null leaves stats == null without fabricated fallbacks',
      () {
        final ChatState activeState = ChatState(
          conversationId: 'conv_honest',
          isStreaming: true,
          messages: <ChatMessage>[
            ChatMessage(
              id: 'asst_unmeasured',
              role: MessageRole.assistant,
              content: 'Partial or unmeasured response',
              isStreaming: true,
              createdAt: DateTime.utc(2026, 11, 6),
              modelBinding: const MessageModelBinding(
                modelId: 'gemma-4-e2b',
                backend: 'local',
                reason: 'default',
                resolvedAtMs: 1762425600000,
              ),
            ),
          ],
        );

        final ChatState finalized = activeState.finalizeActiveAssistant(
          canContinue: true,
          elapsed: Duration.zero,
          reportedStats: null,
          executionStatus: TurnExecutionStatus.stoppedByUser,
        );

        final ChatMessage msg = finalized.messages.single;
        expect(msg.isStreaming, isFalse);
        expect(msg.stats, isNull);
      },
    );

    test(
      'finalizeActiveAssistant with reportedStats preserves null weightsFormat and zero elapsed without fabricating 4-bit affine or 240ms',
      () {
        final ChatState activeState = ChatState(
          conversationId: 'conv_reported',
          isStreaming: true,
          messages: <ChatMessage>[
            ChatMessage(
              id: 'asst_reported',
              role: MessageRole.assistant,
              content: 'Measured reply',
              isStreaming: true,
              createdAt: DateTime.utc(2026, 11, 6),
              modelBinding: const MessageModelBinding(
                modelId: 'gemma-4-e2b',
                backend: 'local',
                reason: 'default',
                resolvedAtMs: 1762425600000,
              ),
            ),
          ],
        );

        final ChatState finalized = activeState.finalizeActiveAssistant(
          canContinue: false,
          elapsed: Duration.zero,
          reportedStats: const MessageStats(
            promptTokens: _kSamplePromptTokens,
            completionTokens: _kSampleCompletionTokens,
            tokensPerSecond: _kSampleTokPerSec,
            ttftMs: _kSampleTtftMs,
          ),
        );

        final MessageStats stats = finalized.messages.single.stats!;
        expect(stats.weightsFormat, isNull);
        expect(stats.weightsFormat, isNot(equals(_kFabricatedWeightsFormat)));
        expect(stats.totalDuration, equals(Duration.zero));
      },
    );

    testWidgets(
      'ChatContextInspectorPanel renders honest unmeasured state without fabricated 32768/128/256/64 fallback numbers when budget is unavailable or loading',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
              contextBudgetProvider.overrideWithValue(
                const ContextBudgetUnavailable(
                  reason: 'context: model not attached',
                ),
              ),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: ChatContextInspectorPanel(onClose: () {}),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(ChatContextInspectorPanel.panelKey), findsOneWidget);
        expect(
          find.byKey(ChatContextInspectorPanel.unmeasuredStateKey),
          findsOneWidget,
        );
        expect(find.byType(ContextInspectorSheet), findsNothing);
        expect(find.textContaining('32768'), findsNothing);
        expect(find.textContaining('32,768'), findsNothing);
        expect(find.textContaining('256 tok'), findsNothing);
        expect(find.textContaining('128 tok'), findsNothing);
        expect(find.textContaining('64 tok'), findsNothing);
        expect(find.textContaining('model not attached'), findsOneWidget);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
              contextBudgetProvider.overrideWithValue(
                const ContextBudgetLoading(),
              ),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: ChatContextInspectorPanel(onClose: () {}),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(ChatContextInspectorPanel.unmeasuredStateKey),
          findsOneWidget,
        );
        expect(find.byType(ContextInspectorSheet), findsNothing);
      },
    );
  });

  group('L174.E.2 — Bounded Root ChatScreen Rebuilds During Streaming', () {
    testWidgets(
      'root ChatScreen build count stays <= 3 across 25 consecutive TextDelta chunks while MessageListView renders full reply',
      (WidgetTester tester) async {
        final StreamController<TurnEvent> streamController =
            StreamController<TurnEvent>();
        addTearDown(() {
          if (!streamController.isClosed) {
            unawaited(streamController.close());
          }
        });

        final backend = _ControlledStreamBackendService(
          onSend: (String conv, UserInput input) => streamController.stream,
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
        );
        addTearDown(container.dispose);

        int chatScreenBuilds = 0;
        final RebuildDirtyWidgetCallback? previousHook =
            debugOnRebuildDirtyWidget;
        debugOnRebuildDirtyWidget = (Element element, bool builtOnce) {
          previousHook?.call(element, builtOnce);
          if (element.widget is ChatScreen) {
            chatScreenBuilds++;
          }
        };
        addTearDown(() {
          debugOnRebuildDirtyWidget = previousHook;
        });

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(home: ChatScreen()),
          ),
        );
        await tester.pumpAndSettle();

        chatScreenBuilds = 0;

        unawaited(
          container
              .read(chatProvider.notifier)
              .sendMessage('Stream 25 chunks', const <AttachmentItem>[]),
        );
        await tester.pump();
        await tester.pump();

        streamController.add(
          const TurnStarted(turnId: 'turn_25', messageId: 'msg_25'),
        );
        await tester.pump();

        final StringBuffer expectedReply = StringBuffer();
        for (int i = 0; i < _kStreamChunkCount; i++) {
          final String piece = 'token_$i ';
          expectedReply.write(piece);
          streamController.add(TextDelta(piece));
          await tester.pump();
        }

        streamController.add(
          const TurnCompleted(
            promptTokens: _kSamplePromptTokens,
            completionTokens: _kStreamChunkCount,
            ttftMs: _kSampleTtftMs,
            tokensPerSecond: _kSampleTokPerSec,
          ),
        );
        await streamController.close();
        await tester.pumpAndSettle();
        await tester.pump(const Duration(seconds: 4));

        expect(
          chatScreenBuilds,
          lessThanOrEqualTo(_kMaxAllowedChatScreenBuilds),
          reason:
              'Root ChatScreen rebuilt $chatScreenBuilds times across $_kStreamChunkCount TextDelta chunks (must be <= $_kMaxAllowedChatScreenBuilds).',
        );
        expect(find.byType(MessageListView), findsOneWidget);
        expect(
          container.read(chatProvider).messages.last.content,
          equals(expectedReply.toString()),
        );
        expect(find.textContaining('token_0'), findsOneWidget);
        expect(find.textContaining('token_24'), findsOneWidget);
      },
    );
  });
}
