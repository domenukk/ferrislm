import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/composer_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/turn_queue_provider.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/presentation/queue_bottom_sheet.dart';
import 'package:ferrislm_app/src/features/composer/presentation/queue_pill_bar.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';

void main() {
  group('L27.2 & L27.4 Queue UI Widget Tests', () {
    testWidgets('QueuePillBar hides when queue is empty', (tester) async {
      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
          child: const MaterialApp(home: Scaffold(body: QueuePillBar())),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(QueuePillBar), findsOneWidget);
      expect(find.byIcon(Icons.forward_to_inbox_rounded), findsNothing);
    });

    testWidgets('QueuePillBar displays item count and next prompt snippet', (
      tester,
    ) async {
      final mockBackend = MockBackendService();
      final container = ProviderContainer(
        overrides: [
          backendServiceProvider.overrideWithValue(mockBackend),
          chatProvider.overrideWith(
            (ref) => ChatNotifier(mockBackend)
              ..state = const ChatState(isStreaming: true),
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(turnQueueProvider.notifier);
      await notifier.loadQueue('conv_test');

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(home: Scaffold(body: QueuePillBar())),
        ),
      );
      await tester.pumpAndSettle();

      // Enqueue items while streaming
      await notifier.enqueuePrompt('First queued prompt');
      await notifier.enqueuePrompt('Second queued prompt');
      await tester.pumpAndSettle();

      expect(find.textContaining('2 queued'), findsOneWidget);
      expect(find.textContaining('First queued prompt'), findsOneWidget);
    });

    testWidgets('QueuePillBar expand button opens QueueBottomSheet', (
      tester,
    ) async {
      final mockBackend = MockBackendService();
      final container = ProviderContainer(
        overrides: [
          backendServiceProvider.overrideWithValue(mockBackend),
          chatProvider.overrideWith(
            (ref) => ChatNotifier(mockBackend)
              ..state = const ChatState(isStreaming: true),
          ),
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(turnQueueProvider.notifier);
      await notifier.loadQueue('conv_test');

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(
            home: Scaffold(body: Column(children: <Widget>[QueuePillBar()])),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await notifier.enqueuePrompt('Item in queue for sheet test');
      await tester.pumpAndSettle();

      await tester.tap(find.byIcon(Icons.expand_less));
      await tester.pumpAndSettle();

      expect(find.byType(QueueBottomSheet), findsOneWidget);
      // 'Queue' alone is a substring of 'Pause Queue' and 'Clear Queue', so
      // the title has to be matched together with its count.
      expect(
          find.text('${StringConstants.queueSheetTitle} (1)'), findsOneWidget);
      expect(find.text('Item in queue for sheet test'), findsOneWidget);
    });

    testWidgets(
      'QueueBottomSheet allows pausing, resuming and clearing queue',
      (tester) async {
        final mockBackend = MockBackendService();
        final container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(mockBackend),
            chatProvider.overrideWith(
              (ref) => ChatNotifier(mockBackend)
                ..state = const ChatState(isStreaming: true),
            ),
          ],
        );
        addTearDown(container.dispose);

        final notifier = container.read(turnQueueProvider.notifier);
        await notifier.loadQueue('conv_test');

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(home: Scaffold(body: QueueBottomSheet())),
          ),
        );
        await tester.pumpAndSettle();

        await notifier.enqueuePrompt('Task step 1');
        await tester.pumpAndSettle();

        expect(find.text('Task step 1'), findsOneWidget);

        // Pause queue
        await notifier.pauseQueue();
        await tester.pumpAndSettle();

        expect(container.read(turnQueueProvider).isPaused, isTrue);
        expect(
          find.text(StringConstants.queuePausedForApproval),
          findsOneWidget,
        );

        // Tap resume from paused banner
        await tester.tap(
          find.widgetWithText(FilledButton, StringConstants.resumeQueue).first,
        );
        await tester.pumpAndSettle();

        expect(container.read(turnQueueProvider).isPaused, isFalse);

        // Tap clear
        await tester.tap(find.text(StringConstants.clearQueue));
        await tester.pumpAndSettle();

        expect(container.read(turnQueueProvider).isEmpty, isTrue);
        expect(find.text('Queue is empty'), findsOneWidget);
      },
    );

    testWidgets(
      'Fast-track button interrupts running turn, clears awaiting compute state, and completes queued prompt',
      (tester) async {
        final StreamController<TurnEvent> turn1Controller =
            StreamController<TurnEvent>.broadcast();

        final mockBackend = _QueueTestBackendService(
          onSend: (convId, prompt) {
            if (prompt == 'Slow CPU prompt 1') {
              return turn1Controller.stream;
            }
            return Stream.fromIterable(<TurnEvent>[
              const TurnStarted(turnId: 'turn_cpu_2', messageId: 'msg_cpu_2'),
              const TurnQueued(position: 1),
              const TurnOperationProgress(
                operation: 'prefill',
                done: 8,
                total: 16,
                stage: 'prefilling',
                succeeded: true,
              ),
              const TextDelta('Fast-tracked response completed on CPU!'),
              const TurnCompleted(
                promptTokens: 16,
                completionTokens: 12,
                tokensPerSecond: 42.0,
                ttftMs: 10.0,
              ),
            ]);
          },
        );

        final container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(mockBackend),
          ],
        );
        addTearDown(() {
          unawaited(turn1Controller.close());
          container.dispose();
        });

        final chatNotifier = container.read(chatProvider.notifier);
        final queueNotifier = container.read(turnQueueProvider.notifier);

        // Start Turn 1 (remains actively streaming on CPU)
        await chatNotifier.sendMessage('Slow CPU prompt 1', const []);
        turn1Controller.add(
          const TurnStarted(turnId: 'turn_cpu_1', messageId: 'msg_cpu_1'),
        );
        turn1Controller.add(const TurnQueued(position: 0));
        turn1Controller.add(const TextDelta('Generating first response...'));
        await tester.pump();
        expect(container.read(chatProvider).isStreaming, isTrue);

        // Enqueue Turn 2 using the Queue Next flow
        final convId = container.read(chatProvider).conversationId!;
        await queueNotifier.loadQueue(convId);
        await queueNotifier.enqueuePrompt('Fast-tracked prompt 2');

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(home: Scaffold(body: QueuePillBar())),
          ),
        );
        await tester.pump();

        expect(
          find.byKey(const Key('queue_pill_fast_track_button')),
          findsOneWidget,
        );

        // Tap the Fast-Track button on the QueuePillBar
        await tester.tap(find.byKey(const Key('queue_pill_fast_track_button')));
        await tester.pump();
        await tester.pump(const Duration(seconds: 4));
        await tester.pumpAndSettle();

        final finalState = container.read(chatProvider);
        expect(container.read(turnQueueProvider).isEmpty, isTrue);
        expect(finalState.isStreaming, isFalse);

        final lastAssistant = finalState.messages.last;
        expect(lastAssistant.isAwaitingCompute, isFalse);
        expect(
          lastAssistant.content,
          contains('Fast-tracked response completed on CPU!'),
        );
      },
    );

    testWidgets(
      'Queued prompt automatically dequeues and runs in UI when active turn finishes',
      (tester) async {
        final StreamController<TurnEvent> turn1Controller =
            StreamController<TurnEvent>.broadcast();

        final mockBackend = _QueueTestBackendService(
          onSend: (convId, prompt) {
            if (prompt == 'Turn 1 prompt') {
              return turn1Controller.stream;
            }
            return Stream.fromIterable(<TurnEvent>[
              const TurnStarted(
                turnId: 'turn_auto_2',
                messageId: 'msg_auto_2',
              ),
              const TextDelta('Auto-dequeued Turn 2 output'),
              const TurnCompleted(
                promptTokens: 10,
                completionTokens: 8,
                tokensPerSecond: 38.0,
                ttftMs: 9.0,
              ),
            ]);
          },
        );

        final container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(mockBackend),
          ],
        );
        addTearDown(() {
          unawaited(turn1Controller.close());
          container.dispose();
        });

        final chatNotifier = container.read(chatProvider.notifier);
        final queueNotifier = container.read(turnQueueProvider.notifier);

        await chatNotifier.sendMessage('Turn 1 prompt', const []);
        turn1Controller.add(
          const TurnStarted(turnId: 'turn_auto_1', messageId: 'msg_auto_1'),
        );
        turn1Controller.add(const TextDelta('Turn 1 output'));
        await tester.pump();

        final convId = container.read(chatProvider).conversationId!;
        await queueNotifier.loadQueue(convId);
        await queueNotifier.enqueuePrompt('Turn 2 queued prompt');
        expect(container.read(turnQueueProvider).count, 1);

        // Complete Turn 1 and verify Turn 2 automatically dequeues and finishes
        turn1Controller.add(
          const TurnCompleted(
            promptTokens: 8,
            completionTokens: 6,
            tokensPerSecond: 35.0,
            ttftMs: 11.0,
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(seconds: 4));
        await tester.pumpAndSettle();

        expect(container.read(turnQueueProvider).isEmpty, isTrue);
        final messages = container.read(chatProvider).messages;
        expect(
          messages
              .any((m) => m.content.contains('Auto-dequeued Turn 2 output')),
          isTrue,
        );
        expect(messages.every((m) => !m.isAwaitingCompute), isTrue);
      },
    );

    testWidgets(
      'Add Step in QueueBottomSheet closes sheet and focuses normal ChatComposer prompt window without opening a popup dialog',
      (tester) async {
        final mockBackend = MockBackendService();
        final container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(mockBackend),
            chatProvider.overrideWith(
              (ref) => ChatNotifier(mockBackend)
                ..state = const ChatState(isStreaming: false),
            ),
          ],
        );
        addTearDown(container.dispose);

        final notifier = container.read(turnQueueProvider.notifier);
        await notifier.loadQueue('conv_add_step');
        await notifier.enqueuePrompt('Existing step 1');
        await notifier.pauseQueue();

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Align(
                  alignment: Alignment.bottomCenter,
                  child: ChatComposer(
                    isStreaming: false,
                    totalContextTokens: 128,
                    onSubmit: (_) {},
                    onStop: () {},
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Open QueueBottomSheet via QueuePillBar expand button
        await tester.tap(
          find.byKey(const Key(
              ComposerAndCardActionConstants.queuePillExpandSheetButtonKey)),
        );
        await tester.pumpAndSettle();
        expect(find.byType(QueueBottomSheet), findsOneWidget);

        // Tap "Add Step" inside QueueBottomSheet
        await tester.tap(
          find.byKey(const Key(
              ComposerAndCardActionConstants.queueSheetAddStepButtonKey)),
        );
        await tester.pumpAndSettle();

        // Must NOT open an AlertDialog popup; must dismiss QueueBottomSheet and focus normal ChatComposer
        expect(find.byType(AlertDialog), findsNothing);
        expect(find.byType(QueueBottomSheet), findsNothing);
        expect(container.read(composerProvider).isAddingQueueStep, isTrue);

        final composerField =
            find.byKey(const Key(ComposerConstants.textFieldKey));
        expect(composerField, findsOneWidget);
        await tester.enterText(
            composerField, 'New step from normal prompt window');
        await tester.pump();

        // Submit from normal ChatComposer and verify it is enqueued as a step
        await tester
            .tap(find.byKey(const Key(ComposerConstants.submitButtonKey)));
        await tester.pumpAndSettle();

        final items = container.read(turnQueueProvider).items;
        expect(items.length, 2);
        expect(items.last.promptText, 'New step from normal prompt window');
        expect(container.read(composerProvider).isAddingQueueStep, isFalse);
      },
    );

    testWidgets(
      'Queue-step mode can be cancelled via ComposerQueueStepPill and non-destructively edits queued items in place preserving position, kind, and attachments',
      (tester) async {
        final mockBackend = MockBackendService();
        final List<String> sentNormalPrompts = <String>[];
        final container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(mockBackend),
            chatProvider.overrideWith(
              (ref) => ChatNotifier(mockBackend)
                ..state = const ChatState(isStreaming: false),
            ),
          ],
        );
        addTearDown(container.dispose);

        final notifier = container.read(turnQueueProvider.notifier);
        await notifier.loadQueue('conv_edit_in_place');
        await notifier.enqueuePrompt(
          'Step 1 original',
          attachmentIds: const <String>['att_existing_1'],
          kind: const QueueItemKind.taskStep(stepIndex: 1, totalSteps: 2),
        );
        await notifier.enqueuePrompt(
          'Step 2 second item',
          kind: const QueueItemKind.taskStep(stepIndex: 2, totalSteps: 2),
        );
        await notifier.pauseQueue();

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Align(
                  alignment: Alignment.bottomCenter,
                  child: ChatComposer(
                    isStreaming: false,
                    totalContextTokens: 128,
                    onSubmit: sentNormalPrompts.add,
                    onStop: () {},
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Trigger Add Step, then cancel via ComposerQueueStepPill
        await tester.tap(
          find.byKey(const Key(
              ComposerAndCardActionConstants.queuePillExpandSheetButtonKey)),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const Key(
              ComposerAndCardActionConstants.queueSheetAddStepButtonKey)),
        );
        await tester.pumpAndSettle();
        expect(container.read(composerProvider).isAddingQueueStep, isTrue);
        expect(find.byKey(ComposerQueueStepPill.pillTapKey), findsOneWidget);

        await tester.tap(find.byKey(ComposerQueueStepPill.pillTapKey));
        await tester.pumpAndSettle();
        expect(container.read(composerProvider).isAddingQueueStep, isFalse);
        expect(find.byKey(ComposerQueueStepPill.pillTapKey), findsNothing);

        // 2. Start editing Step 1 (index 0) and verify item is NOT deleted from queue while editing
        final firstQueueId =
            container.read(turnQueueProvider).items.first.queueId;
        await tester.tap(
          find.byKey(const Key(
              ComposerAndCardActionConstants.queuePillExpandSheetButtonKey)),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(
            Key('${ComposerAndCardActionConstants.queueItemEditButtonKeyPrefix}$firstQueueId'),
          ),
        );
        await tester.pumpAndSettle();

        // While editing in composer, item 0 is still safely in the queue
        expect(container.read(turnQueueProvider).items.length, 2);
        expect(
            container.read(composerProvider).editingQueueItemId, firstQueueId);

        // Update text and submit from normal ChatComposer
        final composerField =
            find.byKey(const Key(ComposerConstants.textFieldKey));
        await tester.enterText(composerField, 'Step 1 updated in place');
        await tester.pump();
        await tester
            .tap(find.byKey(const Key(ComposerConstants.submitButtonKey)));
        await tester.pumpAndSettle();

        // Verify item 0 was updated in place (keeping position 0, TaskStep kind, and attachmentIds)
        final updatedItems = container.read(turnQueueProvider).items;
        expect(updatedItems.length, 2);
        expect(updatedItems[0].queueId, firstQueueId);
        expect(updatedItems[0].promptText, 'Step 1 updated in place');
        expect(updatedItems[0].attachmentIds, <String>['att_existing_1']);
        expect(
          updatedItems[0].kind,
          const QueueItemKind.taskStep(stepIndex: 1, totalSteps: 2),
        );
        expect(updatedItems[1].promptText, 'Step 2 second item');
        expect(container.read(composerProvider).isAddingQueueStep, isFalse);
        expect(container.read(composerProvider).editingQueueItemId, isNull);
      },
    );
  });
}

class _QueueTestBackendService extends MockBackendService {
  final Stream<TurnEvent> Function(String convId, String text) onSend;

  _QueueTestBackendService({required this.onSend});

  @override
  Stream<TurnEvent> send(String conv, UserInput input) {
    return onSend(conv, input.text);
  }
}
