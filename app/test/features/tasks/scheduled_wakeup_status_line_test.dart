import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/platform/scheduled_script_wakeups.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_turn_helpers.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/onboarding_svg_icons.dart';
import 'package:ferrislm_app/src/features/tasks/presentation/scheduled_tasks_screen.dart';
import 'package:ferrislm_app/src/features/tasks/presentation/scheduled_wakeup_status_line.dart';
import 'package:ferrislm_app/src/features/tasks/providers/scheduled_tasks_provider.dart';
import 'package:ferrislm_app/src/features/tasks/providers/scheduled_wakeups_provider.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';

import 'fake_script_runner_service.dart';

const String _taskId = 'sst_seed';
const Key _footerKey = Key('scheduled_wakeup_status_line');

const RunScriptRequest _script = RunScriptRequest(
  rootId: 'sandbox',
  relPath: 'report.py',
  runner: ScriptRunner.embeddedPython,
  args: <String>[],
);

ScheduledScriptTask _seedTask() => ScheduledScriptTask(
      taskId: _taskId,
      label: 'nightly report',
      script: _script,
      spec: const ScheduleSpec.cron(expr: '0 9 * * *'),
      fireAtUnixMs: FakeScriptRunnerService.fixedNowMs,
      state: const ScheduledTaskState.armed(),
      createdAtMs: FakeScriptRunnerService.fixedNowMs,
      firedCount: 0,
      lastRun: null,
    );

/// Counts synchronisations and returns a canned status (or throws).
final class _RecordingWakeups implements ScheduledScriptWakeups {
  _RecordingWakeups(this.support, {this.nextDueAtMs, this.failure});

  @override
  final WakeupSupport support;
  final BigInt? nextDueAtMs;
  final Object? failure;
  int syncCalls = 0;

  @override
  Future<WakeupStatus> sync() async {
    syncCalls += 1;
    final err = failure;
    if (err != null) throw err;
    return WakeupStatus(
      support: support,
      nextDueAtMs: nextDueAtMs,
      armedCount: nextDueAtMs == null ? 0 : 1,
    );
  }
}

Future<ProviderContainer> _pumpScreen(
  WidgetTester tester, {
  required ScriptRunnerService service,
  required ScheduledScriptWakeups wakeups,
}) async {
  final container = ProviderContainer(
    overrides: <Override>[
      scriptRunnerServiceProvider.overrideWithValue(service),
      scheduledScriptWakeupsProvider.overrideWithValue(wakeups),
    ],
  );
  addTearDown(container.dispose);
  await tester.pumpWidget(
    UncontrolledProviderScope(
      container: container,
      child: const MaterialApp(home: ScheduledTasksScreen()),
    ),
  );
  await tester.pumpAndSettle();
  return container;
}

String _footerText(WidgetTester tester) =>
    tester.widget<Text>(find.byKey(ScheduledWakeupStatusLine.textKey)).data!;

void main() {
  group('ScheduledWakeupStatusLine', () {
    testWidgets('shows the OS mechanism and next wake-up when armed', (
      tester,
    ) async {
      final wakeups = _RecordingWakeups(
        const WakeupOsSupported(WakeupMechanism.androidWorkManager),
        nextDueAtMs: FakeScriptRunnerService.fixedNowMs,
      );
      await _pumpScreen(
        tester,
        service: FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (request) => const <ScriptRunEvent>[],
          initialTasks: <ScheduledScriptTask>[_seedTask()],
        ),
        wakeups: wakeups,
      );

      expect(find.byKey(_footerKey), findsOneWidget);
      final text = _footerText(tester);
      expect(text, startsWith(WakeupMechanism.androidWorkManager.label));
      expect(text, contains(formatUnixMs(FakeScriptRunnerService.fixedNowMs)));
      expect(text, contains('(1 scheduled)'));
      expect(wakeups.syncCalls, greaterThanOrEqualTo(1));
    });

    testWidgets('desktop hides idle nothing-scheduled footer', (tester) async {
      await _pumpScreen(
        tester,
        service: FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (request) => const <ScriptRunEvent>[],
        ),
        wakeups: _RecordingWakeups(const WakeupInProcessOnly()),
      );

      expect(find.byKey(ScheduledWakeupStatusLine.textKey), findsNothing);
      expect(find.textContaining('nothing scheduled'), findsNothing);
    });

    testWidgets('desktop states in-process-only truth when armed', (
      tester,
    ) async {
      await _pumpScreen(
        tester,
        service: FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (request) => const <ScriptRunEvent>[],
          initialTasks: <ScheduledScriptTask>[_seedTask()],
        ),
        wakeups: _RecordingWakeups(
          const WakeupInProcessOnly(),
          nextDueAtMs: FakeScriptRunnerService.fixedNowMs,
        ),
      );

      final text = _footerText(tester);
      expect(text, contains(WakeupInProcessOnly.description));
      expect(text, contains('(1 scheduled)'));
    });

    testWidgets('unavailable backends name the reason', (tester) async {
      await _pumpScreen(
        tester,
        service: const UnavailableScriptRunnerService(
          ScriptRunnerUnavailableReason.remoteBackend,
        ),
        wakeups: _RecordingWakeups(
          const WakeupUnavailable(ScriptRunnerUnavailableReason.remoteBackend),
        ),
      );

      expect(
        _footerText(tester),
        contains(ScriptRunnerUnavailableReason.remoteBackend.message),
      );
    });

    testWidgets('a failing bridge is shown, and never hides the task list', (
      tester,
    ) async {
      await _pumpScreen(
        tester,
        service: FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (request) => const <ScriptRunEvent>[],
          initialTasks: <ScheduledScriptTask>[_seedTask()],
        ),
        wakeups: _RecordingWakeups(
          const WakeupOsSupported(WakeupMechanism.iosBackgroundTask),
          failure: const ScheduledScriptWakeupException(
            code: 'bgtask',
            message: 'submit rejected',
          ),
        ),
      );

      expect(find.byKey(const Key('scheduled_tasks_list')), findsOneWidget);
      final text = _footerText(tester);
      expect(text, startsWith('Wake-up sync failed'));
      expect(text, contains('submit rejected'));
      expect(
        tester
            .widget<OnboardingSvgIcon>(
              find.descendant(
                of: find.byType(ScheduledWakeupStatusLine),
                matching: find.byType(OnboardingSvgIcon),
              ),
            )
            .color,
        equals(
          Theme.of(tester.element(find.byKey(_footerKey))).colorScheme.error,
        ),
      );
    });
  });

  group('ScheduledTasksNotifier wake-up hook', () {
    testWidgets('re-syncs after schedule, run-now, cancel and remove', (
      tester,
    ) async {
      final wakeups = _RecordingWakeups(
        const WakeupOsSupported(WakeupMechanism.androidWorkManager),
      );
      final container = await _pumpScreen(
        tester,
        service: FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (request) => const <ScriptRunEvent>[],
          initialTasks: <ScheduledScriptTask>[_seedTask()],
        ),
        wakeups: wakeups,
      );
      final baseline = wakeups.syncCalls;
      final notifier = container.read(scheduledTasksProvider.notifier);

      await notifier.schedule(
        const ScheduleScriptRequest(
          label: 'extra',
          script: _script,
          spec: ScheduleSpec.cron(expr: '0 8 * * *'),
        ),
      );
      await tester.pumpAndSettle();
      expect(wakeups.syncCalls, equals(baseline + 1));

      await notifier.runNow(_taskId);
      await tester.pumpAndSettle();
      expect(wakeups.syncCalls, equals(baseline + 2));

      await notifier.cancel(_taskId);
      await tester.pumpAndSettle();
      expect(wakeups.syncCalls, equals(baseline + 3));

      await notifier.remove(_taskId);
      await tester.pumpAndSettle();
      expect(wakeups.syncCalls, equals(baseline + 4));

      expect(container.read(wakeupStatusProvider).hasValue, isTrue);
    });

    test(
      'agent schedule tool completion syncs OS wake-up bridge without opening ScheduledTasksScreen',
      () async {
        final wakeups = _RecordingWakeups(
          const WakeupOsSupported(WakeupMechanism.androidWorkManager),
          nextDueAtMs: FakeScriptRunnerService.fixedNowMs,
        );
        late Ref capturedRef;
        final probeProvider = Provider<int>((ref) {
          capturedRef = ref;
          return 0;
        });
        final container = ProviderContainer(
          overrides: <Override>[
            scheduledScriptWakeupsProvider.overrideWithValue(wakeups),
          ],
        );
        addTearDown(container.dispose);
        container.read(probeProvider);

        ChatState state = ChatState(
          conversationId: 'conv_sched',
          messages: <ChatMessage>[
            ChatMessage(
              id: 'msg_1',
              role: MessageRole.assistant,
              content: '',
              createdAt: DateTime(2026),
              tools: <ToolExecution>[
                ToolExecution(
                  id: 'call_sched_1',
                  name: 'schedule',
                  rawArgs: '{"delay_seconds":60,"prompt":"ping"}',
                  lifecycle: ToolLifecycleState.running,
                  timestamp: DateTime(2026),
                ),
              ],
            ),
          ],
        );
        ChatTurnHelpers.handleIncomingEvent(
          msgId: 'msg_1',
          event: const ToolCallCompleted(
            callId: 'call_sched_1',
            succeeded: true,
            resultPreview: '{"timer_id":"tmr_0001"}',
            duration: Duration(milliseconds: 5),
          ),
          convId: 'conv_sched',
          activeConversationId: 'conv_sched',
          ref: capturedRef,
          completedUsages: <String, TurnCompleted>{},
          applyStateUpdate: (String? _, ChatState Function(ChatState) fn) {
            state = fn(state);
          },
          onAppendStreamingDelta: (_, __, {convId}) {},
          onAppendReasoningDelta: (_, __, {convId}) {},
          onAppendToolCall: (_, __, {convId}) {},
          onStreamDone: (_, {convId}) {},
          onStreamError: (_, {convId}) {},
        );
        await Future<void>.delayed(Duration.zero);

        expect(
          wakeups.syncCalls,
          greaterThanOrEqualTo(1),
          reason:
              'Completing schedule tool must sync Android/iOS OS wake-up bridge immediately',
        );
      },
    );
  });
}
