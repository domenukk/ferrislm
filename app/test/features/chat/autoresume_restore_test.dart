import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/turn_queue_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/models/thinking_mode.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/layout/providers/desktop_layout_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/autoresume_policy.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../support/fixed_autoresume_settings.dart';

const String _kLastConversationId = 'conv_last_open';
const int _kSeededMessageCount = 2;

MockBackendService _backendWithPersistedSession() {
  final backend = MockBackendService.instant(
    initialConversations: <ConversationSummary>[
      ConversationSummary(
        id: const ConversationId(field0: _kLastConversationId),
        title: 'Last open conversation',
        createdAt: BigInt.zero,
        updatedAt: BigInt.zero,
        messageCount: BigInt.from(_kSeededMessageCount),
        activeBranch: const BranchId(field0: 'main'),
        preset: const PresetId(field0: 'default'),
      ),
    ],
  );
  final baseSecs = DateTime(2026, 9, 19, 9, 0).millisecondsSinceEpoch ~/
      Duration.millisecondsPerSecond;
  backend.seedTrajectory(
    _kLastConversationId,
    List<TrajectoryMessage>.generate(
      _kSeededMessageCount,
      (i) => TrajectoryMessage(
        id: MessageId(field0: 'restored_$i'),
        role: i.isEven ? Role.user : Role.assistant,
        content: <ContentPart>[ContentPart.text('Restored message #$i')],
        createdAtSecs: BigInt.from(baseSecs + i),
        model: null,
        completionTokenCount: null,
        stats: null,
        executionStatus: null,
        attachments: const <AttachmentRef>[],
        siblingBranches: const <BranchId>[BranchId(field0: 'main')],
        activeSiblingIndex: BigInt.zero,
        effectiveTokens: (i + 1) * 10,
      ),
    ),
  );
  return backend;
}

Future<ProviderContainer> _bootWithPolicy(
  MockBackendService backend,
  FixedAutoresumeSettingsNotifier settings,
) async {
  await backend.putSessionState(
    const SessionState(
      activeConversationId: ConversationId(field0: _kLastConversationId),
      composerDraft: '',
      backlog: <String>[],
    ),
  );
  final container = ProviderContainer(
    overrides: <Override>[
      backendServiceProvider.overrideWithValue(backend),
      settingsProvider.overrideWith((ref) => settings),
    ],
  );
  addTearDown(container.dispose);
  return container;
}

/// Lets the notifier's asynchronous restore chain (session state → page load) settle.
Future<void> _settle() async {
  for (var i = 0; i < 5; i++) {
    await Future<void>.delayed(Duration.zero);
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('ChatNotifier autoresume policy', () {
    test(
      'restore_view reopens the persisted conversation from the store',
      () async {
        final backend = _backendWithPersistedSession();
        final container = await _bootWithPolicy(
          backend,
          FixedAutoresumeSettingsNotifier(policy: AutoresumePolicy.restoreView),
        );

        container.read(chatProvider.notifier);
        await _settle();

        final chat = container.read(chatProvider);
        expect(chat.conversationId, _kLastConversationId);
        expect(chat.messages.length, _kSeededMessageCount);
        expect(chat.messages.first.id, 'restored_0');
        expect(chat.errorMessage, isNull);
        expect(
          container.read(routerProvider).selectedConversationId,
          _kLastConversationId,
        );
      },
    );

    test('off starts fresh and opens nothing', () async {
      final backend = _backendWithPersistedSession();
      final container = await _bootWithPolicy(
        backend,
        FixedAutoresumeSettingsNotifier(policy: AutoresumePolicy.off),
      );

      container.read(chatProvider.notifier);
      await _settle();

      final chat = container.read(chatProvider);
      expect(chat.conversationId, isNull);
      expect(chat.messages, isEmpty);
      expect(container.read(routerProvider).selectedConversationId, isNull);
    });

    test('waits for the projected policy before deciding', () async {
      final backend = _backendWithPersistedSession();
      final settings = FixedAutoresumeSettingsNotifier();
      final container = await _bootWithPolicy(backend, settings);

      container.read(chatProvider.notifier);
      await _settle();
      expect(
        container.read(chatProvider).conversationId,
        isNull,
        reason: 'no policy projected yet, nothing may be restored',
      );

      settings.resolve(AutoresumePolicy.continueOutput);
      await _settle();

      final chat = container.read(chatProvider);
      expect(chat.conversationId, _kLastConversationId);
      expect(chat.messages.length, _kSeededMessageCount);
    });

    test(
      'composerDraft and inFlight state reload on relaunch under continueOutput',
      () async {
        final backend = _backendWithPersistedSession();
        await backend.putSessionState(
          SessionState(
            activeConversationId:
                const ConversationId(field0: _kLastConversationId),
            composerDraft: 'Unsent draft across app restart',
            backlog: const <String>['queued item 1'],
            modelOverride: 'edge0-8b',
            inFlight: InFlightTurnRef(
              convId: const ConversationId(field0: _kLastConversationId),
              turnId: const TurnId(field0: 'turn_interrupted_1'),
              startedAtSecs: BigInt.from(1700000000),
            ),
          ),
        );
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            settingsProvider.overrideWith(
              (ref) => FixedAutoresumeSettingsNotifier(
                policy: AutoresumePolicy.continueOutput,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        container.read(chatProvider.notifier);
        await _settle();

        final chat = container.read(chatProvider);
        final composer = container.read(composerProvider);
        expect(chat.conversationId, _kLastConversationId);
        expect(chat.canContinue, isTrue);
        expect(composer.text, 'Unsent draft across app restart');
        expect(composer.selectedModelOverride, 'edge0-8b');
      },
    );

    test(
      'sending in a new chat persists activeConversationId and resumes the most recent chat instead of getting stuck on an old one',
      () async {
        final now = DateTime(2026, 10, 14, 12, 0);
        final oldUpdatedSecs = BigInt.from(
          now.subtract(const Duration(hours: 2)).millisecondsSinceEpoch ~/
              Duration.millisecondsPerSecond,
        );
        final recentUpdatedSecs = BigInt.from(
          now.subtract(const Duration(minutes: 10)).millisecondsSinceEpoch ~/
              Duration.millisecondsPerSecond,
        );
        final backend = MockBackendService.instant(
          initialConversations: <ConversationSummary>[
            ConversationSummary(
              id: const ConversationId(field0: 'conv_old'),
              title: 'Old conversation',
              createdAt: oldUpdatedSecs,
              updatedAt: oldUpdatedSecs,
              messageCount: BigInt.from(2),
              activeBranch: const BranchId(field0: 'main'),
              preset: const PresetId(field0: 'default'),
            ),
            ConversationSummary(
              id: const ConversationId(field0: 'conv_recent'),
              title: 'Most recent conversation',
              createdAt: recentUpdatedSecs,
              updatedAt: recentUpdatedSecs,
              messageCount: BigInt.from(2),
              activeBranch: const BranchId(field0: 'main'),
              preset: const PresetId(field0: 'default'),
            ),
          ],
        );
        await backend.putSessionState(
          const SessionState(
            activeConversationId: ConversationId(field0: 'conv_old'),
            composerDraft: '',
            backlog: <String>[],
          ),
        );
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            settingsProvider.overrideWith(
              (ref) => FixedAutoresumeSettingsNotifier(
                policy: AutoresumePolicy.off,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        final notifier = container.read(chatProvider.notifier);
        await notifier.restoreLastSession(
          AutoresumePolicy.restoreView,
          clock: () => now,
        );
        await _settle();

        expect(
          container.read(chatProvider).conversationId,
          'conv_recent',
          reason:
              'must open the most recent conversation instead of getting stuck on conv_old',
        );
      },
    );

    test(
      'cold boot after more than 4 hours opens a fresh new chat instead of reopening stale conversation',
      () async {
        final now = DateTime(2026, 10, 14, 18, 0);
        final staleUpdatedSecs = BigInt.from(
          now.subtract(const Duration(hours: 6)).millisecondsSinceEpoch ~/
              Duration.millisecondsPerSecond,
        );
        final backend = MockBackendService.instant(
          initialConversations: <ConversationSummary>[
            ConversationSummary(
              id: const ConversationId(field0: 'conv_stale'),
              title: 'Stale conversation from 6 hours ago',
              createdAt: staleUpdatedSecs,
              updatedAt: staleUpdatedSecs,
              messageCount: BigInt.from(4),
              activeBranch: const BranchId(field0: 'main'),
              preset: const PresetId(field0: 'default'),
            ),
          ],
        );
        await backend.putSessionState(
          const SessionState(
            activeConversationId: ConversationId(field0: 'conv_stale'),
            composerDraft: '',
            backlog: <String>[],
          ),
        );
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            settingsProvider.overrideWith(
              (ref) => FixedAutoresumeSettingsNotifier(
                policy: AutoresumePolicy.off,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        final notifier = container.read(chatProvider.notifier);
        await notifier.restoreLastSession(
          AutoresumePolicy.restoreView,
          clock: () => now,
        );
        await _settle();

        expect(
          container.read(chatProvider).conversationId,
          isNull,
          reason:
              'conversations idle for > 4 hours must start a fresh new chat on launch',
        );
        final persisted = await backend.getSessionState();
        expect(persisted?.activeConversationId, isNull);
      },
    );

    test(
      'sendMessage from empty new chat persists activeConversationId and resumes on warm restart (< 4h) then resets on cold restart (> 4h)',
      () async {
        final backend = MockBackendService.instant();
        final container1 = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            settingsProvider.overrideWith(
              (ref) => FixedAutoresumeSettingsNotifier(
                policy: AutoresumePolicy.off,
              ),
            ),
          ],
        );
        addTearDown(container1.dispose);

        final notifier1 = container1.read(chatProvider.notifier);
        expect(container1.read(chatProvider).conversationId, isNull);

        await notifier1.sendMessage(
          'Hello from brand new chat',
          const <AttachmentItem>[],
        );
        await _settle();

        final createdConvId = container1.read(chatProvider).conversationId;
        expect(createdConvId, isNotNull);
        final savedAfterSend = await backend.getSessionState();
        expect(savedAfterSend?.activeConversationId?.field0, createdConvId);

        // Warm restart 30 minutes later: reopens createdConvId
        DateTime warmClock() => DateTime.now().add(const Duration(minutes: 30));
        final container2 = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            settingsProvider.overrideWith(
              (ref) => FixedAutoresumeSettingsNotifier(
                policy: AutoresumePolicy.off,
              ),
            ),
          ],
        );
        addTearDown(container2.dispose);
        await container2.read(chatProvider.notifier).restoreLastSession(
              AutoresumePolicy.restoreView,
              clock: warmClock,
            );
        await _settle();
        expect(container2.read(chatProvider).conversationId, createdConvId);

        // Cold restart 5 hours later: opens a fresh new chat (conversationId == null)
        DateTime coldClock() => DateTime.now().add(const Duration(hours: 5));
        final container3 = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            settingsProvider.overrideWith(
              (ref) => FixedAutoresumeSettingsNotifier(
                policy: AutoresumePolicy.off,
              ),
            ),
          ],
        );
        addTearDown(container3.dispose);
        await container3.read(chatProvider.notifier).restoreLastSession(
              AutoresumePolicy.restoreView,
              clock: coldClock,
            );
        await _settle();
        expect(container3.read(chatProvider).conversationId, isNull);
      },
    );

    test(
      'undo, rewind, continue chatting, forkConversation, and queued prompts work seamlessly in UI state',
      () async {
        final backend = MockBackendService.instant();
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            settingsProvider.overrideWith(
              (ref) => FixedAutoresumeSettingsNotifier(
                policy: AutoresumePolicy.off,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        final notifier = container.read(chatProvider.notifier);

        // Turn 1: User + Assistant (2 messages)
        await notifier.sendMessage('Turn 1 question', const <AttachmentItem>[]);
        await _settle();
        expect(container.read(chatProvider).messages.length, 2);

        // Turn 2: User + Assistant (4 messages total)
        await notifier.sendMessage('Turn 2 question', const <AttachmentItem>[]);
        await _settle();
        expect(container.read(chatProvider).messages.length, 4);

        final convId = container.read(chatProvider).conversationId!;
        final queueNotifier = container.read(turnQueueProvider.notifier);
        await queueNotifier.enqueuePrompt('Queued follow-up after Turn 2');
        expect(queueNotifier.queueStateFor(convId).count, 1);
        expect(queueNotifier.queueStateFor(convId).isPaused, isFalse);

        // Execute /undo -> must remove both Turn 2's User and Assistant messages (leaving 2 messages)
        // and pause the non-empty turn queue!
        await notifier.executeSlashCommand('/undo');
        await _settle();
        final afterUndo = container.read(chatProvider);
        expect(
          afterUndo.messages.length,
          2,
          reason:
              '/undo must step back both the Assistant reply and its User prompt',
        );
        expect(afterUndo.messages.first.content, 'Turn 1 question');
        expect(afterUndo.messages.last.role.isAssistant, isTrue);
        expect(
          queueNotifier.queueStateFor(convId).isPaused,
          isTrue,
          reason:
              'Non-empty turn queue must be paused when /undo rolls back the trajectory',
        );

        // Continue chatting from the undone state ("works on from there")
        await notifier.sendMessage(
          'Turn 2b replacement question',
          const <AttachmentItem>[],
        );
        await _settle();
        final afterContinue = container.read(chatProvider);
        expect(afterContinue.messages.length, 4);
        expect(
            afterContinue.messages[2].content, 'Turn 2b replacement question');
        expect(afterContinue.messages[3].role.isAssistant, isTrue);

        // Fork conversation from Turn 1's assistant message
        final turn1AsstId = afterContinue.messages[1].id;
        final forkedId = await notifier.forkConversation(
          fromMessageId: turn1AsstId,
          title: 'Fork from Turn 1',
        );
        await _settle();
        expect(forkedId, isNotNull);
        final forkedState = container.read(chatProvider);
        expect(forkedState.conversationId, forkedId);
        expect(
          forkedState.messages.length,
          2,
          reason:
              'Forked conversation from Turn 1 must load the 2 ancestor messages',
        );

        // Execute /rewind 1 conversation on convId -> steps back 1 full turn (2 messages) + appends rewind note
        await notifier.executeSlashCommand(
          '/rewind 1 conversation',
          targetConvId: convId,
        );
        await _settle();
        await notifier.executeSlashCommand('/clear', targetConvId: convId);
        await _settle();
        expect(queueNotifier.queueStateFor(convId).isEmpty, isTrue);
      },
    );

    test(
      'closing and reopening app restores renamed title, composer draft, model override, thinking mode, workbench layout, and queued turns',
      () async {
        final backend = MockBackendService.instant();
        final container1 = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            settingsProvider.overrideWith(
              (ref) => FixedAutoresumeSettingsNotifier(
                policy: AutoresumePolicy.continueOutput,
              ),
            ),
          ],
        );
        addTearDown(container1.dispose);

        final chatNotifier1 = container1.read(chatProvider.notifier);
        await chatNotifier1.sendMessage(
          'Initial question before app close',
          const <AttachmentItem>[],
        );
        await _settle();

        final String convId = container1.read(chatProvider).conversationId!;
        chatNotifier1.renameActiveConversation(
          convId,
          'Custom Renamed Session',
        );
        await _settle();

        // Customize composer draft, model override, thinking mode, workbench layout, and queue.
        final composerNotifier1 = container1.read(composerProvider.notifier);
        composerNotifier1.setModelOverride('edge0-35b');
        composerNotifier1.setThinkingMode(ThinkingMode.on);
        composerNotifier1.updateText('Half-written follow-up draft');
        container1
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.telemetry);
        container1.read(desktopLayoutProvider.notifier).collapseLeft();
        await container1
            .read(turnQueueProvider.notifier)
            .enqueuePrompt('Queued next step across restart');
        await _settle();

        // Simulate closing and reopening the app with a fresh ProviderContainer.
        final container2 = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            settingsProvider.overrideWith(
              (ref) => FixedAutoresumeSettingsNotifier(
                policy: AutoresumePolicy.continueOutput,
              ),
            ),
          ],
        );
        addTearDown(container2.dispose);

        container2.read(chatProvider.notifier);
        await _settle();

        final restoredChat = container2.read(chatProvider);
        final restoredComposer = container2.read(composerProvider);
        final restoredLayout = container2.read(desktopLayoutProvider);
        final restoredQueue = container2.read(turnQueueProvider);

        expect(restoredChat.conversationId, equals(convId));
        expect(
          restoredChat.conversationTitle,
          equals('Custom Renamed Session'),
        );
        expect(restoredChat.messages.length, equals(2));
        expect(restoredComposer.text, equals('Half-written follow-up draft'));
        expect(restoredComposer.selectedModelOverride, equals('edge0-35b'));
        expect(restoredComposer.thinkingMode, equals(ThinkingMode.on));
        expect(restoredLayout.activeTab, equals(DesktopWorkbenchTab.telemetry));
        expect(restoredLayout.isLeftCollapsed, isTrue);
        expect(restoredQueue.items.length, equals(1));
        expect(
          restoredQueue.items.first.promptText,
          equals('Queued next step across restart'),
        );
      },
    );
  });
}
