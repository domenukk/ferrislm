import 'dart:ui';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/conversation/models/conversation_item.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_list_item.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_list_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('Conversation Pinning, Active Agent Trickle-to-Top & Archiving', () {
    test(
      'Pinned conversations stay at top, active unpinned agents trickle above idle chats, and archived chats sort out',
      () {
        final DateTime base = DateTime.fromMillisecondsSinceEpoch(100000);
        final ConversationItem idleRecent = ConversationItem(
          id: 'idle_recent',
          title: 'Idle Recent Chat',
          createdAt: base,
          updatedAt: base.add(const Duration(minutes: 10)),
          lastActivityAt: base.add(const Duration(minutes: 10)),
          messageCount: 4,
          activeBranch: 'main',
          preset: 'default',
        );
        final ConversationItem olderActiveAgent = ConversationItem(
          id: 'active_agent_old',
          title: 'Active Background Agent',
          createdAt: base,
          updatedAt: base.add(const Duration(minutes: 1)),
          lastActivityAt: base.add(const Duration(minutes: 1)),
          messageCount: 6,
          activeBranch: 'main',
          preset: 'default',
          liveState: const ConversationRunningToolsState(
            toolName: 'file_read',
          ),
        );
        final ConversationItem pinnedOlder = ConversationItem(
          id: 'pinned_older',
          title: 'Pinned Top Chat',
          createdAt: base,
          updatedAt: base,
          lastActivityAt: base,
          messageCount: 2,
          activeBranch: 'main',
          preset: 'default',
          isPinned: true,
        );
        final ConversationItem archivedChat = ConversationItem(
          id: 'archived_chat',
          title: 'Archived Chat',
          createdAt: base,
          updatedAt: base.add(const Duration(minutes: 30)),
          lastActivityAt: base.add(const Duration(minutes: 30)),
          messageCount: 8,
          activeBranch: 'main',
          preset: 'default',
          isArchived: true,
        );

        final List<ConversationItem> sorted = <ConversationItem>[
          idleRecent,
          archivedChat,
          olderActiveAgent,
          pinnedOlder,
        ]..sort(ConversationItem.compareOverviewOrder);

        // 1. Pinned chat is #1.
        // 2. Unpinned active agent (`olderActiveAgent`) trickles to #2 ahead of `idleRecent` (#3)!
        // 3. Archived chat sorts last (#4).
        expect(
          sorted.map((c) => c.id).toList(),
          equals(<String>[
            'pinned_older',
            'active_agent_old',
            'idle_recent',
            'archived_chat',
          ]),
        );
      },
    );

    test(
        'Strict total ordering hierarchy: Decision > Pinned > Running > Activity DESC > ID ASC',
        () {
      final DateTime base = DateTime.fromMillisecondsSinceEpoch(1000000);

      final ConversationItem decisionChat = ConversationItem(
        id: 'c_decision',
        title: 'Needs Decision',
        createdAt: base,
        updatedAt: base,
        messageCount: 1,
        activeBranch: 'main',
        preset: 'default',
        liveState: const ConversationAwaitingDecisionState(
          kind: PendingDecisionKindModel.askQuestion,
          promptPreview: 'Continue?',
        ),
      );

      final ConversationItem pinned1 = ConversationItem(
        id: 'c_pinned_newer',
        title: 'Pinned Newer',
        createdAt: base,
        updatedAt: base.add(const Duration(minutes: 5)),
        lastActivityAt: base.add(const Duration(minutes: 5)),
        messageCount: 1,
        activeBranch: 'main',
        preset: 'default',
        isPinned: true,
      );

      final ConversationItem pinned2 = ConversationItem(
        id: 'c_pinned_older',
        title: 'Pinned Older',
        createdAt: base,
        updatedAt: base.add(const Duration(minutes: 2)),
        lastActivityAt: base.add(const Duration(minutes: 2)),
        messageCount: 1,
        activeBranch: 'main',
        preset: 'default',
        isPinned: true,
      );

      final ConversationItem runningChat = ConversationItem(
        id: 'c_running',
        title: 'Running Agent',
        createdAt: base,
        updatedAt: base.add(const Duration(minutes: 1)),
        lastActivityAt: base.add(const Duration(minutes: 1)),
        messageCount: 1,
        activeBranch: 'main',
        preset: 'default',
        liveState: const ConversationGeneratingState(),
      );

      final ConversationItem idle1 = ConversationItem(
        id: 'c_idle_a',
        title: 'Idle Newer',
        createdAt: base,
        updatedAt: base.add(const Duration(minutes: 10)),
        lastActivityAt: base.add(const Duration(minutes: 10)),
        messageCount: 1,
        activeBranch: 'main',
        preset: 'default',
      );

      final ConversationItem idle2 = ConversationItem(
        id: 'c_idle_b',
        title: 'Idle Tie Older',
        createdAt: base,
        updatedAt: base.add(const Duration(minutes: 3)),
        lastActivityAt: base.add(const Duration(minutes: 3)),
        messageCount: 1,
        activeBranch: 'main',
        preset: 'default',
      );

      final List<ConversationItem> items = <ConversationItem>[
        idle2,
        pinned2,
        idle1,
        decisionChat,
        runningChat,
        pinned1,
      ]..sort(ConversationItem.compareOverviewOrder);

      expect(
        items.map((c) => c.id).toList(),
        equals(<String>[
          'c_decision',
          'c_pinned_newer',
          'c_pinned_older',
          'c_running',
          'c_idle_a',
          'c_idle_b',
        ]),
      );
    });

    test(
        'ConversationListNotifier: togglePin, toggleArchive, and mutual exclusion',
        () async {
      final DateTime base = DateTime.fromMillisecondsSinceEpoch(5000000);
      final ConversationItem chatA = ConversationItem(
        id: 'chat_a',
        title: 'Chat A',
        createdAt: base,
        updatedAt: base.add(const Duration(minutes: 1)),
        lastActivityAt: base.add(const Duration(minutes: 1)),
        messageCount: 2,
        activeBranch: 'main',
        preset: 'default',
      );
      final ConversationItem chatB = ConversationItem(
        id: 'chat_b',
        title: 'Chat B',
        createdAt: base,
        updatedAt: base.add(const Duration(minutes: 5)),
        lastActivityAt: base.add(const Duration(minutes: 5)),
        messageCount: 4,
        activeBranch: 'main',
        preset: 'default',
      );

      final mockBackend = MockBackendService();
      final container = ProviderContainer(
        overrides: [backendServiceProvider.overrideWithValue(mockBackend)],
      );
      addTearDown(container.dispose);

      final notifier = container.read(conversationListProvider.notifier);
      // Manually set initial state
      notifier.state = notifier.state.copyWith(
        conversations: <ConversationItem>[chatA, chatB],
      );

      // Initially chat_b (newer) is #1, chat_a is #2
      expect(
        notifier.state.filteredConversations.map((c) => c.id).toList(),
        equals(<String>['chat_b', 'chat_a']),
      );

      // Pin chat_a -> chat_a must jump to #1!
      notifier.togglePin('chat_a');
      expect(
        notifier.state.filteredConversations.map((c) => c.id).toList(),
        equals(<String>['chat_a', 'chat_b']),
      );
      expect(
          notifier.state.conversations
              .firstWhere((c) => c.id == 'chat_a')
              .isPinned,
          isTrue);

      // Archive chat_a -> archiving MUST automatically unpin chat_a!
      notifier.toggleArchive('chat_a');
      final archivedTarget =
          notifier.state.conversations.firstWhere((c) => c.id == 'chat_a');
      expect(archivedTarget.isArchived, isTrue);
      expect(archivedTarget.isPinned, isFalse,
          reason: 'Archiving must unpin chat');
      expect(notifier.state.archivedCount, equals(1));

      // With showArchived = false (default), chat_a is filtered out
      expect(
        notifier.state.filteredConversations.map((c) => c.id).toList(),
        equals(<String>['chat_b']),
      );

      // Switch to archived view: only chat_a is visible
      notifier.setShowArchived(true);
      expect(
        notifier.state.filteredConversations.map((c) => c.id).toList(),
        equals(<String>['chat_a']),
      );

      // Pin chat_a while in archive -> pinning MUST automatically unarchive chat_a!
      notifier.togglePin('chat_a');
      final unarchivedTarget =
          notifier.state.conversations.firstWhere((c) => c.id == 'chat_a');
      expect(unarchivedTarget.isPinned, isTrue);
      expect(unarchivedTarget.isArchived, isFalse,
          reason: 'Pinning an archived chat must unarchive it');
      expect(notifier.state.archivedCount, equals(0));
    });

    test('ConversationListNotifier: peeking vs interacting activity ordering',
        () async {
      final DateTime base = DateTime.fromMillisecondsSinceEpoch(10000000);
      final ConversationItem olderChat = ConversationItem(
        id: 'chat_old',
        title: 'Old Reference Chat',
        createdAt: base,
        updatedAt: base.add(const Duration(minutes: 1)),
        lastActivityAt: base.add(const Duration(minutes: 1)),
        messageCount: 5,
        activeBranch: 'main',
        preset: 'default',
        unreadTurnCount: 2,
        unreadBadge: UnreadBadgeKindModel.completedUnread,
      );
      final ConversationItem newerChat = ConversationItem(
        id: 'chat_new',
        title: 'New Active Chat',
        createdAt: base,
        updatedAt: base.add(const Duration(minutes: 10)),
        lastActivityAt: base.add(const Duration(minutes: 10)),
        messageCount: 2,
        activeBranch: 'main',
        preset: 'default',
      );

      final container = ProviderContainer(
        overrides: [
          backendServiceProvider.overrideWithValue(MockBackendService())
        ],
      );
      addTearDown(container.dispose);

      final notifier = container.read(conversationListProvider.notifier);
      notifier.state = notifier.state.copyWith(
        conversations: <ConversationItem>[olderChat, newerChat],
      );

      // chat_new is #1, chat_old is #2
      expect(
        notifier.state.filteredConversations.map((c) => c.id).toList(),
        equals(<String>['chat_new', 'chat_old']),
      );

      // Peeking: markConversationReadAt clears unread count but DOES NOT change lastActivityAt!
      final oldActivity = notifier.state.conversations
          .firstWhere((c) => c.id == 'chat_old')
          .lastActivityAt;
      await notifier.markConversationReadAt('chat_old');

      final peeked =
          notifier.state.conversations.firstWhere((c) => c.id == 'chat_old');
      expect(peeked.unreadTurnCount, equals(0));
      expect(peeked.unreadBadge, equals(UnreadBadgeKindModel.none));
      expect(peeked.lastActivityAt, equals(oldActivity),
          reason: 'Peeking must not bump activity time');

      // Ordering is preserved: chat_new is still #1, chat_old is still #2
      expect(
        notifier.state.filteredConversations.map((c) => c.id).toList(),
        equals(<String>['chat_new', 'chat_old']),
      );

      // Interacting: updateMessageCount bumps activity time -> chat_old bubbles to #1!
      notifier.updateMessageCount('chat_old', 6);
      expect(
        notifier.state.filteredConversations.map((c) => c.id).toList(),
        equals(<String>['chat_old', 'chat_new']),
      );
    });

    testWidgets(
      'ConversationListItem renders quick 1-click archive button and rich icon context menu with Pin & Archive',
      (WidgetTester tester) async {
        bool pinnedToggled = false;
        bool archiveToggled = false;

        final ConversationItem item = ConversationItem(
          id: 'conv_1',
          title: 'Architecture Review',
          createdAt: DateTime.fromMillisecondsSinceEpoch(1000),
          updatedAt: DateTime.fromMillisecondsSinceEpoch(2000),
          messageCount: 3,
          activeBranch: 'main',
          preset: 'default',
        );

        tester.view.physicalSize = const Size(1280, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: ConversationListItem(
                conversation: item,
                isSelected: false,
                onSelect: () {},
                onTogglePin: () => pinnedToggled = true,
                onToggleArchive: () => archiveToggled = true,
                onRename: () {},
                onExport: () {},
                onDelete: () {},
              ),
            ),
          ),
        );

        // Unhovered row omits inline quick archive button; hovering on desktop reveals it
        final Finder quickArchive = find.byKey(
          const Key('conversation_quick_archive_conv_1'),
        );
        expect(quickArchive, findsNothing);

        final TestGesture hoverGesture = await tester.createGesture(
          kind: PointerDeviceKind.mouse,
        );
        await hoverGesture.addPointer(location: Offset.zero);
        addTearDown(hoverGesture.removePointer);
        await hoverGesture.moveTo(
          tester.getCenter(find.byType(ConversationListItem)),
        );
        await tester.pump();

        expect(quickArchive, findsOneWidget);
        await tester.tap(quickArchive);
        await tester.pump();
        expect(archiveToggled, isTrue);

        // Open context menu via trailing button and verify Pin & Archive menu items
        await tester.tap(
          find.byKey(const Key('conversation_context_menu_button_conv_1')),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('conversation_menu_pin_conv_1')),
            findsOneWidget);
        expect(find.byKey(const Key('conversation_menu_archive_conv_1')),
            findsOneWidget);

        await tester.tap(find.byKey(const Key('conversation_menu_pin_conv_1')));
        await tester.pumpAndSettle();
        expect(pinnedToggled, isTrue);
      },
    );

    testWidgets(
      'ConversationRail footer switches between active and archived views via toggle button',
      (WidgetTester tester) async {
        final DateTime base = DateTime.now();
        final ConversationItem activeItem = ConversationItem(
          id: 'active_1',
          title: 'Active Research',
          createdAt: base,
          updatedAt: base,
          messageCount: 2,
          activeBranch: 'main',
          preset: 'default',
        );
        final ConversationItem archivedItem = ConversationItem(
          id: 'archived_1',
          title: 'Archived Notes',
          createdAt: base,
          updatedAt: base,
          messageCount: 4,
          activeBranch: 'main',
          preset: 'default',
          isArchived: true,
        );

        final mockBackend = MockBackendService();
        final container = ProviderContainer(
          overrides: [backendServiceProvider.overrideWithValue(mockBackend)],
        );
        addTearDown(container.dispose);

        final notifier = container.read(conversationListProvider.notifier);
        await notifier.loadConversations();
        notifier.state = notifier.state.copyWith(
          conversations: <ConversationItem>[activeItem, archivedItem],
          isLoading: false,
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: ConversationRail(
                  width: 320,
                  isCompact: false,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Active chat is visible, archived chat is hidden
        expect(find.text('Active Research'), findsOneWidget);
        expect(find.text('Archived Notes'), findsNothing);

        // Footer shows Archived (1) toggle button
        final Finder toggleBtn =
            find.byKey(const Key('conversation_rail_toggle_archived_button'));
        expect(toggleBtn, findsOneWidget);
        expect(find.text('Archived (1)'), findsOneWidget);

        // Tap toggle button to view archived conversations
        await tester.tap(toggleBtn);
        await tester.pumpAndSettle();

        // Archived chat is now visible, active chat is hidden
        expect(find.text('Archived Notes'), findsOneWidget);
        expect(find.text('Active Research'), findsNothing);
        expect(find.text('Back to Active'), findsOneWidget);

        // Tap again to switch back
        await tester.tap(toggleBtn);
        await tester.pumpAndSettle();
        expect(find.text('Active Research'), findsOneWidget);
        expect(find.text('Archived Notes'), findsNothing);
      },
    );
  });
}
