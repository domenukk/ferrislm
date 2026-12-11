import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_list_view.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/compaction_card.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/inbox_wakeup_banner.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/scroll_anchor_provider.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

void main() {
  group('CompactionCard widget tests (L42.10)', () {
    testWidgets(
      'renders token savings badge, bookmarks chip, key prompts chip, and toggles summary preview expansion',
      (WidgetTester tester) async {
        const previewText =
            'Preserved root cause in crates/flm-model/src/graph.rs:549 and 2 user constraints.';

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: CompactionCard(
                beforeTokens: 7840,
                afterTokens: 2120,
                preservedBookmarksCount: 3,
                preservedUserPromptsCount: 2,
                summaryPreview: previewText,
              ),
            ),
          ),
        );

        // Verify header and badges
        expect(
          find.text(StringConstants.cleanContextCompactedTitle),
          findsOneWidget,
        );
        expect(find.byIcon(Icons.bolt_rounded), findsOneWidget);
        expect(find.text('7840 -> 2120 (-73%)'), findsOneWidget);
        expect(find.text('3 Bookmarks Preserved'), findsOneWidget);
        expect(find.byIcon(Icons.bookmark_outline_rounded), findsOneWidget);
        expect(find.text('2 Key Prompts Retained'), findsOneWidget);
        expect(find.byIcon(Icons.person_outline_rounded), findsOneWidget);

        // Summary preview should be hidden initially
        expect(find.text(previewText), findsNothing);

        // Tap card to expand drawer
        await tester.tap(find.byType(CompactionCard));
        await tester.pumpAndSettle();

        expect(find.text('Summary Preview'), findsOneWidget);
        expect(find.text(previewText), findsOneWidget);

        // Tap again to collapse
        await tester.tap(find.byType(CompactionCard));
        await tester.pumpAndSettle();

        expect(find.text(previewText), findsNothing);
      },
    );

    testWidgets(
      'MessageBubble renders CompactionCard for summary/compaction messages',
      (WidgetTester tester) async {
        final msg = ChatMessage(
          id: 'comp_1',
          role: MessageRole.system,
          content: 'Summary of evicted turns',
          createdAt: DateTime(2026, 9, 17),
          compactionInfo: const CompactionInfo(
            beforeTokens: 10000,
            afterTokens: 2500,
            preservedBookmarksCount: 4,
            preservedUserPromptsCount: 1,
            summaryPreview: 'Compacted 12 turns',
          ),
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(body: MessageBubble(message: msg)),
            ),
          ),
        );

        expect(find.byType(CompactionCard), findsOneWidget);
        expect(find.text('10000 -> 2500 (-75%)'), findsOneWidget);
        expect(find.text('4 Bookmarks Preserved'), findsOneWidget);
        expect(find.text('1 Key Prompts Retained'), findsOneWidget);
      },
    );

    testWidgets(
      'CompactionCard hides zero-token badge and zero-count chips, and MessageBubble renders InboxWakeupBanner instead of raw XML',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    const CompactionCard(
                      beforeTokens: 0,
                      afterTokens: 742,
                      preservedBookmarksCount: 0,
                      preservedUserPromptsCount: 0,
                      summaryPreview: 'Summary text',
                    ),
                    MessageBubble(
                      message: ChatMessage(
                        id: 'wakeup_1',
                        role: MessageRole.user,
                        content:
                            '<inbox_batch> <event priority="P3_BackgroundTerminal" id="msg_000001">{"handle":"tmr_0001","label":"timer","is_error":false,"total_output_bytes":30,"output_window":{"status":"complete_inline","body":"1-second verification reminder"}}</event> </inbox_batch>',
                        createdAt: DateTime(2026, 12, 5),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        );

        expect(find.textContaining('0 -> 742'), findsNothing);
        expect(find.textContaining('0 Bookmarks Preserved'), findsNothing);
        expect(find.textContaining('0 Key Prompts Retained'), findsNothing);
        expect(find.byKey(InboxWakeupBanner.bannerKey), findsOneWidget);
        expect(
          find.text('Timer · 1-second verification reminder'),
          findsOneWidget,
        );
        expect(find.textContaining('<inbox_batch>'), findsNothing);
      },
    );
  });

  group('Human Prompt Anchoring & Floating ↑ Last Prompt button (L42.12)', () {
    testWidgets(
      'MessageBubble renders user prompt text cleanly without Prompt #N badge',
      (WidgetTester tester) async {
        final userMsg = ChatMessage(
          id: 'u_1',
          role: MessageRole.user,
          content: 'Optimize the FlashAttention kernel',
          createdAt: DateTime(2026, 9, 17),
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: MessageBubble(message: userMsg, promptNumber: 2),
              ),
            ),
          ),
        );

        expect(find.text('👤 Prompt #2'), findsNothing);
        expect(find.text('Optimize the FlashAttention kernel'), findsOneWidget);
      },
    );

    testWidgets(
      'MessageListView shows floating ↑ Last Prompt button when scrolled up and jumps to last user prompt',
      (WidgetTester tester) async {
        final scrollController = ScrollController();
        final messages = <ChatMessage>[
          ChatMessage(
            id: 'u_1',
            role: MessageRole.user,
            content: 'First human prompt at top',
            createdAt: DateTime(2026, 9, 17, 10, 0),
          ),
          ChatMessage(
            id: 'a_1',
            role: MessageRole.assistant,
            content: 'Assistant response one\n' * 20,
            createdAt: DateTime(2026, 9, 17, 10, 1),
          ),
          ChatMessage(
            id: 'u_2',
            role: MessageRole.user,
            content: 'Second human prompt target',
            createdAt: DateTime(2026, 9, 17, 10, 2),
          ),
          ChatMessage(
            id: 'a_2',
            role: MessageRole.assistant,
            content: 'Assistant long trajectory output line\n' * 40,
            createdAt: DateTime(2026, 9, 17, 10, 3),
          ),
        ];

        final container = ProviderContainer();
        addTearDown(container.dispose);
        addTearDown(scrollController.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  height: 400,
                  child: MessageListView(
                    messages: messages,
                    scrollController: scrollController,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Simulate scrolled up state
        container
            .read(scrollAnchorProvider.notifier)
            .handleScrollDelta(500.0, 100.0);
        await tester.pumpAndSettle();

        expect(find.text(StringConstants.jumpToLastPrompt), findsOneWidget);

        // Tap Last Prompt button
        await tester.tap(find.text(StringConstants.jumpToLastPrompt));
        await tester.pumpAndSettle();

        expect(find.text('Second human prompt target'), findsOneWidget);
      },
    );

    testWidgets(
      'MessageListView paginates trajectory on demand from the backend store without loading all turns at once',
      (WidgetTester tester) async {
        const kTotalSeededMessages = 120;
        const kPageSize = 50;
        const kFirstPageOldestIdx = kTotalSeededMessages - kPageSize;
        const kSecondPageLoadedCount = kPageSize * 2;
        const kSecondPageOldestIdx =
            kTotalSeededMessages - kSecondPageLoadedCount;
        const kViewportHeight = 500.0;
        const kSeededEffectiveTokens = 0;

        final scrollController = ScrollController();
        const convId = 'conv_long_120';
        final backend = MockBackendService.instant(
          initialConversations: <ConversationSummary>[
            ConversationSummary(
              id: const ConversationId(field0: convId),
              title: 'Long Trajectory',
              createdAt: BigInt.zero,
              updatedAt: BigInt.zero,
              messageCount: BigInt.from(kTotalSeededMessages),
              activeBranch: const BranchId(field0: 'main'),
              preset: const PresetId(field0: 'default'),
            ),
          ],
        );
        final baseSecs = DateTime(2026, 9, 17, 10, 0).millisecondsSinceEpoch ~/
            Duration.millisecondsPerSecond;
        backend.seedTrajectory(
          convId,
          List<TrajectoryMessage>.generate(
            kTotalSeededMessages,
            (i) => TrajectoryMessage(
              id: MessageId(field0: 'traj_$i'),
              role: i.isEven ? Role.user : Role.assistant,
              content: <ContentPart>[
                ContentPart.text('Trajectory message #$i'),
              ],
              createdAtSecs: BigInt.from(baseSecs + i),
              model: null,
              completionTokenCount: null,
              stats: null,
              executionStatus: null,
              attachments: const <AttachmentRef>[],
              siblingBranches: const <BranchId>[BranchId(field0: 'main')],
              activeSiblingIndex: BigInt.zero,
              effectiveTokens: kSeededEffectiveTokens,
            ),
          ),
        );

        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
        );
        addTearDown(container.dispose);
        addTearDown(scrollController.dispose);

        await container
            .read(chatProvider.notifier)
            .loadConversation(convId, pageSize: kPageSize);

        expect(container.read(chatProvider).messages.length, kPageSize);
        expect(container.read(chatProvider).hasMoreOlderMessages, isTrue);
        expect(
          container.read(chatProvider).oldestLoadedMessageIndex,
          kFirstPageOldestIdx,
        );
        expect(
          container.read(chatProvider).totalTrajectoryMessageCount,
          kTotalSeededMessages,
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  height: kViewportHeight,
                  child: Consumer(
                    builder: (context, ref, _) {
                      final state = ref.watch(chatProvider);
                      return MessageListView(
                        messages: state.messages,
                        scrollController: scrollController,
                      );
                    },
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('load_older_messages_banner')),
          findsOneWidget,
        );

        // Tap banner to page in older messages on demand
        await tester.tap(find.byKey(const Key('load_older_messages_banner')));
        await tester.pumpAndSettle();

        expect(
          container.read(chatProvider).messages.length,
          kSecondPageLoadedCount,
        );
        expect(
          container.read(chatProvider).oldestLoadedMessageIndex,
          kSecondPageOldestIdx,
        );
        expect(container.read(chatProvider).hasMoreOlderMessages, isTrue);

        // Page in final slice
        await container.read(chatProvider.notifier).loadOlderMessagesPage();
        await tester.pumpAndSettle();

        expect(
          container.read(chatProvider).messages.length,
          kTotalSeededMessages,
        );
        expect(container.read(chatProvider).oldestLoadedMessageIndex, 0);
        expect(container.read(chatProvider).hasMoreOlderMessages, isFalse);
        expect(container.read(chatProvider).messages.first.id, 'traj_0');
        expect(
          container.read(chatProvider).messages.last.id,
          'traj_${kTotalSeededMessages - 1}',
        );
      },
    );
  });
}
