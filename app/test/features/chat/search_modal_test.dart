import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/search_modal.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

const String _kChatConversationId = 'conv-chat-1';
const String _kChatConversationTitle = 'Vulkan Compute Architecture';
const String _kChatHitMessageId = 'msg-1';
const String _kChatHitSnippet =
    'The Vulkan 1.2 compute shader pipeline accelerates MoE routing.';
const String _kArtifactConversationId = 'conv-artifact-2';
const String _kArtifactConversationTitle = 'Interactive Artifact Sandbox';
const String _kArtifactHitSnippet =
    'Generated webview artifact bundle for Vulkan performance chart.';
const String _kMainBranch = 'main';
const String _kPreset = 'default';
const int _kChatHitTimestampSecs = 1726440000;
const int _kArtifactHitTimestampSecs = 1726440100;

ConversationSummary _summary({
  required String id,
  required String title,
  required int updatedAtSecs,
  required int messageCount,
}) =>
    ConversationSummary(
      id: ConversationId(field0: id),
      title: title,
      createdAt: BigInt.from(updatedAtSecs),
      updatedAt: BigInt.from(updatedAtSecs),
      messageCount: BigInt.from(messageCount),
      activeBranch: const BranchId(field0: _kMainBranch),
      preset: const PresetId(field0: _kPreset),
    );

/// Mock backend whose search fake returns one chat hit and one artifact hit.
///
/// Both hits point at conversations that really exist in the mock store, and the chat hit's
/// message is part of the seeded trajectory, so tapping a result loads a real conversation.
class _RichSearchMockBackend extends MockBackendService {
  _RichSearchMockBackend()
      : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          initialConversations: <ConversationSummary>[
            _summary(
              id: _kChatConversationId,
              title: _kChatConversationTitle,
              updatedAtSecs: _kChatHitTimestampSecs,
              messageCount: 1,
            ),
            _summary(
              id: _kArtifactConversationId,
              title: _kArtifactConversationTitle,
              updatedAtSecs: _kArtifactHitTimestampSecs,
              messageCount: 0,
            ),
          ],
        ) {
    seedTrajectory(_kChatConversationId, <TrajectoryMessage>[
      TrajectoryMessage(
        id: const MessageId(field0: _kChatHitMessageId),
        role: Role.assistant,
        content: const <ContentPart>[ContentPart.text(_kChatHitSnippet)],
        createdAtSecs: BigInt.from(_kChatHitTimestampSecs),
        model: null,
        completionTokenCount: null,
        stats: null,
        executionStatus: null,
        attachments: const <AttachmentRef>[],
        siblingBranches: const <BranchId>[BranchId(field0: _kMainBranch)],
        activeSiblingIndex: BigInt.zero,
        effectiveTokens: 16,
      ),
    ]);
  }

  @override
  Future<List<ConversationSearchResult>> searchConversations(
    String query, {
    int limit = 50,
  }) async {
    final q = query.trim().toLowerCase();
    if (q.isEmpty || q == 'nonexistent') {
      return <ConversationSearchResult>[];
    }

    return <ConversationSearchResult>[
      ConversationSearchResult(
        conversationId: const ConversationId(field0: _kChatConversationId),
        conversationTitle: _kChatConversationTitle,
        messageId: const MessageId(field0: _kChatHitMessageId),
        role: Role.assistant,
        score: 0.98,
        snippet: _kChatHitSnippet,
        highlightOffsets: <HighlightOffset>[
          HighlightOffset(start: BigInt.from(4), end: BigInt.from(10)),
        ],
        timestamp: BigInt.from(_kChatHitTimestampSecs),
      ),
      ConversationSearchResult(
        conversationId: const ConversationId(field0: _kArtifactConversationId),
        conversationTitle: _kArtifactConversationTitle,
        messageId: null,
        role: null,
        score: 0.85,
        snippet: _kArtifactHitSnippet,
        highlightOffsets: const <HighlightOffset>[],
        timestamp: BigInt.from(_kArtifactHitTimestampSecs),
      ),
    ];
  }
}

void main() {
  group('SearchModal Full-Text Search Tests', () {
    testWidgets(
      'renders empty prompt initially and clears input via clear icon button',
      (tester) async {
        final backend = _RichSearchMockBackend();

        await tester.pumpWidget(
          ProviderScope(
            overrides: [backendServiceProvider.overrideWithValue(backend)],
            child: const MaterialApp(home: Scaffold(body: SearchModal())),
          ),
        );
        await tester.pumpAndSettle();

        // Empty state message should be visible
        expect(find.text(StringConstants.searchEmptyPrompt), findsOneWidget);
        expect(find.byIcon(Icons.clear), findsNothing);

        // Type into search field
        await tester.enterText(find.byType(TextField), 'Vulkan');
        await tester.pump(const Duration(milliseconds: 200));
        await tester.pumpAndSettle();

        // Clear button should appear and results should be shown
        expect(find.byIcon(Icons.clear), findsOneWidget);
        expect(find.text('Vulkan Compute Architecture'), findsOneWidget);
        expect(find.text('Interactive Artifact Sandbox'), findsOneWidget);

        // Tap clear button
        await tester.tap(find.byIcon(Icons.clear));
        await tester.pumpAndSettle();

        expect(find.text(StringConstants.searchEmptyPrompt), findsOneWidget);
        expect(find.byIcon(Icons.clear), findsNothing);
      },
    );

    testWidgets('renders no-results message when backend returns empty list', (
      tester,
    ) async {
      final backend = _RichSearchMockBackend();

      await tester.pumpWidget(
        ProviderScope(
          overrides: [backendServiceProvider.overrideWithValue(backend)],
          child: const MaterialApp(home: Scaffold(body: SearchModal())),
        ),
      );
      await tester.pumpAndSettle();

      await tester.enterText(find.byType(TextField), 'nonexistent');
      await tester.pump(const Duration(milliseconds: 200));
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.searchNoResults), findsOneWidget);
    });

    testWidgets(
      'filter chips filter results between All, Chats, and Artifacts',
      (tester) async {
        final backend = _RichSearchMockBackend();

        await tester.pumpWidget(
          ProviderScope(
            overrides: [backendServiceProvider.overrideWithValue(backend)],
            child: const MaterialApp(home: Scaffold(body: SearchModal())),
          ),
        );
        await tester.pumpAndSettle();

        await tester.enterText(find.byType(TextField), 'Vulkan');
        await tester.pump(const Duration(milliseconds: 200));
        await tester.pumpAndSettle();

        // Both items visible under 'All'
        expect(find.text('Vulkan Compute Architecture'), findsOneWidget);
        expect(find.text('Interactive Artifact Sandbox'), findsOneWidget);

        // Switch filter chip to 'Chats' (only items with non-null role)
        await tester.tap(find.text(StringConstants.searchFilterChats));
        await tester.pumpAndSettle();
        expect(find.text('Vulkan Compute Architecture'), findsOneWidget);
        expect(find.text('Interactive Artifact Sandbox'), findsNothing);

        // Switch filter chip to 'Artifacts' (only snippets containing 'artifact')
        await tester.tap(find.text(StringConstants.searchFilterArtifacts));
        await tester.pumpAndSettle();
        expect(find.text('Vulkan Compute Architecture'), findsNothing);
        expect(find.text('Interactive Artifact Sandbox'), findsOneWidget);

        // Switch back to 'All'
        await tester.tap(find.text(StringConstants.searchFilterAll));
        await tester.pumpAndSettle();
        expect(find.text('Vulkan Compute Architecture'), findsOneWidget);
        expect(find.text('Interactive Artifact Sandbox'), findsOneWidget);
      },
    );

    testWidgets('tapping a search result pops modal and loads conversation', (
      tester,
    ) async {
      final backend = _RichSearchMockBackend();

      await tester.pumpWidget(
        ProviderScope(
          overrides: [backendServiceProvider.overrideWithValue(backend)],
          child: MaterialApp(
            home: Builder(
              builder: (context) => Scaffold(
                body: ElevatedButton(
                  onPressed: () => SearchModal.show(context),
                  child: const Text('Open Search'),
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text('Open Search'));
      await tester.pumpAndSettle();

      expect(find.byType(SearchModal), findsOneWidget);

      await tester.enterText(find.byType(TextField), 'Vulkan');
      await tester.pump(const Duration(milliseconds: 200));
      await tester.pumpAndSettle();

      // Tap first search result
      await tester.tap(find.text('Vulkan Compute Architecture'));
      await tester.pumpAndSettle();

      // Modal should be closed
      expect(find.byType(SearchModal), findsNothing);

      // The chat provider must have loaded the real conversation from the mock store.
      final container = ProviderScope.containerOf(
        tester.element(find.byType(Scaffold)),
      );
      final chatState = container.read(chatProvider);
      expect(chatState.errorMessage, isNull);
      expect(chatState.conversationId, equals(_kChatConversationId));
      expect(chatState.conversationTitle, equals(_kChatConversationTitle));
      expect(chatState.messages, hasLength(1));
      expect(chatState.messages.single.content, equals(_kChatHitSnippet));
    });
  });
}
