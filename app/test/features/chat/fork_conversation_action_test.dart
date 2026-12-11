import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_actions_bar.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';

void main() {
  group('L158.B.1 Universal Conversation Forking UI Tests', () {
    testWidgets('renders fork branch button and fires onForkBranch callback', (
      WidgetTester tester,
    ) async {
      var forked = false;
      final msg = ChatMessage(
        id: 'msg_branch_source_1',
        role: MessageRole.assistant,
        content: 'Candidate plan for database migration',
        createdAt: DateTime.now(),
      );

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: MessageActionsBar(
                message: msg,
                onForkBranch: () {
                  forked = true;
                },
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final forkBtn = find.byTooltip(StringConstants.forkBranch);
      expect(forkBtn, findsOneWidget);
      expect(find.byIcon(Icons.call_split_rounded), findsOneWidget);

      await tester.tap(forkBtn);
      await tester.pumpAndSettle();

      expect(forked, isTrue);
    });

    testWidgets(
      'forkConversation invokes backend service and opens forked conversation',
      (WidgetTester tester) async {
        final mockBackend = MockBackendService();
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(mockBackend),
          ],
        );
        addTearDown(container.dispose);

        // Pre-populate an active conversation.
        final initialConvId = await mockBackend.createConversation('default');
        await container
            .read(chatProvider.notifier)
            .loadConversation(initialConvId);

        final forkedId =
            await container.read(chatProvider.notifier).forkConversation(
                  fromMessageId: 'msg_root_0',
                  title: 'Forked Investigation',
                );

        expect(forkedId, isNotNull);
        final forkedSummary = await mockBackend.getConversation(forkedId!);
        expect(forkedSummary.title, equals('Forked Investigation'));
      },
    );
  });
}
