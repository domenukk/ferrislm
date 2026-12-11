import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_model_binding.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/message_bubble.dart';

void main() {
  group('Per-Message Model Badge (L100.C.2 / L102.G.1)', () {
    testWidgets(
      'MessageModelBadge renders model id and icon for active model binding',
      (WidgetTester tester) async {
        // Memory footprint: < 10 MB widget tree.
        const MessageModelBinding binding = MessageModelBinding(
          modelId: 'edge0-8b',
          backend: 'local_mmap',
          reason: 'user_pinned',
          resolvedAtMs: 1700000000000,
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: Center(
                child: MessageModelBadge(binding: binding),
              ),
            ),
          ),
        );

        // Assert badge is present
        expect(find.byKey(const Key('message_model_badge')), findsOneWidget);
        // Assert model name is rendered
        expect(find.text('edge0-8b'), findsOneWidget);
        expect(find.byIcon(Icons.memory_rounded), findsOneWidget);
      },
    );

    testWidgets(
      'MessageModelBadge renders routing reason when non-default',
      (WidgetTester tester) async {
        // Memory footprint: < 10 MB widget tree.
        const MessageModelBinding binding = MessageModelBinding(
          modelId: 'minicpm5-2b',
          backend: 'local_mmap',
          reason: 'cost_model_favourable',
          resolvedAtMs: 1700000001000,
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: Center(
                child: MessageModelBadge(binding: binding),
              ),
            ),
          ),
        );

        expect(find.byKey(const Key('message_model_badge')), findsOneWidget);
        expect(find.text('minicpm5-2b'), findsOneWidget);
        expect(find.text('· cost_model_favourable'), findsOneWidget);
      },
    );

    testWidgets(
      'ChatMessage carrying MessageModelBinding renders badge inside live MessageBubble',
      (WidgetTester tester) async {
        // Memory footprint: < 15 MB single-message bubble tree.
        final ChatMessage message = ChatMessage(
          id: 'msg_assistant_gemma',
          role: MessageRole.assistant,
          content: 'Response produced under gemma-4-e4b binding.',
          createdAt: DateTime.now(),
          modelBinding: const MessageModelBinding(
            modelId: 'gemma-4-e4b',
            backend: 'local_mmap',
            reason: 'agent_requested',
            resolvedAtMs: 1700000002000,
          ),
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: MessageBubble(message: message),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(MessageBubble), findsOneWidget);
        await tester.tap(
          find.byKey(const Key('toggle_actions_msg_assistant_gemma')),
        );
        await tester.pumpAndSettle();
        expect(find.byType(MessageModelBadge), findsOneWidget);
        expect(
          find.text('Response produced under gemma-4-e4b binding.'),
          findsOneWidget,
        );
        expect(find.byKey(const Key('message_model_badge')), findsOneWidget);
        expect(find.text('gemma-4-e4b'), findsOneWidget);
        expect(find.text('· agent_requested'), findsOneWidget);
      },
    );
  });
}
