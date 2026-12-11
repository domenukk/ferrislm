import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_model_binding.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_list_view.dart';
import '../../helpers/mock_backend_service.dart';

final DateTime _ts = DateTime.utc(2026, 10, 31, 2, 0);

ChatMessage _makeTurnMessage(int i) {
  final bool isUser = i.isEven;
  return ChatMessage(
    id: 'turn_$i',
    role: isUser ? MessageRole.user : MessageRole.assistant,
    content: isUser
        ? 'User question #$i'
        : 'Assistant response #$i with enough vertical height to fill the viewport.\n\nSecond paragraph for turn #$i.',
    createdAt: _ts.add(Duration(minutes: i)),
    modelBinding: isUser
        ? null
        : const MessageModelBinding(
            modelId: 'Qwen3.5-0.8B-MLX-4bit',
            backend: 'wgpu_metal',
            reason: 'Pinned',
            resolvedAtMs: 1761876000000,
          ),
    stats: isUser
        ? null
        : const MessageStats(
            promptTokens: 32,
            completionTokens: 48,
            totalDuration: Duration(milliseconds: 520),
            tokensPerSecond: 62.5,
            modelId: 'Qwen3.5-0.8B-MLX-4bit',
          ),
  );
}

void main() {
  group(
      'Chat message info persistence, last-item reveal, and multi-copy newlines',
      () {
    testWidgets(
      'opened chat info stays open across outside drags and large scroll excursions',
      (WidgetTester tester) async {
        final scrollController = ScrollController();
        addTearDown(scrollController.dispose);

        final messages = List<ChatMessage>.generate(24, _makeTurnMessage);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  width: 390,
                  height: 460,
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

        // Tap assistant turn_1 to open its info header + stats/actions bar.
        final Finder toggleTurn1 =
            find.byKey(const Key('toggle_actions_turn_1'));
        expect(toggleTurn1, findsOneWidget);
        final Offset topLeft = tester.getTopLeft(toggleTurn1);
        await tester.tapAt(topLeft + const Offset(24, 14));
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('message_stats_pill_turn_1')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('bubble_turn_metadata_btn_turn_1')),
          findsOneWidget,
        );

        // Start a scroll gesture outside turn_1 and scroll far down so turn_1 leaves the viewport,
        // then scroll back up to the top — turn_1's opened info must remain open.
        await tester.drag(find.byType(ListView), const Offset(0, -1400));
        await tester.pumpAndSettle();
        expect(scrollController.offset, greaterThan(600));

        scrollController.jumpTo(0);
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('message_stats_pill_turn_1')),
          findsOneWidget,
          reason:
              'Opened message info must stay open after scrolling away and back',
        );
        expect(
          find.byKey(const Key('bubble_turn_metadata_btn_turn_1')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'tapping/opening info on the last message scrolls to show all of the opened info',
      (WidgetTester tester) async {
        final scrollController = ScrollController();
        addTearDown(scrollController.dispose);

        final messages = List<ChatMessage>.generate(12, _makeTurnMessage);
        const String lastId = 'turn_11';

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  width: 390,
                  height: 420,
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

        // Scroll to the bottom before tapping the last message.
        scrollController.jumpTo(scrollController.position.maxScrollExtent);
        await tester.pumpAndSettle();

        final Finder toggleLast =
            find.byKey(const Key('toggle_actions_$lastId'));
        expect(toggleLast, findsOneWidget);
        final Offset topLeft = tester.getTopLeft(toggleLast);
        await tester.tapAt(topLeft + const Offset(24, 14));
        await tester.pump(const Duration(milliseconds: 250));
        await tester.pumpAndSettle();

        final Finder statsPill =
            find.byKey(const Key('message_stats_pill_$lastId'));
        expect(statsPill, findsOneWidget);

        // The bottom of the newly expanded stats/actions bar on the last message
        // must lie completely inside the 420px MessageListView viewport.
        final Rect viewportRect = tester.getRect(find.byType(MessageListView));
        final Rect statsRect = tester.getRect(statsPill);
        expect(
          statsRect.bottom,
          lessThanOrEqualTo(viewportRect.bottom + 0.5),
          reason:
              'All of the opened info on the last message must be scrolled into view',
        );
        expect(
          scrollController.position.maxScrollExtent - scrollController.offset,
          lessThan(1.0),
        );
      },
    );

    testWidgets(
      'selecting and copying multiple messages, paragraphs, list items, and code lines preserves newlines',
      (WidgetTester tester) async {
        final List<String> copied = <String>[];
        tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
          SystemChannels.platform,
          (MethodCall call) async {
            if (call.method == 'Clipboard.setData') {
              final args = call.arguments as Map<Object?, Object?>;
              copied.add(args['text']! as String);
            }
            return null;
          },
        );
        addTearDown(
          () => tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
            SystemChannels.platform,
            null,
          ),
        );

        final scrollController = ScrollController();
        addTearDown(scrollController.dispose);

        final messages = <ChatMessage>[
          ChatMessage(
            id: 'copy_u1',
            role: MessageRole.user,
            content: 'First user prompt',
            createdAt: _ts,
          ),
          ChatMessage(
            id: 'copy_a1',
            role: MessageRole.assistant,
            content:
                'Alpha paragraph.\n\nBeta paragraph.\n\n- Item one\n- Item two\n\n```rust\nlet a = 1;\nlet b = 2;\n```',
            createdAt: _ts.add(const Duration(seconds: 5)),
          ),
          ChatMessage(
            id: 'copy_u2',
            role: MessageRole.user,
            content: 'Second user prompt',
            createdAt: _ts.add(const Duration(seconds: 10)),
          ),
        ];

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  width: 600,
                  height: 800,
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

        await tester.tap(find.text('First user prompt'));
        await tester.pumpAndSettle();

        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyEvent(LogicalKeyboardKey.keyA);
        await tester.sendKeyEvent(LogicalKeyboardKey.keyC);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await tester.pumpAndSettle();

        expect(copied, isNotEmpty);
        final String text = copied.last;

        // Distinct messages separated by blank lines (\n\n):
        expect(text, contains('First user prompt\n\nAlpha paragraph.'));
        expect(text, contains('let b = 2;\n\nSecond user prompt'));
        // Paragraphs separated by \n\n:
        expect(text, contains('Alpha paragraph.\n\nBeta paragraph.'));
        // List items separated by \n (and bullet separated by space):
        expect(text, contains('• Item one\n• Item two'));
        // Code lines separated by \n without line-number gutter or header pollution:
        expect(text, contains('let a = 1;\nlet b = 2;'));
        expect(text, isNot(contains('rust ·')));
      },
    );
  });
}
