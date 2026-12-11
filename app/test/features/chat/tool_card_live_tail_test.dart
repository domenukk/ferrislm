import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_card.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  testWidgets(
    'Collapsed running ToolCard renders bounded TOOL_CARD_TAIL_LINES live tail, spinner, and Stop button; expand shows full ring buffer with stdout/stderr coloring',
    (WidgetTester tester) async {
      final List<ToolStreamLine> lines = <ToolStreamLine>[
        for (int i = 1; i <= 10; i++)
          if (i == 9)
            ToolStreamLine.stderr('error: line $i')
          else
            ToolStreamLine.stdout('output line $i'),
      ];

      String? stoppedCallId;
      final ToolExecution execution = ToolExecution(
        id: 'call_live_1',
        name: 'shell',
        rawArgs: '{"command":"cargo test"}',
        lifecycle: ToolLifecycleState.running,
        isCollapsed: true,
        streamLines: lines,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ToolCard(
              tool: execution,
              onStopToolCall: (String id) {
                stoppedCallId = id;
              },
            ),
          ),
        ),
      );

      // 1. Collapsed running card shows spinner, Stop button, and bounded kToolCardTailLines (6) lines.
      expect(find.byType(CircularProgressIndicator), findsOneWidget);
      expect(
        find.byKey(const Key('stop_tool_call_call_live_1')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('tool_card_live_tail_call_live_1')),
        findsOneWidget,
      );

      // Lines 1..4 are outside the 6-line tail window and must not be rendered in collapsed mode.
      expect(find.text('output line 4'), findsNothing);
      // Lines 5..10 (6 lines) must be rendered in the collapsed live tail.
      expect(find.text('output line 5'), findsOneWidget);
      expect(find.text('error: line 9'), findsOneWidget);
      expect(find.text('output line 10'), findsOneWidget);

      // 2. Clicking Stop triggers `Cancel { ToolCall(id), User }` via `onStopToolCall`.
      await tester.tap(find.byKey(const Key('stop_tool_call_call_live_1')));
      await tester.pump();
      expect(stoppedCallId, equals('call_live_1'));

      // 3. Expanding the card shows the full 10-line ring buffer with distinct stdout/stderr colors.
      await tester.tap(find.text('shell'));
      await tester.pump();

      expect(
        find.byKey(const Key('tool_card_ring_buffer_call_live_1')),
        findsOneWidget,
      );
      expect(find.text('output line 1'), findsOneWidget);
      expect(find.text('output line 10'), findsOneWidget);

      final Text stdoutText = tester.widget<Text>(
        find.byKey(const Key('tool_card_ring_buffer_call_live_1_line_0')),
      );
      final Text stderrText = tester.widget<Text>(
        find.byKey(const Key('tool_card_ring_buffer_call_live_1_line_8')),
      );
      expect(stdoutText.style?.color, isNotNull);
      expect(stderrText.style?.color, isNotNull);
      expect(stderrText.style?.color, isNot(equals(stdoutText.style?.color)));
    },
  );
}
