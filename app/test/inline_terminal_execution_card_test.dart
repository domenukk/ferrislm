import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/chat/widgets/terminal_execution_card.dart';

void main() {
  testWidgets(
    'TerminalExecutionCard renders live 5-line streaming tail preview, '
    '[⏹ Stop] action, and [↗ Open in Terminal #b_N] jump to StudioTab.terminal (L92.D.2)',
    (WidgetTester tester) async {
      TerminalBlockId? stoppedId;
      TerminalBlockId? jumpedBlockId;
      StudioTab? jumpedTab;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: TerminalExecutionCard(
              blockId: const TerminalBlockId(7),
              command: 'cargo test -p flm-agent',
              origin: TerminalExecutionOrigin.agentShell,
              status: TerminalBlockStatus.running,
              outputLines: const <String>[
                'line 1: compiling core',
                'line 2: compiling tokenizer',
                'line 3: compiling agent',
                'line 4: running test 1',
                'line 5: running test 2',
                'line 6: running test 3',
                'line 7: test result: ok',
              ],
              onStop: (TerminalBlockId id) {
                stoppedId = id;
              },
              onOpenInTerminal: (TerminalBlockId id, StudioTab tab) {
                jumpedBlockId = id;
                jumpedTab = tab;
              },
            ),
          ),
        ),
      );

      // Verify 5-line sliding tail window: lines 1 and 2 scrolled out, lines 3..7 are visible.
      expect(find.text('line 1: compiling core'), findsNothing);
      expect(find.text('line 2: compiling tokenizer'), findsNothing);
      expect(find.text('line 3: compiling agent'), findsOneWidget);
      expect(find.text('line 4: running test 1'), findsOneWidget);
      expect(find.text('line 5: running test 2'), findsOneWidget);
      expect(find.text('line 6: running test 3'), findsOneWidget);
      expect(find.text('line 7: test result: ok'), findsOneWidget);

      // Verify Stop button while running.
      expect(find.text('Stop'), findsOneWidget);
      await tester.tap(find.byKey(const Key('inline_terminal_stop_b_7')));
      await tester.pump();
      expect(stoppedId, equals(const TerminalBlockId(7)));

      // Verify Open in Terminal #b_7 switches StudioDrawerPane to StudioTab.terminal and focuses #b_7.
      expect(find.text('Open in Terminal #b_7'), findsOneWidget);
      await tester.tap(find.byKey(const Key('inline_terminal_open_b_7')));
      await tester.pump();
      expect(jumpedBlockId, equals(const TerminalBlockId(7)));
      expect(jumpedTab, equals(StudioTab.terminal));
    },
  );
}
