import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/terminal/widgets/terminal_command_block_card.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

const TerminalCommandBlock _block = TerminalCommandBlock(
  id: 41,
  command: 'cargo test --release -p flm-ops --lib metal_simdgroup',
  stdout: 'running 6 tests\ntest result: ok. 6 passed',
  durationMs: 1840,
  exitCode: 0,
  engine: TerminalEngineKind.sandboxedShell,
);

void main() {
  for (final Size phone in const <Size>[Size(320, 640), Size(360, 780)]) {
    testWidgets(
      'compact ${phone.width.toInt()} dp phone keeps Attach to chat reachable with zero overflow',
      (WidgetTester tester) async {
        tester.view.physicalSize = phone;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.reset);
        TerminalCommandBlock? attached;
        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark().copyWith(platform: TargetPlatform.iOS),
            home: Scaffold(
              body: Padding(
                padding: const EdgeInsets.all(8),
                child: TerminalCommandBlockCard(
                  block: _block,
                  initiallyCollapsed: true,
                  onAttachBlock: (TerminalCommandBlock b) => attached = b,
                  onLoadIntoConsole: (_) {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        final Finder attach = find.byKey(const Key('attach_block_button_41'));
        expect(attach, findsOneWidget);
        expect(find.byKey(const Key('copy_block_button_41')), findsOneWidget);
        expect(
          find.byKey(const Key('comment_with_ai_button_41')),
          findsOneWidget,
        );
        await tester.tap(attach);
        await tester.pump();
        expect(attached?.id, 41);
      },
    );
  }
}
