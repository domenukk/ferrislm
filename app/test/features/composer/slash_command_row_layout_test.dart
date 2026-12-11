import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/composer/models/slash_command.dart';
import 'package:ferrislm_app/src/features/composer/presentation/slash_command_row.dart';

/// Narrowest viewport the app is expected to lay out on.
const Size _narrowViewport = Size(320.0, 720.0);

/// Horizontal padding the composer overlay applies on each side.
const double _overlayHorizontalPadding = 16.0;

/// Width the row is actually given on the narrowest viewport.
const double _rowWidth = 320.0 - 2 * _overlayHorizontalPadding;

/// A command whose name, signature and category are each long enough that the
/// row cannot fit them at their natural size. Real commands are shorter, which
/// is why an earlier version of this test passed against a broken row.
final SlashCommand _stressCommand = SlashCommand(
  command: '/regenerate-with-alternative-model',
  description: 'Re-run the last turn against a different model',
  usage: '/regenerate-with-alternative-model <model-id>',
  category: 'Model & Runtime Configuration',
  icon: Icons.autorenew,
);

void main() {
  testWidgets('every label in a slash row stays inside the row at 320 dp', (
    WidgetTester tester,
  ) async {
    tester.view.physicalSize = _narrowViewport;
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.reset);

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: Align(
            alignment: Alignment.topCenter,
            child: SizedBox(
              width: _rowWidth,
              child: SlashCommandRow(
                command: _stressCommand,
                onSelect: (_) {},
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    final Rect row = tester.getRect(find.byType(SlashCommandRow));
    // Asserting containment rather than relying on the overflow banner: a
    // child laid out under unbounded constraints reports a box wider than its
    // parent, which is the defect, whether or not the painter complains.
    for (final String label in <String>[
      _stressCommand.command,
      _stressCommand.argSignature,
      _stressCommand.category,
      _stressCommand.description,
    ]) {
      final Finder finder = find.text(label);
      expect(finder, findsOneWidget, reason: 'missing label: $label');
      expect(
        tester.getRect(finder).right,
        lessThanOrEqualTo(row.right),
        reason: '"$label" is laid out past the right edge of its row',
      );
    }
  });
}
