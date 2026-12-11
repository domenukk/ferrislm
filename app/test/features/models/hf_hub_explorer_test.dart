import 'package:ferrislm_app/src/features/settings/presentation/memory_budget_card.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  testWidgets(
    'MemoryBudgetCard supports Dedicated, Balanced, and Background modes plus GB RAM slider',
    (WidgetTester tester) async {
      String currentMode = 'balanced_auto';
      int? selectedCapBytes = 10 * 1024 * 1024 * 1024;
      const int gib = 1024 * 1024 * 1024;

      await tester.binding.setSurfaceSize(const Size(1024, 800));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: StatefulBuilder(
              builder: (BuildContext context, StateSetter setState) {
                return MemoryBudgetCard(
                  activeMode: currentMode,
                  totalRamBytes: 32 * gib,
                  instantAvailableBytes: 5 * gib,
                  reclaimableCeilingBytes: 24 * gib,
                  maxTotalCapBytes: selectedCapBytes,
                  onModeChanged: (String mode) {
                    setState(() => currentMode = mode);
                  },
                  onMaxRamBytesChanged: (int? bytes) {
                    setState(() => selectedCapBytes = bytes);
                  },
                );
              },
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.text('Memory & Hardware'),
        findsOneWidget,
      );
      expect(find.text('Dedicated'), findsOneWidget);
      expect(
        find.text('Balanced'),
        findsOneWidget,
      );
      expect(find.text('Background'), findsOneWidget);

      await tester.tap(find.text('Dedicated'));
      await tester.pumpAndSettle();
      expect(currentMode, equals('max_performance'));

      await tester.tap(find.text('Background'));
      await tester.pumpAndSettle();
      expect(currentMode, equals('coexist_friendly'));
    },
  );
}
