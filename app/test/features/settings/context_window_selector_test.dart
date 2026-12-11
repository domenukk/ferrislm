import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/app_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/settings/presentation/context_window_selector.dart';

void main() {
  group('ContextWindowSelector Widget Tests', () {
    testWidgets('renders all available context lengths and selects value', (
      tester,
    ) async {
      int? selectedLength;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ContextWindowSelector(
              selectedLength: 4096,
              availableLengths: AppConstants.supportedContextLengths,
              onSelectLength: (len) => selectedLength = len,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.text(StringConstants.contextWindowSectionTitle),
        findsOneWidget,
      );
      expect(find.text('4K'), findsOneWidget);
      expect(find.text('8K'), findsOneWidget);
      expect(find.text('16K'), findsOneWidget);
      expect(find.text('32K'), findsOneWidget);
      expect(find.text('64K'), findsOneWidget);
      expect(find.text('128K'), findsOneWidget);

      await tester.tap(find.text('128K'));
      await tester.pumpAndSettle();

      expect(selectedLength, equals(131072));
    });
  });
}
