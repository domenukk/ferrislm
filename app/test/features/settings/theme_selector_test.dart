import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/theme/theme_provider.dart';
import 'package:ferrislm_app/src/features/settings/presentation/theme_selector.dart';

void main() {
  Future<ProviderContainer> pumpSelector(WidgetTester tester) async {
    final container = ProviderContainer();
    addTearDown(container.dispose);
    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: const MaterialApp(home: Scaffold(body: ThemeSelector())),
      ),
    );
    return container;
  }

  group('ThemeSelector', () {
    testWidgets(
      'renders one chip per AppThemeMode under the Appearance title',
      (tester) async {
        await pumpSelector(tester);

        expect(
          find.text(StringConstants.appearanceSectionTitle),
          findsOneWidget,
        );
        for (final mode in AppThemeMode.values) {
          final chipFinder = find.widgetWithText(ChoiceChip, mode.displayName);
          expect(chipFinder, findsOneWidget);
          final chip = tester.widget<ChoiceChip>(chipFinder);
          expect(chip.showCheckmark, isFalse);
          expect(chip.avatar, isNotNull);
        }
      },
    );

    testWidgets('subtitle describes the active mode and follows selection', (
      tester,
    ) async {
      final container = await pumpSelector(tester);
      final initialMode = container.read(themeModeProvider);

      expect(find.text(initialMode.description), findsOneWidget);
      expect(find.text(AppThemeMode.lightsOut.description), findsNothing);

      await tester.tap(
        find.widgetWithText(ChoiceChip, AppThemeMode.lightsOut.displayName),
      );
      await tester.pumpAndSettle();

      expect(container.read(themeModeProvider), AppThemeMode.lightsOut);
      expect(find.text(AppThemeMode.lightsOut.description), findsOneWidget);
      expect(find.text(initialMode.description), findsNothing);
    });
  });
}
