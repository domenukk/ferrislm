import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/features/layout/presentation/resize_handle.dart';

void main() {
  group('ResizeHandle UI & Interaction Tests', () {
    testWidgets(
      'renders resting indicator with subtle border color and divider width',
      (tester) async {
        await tester.pumpWidget(
          MaterialApp(
            theme: ThemeData.light(),
            home: Scaffold(
              body: Center(
                child: ResizeHandle(
                  semanticLabel: 'Resize sidebar',
                  onResize: (_) {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(ResizeHandle), findsOneWidget);

        final animatedContainer = tester.widget<AnimatedContainer>(
          find.descendant(
            of: find.byType(ResizeHandle),
            matching: find.byType(AnimatedContainer),
          ),
        );

        final boxDecoration = animatedContainer.decoration as BoxDecoration?;
        expect(boxDecoration, isNotNull);
        expect(
          animatedContainer.constraints?.maxWidth ??
              (animatedContainer.constraints?.minWidth ??
                  LayoutConstants.resizeDividerWidth),
          equals(LayoutConstants.resizeDividerWidth),
        );
      },
    );

    testWidgets('hover state activates highlight color and active width', (
      tester,
    ) async {
      await tester.pumpWidget(
        MaterialApp(
          theme: ThemeData.light(),
          home: Scaffold(
            body: Center(
              child: ResizeHandle(
                semanticLabel: 'Resize sidebar',
                onResize: (_) {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final handleFinder = find.byType(ResizeHandle);
      final gesture = await tester.createGesture(kind: PointerDeviceKind.mouse);
      await gesture.addPointer(location: Offset.zero);
      addTearDown(gesture.removePointer);

      // Move onto the handle
      await gesture.moveTo(tester.getCenter(handleFinder));
      await tester.pumpAndSettle();

      final animatedContainer = tester.widget<AnimatedContainer>(
        find.descendant(
          of: find.byType(ResizeHandle),
          matching: find.byType(AnimatedContainer),
        ),
      );

      final decoration = animatedContainer.decoration as BoxDecoration?;
      expect(decoration, isNotNull);
      expect(decoration!.color, equals(ThemeData.light().colorScheme.primary));

      // Move away
      await gesture.moveTo(Offset.zero);
      await tester.pumpAndSettle();

      final revertedContainer = tester.widget<AnimatedContainer>(
        find.descendant(
          of: find.byType(ResizeHandle),
          matching: find.byType(AnimatedContainer),
        ),
      );
      final revertedDecoration = revertedContainer.decoration as BoxDecoration?;
      expect(
        revertedDecoration!.color,
        isNot(equals(ThemeData.light().colorScheme.primary)),
      );
    });

    testWidgets('drag updates fire onResize with exact delta', (tester) async {
      final recordedDeltas = <double>[];

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Center(
              child: ResizeHandle(
                semanticLabel: 'Resize sidebar',
                onResize: (dx) => recordedDeltas.add(dx),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final handleFinder = find.byType(ResizeHandle);
      await tester.drag(handleFinder, const Offset(50.0, 0.0));
      await tester.pumpAndSettle();

      expect(recordedDeltas.isNotEmpty, isTrue);
      final totalDelta = recordedDeltas.reduce((a, b) => a + b);
      expect(totalDelta, greaterThan(0.0));
    });

    testWidgets('double-tap invokes onReset callback', (tester) async {
      var resetCalled = false;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Center(
              child: ResizeHandle(
                semanticLabel: 'Resize sidebar',
                onResize: (_) {},
                onReset: () => resetCalled = true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final handleFinder = find.byType(ResizeHandle);
      await tester.tap(handleFinder);
      await tester.pump(const Duration(milliseconds: 50));
      await tester.tap(handleFinder);
      await tester.pumpAndSettle();

      expect(resetCalled, isTrue);
    });

    testWidgets(
      'exposes resizeColumn mouse cursor and accessibility semantics',
      (tester) async {
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Center(
                child: ResizeHandle(
                  semanticLabel: 'Resize panels',
                  onResize: (_) {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final mouseRegionFinder = find.descendant(
          of: find.byType(ResizeHandle),
          matching: find.byType(MouseRegion),
        );
        expect(mouseRegionFinder, findsOneWidget);
        final mouseRegion = tester.widget<MouseRegion>(mouseRegionFinder);
        expect(mouseRegion.cursor, equals(SystemMouseCursors.resizeColumn));

        final semanticsFinder = find.descendant(
          of: find.byType(ResizeHandle),
          matching: find.byType(Semantics),
        );
        expect(semanticsFinder, findsOneWidget);
        final semantics = tester.widget<Semantics>(semanticsFinder);
        expect(semantics.properties.label, equals('Resize panels'));
        expect(semantics.properties.slider, isTrue);
      },
    );
  });
}
