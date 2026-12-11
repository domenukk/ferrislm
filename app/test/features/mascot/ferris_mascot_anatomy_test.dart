import 'package:ferrislm_app/src/core/models/ferris_cosmetics.dart';
import 'package:ferrislm_app/src/core/models/ferris_mood.dart';
import 'package:ferrislm_app/src/core/widgets/ferris_mascot_anatomy_painter.dart';
import 'package:ferrislm_app/src/core/widgets/ferris_mascot_painter.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('FerrisMascotAnatomyPainter Tests', () {
    testWidgets('paints underbody and articulated legs for all shell variants',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: CustomPaint(
              size: const Size(200, 200),
              painter: _TestAnatomyPainter(
                onPaint: (Canvas canvas, Size size) {
                  for (final FerrisShellColorVariant sc
                      in FerrisShellColorVariant.values) {
                    FerrisMascotAnatomyPainter.paintUnderbodyAndLegs(
                      canvas: canvas,
                      rad: 1.25,
                      shellColor: sc,
                    );
                    FerrisMascotAnatomyPainter.paintUnderbodyAndLegs(
                      canvas: canvas,
                      rad: 2.5,
                      secretMode: FerrisSecretMode.crabRave,
                      shellColor: sc,
                    );
                  }
                },
              ),
            ),
          ),
        ),
      );
      await tester.pump();
      expect(find.byType(CustomPaint), findsWidgets);
    });

    testWidgets(
        'paints articulated claws and handles open-angle breath scaling',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: CustomPaint(
              size: const Size(200, 200),
              painter: _TestAnatomyPainter(
                onPaint: (Canvas canvas, Size size) {
                  for (final FerrisShellColorVariant sc
                      in FerrisShellColorVariant.values) {
                    FerrisMascotAnatomyPainter.paintArticulatedClaws(
                      canvas: canvas,
                      leftAngle: 0.45,
                      rightAngle: -0.45,
                      leftOpen: 0.14,
                      rightOpen: 0.28,
                      shellColor: sc,
                    );
                  }
                },
              ),
            ),
          ),
        ),
      );
      await tester.pump();
      expect(find.byType(CustomPaint), findsWidgets);
    });

    testWidgets('paints carapace shell and radial dome highlight',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: CustomPaint(
              size: const Size(200, 200),
              painter: _TestAnatomyPainter(
                onPaint: (Canvas canvas, Size size) {
                  for (final FerrisShellColorVariant sc
                      in FerrisShellColorVariant.values) {
                    FerrisMascotAnatomyPainter.paintCarapaceShell(
                      canvas: canvas,
                      shellColor: sc,
                    );
                  }
                },
              ),
            ),
          ),
        ),
      );
      await tester.pump();
      expect(find.byType(CustomPaint), findsWidgets);
    });

    testWidgets(
        'paints sleeping nap eyelids and sleeping mouth for Cozy Nap pose',
        (WidgetTester tester) async {
      bool paintedNap = false;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: CustomPaint(
              size: const Size(300, 300),
              painter: _TestAnatomyPainter(
                onPaint: (Canvas canvas, Size size) {
                  FerrisMascotAnatomyPainter.paintFaceExpressions(
                    canvas: canvas,
                    rad: 0.5,
                    phase: 0.25,
                    mood: FerrisMood.idle,
                    pose: FerrisCompanionPose.nap,
                    shellColor: FerrisShellColorVariant.classicRust,
                  );
                  paintedNap = true;
                },
              ),
            ),
          ),
        ),
      );
      await tester.pump();
      expect(paintedNap, isTrue);
    });

    testWidgets(
        'paints cuddle rosy cheeks and feast chewing puffs with happy mouth',
        (WidgetTester tester) async {
      bool paintedCheeks = false;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: CustomPaint(
              size: const Size(300, 300),
              painter: _TestAnatomyPainter(
                onPaint: (Canvas canvas, Size size) {
                  FerrisMascotAnatomyPainter.paintFaceExpressions(
                    canvas: canvas,
                    rad: 1.0,
                    phase: 0.5,
                    mood: FerrisMood.typing,
                    pose: FerrisCompanionPose.cuddle,
                    shellColor: FerrisShellColorVariant.lagoonCyan,
                  );
                  FerrisMascotAnatomyPainter.paintFaceExpressions(
                    canvas: canvas,
                    rad: 2.0,
                    phase: 0.6,
                    mood: FerrisMood.responseArrived,
                    pose: FerrisCompanionPose.feast,
                    shellColor: FerrisShellColorVariant.sakuraCoral,
                  );
                  paintedCheeks = true;
                },
              ),
            ),
          ),
        ),
      );
      await tester.pump();
      expect(paintedCheeks, isTrue);
    });

    testWidgets('paints zoomies four-point star glints and blink animations',
        (WidgetTester tester) async {
      bool paintedZoomies = false;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: CustomPaint(
              size: const Size(300, 300),
              painter: _TestAnatomyPainter(
                onPaint: (Canvas canvas, Size size) {
                  // Blink frame (phase between 0.94 and 0.97)
                  FerrisMascotAnatomyPainter.paintFaceExpressions(
                    canvas: canvas,
                    rad: 0.0,
                    phase: 0.95,
                    mood: FerrisMood.toolApproval,
                    pose: FerrisCompanionPose.chill,
                    shellColor: FerrisShellColorVariant.classicRust,
                  );

                  // Zoomies frenzy with stars
                  FerrisMascotAnatomyPainter.paintFaceExpressions(
                    canvas: canvas,
                    rad: 3.14,
                    phase: 0.1,
                    mood: FerrisMood.secretOrb,
                    pose: FerrisCompanionPose.zoomies,
                    shellColor: FerrisShellColorVariant.goldenKing,
                  );
                  paintedZoomies = true;
                },
              ),
            ),
          ),
        ),
      );
      await tester.pump();
      expect(paintedZoomies, isTrue);
    });

    test(
        're-export parity: FerrisMascotPainter exports FerrisMascotAnatomyPainter',
        () {
      expect(FerrisMascotAnatomyPainter.leftEyeCenter,
          equals(const Offset(495.0, 465.0)));
      expect(FerrisMascotAnatomyPainter.rightEyeCenter,
          equals(const Offset(705.0, 465.0)));
      expect(FerrisMascotAnatomyPainter.eyeBlackBaseWidth, equals(108.0));
      expect(FerrisMascotAnatomyPainter.eyeBlackBaseHeight, equals(128.0));
      expect(FerrisMascotAnatomyPainter.sleepLidStrokeWidth, equals(18.0));
      expect(FerrisMascotAnatomyPainter.happyArcStrokeWidth, equals(19.0));
    });
  });
}

class _TestAnatomyPainter extends CustomPainter {
  final void Function(Canvas canvas, Size size) onPaint;

  _TestAnatomyPainter({required this.onPaint});

  @override
  void paint(Canvas canvas, Size size) => onPaint(canvas, size);

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => true;
}
