import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/theme/app_theme.dart';

import '../../integration_test/checks/contrast_checker.dart';
import '../../integration_test/checks/tap_target_checker.dart';
import '../../integration_test/checks/visual_defect_checker.dart';
import '../../integration_test/constants/viewport_constants.dart';
import '../../integration_test/constants/visual_defect_constants.dart';
import '../../integration_test/runner/screenshot_capture.dart';

void main() {
  group('L19.15 Automated "Looks Good" Checks Tests', () {
    test('ContrastChecker accurately verifies WCAG AA ratios', () {
      // High contrast black on white passes
      expect(ContrastChecker.passesWcagAA(Colors.black, Colors.white), isTrue);

      // Low contrast light grey on white fails
      expect(
        ContrastChecker.passesWcagAA(const Color(0xFFCCCCCC), Colors.white),
        isFalse,
      );

      // Contrast ratio computation
      final ratio = ContrastChecker.contrastRatio(Colors.black, Colors.white);
      expect(ratio, greaterThanOrEqualTo(20.0));
    });

    test(
      'VisualDefectChecker verifies AppTheme Light and Dark WCAG compliance',
      () {
        final lightTheme = AppTheme.light();
        final darkTheme = AppTheme.dark();

        final lightDefects = VisualDefectChecker.checkThemeContrast(lightTheme);
        final darkDefects = VisualDefectChecker.checkThemeContrast(darkTheme);

        expect(lightDefects, isEmpty);
        expect(darkDefects, isEmpty);
      },
    );

    test(
        'computePixelVariance flags monochromatic buffers and passes textured ones',
        () {
      // Blank solid white frame
      final blankBytes = Uint8List(100 * 100 * 4);
      blankBytes.fillRange(0, blankBytes.length, 255);

      final blankVariance = VisualDefectChecker.computePixelVariance(
        blankBytes,
      );
      expect(
        blankVariance,
        lessThan(VisualDefectConstants.minPixelVarianceThreshold),
      );

      final blankDefects = VisualDefectChecker.checkNonUniformFrame(blankBytes);
      expect(blankDefects.isNotEmpty, isTrue);

      // Varied textured frame
      final texturedBytes = ScreenshotCapture.createSyntheticFrameBuffer(
        width: 100,
        height: 100,
      );
      final texturedVariance = VisualDefectChecker.computePixelVariance(
        texturedBytes,
      );
      expect(
        texturedVariance,
        greaterThan(VisualDefectConstants.minPixelVarianceThreshold),
      );

      final texturedDefects = VisualDefectChecker.checkNonUniformFrame(
        texturedBytes,
      );
      expect(texturedDefects, isEmpty);
    });

    testWidgets('TapTargetChecker audits interactive button sizes', (
      tester,
    ) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Center(
              child: IconButton(icon: const Icon(Icons.send), onPressed: () {}),
            ),
          ),
        ),
      );
      await tester.pump();

      final violations = TapTargetChecker.verifyMinimumTapTargets(tester);
      expect(violations, isEmpty);
    });

    testWidgets('VisualDefectChecker.auditAll passes on compliant screen', (
      tester,
    ) async {
      final theme = AppTheme.light();
      await tester.pumpWidget(
        MaterialApp(
          theme: theme,
          home: Scaffold(
            appBar: AppBar(title: const Text('Flm Audit')),
            body: const Center(child: Text('All systems verified')),
          ),
        ),
      );
      await tester.pump();

      final texturedBytes = ScreenshotCapture.createSyntheticFrameBuffer(
        width: 1280,
        height: 800,
      );

      final defects = VisualDefectChecker.auditAll(
        tester: tester,
        viewportSize: ViewportConstants.desktopSize,
        theme: theme,
        rawRgbaBytes: texturedBytes,
      );

      expect(defects, isEmpty);
    });
  });
}
