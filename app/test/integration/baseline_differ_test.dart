import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

import '../../integration_test/constants/diff_constants.dart';
import '../../integration_test/diffing/baseline_differ.dart';
import '../../integration_test/diffing/pixel_diff_engine.dart';
import '../../integration_test/diffing/tolerance_spec.dart';
import '../../integration_test/runner/screenshot_capture.dart';

void main() {
  group('L19.16 Baseline Diffing Tests', () {
    const width = 100;
    const height = 100;

    test(
        'PixelDiffEngine correctly identifies matching buffers under strict tolerance',
        () {
      final buf1 = ScreenshotCapture.createSyntheticFrameBuffer(
        width: width,
        height: height,
        seed: 42,
      );
      final buf2 = ScreenshotCapture.createSyntheticFrameBuffer(
        width: width,
        height: height,
        seed: 42,
      );

      final diff = PixelDiffEngine.computeDiff(
        expectedRgba: buf1,
        actualRgba: buf2,
        width: width,
        height: height,
        tolerance: const ToleranceSpec.strict(),
      );

      expect(diff.differentPixels, equals(0));
      expect(diff.diffFraction, equals(0.0));
      expect(diff.isWithinTolerance, isTrue);
    });

    test('PixelDiffEngine identifies altered pixels and highlights them', () {
      final buf1 = ScreenshotCapture.createSyntheticFrameBuffer(
        width: width,
        height: height,
        seed: 10,
      );
      final buf2 = ScreenshotCapture.createSyntheticFrameBuffer(
        width: width,
        height: height,
        seed: 10,
      );

      // Mutate 50 pixels
      for (var i = 0; i < 50 * 4; i += 4) {
        buf2[i] = 255;
        buf2[i + 1] = 0;
        buf2[i + 2] = 0;
      }

      final diff = PixelDiffEngine.computeDiff(
        expectedRgba: buf1,
        actualRgba: buf2,
        width: width,
        height: height,
        tolerance: const ToleranceSpec.strict(),
      );

      expect(diff.differentPixels, greaterThan(0));
      expect(diff.isWithinTolerance, isFalse);

      // Check diff highlight color on first mutated pixel
      expect(diff.diffRgbaBytes[0], equals(DiffConstants.highlightRed));
      expect(diff.diffRgbaBytes[1], equals(DiffConstants.highlightGreen));
      expect(diff.diffRgbaBytes[2], equals(DiffConstants.highlightBlue));
    });

    test('createTriptych produces properly dimensioned composite buffer', () {
      final expected = ScreenshotCapture.createSyntheticFrameBuffer(
        width: width,
        height: height,
        seed: 1,
      );
      final actual = ScreenshotCapture.createSyntheticFrameBuffer(
        width: width,
        height: height,
        seed: 2,
      );
      final diff = ScreenshotCapture.createSyntheticFrameBuffer(
        width: width,
        height: height,
        seed: 3,
      );

      final triptych = PixelDiffEngine.createTriptych(
        expectedRgba: expected,
        actualRgba: actual,
        diffRgba: diff,
        width: width,
        height: height,
      );

      const expectedWidth =
          (width * 3) + (DiffConstants.triptychDividerWidthPx * 2);
      final expectedLength = expectedWidth * height * 4;
      expect(triptych.length, equals(expectedLength));
    });

    test('BaselineDiffer saves baseline and detects discrepancies', () {
      final tempDir = Directory.systemTemp.createTempSync('flm_test_diff_');
      addTearDown(() => tempDir.deleteSync(recursive: true));

      final differ = BaselineDiffer(
        baselineDirectory: '${tempDir.path}/baselines',
        outputDirectory: '${tempDir.path}/diffs',
      );

      final baselinePixels = ScreenshotCapture.createSyntheticFrameBuffer(
        width: width,
        height: height,
        seed: 100,
      );

      // 1. Initial run creates baseline
      final initOutcome = differ.compare(
        scenarioId: 'test_scenario',
        checkpointName: 'cp1',
        actualRgba: baselinePixels,
        width: width,
        height: height,
      );
      expect(initOutcome.passed, isTrue);

      // 2. Matching run passes
      final matchOutcome = differ.compare(
        scenarioId: 'test_scenario',
        checkpointName: 'cp1',
        actualRgba: baselinePixels,
        width: width,
        height: height,
      );
      expect(matchOutcome.passed, isTrue);

      // 3. Altered run fails and writes triptych
      final alteredPixels = ScreenshotCapture.createSyntheticFrameBuffer(
        width: width,
        height: height,
        seed: 200,
      );
      final failOutcome = differ.compare(
        scenarioId: 'test_scenario',
        checkpointName: 'cp1',
        actualRgba: alteredPixels,
        width: width,
        height: height,
        tolerance: const ToleranceSpec.strict(),
      );
      expect(failOutcome.passed, isFalse);
      expect(failOutcome.diffPath, isNotNull);
      expect(File(failOutcome.diffPath!).existsSync(), isTrue);
    });
  });
}
