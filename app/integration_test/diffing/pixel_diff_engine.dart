import 'dart:math' as math;
import 'dart:typed_data';

import '../constants/diff_constants.dart';
import 'tolerance_spec.dart';

/// Result outcome of a pixel-level diff operation.
class PixelDiffResult {
  final int totalPixels;
  final int differentPixels;
  final double diffFraction;
  final bool isWithinTolerance;
  final Uint8List diffRgbaBytes;

  const PixelDiffResult({
    required this.totalPixels,
    required this.differentPixels,
    required this.diffFraction,
    required this.isWithinTolerance,
    required this.diffRgbaBytes,
  });
}

/// Pure Dart pixel comparison and triptych compositing engine.
abstract final class PixelDiffEngine {
  /// Compares two RGBA pixel buffers under the specified [tolerance].
  static PixelDiffResult computeDiff({
    required Uint8List expectedRgba,
    required Uint8List actualRgba,
    required int width,
    required int height,
    required ToleranceSpec tolerance,
  }) {
    final totalPixels = width * height;
    final diffBuffer = Uint8List(totalPixels * 4);
    var diffCount = 0;

    final length = math.min(expectedRgba.length, actualRgba.length);
    for (var i = 0; i < length; i += 4) {
      final dr = (expectedRgba[i] - actualRgba[i]).abs();
      final dg = (expectedRgba[i + 1] - actualRgba[i + 1]).abs();
      final db = (expectedRgba[i + 2] - actualRgba[i + 2]).abs();
      final da = (expectedRgba[i + 3] - actualRgba[i + 3]).abs();

      final maxDelta = math.max(math.max(dr, dg), math.max(db, da));
      if (maxDelta > tolerance.maxChannelDelta) {
        diffCount++;
        diffBuffer[i] = DiffConstants.highlightRed;
        diffBuffer[i + 1] = DiffConstants.highlightGreen;
        diffBuffer[i + 2] = DiffConstants.highlightBlue;
        diffBuffer[i + 3] = DiffConstants.highlightAlpha;
      } else {
        // Dimmed monochrome background for visual context
        final lum = (0.299 * actualRgba[i] +
                0.587 * actualRgba[i + 1] +
                0.114 * actualRgba[i + 2])
            .toInt();
        final dimmed = (lum ~/ 4);
        diffBuffer[i] = dimmed;
        diffBuffer[i + 1] = dimmed;
        diffBuffer[i + 2] = dimmed;
        diffBuffer[i + 3] = 255;
      }
    }

    final fraction = totalPixels > 0 ? diffCount / totalPixels : 0.0;
    final isOk = fraction <= tolerance.maxDiffFraction;

    return PixelDiffResult(
      totalPixels: totalPixels,
      differentPixels: diffCount,
      diffFraction: fraction,
      isWithinTolerance: isOk,
      diffRgbaBytes: diffBuffer,
    );
  }

  /// Assembles an [Expected | Actual | Diff] triptych buffer.
  static Uint8List createTriptych({
    required Uint8List expectedRgba,
    required Uint8List actualRgba,
    required Uint8List diffRgba,
    required int width,
    required int height,
  }) {
    const divider = DiffConstants.triptychDividerWidthPx;
    final triptychWidth = (width * 3) + (divider * 2);
    final triptychBuffer = Uint8List(triptychWidth * height * 4);

    for (var y = 0; y < height; y++) {
      final srcRowOffset = y * width * 4;

      // 1. Copy Expected panel
      var dstOffset = y * triptychWidth * 4;
      triptychBuffer.setRange(
        dstOffset,
        dstOffset + (width * 4),
        expectedRgba.sublist(srcRowOffset, srcRowOffset + (width * 4)),
      );

      // 2. Insert First Divider
      dstOffset += width * 4;
      _fillDivider(triptychBuffer, dstOffset, divider);

      // 3. Copy Actual panel
      dstOffset += divider * 4;
      triptychBuffer.setRange(
        dstOffset,
        dstOffset + (width * 4),
        actualRgba.sublist(srcRowOffset, srcRowOffset + (width * 4)),
      );

      // 4. Insert Second Divider
      dstOffset += width * 4;
      _fillDivider(triptychBuffer, dstOffset, divider);

      // 5. Copy Diff panel
      dstOffset += divider * 4;
      triptychBuffer.setRange(
        dstOffset,
        dstOffset + (width * 4),
        diffRgba.sublist(srcRowOffset, srcRowOffset + (width * 4)),
      );
    }

    return triptychBuffer;
  }

  static void _fillDivider(Uint8List buffer, int offset, int pixelCount) {
    for (var i = 0; i < pixelCount; i++) {
      final idx = offset + (i * 4);
      buffer[idx] = DiffConstants.dividerRed;
      buffer[idx + 1] = DiffConstants.dividerGreen;
      buffer[idx + 2] = DiffConstants.dividerBlue;
      buffer[idx + 3] = DiffConstants.dividerAlpha;
    }
  }
}
