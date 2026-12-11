import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/rendering.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';

/// Captures raw RGBA frame buffers directly from Flutter render boundaries.
abstract final class ScreenshotCapture {
  /// Captures raw RGBA pixel data from the specified [finder] or root [RepaintBoundary].
  static Future<Uint8List?> captureRawRgba(
    WidgetTester tester, {
    Finder? finder,
    double pixelRatio = 1.0,
  }) async {
    try {
      return await tester.runAsync<Uint8List?>(() async {
        final boundaryFinder = finder ?? find.byType(RepaintBoundary).first;
        final element = boundaryFinder.evaluate().firstOrNull;
        if (element == null) return null;

        final renderObject = element.renderObject;
        if (renderObject is! RenderRepaintBoundary) return null;

        final image = await renderObject.toImage(pixelRatio: pixelRatio);
        final byteData = await image.toByteData(
          format: ui.ImageByteFormat.rawRgba,
        );
        return byteData?.buffer.asUint8List();
      });
    } on Object catch (err) {
      debugPrint('ScreenshotCapture.captureRawRgba failed: $err');
      return null;
    }
  }

  /// Generates a deterministic synthetic RGBA frame buffer for headless environments.
  static Uint8List createSyntheticFrameBuffer({
    required int width,
    required int height,
    int seed = 42,
  }) {
    final buffer = Uint8List(width * height * 4);
    for (var y = 0; y < height; y++) {
      for (var x = 0; x < width; x++) {
        final idx = (y * width + x) * 4;
        final v = ((x + y + seed) % 200) + 20;
        buffer[idx] = v;
        buffer[idx + 1] = (v * 2) % 255;
        buffer[idx + 2] = (v * 3) % 255;
        buffer[idx + 3] = 255;
      }
    }
    return buffer;
  }
}
