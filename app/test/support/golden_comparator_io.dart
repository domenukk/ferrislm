import 'dart:io' show Platform;

import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';

import 'test_fonts.dart' as io_fonts;

const double _kLayoutToleranceMaxDiffFraction = 0.10;
const String _kDefaultGoldenSentinelFile = 'test.dart';

class _PlatformTolerantGoldenComparator extends LocalFileComparator {
  _PlatformTolerantGoldenComparator(super.testFile, {required this.tolerance});

  final double tolerance;

  @override
  Future<bool> compare(Uint8List imageBytes, Uri golden) async {
    final result = await GoldenFileComparator.compareLists(
      imageBytes,
      await getGoldenBytes(golden),
    );
    if (!result.passed && result.diffPercent <= tolerance) {
      result.dispose();
      return true;
    }
    if (!result.passed) {
      final error = await generateFailureOutput(result, golden, basedir);
      result.dispose();
      throw FlutterError(error);
    }
    result.dispose();
    return true;
  }
}

/// Loads real shipping Roboto, monospace, and MaterialIcons fonts on native VM targets.
Future<void> loadRealTestFonts() => io_fonts.loadRealTestFonts();

/// Configures platform-tolerant golden comparison on non-Linux native targets.
void configurePlatformGoldenComparator() {
  if (!Platform.isLinux && goldenFileComparator is LocalFileComparator) {
    final current = goldenFileComparator as LocalFileComparator;
    goldenFileComparator = _PlatformTolerantGoldenComparator(
      current.basedir.resolve(_kDefaultGoldenSentinelFile),
      tolerance: _kLayoutToleranceMaxDiffFraction,
    );
  }
}
