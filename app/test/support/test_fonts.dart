import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

/// Loads the real Roboto and Material Icons faces into the test font
/// collection.
///
/// Without this, `flutter_test` falls back to a placeholder face whose glyphs
/// are roughly twice as wide as shipping Roboto. Layout measurements taken
/// against that face are meaningless: a header that fits comfortably on a
/// phone will appear to overflow, and a genuine overflow can hide behind the
/// difference. Every layout assertion must be made against the real faces and,
/// where headroom matters, an explicit [TextScaler].
///
/// Silently does nothing when the Flutter SDK font cache cannot be located, so
/// the suite still runs on a machine without a warmed cache; call sites that
/// depend on exact metrics should therefore assert on ratios, not absolutes.
Future<void> loadRealTestFonts() async {
  final String? fontDir = _findMaterialFontsDir();
  if (fontDir == null) {
    return;
  }

  for (final String family in _textFamilies) {
    final FontLoader loader = FontLoader(family);
    bool anyLoaded = false;
    for (final String fileName in _robotoFaces) {
      final File file = File('$fontDir/$fileName');
      if (!file.existsSync()) {
        continue;
      }
      final Uint8List bytes = file.readAsBytesSync();
      loader.addFont(Future<ByteData>.value(ByteData.sublistView(bytes)));
      anyLoaded = true;
    }
    if (anyLoaded) {
      await loader.load();
    }
  }

  for (final String mathFamily in _mathFamilies) {
    final FontLoader loader = FontLoader(mathFamily);
    bool anyLoaded = false;
    for (final String path in _mathFaces) {
      final File file = File(path);
      if (!file.existsSync()) {
        continue;
      }
      final Uint8List bytes = file.readAsBytesSync();
      loader.addFont(Future<ByteData>.value(ByteData.sublistView(bytes)));
      anyLoaded = true;
    }
    if (anyLoaded) {
      await loader.load();
    }
  }

  for (final String iconFile in _iconFaces) {
    final File file = File('$fontDir/$iconFile');
    if (!file.existsSync()) {
      continue;
    }
    final FontLoader iconLoader = FontLoader(_iconFamily);
    final Uint8List bytes = file.readAsBytesSync();
    iconLoader.addFont(Future<ByteData>.value(ByteData.sublistView(bytes)));
    await iconLoader.load();
    return;
  }
}

String? _findMaterialFontsDir() {
  final String home =
      Platform.environment['HOME'] ?? Platform.environment['USERPROFILE'] ?? '';
  final String? flutterRoot = Platform.environment['FLUTTER_ROOT'];
  final String? testerFontsDir = _materialFontsDirFromTesterExecutable();
  for (final String dir in <String>[
    // The SDK actually running this test (exported by the `flutter` tool),
    // e.g. a Homebrew install under /opt/homebrew/share/flutter on macOS.
    if (flutterRoot != null && flutterRoot.isNotEmpty)
      '$flutterRoot/bin/cache/artifacts/material_fonts',
    if (testerFontsDir != null) testerFontsDir,
    '$home/.local/share/flutter/bin/cache/artifacts/material_fonts',
    '$home/toolchains/flutter/bin/cache/artifacts/material_fonts',
    '/usr/local/share/flutter/bin/cache/artifacts/material_fonts',
  ]) {
    if (Directory(dir).existsSync()) {
      return dir;
    }
  }
  return null;
}

/// Derives `<sdk>/bin/cache/artifacts/material_fonts` from the running
/// `flutter_tester` binary (`<sdk>/bin/cache/artifacts/engine/<host>/...`),
/// for runs where `FLUTTER_ROOT` is not exported.
String? _materialFontsDirFromTesterExecutable() {
  try {
    Directory dir = File(Platform.resolvedExecutable).parent;
    for (int i = 0; i < 6; i++) {
      final Directory candidate = Directory('${dir.path}/material_fonts');
      if (candidate.existsSync()) {
        return candidate.path;
      }
      final Directory parent = dir.parent;
      if (parent.path == dir.path) {
        break;
      }
      dir = parent;
    }
  } on FileSystemException {
    return null;
  }
  return null;
}

/// Families the app asks for that must all resolve to the real Roboto faces.
const List<String> _textFamilies = <String>[
  'Roboto',
  'monospace',
  'RobotoMono',
  'JetBrains Mono',
  'Times New Roman',
  'FlutterTest',
];

const List<String> _mathFamilies = <String>[
  'DejaVu Math TeX Gyre',
  'Cambria Math',
  'DejaVu Serif',
  'serif',
];

const List<String> _mathFaces = <String>[
  '/usr/share/fonts/truetype/dejavu/DejaVuMathTeXGyre.ttf',
  '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
  '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf',
];

const List<String> _robotoFaces = <String>[
  'Roboto-Regular.ttf',
  'Roboto-Medium.ttf',
  'Roboto-Bold.ttf',
  'Roboto-Light.ttf',
];

const String _iconFamily = 'MaterialIcons';

const List<String> _iconFaces = <String>[
  'MaterialIcons-Regular.otf',
  'MaterialIcons-Regular.ttf',
];
