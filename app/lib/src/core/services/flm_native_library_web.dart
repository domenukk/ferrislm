import 'package:flutter/foundation.dart' show kReleaseMode;
import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart';

export '../constants/native_ffi_constants.dart';

/// Web stub for [FlmNativeLibrary].
class FlmNativeLibrary {
  FlmNativeLibrary._();

  static final FlmNativeLibrary instance = FlmNativeLibrary._();

  bool get isLoaded => false;

  ExternalLibrary? get externalLibrary => null;

  ExternalLibrary? resolveExternalLibrary({
    bool isReleaseMode = kReleaseMode,
  }) =>
      null;

  List<String> buildCandidatePaths(
    String fileName, {
    String? cargoTargetDir,
    String? explicitLibraryPath,
  }) =>
      const <String>[];

  void resetForTesting() {}
}

ExternalLibrary? resolveNativeFlmFfiExternalLibrary({
  bool isReleaseMode = kReleaseMode,
}) =>
    null;
