import 'dart:ffi';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart';

import '../constants/native_ffi_constants.dart';

export '../constants/native_ffi_constants.dart';

typedef _MallocNative = Pointer<Uint8> Function(Size size);
typedef _MallocDart = Pointer<Uint8> Function(int size);

typedef _FreeNative = Void Function(Pointer<Uint8> ptr);
typedef _FreeDart = void Function(Pointer<Uint8> ptr);

/// Canonical, single source of truth for resolving, opening, and holding the
/// native `libflm_ffi` library across all native IO platforms (macOS, iOS, Android, Linux, Windows).
class FlmNativeLibrary {
  FlmNativeLibrary._();

  static const String _kBundleLibSubdir = 'lib';
  static const String _kWindowsPathSeparator = r'\';
  static const String _kPosixPathSeparator = '/';
  static const String _kCurrentDirDot = '.';
  static const String _kDriveColon = ':';

  /// Singleton instance.
  static final FlmNativeLibrary instance = FlmNativeLibrary._();

  DynamicLibrary? _cachedDylib;
  ExternalLibrary? _cachedExternalLibrary;
  bool _cachedIsReleaseVerified = false;
  _MallocDart? _mallocFn;
  _FreeDart? _freeFn;

  /// Returns whether the native library has been successfully resolved and loaded.
  bool get isLoaded => _cachedDylib != null;

  /// Resolves (if not already cached) and returns the native [DynamicLibrary].
  DynamicLibrary get dynamicLibrary =>
      _cachedDylib ??= _resolveDynamicLibrary();

  /// Resolves (if not already cached) and returns the [ExternalLibrary] for Flutter Rust Bridge.
  ExternalLibrary get externalLibrary => resolveExternalLibrary();

  /// Resolves (if not already cached) and returns the [ExternalLibrary] for Flutter Rust Bridge,
  /// honoring [isReleaseMode] when opening an uncached library (`[S-02]`).
  ExternalLibrary resolveExternalLibrary({bool isReleaseMode = kReleaseMode}) {
    if (_cachedExternalLibrary != null &&
        (!isReleaseMode || _cachedIsReleaseVerified)) {
      return _cachedExternalLibrary!;
    }
    resolveDynamicLibraryWithOptions(isReleaseMode: isReleaseMode);
    if (_cachedExternalLibrary != null &&
        (!isReleaseMode || _cachedIsReleaseVerified)) {
      return _cachedExternalLibrary!;
    }
    throw StateError(
      'Failed to resolve ExternalLibrary for ${canonicalLibraryName()}.',
    );
  }

  /// Allocates [size] bytes of native heap memory via system allocator.
  Pointer<Uint8> malloc(int size) {
    if (_mallocFn == null) {
      _initAllocators();
    }
    return _mallocFn!(size);
  }

  /// Frees native memory at [ptr] previously allocated with [malloc].
  void free(Pointer<Uint8> ptr) {
    if (_freeFn == null) {
      _initAllocators();
    }
    _freeFn!(ptr);
  }

  /// Returns whether [symbolName] is present in the resolved library.
  bool hasSymbol(String symbolName) {
    try {
      dynamicLibrary.lookup<NativeFunction<Void Function()>>(symbolName);
      return true;
    } catch (err, stackTrace) {
      debugPrint(
        '[FlmNativeLibrary] Symbol "$symbolName" check returned false: $err\n$stackTrace',
      );
      return false;
    }
  }

  /// Returns the canonical library filename for the current OS.
  static String canonicalLibraryName() {
    if (Platform.isMacOS || Platform.isIOS) {
      return NativeFfiConstants.libFlmFfiDylib;
    }
    if (Platform.isWindows) {
      return NativeFfiConstants.flmFfiDll;
    }
    return NativeFfiConstants.libFlmFfiSo;
  }

  static TargetPlatform _detectHostTargetPlatform() {
    if (Platform.isAndroid) {
      return TargetPlatform.android;
    }
    if (Platform.isIOS) {
      return TargetPlatform.iOS;
    }
    if (Platform.isMacOS) {
      return TargetPlatform.macOS;
    }
    if (Platform.isWindows) {
      return TargetPlatform.windows;
    }
    return TargetPlatform.linux;
  }

  static File _resolveExecutableFile(String exePath) {
    try {
      if (FileSystemEntity.isLinkSync(exePath)) {
        return File(File(exePath).resolveSymbolicLinksSync());
      }
    } catch (err, stackTrace) {
      debugPrint(
        '[FlmNativeLibrary] Symlink resolution skipped for "$exePath": $err\n$stackTrace',
      );
    }
    return File(exePath);
  }

  static String _windowsParentDirectory(String rawFilePath) {
    final String normalized = rawFilePath.replaceAll(
      _kPosixPathSeparator,
      _kWindowsPathSeparator,
    );
    String trimmed = normalized;
    while (trimmed.length > 1 &&
        trimmed.endsWith(_kWindowsPathSeparator) &&
        !(trimmed.length == 3 && trimmed[1] == _kDriveColon)) {
      trimmed = trimmed.substring(0, trimmed.length - 1);
    }
    final int lastSep = trimmed.lastIndexOf(_kWindowsPathSeparator);
    if (lastSep < 0) {
      return _kCurrentDirDot;
    }
    if (lastSep == 0) {
      return _kWindowsPathSeparator;
    }
    if (lastSep == 2 && trimmed[1] == _kDriveColon) {
      return trimmed.substring(0, 3);
    }
    return trimmed.substring(0, lastSep);
  }

  static String _joinWindowsPath(List<String> segments) {
    final StringBuffer buffer = StringBuffer();
    for (final String seg in segments) {
      if (seg.isEmpty) {
        continue;
      }
      if (buffer.isNotEmpty &&
          !buffer.toString().endsWith(_kWindowsPathSeparator)) {
        buffer.write(_kWindowsPathSeparator);
      }
      buffer.write(seg);
    }
    return buffer.toString();
  }

  void _initAllocators() {
    try {
      final DynamicLibrary procLib = Platform.isWindows
          ? DynamicLibrary.open(NativeFfiConstants.windowsMsvcrtDll)
          : DynamicLibrary.process();
      _mallocFn = procLib.lookupFunction<_MallocNative, _MallocDart>(
        NativeFfiConstants.mallocSymbol,
      );
      _freeFn = procLib.lookupFunction<_FreeNative, _FreeDart>(
        NativeFfiConstants.freeSymbol,
      );
    } catch (err, stackTrace) {
      debugPrint(
        '[FlmNativeLibrary] Initializing native memory allocators failed: $err\n$stackTrace',
      );
      rethrow;
    }
  }

  bool _verifyDylib(DynamicLibrary dylib) {
    try {
      dylib.lookup<NativeFunction<Void Function()>>(
        NativeFfiConstants.symbolSshVaultDispatch,
      );
      return true;
    } on Object catch (sshErr, sshStackTrace) {
      debugPrint(
        '[FlmNativeLibrary] SshVault symbol probe note: $sshErr\n$sshStackTrace',
      );
      try {
        dylib.lookup<NativeFunction<Void Function()>>(
          NativeFfiConstants.symbolProbeHardware,
        );
        return true;
      } on Object catch (probeErr, probeStackTrace) {
        debugPrint(
          '[FlmNativeLibrary] ProbeHardware symbol probe note: $probeErr\n$probeStackTrace',
        );
        return false;
      }
    }
  }

  DynamicLibrary _resolveDynamicLibrary() {
    return resolveDynamicLibraryWithOptions();
  }

  /// Resolves the native [DynamicLibrary].
  ///
  /// In release builds (`[isReleaseMode] == true`, `[S-02]`), strictly rejects
  /// `LIBFLM_FFI_PATH`, `CARGO_TARGET_DIR`, `Directory.current`, bare filename `dlopen` on desktop,
  /// and ancestor `target/{debug,release}` directory walks, loading exclusively from the signed
  /// application bundle adjacent to `Platform.resolvedExecutable` (plus `DynamicLibrary.process()`
  /// on Apple targets and Bionic APK `jniLibs` on Android).
  @visibleForTesting
  DynamicLibrary resolveDynamicLibraryWithOptions({
    bool isReleaseMode = kReleaseMode,
    TargetPlatform? targetPlatform,
    String? resolvedExecutablePath,
    Map<String, String>? environment,
    Directory? currentDirectory,
    bool allowProcessFallback = true,
  }) {
    final TargetPlatform platform =
        targetPlatform ?? _detectHostTargetPlatform();
    final String libName = switch (platform) {
      TargetPlatform.macOS ||
      TargetPlatform.iOS =>
        NativeFfiConstants.libFlmFfiDylib,
      TargetPlatform.windows => NativeFfiConstants.flmFfiDll,
      TargetPlatform.android ||
      TargetPlatform.linux ||
      TargetPlatform.fuchsia =>
        NativeFfiConstants.libFlmFfiSo,
    };

    if (isReleaseMode) {
      final DynamicLibrary verified = _resolveReleaseDynamicLibrary(
        libName: libName,
        platform: platform,
        resolvedExecutablePath: resolvedExecutablePath,
        allowProcessFallback: allowProcessFallback,
      );
      _cachedIsReleaseVerified = true;
      return verified;
    }

    final Map<String, String> env = environment ?? Platform.environment;
    final String? explicitPath = env[NativeFfiConstants.envLibFlmFfiPath];

    final DynamicLibrary? explicitOrPlatform =
        _tryResolveExplicitOrPlatformLibrary(
      libName: libName,
      explicitPath: explicitPath,
      platform: platform,
      resolvedExecutablePath: resolvedExecutablePath,
      allowProcessFallback: allowProcessFallback,
    );
    if (explicitOrPlatform != null) {
      return explicitOrPlatform;
    }

    final List<String> candidatePaths = buildCandidatePaths(
      libName,
      cargoTargetDir: env[NativeFfiConstants.envCargoTargetDir],
      explicitLibraryPath: explicitPath,
      isReleaseMode: false,
      targetPlatform: platform,
      resolvedExecutablePath: resolvedExecutablePath,
      currentDirectory: currentDirectory,
    );

    final DynamicLibrary? candidateDylib =
        _tryResolveCandidateFiles(candidatePaths, sortNewestFirst: true);
    if (candidateDylib != null) {
      return candidateDylib;
    }

    if (allowProcessFallback) {
      final DynamicLibrary? procLib = _tryResolveProcessLibrary();
      if (procLib != null) {
        return procLib;
      }
    }

    throw StateError(
      'Failed to load $libName from any candidate location or running process.\n'
      'Searched candidates:\n${candidatePaths.map((p) => '  - $p').join('\n')}\n'
      'Run `just build-desktop` or `just ${Platform.operatingSystem}-ffi` to build native library.',
    );
  }

  DynamicLibrary _resolveReleaseDynamicLibrary({
    required String libName,
    required TargetPlatform platform,
    required String? resolvedExecutablePath,
    required bool allowProcessFallback,
  }) {
    if (platform == TargetPlatform.iOS && allowProcessFallback) {
      final DynamicLibrary? procLib = _tryResolveProcessLibrary();
      if (procLib != null) {
        return procLib;
      }
    }

    if (platform == TargetPlatform.android) {
      try {
        final DynamicLibrary dylib = DynamicLibrary.open(libName);
        if (_verifyDylib(dylib)) {
          _cachedDylib = dylib;
          _cachedExternalLibrary = ExternalLibrary.open(libName);
          _initAllocators();
          return dylib;
        }
      } catch (err, stackTrace) {
        debugPrint(
          '[FlmNativeLibrary] Android release APK jniLibs DynamicLibrary.open($libName) failed: $err\n$stackTrace',
        );
      }
      if (allowProcessFallback) {
        final DynamicLibrary? procLib = _tryResolveProcessLibrary();
        if (procLib != null) {
          return procLib;
        }
      }
      throw StateError(
        'Failed to load signed Android APK native library $libName from jniLibs.',
      );
    }

    final List<String> bundleCandidates = buildCandidatePaths(
      libName,
      isReleaseMode: true,
      targetPlatform: platform,
      resolvedExecutablePath: resolvedExecutablePath,
    );
    final DynamicLibrary? bundledDylib = _tryResolveCandidateFiles(
      bundleCandidates,
      sortNewestFirst: false,
    );
    if (bundledDylib != null) {
      return bundledDylib;
    }

    // `[S-02]`: release macOS ships a signed `Contents/Frameworks/libflm_ffi.dylib`;
    // never fall back to process-global symbol lookup (any already-loaded image
    // exporting the FFI symbols could satisfy it), so missing bundles fail closed.
    throw StateError(
      'Failed to load $libName from signed application bundle.\n'
      'Searched bundle paths:\n${bundleCandidates.map((p) => '  - $p').join('\n')}',
    );
  }

  DynamicLibrary? _tryResolveProcessLibrary() {
    try {
      final DynamicLibrary procLib = DynamicLibrary.process();
      if (_verifyDylib(procLib)) {
        _cachedDylib = procLib;
        _cachedExternalLibrary = ExternalLibrary.process(iKnowHowToUseIt: true);
        _initAllocators();
        return procLib;
      }
    } catch (err, stackTrace) {
      debugPrint(
        '[FlmNativeLibrary] DynamicLibrary.process() probe skipped: $err\n$stackTrace',
      );
    }
    return null;
  }

  DynamicLibrary? _tryResolveExplicitOrPlatformLibrary({
    required String libName,
    required String? explicitPath,
    required TargetPlatform platform,
    required String? resolvedExecutablePath,
    required bool allowProcessFallback,
  }) {
    if (explicitPath != null && explicitPath.isNotEmpty) {
      try {
        final File explicitFile = File(explicitPath);
        final String openPath = explicitFile.existsSync()
            ? explicitFile.absolute.path
            : explicitPath;
        final DynamicLibrary dylib = DynamicLibrary.open(openPath);
        if (_verifyDylib(dylib)) {
          _cachedDylib = dylib;
          _cachedExternalLibrary = ExternalLibrary.open(openPath);
          _initAllocators();
          return dylib;
        }
      } catch (err, stackTrace) {
        debugPrint(
          '[FlmNativeLibrary] Explicit LIBFLM_FFI_PATH ($explicitPath) failed: $err\n$stackTrace',
        );
      }
    }

    if ((platform == TargetPlatform.iOS || platform == TargetPlatform.macOS) &&
        allowProcessFallback) {
      final DynamicLibrary? procLib = _tryResolveProcessLibrary();
      if (procLib != null) {
        return procLib;
      }
    }

    if (platform == TargetPlatform.macOS) {
      final List<String> macCandidates = _buildReleaseBundleCandidates(
        NativeFfiConstants.libFlmFfiDylib,
        platform: TargetPlatform.macOS,
        resolvedExecutablePath: resolvedExecutablePath,
      );
      final DynamicLibrary? macBundle = _tryResolveCandidateFiles(
        macCandidates,
        sortNewestFirst: false,
      );
      if (macBundle != null) {
        return macBundle;
      }
    }

    if (platform == TargetPlatform.linux ||
        platform == TargetPlatform.android ||
        platform == TargetPlatform.windows) {
      try {
        final DynamicLibrary dylib = DynamicLibrary.open(libName);
        if (_verifyDylib(dylib)) {
          _cachedDylib = dylib;
          _cachedExternalLibrary = ExternalLibrary.open(libName);
          _initAllocators();
          return dylib;
        }
      } catch (err) {
        debugPrint(
          '[FlmNativeLibrary] Primary DynamicLibrary.open($libName) skipped: $err',
        );
      }
    }
    return null;
  }

  DynamicLibrary? _tryResolveCandidateFiles(
    List<String> candidatePaths, {
    required bool sortNewestFirst,
  }) {
    final List<(File, DateTime)> existingFiles = <(File, DateTime)>[];
    for (final String cand in candidatePaths) {
      final File f = File(cand);
      if (f.existsSync()) {
        existingFiles.add((f, f.lastModifiedSync()));
      }
    }

    if (sortNewestFirst) {
      existingFiles.sort(
        ((File, DateTime) a, (File, DateTime) b) => b.$2.compareTo(a.$2),
      );
    }

    for (final (File, DateTime) entry in existingFiles) {
      final File candFile = entry.$1;
      try {
        final String openPath = candFile.absolute.path;
        final DynamicLibrary dylib = DynamicLibrary.open(openPath);
        if (_verifyDylib(dylib)) {
          _cachedDylib = dylib;
          _cachedExternalLibrary = ExternalLibrary.open(openPath);
          _initAllocators();
          return dylib;
        }
      } catch (err, stackTrace) {
        debugPrint(
          '[FlmNativeLibrary] Candidate "${candFile.path}" failed: $err\n$stackTrace',
        );
      }
    }
    return null;
  }

  List<String> _buildReleaseBundleCandidates(
    String fileName, {
    required TargetPlatform platform,
    required String? resolvedExecutablePath,
  }) {
    final List<String> paths = <String>[];
    final Set<String> seen = <String>{};

    void addPath(String p) {
      final String trimmed = p.trim();
      if (trimmed.isNotEmpty && seen.add(trimmed)) {
        paths.add(trimmed);
      }
    }

    if (platform == TargetPlatform.android) {
      return paths;
    }

    String exePath = '';
    try {
      exePath = resolvedExecutablePath ?? Platform.resolvedExecutable;
    } catch (err, stackTrace) {
      debugPrint(
        '[FlmNativeLibrary] Error reading resolvedExecutable: $err\n$stackTrace',
      );
    }
    if (exePath.isEmpty) {
      return paths;
    }

    final File exeFile = _resolveExecutableFile(exePath);
    final Directory exeDir = exeFile.parent;

    switch (platform) {
      case TargetPlatform.macOS:
        final String frameworksPath =
            '${exeDir.parent.path}/${NativeFfiConstants.frameworksDir}';
        addPath('$frameworksPath/$fileName');
        addPath('$frameworksPath/${NativeFfiConstants.macFrameworkBinary}');
      case TargetPlatform.iOS:
        final String frameworksPath =
            '${exeDir.path}/${NativeFfiConstants.frameworksDir}';
        addPath('$frameworksPath/$fileName');
        addPath('$frameworksPath/${NativeFfiConstants.macFrameworkBinary}');
      case TargetPlatform.windows:
        final String winExeDir = _windowsParentDirectory(exeFile.path);
        addPath(_joinWindowsPath(<String>[winExeDir, fileName]));
        addPath(
          _joinWindowsPath(<String>[winExeDir, _kBundleLibSubdir, fileName]),
        );
      case TargetPlatform.linux:
      case TargetPlatform.fuchsia:
        addPath('${exeDir.path}/$_kBundleLibSubdir/$fileName');
        addPath('${exeDir.path}/$fileName');
      case TargetPlatform.android:
        break;
    }

    return paths;
  }

  /// Builds a deduplicated list of candidate file paths for [fileName].
  ///
  /// In release mode (`[isReleaseMode] == true`), returns strictly the signed
  /// application bundle paths adjacent to `Platform.resolvedExecutable` and
  /// ignores [explicitLibraryPath], [cargoTargetDir], [currentDirectory], and
  /// ancestor directory walks (`[S-02]`).
  List<String> buildCandidatePaths(
    String fileName, {
    String? cargoTargetDir,
    String? explicitLibraryPath,
    bool isReleaseMode = kReleaseMode,
    TargetPlatform? targetPlatform,
    String? resolvedExecutablePath,
    Directory? currentDirectory,
  }) {
    final TargetPlatform platform =
        targetPlatform ?? _detectHostTargetPlatform();
    if (isReleaseMode) {
      return _buildReleaseBundleCandidates(
        fileName,
        platform: platform,
        resolvedExecutablePath: resolvedExecutablePath,
      );
    }

    final List<String> paths = <String>[];
    final Set<String> seen = <String>{};

    void addPath(String p) {
      final String trimmed = p.trim();
      if (trimmed.isNotEmpty && seen.add(trimmed)) {
        paths.add(trimmed);
      }
    }

    if (explicitLibraryPath != null && explicitLibraryPath.isNotEmpty) {
      addPath(explicitLibraryPath);
    }

    if (cargoTargetDir != null && cargoTargetDir.isNotEmpty) {
      addPath('$cargoTargetDir/${NativeFfiConstants.profileRelease}/$fileName');
      addPath(
        '$cargoTargetDir/${NativeFfiConstants.profileRelease}/deps/$fileName',
      );
      addPath('$cargoTargetDir/${NativeFfiConstants.profileDebug}/$fileName');
      addPath(
        '$cargoTargetDir/${NativeFfiConstants.profileDebug}/deps/$fileName',
      );
    }

    final Set<Directory> searchRoots = <Directory>{
      currentDirectory ?? Directory.current,
    };

    try {
      final String exePath =
          resolvedExecutablePath ?? Platform.resolvedExecutable;
      if (exePath.isNotEmpty) {
        searchRoots.add(_resolveExecutableFile(exePath).parent);
      }
    } catch (err, stackTrace) {
      debugPrint(
        '[FlmNativeLibrary] Error reading resolvedExecutable: $err\n$stackTrace',
      );
    }

    final List<Directory> expandedRoots = <Directory>[];
    for (final Directory root in searchRoots) {
      Directory curr = root;
      expandedRoots.add(curr);
      for (int i = 0; i < NativeFfiConstants.maxAncestorSearchDepth; i++) {
        final Directory parent = curr.parent;
        if (parent.path == curr.path) {
          break;
        }
        expandedRoots.add(parent);
        curr = parent;
      }
    }

    for (final Directory root in expandedRoots) {
      final String rPath = root.path;
      addPath('$rPath/${NativeFfiConstants.buildNativeDir}/$fileName');
      addPath('$rPath/${NativeFfiConstants.appBuildNativeDir}/$fileName');
      addPath('$rPath/target/${NativeFfiConstants.profileRelease}/$fileName');
      addPath(
        '$rPath/target/${NativeFfiConstants.profileRelease}/deps/$fileName',
      );
      addPath('$rPath/target/${NativeFfiConstants.profileDebug}/$fileName');
      addPath(
        '$rPath/target/${NativeFfiConstants.profileDebug}/deps/$fileName',
      );
      addPath(
        '$rPath/app/target/${NativeFfiConstants.profileRelease}/$fileName',
      );
      addPath('$rPath/app/target/${NativeFfiConstants.profileDebug}/$fileName');
    }

    addPath('../target/${NativeFfiConstants.profileRelease}/$fileName');
    addPath('../target/${NativeFfiConstants.profileRelease}/deps/$fileName');
    addPath('../target/${NativeFfiConstants.profileDebug}/$fileName');
    addPath('../target/${NativeFfiConstants.profileDebug}/deps/$fileName');
    addPath('target/${NativeFfiConstants.profileRelease}/$fileName');
    addPath('target/${NativeFfiConstants.profileRelease}/deps/$fileName');
    addPath('target/${NativeFfiConstants.profileDebug}/$fileName');
    addPath('target/${NativeFfiConstants.profileDebug}/deps/$fileName');
    addPath(fileName);

    return paths;
  }

  /// Resets cached library instances for testing or teardown.
  void resetForTesting() {
    _cachedDylib = null;
    _cachedExternalLibrary = null;
    _cachedIsReleaseVerified = false;
    _mallocFn = null;
    _freeFn = null;
  }
}

/// Resolves the native `flm_ffi` [ExternalLibrary] for Flutter Rust Bridge.
///
/// In release builds (`[isReleaseMode] == true`, `[S-02]`), rethrows resolution
/// failures instead of returning `null` so Flutter Rust Bridge never falls back
/// to its untrusted default loader.
ExternalLibrary? resolveNativeFlmFfiExternalLibrary({
  bool isReleaseMode = kReleaseMode,
}) {
  try {
    return FlmNativeLibrary.instance.resolveExternalLibrary(
      isReleaseMode: isReleaseMode,
    );
  } catch (err, stackTrace) {
    debugPrint(
      '[FlmNativeLibrary] resolveNativeFlmFfiExternalLibrary failed: $err\n$stackTrace',
    );
    if (isReleaseMode) {
      rethrow;
    }
    return null;
  }
}
