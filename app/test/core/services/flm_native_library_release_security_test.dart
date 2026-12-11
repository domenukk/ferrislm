import 'dart:io';

import 'package:ferrislm_app/src/core/services/flm_native_library_io.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart'
    as chat_ffi;
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';

const String _kLinuxLibName = 'libflm_ffi.so';
const String _kMacLibName = 'libflm_ffi.dylib';
const String _kWindowsLibName = 'flm_ffi.dll';
const String _kEnvHijackPath = '/tmp/attacker_hijack/libflm_ffi.so';
const String _kEnvCargoTargetDir = '/tmp/attacker_cargo_target';

void main() {
  tearDown(() {
    FlmNativeLibrary.instance.resetForTesting();
  });

  group('FlmNativeLibrary release-mode anti-hijack security ([S-02])', () {
    test(
      'release mode on Linux rejects LIBFLM_FFI_PATH, CARGO_TARGET_DIR, CWD, and ancestor walks',
      () {
        final Directory tempDir = Directory.systemTemp.createTempSync(
          'flm_s02_linux_',
        );
        addTearDown(() => tempDir.deleteSync(recursive: true));

        final Directory bundleDir = Directory('${tempDir.path}/opt/ferrislm')
          ..createSync(recursive: true);
        final Directory bundleLibDir = Directory('${bundleDir.path}/lib')
          ..createSync(recursive: true);
        final File fakeExe = File('${bundleDir.path}/ferrislm_app')
          ..writeAsStringSync('');

        final Directory attackerCwd = Directory(
          '${tempDir.path}/untrusted_downloads/project',
        )..createSync(recursive: true);
        Directory('${tempDir.path}/untrusted_downloads/target/release')
            .createSync(recursive: true);

        final List<String> candidates =
            FlmNativeLibrary.instance.buildCandidatePaths(
          _kLinuxLibName,
          cargoTargetDir: _kEnvCargoTargetDir,
          explicitLibraryPath: _kEnvHijackPath,
          isReleaseMode: true,
          targetPlatform: TargetPlatform.linux,
          resolvedExecutablePath: fakeExe.path,
          currentDirectory: attackerCwd,
        );

        expect(candidates, isNot(contains(_kEnvHijackPath)));
        expect(
          candidates,
          everyElement(isNot(contains(_kEnvCargoTargetDir))),
        );
        expect(
          candidates,
          everyElement(isNot(contains('untrusted_downloads'))),
        );
        expect(candidates, isNot(contains(_kLinuxLibName)));
        expect(
          candidates,
          equals(<String>[
            '${bundleLibDir.path}/$_kLinuxLibName',
            '${bundleDir.path}/$_kLinuxLibName',
          ]),
        );
      },
    );

    test(
      'release mode on macOS, Windows, iOS, and Android restricts candidates to signed bundle paths',
      () {
        final Directory tempDir = Directory.systemTemp.createTempSync(
          'flm_s02_multi_',
        );
        addTearDown(() => tempDir.deleteSync(recursive: true));

        final Directory attackerCwd = Directory('${tempDir.path}/cwd')
          ..createSync(recursive: true);

        // macOS: <App.app>/Contents/MacOS/ferrislm_app -> <App.app>/Contents/Frameworks/*
        final String macContentsPath = '${tempDir.path}/ferrisLM.app/Contents';
        final File macExe = File('$macContentsPath/MacOS/ferrislm_app')
          ..createSync(recursive: true)
          ..writeAsStringSync('');
        final List<String> macCandidates =
            FlmNativeLibrary.instance.buildCandidatePaths(
          _kMacLibName,
          cargoTargetDir: _kEnvCargoTargetDir,
          explicitLibraryPath: '/tmp/hijack.dylib',
          isReleaseMode: true,
          targetPlatform: TargetPlatform.macOS,
          resolvedExecutablePath: macExe.path,
          currentDirectory: attackerCwd,
        );
        expect(
          macCandidates,
          equals(<String>[
            '$macContentsPath/Frameworks/$_kMacLibName',
            '$macContentsPath/Frameworks/${NativeFfiConstants.macFrameworkBinary}',
          ]),
        );

        // Windows: <InstallDir>\ferrislm_app.exe -> <InstallDir>\flm_ffi.dll (never bare flm_ffi.dll or host POSIX '/'!)
        const String winExePath = r'C:\Program Files\ferrisLM\ferrislm_app.exe';
        final List<String> winCandidates =
            FlmNativeLibrary.instance.buildCandidatePaths(
          _kWindowsLibName,
          cargoTargetDir: _kEnvCargoTargetDir,
          explicitLibraryPath: r'C:\Temp\flm_ffi.dll',
          isReleaseMode: true,
          targetPlatform: TargetPlatform.windows,
          resolvedExecutablePath: winExePath,
          currentDirectory: attackerCwd,
        );
        expect(winCandidates, isNot(contains(_kWindowsLibName)));
        expect(
          winCandidates,
          equals(const <String>[
            r'C:\Program Files\ferrisLM\flm_ffi.dll',
            r'C:\Program Files\ferrisLM\lib\flm_ffi.dll',
          ]),
        );

        // Windows drive-root edge case: C:\ferrislm_app.exe -> C:\flm_ffi.dll (no double backslash C:\\flm_ffi.dll)
        final List<String> winRootCandidates =
            FlmNativeLibrary.instance.buildCandidatePaths(
          _kWindowsLibName,
          isReleaseMode: true,
          targetPlatform: TargetPlatform.windows,
          resolvedExecutablePath: r'C:\ferrislm_app.exe',
          currentDirectory: attackerCwd,
        );
        expect(
          winRootCandidates,
          equals(const <String>[
            r'C:\flm_ffi.dll',
            r'C:\lib\flm_ffi.dll',
          ]),
        );

        // Android: APK jniLibs via Bionic linker only — zero filesystem candidate paths.
        final List<String> androidCandidates =
            FlmNativeLibrary.instance.buildCandidatePaths(
          _kLinuxLibName,
          cargoTargetDir: _kEnvCargoTargetDir,
          explicitLibraryPath: '/data/local/tmp/libflm_ffi.so',
          isReleaseMode: true,
          targetPlatform: TargetPlatform.android,
          resolvedExecutablePath: '/system/bin/app_process64',
          currentDirectory: attackerCwd,
        );
        expect(androidCandidates, isEmpty);
      },
    );

    test(
      'resolveDynamicLibraryWithOptions in release mode refuses planted CWD/env libraries and fails closed',
      () {
        final Directory tempDir = Directory.systemTemp.createTempSync(
          'flm_s02_resolve_',
        );
        addTearDown(() => tempDir.deleteSync(recursive: true));

        final Directory cleanBundleDir = Directory(
          '${tempDir.path}/signed_bundle',
        )..createSync(recursive: true);
        final File fakeExe = File('${cleanBundleDir.path}/ferrislm_app')
          ..writeAsStringSync('');

        final Directory attackerDir = Directory('${tempDir.path}/attacker_cwd')
          ..createSync(recursive: true);
        final Directory attackerTargetRelease = Directory(
          '${attackerDir.path}/target/release',
        )..createSync(recursive: true);

        // If a real repo libflm_ffi.so exists, copy it into the attacker CWD & env path
        // to prove release mode genuinely refuses a valid, symbol-complete planted .so!
        final String libName = FlmNativeLibrary.canonicalLibraryName();
        final List<String> realCandidates =
            FlmNativeLibrary.instance.buildCandidatePaths(
          libName,
          isReleaseMode: false,
        );
        File? realBuiltDylib;
        for (final String candidate in realCandidates) {
          final File f = File(candidate);
          if (f.existsSync()) {
            realBuiltDylib = f;
            break;
          }
        }

        final File plantedEnvLib = File('${attackerDir.path}/planted_$libName');
        final File plantedCwdTargetLib = File(
          '${attackerTargetRelease.path}/$libName',
        );
        if (realBuiltDylib != null) {
          realBuiltDylib.copySync(plantedEnvLib.path);
          realBuiltDylib.copySync(plantedCwdTargetLib.path);
        } else {
          plantedEnvLib.writeAsBytesSync(const <int>[0x7f, 0x45, 0x4c, 0x46]);
          plantedCwdTargetLib.writeAsBytesSync(
            const <int>[0x7f, 0x45, 0x4c, 0x46],
          );
        }

        FlmNativeLibrary.instance.resetForTesting();
        expect(
          () => FlmNativeLibrary.instance.resolveDynamicLibraryWithOptions(
            isReleaseMode: true,
            targetPlatform: TargetPlatform.linux,
            resolvedExecutablePath: fakeExe.path,
            environment: <String, String>{
              NativeFfiConstants.envLibFlmFfiPath: plantedEnvLib.path,
              NativeFfiConstants.envCargoTargetDir:
                  '${attackerDir.path}/target',
            },
            currentDirectory: attackerDir,
            allowProcessFallback: false,
          ),
          throwsA(
            isA<StateError>().having(
              (StateError e) => e.message,
              'message',
              allOf(
                isNot(contains(attackerDir.path)),
                contains(cleanBundleDir.path),
              ),
            ),
          ),
        );
      },
    );

    test(
      'debug/profile mode (!isReleaseMode) preserves LIBFLM_FFI_PATH and CARGO_TARGET_DIR developer overrides',
      () {
        final List<String> devCandidates =
            FlmNativeLibrary.instance.buildCandidatePaths(
          _kLinuxLibName,
          cargoTargetDir: _kEnvCargoTargetDir,
          explicitLibraryPath: _kEnvHijackPath,
          isReleaseMode: false,
          targetPlatform: TargetPlatform.linux,
        );
        expect(devCandidates.first, equals(_kEnvHijackPath));
        expect(
          devCandidates,
          contains('$_kEnvCargoTargetDir/release/$_kLinuxLibName'),
        );
        expect(
          devCandidates,
          contains('$_kEnvCargoTargetDir/debug/$_kLinuxLibName'),
        );
      },
    );

    test(
      'Gate R [P1-1] [S-02]: resolveNativeFlmFfiExternalLibrary(isReleaseMode: true) throws StateError instead of returning null when signed bundle library is absent',
      () {
        FlmNativeLibrary.instance.resetForTesting();
        chat_ffi.DynamicLibraryChatRuntimeService.instance.resetForTesting();
        expect(
          () => resolveNativeFlmFfiExternalLibrary(isReleaseMode: true),
          throwsA(isA<StateError>()),
          reason:
              'Release mode must fail closed instead of returning null and falling through to FRB default loader',
        );
        // Also verify the production main.dart / wakeup entrypoint wrapper in
        // frb_chat_event_ffi_io.dart (both cold and after probeHardware latches _lookupAttempted).
        expect(
          () =>
              chat_ffi.resolveNativeFlmFfiExternalLibrary(isReleaseMode: true),
          throwsA(isA<StateError>()),
          reason:
              'frb_chat_event_ffi_io entrypoint wrapper must fail closed in release mode',
        );
        FlmNativeLibrary.instance.resetForTesting();
        chat_ffi.DynamicLibraryChatRuntimeService.instance.resetForTesting();
        chat_ffi.FrbChatEventFfi.probeHardware();
        expect(
          () =>
              chat_ffi.resolveNativeFlmFfiExternalLibrary(isReleaseMode: true),
          throwsA(isA<StateError>()),
          reason:
              'Even after probeHardware() latches _lookupAttempted, release-mode resolveNativeFlmFfiExternalLibrary must still throw StateError',
        );
      },
    );
  });
}
