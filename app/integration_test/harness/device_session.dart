// Shared real-FFI session bootstrap for the on-device integration tests (L172, L173).
//
// Initializes the Rust library, forwards Rust INFO-and-above logs into the results log, resets the
// app store to a fresh state (keeping installed weights and the compiled-shader cache), opens the
// app, and lists the ready local models smallest first.

import 'dart:io';

import 'package:flutter/services.dart';

import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/flm_native_library_io.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/core/startup/store_dir.dart';
import 'package:ferrislm_app/src/rust/api/app.dart' as frb_app;
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/log.dart' as frb_log;
import 'package:ferrislm_app/src/rust/frb_generated.dart';

import 'device_checks.dart';
import 'device_turn_runner.dart';

/// Conversations the app keeps open during a device run.
const int kDeviceMaxConversations = 50;

const MethodChannel _kIosServiceChannel =
    MethodChannel('com.ferrislm.app/service');

Future<void> _enableKeepScreenAwakeIfSupported(DeviceResultsLog log) async {
  if (!Platform.isIOS) {
    return;
  }
  try {
    await _kIosServiceChannel.invokeMethod<bool>(
      'setKeepScreenAwake',
      const <String, Object>{'enabled': true},
    );
    log.record('keep_screen_awake=true');
  } on MissingPluginException catch (err) {
    log.record('keep_screen_awake skipped (plugin unavailable): $err');
  } on PlatformException catch (err) {
    log.record('keep_screen_awake skipped (platform error): $err');
  }
}

/// App store and model catalogue of one on-device test run.
class DeviceSession {
  DeviceSession(this.storeDir, this.ready);

  /// Persistent app store directory the run writes into.
  final String storeDir;

  /// Ready local models, smallest first.
  final List<ModelCatalogueEntry> ready;
}

/// Boots the app on a fresh store and opens [resultsFileName] next to it.
///
/// [modelFilter] is a comma-separated list of model ids to restrict the run to (empty = every
/// ready model).
Future<DeviceSession> openDeviceSession(
  FrbBackendService backend, {
  required DeviceResultsLog log,
  required String resultsFileName,
  required String modelFilter,
}) async {
  if (!RustLib.instance.initialized) {
    await RustLib.init(externalLibrary: resolveNativeFlmFfiExternalLibrary());
  }
  FrbBackendService.initializeDefaultFrbBindings();
  frb_log.logStream().listen((dynamic r) {
    if (r.level == 'TRACE' || r.level == 'DEBUG') {
      return;
    }
    log.record('RUST ${r.level} ${r.target}: '
        '${r.message.toString().replaceAll('\n', r'\n')}');
  });
  final String storeDir = preparePersistentStoreDir(
      const DefaultPlatformDetector().currentPlatform);
  final Directory storeDirectory = Directory(storeDir);
  if (storeDirectory.existsSync()) {
    for (final FileSystemEntity entity
        in storeDirectory.listSync(followLinks: false)) {
      final String name = entityName(entity);
      if (name.isEmpty || kPreservedStoreEntries.contains(name)) {
        continue;
      }
      entity.deleteSync(recursive: true);
    }
  }
  log.open('$storeDir/$resultsFileName');
  log.record('storeDir=$storeDir');
  await _enableKeepScreenAwakeIfSupported(log);
  await frb_app.initApp(
    cfg: AppConfig(
      storeDir: storeDir,
      maxConversations: BigInt.from(kDeviceMaxConversations),
      autoTitle: false,
    ),
  );
  final List<String> filter = modelFilter
      .split(',')
      .map((String s) => s.trim())
      .where((String s) => s.isNotEmpty)
      .toList();
  final List<ModelCatalogueEntry> all = await backend.listModels();
  final List<ModelCatalogueEntry> ready = all
      .where((ModelCatalogueEntry m) =>
          m.installState == ModelInstallState.ready &&
          (filter.isEmpty || filter.any((String f) => sameModel(m.id, f))))
      .toList()
    ..sort((ModelCatalogueEntry a, ModelCatalogueEntry b) =>
        a.diskUsageBytes.compareTo(b.diskUsageBytes));
  for (final ModelCatalogueEntry m in ready) {
    log.record('ready model id=${m.id} bytes=${m.diskUsageBytes} '
        'size=${m.sizeTag} arch=${m.architecture}');
  }
  return DeviceSession(storeDir, ready);
}
