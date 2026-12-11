// Live end-to-end Apple Intelligence (`FoundationModels.framework`) verification
// through the real Swift MethodChannel <-> Dart bridge <-> Rust FFI (`OsSystemInferenceBackend`).
//
// Run on macOS 26+:
//   cd app && FLM_SKIP_XCODE_RUST_BUILD=1 flutter test integration_test/apple_intelligence_live_e2e_test.dart -d macos
// Run on physical iPhone (iOS 26+):
//   cd app && FLM_SKIP_XCODE_RUST_BUILD=1 flutter test integration_test/apple_intelligence_live_e2e_test.dart -d <udid>

import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/flm_native_library_io.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/core/services/host_device_bridge.dart';
import 'package:ferrislm_app/src/core/startup/store_dir.dart';
import 'package:ferrislm_app/src/rust/api/app.dart' as frb_app;
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/log.dart' as frb_log;
import 'package:ferrislm_app/src/rust/frb_generated.dart';

import 'harness/device_turn_runner.dart';

const String kLogTag = '>>> [APPLE_INTELLIGENCE_E2E]';
const String kPreset = 'assistant';
const Duration kTurnTimeout = Duration(seconds: 90);
const bool kExitAfterTests = bool.fromEnvironment('FLM_EXIT_AFTER_TESTS');

final DeviceResultsLog log = DeviceResultsLog(kLogTag);

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  const FrbBackendService backend = FrbBackendService();
  late Directory tempStoreDir;

  setUpAll(() async {
    if (!RustLib.instance.initialized) {
      await RustLib.init(externalLibrary: resolveNativeFlmFfiExternalLibrary());
    }
    FrbBackendService.initializeDefaultFrbBindings();
    final String persistentStoreDir = preparePersistentStoreDir(
      const DefaultPlatformDetector().currentPlatform,
    );
    final Directory persistentDir = Directory(persistentStoreDir);
    if (!persistentDir.existsSync()) {
      persistentDir.createSync(recursive: true);
    }
    tempStoreDir = await Directory.systemTemp.createTemp('flm_apple_ai_e2e_');
    log.open('$persistentStoreDir/apple_intelligence_e2e.log');
    frb_log.logStream().listen((dynamic r) {
      if (r.level == 'TRACE') {
        return;
      }
      log.record(
        'RUST ${r.level} ${r.target}: ${r.message.toString().replaceAll('\n', r'\n')}',
      );
    });
    await backend.init(
      AppConfig(
        storeDir: tempStoreDir.path,
        maxConversations: BigInt.from(10),
        autoTitle: false,
      ),
    );
  });

  tearDownAll(() async {
    log.record('APPLE_INTELLIGENCE_E2E_COMPLETE');
    FrbBackendService.stopDeviceBridgePump();
    await frb_app.shutdownApp();
    if (tempStoreDir.existsSync()) {
      tempStoreDir.deleteSync(recursive: true);
    }
    if (kExitAfterTests) {
      exit(0);
    }
  });

  testWidgets(
    'Apple Intelligence surfaces as Ready and streams live single- and multi-turn responses',
    (WidgetTester _) async {
      final OsModelAvailability availability =
          await const FlutterHostDeviceBridge().probeOsLocalModelAvailability();
      log.record('probed availability=${availability.toJson()}');

      final String expectedModelId = Platform.isMacOS
          ? 'os/apple-foundation-models-macos'
          : 'os/apple-foundation-models';

      expect(
        availability.isAvailable,
        isTrue,
        reason:
            'Apple FoundationModels is not available on this host: ${availability.toJson()}',
      );

      final List<ModelCatalogueEntry> models = await backend.listModels();
      final List<ModelCatalogueEntry> matching = models
          .where((ModelCatalogueEntry m) => m.id == expectedModelId)
          .toList();
      expect(
        matching,
        isNotEmpty,
        reason:
            'Expected $expectedModelId in listModels(), got ${models.map((ModelCatalogueEntry m) => m.id).toList()}',
      );
      expect(
        matching.first.installState,
        equals(ModelInstallState.ready),
        reason: 'Expected $expectedModelId to be ready',
      );
      log.record(
        'catalogue entry ready: id=${matching.first.id} name=${matching.first.displayName}',
      );

      final String convId = await backend.createConversation(kPreset);
      final DeviceTurnOutcome turn1 = await runDeviceTurn(
        backend,
        convId,
        'What is the capital of France? Reply with just the city name.',
        modelOverride: expectedModelId,
        timeout: kTurnTimeout,
        log: log,
      );
      log.record(
        'turn1 model=${turn1.modelId} ttft_ms=${turn1.completed?.ttftMs.toStringAsFixed(0)} '
        'elapsed_ms=${turn1.elapsedMs} text=${turn1.text.trim()} failure=${turn1.failure}',
      );
      expect(turn1.failure, isNull, reason: 'turn1 failed: ${turn1.failure}');
      expect(
        turn1.modelId,
        equals(expectedModelId),
        reason:
            'Expected turn1 to run on $expectedModelId (not fallback local weights), got ${turn1.modelId}',
      );
      expect(
        turn1.text.toLowerCase(),
        contains('paris'),
        reason:
            'Expected Paris in Apple Intelligence reply, got: ${turn1.text}',
      );

      final DeviceTurnOutcome turn2 = await runDeviceTurn(
        backend,
        convId,
        'Remember my code word is ORION42. Reply with just OK.',
        modelOverride: expectedModelId,
        timeout: kTurnTimeout,
        log: log,
      );
      log.record(
        'turn2 model=${turn2.modelId} elapsed_ms=${turn2.elapsedMs} '
        'text=${turn2.text.trim()} failure=${turn2.failure}',
      );
      expect(turn2.failure, isNull, reason: 'turn2 failed: ${turn2.failure}');
      expect(turn2.modelId, equals(expectedModelId));
      expect(turn2.text.trim(), isNotEmpty);

      final DeviceTurnOutcome turn3 = await runDeviceTurn(
        backend,
        convId,
        'What was my code word? Reply with just the code word.',
        modelOverride: expectedModelId,
        timeout: kTurnTimeout,
        log: log,
      );
      log.record(
        'turn3 model=${turn3.modelId} elapsed_ms=${turn3.elapsedMs} '
        'text=${turn3.text.trim()} failure=${turn3.failure}',
      );
      expect(turn3.failure, isNull, reason: 'turn3 failed: ${turn3.failure}');
      expect(turn3.modelId, equals(expectedModelId));
      expect(
        turn3.text.toUpperCase(),
        contains('ORION42'),
        reason:
            'Expected ORION42 recall from Apple Intelligence, got: ${turn3.text}',
      );
      log.record('APPLE_INTELLIGENCE_E2E_ALL_ASSERTIONS_PASSED');
    },
  );
}
