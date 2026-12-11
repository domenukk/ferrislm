import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

import 'package:ferrislm_app/src/core/services/flm_native_library_io.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/rust/api/app.dart' as frb_app;
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/rust/frb_generated.dart';

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  group('On-Device iPhone Hardware Benchmark (A18 Pro)', () {
    late String storeDir;
    const backend = FrbBackendService();

    setUpAll(() async {
      debugPrint(
          '>>> [IPHONE_BENCH] Initializing native Rust runtime on device...');
      debugPrint(
          '>>> [IPHONE_BENCH] OS: ${Platform.operatingSystem} ${Platform.operatingSystemVersion}');
      debugPrint(
          '>>> [IPHONE_BENCH] CPU Cores: ${Platform.numberOfProcessors}');

      final extLib = resolveNativeFlmFfiExternalLibrary();
      if (!RustLib.instance.initialized) {
        await RustLib.init(externalLibrary: extLib);
      }
      expect(RustLib.instance.initialized, isTrue);

      FrbBackendService.initializeDefaultFrbBindings();

      debugPrint(
          '>>> [IPHONE_BENCH] resolvedExecutable: ${Platform.resolvedExecutable}');
      final exeParent = File(Platform.resolvedExecutable).parent;
      debugPrint('>>> [IPHONE_BENCH] exeParent: ${exeParent.path}');
      try {
        final infoPlist = File('${exeParent.path}/Info.plist');
        if (infoPlist.existsSync()) {
          debugPrint('>>> [IPHONE_BENCH] Info.plist exists in exeParent');
        }
      } catch (e) {
        debugPrint('>>> [IPHONE_BENCH] Error checking Info.plist: $e');
      }
      final appDir = Directory.systemTemp.parent;
      final docsDir = Directory('${appDir.path}/Documents');
      if (!docsDir.existsSync()) {
        try {
          docsDir.createSync(recursive: true);
        } catch (e) {
          debugPrint('>>> [IPHONE_BENCH] Note creating docsDir: $e');
        }
      }
      storeDir =
          docsDir.existsSync() ? docsDir.path : Directory.systemTemp.path;
      debugPrint('>>> [IPHONE_BENCH] Own Container: ${appDir.path}');
      debugPrint('>>> [IPHONE_BENCH] Selected Store dir: $storeDir');

      try {
        final modelsDir = Directory('$storeDir/models');
        if (modelsDir.existsSync()) {
          final entries = modelsDir.listSync();
          for (final e in entries) {
            if (e is Directory) {
              final files =
                  e.listSync().map((f) => f.path.split('/').last).toList();
              debugPrint(
                  '>>> [IPHONE_BENCH] Model dir ${e.path.split('/').last} contains: $files');
            }
          }
        } else {
          debugPrint(
              '>>> [IPHONE_BENCH] WARNING: models directory not found at $storeDir/models');
        }
      } catch (e) {
        debugPrint('>>> [IPHONE_BENCH] Error checking modelsDir: $e');
      }

      await frb_app.initApp(
        cfg: AppConfig(
          storeDir: storeDir,
          maxConversations: BigInt.from(50),
          autoTitle: false,
        ),
      );
      debugPrint('>>> [IPHONE_BENCH] Native app initialized successfully.');

      try {
        final catModels = await backend.listModels();
        for (final m in catModels) {
          debugPrint(
              '>>> [IPHONE_BENCH] Catalogue entry: id=${m.id}, installState=${m.installState}, name=${m.displayName}');
        }
      } catch (e) {
        debugPrint('>>> [IPHONE_BENCH] Error listing catalogue models: $e');
      }
    });

    testWidgets('Benchmark Qwen3.5-0.8B-MLX-4bit on iPhone', (tester) async {
      final qwenDir = Directory('$storeDir/models/Qwen3.5-0.8B-MLX-4bit');
      if (!qwenDir.existsSync()) {
        debugPrint(
            '>>> [IPHONE_BENCH] Qwen3.5-0.8B-MLX-4bit not found, skipping');
        return;
      }

      debugPrint(
          '>>> [IPHONE_BENCH] Starting Qwen3.5-0.8B-MLX-4bit benchmark...');
      final convId = await backend.createConversation('assistant');
      expect(convId, isNotEmpty);

      const prompt = 'Why is the sky blue? Answer in two concise sentences.';
      final stopwatch = Stopwatch()..start();
      int firstTokenMs = 0;
      final textBuffer = StringBuffer();
      int tokenCount = 0;
      TurnCompleted? completedEvent;
      String? failureMessage;

      final completer = Completer<void>();
      final stream = backend.send(
        convId,
        const UserInput(
          text: prompt,
          attachments: [],
          lineComments: [],
          modelOverride: 'Qwen3.5-0.8B-MLX-4bit',
          inputProvenance: InputProvenance.typed,
        ),
      );

      stream.listen(
        (event) {
          if (event is TextDelta) {
            if (firstTokenMs == 0) {
              firstTokenMs = stopwatch.elapsedMilliseconds;
            }
            tokenCount++;
            textBuffer.write(event.text);
          } else if (event is TurnCompleted) {
            completedEvent = event;
          } else if (event is TurnFailed) {
            failureMessage = event.message;
            debugPrint(
                '>>> [IPHONE_BENCH] Qwen3.5 TurnFailed: ${event.message}');
          } else {
            debugPrint(
                '>>> [IPHONE_BENCH] Qwen3.5 Event: ${event.runtimeType}');
          }
        },
        onError: (err) {
          debugPrint('>>> [IPHONE_BENCH] Error during Qwen3.5 turn: $err');
          completer.completeError(err as Object);
        },
        onDone: () {
          stopwatch.stop();
          completer.complete();
        },
      );

      await completer.future;

      if (failureMessage != null) {
        debugPrint(
            '>>> [IPHONE_BENCH] FAILED: Qwen3.5 turn ended with failure: $failureMessage');
      }

      final totalMs = stopwatch.elapsedMilliseconds;
      final decodeMs = totalMs - firstTokenMs;
      final decodeTokPerSec =
          decodeMs > 0 ? (tokenCount * 1000.0 / decodeMs) : 0.0;
      final generatedText = textBuffer.toString().trim();

      debugPrint('\n======================================================');
      debugPrint('=== ON-DEVICE IPHONE RESULT: Qwen3.5-0.8B-MLX-4bit ===');
      debugPrint('======================================================');
      debugPrint('Hardware: Dominik’s iPhone (iPhone17,1, A18 Pro)');
      debugPrint('Prompt: "$prompt"');
      debugPrint('TTFT (Latency to first token): ${firstTokenMs}ms');
      debugPrint('Decode Duration: ${decodeMs}ms');
      debugPrint('Tokens Generated: $tokenCount');
      debugPrint('Decode Speed: ${decodeTokPerSec.toStringAsFixed(2)} tok/s');
      if (completedEvent != null) {
        debugPrint(
            'Backend Reported Speed: ${completedEvent!.tokensPerSecond.toStringAsFixed(2)} tok/s');
        debugPrint(
            'Backend Reported TTFT: ${completedEvent!.ttftMs.toStringAsFixed(1)}ms');
      }
      debugPrint('Generated English Text:\n"$generatedText"');
      debugPrint('======================================================\n');

      expect(tokenCount, greaterThan(0));
      expect(generatedText, isNotEmpty);
    });

    testWidgets('Benchmark edge0-8b MoE on iPhone', (tester) async {
      final edge08bDir = Directory('$storeDir/models/edge0-8b');
      if (!edge08bDir.existsSync()) {
        debugPrint('>>> [IPHONE_BENCH] edge0-8b not found, skipping');
        return;
      }

      debugPrint('>>> [IPHONE_BENCH] Starting edge0-8b benchmark...');
      final convId = await backend.createConversation('assistant');
      expect(convId, isNotEmpty);
      debugPrint(
          '>>> [IPHONE_BENCH] Created conversation $convId, sending prompt with modelOverride: edge0-8b...');

      const prompt = 'Why is the sky blue? Answer in two concise sentences.';
      final stopwatch = Stopwatch()..start();
      int firstTokenMs = 0;
      final textBuffer = StringBuffer();
      int tokenCount = 0;
      TurnCompleted? completedEvent;

      final completer = Completer<void>();
      final stream = backend.send(
        convId,
        const UserInput(
          text: prompt,
          attachments: [],
          lineComments: [],
          modelOverride: 'edge0-8b',
          inputProvenance: InputProvenance.typed,
        ),
      );

      stream.listen(
        (event) {
          if (event is TextDelta) {
            if (firstTokenMs == 0) {
              firstTokenMs = stopwatch.elapsedMilliseconds;
              debugPrint(
                  '>>> [IPHONE_BENCH] edge0-8b first token received at ${firstTokenMs}ms!');
            }
            tokenCount++;
            textBuffer.write(event.text);
            if (tokenCount % 5 == 0) {
              debugPrint(
                  '>>> [IPHONE_BENCH] edge0-8b token $tokenCount: "${textBuffer.toString().replaceAll('\n', ' ')}"');
            }
          } else if (event is TurnCompleted) {
            completedEvent = event;
            debugPrint(
                '>>> [IPHONE_BENCH] edge0-8b TurnCompleted: ${event.tokensPerSecond} tok/s');
          } else if (event is TurnFailed) {
            debugPrint(
                '>>> [IPHONE_BENCH] edge0-8b TurnFailed: ${event.message}');
          } else {
            debugPrint(
                '>>> [IPHONE_BENCH] edge0-8b Event: ${event.runtimeType}');
          }
        },
        onError: (err) {
          debugPrint('>>> [IPHONE_BENCH] Error during edge0-8b turn: $err');
          completer.completeError(err as Object);
        },
        onDone: () {
          stopwatch.stop();
          completer.complete();
        },
      );

      await completer.future;

      final totalMs = stopwatch.elapsedMilliseconds;
      final decodeMs = totalMs - firstTokenMs;
      final decodeTokPerSec =
          decodeMs > 0 ? (tokenCount * 1000.0 / decodeMs) : 0.0;
      final generatedText = textBuffer.toString().trim();

      debugPrint('\n======================================================');
      debugPrint('=== ON-DEVICE IPHONE RESULT: edge0-8b (MoE) ===');
      debugPrint('======================================================');
      debugPrint('Hardware: Dominik’s iPhone (iPhone17,1, A18 Pro)');
      debugPrint('Prompt: "$prompt"');
      debugPrint('TTFT (Latency to first token): ${firstTokenMs}ms');
      debugPrint('Decode Duration: ${decodeMs}ms');
      debugPrint('Tokens Generated: $tokenCount');
      debugPrint('Decode Speed: ${decodeTokPerSec.toStringAsFixed(2)} tok/s');
      if (completedEvent != null) {
        debugPrint(
            'Backend Reported Speed: ${completedEvent!.tokensPerSecond.toStringAsFixed(2)} tok/s');
        debugPrint(
            'Backend Reported TTFT: ${completedEvent!.ttftMs.toStringAsFixed(1)}ms');
      }
      debugPrint('Generated English Text:\n"$generatedText"');
      debugPrint('======================================================\n');

      expect(tokenCount, greaterThan(0));
      expect(generatedText, isNotEmpty);
    });
  });
}
