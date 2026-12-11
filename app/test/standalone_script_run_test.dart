import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart';
import 'package:ferrislm_app/src/rust/api/app.dart' as frb_app;
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/scripts.dart' as frb_scripts;
import 'package:ferrislm_app/src/rust/frb_generated.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('Standalone Script Runner & Shell Diagnostics', () {
    late Directory tempStoreDir;
    // Set once setUpAll has created [tempStoreDir], so a setUpAll failure
    // (e.g. a stale native library) does not cascade into a
    // LateInitializationError during tearDownAll.
    var tempStoreDirCreated = false;

    setUpAll(() async {
      final extLib = resolveNativeFlmFfiExternalLibrary();
      expect(extLib, isNotNull);
      if (!RustLib.instance.initialized) {
        await RustLib.init(externalLibrary: extLib);
      }
      tempStoreDir = await Directory.systemTemp.createTemp('flm_script_diag_');
      tempStoreDirCreated = true;
      await frb_app.initApp(
        cfg: AppConfig(
          storeDir: tempStoreDir.path,
          maxConversations: BigInt.from(50),
          autoTitle: false,
        ),
      );
    });

    tearDownAll(() async {
      if (tempStoreDirCreated && tempStoreDir.existsSync()) {
        tempStoreDir.deleteSync(recursive: true);
      }
    });

    test('scriptRunnerCapabilities returns valid capabilities', () async {
      final caps = await frb_scripts.scriptRunnerCapabilities();
      debugPrint(
          '[CAPS] embeddedPython=${caps.embeddedPython} systemShell=${caps.systemShell}');
      expect(caps.embeddedPython, isTrue);
    });

    test('execute embedded python script directly', () async {
      final Directory workspaceDir =
          Directory('${tempStoreDir.path}/flm_workspace');
      final Directory scriptsDir = Directory('${workspaceDir.path}/scripts');
      await scriptsDir.create(recursive: true);

      final File pyMathFile = File('${scriptsDir.path}/diag_math.py');
      await pyMathFile.writeAsString(
        'import math\n'
        'print("DIAG_PYTHON_START")\n'
        'print("FACT_5:", math.factorial(5))\n'
        'print("DIAG_PYTHON_END")\n',
      );

      final pyReq = frb_scripts.RunScriptRequest(
        rootId: 'sandbox',
        relPath: 'scripts/diag_math.py',
        runner: frb_scripts.ScriptRunner.embeddedPython,
        args: const <String>[],
      );

      final List<frb_scripts.ScriptRunEvent> events = [];
      final completer = Completer<void>();
      final sub = frb_scripts.runScript(req: pyReq).listen(
        (ev) {
          debugPrint('[DIAG EV] $ev');
          events.add(ev);
          if (ev is frb_scripts.ScriptRunEvent_Exited ||
              ev is frb_scripts.ScriptRunEvent_Denied) {
            if (!completer.isCompleted) completer.complete();
          }
        },
        onDone: () {
          debugPrint('[DIAG STREAM DONE]');
          if (!completer.isCompleted) completer.complete();
        },
        onError: (err) {
          debugPrint('[DIAG STREAM ERROR] $err');
          if (!completer.isCompleted) completer.complete();
        },
      );

      await completer.future.timeout(
        const Duration(seconds: 5),
        onTimeout: () {
          debugPrint('[DIAG TIMEOUT]');
        },
      );
      await sub.cancel();

      final stdoutLines = events
          .whereType<frb_scripts.ScriptRunEvent_Stdout>()
          .map((e) => e.line)
          .toList();
      debugPrint('[DIAG STDOUT LINES] $stdoutLines');
      expect(stdoutLines, contains('DIAG_PYTHON_START'));
      expect(stdoutLines, contains('FACT_5: 120'));
      expect(stdoutLines, contains('DIAG_PYTHON_END'));
    });
  });
}
