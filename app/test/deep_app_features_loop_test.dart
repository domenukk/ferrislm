import 'support/test_fonts.dart';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/thinking_mode.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_list_provider.dart';
import 'package:ferrislm_app/src/features/layout/providers/desktop_layout_provider.dart';
import 'package:ferrislm_app/src/features/project/providers/project_provider.dart';
import 'package:ferrislm_app/src/rust/api/app.dart' as frb_app;
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/scripts.dart' as frb_scripts;
import 'package:ferrislm_app/src/rust/frb_generated.dart';

const String _outputDir = '/tmp/ferrislm_visual_audit';

Future<void> _loadTestFonts() => loadRealTestFonts();

Future<void> _pumpFrames(WidgetTester tester, {int frames = 20}) async {
  for (int i = 0; i < frames; i++) {
    await tester.pump(const Duration(milliseconds: 16));
  }
}

Future<void> _captureBoundary(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String filename,
) async {
  await tester.pump();
  await tester.runAsync(() async {
    await Future<void>.delayed(const Duration(milliseconds: 150));
  });
  await _pumpFrames(tester, frames: 15);
  expect(tester.takeException(), isNull);
  await tester.runAsync(() async {
    await Directory(_outputDir).create(recursive: true);
    final BuildContext? ctx = boundaryKey.currentContext;
    if (ctx == null) {
      debugPrint('[WARN] Boundary key context null for $filename');
      return;
    }
    final RenderObject? ro = ctx.findRenderObject();
    if (ro is! RenderRepaintBoundary) {
      debugPrint('[WARN] RenderObject is not RenderRepaintBoundary: $ro');
      return;
    }
    final ui.Image image = await ro.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData != null) {
      final File file = File('$_outputDir/$filename');
      await file.writeAsBytes(byteData.buffer.asUint8List());
      debugPrint(
        '[DEEP APP CAPTURED] $filename (${file.lengthSync()} bytes)',
      );
    }
  });
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('Deep Feature Exploration & Interactive Loop Suite', () {
    late Directory tempStoreDir;
    // Set once setUpAll has created [tempStoreDir], so a setUpAll failure
    // (e.g. a stale native library) does not cascade into a
    // LateInitializationError during tearDownAll.
    var tempStoreDirCreated = false;

    setUpAll(() async {
      await _loadTestFonts();
      final extLib = resolveNativeFlmFfiExternalLibrary();
      expect(extLib, isNotNull);
      if (!RustLib.instance.initialized) {
        await RustLib.init(externalLibrary: extLib);
      }
      tempStoreDir = await Directory.systemTemp.createTemp('flm_deep_loop_');
      tempStoreDirCreated = true;

      // Seed real starter files in the workspace sandbox
      final Directory workspaceDir =
          Directory('${tempStoreDir.path}/flm_workspace');
      final Directory scriptsDir = Directory('${workspaceDir.path}/scripts');
      await scriptsDir.create(recursive: true);

      await File('${workspaceDir.path}/README.md').writeAsString(
        '# ferrisLM On-Device Workspace\n\n'
        'Autonomous local AI engine with zero-copy Vulkan compute,\n'
        'sandboxed Python REPL, and integrated POSIX shell tools.\n',
      );

      await File('${scriptsDir.path}/benchmark.py').writeAsString(
        'import sys\n'
        'print("BENCHMARK_EXECUTION_ONLINE")\n'
        'print("Python version:", sys.version.split()[0])\n'
        'total = sum(k * k for k in range(25))\n'
        'print(f"Sum of squares: {total}")\n',
      );

      await File('${scriptsDir.path}/build.sh').writeAsString(
        '#!/bin/sh\n'
        'echo "INBUILT_SHELL_ONLINE"\n'
        'pwd\n'
        'echo "BUILD_OK"\n',
      );

      await frb_app.initApp(
        cfg: AppConfig(
          storeDir: tempStoreDir.path,
          maxConversations: BigInt.from(50),
          maxTurnTokens: 32,
          autoTitle: false,
        ),
      );

      // Pre-schedule an armed task and run one task now so ScheduledTasksScreen has data
      final pyReq = frb_scripts.RunScriptRequest(
        rootId: defaultSandboxWorkspaceRoot.id,
        relPath: 'scripts/benchmark.py',
        runner: frb_scripts.ScriptRunner.embeddedPython,
        args: const <String>[],
      );
      final task1 = await frb_scripts.scheduleScriptTask(
        req: frb_scripts.ScheduleScriptRequest(
          script: pyReq,
          spec: frb_scripts.ScheduleSpec.delaySeconds(
            seconds: BigInt.from(3600),
          ),
          label: 'Hourly Python Benchmark Task',
        ),
      );
      await frb_scripts.runScheduledTaskNow(taskId: task1.taskId);

      await frb_scripts.scheduleScriptTask(
        req: frb_scripts.ScheduleScriptRequest(
          script: pyReq,
          spec: const frb_scripts.ScheduleSpec.cron(expr: '*/10 * * * *'),
          label: '10-Minute Health Cron Worker',
        ),
      );
    });

    tearDownAll(() async {
      if (tempStoreDirCreated && tempStoreDir.existsSync()) {
        tempStoreDir.deleteSync(recursive: true);
      }
    });

    testWidgets(
      'Deep E2E: File Browser, Scheduled Task Cards, Command Palette, Hub Explorer, and Multi-Turn Chat',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final GlobalKey boundaryKey = GlobalKey();

        await tester.pumpWidget(
          ProviderScope(
            child: RepaintBoundary(
              key: boundaryKey,
              child: const FlmApp(),
            ),
          ),
        );
        await _pumpFrames(tester, frames: 30);

        final element = tester.element(find.byType(ChatScreen));
        final container = ProviderScope.containerOf(element);
        final layoutNotifier = container.read(desktopLayoutProvider.notifier);
        final routerNotifier = container.read(routerProvider.notifier);
        final convNotifier = container.read(conversationListProvider.notifier);
        final chatNotifier = container.read(chatProvider.notifier);

        // 1. Create conversation and load workspace project files
        String? convId;
        await tester.runAsync(() async {
          convId = await convNotifier.createConversation('default');
          await chatNotifier.loadConversation(convId!);
          await container.read(projectProvider.notifier).refreshRoots();
        });

        // 2. Open DesktopInspector Files Tab & verify real workspace files
        layoutNotifier.selectTab(DesktopWorkbenchTab.files);
        await _captureBoundary(
          tester,
          boundaryKey,
          'deep_01_workbench_files_tree_desktop.png',
        );

        // 3. Inspect ScheduledTasksScreen with armed and fired task cards
        routerNotifier.navigateTo(AppRoute.tasks);
        await tester.pump();
        await tester.runAsync(() async {
          await Future<void>.delayed(const Duration(milliseconds: 350));
        });
        await _pumpFrames(tester, frames: 25);
        await _captureBoundary(
          tester,
          boundaryKey,
          'deep_02_scheduled_tasks_screen_desktop.png',
        );

        // 4. Open Command Palette (Ctrl+K) modal and capture
        routerNotifier.navigateTo(AppRoute.chat);
        await tester.pump();
        final paletteBtn =
            find.byKey(const Key('status_bar_command_palette_button'));
        if (paletteBtn.evaluate().isNotEmpty) {
          await tester.tap(paletteBtn);
          await _pumpFrames(tester, frames: 15);
          await _captureBoundary(
            tester,
            boundaryKey,
            'deep_03_command_palette_modal_desktop.png',
          );
          // Dismiss palette by pressing Escape
          await tester.sendKeyEvent(LogicalKeyboardKey.escape);
          await _pumpFrames(tester, frames: 10);
        }

        // 5. Open Hugging Face Hub Explorer in ModelManagerScreen
        routerNotifier.navigateTo(AppRoute.models);
        await _pumpFrames(tester, frames: 15);
        final hubTab = find.byKey(const Key('model_manager_tab_hub_explorer'));
        if (hubTab.evaluate().isNotEmpty) {
          await tester.tap(hubTab);
          await _pumpFrames(tester, frames: 20);
          await _captureBoundary(
            tester,
            boundaryKey,
            'deep_04_huggingface_hub_explorer_desktop.png',
          );
        }

        // 6. Return to Chat & execute multi-turn conversation on MiniCPM5-2B (2B)
        routerNotifier.navigateTo(AppRoute.chat);
        await _pumpFrames(tester, frames: 15);
        final textField = find.descendant(
          of: find.byType(ChatComposer),
          matching: find.byType(TextField),
        );
        expect(textField, findsWidgets);

        // Turn 1: Direct English query
        await tester.runAsync(() async {
          await chatNotifier.sendMessage(
            'What is the capital of France? Answer in one word.',
            const [],
            thinkingMode: ThinkingMode.off,
          );
          for (int poll = 0; poll < 160; poll++) {
            await Future<void>.delayed(const Duration(milliseconds: 250));
            final chatState = container.read(chatProvider);
            if (!chatState.isStreaming &&
                chatState.messages.length >= 2 &&
                chatState.messages.last.content.trim().isNotEmpty) {
              break;
            }
          }
        });
        await _pumpFrames(tester, frames: 20);

        // Turn 2: Follow-up math question
        await tester.runAsync(() async {
          await chatNotifier.sendMessage(
            'What is 15 multiplied by 4? Answer with just the number.',
            const [],
            thinkingMode: ThinkingMode.off,
          );
          for (int poll = 0; poll < 160; poll++) {
            await Future<void>.delayed(const Duration(milliseconds: 250));
            final chatState = container.read(chatProvider);
            if (!chatState.isStreaming &&
                chatState.messages.length >= 4 &&
                chatState.messages.last.content.trim().isNotEmpty) {
              break;
            }
          }
        });
        await _pumpFrames(tester, frames: 20);

        await _captureBoundary(
          tester,
          boundaryKey,
          'deep_05_multi_turn_live_chat_desktop.png',
        );

        // 7. Verify Timeline DAG in DesktopInspector
        layoutNotifier.selectTab(DesktopWorkbenchTab.timeline);
        await _captureBoundary(
          tester,
          boundaryKey,
          'deep_06_trajectory_timeline_workbench_desktop.png',
        );

        // 8. Verify Telemetry & Hardware Monitor in DesktopInspector
        layoutNotifier.selectTab(DesktopWorkbenchTab.telemetry);
        await _captureBoundary(
          tester,
          boundaryKey,
          'deep_07_telemetry_metrics_desktop.png',
        );
      },
    );
  });
}
