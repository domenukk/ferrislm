import 'support/test_fonts.dart';
import 'dart:async';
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
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/thinking_mode.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_list_provider.dart';
import 'package:ferrislm_app/src/features/layout/providers/desktop_layout_provider.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/project/providers/project_provider.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';
import 'package:ferrislm_app/src/rust/api/app.dart' as frb_app;
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/scripts.dart' as frb_scripts;
import 'package:ferrislm_app/src/rust/frb_generated.dart';

const String _outputDir = '/tmp/ferrislm_visual_audit';
const int _kInferencePollIntervalMs = 250;
// Software Vulkan (Lavapipe) or an unoptimized debug libflm_ffi.so can exceed
// 120s under concurrent -j 2 load before emitting the final token; the loop
// breaks immediately once `!isStreaming && content.isNotEmpty`.
const int _kMaxInferencePolls = 960;

Future<void> _loadTestFonts() => loadRealTestFonts();

Future<void> _pumpFrames(WidgetTester tester, {int frames = 20}) async {
  for (var i = 0; i < frames; i++) {
    await tester.pump(const Duration(milliseconds: 16));
  }
}

/// Waits for a finished assistant reply, pumping between polls.
///
/// Streamed tokens reach [chatProvider] through timers that belong to the test's
/// fake clock, so waiting inside `runAsync` alone never lets a reply arrive.
Future<void> _pumpUntilReply(
  WidgetTester tester,
  ProviderContainer container, {
  required int minMessages,
}) async {
  for (int poll = 0; poll < _kMaxInferencePolls; poll++) {
    await tester.runAsync(
      () => Future<void>.delayed(
        const Duration(milliseconds: _kInferencePollIntervalMs),
      ),
    );
    await _pumpFrames(tester);
    final chatState = container.read(chatProvider);
    if (!chatState.isStreaming &&
        chatState.errorMessage != null &&
        chatState.errorMessage!.trim().isNotEmpty) {
      fail('Assistant turn failed: ${chatState.errorMessage}');
    }
    if (!chatState.isStreaming &&
        chatState.messages.length >= minMessages &&
        chatState.messages.last.content.trim().isNotEmpty) {
      return;
    }
  }
  final chatState = container.read(chatProvider);
  fail(
    'No finished reply after $_kMaxInferencePolls polls: '
    'messages=${chatState.messages.length}, '
    'isStreaming=${chatState.isStreaming}, error=${chatState.errorMessage}',
  );
}

Future<void> _captureBoundary(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String filename,
) async {
  await tester.pump();
  await tester.runAsync(() async {
    await Future<void>.delayed(const Duration(milliseconds: 180));
  });
  await _pumpFrames(tester, frames: 15);
  await tester.runAsync(() async {
    await Future<void>.delayed(const Duration(milliseconds: 80));
  });
  await _pumpFrames(tester, frames: 10);
  expect(tester.takeException(), isNull);
  await tester.runAsync(() async {
    await Directory(_outputDir).create(recursive: true);
    final RenderRepaintBoundary boundary = boundaryKey.currentContext!
        .findRenderObject()! as RenderRepaintBoundary;
    final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    expect(byteData, isNotNull);
    final Uint8List pngBytes = byteData!.buffer.asUint8List();
    final File file = File('$_outputDir/$filename');
    await file.writeAsBytes(pngBytes, flush: true);
    debugPrint('[FULL APP CAPTURED] $filename (${pngBytes.length} bytes)');
  });
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('Full-App Interactive Click-Through & Screenshot Verification Loop',
      () {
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
      tempStoreDir = await Directory.systemTemp.createTemp('flm_click_loop_');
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
    });

    tearDownAll(() async {
      if (tempStoreDirCreated && tempStoreDir.existsSync()) {
        tempStoreDir.deleteSync(recursive: true);
      }
    });

    testWidgets(
      'Click through every route, workbench tab, composer action, and viewport in real FlmApp',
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
        expect(
            container.read(backendServiceProvider), isA<FrbBackendService>());

        // 1. Create initial conversation, seed starter workspace files, and capture Empty Chat + Desktop 3-pane layout
        final convNotifier = container.read(conversationListProvider.notifier);
        final chatNotifier = container.read(chatProvider.notifier);
        String? convId;
        await tester.runAsync(() async {
          final ws = container.read(workspaceServiceProvider);
          final roots = await ws.roots();
          if (roots.isNotEmpty) {
            final rootId = roots.first.id;
            try {
              await ws.mkdir(rootId, 'scripts');
            } catch (err) {
              debugPrint('scripts dir setup note: $err');
            }
            for (final entry in defaultWorkspaceStarterFiles.entries) {
              try {
                await ws.writeFile(rootId, entry.key, entry.value);
              } catch (err) {
                debugPrint('workspace file setup note: $err');
              }
            }
            await container.read(projectProvider.notifier).refreshRoots();
          }
          convId = await convNotifier.createConversation('default');
          container.read(routerProvider.notifier).openConversation(convId!);
          await chatNotifier.loadConversation(convId!);
        });
        expect(
          container.read(conversationListProvider).conversations,
          isNotEmpty,
        );
        await _captureBoundary(
          tester,
          boundaryKey,
          'full_app_01_empty_chat_desktop.png',
        );

        // 2. Type '/' to trigger live SlashCommandsPopup and capture
        final textField = find.descendant(
          of: find.byType(ChatComposer),
          matching: find.byType(TextField),
        );
        await tester.enterText(textField, '/');
        await _captureBoundary(
          tester,
          boundaryKey,
          'full_app_02_slash_popup_desktop.png',
        );
        await tester.enterText(textField, '');
        await _pumpFrames(tester, frames: 10);

        expect(
          container.read(modelManagerProvider).hasActiveModel,
          isTrue,
          reason: 'No local model found. Generate one with: '
              'python3 scripts/gen_tiny_hf_fixture.py models/flm-tiny',
        );

        // 3. Dispatch real English prompt through libflm_ffi.so (Vulkan / Lavapipe)
        await tester.runAsync(() async {
          await chatNotifier.sendMessage(
            'What is the capital of France? Answer in one word.',
            const [],
            thinkingMode: ThinkingMode.off,
          );
        });
        await _pumpUntilReply(tester, container, minMessages: 2);
        await _pumpFrames(tester, frames: 20);
        final finalChatState = container.read(chatProvider);
        debugPrint('MESSAGES COUNT: ${finalChatState.messages.length}');
        for (final m in finalChatState.messages) {
          debugPrint(
              'MSG: role=${m.role}, content="${m.content}", reasoning="${m.reasoning.text}"');
        }
        debugPrint(
            'CHAT STATE: isStreaming=${finalChatState.isStreaming}, err="${finalChatState.errorMessage}"');
        debugPrint(
            'MODEL STATE: active="${container.read(modelManagerProvider).activeModelId}", hasActive=${container.read(modelManagerProvider).hasActiveModel}');
        expect(finalChatState.messages.length, greaterThanOrEqualTo(2));
        final msg = finalChatState.messages.last;
        final String assistantReply =
            msg.content.trim().isNotEmpty ? msg.content : msg.reasoning.text;
        debugPrint('[REAL VULKAN INFERENCE OUT] $assistantReply');
        await _captureBoundary(
          tester,
          boundaryKey,
          'full_app_03_active_chat_turn_desktop.png',
        );

        // 3b. Follow-up turn
        await tester.runAsync(() async {
          await chatNotifier.sendMessage(
            'What is 2 + 2? Answer with just the number.',
            const [],
            thinkingMode: ThinkingMode.off,
          );
        });
        await _pumpUntilReply(tester, container, minMessages: 4);
        await _pumpFrames(tester, frames: 20);
        final multiModelChatState = container.read(chatProvider);
        expect(multiModelChatState.messages.length, greaterThanOrEqualTo(4));
        final msg2 = multiModelChatState.messages.last;
        final String secondReply =
            msg2.content.trim().isNotEmpty ? msg2.content : msg2.reasoning.text;
        debugPrint('[REAL VULKAN EDGE0-8B INFERENCE OUT] $secondReply');
        await _captureBoundary(
          tester,
          boundaryKey,
          'full_app_03b_edge0_8b_chat_turn_desktop.png',
        );

        // 4. Cycle through every Right-Pane DesktopWorkbenchTab in DesktopInspector
        final layoutNotifier = container.read(desktopLayoutProvider.notifier);
        for (final DesktopWorkbenchTab tab in <DesktopWorkbenchTab>[
          DesktopWorkbenchTab.files,
          DesktopWorkbenchTab.diffReview,
          DesktopWorkbenchTab.timeline,
          DesktopWorkbenchTab.swarm,
          DesktopWorkbenchTab.telemetry,
        ]) {
          layoutNotifier.selectTab(tab);
          await _captureBoundary(
            tester,
            boundaryKey,
            'full_app_04_workbench_${tab.name}_desktop.png',
          );
        }

        // 5. Open a Studio artifact (StudyDeck & VisualDiagram) inside full FlmApp
        container.read(studioProvider.notifier).upsertArtifact(
              ArtifactRecord(
                id: 'art_diagram_1',
                title: 'FerrisLM MoE Routing Graph',
                kind: ArtifactKind.visualDiagram,
                createdAt: DateTime.now(),
                versions: <ArtifactVersion>[
                  ArtifactVersion(
                    versionNumber: 1,
                    createdAt: DateTime.now(),
                    content:
                        'flowchart TD\n  A[Token Input] --> B[Prerouter L7..22]\n  B --> C[Top-8 Expert Gather]\n  C --> D[SwiGLU Down Proj]',
                  ),
                ],
              ),
            );
        layoutNotifier.selectTab(DesktopWorkbenchTab.studio);
        await _captureBoundary(
          tester,
          boundaryKey,
          'full_app_05_studio_diagram_in_app_desktop.png',
        );

        // 6. Navigate across Left NavigationRail routes (Models, Tasks, History, Settings)
        final routerNotifier = container.read(routerProvider.notifier);
        for (final AppRoute route in <AppRoute>[
          AppRoute.models,
          AppRoute.tasks,
          AppRoute.history,
          AppRoute.settings,
        ]) {
          routerNotifier.navigateTo(route);
          await _captureBoundary(
            tester,
            boundaryKey,
            'full_app_06_route_${route.name}_desktop.png',
          );
        }

        // 7. Click through all Settings sub-sections on Desktop
        for (final String label in <String>[
          'Models & Backend',
          'Assistant',
          'Tools & Agents',
          'Security & Privacy',
          'Developer',
        ]) {
          final Finder navItem = find.text(label);
          if (navItem.evaluate().isNotEmpty) {
            await tester.tap(navItem.first);
            final String slug =
                label.toLowerCase().replaceAll(RegExp(r'[^a-z0-9]+'), '_');
            await _captureBoundary(
              tester,
              boundaryKey,
              'full_app_06b_settings_${slug}_desktop.png',
            );
          }
        }

        // 8. Switch to Mobile viewport (390x844) and click through routes
        container.read(studioProvider.notifier).closeStudio();
        routerNotifier.navigateTo(AppRoute.chat);
        tester.view.physicalSize = const Size(390, 844);
        await _captureBoundary(
          tester,
          boundaryKey,
          'full_app_07_chat_mobile.png',
        );

        routerNotifier.navigateTo(AppRoute.models);
        await _captureBoundary(
          tester,
          boundaryKey,
          'full_app_08_models_mobile.png',
        );

        routerNotifier.navigateTo(AppRoute.settings);
        await _captureBoundary(
          tester,
          boundaryKey,
          'full_app_09_settings_mobile.png',
        );

        // Switch back to Desktop viewport & inspect UI tabs
        tester.view.physicalSize = const Size(1440, 900);
        container.read(studioProvider.notifier).setSheetOpen(true);

        // 9. Slash Commands in Chat: dispatch /status and capture UI
        routerNotifier.navigateTo(AppRoute.chat);
        await tester.runAsync(() async {
          await chatNotifier.sendMessage('/status', const []);
          await Future<void>.delayed(const Duration(milliseconds: 350));
        });
        await _pumpFrames(tester, frames: 20);
        expect(
          container.read(chatProvider).messages.last.content,
          contains('### Session Status'),
        );
        await _captureBoundary(
          tester,
          boundaryKey,
          'full_app_10_slash_status_desktop.png',
        );

        // 10. Swarm Supervisor in Desktop Workbench
        layoutNotifier.selectTab(DesktopWorkbenchTab.swarm);
        await _captureBoundary(
          tester,
          boundaryKey,
          'full_app_11_swarm_supervisor_desktop.png',
        );

        // 11. Scheduled Tasks Overview in Desktop UI
        routerNotifier.navigateTo(AppRoute.tasks);
        await _captureBoundary(
          tester,
          boundaryKey,
          'full_app_12_scheduled_tasks_runner_desktop.png',
        );
      },
    );

    test(
        'Agentic Inbuilt Python Interpreter: execute embedded Python & verify stdout/stderr',
        () async {
      final Directory workspaceDir =
          Directory('${tempStoreDir.path}/flm_workspace');
      final Directory scriptsDir = Directory('${workspaceDir.path}/scripts');
      await scriptsDir.create(recursive: true);

      final File pyMathFile = File('${scriptsDir.path}/agentic_math.py');
      await pyMathFile.writeAsString(
        'import math\n'
        'print("AGENTIC_PYTHON_OUTPUT_START")\n'
        'fact = math.factorial(5)\n'
        'print(f"Factorial 5 = {fact}")\n'
        'print("AGENTIC_PYTHON_OUTPUT_END")\n',
      );

      final pyReq = frb_scripts.RunScriptRequest(
        rootId: defaultSandboxWorkspaceRoot.id,
        relPath: 'scripts/agentic_math.py',
        runner: frb_scripts.ScriptRunner.embeddedPython,
        args: const <String>[],
      );

      final List<frb_scripts.ScriptRunEvent> pyEvents = [];
      final completer = Completer<void>();
      final sub = frb_scripts.runScript(req: pyReq).listen(
        (ev) {
          pyEvents.add(ev);
          if (ev is frb_scripts.ScriptRunEvent_Exited ||
              ev is frb_scripts.ScriptRunEvent_Denied) {
            if (!completer.isCompleted) completer.complete();
          }
        },
        onDone: () {
          if (!completer.isCompleted) completer.complete();
        },
        onError: (err) {
          if (!completer.isCompleted) completer.complete();
        },
      );
      await completer.future.timeout(
        const Duration(seconds: 4),
        onTimeout: () {},
      );
      await sub.cancel();

      final List<String> pyStdoutLines = pyEvents
          .whereType<frb_scripts.ScriptRunEvent_Stdout>()
          .map((e) => e.line)
          .toList();
      debugPrint('[AGENTIC PYTHON STDOUT] ${pyStdoutLines.join(" | ")}');
      expect(pyStdoutLines, contains('AGENTIC_PYTHON_OUTPUT_START'));
      expect(pyStdoutLines, contains('Factorial 5 = 120'));
      expect(pyStdoutLines, contains('AGENTIC_PYTHON_OUTPUT_END'));
      final pyExitEvent =
          pyEvents.whereType<frb_scripts.ScriptRunEvent_Exited>().first;
      expect(pyExitEvent.code, equals(0));

      // Test Python exception handling (division by zero)
      final File pyErrFile = File('${scriptsDir.path}/agentic_div_zero.py');
      await pyErrFile.writeAsString('x = 10 / 0\n');
      final pyErrReq = frb_scripts.RunScriptRequest(
        rootId: defaultSandboxWorkspaceRoot.id,
        relPath: 'scripts/agentic_div_zero.py',
        runner: frb_scripts.ScriptRunner.embeddedPython,
        args: const <String>[],
      );

      final List<frb_scripts.ScriptRunEvent> pyErrEvents = [];
      final errCompleter = Completer<void>();
      final errSub = frb_scripts.runScript(req: pyErrReq).listen(
        (ev) {
          pyErrEvents.add(ev);
          if (ev is frb_scripts.ScriptRunEvent_Exited ||
              ev is frb_scripts.ScriptRunEvent_Denied) {
            if (!errCompleter.isCompleted) errCompleter.complete();
          }
        },
        onDone: () {
          if (!errCompleter.isCompleted) errCompleter.complete();
        },
        onError: (err) {
          if (!errCompleter.isCompleted) errCompleter.complete();
        },
      );
      await errCompleter.future.timeout(
        const Duration(seconds: 4),
        onTimeout: () {},
      );
      await errSub.cancel();
      final List<String> pyStderrLines = pyErrEvents
          .whereType<frb_scripts.ScriptRunEvent_Stderr>()
          .map((e) => e.line)
          .toList();
      debugPrint('[AGENTIC PYTHON STDERR] ${pyStderrLines.join(" | ")}');
      expect(
        pyStderrLines.any((l) => l.contains('ZeroDivisionError')),
        isTrue,
      );
      final pyErrExitEvent =
          pyErrEvents.whereType<frb_scripts.ScriptRunEvent_Exited>().first;
      expect(pyErrExitEvent.code, isNot(equals(0)));
    });

    test(
        'Agentic Inbuilt Shell: execute shell commands & verify stdout/exit code',
        () async {
      final Directory workspaceDir =
          Directory('${tempStoreDir.path}/flm_workspace');
      final Directory scriptsDir = Directory('${workspaceDir.path}/scripts');
      await scriptsDir.create(recursive: true);

      final File shellFile = File('${scriptsDir.path}/agentic_shell.sh');
      await shellFile.writeAsString(
        'echo "INBUILT_SHELL_ONLINE"\n'
        'pwd\n'
        'echo "SHELL_EXECUTION_COMPLETE"\n',
      );

      final shellReq = frb_scripts.RunScriptRequest(
        rootId: defaultSandboxWorkspaceRoot.id,
        relPath: 'scripts/agentic_shell.sh',
        runner: frb_scripts.ScriptRunner.systemShell,
        args: const <String>[],
      );

      final List<frb_scripts.ScriptRunEvent> shellEvents = [];
      final completer = Completer<void>();
      final sub = frb_scripts.runScript(req: shellReq).listen(
        (ev) {
          shellEvents.add(ev);
          if (ev is frb_scripts.ScriptRunEvent_Exited ||
              ev is frb_scripts.ScriptRunEvent_Denied) {
            if (!completer.isCompleted) completer.complete();
          }
        },
        onDone: () {
          if (!completer.isCompleted) completer.complete();
        },
        onError: (err) {
          if (!completer.isCompleted) completer.complete();
        },
      );
      await completer.future.timeout(
        const Duration(seconds: 4),
        onTimeout: () {},
      );
      await sub.cancel();

      final List<String> shellStdoutLines = shellEvents
          .whereType<frb_scripts.ScriptRunEvent_Stdout>()
          .map((e) => e.line)
          .toList();
      debugPrint('[AGENTIC SHELL STDOUT] ${shellStdoutLines.join(" | ")}');
      expect(shellStdoutLines, contains('INBUILT_SHELL_ONLINE'));
      expect(shellStdoutLines, contains('SHELL_EXECUTION_COMPLETE'));
      final shellExitEvent =
          shellEvents.whereType<frb_scripts.ScriptRunEvent_Exited>().first;
      expect(shellExitEvent.code, equals(0));
    });

    test('Agentic Scheduled Tasks & Ledger: schedule, verify ledger, run now',
        () async {
      final pyReq = frb_scripts.RunScriptRequest(
        rootId: defaultSandboxWorkspaceRoot.id,
        relPath: 'scripts/agentic_math.py',
        runner: frb_scripts.ScriptRunner.embeddedPython,
        args: const <String>[],
      );

      final scheduleReq = frb_scripts.ScheduleScriptRequest(
        script: pyReq,
        spec: frb_scripts.ScheduleSpec.delaySeconds(
          seconds: BigInt.from(1800),
        ),
        label: 'Agentic Math Factorial Worker',
      );

      final scheduledTask =
          await frb_scripts.scheduleScriptTask(req: scheduleReq);
      expect(scheduledTask.label, equals('Agentic Math Factorial Worker'));
      expect(scheduledTask.state, isA<frb_scripts.ScheduledTaskState_Armed>());

      final listedTasks = await frb_scripts.listScheduledTasks();
      expect(
        listedTasks.any((t) => t.label == 'Agentic Math Factorial Worker'),
        isTrue,
      );

      final runNowSummary = await frb_scripts.runScheduledTaskNow(
        taskId: scheduledTask.taskId,
      );
      expect(runNowSummary.outcome, isA<frb_scripts.ScriptRunOutcome_Exited>());
      expect(
        (runNowSummary.outcome as frb_scripts.ScriptRunOutcome_Exited).code,
        equals(0),
      );
    });
  });
}
