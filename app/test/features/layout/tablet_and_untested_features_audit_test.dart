import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/command_palette/desktop_command_palette_dialog.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_arcade_games_view.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/layout/providers/desktop_layout_provider.dart';
import 'package:ferrislm_app/src/features/nerd_stats/presentation/turn_nerd_stats_modal.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart'
    hide McpRpcDirection, McpRpcLogEntry, TerminalBlockStatus;

String get _artifactDir =>
    Platform.environment['FLM_SCREENSHOT_DIR'] ?? Directory.systemTemp.path;
String get _fontRoot => (Directory(
            "${File(Platform.resolvedExecutable).parent.parent.parent.path}/material_fonts")
        .existsSync()
    ? "${File(Platform.resolvedExecutable).parent.parent.parent.path}/material_fonts"
    : "${File(Platform.resolvedExecutable).parent.parent.parent.path}/artifacts/material_fonts");
String get _monoFontPath => File('C:/Windows/Fonts/consola.ttf').existsSync()
    ? 'C:/Windows/Fonts/consola.ttf'
    : '$_fontRoot/Roboto-Regular.ttf';

Future<void> _loadRealTestFonts() async {
  Future<ByteData?> readBytes(String path) async {
    final file = File(path);
    if (!file.existsSync()) return null;
    final Uint8List bytes = await file.readAsBytes();
    return ByteData.view(bytes.buffer);
  }

  final ByteData? regular = await readBytes('$_fontRoot/Roboto-Regular.ttf');
  final ByteData? medium = await readBytes('$_fontRoot/Roboto-Medium.ttf');
  final ByteData? bold = await readBytes('$_fontRoot/Roboto-Bold.ttf');
  final ByteData? italic = await readBytes('$_fontRoot/Roboto-Italic.ttf');
  final ByteData? icons =
      await readBytes('$_fontRoot/MaterialIcons-Regular.otf');
  final ByteData? mono = await readBytes(_monoFontPath);

  for (final String family in <String>[
    'FlutterTest',
    'Roboto',
    'sans-serif',
    '.SF UI Text',
    '.SF Pro Text',
  ]) {
    if (regular != null) {
      final loader = FontLoader(family)
        ..addFont(Future<ByteData>.value(regular));
      if (medium != null) loader.addFont(Future<ByteData>.value(medium));
      if (bold != null) loader.addFont(Future<ByteData>.value(bold));
      if (italic != null) loader.addFont(Future<ByteData>.value(italic));
      await loader.load();
    }
  }
  if (mono != null) {
    final monoLoader = FontLoader('monospace')
      ..addFont(Future<ByteData>.value(mono));
    await monoLoader.load();
  }
  if (icons != null) {
    final iconLoader = FontLoader('MaterialIcons')
      ..addFont(Future<ByteData>.value(icons));
    await iconLoader.load();
  }
}

Future<Uint8List?> _captureScreenshot(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String filePath,
) async {
  Uint8List? pngBytes;
  await tester.runAsync(() async {
    final RenderRepaintBoundary boundary = boundaryKey.currentContext!
        .findRenderObject()! as RenderRepaintBoundary;
    final ui.Image image = await boundary.toImage(pixelRatio: 2.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData != null) {
      pngBytes = byteData.buffer.asUint8List();
      final File outFile = File(filePath);
      await outFile.parent.create(recursive: true);
      await outFile.writeAsBytes(pngBytes!, flush: true);
    }
    image.dispose();
  });
  return pngBytes;
}

List<Override> _buildAuditOverrides() {
  final now = DateTime.utc(2026, 9, 23, 11, 30);
  final nowSecs = BigInt.from(now.millisecondsSinceEpoch ~/ 1000);
  final initialConvSummaries = <ConversationSummary>[
    ConversationSummary(
      id: const ConversationId(field0: 'conv_release_audit'),
      title: 'Eval Pipeline & OS Scheduler Audit',
      createdAt: nowSecs - BigInt.from(300),
      updatedAt: nowSecs,
      messageCount: BigInt.from(6),
      activeBranch: const BranchId(field0: 'main'),
      preset: const PresetId(field0: 'default'),
    ),
  ];
  final seededRuns = <RunSnapshot>[
    RunSnapshot(
      id: const RunId(field0: 'run_primary_01'),
      spec: const RunSpec(
        conversation: ConversationId(field0: 'conv_release_audit'),
        branch: BranchId(field0: 'main'),
        model: ModelRef(backend: 'local_vulkan', model: 'edge0-35b'),
        priority: RunPriority.interactive,
        mode: SessionExecutionMode.standard,
      ),
      status: const RunStatus.running(),
      createdAt: BigInt.from(1730000000),
      updatedAt: BigInt.from(1730000012),
      promptTokens: 1840,
      completionTokens: 620,
      tokPerSec: 42.8,
    ),
  ];
  final mockBackend = MockBackendService.instant(
    activeExecutionPath: ExecutionPath.gpuVulkan,
    initialConversations: initialConvSummaries,
  )..seedRuns(seededRuns);

  final userMsg = ChatMessage(
    id: 'msg_1',
    role: MessageRole.user,
    content:
        'Run `eval_pipeline.py` in the workspace, inspect MoE telemetry, and review terminal logs.',
    createdAt: now.subtract(const Duration(minutes: 2)),
  );

  final assistantMsg = ChatMessage(
    id: 'msg_2',
    role: MessageRole.assistant,
    content:
        'Executed `eval_pipeline.py`. Vulkan compute dispatched 8 experts at **42.8 t/s**.\n'
        'Pass rate: 94.2% across MMLU-Pro + HumanEval.',
    createdAt: now.subtract(const Duration(minutes: 1)),
    stats: const MessageStats(
      tokensPerSecond: 42.8,
      totalDuration: Duration(seconds: 4, milliseconds: 280),
      ttftMs: 145.2,
      promptTokens: 1840,
      completionTokens: 620,
      totalTokens: 2460,
      modelId: 'edge0-35b-it-q4_k_m',
      weightsFormat: 'Q4_K_M (Vulkan vk-compute)',
      peakRssBytes: 1240 * 1024 * 1024,
      peakVramBytes: 3840 * 1024 * 1024,
      expertsLoadedFromDiskCount: 8,
      bytesStreamedFromDisk: 420 * 1024 * 1024,
      expertActivationHeatmap: <List<int>>[
        <int>[14, 2, 85, 0, 12, 45, 9, 3],
        <int>[22, 18, 0, 74, 5, 31, 88, 11],
        <int>[5, 92, 14, 3, 49, 12, 0, 67],
        <int>[33, 11, 44, 20, 81, 7, 19, 52],
      ],
      layerTimings: <LayerTimingBreakdownModel>[
        LayerTimingBreakdownModel(
          layerIdx: 0,
          attentionUs: 1200,
          moeRoutingUs: 320,
          moeDispatchUs: 4500,
          repairIoUs: 850,
        ),
        LayerTimingBreakdownModel(
          layerIdx: 1,
          attentionUs: 1150,
          moeRoutingUs: 290,
          moeDispatchUs: 4200,
          repairIoUs: 0,
        ),
        LayerTimingBreakdownModel(
          layerIdx: 2,
          attentionUs: 1280,
          moeRoutingUs: 310,
          moeDispatchUs: 4600,
          repairIoUs: 1200,
        ),
        LayerTimingBreakdownModel(
          layerIdx: 3,
          attentionUs: 1190,
          moeRoutingUs: 300,
          moeDispatchUs: 4350,
          repairIoUs: 0,
        ),
      ],
    ),
  );

  return <Override>[
    backendServiceProvider.overrideWithValue(mockBackend),
    chatProvider.overrideWith((ref) {
      final notifier = ChatNotifier(mockBackend);
      notifier.state = ChatState(
        messages: <ChatMessage>[userMsg, assistantMsg],
        isStreaming: false,
        conversationId: 'conv_release_audit',
        totalTokens: 2460,
      );
      return notifier;
    }),
  ];
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUpAll(() async {
    HttpOverrides.global = null;
    await _loadRealTestFonts();
  });

  group('Tablet & Untested Features Multi-Round Audit', () {
    testWidgets(
      'Tablet Mode: Command Palette & Turn Nerd Stats Telemetry Modal',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(2048, 1536); // 1024x768 @ 2.0x
        tester.view.devicePixelRatio = 2.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final boundaryKey = GlobalKey();

        await tester.pumpWidget(
          ProviderScope(
            overrides: _buildAuditOverrides(),
            child: RepaintBoundary(
              key: boundaryKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const AdaptiveScaffold(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Open DesktopCommandPaletteDialog
        final BuildContext context =
            tester.element(find.byType(AdaptiveScaffold));
        DesktopCommandPaletteDialog.show(context);
        await tester.pumpAndSettle();

        expect(
          find.byType(DesktopCommandPaletteDialog),
          findsOneWidget,
        );

        // Enter search filter
        await tester.enterText(find.byType(TextField).last, 'model');
        await tester.pumpAndSettle();

        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/tablet_01_command_palette.png',
        );

        // Close Command Palette
        await tester.tapAt(const Offset(20, 20));
        await tester.pumpAndSettle();

        // 2. Open TurnNerdStatsModal
        const stats = MessageStats(
          tokensPerSecond: 42.8,
          totalDuration: Duration(seconds: 4, milliseconds: 280),
          ttftMs: 145.2,
          promptTokens: 1840,
          completionTokens: 620,
          totalTokens: 2460,
          modelId: 'edge0-35b-it-q4_k_m',
          weightsFormat: 'Q4_K_M (Vulkan vk-compute)',
          peakRssBytes: 1240 * 1024 * 1024,
          peakVramBytes: 3840 * 1024 * 1024,
          expertsLoadedFromDiskCount: 8,
          bytesStreamedFromDisk: 420 * 1024 * 1024,
          expertActivationHeatmap: <List<int>>[
            <int>[14, 2, 85, 0, 12, 45, 9, 3],
            <int>[22, 18, 0, 74, 5, 31, 88, 11],
            <int>[5, 92, 14, 3, 49, 12, 0, 67],
            <int>[33, 11, 44, 20, 81, 7, 19, 52],
          ],
          layerTimings: <LayerTimingBreakdownModel>[
            LayerTimingBreakdownModel(
              layerIdx: 0,
              attentionUs: 1200,
              moeRoutingUs: 320,
              moeDispatchUs: 4500,
              repairIoUs: 850,
            ),
            LayerTimingBreakdownModel(
              layerIdx: 1,
              attentionUs: 1150,
              moeRoutingUs: 290,
              moeDispatchUs: 4200,
              repairIoUs: 0,
            ),
          ],
        );

        TurnNerdStatsModal.show(context, stats);
        await tester.pumpAndSettle();

        expect(find.byType(TurnNerdStatsModal), findsOneWidget);
        expect(find.text('42.8 tok/s'), findsWidgets);
        expect(find.textContaining('145.2 ms'), findsOneWidget);

        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/tablet_02_turn_nerd_stats.png',
        );
      },
    );

    testWidgets(
      'Tablet Portrait: Ferris Arcade Sanctuary & Mini-Games View',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1640, 2360); // 820x1180 @ 2.0x
        tester.view.devicePixelRatio = 2.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final boundaryKey = GlobalKey();

        await tester.pumpWidget(
          ProviderScope(
            child: RepaintBoundary(
              key: boundaryKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const Scaffold(
                  body: SafeArea(
                    child: FerrisSanctuaryCareView(),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/tablet_03_ferris_arcade.png',
        );
      },
    );

    testWidgets(
      'Tablet Landscape: Interactive User Terminal Pane with Structured Command Blocks',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(2048, 1536); // 1024x768 @ 2.0x
        tester.view.devicePixelRatio = 2.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final boundaryKey = GlobalKey();

        const terminalBlocks = <TerminalCommandBlock>[
          TerminalCommandBlock(
            id: 1,
            engine: TerminalEngineKind.sandboxedShell,
            origin: TerminalExecutionOrigin.agentShell,
            command: 'python3 eval_pipeline.py --suite=mmlu_pro',
            stdout:
                '[eval_pipeline] Starting MMLU-Pro + HumanEval pass@1 suite...\n'
                '[eval_pipeline] Loading checkpoint: edge0-35b-it-q4_k_m\n'
                '[eval_pipeline] Vulkan pipeline compiled in 42ms\n'
                '[eval_pipeline] Pass rate: 94.2% (155/164 tasks)\n'
                '[eval_pipeline] Average decode throughput: 42.8 t/s\n',
            stderr: '',
            status: TerminalBlockStatus.succeeded,
            exitCode: 0,
            durationMs: 380,
            cwd: '/workspace/ferrislm_sandbox',
          ),
          TerminalCommandBlock(
            id: 2,
            engine: TerminalEngineKind.sandboxedShell,
            origin: TerminalExecutionOrigin.userInteractive,
            command: 'cargo test --package flm-agent --test vfs_sandboxed',
            stdout: 'running 4 tests\n'
                'test tools::fs::tests::test_optimistic_sha256 ... ok\n'
                'test tools::fs::tests::test_provenance_ledger ... ok\n'
                'test tools::fs::tests::test_apply_patch_fuzzy ... ok\n'
                'test tools::python::tests::test_monty_vfs_sandbox ... ok\n'
                'test result: ok. 4 passed; 0 failed; 0 ignored\n',
            stderr: '',
            status: TerminalBlockStatus.succeeded,
            exitCode: 0,
            durationMs: 1420,
            cwd: '/workspace/ferrislm_sandbox',
          ),
        ];

        await tester.pumpWidget(
          ProviderScope(
            child: RepaintBoundary(
              key: boundaryKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const Scaffold(
                  body: SafeArea(
                    child: UserTerminalPane(
                      sessionId: 'term_session_01',
                      cwd: '/workspace/ferrislm_sandbox',
                      blocks: terminalBlocks,
                      sessionTabs: <String>['shell-1', 'python-repl'],
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(UserTerminalPane), findsOneWidget);
        expect(find.textContaining('python3 eval_pipeline.py --suite=mmlu_pro'),
            findsWidgets);
        expect(find.text('Agent · shell'), findsOneWidget);
        expect(find.text('You'), findsOneWidget);

        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/tablet_04_terminal_pane.png',
        );
      },
    );

    testWidgets(
      'Ultrawide Desktop Mode (2560x1080): Workbench Swarm & MCP Traffic',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(5120, 2160); // 2560x1080 @ 2.0x
        tester.view.devicePixelRatio = 2.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final boundaryKey = GlobalKey();

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              ..._buildAuditOverrides(),
              desktopLayoutProvider.overrideWith((ref) {
                final notifier = DesktopLayoutNotifier();
                notifier.selectTab(DesktopWorkbenchTab.swarm);
                return notifier;
              }),
            ],
            child: RepaintBoundary(
              key: boundaryKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const AdaptiveScaffold(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/ultrawide_01_workbench_swarm_and_mcp.png',
        );
      },
    );
  });
}
