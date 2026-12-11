import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/swarm_activity_pill.dart';
import 'package:ferrislm_app/src/features/settings/presentation/memory_budget_card.dart';
import 'package:ferrislm_app/src/features/swarm/budget_grant_dialog.dart';
import 'package:ferrislm_app/src/features/swarm/child_focus_view.dart';
import 'package:ferrislm_app/src/features/swarm/run_tree_sheet.dart';
import 'package:ferrislm_app/src/features/swarm/swarm_models.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _ViewportSpec {
  const _ViewportSpec(this.name, this.size);
  final String name;
  final Size size;
}

const List<_ViewportSpec> _viewports = <_ViewportSpec>[
  _ViewportSpec('desktop', Size(1440, 900)),
  _ViewportSpec('tablet', Size(834, 1194)),
  _ViewportSpec('phone', Size(390, 844)),
];

bool _fontsLoaded = false;

Future<void> _loadAppFonts(WidgetTester tester) async {
  if (_fontsLoaded) {
    return;
  }
  await tester.runAsync(() async {
    final String home = Platform.environment['HOME'] ??
        Platform.environment['USERPROFILE'] ??
        '';
    final List<String> candidates = <String>[
      if (Platform.environment['FLUTTER_ROOT'] != null &&
          Platform.environment['FLUTTER_ROOT']!.isNotEmpty)
        '${Platform.environment['FLUTTER_ROOT']}/bin/cache/artifacts/material_fonts',
      '$home/.local/share/flutter/bin/cache/artifacts/material_fonts',
      '$home/toolchains/flutter/bin/cache/artifacts/material_fonts',
    ];
    String? fontDir;
    for (final String candidate in candidates) {
      if (Directory(candidate).existsSync()) {
        fontDir = candidate;
        break;
      }
    }
    if (fontDir == null) {
      return;
    }
    Future<ByteData> readFont(String weightFile) async {
      final Uint8List bytes = await File('$fontDir/$weightFile').readAsBytes();
      return ByteData.sublistView(bytes);
    }

    for (final String family in <String>[
      'Roboto',
      'RobotoMono',
      'JetBrainsMono',
      'JetBrains Mono',
      'monospace',
      'Consolas',
      'FlutterTest',
    ]) {
      final FontLoader loader = FontLoader(family);
      for (final String weightFile in <String>[
        'Roboto-Regular.ttf',
        'Roboto-Medium.ttf',
        'Roboto-Bold.ttf',
      ]) {
        if (File('$fontDir/$weightFile').existsSync()) {
          loader.addFont(readFont(weightFile));
        }
      }
      await loader.load();
    }

    final File iconsFile = File('$fontDir/MaterialIcons-Regular.otf');
    if (iconsFile.existsSync()) {
      final FontLoader icons = FontLoader('MaterialIcons');
      final Uint8List bytes = await iconsFile.readAsBytes();
      icons.addFont(Future<ByteData>.value(ByteData.sublistView(bytes)));
      await icons.load();
    }
    _fontsLoaded = true;
  });
}

ThemeData _testDarkTheme() {
  final ThemeData base = AppTheme.dark();
  return base.copyWith(
    textTheme: base.textTheme.apply(fontFamily: 'Roboto'),
    appBarTheme: base.appBarTheme.copyWith(
      titleTextStyle: base.appBarTheme.titleTextStyle?.copyWith(
        fontFamily: 'Roboto',
      ),
    ),
  );
}

Future<void> _captureScreenshot(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  final String? outDir = Platform.environment['FLM_SCREENSHOT_DIR'];
  if (outDir == null || outDir.isEmpty) {
    return;
  }
  await tester.runAsync(() async {
    final RenderRepaintBoundary boundary =
        repaintKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
    final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
    final byteData = await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData != null) {
      final file = File('$outDir/$filename');
      await file.writeAsBytes(byteData.buffer.asUint8List(), flush: true);
    }
    image.dispose();
  });
}

void main() {
  group('RunTreeSheet & Subagent Supervision Wiring', () {
    testWidgets(
      'Renders RunTreeSheet and opens ChildFocusView and BudgetGrantDialog from subagent action buttons',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        const RunNodeModel rootNode = RunNodeModel(
          runId: 'run_root_0',
          parentRunId: null,
          role: 'Orchestrator',
          state: RunStateKind.running,
          priority: RunPriorityKind.interactive,
          tokensUsed: 2048,
          tokenBudget: 16384,
          toolCallsUsed: 4,
          toolCallBudget: 32,
          wallClockMs: 12000,
          latestActivitySnippet: 'Orchestrating child research agents',
          children: <RunNodeModel>[
            RunNodeModel(
              runId: 'run_child_1',
              parentRunId: 'run_root_0',
              role: 'Codebase Researcher',
              state: RunStateKind.running,
              priority: RunPriorityKind.background,
              tokensUsed: 1024,
              tokenBudget: 8192,
              toolCallsUsed: 2,
              toolCallBudget: 16,
              wallClockMs: 6000,
              latestActivitySnippet: 'code_search("StorageAnalyzerWorkbench")',
            ),
          ],
        );

        await tester.pumpWidget(
          MaterialApp(
            home: RunTreeSheet(
              rootRun: rootNode,
              onCancel: (_) {},
              onSteer: (_) {},
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Codebase Researcher'), findsOneWidget);
        expect(find.byKey(const Key('swarm_focus_child_run_child_1')),
            findsOneWidget);
        expect(find.byKey(const Key('swarm_grant_budget_run_child_1')),
            findsOneWidget);
        expect(
          find.byKey(const Key('swarm_collapsible_transcript_card')),
          findsOneWidget,
        );

        // Open BudgetGrantDialog for run_child_1
        await tester
            .tap(find.byKey(const Key('swarm_grant_budget_run_child_1')));
        await tester.pumpAndSettle();
        expect(find.byType(BudgetGrantDialog), findsOneWidget);

        // Dismiss dialog
        await tester.tapAt(const Offset(10, 10));
        await tester.pumpAndSettle();

        // Open ChildFocusView for run_child_1
        await tester
            .tap(find.byKey(const Key('swarm_focus_child_run_child_1')));
        await tester.pumpAndSettle();
        expect(find.byType(ChildFocusView), findsOneWidget);
      },
    );

    testWidgets(
      'Renders BudgetExhaustedBanner when a child run is suspendedBudgetExhausted',
      (WidgetTester tester) async {
        const RunNodeModel exhaustedRoot = RunNodeModel(
          runId: 'run_root_exhausted',
          parentRunId: null,
          role: 'Orchestrator',
          state: RunStateKind.suspendedBudgetExhausted,
          priority: RunPriorityKind.interactive,
          tokensUsed: 16384,
          tokenBudget: 16384,
          toolCallsUsed: 32,
          toolCallBudget: 32,
          wallClockMs: 25000,
          latestActivitySnippet: 'Suspended awaiting budget grant',
        );

        await tester.pumpWidget(
          MaterialApp(
            home: RunTreeSheet(
              rootRun: exhaustedRoot,
              onCancel: (_) {},
              onSteer: (_) {},
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('swarm_budget_exhausted_banner')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'RunTreeSheet, ChildFocusView, SwarmActivityPill, and MemoryBudgetCard render with zero overflow across viewports',
      (WidgetTester tester) async {
        await _loadAppFonts(tester);
        const RunNodeModel rootNode = RunNodeModel(
          runId: 'run_root_0',
          parentRunId: null,
          role: 'Supervisor Orchestrator',
          state: RunStateKind.running,
          priority: RunPriorityKind.interactive,
          tokensUsed: 4096,
          tokenBudget: 16384,
          toolCallsUsed: 8,
          toolCallBudget: 32,
          wallClockMs: 8500,
          latestActivitySnippet: 'Verifying multi-viewport UI layouts',
          children: <RunNodeModel>[
            RunNodeModel(
              runId: 'run_child_1',
              parentRunId: 'run_root_0',
              role: 'Kernel Parity Verifier',
              state: RunStateKind.suspendedBudgetExhausted,
              priority: RunPriorityKind.background,
              tokensUsed: 8192,
              tokenBudget: 8192,
              toolCallsUsed: 16,
              toolCallBudget: 16,
              wallClockMs: 6200,
              latestActivitySnippet: 'Suspended awaiting +4k token grant',
            ),
          ],
        );

        for (final vp in _viewports) {
          tester.view.physicalSize = vp.size;
          tester.view.devicePixelRatio = 1.0;
          addTearDown(tester.view.resetPhysicalSize);
          addTearDown(tester.view.resetDevicePixelRatio);

          final repaintKey = GlobalKey();
          await tester.pumpWidget(
            ProviderScope(
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: _testDarkTheme(),
                home: RepaintBoundary(
                  key: repaintKey,
                  child: Scaffold(
                    appBar: AppBar(
                      title: Text(
                        vp.size.width < 480
                            ? 'Swarm Budget'
                            : 'Swarm & Hardware Budget',
                      ),
                      actions: const [
                        Padding(
                          padding: EdgeInsets.only(right: 8.0),
                          child: SwarmActivityPill(
                            summaryOverride: SwarmActivitySummary(
                              activeRuns: 2,
                              queuedRuns: 0,
                              aggregateTokPerSec: 48.2,
                              displayLabel: '2 active · 48.2 tok/s',
                            ),
                          ),
                        ),
                      ],
                    ),
                    body: Column(
                      children: [
                        Padding(
                          padding: const EdgeInsets.symmetric(horizontal: 12.0),
                          child: MemoryBudgetCard(
                            activeMode: 'balanced_auto',
                            totalRamBytes: 16 * 1024 * 1024 * 1024,
                            instantAvailableBytes: 8 * 1024 * 1024 * 1024,
                            reclaimableCeilingBytes: 12 * 1024 * 1024 * 1024,
                            maxTotalCapBytes: 10 * 1024 * 1024 * 1024,
                            onModeChanged: (_) {},
                            onMaxRamBytesChanged: (_) {},
                          ),
                        ),
                        Expanded(
                          child: RunTreeSheet(
                            rootRun: rootNode,
                            showHeader: false,
                            onPause: (_) {},
                            onCancel: (_) {},
                            onSteer: (_) {},
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();
          expect(tester.takeException(), isNull);
          await _captureScreenshot(
            tester,
            repaintKey,
            'run_tree_and_memory_budget_${vp.name}.png',
          );

          final childKey = GlobalKey();
          await tester.pumpWidget(
            MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: _testDarkTheme(),
              home: RepaintBoundary(
                key: childKey,
                child: Padding(
                  padding: const EdgeInsets.all(16.0),
                  child: ChildFocusView(
                    childRunId: 'run_child_1 (Kernel Parity Verifier)',
                    liveTranscript: const <String>[
                      '[02:52:08.296Z] INFO flm_engine: Encoded prompt tokens len=33',
                      '[02:52:08.935Z] INFO flm_engine: Prefill completed elapsed=638.731ms',
                      '[02:52:09.120Z] tool_call: code_search("PocketRetroHpCard") -> 2 matches',
                    ],
                    onSteer: (_) {},
                    onTakeOver: () {},
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();
          expect(tester.takeException(), isNull);
          await _captureScreenshot(
            tester,
            childKey,
            'child_focus_view_${vp.name}.png',
          );
        }
      },
    );
  });
}
