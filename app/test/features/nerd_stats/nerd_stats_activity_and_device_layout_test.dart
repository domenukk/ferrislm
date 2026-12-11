import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/activity/background_activity_panel.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/device/native_action_preview_card.dart';
import 'package:ferrislm_app/src/features/nerd_stats/presentation/turn_nerd_stats_modal.dart';
import 'package:ferrislm_app/src/features/nerd_stats/state/nerd_stats_providers.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/nerd_stats_panel.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

bool _fontsLoaded = false;

Future<void> _loadSdkFonts() async {
  if (_fontsLoaded) return;
  final Directory cacheDir =
      File(Platform.resolvedExecutable).parent.parent.parent;
  final String sdkCache =
      (Directory("${cacheDir.path}/material_fonts").existsSync()
          ? "${cacheDir.path}/material_fonts"
          : "${cacheDir.path}/artifacts/material_fonts");
  final Map<String, List<String>> families = <String, List<String>>{
    'Roboto': <String>[
      '$sdkCache/Roboto-Regular.ttf',
      '$sdkCache/Roboto-Medium.ttf',
      '$sdkCache/Roboto-Bold.ttf',
    ],
    'monospace': <String>[
      '$sdkCache/Roboto-Regular.ttf',
      '$sdkCache/Roboto-Medium.ttf',
      '$sdkCache/Roboto-Bold.ttf',
    ],
    'RobotoMono': <String>[
      '$sdkCache/Roboto-Regular.ttf',
      '$sdkCache/Roboto-Medium.ttf',
      '$sdkCache/Roboto-Bold.ttf',
    ],
    'MaterialIcons': <String>[
      '$sdkCache/MaterialIcons-Regular.otf',
    ],
  };

  for (final MapEntry<String, List<String>> entry in families.entries) {
    final FontLoader loader = FontLoader(entry.key);
    bool anyAdded = false;
    for (final String path in entry.value) {
      final File file = File(path);
      if (file.existsSync()) {
        final Uint8List bytes = await file.readAsBytes();
        loader.addFont(Future<ByteData>.value(ByteData.sublistView(bytes)));
        anyAdded = true;
      }
    }
    if (anyAdded) {
      await loader.load();
    }
  }
  _fontsLoaded = true;
}

const Map<String, Size> _viewports = <String, Size>{
  'desktop': Size(1440, 900),
  'tablet': Size(834, 1194),
  'phone': Size(390, 844),
};

Future<void> _captureScreenshot(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  final String? dirPath = Platform.environment['FLM_SCREENSHOT_DIR'];
  if (dirPath == null || dirPath.isEmpty) {
    return;
  }
  final RenderRepaintBoundary? boundary =
      repaintKey.currentContext?.findRenderObject() as RenderRepaintBoundary?;
  if (boundary == null) {
    return;
  }
  await tester.runAsync(() async {
    final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData == null) {
      return;
    }
    final File file = File('$dirPath/$filename');
    await file.parent.create(recursive: true);
    await file.writeAsBytes(byteData.buffer.asUint8List());
  });
}

void main() {
  testWidgets(
    'NerdStatsPanel and TurnNerdStatsModal render cleanly across desktop, tablet, and phone',
    (WidgetTester tester) async {
      await tester.runAsync(_loadSdkFonts);

      const MessageStats sampleStats = MessageStats(
        tokensPerSecond: 44.0,
        totalDuration: Duration(milliseconds: 727),
        ttftMs: 184.2,
        promptTokens: 40,
        completionTokens: 32,
        totalTokens: 72,
        modelId: 'qwen3.5-0.8b',
        weightsFormat: 'F16 / WGPU Dx12',
        peakRssBytes: 385875968,
        peakVramBytes: 94371840,
        expertsLoadedFromDiskCount: 4,
        bytesStreamedFromDisk: 16777216,
        expertActivationHeatmap: <List<int>>[
          <int>[4, 0, 2, 1, 0, 3, 0, 2],
          <int>[1, 3, 0, 4, 2, 0, 1, 0],
          <int>[0, 2, 4, 0, 1, 3, 2, 0],
          <int>[3, 1, 0, 2, 4, 0, 0, 2],
        ],
        layerTimings: <LayerTimingBreakdownModel>[
          LayerTimingBreakdownModel(
            layerIdx: 0,
            attentionUs: 420,
            moeRoutingUs: 85,
            moeDispatchUs: 310,
            repairIoUs: 40,
          ),
          LayerTimingBreakdownModel(
            layerIdx: 1,
            attentionUs: 395,
            moeRoutingUs: 78,
            moeDispatchUs: 290,
            repairIoUs: 0,
          ),
          LayerTimingBreakdownModel(
            layerIdx: 2,
            attentionUs: 410,
            moeRoutingUs: 82,
            moeDispatchUs: 305,
            repairIoUs: 120,
          ),
        ],
      );

      for (final MapEntry<String, Size> entry in _viewports.entries) {
        final String label = entry.key;
        final Size size = entry.value;
        await tester.binding.setSurfaceSize(size);
        tester.view.physicalSize = size;
        tester.view.devicePixelRatio = 1.0;

        final GlobalKey panelRepaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              nerdStatsEnabledProvider.overrideWith((Ref ref) => true),
            ],
            child: RepaintBoundary(
              key: panelRepaintKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: Scaffold(
                  appBar: AppBar(title: const Text('Developer Nerd Stats')),
                  body: const NerdStatsPanel(),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.byType(NerdStatsPanel), findsOneWidget);

        await _captureScreenshot(
          tester,
          panelRepaintKey,
          'nerd_stats_panel_$label.png',
        );

        final GlobalKey modalRepaintKey = GlobalKey();
        await tester.pumpWidget(
          RepaintBoundary(
            key: modalRepaintKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: const TurnNerdStatsModal(stats: sampleStats),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.byType(TurnNerdStatsModal), findsOneWidget);
        for (final Element rowElement in find.byType(ClipRRect).evaluate()) {
          final RenderBox? box = rowElement.renderObject as RenderBox?;
          if (box != null && box.size.height == 8.0) {
            expect(box.size.width, greaterThan(0.0));
          }
        }
        final Iterable<RenderBox> barBoxes = find
            .descendant(
              of: find.byType(TurnNerdStatsModal),
              matching: find.byType(ColoredBox),
            )
            .evaluate()
            .map((Element e) => e.renderObject)
            .whereType<RenderBox>();
        expect(
          barBoxes.where((RenderBox b) => b.size.height == 8.0).length,
          greaterThanOrEqualTo(9),
        );

        await _captureScreenshot(
          tester,
          modalRepaintKey,
          'turn_nerd_stats_modal_$label.png',
        );
      }

      await tester.binding.setSurfaceSize(null);
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    },
  );

  testWidgets(
    'BackgroundActivityPanel and NativeActionPreviewCard render without overflow across desktop, tablet, and phone',
    (WidgetTester tester) async {
      await tester.runAsync(_loadSdkFonts);

      const ActivitySnapshotModel snapshot = ActivitySnapshotModel(
        tasks: <ActivityTaskItem>[
          ActivityTaskItem(
            taskId: 'task_9f4a2c81',
            toolName: 'flm_cli_prefill_probe',
            stateLabel: 'running',
            headline: 'Running qwen3.5-0.8b prefill probe (726.99ms elapsed)',
            cwd: '/workspace',
            activeNestedTool: 'gpu_compute::wgpu',
          ),
        ],
        subagents: <ActivitySubagentItem>[
          ActivitySubagentItem(
            subagentRunId: 'sub_77b1e0',
            role: 'Layout & Telemetry Auditor',
            modelId: 'qwen3.5-0.8b',
            stepsCompleted: 4,
            maxSteps: 12,
            isActive: true,
            tokensGenerated: 288,
          ),
        ],
        timers: <ActivityTimerItem>[
          ActivityTimerItem(
            timerId: 'tmr_nightly_regression_benchmark_suite_01',
            prompt:
                'Run Qwen3.5-0.8B-MLX-4bit & Qwen2.5-0.5B-Instruct regression suite',
            fireAtUnixMs: 1790301600000,
            isArmed: true,
            enabled: true,
          ),
        ],
        goals: <ActivityGoalItem>[
          ActivityGoalItem(
            goalId: 'goal_45',
            statement:
                'Audit every screen across phone, tablet, and desktop viewports with live small-model inference',
            iteration: 45,
            maxIterations: 60,
            lastVerdict: 'DiffView & BackgroundActivityPanel verified',
          ),
        ],
        parked: ActivityParkedTurnItem(
          runId: 'run_88c4a',
          pendingHandles: <String>['task_9f4a2c81', 'sub_77b1e0'],
          wakePolicy: 'WaitAll',
          nextCheckInAtMs: 1790301605000,
        ),
      );

      for (final MapEntry<String, Size> entry in _viewports.entries) {
        final String label = entry.key;
        final Size size = entry.value;
        await tester.binding.setSurfaceSize(size);
        tester.view.physicalSize = size;
        tester.view.devicePixelRatio = 1.0;

        final GlobalKey activityRepaintKey = GlobalKey();
        await tester.pumpWidget(
          RepaintBoundary(
            key: activityRepaintKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: Scaffold(
                body: BackgroundActivityPanel(
                  initialSnapshot: snapshot,
                  expandFullWidth: true,
                  onCancelHandle: (String id) {},
                  onCancelAllTasks: () {},
                  onCancelAllSubagents: () {},
                  onUnregisterAllTimers: () {},
                  onToggleTimerEnabled: (String id, bool enabled) {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.byType(BackgroundActivityPanel), findsOneWidget);

        await _captureScreenshot(
          tester,
          activityRepaintKey,
          'background_activity_panel_$label.png',
        );

        final GlobalKey deviceRepaintKey = GlobalKey();
        await tester.pumpWidget(
          RepaintBoundary(
            key: deviceRepaintKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: Scaffold(
                appBar: AppBar(title: const Text('Native Device Actions')),
                body: ListView(
                  padding: const EdgeInsets.all(16),
                  children: <Widget>[
                    NativeActionPreviewCard(
                      initialPayload: const NativeActionDraftPayload(
                        actionType: NativeActionType.calendarCreate,
                        title: 'FerrisLM GPU Kernel & KV-Cache Telemetry Sync',
                        location: 'Workspace Room 3B / Hybrid',
                        startTimeIso: '2026-09-25T10:00:00Z',
                        endTimeIso: '2026-09-25T10:45:00Z',
                        attendees:
                            'runtime-team@example.org, gpu-ci@example.org',
                      ),
                      onConfirm: (NativeActionDraftPayload payload) {},
                      onCancel: () {},
                    ),
                    NativeActionPreviewCard(
                      initialPayload: const NativeActionDraftPayload(
                        actionType: NativeActionType.appIntent,
                        intentUri: 'mailto:runtime-team@example.org',
                        recipient: 'runtime-team@example.org',
                        subject: 'Iteration 45 Telemetry Report (Qwen3.5-0.8B)',
                        body:
                            'Prefill completed in 726.99ms (kv_budget_bytes=94371840). All phone/tablet/desktop screenshots verified.',
                      ),
                      onConfirm: (NativeActionDraftPayload payload) {},
                      onCancel: () {},
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.byType(NativeActionPreviewCard), findsNWidgets(2));

        await _captureScreenshot(
          tester,
          deviceRepaintKey,
          'native_action_preview_card_$label.png',
        );
      }

      await tester.binding.setSurfaceSize(null);
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    },
  );
}
