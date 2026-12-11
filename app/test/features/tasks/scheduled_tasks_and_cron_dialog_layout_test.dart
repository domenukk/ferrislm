import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/tasks/presentation/schedule_script_dialog.dart';
import 'package:ferrislm_app/src/features/tasks/presentation/scheduled_tasks_screen.dart';
import 'package:ferrislm_app/src/features/tasks/providers/scheduled_tasks_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

bool _fontsLoaded = false;

Future<void> _loadSdkFonts() async {
  if (_fontsLoaded) return;
  final String sdkCache = (Directory(
              "${File(Platform.resolvedExecutable).parent.parent.parent.path}/material_fonts")
          .existsSync()
      ? "${File(Platform.resolvedExecutable).parent.parent.parent.path}/material_fonts"
      : "${File(Platform.resolvedExecutable).parent.parent.parent.path}/artifacts/material_fonts");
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

class _ViewportSpec {
  final String label;
  final Size size;

  const _ViewportSpec(this.label, this.size);
}

const List<_ViewportSpec> _viewports = <_ViewportSpec>[
  _ViewportSpec('desktop', Size(1440, 900)),
  _ViewportSpec('tablet', Size(834, 1194)),
  _ViewportSpec('phone', Size(390, 844)),
];

Future<void> _capturePng(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  final String? outDir = Platform.environment['FLM_SCREENSHOT_DIR'];
  if (outDir == null || outDir.isEmpty) return;
  final RenderRepaintBoundary? boundary =
      repaintKey.currentContext?.findRenderObject() as RenderRepaintBoundary?;
  if (boundary == null) return;
  await tester.runAsync(() async {
    final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData == null) return;
    final File file = File('$outDir/$filename');
    await file.parent.create(recursive: true);
    await file.writeAsBytes(byteData.buffer.asUint8List(), flush: true);
  });
}

class _FakeScheduledTasksNotifier extends ScheduledTasksNotifier {
  final List<ScheduledScriptTask> initialTasks;

  _FakeScheduledTasksNotifier(this.initialTasks);

  @override
  Future<List<ScheduledScriptTask>> build() async => initialTasks;
}

void main() {
  setUpAll(() async {
    await _loadSdkFonts();
  });

  final List<ScheduledScriptTask> sampleTasks = <ScheduledScriptTask>[
    ScheduledScriptTask(
      taskId: 'cron-nightly-bench',
      label: 'Nightly Qwen3.5-0.8B Speculative Decode Benchmark',
      script: const RunScriptRequest(
        rootId: 'sandbox',
        relPath: 'scripts/benchmark_moe.py',
        runner: ScriptRunner.embeddedPython,
        args: <String>['--model', 'qwen3.5-0.8b'],
      ),
      spec: const ScheduleSpec.cron(expr: '0 2 * * *'),
      fireAtUnixMs: BigInt.from(1790294400000),
      state: const ScheduledTaskState.armed(),
      createdAtMs: BigInt.from(1790208000000),
      firedCount: 14,
      lastRun: ScriptRunSummary(
        startedAtMs: BigInt.from(1790208000000),
        durationMs: BigInt.from(610),
        outcome: const ScriptRunOutcome.exited(code: 0),
        stdoutTail: 'Prefill 609.8ms | Decode 68.4 tok/s',
        stderrTail: '',
      ),
    ),
    ScheduledScriptTask(
      taskId: 'delay-cache-prune',
      label: 'Prune Stale KV Cache Snapshots',
      script: const RunScriptRequest(
        rootId: 'sandbox',
        relPath: 'scripts/data_cleaning.py',
        runner: ScriptRunner.embeddedPython,
        args: <String>['--max-age-days', '7'],
      ),
      spec: ScheduleSpec.delaySeconds(seconds: BigInt.from(900)),
      fireAtUnixMs: BigInt.from(1790211600000),
      state: ScheduledTaskState.fired(firedAtMs: BigInt.from(1790211600000)),
      createdAtMs: BigInt.from(1790210700000),
      firedCount: 1,
      lastRun: ScriptRunSummary(
        startedAtMs: BigInt.from(1790211600000),
        durationMs: BigInt.from(142),
        outcome: const ScriptRunOutcome.exited(code: 0),
        stdoutTail: 'Reclaimed 312 MB from 4 stale sessions',
        stderrTail: '',
      ),
    ),
  ];

  for (final _ViewportSpec vp in _viewports) {
    testWidgets(
      'ScheduledTasksScreen and ScheduleScriptDialog render cleanly on ${vp.label}',
      (WidgetTester tester) async {
        tester.view.physicalSize = vp.size;
        tester.view.devicePixelRatio = 1.0;
        await tester.binding.setSurfaceSize(vp.size);
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
          return tester.binding.setSurfaceSize(null);
        });

        final GlobalKey repaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
              scheduledTasksProvider.overrideWith(
                () => _FakeScheduledTasksNotifier(sampleTasks),
              ),
            ],
            child: RepaintBoundary(
              key: repaintKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const ScheduledTasksScreen(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(find.byType(ScheduledTasksScreen), findsOneWidget);
        expect(find.byType(ScheduledTaskTile), findsNWidgets(2));

        await _capturePng(
          tester,
          repaintKey,
          'scheduled_tasks_screen_${vp.label}.png',
        );

        await tester.tap(find.byKey(const Key('scheduled_tasks_add_button')));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        // Also open ScheduleScriptDialog directly to audit responsive cron layout.
        ScheduleScriptDialog.show(
          tester.element(find.byType(ScheduledTasksScreen)),
          const RunScriptRequest(
            rootId: 'sandbox',
            relPath: 'scripts/verify_pipeline.py',
            runner: ScriptRunner.embeddedPython,
            args: <String>[],
          ),
          allowEditingScriptPath: true,
          availableScriptPaths: const <String>['scripts/verify_pipeline.py'],
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.byType(ScheduleScriptDialog), findsOneWidget);

        await tester.tap(
          find.descendant(
            of: find.byType(ScheduleScriptDialog),
            matching: find.byIcon(Icons.repeat_rounded),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        await _capturePng(
          tester,
          repaintKey,
          'schedule_script_cron_dialog_${vp.label}.png',
        );
      },
    );
  }
}
