import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/benchmark/models/model_benchmark_report.dart';
import 'package:ferrislm_app/src/features/benchmark/presentation/model_benchmark_sheet.dart';
import 'package:ferrislm_app/src/features/benchmark/providers/model_benchmark_provider.dart';
import 'package:ferrislm_app/src/features/command_palette/command_palette_models.dart';
import 'package:ferrislm_app/src/features/command_palette/desktop_command_palette_dialog.dart';
import 'package:ferrislm_app/src/features/command_palette/goal_setup_sheet.dart';
import 'package:ferrislm_app/src/features/command_palette/skill_consent_dialog.dart';
import 'package:ferrislm_app/src/features/review/diff_view.dart';
import 'package:ferrislm_app/src/features/review/recent_changes_view.dart';
import 'package:ferrislm_app/src/features/review/review_comment_sheet.dart';
import 'package:ferrislm_app/src/features/review/review_models.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

bool _fontsLoaded = false;

Future<void> _loadSystemFonts() async {
  if (_fontsLoaded) {
    return;
  }
  final Directory cacheDir =
      File(Platform.resolvedExecutable).parent.parent.parent;
  final String sdkCache =
      Directory('${cacheDir.path}/material_fonts').existsSync()
          ? '${cacheDir.path}/material_fonts'
          : '${cacheDir.path}/artifacts/material_fonts';
  const String dejavuRegular =
      '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';
  const String dejavuBold =
      '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf';
  const String dejavuMono =
      '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf';
  const String dejavuMonoBold =
      '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf';

  final String regularFont = File(dejavuRegular).existsSync()
      ? dejavuRegular
      : '$sdkCache/Roboto-Regular.ttf';
  final String boldFont =
      File(dejavuBold).existsSync() ? dejavuBold : '$sdkCache/Roboto-Bold.ttf';
  final String monoFont = File(dejavuMono).existsSync()
      ? dejavuMono
      : '$sdkCache/Roboto-Regular.ttf';
  final String monoBoldFont =
      File(dejavuMonoBold).existsSync() ? dejavuMonoBold : boldFont;

  final Map<String, List<String>> fontFamilies = <String, List<String>>{
    'Roboto': <String>[regularFont, boldFont],
    'Inter': <String>[regularFont, boldFont],
    'sans-serif': <String>[regularFont, boldFont],
    'JetBrainsMono': <String>[monoFont, monoBoldFont],
    'JetBrains Mono': <String>[monoFont, monoBoldFont],
    'RobotoMono': <String>[monoFont, monoBoldFont],
    'monospace': <String>[monoFont, monoBoldFont],
    'MaterialIcons': <String>['$sdkCache/MaterialIcons-Regular.otf'],
  };

  for (final MapEntry<String, List<String>> entry in fontFamilies.entries) {
    final FontLoader loader = FontLoader(entry.key);
    bool loadedAny = false;
    for (final String path in entry.value) {
      final File file = File(path);
      if (file.existsSync()) {
        final Uint8List bytes = await file.readAsBytes();
        loader.addFont(Future<ByteData>.value(ByteData.sublistView(bytes)));
        loadedAny = true;
      }
    }
    if (loadedAny) {
      await loader.load();
    }
  }
  _fontsLoaded = true;
}

Future<void> _saveScreenshot(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  final String outDir = Platform.environment['FLM_SCREENSHOT_DIR'] ??
      '/tmp/ferrislm_visual_audit';
  await tester.runAsync(() async {
    final RenderRepaintBoundary? boundary =
        repaintKey.currentContext?.findRenderObject() as RenderRepaintBoundary?;
    if (boundary == null) {
      return;
    }
    final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData == null) {
      return;
    }
    final File outFile = File('$outDir/$filename');
    await outFile.parent.create(recursive: true);
    await outFile.writeAsBytes(byteData.buffer.asUint8List(), flush: true);
    image.dispose();
  });
}

const Map<String, Size> _auditViewports = <String, Size>{
  'desktop': Size(1280, 1250),
  'tablet': Size(800, 1300),
  'phone': Size(390, 1450),
  'ultra_narrow': Size(320, 1550),
};

class _SeededBenchmarkNotifier extends ModelBenchmarkNotifier {
  final ModelBenchmarkSessionState initial;
  _SeededBenchmarkNotifier(this.initial);

  @override
  ModelBenchmarkSessionState build() => initial;

  @override
  void setModelId(String modelId) {}
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  testWidgets(
    'Visual Audit 1: ModelBenchmarkSheet across 4 viewports',
    (WidgetTester tester) async {
      await tester.runAsync(_loadSystemFonts);

      const ModelBenchmarkReport sampleReport = ModelBenchmarkReport(
        modelId: 'qwen3.5-2b',
        presetName: 'Standard 64-Token Decode',
        promptTokens: 128,
        decodeTokens: 64,
        warmupTokens: 8,
        prefillTokPerS: 412.75,
        decodeTokPerS: 89.34,
        ttftMs: 14.28,
        itlP10Ms: 10.12,
        itlP50Ms: 11.19,
        itlP90Ms: 12.87,
        itlMpr: 1.15,
        gpuSaturationPct: 94.2,
        peakRssBytes: 671088640,
        peakVramBytes: 335544320,
        phaseBreakdown: <PhaseBreakdownEntry>[
          PhaseBreakdownEntry(
            phaseKey: 'moe',
            label: 'MoE Routing & Experts',
            durationUs: 3524.8,
            percentage: 38.5,
          ),
          PhaseBreakdownEntry(
            phaseKey: 'gpu_submit_and_wait',
            label: 'GPU Submit & Wait',
            durationUs: 3189.0,
            percentage: 34.0,
          ),
          PhaseBreakdownEntry(
            phaseKey: 'attention',
            label: 'GQA Attention',
            durationUs: 2518.2,
            percentage: 27.5,
          ),
        ],
        residencyReceipt: ResidencyAndMemoryReceipt(
          residencyClass: 'Class A (Zero-IO)',
          streamMode: 'FullDeviceResident',
          expertHitRatePct: 98.4,
          slotPoolAdmittedSlots: 128,
          slotPoolCapacitySlots: 128,
          peakRssBytes: 671088640,
          rssBudgetBytes: 8589934592,
          peakVramBytes: 335544320,
          vramBudgetBytes: 4294967296,
        ),
        generatedPreview:
            'Sparse MoE router dispatches top-2 experts per token with zero host-to-device page stalls...',
        markdownReceipt: '# Benchmark Receipt',
        jsonReceipt: '{"model_id":"qwen3.5-2b"}',
      );

      const ModelBenchmarkSessionState seededState = ModelBenchmarkSessionState(
        modelId: 'qwen3.5-2b',
        selectedPreset: ModelBenchmarkPresetKind.standard64TokenDecode,
        promptTokens: 128,
        decodeTokens: 64,
        isRunning: false,
        currentPhaseLabel: 'Completed (64/64 decode tokens)',
        completedDecodeTokens: 64,
        totalDecodeTokens: 64,
        liveTokenStreamPreview:
            'Sparse MoE router dispatches top-2 experts per token with zero host-to-device page stalls...',
        instantaneousTokPerSHistory: <double>[
          82.4,
          86.1,
          88.5,
          90.2,
          89.1,
          91.0,
          89.34,
        ],
        liveRssBytes: 671088640,
        rssBudgetBytes: 8589934592,
        liveVramBytes: 335544320,
        vramBudgetBytes: 4294967296,
        completedReport: sampleReport,
      );

      for (final MapEntry<String, Size> entry in _auditViewports.entries) {
        await tester.binding.setSurfaceSize(entry.value);
        tester.view.physicalSize = entry.value;
        tester.view.devicePixelRatio = 1.0;

        final GlobalKey repaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            key: UniqueKey(),
            overrides: <Override>[
              modelBenchmarkProvider.overrideWith(
                () => _SeededBenchmarkNotifier(seededState),
              ),
            ],
            child: RepaintBoundary(
              key: repaintKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const ModelBenchmarkSheet(
                  modelId: 'qwen3.5-2b',
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        await _saveScreenshot(
          tester,
          repaintKey,
          'benchmark_studio_${entry.key}.png',
        );
      }

      await tester.binding.setSurfaceSize(null);
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    },
  );

  testWidgets(
    'Visual Audit 2: Review & Diff Workbench across 4 viewports',
    (WidgetTester tester) async {
      await tester.runAsync(_loadSystemFonts);

      final List<FileChangeSet> sampleChanges = <FileChangeSet>[
        FileChangeSet(
          turnId: '7',
          authorRunText: 'rust_patch',
          timestamp: DateTime.utc(2026, 10, 7, 13, 45),
          isApproved: false,
          filePath: 'crates/flm-engine/src/moe_router.rs',
          comments: const <ReviewCommentModel>[
            ReviewCommentModel(
              id: 'c1',
              lineNumber: 42,
              text: 'Verify top-k normalization when all gate logits < 0.',
              isObsolete: false,
            ),
          ],
          hunks: const <DiffHunk>[
            DiffHunk(
              header: '@@ -40,4 +40,5 @@ fn dispatch_experts()',
              lines: <DiffLine>[
                ContextDiffLine(
                  oldLineNumber: 40,
                  newLineNumber: 40,
                  text: '    let gate_weights = softmax(&logits);',
                ),
                RemovedDiffLine(
                  oldLineNumber: 41,
                  text: '    let top_k = select_top_2(gate_weights);',
                ),
                AddedDiffLine(
                  newLineNumber: 41,
                  text: '    let top_k = select_renorm_top_2(gate_weights);',
                ),
                AddedDiffLine(
                  newLineNumber: 42,
                  text: '    metrics.record_hit_rate(top_k.hit_ratio);',
                ),
              ],
            ),
          ],
        ),
        FileChangeSet(
          turnId: '6',
          authorRunText: 'file_edit',
          timestamp: DateTime.utc(2026, 10, 7, 13, 30),
          isApproved: true,
          filePath: 'crates/flm-cli/src/commands/stats.rs',
          comments: const <ReviewCommentModel>[],
          hunks: const <DiffHunk>[
            DiffHunk(
              header: '@@ -12,2 +12,3 @@',
              lines: <DiffLine>[
                AddedDiffLine(
                  newLineNumber: 12,
                  text: '    println!("Expert hit rate: {:.1}%", hit_rate);',
                ),
              ],
            ),
          ],
        ),
      ];

      for (final MapEntry<String, Size> entry in _auditViewports.entries) {
        await tester.binding.setSurfaceSize(entry.value);
        tester.view.physicalSize = entry.value;
        tester.view.devicePixelRatio = 1.0;

        final GlobalKey repaintKey = GlobalKey();
        await tester.pumpWidget(
          RepaintBoundary(
            key: repaintKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    SizedBox(
                      height: 330.0,
                      child: RecentChangesView(
                        changes: sampleChanges,
                        onReviewDiff: (_) {},
                        onRevertTurn: (_) {},
                      ),
                    ),
                    const Divider(height: 1.0),
                    Expanded(
                      child: DiffView(
                        changeSet: sampleChanges.first,
                        onRevertHunk: (_) {},
                        onAddComment: (_, __) {},
                      ),
                    ),
                    ReviewSubmissionBar(
                      onSubmit: (_, __) async {},
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(
          find.text('Verify top-k normalization when all gate logits < 0.'),
          findsOneWidget,
        );
        await _saveScreenshot(
          tester,
          repaintKey,
          'review_and_diff_${entry.key}.png',
        );
      }

      await tester.binding.setSurfaceSize(null);
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    },
  );

  testWidgets(
    'Visual Audit 3: Command Palette, Goal Setup, and Skill Consent across 4 viewports',
    (WidgetTester tester) async {
      await tester.runAsync(_loadSystemFonts);

      const SkillCardModel sampleSkill = SkillCardModel(
        id: 'vulkan_profiler',
        name: 'Vulkan Dispatch Profiler',
        description: 'Captures per-shader GPU timestamps and VRAM residency.',
        allowedTools: <String>[
          'gpu_profiler_capture',
          'read_shader_spirv',
          'export_trace_json',
        ],
      );

      for (final MapEntry<String, Size> entry in _auditViewports.entries) {
        await tester.binding.setSurfaceSize(entry.value);
        tester.view.physicalSize = entry.value;
        tester.view.devicePixelRatio = 1.0;

        final GlobalKey repaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            key: UniqueKey(),
            child: RepaintBoundary(
              key: repaintKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: Scaffold(
                  body: SingleChildScrollView(
                    child: Column(
                      children: <Widget>[
                        const SizedBox(
                          height: 460.0,
                          child: DesktopCommandPaletteDialog(),
                        ),
                        GoalSetupSheet(
                          onSubmit: (_, __, ___) {},
                        ),
                        const SkillConsentDialog(
                          skill: sampleSkill,
                          bundledScripts: <String>[
                            'scripts/capture_vk_timestamps.py',
                            'scripts/summarize_residency.py',
                          ],
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        await _saveScreenshot(
          tester,
          repaintKey,
          'command_palette_and_dialogs_${entry.key}.png',
        );
      }

      await tester.binding.setSurfaceSize(null);
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    },
  );

  testWidgets(
    'ModelBenchmarkSheet renders errorBannerKey when errorMessage is present and enhanced enums expose semantic labels',
    (WidgetTester tester) async {
      expect(ReviewVerdict.approve.label, isNotEmpty);
      expect(ReviewVerdict.requestChanges.label, isNotEmpty);
      expect(ReviewVerdict.commentOnly.label, isNotEmpty);
      expect(ConsentState.consented.isGranted, isTrue);
      expect(ConsentState.requiresConsent.requiresPrompt, isTrue);
      expect(ConsentState.denied.label, equals('Denied'));

      const ModelBenchmarkSessionState errorState = ModelBenchmarkSessionState(
        modelId: 'edge0-8b',
        currentPhaseLabel: 'Backend Unavailable',
        errorMessage:
            'Model benchmark runner requires an active native or WebGPU inference backend.',
      );

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            modelBenchmarkProvider.overrideWith(
              () => _SeededBenchmarkNotifier(errorState),
            ),
          ],
          child: MaterialApp(
            theme: AppTheme.dark(),
            home: const ModelBenchmarkSheet(modelId: 'edge0-8b'),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('benchmark_error_banner')), findsOneWidget);
      expect(
        find.text(
          'Model benchmark runner requires an active native or WebGPU inference backend.',
        ),
        findsOneWidget,
      );
    },
  );
}
