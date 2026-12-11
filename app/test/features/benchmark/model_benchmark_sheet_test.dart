import 'dart:async';

import 'package:ferrislm_app/src/core/constants/benchmark_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/features/benchmark/models/model_benchmark_report.dart';
import 'package:ferrislm_app/src/features/benchmark/presentation/model_benchmark_sheet.dart';
import 'package:ferrislm_app/src/features/benchmark/providers/model_benchmark_provider.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/nerd_stats_panel.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _TestBenchmarkBackendService extends Fake
    implements BackendService, BenchmarkCapableBackendService {
  final StreamController<ModelBenchmarkEvent> controller =
      StreamController<ModelBenchmarkEvent>.broadcast();
  ModelBenchmarkConfig? lastConfig;
  int cancelCallCount = 0;

  @override
  Future<BackendCaps> getCapabilities() async => const BackendCaps(
        supportsReasoning: true,
        supportsTools: true,
        maxContextLength: 32768,
        executionPath: ExecutionPath.gpuVulkan,
      );

  @override
  Future<List<ModelCatalogueEntry>> listModels() async => <ModelCatalogueEntry>[
        ModelCatalogueEntry(
          id: 'edge0-8b',
          hubRepo: 'edge0/edge0-8b',
          installState: ModelInstallState.ready,
          diskUsageBytes: BigInt.from(4294967296),
          appRamOverheadBytes: BigInt.zero,
          supportsVision: false,
          supportsAudio: false,
          supportsThinking: true,
          supportsTools: true,
        ),
      ];

  @override
  Stream<ModelBenchmarkEvent> runModelBenchmark(ModelBenchmarkConfig config) {
    lastConfig = config;
    return controller.stream;
  }

  @override
  Future<bool> cancelModelBenchmark() async {
    cancelCallCount += 1;
    return true;
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  testWidgets(
    'L115.B.2: ModelBenchmarkSheet supports preset selection, live DecodeToken progress, completed scorecard rendering, cancellation, and Markdown clipboard export',
    (WidgetTester tester) async {
      String? copiedClipboardText;
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(SystemChannels.platform, (
        MethodCall methodCall,
      ) async {
        if (methodCall.method == 'Clipboard.setData') {
          final Map<dynamic, dynamic> args =
              methodCall.arguments as Map<dynamic, dynamic>;
          copiedClipboardText = args['text'] as String?;
        }
        return null;
      });

      final _TestBenchmarkBackendService fakeBackend =
          _TestBenchmarkBackendService();

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(fakeBackend),
          ],
          child: const MaterialApp(
            home: ModelBenchmarkSheet(modelId: 'edge0-8b'),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // 1. Verify default preset (Quick 16-Token Probe) and switch to Standard 64-Token Decode
      expect(find.text('Quick 16-Token Probe'), findsOneWidget);
      expect(find.text('Standard 64-Token Decode'), findsOneWidget);
      expect(find.text('Long-Context Prefill Stress'), findsOneWidget);
      expect(find.text('Prompt Tokens: 32'), findsOneWidget);
      expect(find.text('Decode Tokens: 16'), findsOneWidget);

      await tester.tap(
        find.byKey(
          const Key('benchmark_preset_standard64TokenDecode'),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('Prompt Tokens: 128'), findsOneWidget);
      expect(find.text('Decode Tokens: 64'), findsOneWidget);

      // 2. Start benchmark run and stream live Warmup -> Prefill -> DecodeToken events
      await tester.tap(find.byKey(const Key('benchmark_run_button')));
      await tester.pump();

      expect(fakeBackend.lastConfig, isNotNull);
      expect(fakeBackend.lastConfig!.modelId, equals('edge0-8b'));
      expect(
        fakeBackend.lastConfig!.presetName,
        equals('Standard 64-Token Decode'),
      );
      expect(fakeBackend.lastConfig!.promptTokens, equals(128));
      expect(fakeBackend.lastConfig!.decodeTokens, equals(64));

      fakeBackend.controller.add(
        const ModelBenchmarkWarmupEvent(
          ModelBenchmarkPhaseProgress(
            phase: 'warmup',
            completedTokens: 8,
            totalTokens: 8,
            elapsedMs: 3.4,
            statusMessage: 'Warmup complete (3.40 ms)',
          ),
        ),
      );
      await tester.pump();
      expect(find.text('Warmup complete (3.40 ms)'), findsOneWidget);

      fakeBackend.controller.add(
        const ModelBenchmarkDecodeTokenEvent(
          index: 1,
          total: 64,
          tokenText: ' sparse',
          instantaneousTokPerS: 87.6,
          rssBytes: 536870912,
          vramBytes: 268435456,
        ),
      );
      fakeBackend.controller.add(
        const ModelBenchmarkDecodeTokenEvent(
          index: 2,
          total: 64,
          tokenText: ' router',
          instantaneousTokPerS: 91.4,
          rssBytes: 540000000,
          vramBytes: 272000000,
        ),
      );
      await tester.pump();

      expect(find.text('Decoding (2 / 64)'), findsOneWidget);
      expect(find.text('91.4 tok/s'), findsOneWidget);
      expect(find.text(' sparse router'), findsOneWidget);
      expect(find.byKey(const Key('benchmark_live_sparkline')), findsOneWidget);

      // 3. Test cancellation mid-run
      await tester.tap(find.byKey(const Key('benchmark_cancel_button')));
      await tester.pump();
      expect(fakeBackend.cancelCallCount, equals(1));
      expect(find.textContaining('Cancelled (2 tokens)'), findsOneWidget);

      // 4. Restart and emit Completed(ModelBenchmarkReport)
      await tester.tap(find.byKey(const Key('benchmark_run_button')));
      await tester.pump();

      const ModelBenchmarkReport rustReport = ModelBenchmarkReport(
        modelId: 'edge0-8b',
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
            phaseKey: 'gpu_submit_and_wait',
            label: 'GPU Submit & Wait',
            durationUs: 3189.0,
            percentage: 28.5,
          ),
          PhaseBreakdownEntry(
            phaseKey: 'attention',
            label: 'Attention',
            durationUs: 2685.6,
            percentage: 24.0,
          ),
          PhaseBreakdownEntry(
            phaseKey: 'moe',
            label: 'MoE',
            durationUs: 3524.8,
            percentage: 31.5,
          ),
          PhaseBreakdownEntry(
            phaseKey: 'lm_head',
            label: 'LM Head',
            durationUs: 1063.0,
            percentage: 9.5,
          ),
          PhaseBreakdownEntry(
            phaseKey: 'await_routing_readback',
            label: 'Await Routing Readback',
            durationUs: 727.4,
            percentage: 6.5,
          ),
        ],
        residencyReceipt: ResidencyAndMemoryReceipt(
          residencyClass: 'Class A',
          streamMode: 'ZeroIo',
          expertHitRatePct: 97.8,
          slotPoolAdmittedSlots: 128,
          slotPoolCapacitySlots: 128,
          peakRssBytes: 671088640,
          rssBudgetBytes: 8589934592,
          peakVramBytes: 335544320,
          vramBudgetBytes: 4294967296,
        ),
        generatedPreview: ' sparse router dispatches top-k experts',
        markdownReceipt:
            '### FerrisLM Model Benchmark Receipt (`edge0-8b` — `Standard 64-Token Decode`)\n| Prefill | `412.75 tok/s` |',
        jsonReceipt: '{"model_id":"edge0-8b","prefill_tok_per_s":412.75}',
      );

      fakeBackend.controller
          .add(const ModelBenchmarkCompletedEvent(rustReport));
      await tester.pumpAndSettle();

      // Verify exact Rust-supplied numbers (Golden Rule 22)
      expect(find.byKey(const Key('benchmark_completed_scorecard')),
          findsOneWidget);
      expect(find.text('412.75 tok/s'), findsOneWidget);
      expect(find.text('89.34 tok/s'), findsOneWidget);
      expect(find.text('14.28 ms'), findsOneWidget);
      expect(find.text('10.12 / 11.19 / 12.87 ms (1.15x)'), findsOneWidget);
      expect(find.text('94.2%'), findsOneWidget);
      expect(find.text(ResidencyClassKind.classA.label), findsOneWidget);
      expect(find.text('In-Memory'), findsOneWidget);
      expect(find.text('Class A'), findsNothing);
      expect(find.text(StreamModeKind.zeroIo.label), findsOneWidget);
      expect(find.text('No Disk I/O'), findsOneWidget);
      expect(find.text('Zero Io'), findsNothing);
      expect(find.textContaining('App Memory'), findsWidgets);
      expect(
        ResidencyClassKind.fromWire('Class B').formatDisplay('Class B'),
        equals('Cached'),
      );
      expect(
        ResidencyClassKind.fromWire('Class C').formatDisplay('Class C'),
        equals('Hybrid Streamed'),
      );
      expect(
        ResidencyClassKind.fromWire('Class D').formatDisplay('Class D'),
        equals('Disk-Streamed'),
      );
      expect(BenchmarkConstants.rssShortPrefix, equals('App Memory '));
      expect(find.text('97.8% (128/128)'), findsOneWidget);
      expect(
        find.byKey(const Key('phase_breakdown_gpu_submit_and_wait')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('phase_breakdown_await_routing_readback')),
        findsOneWidget,
      );
      // The live instantaneous sample (`91.4 tok/s`, asserted above while the
      // run was in flight) is a different measurement from the scorecard
      // average, so leaving it on screen afterwards reads as one number
      // disagreeing with itself.
      expect(
        find.byKey(const Key('benchmark_live_instantaneous_tps')),
        findsNothing,
      );
      expect(find.text('91.4 tok/s'), findsNothing);

      // 5. Verify Markdown receipt clipboard export
      await tester.ensureVisible(
        find.byKey(const Key('benchmark_copy_markdown_button')),
      );
      await tester.tap(find.byKey(const Key('benchmark_copy_markdown_button')));
      await tester.pumpAndSettle();
      expect(copiedClipboardText, equals(rustReport.markdownReceipt));

      await fakeBackend.controller.close();
    },
  );

  testWidgets(
    'L115.B.2: ModelManagerScreen and NerdStatsPanel expose [Benchmark Model] triggers',
    (WidgetTester tester) async {
      final _TestBenchmarkBackendService fakeBackend =
          _TestBenchmarkBackendService();

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(fakeBackend),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: NerdStatsPanel(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('nerd_stats_benchmark_model_button')),
        findsOneWidget,
      );

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(fakeBackend),
          ],
          child: const MaterialApp(
            home: Scaffold(
              body: ModelManagerScreen(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final Finder menuFinder =
          find.byKey(const Key('model_card_menu_edge0-8b'));
      await tester.scrollUntilVisible(
        menuFinder,
        200.0,
        scrollable: find.byType(Scrollable).first,
      );
      expect(menuFinder, findsOneWidget);
      await tester.tap(menuFinder);
      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('model_action_benchmark_edge0-8b')),
        findsOneWidget,
      );

      await fakeBackend.controller.close();
    },
  );

  testWidgets(
    'ModelBenchmarkNotifier.setModelId clears stale completedReport and telemetry when switching to a different model ID',
    (WidgetTester tester) async {
      final _TestBenchmarkBackendService fakeBackend =
          _TestBenchmarkBackendService();
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(fakeBackend),
        ],
      );
      addTearDown(() async {
        await fakeBackend.controller.close();
        container.dispose();
      });

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(
            home: ModelBenchmarkSheet(modelId: 'edge0-8b'),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('benchmark_run_button')));
      await tester.pump();

      const ModelBenchmarkReport modelAReport = ModelBenchmarkReport(
        modelId: 'edge0-8b',
        presetName: 'Quick 16-Token Probe',
        promptTokens: 32,
        decodeTokens: 16,
        warmupTokens: 4,
        prefillTokPerS: 320.0,
        decodeTokPerS: 72.5,
        ttftMs: 12.0,
        itlP10Ms: 11.0,
        itlP50Ms: 13.0,
        itlP90Ms: 15.0,
        itlMpr: 1.1,
        gpuSaturationPct: 90.0,
        peakRssBytes: 536870912,
        peakVramBytes: 268435456,
        phaseBreakdown: <PhaseBreakdownEntry>[],
        residencyReceipt: ResidencyAndMemoryReceipt(
          residencyClass: 'Class A',
          streamMode: 'ZeroIo',
          expertHitRatePct: 99.0,
          slotPoolAdmittedSlots: 64,
          slotPoolCapacitySlots: 64,
          peakRssBytes: 536870912,
          rssBudgetBytes: 4294967296,
          peakVramBytes: 268435456,
          vramBudgetBytes: 2147483648,
        ),
        generatedPreview: 'Model A preview tokens',
        markdownReceipt: '# Model A Receipt',
        jsonReceipt: '{"model_id":"edge0-8b"}',
      );
      fakeBackend.controller
          .add(const ModelBenchmarkCompletedEvent(modelAReport));
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('benchmark_completed_scorecard')),
        findsOneWidget,
      );
      // Empty phaseBreakdown should not render phase breakdown bar
      expect(
        find.byKey(const Key('scorecard_phase_breakdown_bar')),
        findsNothing,
      );

      // Switch to Model B ('qwen3-0.6b'): stale report and telemetry must clear
      container.read(modelBenchmarkProvider.notifier).setModelId('qwen3-0.6b');
      await tester.pumpAndSettle();

      final ModelBenchmarkSessionState switchedState =
          container.read(modelBenchmarkProvider);
      expect(switchedState.modelId, equals('qwen3-0.6b'));
      expect(switchedState.completedReport, isNull);
      expect(switchedState.liveTokenStreamPreview, isEmpty);
      expect(switchedState.instantaneousTokPerSHistory, isEmpty);
      expect(switchedState.liveRssBytes, equals(0));
      expect(switchedState.liveVramBytes, equals(0));
      expect(switchedState.completedDecodeTokens, equals(0));
      expect(
        find.byKey(const Key('benchmark_completed_scorecard')),
        findsNothing,
      );
    },
  );
}
