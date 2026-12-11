import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/android_exit_info.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/nerd_stats_data.dart';
import 'package:ferrislm_app/src/features/nerd_stats/state/nerd_stats_providers.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/nerd_stats_panel.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/sparkline_painter.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

StatsFrame _makeFrame({
  double tokensPerSecond = 25.0,
  double ttftMs = 100.0,
  double interTokenLatencyP50Ms = 20.0,
  double interTokenLatencyP95Ms = 30.0,
  int contextUsed = 256,
  int contextBudget = 0,
  int hostRssBytes = 268435456,
}) {
  return StatsFrame(
    tokensPerSecond: tokensPerSecond,
    ttftMs: ttftMs,
    interTokenLatencyMs: interTokenLatencyP50Ms,
    interTokenLatencyP50Ms: interTokenLatencyP50Ms,
    interTokenLatencyP95Ms: interTokenLatencyP95Ms,
    prefillTokensPerSecond: 120.0,
    activeSessions: BigInt.from(1),
    queueDepth: BigInt.zero,
    turnTokensIn: 64,
    turnTokensOut: 32,
    turnTokensTotal: 96,
    convTokensIn: 128,
    convTokensOut: 128,
    convTokensTotal: 256,
    lifetimeTokensIn: BigInt.from(256),
    lifetimeTokensOut: BigInt.from(256),
    lifetimeTokensTotal: BigInt.from(512),
    contextUsed: contextUsed,
    contextBudget: contextBudget,
    compactionCount: 0,
    memoryReclaimedBytes: BigInt.zero,
    hostRssBytes: BigInt.from(hostRssBytes),
  );
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('Reactive Sparkline History Providers', () {
    test(
      'rollingThroughputHistoryProvider, rollingLatencyHistoryProvider, and rollingRssHistoryProvider recompute after initial read when StatsFrame updates',
      () {
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        // Initial read caches the provider state before any frames are ingested
        expect(container.read(rollingThroughputHistoryProvider), isEmpty);
        expect(container.read(rollingLatencyHistoryProvider), isEmpty);
        expect(container.read(rollingRssHistoryProvider), isEmpty);

        final NerdStatsNotifier notifier = container.read(
          nerdStatsNotifierProvider.notifier,
        );

        notifier.ingestFrame(
          _makeFrame(
            tokensPerSecond: 30.0,
            interTokenLatencyP50Ms: 18.5,
            hostRssBytes: 256 * 1024 * 1024,
          ),
        );
        expect(
          container.read(rollingThroughputHistoryProvider),
          equals(<double>[30.0]),
        );
        expect(
          container.read(rollingLatencyHistoryProvider),
          equals(<double>[18.5]),
        );
        expect(
          container.read(rollingRssHistoryProvider),
          equals(<double>[256.0]),
        );

        notifier.ingestFrame(
          _makeFrame(
            tokensPerSecond: 42.5,
            interTokenLatencyP50Ms: 14.0,
            hostRssBytes: 512 * 1024 * 1024,
          ),
        );

        expect(
          container.read(rollingThroughputHistoryProvider),
          equals(<double>[30.0, 42.5]),
        );
        expect(
          container.read(rollingLatencyHistoryProvider),
          equals(<double>[18.5, 14.0]),
        );
        expect(
          container.read(rollingRssHistoryProvider),
          equals(<double>[256.0, 512.0]),
        );
      },
    );
  });

  group('Single-Pass AnonSwap Budget Clamping', () {
    test(
      'AnonSwap budget clamping is idempotent across repeated exit records, StatsFrames, and policy reads',
      () {
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        final NerdStatsNotifier notifier = container.read(
          nerdStatsNotifierProvider.notifier,
        );

        const AndroidExitRecord anonSwapRecord = AndroidExitRecord(
          reason: AndroidExitReason.excessiveResourceUsage,
          description: 'MemoryLimiter:AnonSwap (exceeded 5120 MiB)',
          timestampMs: 1726590000000,
          pssKb: 5242880,
          rssKb: 5500000,
          isAnonSwapLimiterKill: true,
        );

        notifier.ingestAndroidExitRecord(anonSwapRecord);
        expect(container.read(nerdStatsNotifierProvider).contextBudget, 2048);
        expect(
          container.read(nerdStatsNotifierProvider).slotPoolTargetBytes,
          268435456,
        );

        // Ingesting the same or another AnonSwap exit record must not re-halve budgets
        notifier.ingestAndroidExitRecord(anonSwapRecord);
        expect(container.read(nerdStatsNotifierProvider).contextBudget, 2048);
        expect(
          container.read(nerdStatsNotifierProvider).slotPoolTargetBytes,
          268435456,
        );

        // Reading memoryBudgetClampPolicyProvider must not re-halve already-clamped budgets
        final MemoryBudgetClampPolicy policy = container.read(
          memoryBudgetClampPolicyProvider,
        );
        expect(policy.isClampedForAnonSwapSafety, isTrue);
        expect(policy.clampedContextBudget, equals(2048));
        expect(policy.clampedSlotPoolTargetBytes, equals(268435456));

        // Multiple frames with contextBudget == 0 must preserve 2048 (not halve repeatedly)
        for (int i = 0; i < 5; i++) {
          notifier.ingestFrame(_makeFrame(contextBudget: 0));
        }
        expect(container.read(nerdStatsNotifierProvider).contextBudget, 2048);

        // Frames with explicit raw contextBudget > 0 clamp once to 50%
        notifier.ingestFrame(_makeFrame(contextBudget: 8192));
        expect(container.read(nerdStatsNotifierProvider).contextBudget, 4096);
        notifier.ingestFrame(_makeFrame(contextBudget: 0));
        expect(container.read(nerdStatsNotifierProvider).contextBudget, 4096);
      },
    );
  });

  group('SparklinePainter NaN/Infinity & Edge Cases', () {
    test('SparklinePainter filters out NaN and Infinity without throwing', () {
      final ui.PictureRecorder recorder = ui.PictureRecorder();
      final Canvas canvas = Canvas(recorder);

      const SparklinePainter mixedPainter = SparklinePainter(
        data: <double>[
          double.nan,
          12.0,
          double.infinity,
          24.0,
          double.negativeInfinity,
          18.0,
        ],
        lineColor: Colors.cyan,
        fillColor: Colors.cyanAccent,
      );
      expect(
        () => mixedPainter.paint(canvas, const Size(200, 60)),
        returnsNormally,
      );

      const SparklinePainter allNonFinitePainter = SparklinePainter(
        data: <double>[double.nan, double.infinity, double.negativeInfinity],
        lineColor: Colors.cyan,
      );
      expect(
        () => allNonFinitePainter.paint(canvas, const Size(200, 60)),
        returnsNormally,
      );

      expect(
        () => mixedPainter.paint(canvas, Size.zero),
        returnsNormally,
      );
      recorder.endRecording().dispose();
    });
  });

  group('UI Polish & NerdStatsPanel Search Filtering', () {
    testWidgets(
      'AndroidMemoryLimiterCard formats exit reason cleanly and only shows Clamped KV Context when clamped',
      (WidgetTester tester) async {
        final NerdStatsData unclampedWithExit =
            NerdStatsData.initial().copyWith(
          isClampedForAnonSwapSafety: false,
          lastAndroidExitRecord: const AndroidExitRecord(
            reason: AndroidExitReason.lowMemory,
            description: 'ActivityManager low memory trim',
            timestampMs: 1726590000000,
            pssKb: 102400,
            rssKb: 120000,
          ),
          lastTrimMemoryLevel: 60,
          lastProfilingAnomaly: 'ProfilingManager: Heap growth spike',
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: AndroidMemoryLimiterCard(stats: unclampedWithExit),
            ),
          ),
        );

        expect(
          find.text(
            '$kLabelLastExitReason: Low Memory (LMKD) — ActivityManager low memory trim',
          ),
          findsOneWidget,
        );
        expect(find.textContaining('KV Context: 4096 tok'), findsOneWidget);
        expect(find.textContaining('Clamped KV Context:'), findsNothing);
        expect(find.text('$kLabelTrimMemoryLevel: 60'), findsOneWidget);
        expect(
          find.text('ProfilingManager: Heap growth spike'),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'NerdStatsPanel displays capitalized thermal state and filters sections accurately by search query',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              nerdStatsEnabledProvider.overrideWith((_) => true),
            ],
            child: const MaterialApp(home: Scaffold(body: NerdStatsPanel())),
          ),
        );
        await tester.pumpAndSettle();

        // Capitalized DeviceThermalState.displayName in NerdStatsMetricsGrid
        expect(find.text('Nominal'), findsOneWidget);

        final Finder searchField = find.byKey(
          const Key(NerdStatsConstants.panelSearchFieldKey),
        );
        expect(searchField, findsOneWidget);

        // Searching 'moe' or 'heatmap' matches Blocked Metrics, not Sparklines
        await tester.enterText(searchField, 'heatmap');
        await tester.pumpAndSettle();
        expect(find.text(kSectionBlockedMetrics), findsOneWidget);
        expect(find.text(kSectionSparklines), findsNothing);
        expect(find.text(kSectionAvailableMetrics), findsNothing);

        // Searching 'raster' or 'p95' matches Available Metrics
        await tester.enterText(searchField, 'raster');
        await tester.pumpAndSettle();
        expect(find.text(kSectionAvailableMetrics), findsOneWidget);
        expect(find.text(kSectionBlockedMetrics), findsNothing);
        expect(find.text(kSectionSparklines), findsNothing);
      },
    );
  });
}
