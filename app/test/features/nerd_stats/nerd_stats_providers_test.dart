import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/nerd_stats_data.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/trace_export_bundle.dart';
import 'package:ferrislm_app/src/features/nerd_stats/state/nerd_stats_providers.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('NerdStats Riverpod Providers (L18.18, L18.19)', () {
    test('NerdStats toggle is disabled by default', () {
      final ProviderContainer container = ProviderContainer();
      addTearDown(container.dispose);

      final bool isEnabled = container.read(nerdStatsEnabledProvider);
      expect(isEnabled, isFalse);
    });

    test('Toggling nerdStatsEnabledProvider alters state', () {
      final ProviderContainer container = ProviderContainer();
      addTearDown(container.dispose);

      expect(container.read(nerdStatsEnabledProvider), isFalse);

      container.read(nerdStatsEnabledProvider.notifier).state = true;
      expect(container.read(nerdStatsEnabledProvider), isTrue);

      container.read(nerdStatsEnabledProvider.notifier).state = false;
      expect(container.read(nerdStatsEnabledProvider), isFalse);
    });

    test(
      'NerdStatsNotifier records turn completion tokens and compactions',
      () {
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        final NerdStatsNotifier notifier = container.read(
          nerdStatsNotifierProvider.notifier,
        );

        notifier.recordTurnCompleted(promptTokens: 120, completionTokens: 45);
        final NerdStatsData s1 = container.read(nerdStatsNotifierProvider);
        expect(s1.turnTokensIn, equals(120));
        expect(s1.turnTokensOut, equals(45));
        expect(s1.turnTokensTotal, equals(165));
        expect(s1.convTokensTotal, equals(165));
        expect(s1.lifetimeTokensTotal, equals(165));

        notifier.recordCompaction(removedMessages: 4, reclaimedBytes: 1048576);
        final NerdStatsData s2 = container.read(nerdStatsNotifierProvider);
        expect(s2.compactionCount, equals(1));
        expect(s2.memoryReclaimedBytes, equals(1048576));
      },
    );

    test(
      'NerdStatsNotifier maintains bounded rolling history of 120 samples',
      () {
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        final NerdStatsNotifier notifier = container.read(
          nerdStatsNotifierProvider.notifier,
        );

        for (int i = 0; i < 150; i++) {
          notifier.ingestFrame(
            StatsFrame(
              tokensPerSecond: i.toDouble(),
              ttftMs: 100.0,
              interTokenLatencyMs: 25.0,
              interTokenLatencyP50Ms: 25.0,
              interTokenLatencyP95Ms: 25.0,
              prefillTokensPerSecond: 0.0,
              activeSessions: BigInt.from(1),
              queueDepth: BigInt.zero,
              turnTokensIn: 0,
              turnTokensOut: 0,
              turnTokensTotal: 0,
              convTokensIn: 0,
              convTokensOut: 0,
              convTokensTotal: 0,
              lifetimeTokensIn: BigInt.zero,
              lifetimeTokensOut: BigInt.zero,
              lifetimeTokensTotal: BigInt.zero,
              contextUsed: 0,
              contextBudget: 0,
              compactionCount: 0,
              memoryReclaimedBytes: BigInt.zero,
              hostRssBytes: BigInt.zero,
            ),
          );
        }

        expect(notifier.history.length, equals(kMaxRollingSamples));
        expect(notifier.history.last.tokensPerSecond, equals(149.0));
        expect(notifier.history.first.tokensPerSecond, equals(30.0));

        final List<double> throughputHistory = container.read(
          rollingThroughputHistoryProvider,
        );
        expect(throughputHistory.length, equals(kMaxRollingSamples));
        expect(throughputHistory.last, equals(149.0));
      },
    );

    test('traceExportProvider generates valid bundle from container state', () {
      final ProviderContainer container = ProviderContainer();
      addTearDown(container.dispose);

      final TraceExportBundle bundle = container.read(traceExportProvider);
      expect(bundle.schemaVersion, equals(1));
      expect(bundle.source, equals('app'));
      expect(bundle.blockedMetrics, contains('expert_hit_rate'));
    });
  });
}
