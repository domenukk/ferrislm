import 'package:ferrislm_app/src/features/nerd_stats/models/nerd_stats_data.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('NerdStatsData', () {
    test('Initializes with default zero metrics', () {
      final NerdStatsData data = NerdStatsData.initial();
      expect(data.tokensPerSecond, equals(0.0));
      expect(data.ttftMs, equals(0.0));
      expect(data.interTokenLatencyP50Ms, equals(0.0));
      expect(data.turnTokensTotal, equals(0));
      expect(data.contextBudget, equals(4096));
      expect(data.compactionCount, equals(0));
      expect(data.thermalState, equals(DeviceThermalState.nominal));
    });

    test('Updates metrics accurately from received FFI StatsFrame', () {
      final NerdStatsData initial = NerdStatsData.initial();
      final StatsFrame frame = StatsFrame(
        tokensPerSecond: 28.5,
        ttftMs: 142.0,
        interTokenLatencyMs: 35.1,
        interTokenLatencyP50Ms: 0.0,
        interTokenLatencyP95Ms: 0.0,
        prefillTokensPerSecond: 0.0,
        activeSessions: BigInt.from(3),
        queueDepth: BigInt.from(1),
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
      );

      final NerdStatsData updated = initial.updateFromFrame(frame);
      expect(updated.tokensPerSecond, closeTo(28.5, 0.01));
      expect(updated.ttftMs, closeTo(142.0, 0.01));
      expect(updated.interTokenLatencyP50Ms, closeTo(35.1, 0.01));
      expect(updated.interTokenLatencyP95Ms, closeTo(35.1, 0.01));
      expect(updated.activeSessions, equals(3));
      expect(updated.queueDepth, equals(1));

      final NerdStatsData updatedWithP95 = initial.updateFromFrame(
        frame,
        interTokenLatencyP95Ms: 42.0,
      );
      expect(updatedWithP95.interTokenLatencyP95Ms, closeTo(42.0, 0.01));
    });

    test(
      'Projects all extended telemetry fields from StatsFrame (L76.D.2)',
      () {
        final NerdStatsData initial = NerdStatsData.initial();
        final StatsFrame frame = StatsFrame(
          tokensPerSecond: 32.0,
          ttftMs: 120.0,
          interTokenLatencyMs: 31.25,
          interTokenLatencyP50Ms: 30.5,
          interTokenLatencyP95Ms: 45.0,
          prefillTokensPerSecond: 180.5,
          activeSessions: BigInt.from(2),
          queueDepth: BigInt.from(3),
          turnTokensIn: 100,
          turnTokensOut: 50,
          turnTokensTotal: 150,
          convTokensIn: 300,
          convTokensOut: 150,
          convTokensTotal: 450,
          lifetimeTokensIn: BigInt.from(1000),
          lifetimeTokensOut: BigInt.from(500),
          lifetimeTokensTotal: BigInt.from(1500),
          contextUsed: 450,
          contextBudget: 8192,
          compactionCount: 2,
          memoryReclaimedBytes: BigInt.from(2097152),
          hostRssBytes: BigInt.from(536870912), // 512 MiB
        );

        final NerdStatsData updated = initial.updateFromFrame(frame);
        expect(updated.tokensPerSecond, closeTo(32.0, 0.01));
        expect(updated.ttftMs, closeTo(120.0, 0.01));
        expect(updated.interTokenLatencyP50Ms, closeTo(30.5, 0.01));
        expect(updated.interTokenLatencyP95Ms, closeTo(45.0, 0.01));
        expect(updated.prefillTokensPerSecond, closeTo(180.5, 0.01));
        expect(updated.activeSessions, equals(2));
        expect(updated.queueDepth, equals(3));
        expect(updated.turnTokensIn, equals(100));
        expect(updated.turnTokensOut, equals(50));
        expect(updated.turnTokensTotal, equals(150));
        expect(updated.convTokensIn, equals(300));
        expect(updated.convTokensOut, equals(150));
        expect(updated.convTokensTotal, equals(450));
        expect(updated.lifetimeTokensIn, equals(1000));
        expect(updated.lifetimeTokensOut, equals(500));
        expect(updated.lifetimeTokensTotal, equals(1500));
        expect(updated.contextUsed, equals(450));
        expect(updated.contextBudget, equals(8192));
        expect(updated.compactionCount, equals(2));
        expect(updated.memoryReclaimedBytes, equals(2097152));
        expect(updated.hostRssMb, closeTo(512.0, 0.01));
      },
    );

    test('copyWith updates specified fields and preserves others', () {
      final NerdStatsData initial = NerdStatsData.initial();
      final NerdStatsData modified = initial.copyWith(
        hostRssMb: 1245.5,
        cpuUsagePercent: 42.0,
        thermalState: DeviceThermalState.serious,
        contextUsed: 1024,
      );

      expect(modified.hostRssMb, equals(1245.5));
      expect(modified.cpuUsagePercent, equals(42.0));
      expect(modified.thermalState, equals(DeviceThermalState.serious));
      expect(modified.contextUsed, equals(1024));
      expect(modified.tokensPerSecond, equals(0.0));
    });
  });
}
