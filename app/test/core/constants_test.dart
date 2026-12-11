import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/core/constants/platform_constants.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Nerd Stats Constants', () {
    test('Default nerd stats panel toggle is OFF by default (L18.18)', () {
      expect(kDefaultNerdStatsEnabled, isFalse);
    });

    test('Rolling window capacity is 120 samples', () {
      expect(kMaxRollingSamples, equals(120));
    });

    test('Trace export max frames is 500', () {
      expect(kTraceMaxFrames, equals(500));
    });

    test('Trace export schema version is 1', () {
      expect(kTraceSchemaVersion, equals(1));
    });

    test('Blocked metric list contains all required blocked identifiers', () {
      expect(kAllBlockedMetrics, contains(kBlockedMetricExpertHitRate));
      expect(kAllBlockedMetrics, contains(kBlockedMetricBytesReadPerToken));
      expect(kAllBlockedMetrics, contains(kBlockedMetricGpuBusyPct));
      expect(kAllBlockedMetrics, contains(kBlockedMetricKernelBreakdown));
      expect(kAllBlockedMetrics, contains(kBlockedMetricMoePickHeatmap));
      expect(kAllBlockedMetrics, contains(kBlockedMetricRoutingRibbon));
    });

    test(
        'Blocked statuses are explicit awaiting trace badges (L13/L13.5/L13.6)',
        () {
      expect(kBlockedStatusL13, contains('awaiting GPU trace'));
      expect(kBlockedStatusL13_5, contains('awaiting MoE trace'));
      expect(kBlockedStatusL13_6, contains('awaiting I/O trace'));
    });

    test('MoE dimensions match reference architecture', () {
      expect(kMoeLayersCount, equals(24));
      expect(kMoeExpertsCount, equals(128));
      expect(kMoeTopK, equals(8));
    });
  });

  group('Platform Constants', () {
    test('Required Vulkan version is 1.2', () {
      expect(kRequiredVulkanApiVersion, equals('1.2'));
      expect(kRequiredVulkanVersionMajor, equals(1));
      expect(kRequiredVulkanVersionMinor, equals(2));
    });

    test('Android 16 KiB page size constant is 16384 bytes', () {
      expect(kAndroid16KiBPageSize, equals(16384));
    });

    test('iOS memory budget ceiling is 6 GB', () {
      expect(kIosMemoryBudgetCeilingBytes, equals(6442450944));
    });

    test('Android foreground service type is dataSync', () {
      expect(kAndroidForegroundServiceType, equals('dataSync'));
    });
  });
}
