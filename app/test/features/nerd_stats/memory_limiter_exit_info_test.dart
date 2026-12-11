import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/android_exit_info.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/nerd_stats_data.dart';
import 'package:ferrislm_app/src/features/nerd_stats/state/nerd_stats_providers.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/nerd_stats_panel.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('AndroidExitRecord & MemoryBudgetClampPolicy Unit Tests (L43.4)', () {
    test(
        'detects MemoryLimiter:AnonSwap exit description and activates 50% residency budget clamp',
        () {
      final Map<String, Object> rawMap = <String, Object>{
        'reason': 9,
        'description': 'MemoryLimiter:AnonSwap (exceeded 5120 MiB)',
        'timestamp': 1726588800000,
        'pss': 5312000,
        'rss': 5480000,
      };

      final AndroidExitRecord record = AndroidExitRecord.fromMap(rawMap);

      expect(record.isAnonSwapLimiterKill, isTrue);
      expect(record.reason, equals(AndroidExitReason.excessiveResourceUsage));
      expect(record.pssKb, equals(5312000));
      expect(record.rssKb, equals(5480000));

      final MemoryBudgetClampPolicy policy =
          MemoryBudgetClampPolicy.fromExitRecord(
        latestRecord: record,
        defaultContextBudget: 4096,
        defaultSlotPoolTargetBytes: 536870912,
      );

      expect(policy.isClampedForAnonSwapSafety, isTrue);
      expect(policy.scaleFactor, equals(0.5));
      expect(policy.clampedContextBudget, equals(2048));
      expect(policy.clampedSlotPoolTargetBytes, equals(268435456));
    });

    test(
        'leaves residency budgets unclamped when exit record is unrelated to AnonSwap',
        () {
      const AndroidExitRecord benignRecord = AndroidExitRecord(
        reason: AndroidExitReason.other,
        description: 'User requested stop',
        timestampMs: 1726588900000,
        pssKb: 420000,
        rssKb: 510000,
      );

      expect(benignRecord.isAnonSwapLimiterKill, isFalse);

      final MemoryBudgetClampPolicy policy =
          MemoryBudgetClampPolicy.fromExitRecord(
        latestRecord: benignRecord,
        defaultContextBudget: 4096,
        defaultSlotPoolTargetBytes: 536870912,
      );

      expect(policy.isClampedForAnonSwapSafety, isFalse);
      expect(policy.scaleFactor, equals(1.0));
      expect(policy.clampedContextBudget, equals(4096));
      expect(policy.clampedSlotPoolTargetBytes, equals(536870912));
    });
  });

  group('NerdStatsNotifier MethodChannel & TrimMemory Tests (L43.3 / L43.4)',
      () {
    const MethodChannel channel = MethodChannel(kMemoryLimiterChannelName);

    tearDown(() {
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, null);
    });

    test(
        'queries getHistoricalExitReasons over MethodChannel and applies AnonSwap clamp',
        () async {
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, (MethodCall call) async {
        if (call.method == kMethodGetHistoricalExitReasons) {
          return <Map<String, Object>>[
            <String, Object>{
              'reason': 9,
              'description': 'MemoryLimiter:AnonSwap killed process',
              'timestamp': 1726590000000,
              'pss': 5242880,
              'rss': 5500000,
              'isAnonSwapKill': true,
            },
          ];
        }
        return null;
      });

      final ProviderContainer container = ProviderContainer();
      addTearDown(container.dispose);

      final NerdStatsNotifier notifier = container.read(
        nerdStatsNotifierProvider.notifier,
      );
      await notifier.pollHistoricalExitReasons();

      final NerdStatsData state = container.read(nerdStatsNotifierProvider);
      expect(state.lastAndroidExitRecord, isNotNull);
      expect(state.lastAndroidExitRecord!.isAnonSwapLimiterKill, isTrue);
      expect(state.isClampedForAnonSwapSafety, isTrue);
      expect(state.contextBudget, equals(2048));
      expect(state.slotPoolTargetBytes, equals(268435456));
    });

    test(
        'handles onTrimMemory callback by invoking FFI callback and parsing MemoryTrimReport JSON',
        () async {
      int? invokedFfiLevel;
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          trimMemoryFfiCallbackProvider.overrideWithValue(({
            required int level,
          }) async {
            invokedFfiLevel = level;
            return '{"prefix_entries_evicted":3,"madvise_bytes_reclaimed":134217728,"target_slot_pool_cap":201326592,"active_generation_preserved":true}';
          }),
        ],
      );
      addTearDown(container.dispose);

      final NerdStatsNotifier notifier = container.read(
        nerdStatsNotifierProvider.notifier,
      );

      await notifier.handleTrimMemory(
        kTrimMemoryUiHiddenThreshold,
        source: 'MainActivity',
      );

      expect(invokedFfiLevel, equals(kTrimMemoryUiHiddenThreshold));
      final NerdStatsData afterTrim = container.read(nerdStatsNotifierProvider);
      expect(
        afterTrim.lastTrimMemoryLevel,
        equals(kTrimMemoryUiHiddenThreshold),
      );
      expect(afterTrim.compactionCount, equals(1));
      expect(afterTrim.memoryReclaimedBytes, equals(134217728));
      expect(afterTrim.slotPoolTargetBytes, equals(201326592));
    });

    testWidgets(
      'FlmApp eagerly registers memory_limiter MethodChannel handler on launch even when Nerd Stats is disabled',
      (WidgetTester tester) async {
        int? invokedFfiLevel;
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            trimMemoryFfiCallbackProvider.overrideWithValue(({
              required int level,
            }) async {
              invokedFfiLevel = level;
              return '{"prefix_entries_evicted":5,"madvise_bytes_reclaimed":268435456,"target_slot_pool_cap":134217728,"active_generation_preserved":true}';
            }),
          ],
        );
        addTearDown(container.dispose);

        expect(container.read(nerdStatsEnabledProvider), isFalse);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const FlmApp(),
          ),
        );
        await tester.pump();

        final ByteData message = const StandardMethodCodec().encodeMethodCall(
          const MethodCall(kMethodOnTrimMemory, <String, Object>{
            'level': 60,
            'source': 'FerrislmForegroundService',
          }),
        );
        await tester.binding.defaultBinaryMessenger.handlePlatformMessage(
          kMemoryLimiterChannelName,
          message,
          (ByteData? reply) {},
        );
        await tester.pump();

        expect(invokedFfiLevel, equals(60));
        final NerdStatsData afterTrim = container.read(
          nerdStatsNotifierProvider,
        );
        expect(afterTrim.lastTrimMemoryLevel, equals(60));
        expect(afterTrim.compactionCount, equals(1));
        expect(afterTrim.memoryReclaimedBytes, equals(268435456));
        expect(afterTrim.slotPoolTargetBytes, equals(134217728));
      },
    );
  });

  group('NerdStatsPanel AnonSwap Diagnostic Badge Widget Test (L43.4)', () {
    testWidgets(
      'surfaces diagnostic badge and clamped budgets in Nerd Stats UI when AnonSwap kill is recorded',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            nerdStatsEnabledProvider.overrideWith((Ref ref) => true),
          ],
        );
        addTearDown(container.dispose);

        final NerdStatsNotifier notifier = container.read(
          nerdStatsNotifierProvider.notifier,
        );
        notifier.ingestAndroidExitRecord(
          const AndroidExitRecord(
            reason: AndroidExitReason.excessiveResourceUsage,
            description:
                'MemoryLimiter:AnonSwap (exceeded 5120 MiB background limit)',
            timestampMs: 1726591000000,
            pssKb: 5250000,
            rssKb: 5400000,
          ),
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(home: Scaffold(body: NerdStatsPanel())),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const ValueKey<String>('android_memory_limiter_card')),
          findsOneWidget,
        );
        expect(find.text(kLabelAnonSwapSafetyBadge), findsOneWidget);
        expect(find.textContaining('MemoryLimiter:AnonSwap'), findsWidgets);
        final int expectedClampedBudget =
            container.read(nerdStatsNotifierProvider).contextBudget;
        expect(expectedClampedBudget, lessThanOrEqualTo(16384));
        expect(
          find.textContaining('Clamped KV Context: $expectedClampedBudget tok'),
          findsOneWidget,
        );

        container.read(nerdStatsEnabledProvider.notifier).state = false;
        await tester.pump();
      },
    );
  });
}
