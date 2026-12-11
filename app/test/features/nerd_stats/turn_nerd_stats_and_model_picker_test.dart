import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import '../../helpers/mock_backend_service.dart';
import '../../helpers/mock_inference_script.dart';
import 'package:ferrislm_app/src/core/constants/models_backend_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/presentation/inference_waiting_indicator.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/nerd_stats/presentation/turn_nerd_stats_modal.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/expert_activation_heatmap.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/layer_timings_breakdown.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_category.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';

void main() {
  group(
    'TurnNerdStatsModal, LivePhaseStatus, & Per-Message Model Allowlist',
    () {
      testWidgets(
        'InferenceWaitingIndicator displays livePhaseStatus from Rust streaming engine',
        (WidgetTester tester) async {
          await tester.pumpWidget(
            const MaterialApp(
              home: Scaffold(
                body: InferenceWaitingIndicator(
                  livePhaseStatus:
                      'Routing MoE layer 14/28 (100% resident hit, 0 disk I/O)...',
                ),
              ),
            ),
          );

          expect(
            find.byKey(const Key('inference_waiting_status_text')),
            findsOneWidget,
          );
          expect(
            find.text(
              'Routing MoE layer 14/28 (100% resident hit, 0 disk I/O)...',
            ),
            findsOneWidget,
          );
          expect(find.text('Synthesizing response tokens...'), findsNothing);
        },
      );

      testWidgets(
        'StatsPopover and TurnNerdStatsModal display model weights, RAM/VRAM peak, 2D MoE heatmap, and layer timings',
        (WidgetTester tester) async {
          const stats = MessageStats(
            tokensPerSecond: 42.6,
            totalDuration: Duration(milliseconds: 1450),
            ttftMs: 92.0,
            promptTokens: 164,
            completionTokens: 62,
            totalTokens: 226,
            modelId: 'edge0-8b',
            weightsFormat: 'Q4_K_M affine group=64 (SafeTensors)',
            peakRssBytes: 1181116006, // ~1.10 GB (1024-based)
            peakVramBytes: 419430400, // 400.0 MB
            expertsLoadedFromDiskCount: 4,
            bytesStreamedFromDisk: 29360128, // 28.0 MB
          );

          await tester.pumpWidget(
            MaterialApp(
              home: Scaffold(
                body: Builder(
                  builder: (context) => ElevatedButton(
                    onPressed: () => TurnNerdStatsModal.show(context, stats),
                    child: const Text('Open Nerd Stats'),
                  ),
                ),
              ),
            ),
          );

          await tester.tap(find.text('Open Nerd Stats'));
          await tester.pumpAndSettle();

          expect(
            find.byKey(const Key('turn_nerd_stats_modal')),
            findsOneWidget,
          );
          expect(find.textContaining('edge0-8b'), findsWidgets);
          expect(
            find.textContaining('Q4_K_M affine group=64 (SafeTensors)'),
            findsWidgets,
          );
          expect(find.textContaining('1.10 GB'), findsOneWidget);
          expect(find.textContaining('4 experts'), findsOneWidget);
          expect(
            find.byKey(
              const Key('nerd_stats_heatmap_header'),
              skipOffstage: false,
            ),
            findsOneWidget,
          );
          expect(
            find.byKey(
              const Key('nerd_stats_layer_timings_header'),
              skipOffstage: false,
            ),
            findsOneWidget,
          );

          // No heatmap / timings were reported: explicit placeholders, and no
          // synthetic cells or rows may be rendered.
          expect(
            find.byKey(
              ExpertActivationHeatmap.notReportedKey,
              skipOffstage: false,
            ),
            findsOneWidget,
          );
          expect(
            find.byKey(
              LayerTimingsBreakdown.notReportedKey,
              skipOffstage: false,
            ),
            findsOneWidget,
          );
          expect(
            find.byType(ExpertActivationHeatmapCell, skipOffstage: false),
            findsNothing,
          );
          expect(
            find.byType(LayerTimingRow, skipOffstage: false),
            findsNothing,
          );
        },
      );

      testWidgets(
        'ModelsBackendSettingsPage merges ActiveTierAssignmentBar into Models & Routing Tiers card, omits unwired AllowedModelsCard, and preserves allowedModels provider SSoT',
        (WidgetTester tester) async {
          tester.view.physicalSize = const Size(1280, 1400);
          tester.view.devicePixelRatio = 1.0;
          addTearDown(() {
            tester.view.resetPhysicalSize();
            tester.view.resetDevicePixelRatio();
          });

          final container = ProviderContainer(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
          );
          addTearDown(container.dispose);

          await tester.pumpWidget(
            UncontrolledProviderScope(
              container: container,
              child: const MaterialApp(home: SettingsScreen()),
            ),
          );
          await tester.pumpAndSettle();

          await tester.tap(
            find.byKey(SettingsCategory.modelsAndBackend.tileKey),
          );
          await tester.pumpAndSettle();

          // Unwired AllowedModelsCard is removed; ActiveTierAssignmentBar lives
          // inside the unified Models & Routing Tiers card.
          expect(
            find.byKey(const Key('settings_allowed_models_card')),
            findsNothing,
          );
          final Finder unifiedTierCard = find.byKey(
            const Key(ModelsBackendConstants.unifiedModelTierListCardKey),
          );
          expect(unifiedTierCard, findsOneWidget);
          expect(
            find.text(ModelsBackendConstants.modelsAndTiersCardTitle),
            findsOneWidget,
          );
          expect(
            find.descendant(
              of: unifiedTierCard,
              matching: find.byType(ActiveTierAssignmentBar),
            ),
            findsOneWidget,
          );

          // Underlying SettingsNotifier allowedModels SSoT starts empty and updates cleanly.
          for (final String modelId in <String>[
            MockModelCatalogue.installedTextOnlyId,
            MockModelCatalogue.installedMultimodalId,
            MockModelCatalogue.notInstalledId,
          ]) {
            expect(
              container.read(settingsProvider).isModelAllowed(modelId),
              isFalse,
            );
          }

          final notifier = container.read(settingsProvider.notifier);
          await notifier.toggleAllowedModel(
            MockModelCatalogue.installedTextOnlyId,
            true,
          );
          await notifier.toggleAllowedModel(
            MockModelCatalogue.notInstalledId,
            true,
          );
          expect(
            container
                .read(settingsProvider)
                .isModelAllowed(MockModelCatalogue.installedTextOnlyId),
            isTrue,
          );
          expect(
            container
                .read(settingsProvider)
                .isModelAllowed(MockModelCatalogue.notInstalledId),
            isTrue,
          );

          await notifier.toggleAllowedModel(
            MockModelCatalogue.notInstalledId,
            false,
          );
          final updatedSettings = container.read(settingsProvider);
          expect(
            updatedSettings.isModelAllowed(MockModelCatalogue.notInstalledId),
            isFalse,
          );
          expect(
            updatedSettings.isModelAllowed(
              MockModelCatalogue.installedTextOnlyId,
            ),
            isTrue,
          );
          expect(
            updatedSettings.isModelAllowed(
              MockModelCatalogue.installedMultimodalId,
            ),
            isFalse,
          );
          expect(
            updatedSettings.allowedModels,
            equals(<String>[MockModelCatalogue.installedTextOnlyId]),
          );
        },
      );
    },
  );
}
