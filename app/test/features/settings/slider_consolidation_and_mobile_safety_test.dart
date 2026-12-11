import 'package:ferrislm_app/src/core/constants/assistant_settings_constants.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/core/widgets/flm_setting_slider.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/presentation/agent_tools_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/memory_budget_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/pages/models_backend_settings_page.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/engine_moe_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/scheduling_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/speculative_decoding_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/system_diagnostics_card.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/system.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';

void main() {
  group('Slider consolidation, mobile RAM safety, and UMA polish', () {
    testWidgets(
      'MemoryBudgetCard renders safely on 4 GB and 11.1 GB phones without clamp crash or redundant dropdown',
      (WidgetTester tester) async {
        const int gib = 1024 * 1024 * 1024;
        for (final double ramGib in <double>[4.0, 11.1, 64.0, 250.0]) {
          int? updatedBytes;
          String? updatedMode;
          final int totalBytes = (ramGib * gib).round();
          final int ceilingBytes = (totalBytes * 3) ~/ 4;
          final int availBytes = (totalBytes * 2) ~/ 3;

          await tester.pumpWidget(
            MaterialApp(
              theme: AppTheme.dark(),
              home: Scaffold(
                body: SingleChildScrollView(
                  child: MemoryBudgetCard(
                    activeMode: 'balanced_auto',
                    totalRamBytes: totalBytes,
                    instantAvailableBytes: availBytes,
                    reclaimableCeilingBytes: ceilingBytes,
                    maxTotalCapBytes: 12 * gib,
                    onModeChanged: (String mode) => updatedMode = mode,
                    onMaxRamBytesChanged: (int? bytes) => updatedBytes = bytes,
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();

          expect(tester.takeException(), isNull);
          expect(find.byKey(MemoryBudgetCard.sliderKey), findsOneWidget);
          expect(find.byType(DropdownButton<int>), findsNothing);

          // Tapping Low RAM / Max Perf on a 4 GB phone must never throw ArgumentError.
          await tester.tap(
            find.byKey(MemoryBudgetCard.modeSegmentKey('max_performance')),
          );
          await tester.pumpAndSettle();
          expect(tester.takeException(), isNull);
          expect(updatedMode, equals('max_performance'));
          expect(updatedBytes, isNotNull);
        }
      },
    );

    testWidgets(
      'ModelsBackendSettingsPage collapses expert engine cards by default and expands on tap',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(411, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final BrowserSettingsConfigGateway gateway =
            BrowserSettingsConfigGateway();
        addTearDown(gateway.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
              settingsConfigGatewayProvider.overrideWithValue(gateway),
              settingsProvider.overrideWith(
                (ref) => ConfigProjectionNotifier(gateway: gateway),
              ),
            ],
            child: MaterialApp(
              theme: AppTheme.dark(),
              home: const Scaffold(
                body: ModelsBackendSettingsPage(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        // Expert cards are mounted but start collapsed so sliders do not flood the page.
        expect(find.byKey(SchedulingConfigCard.cardKey), findsOneWidget);
        expect(
          find.byKey(SchedulingConfigCard.quantumTokensSliderKey),
          findsNothing,
        );
        expect(find.byKey(EngineMoeConfigCard.cardKey), findsOneWidget);
        expect(find.byKey(EngineMoeConfigCard.minKSliderKey), findsNothing);

        // Expanding SchedulingConfigCard reveals its FlmSettingSlider controls.
        await tester.scrollUntilVisible(
          find.byKey(SchedulingConfigCard.cardKey),
          200.0,
          scrollable: find.byType(Scrollable).first,
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(SchedulingConfigCard.cardKey));
        await tester.pumpAndSettle();
        expect(
          find.byKey(SchedulingConfigCard.quantumTokensSliderKey),
          findsOneWidget,
        );
      },
    );

    test(
      'TuneAssistantSheet Top-P slider bounds match Rust ConfigSamplingSectionDto validation',
      () {
        expect(
          AssistantSettingsConstants.minTopP,
          equals(ConfigSamplingSectionDto.minSliderTopP),
        );
        expect(
          ConfigSamplingSectionDto.validate(
            topP: AssistantSettingsConstants.minTopP,
          ),
          isNull,
        );
      },
    );

    testWidgets(
      'SystemDiagnosticsCard shows Unified Memory instead of VRAM: 0.0 GB on UMA devices',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            home: Scaffold(
              body: SystemDiagnosticsCard(
                telemetryOverride: () => const DeviceTelemetrySnapshot(
                  cpuModel: 'Tensor G2',
                  cpuCores: 8,
                  totalMemoryBytes: 11 * 1024 * 1024 * 1024,
                  availableMemoryBytes: 4 * 1024 * 1024 * 1024,
                  gpuOrNpuName: 'Mali-G710',
                  availableVramMib: 0,
                  vulkanAvailable: true,
                  vulkanSupportStatus: VulkanSupportStatus.supported,
                  hardwareTier: 'class_s_streaming',
                  recommendedModelPreset: 'edge0-8b',
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.textContaining('Unified Memory'), findsOneWidget);
        expect(find.textContaining('VRAM: 0.0 GB'), findsNothing);
      },
    );

    testWidgets(
      'AgentToolsConfigCard collapses large tool lists behind searchable disclosure',
      (WidgetTester tester) async {
        final Map<String, bool> largeToolMap = <String, bool>{
          for (int i = 0; i < 20; i++) 'tool_$i': true,
        };
        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            home: Scaffold(
              body: SingleChildScrollView(
                child: AgentToolsConfigCard(
                  allowAgentConfigEdit: false,
                  enabledTools: largeToolMap,
                  onToggleAllowAgentConfigEdit: (_) {},
                  onToggleTool: (_, __) {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(AgentToolsConfigCard.agentToolsExpansionKey),
          findsOneWidget,
        );
        expect(
            find.byKey(const Key('tool_enable_switch_tool_0')), findsNothing);

        await tester.tap(
          find.byKey(AgentToolsConfigCard.agentToolsExpansionKey),
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('tool_enable_switch_tool_0')),
          findsOneWidget,
        );

        await tester.enterText(
          find.byKey(AgentToolsConfigCard.agentToolsSearchFieldKey),
          'tool_19',
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('tool_enable_switch_tool_19')),
          findsOneWidget,
        );
        expect(
            find.byKey(const Key('tool_enable_switch_tool_0')), findsNothing);
      },
    );

    testWidgets(
      'SpeculativeDecodingCard clamps out-of-range draft_max cleanly and FlmSettingSlider uses tabular figures',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              theme: AppTheme.dark(),
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    SpeculativeDecodingCard(
                      initialConfig: const ConfigSpeculativeSectionDto(
                        mode: SpeculativeModeUi.ngramStatic,
                        draftMax: 0,
                        draftMin: 4,
                      ),
                    ),
                    FlmSettingSlider(
                      label: 'Test Metric',
                      valueLabel: '0.70',
                      valueKey: const Key('test_slider_readout'),
                      value: 0.70,
                      min: 0.0,
                      max: 2.0,
                      divisions: 40,
                      onChanged: (_) {},
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        final Text readout = tester.widget<Text>(
          find.byKey(const Key('test_slider_readout')),
        );
        expect(
          readout.style?.fontFeatures,
          contains(const FontFeature.tabularFigures()),
        );
      },
    );

    testWidgets(
      'FlmSettingSlider stacks provenance badge below label on narrow phones so labels never truncate mid-word',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            home: Scaffold(
              body: SizedBox(
                width: 340,
                child: FlmSettingSlider(
                  label: 'Background Threshold',
                  valueLabel: '2500ms',
                  leadingBadge: const Text(
                    'Built-in Default',
                    key: Key('narrow_slider_badge'),
                  ),
                  value: 2500,
                  min: 500,
                  max: 30000,
                  divisions: 59,
                  onDecrement: () {},
                  onIncrement: () {},
                  onChanged: (_) {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        final Rect labelRect =
            tester.getRect(find.text('Background Threshold'));
        final Rect badgeRect =
            tester.getRect(find.byKey(const Key('narrow_slider_badge')));
        expect(badgeRect.top, greaterThanOrEqualTo(labelRect.bottom));
        expect(labelRect.width, greaterThan(120));
      },
    );
  });
}
