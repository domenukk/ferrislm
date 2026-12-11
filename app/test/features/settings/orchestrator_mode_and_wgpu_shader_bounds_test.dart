import 'dart:io';

import 'package:flutter/foundation.dart'
    show debugDefaultTargetPlatformOverride;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/models_backend_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/features/settings/data/browser_settings_dto_codec.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_error.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_state.dart';
import 'package:ferrislm_app/src/features/settings/presentation/pages/models_backend_settings_page.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/engine_moe_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/orchestrator_subagent_mode_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/wgpu_shader_bounds_selector.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;

import '../../helpers/mock_backend_service.dart';
import 'recording_config_gateway.dart';

void main() {
  group(
    'L194.B & L192.B — OrchestratorSubagentMode & WgpuShaderBounds SSOT',
    () {
      test(
        'enhanced enums parse canonical wire values, aliases, and reject unknown strings',
        () {
          expect(
            OrchestratorSubagentModeOption.tryParseWire(
              ModelsBackendConstants.orchestratorModeAutoWire,
            ),
            OrchestratorSubagentModeOption.auto,
          );
          expect(
            OrchestratorSubagentModeOption.tryParseWire(
              ModelsBackendConstants.orchestratorModePreferSmallSubagentsWire,
            ),
            OrchestratorSubagentModeOption.preferSmallSubagents,
          );
          expect(
            OrchestratorSubagentModeOption.tryParseWire(
              'prefer-small-subagents',
            ),
            OrchestratorSubagentModeOption.preferSmallSubagents,
          );
          expect(
            OrchestratorSubagentModeOption.tryParseWire(
              ModelsBackendConstants.orchestratorModeForceSharedPrefillWire,
            ),
            OrchestratorSubagentModeOption.forceSharedPrefill,
          );
          expect(
            OrchestratorSubagentModeOption.tryParseWire(
              ModelsBackendConstants.orchestratorModeDisabledWire,
            ),
            OrchestratorSubagentModeOption.disabled,
          );
          expect(
            OrchestratorSubagentModeOption.tryParseWire('unknown_mode'),
            isNull,
          );

          expect(
            WgpuShaderBoundsOption.tryParseWire(
              ModelsBackendConstants.wgpuShaderBoundsCheckedWire,
            ),
            WgpuShaderBoundsOption.checked,
          );
          expect(
            WgpuShaderBoundsOption.tryParseWire(
              ModelsBackendConstants.wgpuShaderBoundsTrustedWire,
            ),
            WgpuShaderBoundsOption.trusted,
          );
          expect(WgpuShaderBoundsOption.tryParseWire('unchecked'), isNull);
          expect(WgpuShaderBoundsOption.tryParseWire('TRUSTED'), isNull);
        },
      );

      test(
        'SettingsState.fromDto projects both fields and throws ConfigSnapshotInvalid on unknown wire values',
        () {
          final SettingsState projected = SettingsState.fromDto(
            copyDto(
              baseConfigDto,
              orchestratorSubagentMode:
                  OrchestratorSubagentModeOption.forceSharedPrefill.wireName,
              wgpuShaderBounds: WgpuShaderBoundsOption.trusted.wireName,
            ),
          );
          expect(
            projected.orchestratorSubagentMode,
            OrchestratorSubagentModeOption.forceSharedPrefill,
          );
          expect(projected.wgpuShaderBounds, WgpuShaderBoundsOption.trusted);

          expect(
            () => SettingsState.fromDto(
              copyDto(baseConfigDto, orchestratorSubagentMode: 'bogus_mode'),
            ),
            throwsA(isA<ConfigSnapshotInvalid>()),
          );
          expect(
            () => SettingsState.fromDto(
              copyDto(baseConfigDto, wgpuShaderBounds: 'bogus_policy'),
            ),
            throwsA(isA<ConfigSnapshotInvalid>()),
          );
        },
      );

      test(
        'BrowserSettingsConfigGateway, TomlConfigMutator, codec, and patch serializers round-trip both settings',
        () async {
          final BrowserSettingsConfigGateway gateway =
              BrowserSettingsConfigGateway();
          addTearDown(gateway.dispose);

          final frb_config.ConfigOverviewDto afterMode = await gateway.apply(
            const OrchestratorSubagentModePatch(
              OrchestratorSubagentModeOption.preferSmallSubagents,
            ),
          );
          expect(
            afterMode.orchestratorSubagentMode,
            ModelsBackendConstants.orchestratorModePreferSmallSubagentsWire,
          );
          expect(afterMode.tomlText, contains('[model_tiers]'));
          expect(
            afterMode.tomlText,
            contains('orchestrator_subagent_mode = "prefer_small_subagents"'),
          );

          final frb_config.ConfigOverviewDto afterBounds = await gateway.apply(
            const WgpuShaderBoundsPatch(WgpuShaderBoundsOption.trusted),
          );
          expect(
            afterBounds.wgpuShaderBounds,
            ModelsBackendConstants.wgpuShaderBoundsTrustedWire,
          );
          expect(afterBounds.tomlText, contains('[engine]'));
          expect(
            afterBounds.tomlText,
            contains('wgpu_shader_bounds = "trusted"'),
          );

          final Map<String, dynamic> encoded =
              BrowserSettingsDtoCodec.encodeDto(afterBounds);
          expect(
            encoded[ModelsBackendConstants.orchestratorSubagentModeJsonKey],
            ModelsBackendConstants.orchestratorModePreferSmallSubagentsWire,
          );
          expect(
            encoded[ModelsBackendConstants.wgpuShaderBoundsJsonKey],
            ModelsBackendConstants.wgpuShaderBoundsTrustedWire,
          );

          final frb_config.ConfigOverviewDto overlaid =
              TomlConfigMutator.overlayJson(
            TomlConfigMutator.defaultDto(),
            encoded,
          );
          expect(
            overlaid.orchestratorSubagentMode,
            ModelsBackendConstants.orchestratorModePreferSmallSubagentsWire,
          );
          expect(
            overlaid.wgpuShaderBounds,
            ModelsBackendConstants.wgpuShaderBoundsTrustedWire,
          );

          final frb_config.ConfigOverviewDto parsedFromToml =
              TomlConfigMutator.copyDto(
            TomlConfigMutator.defaultDto(),
            tomlText: '[model_tiers]\n'
                'orchestrator_subagent_mode = "disabled"\n\n'
                '[engine]\n'
                'wgpu_shader_bounds = "trusted"\n',
          );
          expect(
            parsedFromToml.orchestratorSubagentMode,
            ModelsBackendConstants.orchestratorModeDisabledWire,
          );
          expect(
            parsedFromToml.wgpuShaderBounds,
            ModelsBackendConstants.wgpuShaderBoundsTrustedWire,
          );

          expect(
            settingsPatchToKeyValues(
              const OrchestratorSubagentModePatch(
                OrchestratorSubagentModeOption.forceSharedPrefill,
              ),
            ),
            equals(<List<dynamic>>[
              <dynamic>[
                ModelsBackendConstants.orchestratorSubagentModeDotKey,
                ModelsBackendConstants.orchestratorModeForceSharedPrefillWire,
              ],
            ]),
          );
          expect(
            settingsPatchToKeyValues(
              const WgpuShaderBoundsPatch(WgpuShaderBoundsOption.trusted),
            ),
            equals(<List<dynamic>>[
              <dynamic>[
                ModelsBackendConstants.wgpuShaderBoundsDotKey,
                ModelsBackendConstants.wgpuShaderBoundsTrustedWire,
              ],
            ]),
          );
          expect(
            structuredConfigPatchJson(
              const OrchestratorSubagentModePatch(
                OrchestratorSubagentModeOption.disabled,
              ),
            ),
            equals(<String, Object?>{
              'kind': ModelsBackendConstants.orchestratorSubagentModePatchKind,
              'value': ModelsBackendConstants.orchestratorModeDisabledWire,
            }),
          );
          expect(
            structuredConfigPatchJson(
              const WgpuShaderBoundsPatch(WgpuShaderBoundsOption.checked),
            ),
            equals(<String, Object?>{
              'kind': ModelsBackendConstants.wgpuShaderBoundsPatchKind,
              'value': ModelsBackendConstants.wgpuShaderBoundsCheckedWire,
            }),
          );
        },
      );

      test(
        'FrbSettingsConfigGateway routes OrchestratorSubagentModePatch and WgpuShaderBoundsPatch to dedicated FRB sync constructors',
        () {
          final String frbGatewaySrc = File(
            'lib/src/features/settings/data/frb_settings_config_gateway.dart',
          ).readAsStringSync();
          expect(
            frbGatewaySrc,
            contains('frb_config.patchOrchestratorSubagentMode'),
          );
          expect(
            frbGatewaySrc,
            contains('frb_config.patchWgpuShaderBounds'),
          );
        },
      );

      testWidgets(
        'OrchestratorSubagentModeCard renders current ConfigOverviewDto state, dispatches OrchestratorSubagentModePatch, and fits 360 dp phone without overflow',
        (WidgetTester tester) async {
          await tester.binding.setSurfaceSize(const Size(360, 800));
          addTearDown(() => tester.binding.setSurfaceSize(null));

          final RecordingConfigGateway gateway = RecordingConfigGateway(
            current: copyDto(
              baseConfigDto,
              orchestratorSubagentMode:
                  OrchestratorSubagentModeOption.preferSmallSubagents.wireName,
            ),
          );
          addTearDown(() => gateway.external.close());

          final KeystoreSecureTokenStorage tokens =
              KeystoreSecureTokenStorage(forceVolatileTestMode: true);
          final ConfigProjectionNotifier notifier = ConfigProjectionNotifier(
            gateway: gateway,
            secureTokenStorage: tokens,
          );
          await notifier.initialLoad;

          await tester.pumpWidget(
            ProviderScope(
              overrides: <Override>[
                settingsConfigGatewayProvider.overrideWithValue(gateway),
                settingsProvider.overrideWith((ref) => notifier),
              ],
              child: const MaterialApp(
                home: Scaffold(
                  body: SingleChildScrollView(
                    padding: EdgeInsets.all(12),
                    child: OrchestratorSubagentModeCard(),
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();

          expect(tester.takeException(), isNull);
          expect(
            find.byKey(OrchestratorSubagentModeCard.cardKey),
            findsOneWidget,
          );
          expect(
            find.text(ModelsBackendConstants.subagentRoutingTitle),
            findsOneWidget,
          );

          for (final OrchestratorSubagentModeOption option
              in OrchestratorSubagentModeOption.values) {
            expect(
              find.byKey(OrchestratorSubagentModeCard.tileKey(option)),
              findsOneWidget,
            );
            expect(find.text(option.displayName), findsOneWidget);
            expect(find.text(option.description), findsOneWidget);
          }

          final RadioListTile<OrchestratorSubagentModeOption> initialTile =
              tester.widget<RadioListTile<OrchestratorSubagentModeOption>>(
            find.byKey(
              OrchestratorSubagentModeCard.tileKey(
                OrchestratorSubagentModeOption.preferSmallSubagents,
              ),
            ),
          );
          expect(
            initialTile.groupValue,
            OrchestratorSubagentModeOption.preferSmallSubagents,
          );

          await tester.tap(
            find.byKey(
              OrchestratorSubagentModeCard.tileKey(
                OrchestratorSubagentModeOption.forceSharedPrefill,
              ),
            ),
          );
          await tester.pumpAndSettle();

          expect(tester.takeException(), isNull);
          expect(
            gateway.applied
                .whereType<OrchestratorSubagentModePatch>()
                .last
                .mode,
            OrchestratorSubagentModeOption.forceSharedPrefill,
          );
          expect(
            notifier.state.orchestratorSubagentMode,
            OrchestratorSubagentModeOption.forceSharedPrefill,
          );
          expect(
            gateway.current.orchestratorSubagentMode,
            ModelsBackendConstants.orchestratorModeForceSharedPrefillWire,
          );
        },
      );

      testWidgets(
        'EngineMoeConfigCard renders WgpuShaderBoundsSelector on macOS, hides it on Android, dispatches WgpuShaderBoundsPatch, and fits 360 dp phone without overflow',
        (WidgetTester tester) async {
          await tester.binding.setSurfaceSize(const Size(360, 1200));
          addTearDown(() {
            debugDefaultTargetPlatformOverride = null;
            return tester.binding.setSurfaceSize(null);
          });

          final RecordingConfigGateway gateway = RecordingConfigGateway(
            current: copyDto(
              baseConfigDto,
              wgpuShaderBounds: WgpuShaderBoundsOption.trusted.wireName,
            ),
          );
          addTearDown(() => gateway.external.close());

          WgpuShaderBoundsOption? callbackPolicy;

          Widget buildEngineCard() {
            return ProviderScope(
              overrides: <Override>[
                settingsConfigGatewayProvider.overrideWithValue(gateway),
              ],
              child: MaterialApp(
                home: Scaffold(
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(12),
                    child: EngineMoeConfigCard(
                      gateway: gateway,
                      onShaderBoundsChanged: (WgpuShaderBoundsOption policy) {
                        callbackPolicy = policy;
                      },
                    ),
                  ),
                ),
              ),
            );
          }

          // 1. Non-Apple platform (Android) cleanly hides Shader Bounds Checking.
          debugDefaultTargetPlatformOverride = TargetPlatform.android;
          await tester.pumpWidget(buildEngineCard());
          await tester.pumpAndSettle();

          expect(tester.takeException(), isNull);
          expect(
              WgpuShaderBoundsSelector.isSupportedOnCurrentPlatform, isFalse);
          expect(
            find.byKey(WgpuShaderBoundsSelector.sectionKey),
            findsNothing,
          );
          expect(
            find.text(ModelsBackendConstants.gpuShaderSafetyTitle),
            findsNothing,
          );

          // 2. Apple platform (macOS) renders Shader Bounds Checking and persists changes.
          debugDefaultTargetPlatformOverride = TargetPlatform.macOS;
          await tester.pumpWidget(const SizedBox.shrink());
          await tester.pumpWidget(buildEngineCard());
          await tester.pumpAndSettle();

          expect(tester.takeException(), isNull);
          expect(WgpuShaderBoundsSelector.isSupportedOnCurrentPlatform, isTrue);
          expect(
            find.byKey(WgpuShaderBoundsSelector.sectionKey),
            findsOneWidget,
          );
          expect(
            find.text(ModelsBackendConstants.gpuShaderSafetyTitle),
            findsOneWidget,
          );
          expect(find.text('Shader Bounds Checking'), findsOneWidget);

          final SegmentedButton<WgpuShaderBoundsOption> initialSelector =
              tester.widget<SegmentedButton<WgpuShaderBoundsOption>>(
            find.byKey(WgpuShaderBoundsSelector.selectorKey),
          );
          expect(
            initialSelector.selected,
            equals(<WgpuShaderBoundsOption>{WgpuShaderBoundsOption.trusted}),
          );
          expect(
            find.text(WgpuShaderBoundsOption.trusted.description),
            findsOneWidget,
          );

          final Finder checkedFinder = find.byKey(
            WgpuShaderBoundsSelector.optionKey(WgpuShaderBoundsOption.checked),
          );
          await tester.ensureVisible(checkedFinder);
          await tester.pumpAndSettle();
          await tester.tap(checkedFinder);
          await tester.pumpAndSettle();

          expect(tester.takeException(), isNull);
          expect(callbackPolicy, WgpuShaderBoundsOption.checked);
          expect(
            gateway.applied.whereType<WgpuShaderBoundsPatch>().last.policy,
            WgpuShaderBoundsOption.checked,
          );
          expect(
            gateway.current.wgpuShaderBounds,
            ModelsBackendConstants.wgpuShaderBoundsCheckedWire,
          );
          expect(
            gateway.current.tomlText,
            contains('wgpu_shader_bounds = "checked"'),
          );

          final Finder trustedFinder = find.byKey(
            WgpuShaderBoundsSelector.optionKey(WgpuShaderBoundsOption.trusted),
          );
          await tester.tap(trustedFinder);
          await tester.pumpAndSettle();

          expect(tester.takeException(), isNull);
          expect(
            gateway.applied.whereType<WgpuShaderBoundsPatch>().last.policy,
            WgpuShaderBoundsOption.trusted,
          );
          expect(
            gateway.current.wgpuShaderBounds,
            ModelsBackendConstants.wgpuShaderBoundsTrustedWire,
          );
          debugDefaultTargetPlatformOverride = null;
        },
      );

      testWidgets(
        'ModelsBackendSettingsPage mounts OrchestratorSubagentModeCard and expands cleanly at 360 dp phone width',
        (WidgetTester tester) async {
          await tester.binding.setSurfaceSize(const Size(360, 900));
          addTearDown(() => tester.binding.setSurfaceSize(null));

          final RecordingConfigGateway gateway = RecordingConfigGateway(
            current: baseConfigDto,
          );
          addTearDown(() => gateway.external.close());

          await tester.pumpWidget(
            ProviderScope(
              overrides: <Override>[
                backendServiceProvider.overrideWithValue(MockBackendService()),
                settingsConfigGatewayProvider.overrideWithValue(gateway),
                settingsProvider.overrideWith(
                  (ref) => ConfigProjectionNotifier(gateway: gateway),
                ),
              ],
              child: const MaterialApp(
                home: Scaffold(body: ModelsBackendSettingsPage()),
              ),
            ),
          );
          await tester.pumpAndSettle();

          expect(tester.takeException(), isNull);
          final Finder cardFinder =
              find.byKey(OrchestratorSubagentModeCard.cardKey);
          await tester.scrollUntilVisible(
            cardFinder,
            200.0,
            scrollable: find.byType(Scrollable).first,
          );
          await tester.pumpAndSettle();
          expect(cardFinder, findsOneWidget);

          await tester.tap(cardFinder);
          await tester.pumpAndSettle();
          expect(tester.takeException(), isNull);
          expect(
            find.byKey(
              OrchestratorSubagentModeCard.tileKey(
                OrchestratorSubagentModeOption.disabled,
              ),
            ),
            findsOneWidget,
          );
        },
      );
    },
  );
}
