import 'dart:async';

import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/agent_loop_tunables_card.dart';
import 'package:ferrislm_app/src/rust/api/config.dart'
    hide ConfigAgentTunablesDto;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeAgentTunablesGateway
    implements SettingsConfigGateway, SettingsTierPatchReceiver {
  _FakeAgentTunablesGateway({
    ConfigAgentTunablesDto initialTunables = const ConfigAgentTunablesDto(),
  }) : _dto = _buildDto(initialTunables);

  ConfigOverviewDto _dto;
  final List<AgentTunablesPatch> appliedAgentPatches = <AgentTunablesPatch>[];
  final StreamController<ConfigOverviewDto> _updates =
      StreamController<ConfigOverviewDto>.broadcast();

  static ConfigOverviewDto _buildDto(ConfigAgentTunablesDto tunables) {
    final String tomlText = tunables.applyToTomlText('');
    final ConfigOverviewDto base = TomlConfigMutator.defaultDto();
    return ConfigOverviewDto(
      tomlText: tomlText,
      mcpJsonText: base.mcpJsonText,
      persistedPath: '/tmp/agent.toml',
      storeKind: 'native_filesystem',
      storeDescription: 'Filesystem (/tmp/agent.toml)',
      themeMode: base.themeMode,
      onboardingCompleted: true,
      settingsLastCategory: base.settingsLastCategory,
      workbenchLeftRailWidth: base.workbenchLeftRailWidth,
      defaultSessionMode: ConfigSessionMode.standard,
      ttsResponseMode: 'when_input_was_stt',
      defaultBackend: 'local',
      remoteEndpoint: base.remoteEndpoint,
      remoteDefaultModel: base.remoteDefaultModel,
      remoteProvider: base.remoteProvider,
      remoteResolvedEndpoint: base.remoteResolvedEndpoint,
      remoteModels: base.remoteModels,
      maxContextLength: base.maxContextLength,
      allowedModels: const <String>[],
      allowAgentConfigEdit: false,
      enabledTools: const <ConfigToolEntryDto>[],
      mcpServers: const <ConfigMcpServerEntryDto>[],
      autoresumePolicy: 'resume_prompt',
      temperature: 0.7,
      topP: 0.9,
      maxOutputTokens: 2048,
      seed: base.seed,
      activePreset: 'assistant',
      microphonePermissionGranted: false,
      backgroundServicePermissionGranted: false,
      provenance: const <ConfigProvenanceItemDto>[
        ConfigProvenanceItemDto(
          key: 'agent.max_turn_steps',
          layer: 'user',
          sourceDetail: '/tmp/agent.toml',
        ),
        ConfigProvenanceItemDto(
          key: 'agent.tool_timeout_secs',
          layer: 'workspace',
          sourceDetail: '.flm/agent.toml',
        ),
        ConfigProvenanceItemDto(
          key: 'agent.async_upgrade_threshold_ms',
          layer: 'env',
          sourceDetail: 'FLM_AGENT_ASYNC_UPGRADE_THRESHOLD_MS',
        ),
      ],
      extEntries: const <ConfigExtEntryDto>[],
      activeModelTiers: base.activeModelTiers,
      subagentRoleTiers: base.subagentRoleTiers,
      orchestratorSubagentMode: base.orchestratorSubagentMode,
      shell: base.shell,
      trajectoryMaintenance: base.trajectoryMaintenance,
      pythonSandbox: base.pythonSandbox,
      policy: base.policy,
      sandbox: base.sandbox,
      scheduling: base.scheduling,
      wgpuShaderBounds: base.wgpuShaderBounds,
      engineMoe: base.engineMoe,
      agentTunables: base.agentTunables,
    );
  }

  @override
  Future<ConfigOverviewDto> snapshot() async => _dto;

  @override
  Future<ConfigOverviewDto> apply(SettingsPatch patch) async {
    if (patch is RawTomlPatch) {
      final ConfigAgentTunablesDto parsed =
          ConfigAgentTunablesDto.fromTomlText(patch.toml);
      _dto = _buildDto(parsed);
      _updates.add(_dto);
    }
    return _dto;
  }

  @override
  Future<ConfigOverviewDto> handleTierPatch(dynamic patch) async {
    if (patch is AgentTunablesPatch) {
      patch.validate();
      appliedAgentPatches.add(patch);
      _dto = _buildDto(patch.toDto());
      _updates.add(_dto);
    }
    return _dto;
  }

  @override
  Stream<ConfigOverviewDto> updates() => _updates.stream;
}

Widget _wrapWithProviders(_FakeAgentTunablesGateway gateway) {
  return ProviderScope(
    overrides: <Override>[
      settingsConfigGatewayProvider.overrideWithValue(gateway),
    ],
    child: const MaterialApp(
      home: Scaffold(
        body: SingleChildScrollView(
          child: AgentLoopTunablesCard(),
        ),
      ),
    ),
  );
}

void main() {
  group('AgentLoopTunablesCard (L150.B.3)', () {
    testWidgets(
      'renders default [agent] values (25 steps, 30s timeout, 2500ms async threshold) and provenance badges',
      (WidgetTester tester) async {
        final _FakeAgentTunablesGateway gateway = _FakeAgentTunablesGateway();
        await tester.pumpWidget(_wrapWithProviders(gateway));
        await tester.pumpAndSettle();

        expect(
            find.byKey(const Key('agent_loop_tunables_card')), findsOneWidget);
        expect(
          find.text('Agent Loop & Tool Execution'),
          findsOneWidget,
        );
        expect(find.text('25 steps'), findsOneWidget);
        expect(find.text('30s'), findsOneWidget);
        expect(find.text('2500ms'), findsOneWidget);

        expect(find.text('user'), findsOneWidget);
        expect(find.text('workspace'), findsOneWidget);
        expect(find.text('env'), findsOneWidget);
      },
    );

    testWidgets(
      'adjusting max_turn_steps, tool_timeout_secs, and async_upgrade_threshold_ms dispatches AgentTunablesPatch and persists [agent] in agent.toml',
      (WidgetTester tester) async {
        final _FakeAgentTunablesGateway gateway = _FakeAgentTunablesGateway();
        await tester.pumpWidget(_wrapWithProviders(gateway));
        await tester.pumpAndSettle();

        await tester.tap(
          find.byKey(const Key('agent_max_turn_steps_increment')),
        );
        await tester.pumpAndSettle();

        expect(gateway.appliedAgentPatches, hasLength(1));
        expect(gateway.appliedAgentPatches.last.maxTurnSteps, 26);
        expect(find.text('26 steps'), findsOneWidget);

        await tester.tap(
          find.byKey(const Key('agent_tool_timeout_secs_increment')),
        );
        await tester.pumpAndSettle();

        expect(gateway.appliedAgentPatches, hasLength(2));
        expect(gateway.appliedAgentPatches.last.toolTimeoutSecs, 35);
        expect(find.text('35s'), findsOneWidget);

        await tester.tap(
          find.byKey(const Key('agent_async_upgrade_threshold_ms_increment')),
        );
        await tester.pumpAndSettle();

        expect(gateway.appliedAgentPatches, hasLength(3));
        expect(gateway.appliedAgentPatches.last.asyncUpgradeThresholdMs, 3000);
        expect(find.text('3000ms'), findsOneWidget);

        final ConfigOverviewDto currentDto = await gateway.snapshot();
        expect(currentDto.tomlText, contains('[agent]'));
        expect(currentDto.tomlText, contains('max_turn_steps = 26'));
        expect(currentDto.tomlText, contains('tool_timeout_secs = 35'));
        expect(
          currentDto.tomlText,
          contains('async_upgrade_threshold_ms = 3000'),
        );

        await tester.tap(
          find.byKey(const Key('agent_loop_tunables_reset_defaults')),
        );
        await tester.pumpAndSettle();

        expect(gateway.appliedAgentPatches.last.maxTurnSteps, 25);
        expect(gateway.appliedAgentPatches.last.toolTimeoutSecs, 30);
        expect(gateway.appliedAgentPatches.last.asyncUpgradeThresholdMs, 2500);
        expect(find.text('25 steps'), findsOneWidget);
      },
    );

    test(
      'AgentTunablesPatch validates bounds and rejects max_turn_steps == 0 and tool_timeout_secs == 0',
      () {
        final AgentTunablesPatch valid =
            SettingsAgentTunablesPatch.agentTunables(
          maxTurnSteps: 45,
          toolTimeoutSecs: 180,
          asyncUpgradeThresholdMs: 7500,
        );
        expect(
          structuredConfigPatchJson(valid),
          equals(<String, Object?>{
            'kind': 'agent_tunables',
            'max_turn_steps': 45,
            'tool_timeout_secs': 180,
            'async_upgrade_threshold_ms': 7500,
          }),
        );
        expect(() => valid.validate(), returnsNormally);

        expect(
          () => SettingsAgentTunablesPatch.agentTunables(
            maxTurnSteps: 0,
            toolTimeoutSecs: 120,
            asyncUpgradeThresholdMs: 5000,
          ).validate(),
          throwsArgumentError,
        );
        expect(
          () => SettingsAgentTunablesPatch.agentTunables(
            maxTurnSteps: 30,
            toolTimeoutSecs: 0,
            asyncUpgradeThresholdMs: 5000,
          ).validate(),
          throwsArgumentError,
        );
        expect(
          () => SettingsAgentTunablesPatch.agentTunables(
            maxTurnSteps: 30,
            toolTimeoutSecs: 120,
            asyncUpgradeThresholdMs: 50,
          ).validate(),
          throwsArgumentError,
        );
      },
    );
  });
}
