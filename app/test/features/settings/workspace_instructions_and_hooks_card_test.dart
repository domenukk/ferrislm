import 'dart:async';

import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/pages/tools_settings_page.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/code_intelligence_settings_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/workspace_instructions_and_hooks_card.dart';
import 'package:ferrislm_app/src/rust/api/config.dart';
import 'package:ferrislm_app/src/rust/api/embedded_server.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'recording_config_gateway.dart';

class _FakeHooksGateway
    implements SettingsConfigGateway, SettingsTierPatchReceiver {
  _FakeHooksGateway({
    String initialToml = 'schema_version = 1\n',
  }) : _dto = _buildDto(initialToml);

  ConfigOverviewDto _dto;
  final List<HooksConfigPatch> appliedHooksPatches = <HooksConfigPatch>[];
  final List<SettingsPatch> appliedSettingsPatches = <SettingsPatch>[];
  final StreamController<ConfigOverviewDto> _updates =
      StreamController<ConfigOverviewDto>.broadcast();

  static ConfigOverviewDto _buildDto(String tomlText) {
    return ConfigOverviewDto(
      tomlText: tomlText,
      mcpJsonText: '{"mcpServers":{}}',
      persistedPath: '/tmp/agent.toml',
      storeKind: 'native_filesystem',
      storeDescription: 'Filesystem (/tmp/agent.toml)',
      onboardingCompleted: true,
      defaultSessionMode: ConfigSessionMode.standard,
      ttsResponseMode: 'when_input_was_stt',
      defaultBackend: 'local',
      remoteModels: const <ConfigRemoteModelEntryDto>[],
      allowedModels: const <String>[],
      allowAgentConfigEdit: false,
      enabledTools: const <ConfigToolEntryDto>[],
      mcpServers: const <ConfigMcpServerEntryDto>[],
      autoresumePolicy: 'resume_prompt',
      temperature: 0.7,
      topP: 0.9,
      maxOutputTokens: 2048,
      activePreset: 'assistant',
      microphonePermissionGranted: false,
      backgroundServicePermissionGranted: false,
      provenance: const <ConfigProvenanceItemDto>[],
      extEntries: const <ConfigExtEntryDto>[],
      activeModelTiers: baseConfigDto.activeModelTiers,
      subagentRoleTiers: baseConfigDto.subagentRoleTiers,
      orchestratorSubagentMode: baseConfigDto.orchestratorSubagentMode,
      shell: baseConfigDto.shell,
      trajectoryMaintenance: baseConfigDto.trajectoryMaintenance,
      pythonSandbox: baseConfigDto.pythonSandbox,
      policy: baseConfigDto.policy,
      sandbox: baseConfigDto.sandbox,
      scheduling: baseConfigDto.scheduling,
      wgpuShaderBounds: baseConfigDto.wgpuShaderBounds,
      engineMoe: baseConfigDto.engineMoe,
      agentTunables: baseConfigDto.agentTunables,
    );
  }

  void updateToml(String tomlText) {
    _dto = _buildDto(tomlText);
    _updates.add(_dto);
  }

  @override
  Future<ConfigOverviewDto> snapshot() async => _dto;

  @override
  Future<ConfigOverviewDto> handleTierPatch(dynamic patch) async {
    if (patch is HooksConfigPatch) {
      appliedHooksPatches.add(patch);
      final String nextToml = patch.applyToTomlText(_dto.tomlText);
      _dto = _buildDto(nextToml);
      _updates.add(_dto);
    }
    return _dto;
  }

  @override
  Future<ConfigOverviewDto> apply(SettingsPatch patch) async {
    appliedSettingsPatches.add(patch);
    if (patch is RawTomlPatch) {
      _dto = _buildDto(patch.toml);
      _updates.add(_dto);
    }
    return _dto;
  }

  @override
  Stream<ConfigOverviewDto> updates() => _updates.stream;
}

Widget _wrapCard(_FakeHooksGateway gateway) {
  return ProviderScope(
    overrides: <Override>[
      settingsConfigGatewayProvider.overrideWithValue(gateway),
    ],
    child: const MaterialApp(
      home: Scaffold(
        body: SingleChildScrollView(
          child: WorkspaceInstructionsAndHooksCard(),
        ),
      ),
    ),
  );
}

void main() {
  group('WorkspaceInstructionsAndHooksCard (L151.B.4)', () {
    const String sampleToml = '''
schema_version = 1

[[instructions]]
source_path = "CLAUDE.md"

[[instructions]]
source_path = ".cursor/rules/flutter.mdc"

[[hooks]]
event = "PreToolUse"
kind = { command = { command = "./scripts/lint.sh" } }
on_error = "Skip"

[[hooks]]
event = "TurnEnd"
kind = { command = { command = "echo turn completed" } }
on_error = "FailTurn"
''';

    testWidgets(
      'renders WorkspaceInstructionsAndHooksCard with active instructions and configured hooks',
      (WidgetTester tester) async {
        final _FakeHooksGateway gateway =
            _FakeHooksGateway(initialToml: sampleToml);
        await tester.pumpWidget(_wrapCard(gateway));
        await tester.pumpAndSettle();

        expect(
          find.byKey(WorkspaceInstructionsAndHooksCard.cardKey),
          findsOneWidget,
        );
        expect(
          find.text('Workspace Instructions & Hooks'),
          findsOneWidget,
        );

        // Verify instructions are listed
        expect(find.text('CLAUDE.md'), findsOneWidget);
        expect(find.text('.cursor/rules/flutter.mdc'), findsOneWidget);

        // Verify hooks are listed
        expect(find.text('./scripts/lint.sh'), findsOneWidget);
        expect(find.text('Pre Tool Use'), findsOneWidget);
        expect(find.text('Skip'), findsOneWidget);

        expect(find.text('echo turn completed'), findsOneWidget);
        expect(find.text('Turn End'), findsOneWidget);
        expect(find.text('Fail Turn'), findsOneWidget);
      },
    );

    testWidgets(
      'renders empty state banners when no instructions or hooks exist',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: WorkspaceInstructionsAndHooksCard(
                  initialConfig: ConfigInstructionsAndHooksDto(
                    instructions: <InstructionDocumentDto>[],
                    hooks: <HookConfigDto>[],
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(WorkspaceInstructionsAndHooksCard.emptyInstructionsKey),
          findsOneWidget,
        );
        expect(
          find.byKey(WorkspaceInstructionsAndHooksCard.emptyHooksKey),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'adding a hook round-trips to agent.toml [[hooks]]',
      (WidgetTester tester) async {
        final _FakeHooksGateway gateway = _FakeHooksGateway();
        await tester.pumpWidget(_wrapCard(gateway));
        await tester.pumpAndSettle();

        // Tap Add Hook button
        final Finder addBtn =
            find.byKey(WorkspaceInstructionsAndHooksCard.addHookButtonKey);
        expect(addBtn, findsOneWidget);
        await tester.tap(addBtn);
        await tester.pumpAndSettle();

        // Dialog should appear
        expect(
          find.byKey(WorkspaceInstructionsAndHooksCard.addHookDialogKey),
          findsOneWidget,
        );

        // Enter command
        await tester.enterText(
          find.byKey(WorkspaceInstructionsAndHooksCard.addHookCommandFieldKey),
          './scripts/check_git.sh',
        );

        // Confirm
        await tester.tap(
          find.byKey(WorkspaceInstructionsAndHooksCard.addHookConfirmButtonKey),
        );
        await tester.pumpAndSettle();

        // Verify patch was applied
        expect(gateway.appliedHooksPatches.length, 1);
        final HooksConfigPatch patch = gateway.appliedHooksPatches.first;
        expect(patch.addHook, isNotNull);
        expect(patch.addHook!.command, './scripts/check_git.sh');
        expect(patch.addHook!.event, HookEventNameUi.preToolUse);

        // Verify updated TOML text contains the hook
        final ConfigOverviewDto snapshot = await gateway.snapshot();
        expect(snapshot.tomlText, contains('[[hooks]]'));
        expect(snapshot.tomlText, contains('event = "PreToolUse"'));
        expect(
          snapshot.tomlText,
          contains('command = "./scripts/check_git.sh"'),
        );
      },
    );

    testWidgets(
      'removing a hook round-trips to agent.toml [[hooks]]',
      (WidgetTester tester) async {
        final _FakeHooksGateway gateway =
            _FakeHooksGateway(initialToml: sampleToml);
        await tester.pumpWidget(_wrapCard(gateway));
        await tester.pumpAndSettle();

        expect(find.text('./scripts/lint.sh'), findsOneWidget);

        // Tap remove button for the first hook
        final Finder removeBtn = find.byKey(
          WorkspaceInstructionsAndHooksCard.hookRemoveKey(0),
        );
        expect(removeBtn, findsOneWidget);
        await tester.tap(removeBtn);
        await tester.pumpAndSettle();

        expect(gateway.appliedHooksPatches.length, 1);
        expect(gateway.appliedHooksPatches.first.removeHookIndex, 0);

        final ConfigOverviewDto snapshot = await gateway.snapshot();
        expect(snapshot.tomlText, isNot(contains('./scripts/lint.sh')));
        expect(snapshot.tomlText, contains('echo turn completed'));
      },
    );

    test(
        'Gate R: unrecognized hook event name rejects with typed ArgumentError',
        () {
      expect(
        () => HookEventNameUi.fromString('invalid_event_name'),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        () => HookEventNameUi.fromString('unknownHook'),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        HookEventNameUi.fromString('PreToolUse'),
        HookEventNameUi.preToolUse,
      );
    });

    test('Gate R: empty hook command rejects with typed ArgumentError', () {
      final HookConfigDto emptyCmdHook = HookConfigDto(
        event: HookEventNameUi.postToolUse,
        command: '   ',
        onError: HookErrorPolicyUi.skip,
      );
      expect(() => emptyCmdHook.validate(), throwsA(isA<ArgumentError>()));

      final HooksConfigPatch patchWithEmptyCmd = HooksConfigPatch(
        addHook: emptyCmdHook,
      );
      expect(
        () => patchWithEmptyCmd.validateBounds(),
        throwsA(isA<ArgumentError>()),
      );
    });

    test('structured JSON serialization produces canonical hook patches', () {
      final HooksConfigPatch clearPatch = HooksConfigPatch(clearHooks: true);
      expect(
        structuredConfigPatchJson(clearPatch),
        equals(const <String, Object?>{'kind': 'clear_hooks'}),
      );

      final HooksConfigPatch addPatch = HooksConfigPatch(
        addHook: HookConfigDto(
          event: HookEventNameUi.turnEnd,
          command: 'echo "finished turn"',
          onError: HookErrorPolicyUi.failTurn,
        ),
      );
      expect(
        structuredConfigPatchJson(addPatch),
        equals(<String, Object?>{
          'kind': 'append_hook',
          'event': 'TurnEnd',
          'on_error': 'FailTurn',
          'command': 'echo "finished turn"',
        }),
      );
    });

    testWidgets(
      'ToolsSettingsPage renders WorkspaceInstructionsAndHooksCard and omits unwired CodeIntelligenceSettingsCard',
      (WidgetTester tester) async {
        final EmbeddedServerFfiBindings stubBindings =
            EmbeddedServerFfiBindings(
          generateMeshPairingUri: ({
            required String endpoint,
            required String token,
            required String nodeSlug,
            String? certFingerprintSha256,
          }) =>
              'flm-node://pair?endpoint=$endpoint&token=$token&name=$nodeSlug',
          pairMeshNodeUri: ({required String uri}) async => 'paired',
          listPairedMeshNodes: () async => const <String>[],
          removePairedMeshNode: ({required String nodeSlugOrId}) async => true,
          setEmbeddedServerMobilePolicy: ({
            required EmbeddedServerMobilePolicyDto policy,
          }) async =>
              policy,
          updateEmbeddedServerMobileTelemetry: ({
            required MobileDeviceTelemetryDto telemetry,
          }) async =>
              const MobileAdmissionDecision(admitted: true),
          getEmbeddedServerMobileAdmissionDecision: () async =>
              const MobileAdmissionDecision(admitted: true),
        );
        EmbeddedServerFfiBindings.active = stubBindings;
        addTearDown(() {
          EmbeddedServerFfiBindings.active = null;
        });

        final _FakeHooksGateway gateway =
            _FakeHooksGateway(initialToml: sampleToml);
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: ToolsSettingsPage(),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(CodeIntelligenceSettingsCard.cardKey),
          findsNothing,
        );
        expect(
          find.byKey(WorkspaceInstructionsAndHooksCard.cardKey),
          findsOneWidget,
        );
        expect(
          find.text('Workspace Instructions & Hooks'),
          findsOneWidget,
        );
      },
    );
  });
}
