import 'dart:async';

import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/pages/tools_settings_page.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/agent_loop_tunables_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/code_intelligence_settings_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/workspace_instructions_and_hooks_card.dart';
import 'package:ferrislm_app/src/rust/api/config.dart';
import 'package:ferrislm_app/src/rust/api/embedded_server.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'recording_config_gateway.dart';

class _FakeCodeIntelligenceGateway
    implements SettingsConfigGateway, SettingsTierPatchReceiver {
  _FakeCodeIntelligenceGateway({
    String initialToml = 'schema_version = 1\n',
  }) : _dto = _buildDto(initialToml);

  ConfigOverviewDto _dto;
  final List<CodeIntelligencePatch> appliedCodeIntelligencePatches =
      <CodeIntelligencePatch>[];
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
      provenance: const <ConfigProvenanceItemDto>[
        ConfigProvenanceItemDto(
          key: 'lsp.enabled',
          layer: 'workspace',
          sourceDetail: '.flm/agent.toml',
        ),
        ConfigProvenanceItemDto(
          key: 'formatters.format_on_edit',
          layer: 'user',
          sourceDetail: '/tmp/agent.toml',
        ),
      ],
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
    if (patch is CodeIntelligencePatch) {
      appliedCodeIntelligencePatches.add(patch);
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

Widget _wrapCard(_FakeCodeIntelligenceGateway gateway) {
  return ProviderScope(
    overrides: <Override>[
      settingsConfigGatewayProvider.overrideWithValue(gateway),
    ],
    child: const MaterialApp(
      home: Scaffold(
        body: SingleChildScrollView(
          child: CodeIntelligenceSettingsCard(),
        ),
      ),
    ),
  );
}

void main() {
  group('CodeIntelligenceSettingsCard (L150.C.3)', () {
    testWidgets(
      'renders CodeIntelligenceSettingsCard with active language servers and formatters from ConfigOverviewDto',
      (WidgetTester tester) async {
        final _FakeCodeIntelligenceGateway gateway =
            _FakeCodeIntelligenceGateway();
        await tester.pumpWidget(_wrapCard(gateway));
        await tester.pumpAndSettle();

        expect(
          find.byKey(CodeIntelligenceSettingsCard.cardKey),
          findsOneWidget,
        );
        expect(
          find.text('Code Intelligence & Formatters'),
          findsOneWidget,
        );
        expect(
          find.byKey(CodeIntelligenceSettingsCard.emptyLspBannerKey),
          findsNothing,
        );

        // Built-in language servers rendered with commands, extensions, and status
        expect(
          find.byKey(const Key('code_intelligence_lsp_row_rust-analyzer')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('code_intelligence_lsp_row_pyright')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('code_intelligence_lsp_row_typescript')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('code_intelligence_lsp_row_gopls')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('code_intelligence_lsp_row_dart')),
          findsOneWidget,
        );
        // Servers whose command matches their ID omit the duplicate subtitle
        expect(find.text('rust-analyzer'), findsOneWidget);
        expect(find.text('gopls'), findsOneWidget);
        expect(find.text('pyright-langserver --stdio'), findsOneWidget);
        expect(find.text('.rs'), findsWidgets);
        expect(find.text('.py'), findsWidgets);
        expect(find.text('.ts'), findsWidgets);
        expect(find.text('.go'), findsWidgets);
        expect(find.text('.dart'), findsWidgets);

        // Built-in formatters rendered
        expect(
          find.byKey(const Key('code_intelligence_formatter_row_rustfmt')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('code_intelligence_formatter_row_ruff')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('code_intelligence_formatter_row_prettier')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('code_intelligence_formatter_row_gofmt')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('code_intelligence_formatter_row_dart')),
          findsOneWidget,
        );
        expect(find.text('rustfmt --edition 2024'), findsOneWidget);
        expect(find.text('dart format'), findsOneWidget);
      },
    );

    testWidgets(
      'toggling format-on-save switch updates [formatters].format_on_edit in config via CodeIntelligencePatch',
      (WidgetTester tester) async {
        final _FakeCodeIntelligenceGateway gateway =
            _FakeCodeIntelligenceGateway();
        await tester.pumpWidget(_wrapCard(gateway));
        await tester.pumpAndSettle();

        final SwitchListTile initialSwitch = tester.widget<SwitchListTile>(
          find.byKey(CodeIntelligenceSettingsCard.formatOnSaveSwitchKey),
        );
        expect(initialSwitch.value, isTrue);

        await tester.tap(
          find.byKey(CodeIntelligenceSettingsCard.formatOnSaveSwitchKey),
        );
        await tester.pumpAndSettle();

        expect(gateway.appliedCodeIntelligencePatches, hasLength(1));
        expect(
          gateway.appliedCodeIntelligencePatches.single.formatOnSave,
          isFalse,
        );
        expect(
          gateway._dto.tomlText,
          contains('[formatters]'),
        );
        expect(
          gateway._dto.tomlText,
          contains('format_on_edit = false'),
        );

        final SwitchListTile updatedSwitch = tester.widget<SwitchListTile>(
          find.byKey(CodeIntelligenceSettingsCard.formatOnSaveSwitchKey),
        );
        expect(updatedSwitch.value, isFalse);
      },
    );

    testWidgets(
      'toggling LSP enabled switch dispatches CodeIntelligencePatch(lspEnabled: false)',
      (WidgetTester tester) async {
        final _FakeCodeIntelligenceGateway gateway =
            _FakeCodeIntelligenceGateway();
        await tester.pumpWidget(_wrapCard(gateway));
        await tester.pumpAndSettle();

        final SwitchListTile lspSwitch = tester.widget<SwitchListTile>(
          find.byKey(CodeIntelligenceSettingsCard.lspEnabledSwitchKey),
        );
        expect(lspSwitch.value, isTrue);

        await tester.tap(
          find.byKey(CodeIntelligenceSettingsCard.lspEnabledSwitchKey),
        );
        await tester.pumpAndSettle();

        expect(gateway.appliedCodeIntelligencePatches, hasLength(1));
        expect(
          gateway.appliedCodeIntelligencePatches.single.lspEnabled,
          isFalse,
        );
        final ConfigOverviewDto snapshot = await gateway.snapshot();
        expect(snapshot.codeIntelligence.lspEnabled, isFalse);
      },
    );

    testWidgets(
      'Gate R: toggling formatOnSave: false updates ConfigCodeIntelligenceDto.formatOnSave to false while preserving user TOML comments',
      (WidgetTester tester) async {
        const String initialTomlWithComments = '''
# Top-level configuration comment
schema_version = 1

# User language server settings
[lsp]
enabled = true # inline comment on lsp.enabled

# User code formatter settings
[formatters]
# Important comment explaining formatting rule
format_on_edit = true # keep this inline comment
''';
        final _FakeCodeIntelligenceGateway gateway =
            _FakeCodeIntelligenceGateway(initialToml: initialTomlWithComments);
        await tester.pumpWidget(_wrapCard(gateway));
        await tester.pumpAndSettle();

        final SwitchListTile initialSwitch = tester.widget<SwitchListTile>(
          find.byKey(CodeIntelligenceSettingsCard.formatOnSaveSwitchKey),
        );
        expect(initialSwitch.value, isTrue);

        await tester.tap(
          find.byKey(CodeIntelligenceSettingsCard.formatOnSaveSwitchKey),
        );
        await tester.pumpAndSettle();

        expect(gateway.appliedCodeIntelligencePatches, hasLength(1));
        expect(
          gateway.appliedCodeIntelligencePatches.single.formatOnSave,
          isFalse,
        );
        final ConfigOverviewDto snapshot = await gateway.snapshot();
        expect(snapshot.codeIntelligence.formatOnSave, isFalse);
        expect(snapshot.codeIntelligence.formatOnEdit, isFalse);

        // Verify user comments are preserved
        expect(
            snapshot.tomlText, contains('# Top-level configuration comment'));
        expect(snapshot.tomlText, contains('# User language server settings'));
        expect(snapshot.tomlText, contains('# inline comment on lsp.enabled'));
        expect(snapshot.tomlText, contains('# User code formatter settings'));
        expect(
          snapshot.tomlText,
          contains('# Important comment explaining formatting rule'),
        );
        expect(
          snapshot.tomlText,
          contains('format_on_edit = false # keep this inline comment'),
        );

        final SwitchListTile updatedSwitch = tester.widget<SwitchListTile>(
          find.byKey(CodeIntelligenceSettingsCard.formatOnSaveSwitchKey),
        );
        expect(updatedSwitch.value, isFalse);
      },
    );

    test('CodeIntelligencePatch validation and structured JSON serialization',
        () {
      const CodeIntelligencePatch both = CodeIntelligencePatch(
        lspEnabled: true,
        formatOnSave: false,
      );
      both.validate();
      expect(
        structuredConfigPatchJson(both),
        equals(<String, Object?>{
          'kind': 'code_intelligence',
          'lsp_enabled': true,
          'format_on_edit': false,
        }),
      );

      const CodeIntelligencePatch lspOnly =
          CodeIntelligencePatch(lspEnabled: false);
      lspOnly.validate();
      expect(
        structuredConfigPatchJson(lspOnly),
        equals(<String, Object?>{
          'kind': 'code_intelligence',
          'lsp_enabled': false,
        }),
      );

      const CodeIntelligencePatch fmtOnly =
          CodeIntelligencePatch(formatOnSave: true);
      fmtOnly.validate();
      expect(
        structuredConfigPatchJson(fmtOnly),
        equals(<String, Object?>{
          'kind': 'code_intelligence',
          'format_on_edit': true,
        }),
      );

      const CodeIntelligencePatch empty = CodeIntelligencePatch();
      expect(() => empty.validate(), throwsArgumentError);
    });

    testWidgets(
      'Gate R: displays "No language servers configured" when LSP servers are removed, and keeps servers visible as Disabled when lsp.enabled = false',
      (WidgetTester tester) async {
        final _FakeCodeIntelligenceGateway gateway =
            _FakeCodeIntelligenceGateway(
          initialToml: 'schema_version = 1\n[lsp]\nservers = {}\n',
        );
        await tester.pumpWidget(_wrapCard(gateway));
        await tester.pumpAndSettle();

        expect(
          find.byKey(CodeIntelligenceSettingsCard.emptyLspBannerKey),
          findsOneWidget,
        );
        expect(find.text('No language servers configured'), findsOneWidget);
        expect(
          find.byKey(const Key('code_intelligence_lsp_row_rust-analyzer')),
          findsNothing,
        );

        // When [lsp] enabled = false with configured servers, servers stay visible with Disabled status chips
        gateway.updateToml('schema_version = 1\n[lsp]\nenabled = false\n');
        await tester.pumpAndSettle();

        expect(
          find.byKey(CodeIntelligenceSettingsCard.emptyLspBannerKey),
          findsNothing,
        );
        expect(
          find.byKey(const Key('code_intelligence_lsp_row_rust-analyzer')),
          findsOneWidget,
        );
        expect(
          find.descendant(
            of: find.byKey(
              CodeIntelligenceSettingsCard.lspStatusChipKey('rust-analyzer'),
            ),
            matching: find.text('Disabled'),
          ),
          findsOneWidget,
        );
      },
    );

    test(
      'ConfigCodeIntelligenceDto.fromToml parses custom LSP servers and per-server disabled flags',
      () {
        const String customToml = '''
schema_version = 1
[lsp.pyright]
disabled = true
[lsp.clangd]
command = "clangd"
args = ["--background-index"]
extensions = ["c", "cpp"]
[formatters]
format_on_edit = false
''';
        final ConfigCodeIntelligenceDto dto =
            ConfigCodeIntelligenceDto.fromToml(customToml);
        expect(dto.lspEnabled, isTrue);
        expect(dto.formatOnEdit, isFalse);

        final ConfigLspServerDto pyright = dto.lspServers
            .firstWhere((ConfigLspServerDto s) => s.id == 'pyright');
        expect(pyright.enabled, isFalse);

        final ConfigLspServerDto clangd = dto.lspServers
            .firstWhere((ConfigLspServerDto s) => s.id == 'clangd');
        expect(clangd.command, 'clangd');
        expect(clangd.args, <String>['--background-index']);
        expect(clangd.extensions, <String>['c', 'cpp']);
        expect(clangd.enabled, isTrue);
      },
    );

    testWidgets(
      'ToolsSettingsPage omits unwired CodeIntelligenceSettingsCard while keeping AgentLoopTunablesCard and WorkspaceInstructionsAndHooksCard',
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

        final _FakeCodeIntelligenceGateway gateway =
            _FakeCodeIntelligenceGateway();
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
          find.text('Code Intelligence & Formatters'),
          findsNothing,
        );
        expect(find.byType(AgentLoopTunablesCard), findsOneWidget);
        expect(
          find.byKey(WorkspaceInstructionsAndHooksCard.cardKey),
          findsOneWidget,
        );
      },
    );
  });
}
