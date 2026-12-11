import 'package:ferrislm_app/src/core/services/remote_endpoint_probe.dart';
import 'package:ferrislm_app/src/features/composer/models/slash_command_descriptors_generated.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/models/mcp_server_ui_model.dart';
import 'package:ferrislm_app/src/features/settings/presentation/mcp_and_tools_config_card.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'recording_config_gateway.dart';

/// Server list Rust produces for [_sampleMcpJson] (`ConfigPatch::ImportMcpJson`).
const List<ConfigMcpServerEntryDto> _importedServers =
    <ConfigMcpServerEntryDto>[
  ConfigMcpServerEntryDto(
    id: 'sqlite',
    enabled: true,
    transportSummary: 'stdio: uvx',
  ),
  ConfigMcpServerEntryDto(
    id: 'remote-docs',
    enabled: false,
    transportSummary: 'http: https://mcp.example.com/sse',
  ),
];

const String _sampleMcpJson = '''
{
  "mcpServers": {
    "sqlite": {
      "command": "uvx",
      "args": ["mcp-server-sqlite", "--db-path", "test.db"]
    },
    "remote-docs": {
      "url": "https://mcp.example.com/sse",
      "disabled": true
    }
  }
}
''';

/// Stands in for Rust's `ImportMcpJson` handling; everything else uses the common reducer.
ConfigOverviewDto _reduce(ConfigOverviewDto dto, SettingsPatch patch) {
  if (patch case ImportMcpJsonPatch(:final json)) {
    return copyDto(dto, mcpJsonText: json, mcpServers: _importedServers);
  }
  return RecordingConfigGateway.reduceCommonPatches(dto, patch);
}

void main() {
  late RecordingConfigGateway gateway;
  late ProviderContainer container;

  setUp(() {
    gateway = RecordingConfigGateway(current: baseConfigDto, reduce: _reduce);
    container = ProviderContainer(
      overrides: <Override>[
        settingsConfigGatewayProvider.overrideWithValue(gateway),
      ],
    );
    addTearDown(container.dispose);
  });

  tearDown(() async {
    await gateway.external.close();
  });

  group('MCP & Agent Self-Config Single Source of Truth', () {
    test(
      'importMcpJson, toggleMcpServer, toggleTool and setAllowAgentConfigEdit '
      'round-trip through config_apply and project the Rust reply',
      () async {
        final ConfigProjectionNotifier notifier = container.read(
          settingsProvider.notifier,
        );
        await notifier.initialLoad;

        await notifier.importMcpJson(_sampleMcpJson);

        var state = container.read(settingsProvider);
        expect(gateway.applied.last, isA<ImportMcpJsonPatch>());
        expect(state.mcpServers.length, 2);
        expect(state.mcpServers['sqlite']?.enabled, isTrue);
        expect(state.mcpServers['sqlite']?.transportSummary, 'stdio: uvx');
        expect(state.mcpServers['remote-docs']?.enabled, isFalse);
        expect(state.mcpJsonText, contains('sqlite'));

        await notifier.toggleMcpServer('sqlite', false);
        state = container.read(settingsProvider);
        expect(gateway.applied.last, isA<McpServerEnabledPatch>());
        expect(state.mcpServers['sqlite']?.enabled, isFalse);

        await notifier.setAllowAgentConfigEdit(true);
        await notifier.toggleTool('shell', false);

        state = container.read(settingsProvider);
        expect(state.allowAgentConfigEdit, isTrue);
        expect(state.enabledTools['shell'], isFalse);
        expect(
          gateway.current.allowAgentConfigEdit,
          isTrue,
          reason: 'the change reached the store',
        );
      },
    );

    testWidgets(
      'McpServersConfigCard and AgentToolsConfigCard render and handle user toggles',
      (WidgetTester tester) async {
        final ConfigProjectionNotifier notifier = container.read(
          settingsProvider.notifier,
        );
        await notifier.initialLoad;
        await notifier.importMcpJson(_sampleMcpJson);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: Consumer(
                    builder: (context, ref, _) {
                      final state = ref.watch(settingsProvider);
                      final n = ref.read(settingsProvider.notifier);
                      return Column(
                        children: [
                          McpServersConfigCard(
                            mcpJsonText: state.mcpJsonText,
                            mcpServers: state.mcpServers,
                            onImportMcpJson: n.importMcpJson,
                            onToggleMcpServer: n.toggleMcpServer,
                          ),
                          AgentToolsConfigCard(
                            allowAgentConfigEdit: state.allowAgentConfigEdit,
                            enabledTools: state.enabledTools,
                            pythonToolsSandbox: state.pythonToolsSandbox,
                            onToggleAllowAgentConfigEdit:
                                n.setAllowAgentConfigEdit,
                            onToggleTool: n.toggleTool,
                            onTogglePythonTool: n.togglePythonTool,
                            onTogglePythonEnableRequests:
                                n.togglePythonEnableRequests,
                            onTogglePythonEnableVfs: n.togglePythonEnableVfs,
                          ),
                        ],
                      );
                    },
                  ),
                ),
              ),
            ),
          ),
        );

        expect(find.text('sqlite'), findsOneWidget);
        expect(
          find.byKey(const Key('allow_agent_config_edit_switch')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('agent_locked_keys_security_banner')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('python_enable_requests_switch')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('python_enable_vfs_switch')),
          findsOneWidget,
        );

        final allowEditSwitch = find.byKey(
          const Key('allow_agent_config_edit_switch'),
        );
        await tester.ensureVisible(allowEditSwitch);
        await tester.pumpAndSettle();
        await tester.tap(allowEditSwitch);
        await tester.pumpAndSettle();

        expect(container.read(settingsProvider).allowAgentConfigEdit, isTrue);
        expect(gateway.applied.last, isA<AllowAgentConfigEditPatch>());
        expect(find.text('2 / 2 enabled'), findsOneWidget);
        expect(
          find.text(
            'Run local shell commands (governed by Security & Policy gate)',
          ),
          findsOneWidget,
        );

        // Unwired per-tool python_enabled_tools expansion is hidden while
        // Python requests & virtual filesystem toggles stay active.
        expect(
          find.byKey(const Key('python_per_tool_scope_expansion')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('python_tool_enable_switch_shell')),
          findsNothing,
        );

        final calcSwitch = find.descendant(
          of: find.byKey(const Key('tool_enable_switch_calculator')),
          matching: find.byType(Switch),
        );
        await tester.ensureVisible(calcSwitch);
        await tester.pumpAndSettle();
        await tester.tap(calcSwitch);
        await tester.pumpAndSettle();

        expect(
          container.read(settingsProvider).enabledTools['calculator'],
          isFalse,
        );
        expect(find.text('1 / 2 enabled', skipOffstage: false), findsOneWidget);
      },
    );

    testWidgets(
      'All built-in tools have visible descriptions, agent switches, hidden unwired per-tool Python expansion, and 1-click redundant tool pruning',
      (WidgetTester tester) async {
        for (final entry in GeneratedBuiltinTools.all) {
          final desc = BuiltInToolDescriptor.resolve(entry.wireName);
          expect(
            desc.subtitle.trim(),
            isNotEmpty,
            reason: 'Tool ${entry.wireName} must have a visible description',
          );
          expect(
            desc.displayName.trim(),
            isNotEmpty,
            reason: 'Tool ${entry.wireName} must have a display name',
          );
        }

        final Map<String, bool> agentMap = <String, bool>{
          'calculator': true,
          'clock': true,
          'find_files': true,
          'vcs_status': true,
        };
        final Map<String, bool> pythonMap = <String, bool>{
          'calculator': true,
          'clock': true,
          'find_files': true,
          'vcs_status': true,
        };

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: StatefulBuilder(
                builder: (BuildContext ctx, StateSetter setState) {
                  return SingleChildScrollView(
                    child: AgentToolsConfigCard(
                      allowAgentConfigEdit: false,
                      enabledTools: agentMap,
                      pythonToolsSandbox: PythonToolsSandboxConfig(
                        pythonEnabledTools: pythonMap,
                      ),
                      onToggleAllowAgentConfigEdit: (_) {},
                      onToggleTool: (String name, bool val) {
                        setState(() => agentMap[name] = val);
                      },
                      onTogglePythonTool: (String name, bool val) {
                        setState(() => pythonMap[name] = val);
                      },
                      onTogglePythonEnableRequests: (_) {},
                      onTogglePythonEnableVfs: (_) {},
                    ),
                  );
                },
              ),
            ),
          ),
        );

        expect(
          find.byKey(const Key('python_per_tool_scope_expansion')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('python_enable_requests_switch')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('python_enable_vfs_switch')),
          findsOneWidget,
        );

        for (final String tool in agentMap.keys) {
          expect(
            find.byKey(Key('tool_description_$tool')),
            findsOneWidget,
            reason: 'Description widget must be rendered for $tool',
          );
          expect(
            find.byKey(Key('tool_enable_switch_$tool')),
            findsOneWidget,
            reason: 'Agent switch must be rendered for $tool',
          );
          expect(
            find.byKey(Key('python_tool_enable_switch_$tool')),
            findsNothing,
            reason: 'Unwired per-tool Python switch must stay hidden for $tool',
          );
        }

        final pruneBtn =
            find.byKey(const Key('prune_redundant_agent_tools_button'));
        await tester.ensureVisible(pruneBtn);
        await tester.tap(pruneBtn);
        await tester.pumpAndSettle();

        expect(agentMap['calculator'], isFalse);
        expect(pythonMap['calculator'], isTrue);
        expect(agentMap['clock'], isFalse);
        expect(pythonMap['clock'], isTrue);
        expect(agentMap['find_files'], isTrue);
        expect(agentMap['vcs_status'], isTrue);
      },
    );

    testWidgets(
      'Protocol Templates collapse in ExpansionTile, desktop exposes Unix Socket & Stdio while Android hides both, and OAuth presets probe honestly',
      (WidgetTester tester) async {
        addTearDown(() => RemoteEndpointProbe.debugHttpProbeOverride = null);
        RemoteEndpointProbe.debugHttpProbeOverride =
            (_, __, ___) async => const EndpointProbeOutcome(
                  reachable: false,
                  errorMessage: 'Unreachable host',
                );

        final Map<String, McpServerUiModel> servers =
            <String, McpServerUiModel>{};
        String mcpJson = '{"mcpServers": {}}';

        Widget buildCardForPlatform(TargetPlatform platform) {
          return MaterialApp(
            theme: ThemeData(platform: platform),
            home: Scaffold(
              body: StatefulBuilder(
                builder: (BuildContext ctx, StateSetter setState) {
                  return SingleChildScrollView(
                    child: McpServersConfigCard(
                      mcpJsonText: mcpJson,
                      mcpServers: servers,
                      onImportMcpJson: (String nextJson) {
                        setState(() => mcpJson = nextJson);
                      },
                      onToggleMcpServer: (_, __) {},
                    ),
                  );
                },
              ),
            ),
          );
        }

        // 1. Android hides Unix Socket scope & Local Stdio template.
        await tester.pumpWidget(buildCardForPlatform(TargetPlatform.android));
        await tester.pumpAndSettle();

        expect(
          find.text(McpServerExposureScopeUi.unixSocketOnly.label),
          findsNothing,
        );
        expect(
          find.text(McpServerExposureScopeUi.loopbackOnly.label),
          findsOneWidget,
        );

        // Protocol Templates start collapsed inside an ExpansionTile.
        expect(find.text(McpOAuthPresetsBar.barTitle), findsOneWidget);
        expect(
          find.byKey(
            McpOAuthPresetsBar.presetChipKey(McpOAuthPreset.streamableHttp),
          ),
          findsNothing,
        );
        await tester.tap(find.text(McpOAuthPresetsBar.barTitle));
        await tester.pumpAndSettle();

        expect(
          find.byKey(
            McpOAuthPresetsBar.presetChipKey(McpOAuthPreset.localStdio),
          ),
          findsNothing,
        );
        expect(
          find.byKey(
            McpOAuthPresetsBar.presetChipKey(McpOAuthPreset.streamableHttp),
          ),
          findsOneWidget,
        );

        // 2. Desktop (macOS) exposes Unix Socket scope and all 4 protocol templates (including Stdio).
        await tester.pumpWidget(const SizedBox.shrink());
        await tester.pumpWidget(buildCardForPlatform(TargetPlatform.macOS));
        await tester.pumpAndSettle();

        expect(
          find.text(McpServerExposureScopeUi.unixSocketOnly.label),
          findsOneWidget,
        );
        await tester.ensureVisible(find.text(McpOAuthPresetsBar.barTitle));
        await tester.tap(find.text(McpOAuthPresetsBar.barTitle));
        await tester.pumpAndSettle();
        for (final McpOAuthPreset preset in McpOAuthPreset.values) {
          expect(
            find.byKey(McpOAuthPresetsBar.presetChipKey(preset)),
            findsOneWidget,
          );
          expect(find.text(preset.displayName), findsOneWidget);
        }

        // Select Authenticated Bearer API preset -> starts as Needs Auth, NOT Connected / Token Auth.
        final Finder bearerChip = find.byKey(
          McpOAuthPresetsBar.presetChipKey(
            McpOAuthPreset.authenticatedBearerApi,
          ),
        );
        await tester.ensureVisible(bearerChip);
        await tester.tap(bearerChip);
        await tester.pumpAndSettle();

        expect(find.text('Needs Auth'), findsOneWidget);
        expect(
          find.byKey(
            const Key('mcp_server_auth_badge_authenticated_bearer_api'),
          ),
          findsNothing,
        );
        expect(find.textContaining('Connected'), findsNothing);

        // Select Streamable HTTP preset and tap Check while unreachable -> reports honest error, never Connected.
        final Finder httpChip = find.byKey(
          McpOAuthPresetsBar.presetChipKey(McpOAuthPreset.streamableHttp),
        );
        await tester.ensureVisible(httpChip);
        await tester.tap(httpChip);
        await tester.pumpAndSettle();

        final Finder checkHttpBtn = find.byKey(
          const Key('mcp_server_check_remote_http_mcp'),
        );
        await tester.ensureVisible(checkHttpBtn);
        await tester.tap(checkHttpBtn);
        await tester.pumpAndSettle();

        expect(find.text('Unreachable host'), findsOneWidget);
        expect(find.textContaining('Connected'), findsNothing);
      },
    );
  });
}
