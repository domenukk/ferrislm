import 'dart:convert';

import 'package:ferrislm_app/src/core/services/remote_endpoint_probe.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/settings/models/mcp_server_ui_model.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/mcp_and_tools_config_card.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import '../features/settings/recording_config_gateway.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('McpServerExposureScopeUi & McpServerUiModel unit tests', () {
    test('fromWireName parses all canonical and alias wire strings', () {
      expect(
        McpServerExposureScopeUi.fromWireName('disabled'),
        McpServerExposureScopeUi.disabled,
      );
      expect(
        McpServerExposureScopeUi.fromWireName('off'),
        McpServerExposureScopeUi.disabled,
      );
      expect(
        McpServerExposureScopeUi.fromWireName('unix_socket_only'),
        McpServerExposureScopeUi.unixSocketOnly,
      );
      expect(
        McpServerExposureScopeUi.fromWireName('unix'),
        McpServerExposureScopeUi.unixSocketOnly,
      );
      expect(
        McpServerExposureScopeUi.fromWireName('loopback_only'),
        McpServerExposureScopeUi.loopbackOnly,
      );
      expect(
        McpServerExposureScopeUi.fromWireName('localhost'),
        McpServerExposureScopeUi.loopbackOnly,
      );
      expect(
        McpServerExposureScopeUi.fromWireName('general'),
        McpServerExposureScopeUi.general,
      );
      expect(
        McpServerExposureScopeUi.fromWireName('lan'),
        McpServerExposureScopeUi.general,
      );
    });

    test(
        'fromTomlText and extractAuthTokenFromToml extract exposure scope and auth token from TOML',
        () {
      expect(
        McpServerExposureScopeUi.fromTomlText(''),
        McpServerExposureScopeUi.loopbackOnly,
      );
      expect(McpServerExposureScopeUi.extractAuthTokenFromToml(''), isEmpty);

      const String unixToml =
          '[mcp]\nexpose_builtin_tools_as_server = true\nserver_exposure_scope = "unix_socket_only"\nserver_auth_token = "flm_secret_unix_tok"\n';
      expect(
        McpServerExposureScopeUi.fromTomlText(unixToml),
        McpServerExposureScopeUi.unixSocketOnly,
      );
      expect(
        McpServerExposureScopeUi.extractAuthTokenFromToml(unixToml),
        'flm_secret_unix_tok',
      );

      const String disabledToml =
          '[mcp]\nexpose_builtin_tools_as_server = false\nserver_exposure_scope = "disabled"\n';
      expect(
        McpServerExposureScopeUi.fromTomlText(disabledToml),
        McpServerExposureScopeUi.disabled,
      );
    });

    test(
        'McpServerUiModel.effectiveTools synthesizes tools and applies toolOverrides',
        () {
      const McpServerUiModel fsServer = McpServerUiModel(
        id: 'filesystem',
        enabled: true,
        transportSummary: 'stdio: npx @modelcontextprotocol/server-filesystem',
        toolOverrides: <String, bool>{'write_file': false},
      );
      final List<McpServerToolUiModel> tools = fsServer.effectiveTools;
      expect(tools.length, 3);
      final McpServerToolUiModel readTool =
          tools.firstWhere((McpServerToolUiModel t) => t.name == 'read_file');
      final McpServerToolUiModel writeTool =
          tools.firstWhere((McpServerToolUiModel t) => t.name == 'write_file');
      expect(readTool.enabled, isTrue);
      expect(readTool.isWriteCapable, isFalse);
      expect(readTool.canonicalName, 'mcp__filesystem__read_file');
      expect(writeTool.enabled, isFalse);
      expect(writeTool.isWriteCapable, isTrue);
      expect(writeTool.canonicalName, 'mcp__filesystem__write_file');
    });
  });

  group('McpServersConfigCard interactive widget tests', () {
    testWidgets(
      'exposure scope selector, dedicated auth token, connection probing, tool dive, tool override, and HTTP server auth token all work end-to-end',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 1200);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        String mcpJson = jsonEncode(<String, Object?>{
          'mcpServers': <String, Object?>{
            'filesystem': <String, Object?>{
              'command': 'npx',
              'args': <String>[
                '-y',
                '@modelcontextprotocol/server-filesystem',
                '/workspace',
              ],
            },
            'sqlite': <String, Object?>{
              'url': 'http://127.0.0.1:8080/mcp',
              'auth_token': 'sqlite_bearer_123',
            },
          },
        });
        McpServerExposureScopeUi currentScope =
            McpServerExposureScopeUi.loopbackOnly;
        bool exposeBuiltin = true;
        String? serverAuthToken = 'flm_initial_token_abc';

        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark().copyWith(platform: TargetPlatform.macOS),
            home: Scaffold(
              body: SingleChildScrollView(
                child: StatefulBuilder(
                  builder: (BuildContext context, StateSetter setState) {
                    return McpServersConfigCard(
                      mcpJsonText: mcpJson,
                      exposeBuiltinToolsAsServer: exposeBuiltin,
                      exposureScope: currentScope,
                      serverAuthToken: serverAuthToken,
                      onToggleExposeBuiltinToolsAsServer: (bool val) {
                        setState(() => exposeBuiltin = val);
                      },
                      onExposureScopeChanged: (McpServerExposureScopeUi scope) {
                        setState(() {
                          currentScope = scope;
                          exposeBuiltin =
                              scope != McpServerExposureScopeUi.disabled;
                        });
                      },
                      onServerAuthTokenChanged: (String? tok) {
                        setState(() => serverAuthToken = tok);
                      },
                      mcpServers: const <String, McpServerUiModel>{
                        'filesystem': McpServerUiModel(
                          id: 'filesystem',
                          enabled: true,
                          transportSummary:
                              'stdio: npx -y @modelcontextprotocol/server-filesystem /workspace',
                        ),
                        'sqlite': McpServerUiModel(
                          id: 'sqlite',
                          enabled: true,
                          transportSummary: 'http: http://127.0.0.1:8080/mcp',
                          hasAuthToken: true,
                        ),
                      },
                      onImportMcpJson: (String updated) {
                        setState(() => mcpJson = updated);
                      },
                      onToggleMcpServer: (String id, bool enabled) {},
                      onCallTool: (
                        String serverId,
                        String toolName,
                        String argumentsJson,
                      ) async {
                        return '{"jsonrpc":"2.0","id":7,"result":{"server":"$serverId","tool":"$toolName","args":$argumentsJson}}';
                      },
                    );
                  },
                ),
              ),
            ),
          ),
        );

        addTearDown(() => RemoteEndpointProbe.debugHttpProbeOverride = null);
        addTearDown(
          () => RemoteEndpointProbe.debugExecutableExistsOverride = null,
        );
        RemoteEndpointProbe.debugHttpProbeOverride =
            (_, __, ___) async => const EndpointProbeOutcome(
                  reachable: true,
                  statusCode: 200,
                  latencyMs: 12,
                );
        RemoteEndpointProbe.debugExecutableExistsOverride =
            (String cmd) async => cmd == 'npx';

        // 1. Switch exposure scope between Unix Socket, LAN / General, Off (via switch), and back to Localhost
        await tester.tap(find.text('Unix Socket'));
        await tester.pumpAndSettle();
        expect(currentScope, McpServerExposureScopeUi.unixSocketOnly);
        expect(exposeBuiltin, isTrue);

        await tester.tap(find.text('LAN / General'));
        await tester.pumpAndSettle();
        expect(currentScope, McpServerExposureScopeUi.general);

        await tester.tap(
          find.byKey(const Key('mcp_expose_builtin_tools_switch')),
        );
        await tester.pumpAndSettle();
        expect(currentScope, McpServerExposureScopeUi.disabled);
        expect(exposeBuiltin, isFalse);
        expect(
          find.byKey(const Key('mcp_server_auth_token_panel')),
          findsNothing,
        );

        await tester.tap(
          find.byKey(const Key('mcp_expose_builtin_tools_switch')),
        );
        await tester.pumpAndSettle();
        expect(currentScope, McpServerExposureScopeUi.loopbackOnly);
        expect(exposeBuiltin, isTrue);
        expect(
          find.byKey(const Key('mcp_server_auth_token_panel')),
          findsOneWidget,
        );

        // 2. Rotate MCP Server Auth Token and verify callback receives new token
        await tester
            .tap(find.byKey(const Key('mcp_server_generate_token_btn')));
        await tester.pumpAndSettle();
        expect(serverAuthToken, isNotNull);
        expect(serverAuthToken, startsWith('flm_mcp_tok_'));

        // 3. Probe individual server (`sqlite`) and then all servers
        await tester.tap(find.byKey(const Key('mcp_server_check_sqlite')));
        await tester.pumpAndSettle();
        expect(
          find.descendant(
            of: find.byKey(const Key('mcp_server_status_sqlite')),
            matching: find.textContaining('Connected ·'),
          ),
          findsOneWidget,
        );

        await tester.tap(find.byKey(const Key('mcp_check_all_servers_btn')));
        await tester.pumpAndSettle();
        expect(find.textContaining('Connected ·'), findsNWidgets(2));

        // 4. Clicking `Check` on `sqlite` auto-expands its tools drawer; verify collapse and re-expand
        expect(
          find.byKey(const Key('mcp_server_tools_panel_sqlite')),
          findsOneWidget,
        );
        await tester
            .tap(find.byKey(const Key('mcp_server_expand_tools_sqlite')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('mcp_server_tools_panel_sqlite')),
          findsNothing,
        );
        await tester
            .tap(find.byKey(const Key('mcp_server_expand_tools_sqlite')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('mcp_server_tools_panel_sqlite')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('mcp_server_tool_row_sqlite_read_query')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('mcp_server_tool_row_sqlite_write_query')),
          findsOneWidget,
        );

        // 5. Open Schema & Test Call inspector for `sqlite` -> `read_query` and run test call
        await tester.tap(
          find.byKey(const Key('mcp_server_tool_inspect_sqlite_read_query')),
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('mcp_tool_inspector_dialog_sqlite_read_query')),
          findsOneWidget,
        );
        expect(find.textContaining('SELECT'), findsWidgets);

        await tester.enterText(
          find.byKey(const Key('mcp_tool_test_args_field')),
          '{"query": "SELECT sqlite_version();"}',
        );
        await tester.tap(find.byKey(const Key('mcp_tool_run_test_call_btn')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('mcp_tool_test_result_box')),
          findsOneWidget,
        );
        expect(
          find.textContaining('SELECT sqlite_version();'),
          findsWidgets,
        );
        await tester.tap(find.text('Close'));
        await tester.pumpAndSettle();

        // 6. Add a new HTTP MCP server with an auth_token and verify it is persisted in mcpJson
        await tester.tap(find.byKey(const Key('add_mcp_server_btn')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('add_mcp_server_id_field')),
          'remote_search',
        );
        await tester.tap(find.text('HTTP / SSE URL'));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('add_mcp_server_endpoint_field')),
          'http://127.0.0.1:9100/mcp',
        );
        await tester.enterText(
          find.byKey(const Key('add_mcp_server_auth_token_field')),
          'bearer_remote_search_tok_777',
        );
        await tester.tap(find.byKey(const Key('add_mcp_server_confirm_btn')));
        await tester.pumpAndSettle();

        final Map<String, dynamic> parsedJson =
            jsonDecode(mcpJson) as Map<String, dynamic>;
        final Map<String, dynamic> servers =
            parsedJson['mcpServers'] as Map<String, dynamic>;
        expect(servers.containsKey('remote_search'), isTrue);
        final Map<String, dynamic> remoteSearch =
            servers['remote_search'] as Map<String, dynamic>;
        expect(remoteSearch['url'], 'http://127.0.0.1:9100/mcp');
        expect(remoteSearch['auth_token'], 'bearer_remote_search_tok_777');
      },
    );

    test(
      'ConfigProjectionNotifier persists setMcpServerExposureScope, setMcpServerAuthToken, addMcpServer, and removeMcpServer via SettingsConfigGateway',
      () async {
        final RecordingConfigGateway gateway = RecordingConfigGateway(
          current: baseConfigDto,
        );
        final ConfigProjectionNotifier notifier = ConfigProjectionNotifier(
          gateway: gateway,
        );
        addTearDown(notifier.dispose);
        addTearDown(gateway.external.close);
        await notifier.initialLoad;

        await notifier.setMcpServerExposureScope(
          McpServerExposureScopeUi.unixSocketOnly,
        );
        expect(gateway.applied.last, isA<McpServerExposureScopePatch>());
        expect(
          (gateway.applied.last as McpServerExposureScopePatch).scope,
          McpServerExposureScopeUi.unixSocketOnly,
        );
        expect(
          notifier.state.mcpServerExposureScope,
          McpServerExposureScopeUi.unixSocketOnly,
        );
        expect(notifier.state.exposeBuiltinToolsAsServer, isTrue);

        await notifier.setMcpServerAuthToken('flm_persisted_tok_999');
        expect(gateway.applied.last, isA<McpServerAuthTokenPatch>());
        expect(
          (gateway.applied.last as McpServerAuthTokenPatch).token,
          'flm_persisted_tok_999',
        );
        expect(notifier.state.mcpServerAuthToken, 'flm_persisted_tok_999');

        await notifier.addMcpServer(
          id: 'ghidra_mcp',
          transport: 'http',
          endpoint: 'http://127.0.0.1:8645/mcp',
          authToken: 'ghidra_secret_123',
        );
        expect(gateway.applied.last, isA<ImportMcpJsonPatch>());
        expect(notifier.state.mcpJsonText, contains('ghidra_mcp'));
        expect(notifier.state.mcpJsonText, contains('ghidra_secret_123'));

        await notifier.removeMcpServer('ghidra_mcp');
        expect(gateway.applied.last, isA<ImportMcpJsonPatch>());
        expect(notifier.state.mcpJsonText, isNot(contains('ghidra_mcp')));
      },
    );

    testWidgets(
      'McpServersConfigCard invokes async onProbeServer and onCallTool callbacks when provided',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 1000);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final List<String> probedServerIds = <String>[];
        String? calledToolKey;
        String? calledArgsJson;

        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark().copyWith(platform: TargetPlatform.macOS),
            home: Scaffold(
              body: SingleChildScrollView(
                child: McpServersConfigCard(
                  mcpJsonText:
                      '{"mcpServers":{"custom":{"url":"http://127.0.0.1:9999/mcp"}}}',
                  mcpServers: const <String, McpServerUiModel>{
                    'custom': McpServerUiModel(
                      id: 'custom',
                      enabled: true,
                      transportSummary: 'http: http://127.0.0.1:9999/mcp',
                    ),
                  },
                  onImportMcpJson: (_) {},
                  onToggleMcpServer: (_, __) {},
                  onProbeServer: (String serverId) async {
                    probedServerIds.add(serverId);
                    return const McpServerUiModel(
                      id: 'custom',
                      enabled: true,
                      transportSummary: 'http: http://127.0.0.1:9999/mcp',
                      connectionState: McpConnectionState.connected,
                      latencyMs: 3,
                      protocolVersion: '2024-11-05',
                      discoveredTools: <McpServerToolUiModel>[
                        McpServerToolUiModel(
                          name: 'live_discovered_tool',
                          canonicalName: 'mcp__custom__live_discovered_tool',
                          description:
                              'Live discovered tool from onProbeServer',
                          requiredParams: <String>['target'],
                          inputSchemaJson:
                              '{"type":"object","properties":{"target":{"type":"string"}}}',
                        ),
                      ],
                    );
                  },
                  onCallTool: (
                    String serverId,
                    String toolName,
                    String argumentsJson,
                  ) async {
                    calledToolKey = '$serverId::$toolName';
                    calledArgsJson = argumentsJson;
                    return '{"jsonrpc":"2.0","id":42,"result":{"content":[{"type":"text","text":"LIVE_CALLBACK_OK"}]}}';
                  },
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('mcp_server_check_custom')));
        await tester.pumpAndSettle();
        expect(probedServerIds, <String>['custom']);
        expect(find.textContaining('Connected · 3 ms'), findsOneWidget);
        expect(
          find.byKey(
              const Key('mcp_server_tool_row_custom_live_discovered_tool')),
          findsOneWidget,
        );

        await tester.tap(
          find.byKey(
              const Key('mcp_server_tool_inspect_custom_live_discovered_tool')),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('mcp_tool_run_test_call_btn')));
        await tester.pumpAndSettle();

        expect(calledToolKey, 'custom::live_discovered_tool');
        expect(calledArgsJson, contains('target'));
        expect(find.textContaining('LIVE_CALLBACK_OK'), findsOneWidget);

        await tester.tap(find.text('Close'));
        await tester.pumpAndSettle();
      },
    );

    testWidgets(
      'hides Unix Socket & Local Stdio on Android, collapses Protocol Templates, and omits fabricated tool output when onCallTool is null',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 1000);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);
        addTearDown(() => RemoteEndpointProbe.debugHttpProbeOverride = null);
        RemoteEndpointProbe.debugHttpProbeOverride =
            (_, __, ___) async => const EndpointProbeOutcome(
                  reachable: true,
                  statusCode: 200,
                  latencyMs: 8,
                );

        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark().copyWith(platform: TargetPlatform.android),
            home: Scaffold(
              body: SingleChildScrollView(
                child: McpServersConfigCard(
                  mcpJsonText:
                      '{"mcpServers":{"sqlite":{"url":"http://127.0.0.1:8080/mcp"}}}',
                  exposeBuiltinToolsAsServer: true,
                  exposureScope: McpServerExposureScopeUi.loopbackOnly,
                  mcpServers: const <String, McpServerUiModel>{
                    'sqlite': McpServerUiModel(
                      id: 'sqlite',
                      enabled: true,
                      transportSummary: 'http: http://127.0.0.1:8080/mcp',
                    ),
                  },
                  onImportMcpJson: (_) {},
                  onToggleMcpServer: (_, __) {},
                ),
              ),
            ),
          ),
        );

        expect(find.text('Unix Socket'), findsNothing);
        expect(find.text('Protocol Templates'), findsOneWidget);
        expect(find.text('Local Stdio Tool Server'), findsNothing);

        await tester.tap(find.text('Protocol Templates'));
        await tester.pumpAndSettle();
        expect(find.text('Local Stdio Tool Server'), findsNothing);

        final Finder checkSqliteBtn =
            find.byKey(const Key('mcp_server_check_sqlite'));
        await tester.ensureVisible(checkSqliteBtn);
        await tester.pumpAndSettle();
        await tester.tap(checkSqliteBtn);
        await tester.pumpAndSettle();

        final Finder inspectReadQueryBtn = find.byKey(
          const Key('mcp_server_tool_inspect_sqlite_read_query'),
        );
        await tester.ensureVisible(inspectReadQueryBtn);
        await tester.pumpAndSettle();
        await tester.tap(inspectReadQueryBtn);
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('mcp_tool_inspector_dialog_sqlite_read_query')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('mcp_tool_run_test_call_btn')),
          findsNothing,
        );
        expect(find.byKey(const Key('mcp_tool_test_result_box')), findsNothing);

        await tester.tap(find.text('Close'));
        await tester.pumpAndSettle();
      },
    );
  });
}
