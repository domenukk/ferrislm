import '../support/test_fonts.dart';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/services/remote_endpoint_probe.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench/file_history_panel.dart';
import 'package:ferrislm_app/src/features/settings/models/mcp_server_ui_model.dart';
import 'package:ferrislm_app/src/features/settings/presentation/mcp_and_tools_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/embedded_server_card.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _fallbackOutDir = '/tmp/ferrislm/l129_screenshots';

Future<void> _loadTestFonts() => loadRealTestFonts();

Future<void> _captureBoundaryPng(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String fileName,
) async {
  await tester.pumpAndSettle();
  await tester.runAsync(() async {
    final RenderRepaintBoundary boundary = boundaryKey.currentContext!
        .findRenderObject()! as RenderRepaintBoundary;
    final ui.Image image = await boundary.toImage(pixelRatio: 1.5);
    final ByteData? byteData = await image.toByteData(
      format: ui.ImageByteFormat.png,
    );
    image.dispose();
    expect(byteData, isNotNull);
    final Uint8List pngBytes = byteData!.buffer.asUint8List();
    final Set<String> dirs = <String>{
      _fallbackOutDir,
      if (Platform.environment['FLM_SCREENSHOT_DIR'] != null &&
          Platform.environment['FLM_SCREENSHOT_DIR']!.isNotEmpty)
        Platform.environment['FLM_SCREENSHOT_DIR']!,
    };
    for (final String dirPath in dirs) {
      final File outFile = File('$dirPath/$fileName');
      await outFile.parent.create(recursive: true);
      await outFile.writeAsBytes(pngBytes, flush: true);
    }
  });
}

void main() {
  testWidgets(
    'McpServersConfigCard (exposure scopes, auth token, connection probe, tool dive & test call), EmbeddedServerCard, and FileHistoryAndInfoPanel render & capture screenshots',
    (WidgetTester tester) async {
      await _loadTestFonts();
      tester.view.physicalSize = const Size(1280, 1280);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);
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

      final GlobalKey boundaryKey = GlobalKey();
      String latestMcpJson =
          '{"mcpServers":{"filesystem":{"command":"npx","args":["-y","@modelcontextprotocol/server-filesystem","/workspace"]},"sqlite":{"url":"http://127.0.0.1:8080/mcp","auth_token":"tok_sqlite_dev"}}}';
      bool exposeToolsAsMcpServer = true;
      McpServerExposureScopeUi exposureScope =
          McpServerExposureScopeUi.loopbackOnly;
      String mcpAuthToken = 'flm_mcp_local_secret_9a8f2c';

      await tester.pumpWidget(
        ProviderScope(
          child: RepaintBoundary(
            key: boundaryKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark().copyWith(platform: TargetPlatform.macOS),
              home: Scaffold(
                body: SingleChildScrollView(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: <Widget>[
                      StatefulBuilder(
                        builder: (
                          BuildContext context,
                          StateSetter setLocalState,
                        ) {
                          return McpServersConfigCard(
                            mcpJsonText: latestMcpJson,
                            exposeBuiltinToolsAsServer: exposeToolsAsMcpServer,
                            exposureScope: exposureScope,
                            serverAuthToken: mcpAuthToken,
                            onToggleExposeBuiltinToolsAsServer: (bool val) {
                              setLocalState(() => exposeToolsAsMcpServer = val);
                            },
                            onExposureScopeChanged: (
                              McpServerExposureScopeUi nextScope,
                            ) {
                              setLocalState(() {
                                exposureScope = nextScope;
                                exposeToolsAsMcpServer = nextScope !=
                                    McpServerExposureScopeUi.disabled;
                              });
                            },
                            onServerAuthTokenChanged: (String? nextToken) {
                              setLocalState(
                                  () => mcpAuthToken = nextToken ?? '');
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
                                transportSummary:
                                    'http: http://127.0.0.1:8080/mcp',
                                hasAuthToken: true,
                              ),
                            },
                            onImportMcpJson: (String updated) {
                              setLocalState(() => latestMcpJson = updated);
                            },
                            onToggleMcpServer: (String id, bool enabled) {},
                            onCallTool: (
                              String serverId,
                              String toolName,
                              String argumentsJson,
                            ) async {
                              return '{"jsonrpc":"2.0","id":1,"result":{"server":"$serverId","tool":"$toolName","args":$argumentsJson}}';
                            },
                          );
                        },
                      ),
                      const SizedBox(height: 12),
                      const EmbeddedServerCard(),
                    ],
                  ),
                ),
              ),
            ),
          ),
        ),
      );

      expect(
        find.byKey(const Key('mcp_expose_builtin_tools_switch')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('mcp_exposure_scope_selector')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('mcp_server_require_token_switch')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('mcp_server_auth_token_field')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('mcp_check_all_servers_btn')),
        findsOneWidget,
      );
      expect(find.byKey(const Key('add_mcp_server_btn')), findsOneWidget);
      expect(
        find.byKey(const Key('mcp_server_remove_sqlite')),
        findsOneWidget,
      );

      // Probe all MCP servers and expand the `filesystem` server tools panel
      await tester.tap(find.byKey(const Key('mcp_check_all_servers_btn')));
      await tester.pumpAndSettle();
      expect(find.textContaining('Connected ·'), findsNWidgets(2));

      await tester
          .tap(find.byKey(const Key('mcp_server_expand_tools_filesystem')));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('mcp_server_tools_panel_filesystem')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('mcp_server_tool_row_filesystem_read_file')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('mcp_server_tool_row_filesystem_write_file')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('mcp_server_tool_row_filesystem_list_directory')),
        findsOneWidget,
      );

      await _captureBoundaryPng(
        tester,
        boundaryKey,
        'settings_mcp_and_embedded_server_desktop.png',
      );

      // Open the Schema & Test Call inspector for `mcp__filesystem__read_file`
      await tester.tap(
        find.byKey(const Key('mcp_server_tool_inspect_filesystem_read_file')),
      );
      await tester.pumpAndSettle();
      expect(
          find.byKey(
              const Key('mcp_tool_inspector_dialog_filesystem_read_file')),
          findsOneWidget);

      await tester.tap(find.byKey(const Key('mcp_tool_run_test_call_btn')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('mcp_tool_test_result_box')), findsOneWidget);

      await _captureBoundaryPng(
        tester,
        boundaryKey,
        'mcp_tool_schema_and_test_call_dialog.png',
      );

      await tester.tap(find.text('Close'));
      await tester.pumpAndSettle();

      // Toggle a tool override inside the `filesystem` server and verify it persists to `mcp.json`
      await tester.tap(
        find.byKey(const Key('mcp_server_tool_switch_filesystem_write_file')),
      );
      await tester.pumpAndSettle();
      expect(latestMcpJson, contains('"tool_overrides"'));
      expect(latestMcpJson, contains('"write_file": false'));

      // Open the "+ Add MCP Server" dialog, switch to HTTP transport to show optional Auth Token, capture screenshot, and confirm adding
      await tester.tap(find.byKey(const Key('add_mcp_server_btn')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('add_mcp_server_dialog')), findsOneWidget);

      await _captureBoundaryPng(
        tester,
        boundaryKey,
        'add_mcp_server_dialog_desktop.png',
      );

      await tester.enterText(
        find.byKey(const Key('add_mcp_server_id_field')),
        'code_index',
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('add_mcp_server_confirm_btn')));
      await tester.pumpAndSettle();
      expect(latestMcpJson, contains('"code_index"'));
      expect(latestMcpJson, contains('"mcp-server-filesystem"'));

      // Verify 1-click MCP server removal
      await tester.tap(find.byKey(const Key('mcp_server_remove_sqlite')));
      await tester.pumpAndSettle();
      expect(latestMcpJson, isNot(contains('"sqlite"')));

      // Now render Android Mobile viewport (430x1260) for EmbeddedServerCard + JJ FileHistoryAndInfoPanel
      tester.view.physicalSize = const Size(430, 1260);
      final GlobalKey mobileBoundaryKey = GlobalKey();
      final ProjectFileItem sampleFile = ProjectFileItem(
        path: 'crates/flm-agent/src/mcp/server.rs',
        name: 'server.rs',
        isDirectory: false,
        sizeBytes: 4120,
        createdAtMs: 1758800000000,
        modifiedAtMs: 1758810000000,
        isModifiedByAi: true,
        isPinned: true,
        mimeType: 'text/x-rust',
        content: 'pub struct McpServerAdapter { ... }\n',
        history: const <FileRevisionEntry>[
          FileRevisionEntry(
            version: 2,
            timestampMs: 1758810000000,
            author: WorkspaceRevisionAuthor.aiAgent,
            summary:
                'Exclude Permission::Dangerous (shell) from MCP tools/list & carry ConversationId',
            sizeBytes: 4120,
            linesAdded: 24,
            linesRemoved: 5,
            contentSnapshot: 'pub struct McpServerAdapter { ... }\n',
            jjChangeId: 'kmpqzvwx',
            jjCommitId: '9f4a2c1e',
            jjOperationId: '41e8b03d',
          ),
          FileRevisionEntry(
            version: 1,
            timestampMs: 1758805000000,
            author: WorkspaceRevisionAuthor.pythonScript,
            summary: 'PyVFS script audit of MCP tool schemas',
            sizeBytes: 3890,
            linesAdded: 18,
            linesRemoved: 2,
            contentSnapshot: '// v1 snapshot\n',
            jjChangeId: 'rstlnjhg',
            jjCommitId: '3b7e110a',
            jjOperationId: '12c904fa',
          ),
        ],
      );

      await tester.pumpWidget(
        ProviderScope(
          child: RepaintBoundary(
            key: mobileBoundaryKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark().copyWith(platform: TargetPlatform.android),
              home: Scaffold(
                body: Padding(
                  padding: const EdgeInsets.all(10),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: <Widget>[
                      const EmbeddedServerCard(),
                      const Divider(height: 16),
                      Expanded(
                        child: FileHistoryAndInfoPanel(item: sampleFile),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        ),
      );

      expect(
        find.byKey(const Key('file_revision_jj_lineage_v2')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('file_revision_jj_lineage_v1')),
        findsOneWidget,
      );
      expect(
        find.textContaining(
          'jj change:kmpqzvwx · commit:9f4a2c1e · op:41e8b03d',
        ),
        findsOneWidget,
      );

      await _captureBoundaryPng(
        tester,
        mobileBoundaryKey,
        'android_embedded_server_and_jj_history.png',
      );
    },
  );
}
