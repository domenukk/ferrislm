import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/settings/data/python_tools_sandbox_policy.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/models/mcp_server_ui_model.dart';
import 'package:ferrislm_app/src/features/settings/presentation/mcp_and_tools_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/code_intelligence_settings_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/workspace_instructions_and_hooks_card.dart';
import 'package:ferrislm_app/src/rust/api/config.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _kAuditDir = '/tmp/ferrislm_visual_audit';

Future<void> _loadRealFonts() async {
  TestWidgetsFlutterBinding.ensureInitialized();
  final File regularFile = File(
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
  );
  final File boldFile = File(
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
  );
  final File monoFile = File(
    '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
  );
  if (!regularFile.existsSync()) {
    return;
  }
  final ByteData regularBytes = ByteData.sublistView(
    await regularFile.readAsBytes(),
  );
  final ByteData boldBytes = boldFile.existsSync()
      ? ByteData.sublistView(await boldFile.readAsBytes())
      : regularBytes;
  final ByteData monoBytes = monoFile.existsSync()
      ? ByteData.sublistView(await monoFile.readAsBytes())
      : regularBytes;

  for (final String family in <String>[
    'Roboto',
    'Inter',
    '.SF Pro Text',
    '.SF Pro Display',
    'sans-serif',
  ]) {
    final FontLoader loader = FontLoader(family)
      ..addFont(Future<ByteData>.value(regularBytes))
      ..addFont(Future<ByteData>.value(boldBytes));
    await loader.load();
  }

  for (final String monoFamily in <String>[
    'JetBrains Mono',
    'JetBrainsMono',
    'monospace',
    'Courier',
  ]) {
    final FontLoader loader = FontLoader(monoFamily)
      ..addFont(Future<ByteData>.value(monoBytes));
    await loader.load();
  }
}

Future<void> _capturePng(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  await tester.pump(const Duration(milliseconds: 100));
  final RenderRepaintBoundary boundary =
      repaintKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  await tester.runAsync(() async {
    final ui.Image image = await boundary.toImage(pixelRatio: 1.5);
    final ByteData? byteData = await image.toByteData(
      format: ui.ImageByteFormat.png,
    );
    final Directory dir = Directory(_kAuditDir);
    if (!dir.existsSync()) {
      await dir.create(recursive: true);
    }
    final File outFile = File('${dir.path}/$filename');
    await outFile.writeAsBytes(byteData!.buffer.asUint8List(), flush: true);
    image.dispose();
  });
}

void main() {
  setUpAll(() async {
    await _loadRealFonts();
  });

  testWidgets(
    'Visual audit of WorkspaceInstructionsAndHooksCard and CodeIntelligenceSettingsCard across desktop, tablet, phone, and ultra-narrow viewports',
    (WidgetTester tester) async {
      final List<(String, double, double)> viewports =
          <(String, double, double)>[
        ('desktop', 1280, 1750),
        ('tablet', 800, 1850),
        ('phone', 390, 2150),
        ('ultra_narrow', 320, 2350),
      ];

      const ConfigInstructionsAndHooksDto sampleInstructionsConfig =
          ConfigInstructionsAndHooksDto(
        instructions: <InstructionDocumentDto>[
          InstructionDocumentDto(
            path: 'CLAUDE.md',
            scope: 'Claude Project Instructions',
          ),
          InstructionDocumentDto(
            path: 'AGENTS.md',
            scope: 'Agent System Instructions',
          ),
          InstructionDocumentDto(
            path: '.cursor/rules/flutter_strict_typing.mdc',
            scope: 'Cursor Rules',
          ),
        ],
        hooks: <HookConfigDto>[
          HookConfigDto(
            event: HookEventNameUi.preToolUse,
            command: './scripts/lint_hygiene.py --check',
            onError: HookErrorPolicyUi.failTurn,
          ),
          HookConfigDto(
            event: HookEventNameUi.turnEnd,
            command: 'cargo test --workspace --no-run',
            onError: HookErrorPolicyUi.skip,
          ),
        ],
      );

      const List<ConfigProvenanceItemDto> sampleProvenance =
          <ConfigProvenanceItemDto>[
        ConfigProvenanceItemDto(
          key: 'lsp.enabled',
          layer: 'workspace',
          sourceDetail: '.flm/agent.toml',
        ),
        ConfigProvenanceItemDto(
          key: 'formatters.format_on_edit',
          layer: 'user',
          sourceDetail: '~/.config/flm/agent.toml',
        ),
      ];

      for (final (String label, double width, double height) in viewports) {
        await tester.binding.setSurfaceSize(Size(width, height));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final GlobalKey repaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: repaintKey,
                child: Scaffold(
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(12),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: <Widget>[
                        const WorkspaceInstructionsAndHooksCard(
                          initialConfig: sampleInstructionsConfig,
                        ),
                        const SizedBox(height: 12),
                        const CodeIntelligenceSettingsCard(
                          initialConfig: ConfigCodeIntelligenceDto(),
                          initialProvenance: sampleProvenance,
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        await _capturePng(
          tester,
          repaintKey,
          'workspace_hooks_and_code_intel_$label.png',
        );
      }
    },
  );

  testWidgets(
    'Visual audit of McpServersConfigCard and AgentToolsConfigCard across desktop, tablet, phone, and ultra-narrow viewports',
    (WidgetTester tester) async {
      final List<(String, double, double)> viewports =
          <(String, double, double)>[
        ('desktop', 1280, 1950),
        ('tablet', 800, 2050),
        ('phone', 390, 2450),
        ('ultra_narrow', 320, 2650),
      ];

      const Map<String, McpServerUiModel> sampleMcpServers =
          <String, McpServerUiModel>{
        'sqlite': McpServerUiModel(
          id: 'sqlite',
          enabled: true,
          transportSummary:
              'stdio: uvx mcp-server-sqlite --db-path workspace.db',
          connectionState: McpConnectionState.connected,
          latencyMs: 9,
          hasAuthToken: false,
          discoveredTools: <McpServerToolUiModel>[
            McpServerToolUiModel(
              name: 'read_query',
              canonicalName: 'mcp__sqlite__read_query',
              description: 'Execute a SELECT query on the SQLite database',
              isWriteCapable: false,
              requiredParams: <String>['query'],
              enabled: true,
            ),
            McpServerToolUiModel(
              name: 'write_query',
              canonicalName: 'mcp__sqlite__write_query',
              description: 'Execute an INSERT, UPDATE, or DELETE statement',
              isWriteCapable: true,
              requiredParams: <String>['query'],
              enabled: true,
            ),
          ],
        ),
        'github': McpServerUiModel(
          id: 'github',
          enabled: true,
          transportSummary: 'http_sse: https://api.githubcopilot.com/mcp/',
          connectionState: McpConnectionState.unprobed,
          hasAuthToken: true,
        ),
      };

      const Map<String, bool> sampleEnabledTools = <String, bool>{
        'shell': true,
        'edit_file': true,
        'python': true,
        'calculator': true,
      };

      for (final (String label, double width, double height) in viewports) {
        await tester.binding.setSurfaceSize(Size(width, height));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final GlobalKey repaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: repaintKey,
                child: Scaffold(
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(12),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: <Widget>[
                        McpServersConfigCard(
                          mcpJsonText: '{"mcpServers":{}}',
                          mcpServers: sampleMcpServers,
                          exposeBuiltinToolsAsServer: true,
                          exposureScope: McpServerExposureScopeUi.loopbackOnly,
                          serverAuthToken: 'flm_mcp_tok_9a8b7c6d5e4f',
                          onImportMcpJson: (String _) {},
                          onToggleMcpServer: (String id, bool enabled) {},
                        ),
                        const SizedBox(height: 12),
                        AgentToolsConfigCard(
                          allowAgentConfigEdit: true,
                          enabledTools: sampleEnabledTools,
                          pythonToolsSandbox: const PythonToolsSandboxConfig(
                            pythonEnabledTools: <String, bool>{
                              'shell': false,
                              'edit_file': true,
                              'python': true,
                              'calculator': true,
                            },
                          ),
                          onToggleAllowAgentConfigEdit: (bool _) {},
                          onToggleTool: (String name, bool enabled) {},
                          onTogglePythonTool: (String name, bool enabled) {},
                          onTogglePythonEnableRequests: (bool _) {},
                          onTogglePythonEnableVfs: (bool _) {},
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Expand 'sqlite' server tools panel so we inspect McpServerToolRow too!
        await tester
            .tap(find.byKey(const Key('mcp_server_expand_tools_sqlite')));
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        await _capturePng(
          tester,
          repaintKey,
          'mcp_and_agent_tools_$label.png',
        );
      }
    },
  );
}
