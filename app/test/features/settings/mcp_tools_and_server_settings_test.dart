import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/settings/data/python_tools_sandbox_policy.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_state.dart';
import 'package:ferrislm_app/src/features/settings/presentation/mcp_and_tools_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/storage_gauge.dart';
import 'package:ferrislm_app/src/features/settings/presentation/tune_assistant_sheet.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/embedded_server_card.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _kScreenshotEnvVar = 'FLM_SCREENSHOT_DIR';

Future<void> _loadAppFonts(WidgetTester tester) async {
  await tester.runAsync(() async {
    final String home = Platform.environment['HOME'] ??
        Platform.environment['USERPROFILE'] ??
        '';
    final List<String> candidates = <String>[
      '$home/.local/share/flutter/bin/cache/artifacts/material_fonts',
      '$home/toolchains/flutter/bin/cache/artifacts/material_fonts',
    ];
    Directory? dir;
    for (final String c in candidates) {
      final Directory d = Directory(c);
      if (d.existsSync()) {
        dir = d;
        break;
      }
    }
    if (dir == null) return;

    final Map<String, String> filesByLower = <String, String>{
      for (final FileSystemEntity e in dir.listSync())
        if (e is File) e.uri.pathSegments.last.toLowerCase(): e.path,
    };
    Future<ByteData> readFont(String filename) async {
      final String? resolved = filesByLower[filename.toLowerCase()];
      final Uint8List bytes =
          await File(resolved ?? '${dir!.path}/$filename').readAsBytes();
      return ByteData.view(bytes.buffer);
    }

    for (final String family in <String>[
      'Inter',
      'Roboto',
      '.SF Pro Text',
      '.SF UI Text',
      'Segoe UI',
      'JetBrains Mono',
      'JetBrainsMono',
      'RobotoMono',
      'monospace',
      'Consolas',
      'FlutterTest',
    ]) {
      final FontLoader loader = FontLoader(family)
        ..addFont(readFont('Roboto-Regular.ttf'))
        ..addFont(readFont('Roboto-Medium.ttf'))
        ..addFont(readFont('Roboto-Bold.ttf'))
        ..addFont(readFont('Roboto-Light.ttf'));
      await loader.load();
    }

    if (filesByLower.containsKey('materialicons-regular.otf')) {
      final FontLoader materialIcons = FontLoader('MaterialIcons')
        ..addFont(readFont('MaterialIcons-Regular.otf'));
      await materialIcons.load();
    }
  });
}

Future<void> _capturePng(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  final String outDir = Platform.environment[_kScreenshotEnvVar] ?? '';
  if (outDir.isEmpty) return;

  final RenderObject? ro = repaintKey.currentContext?.findRenderObject();
  if (ro is! RenderRepaintBoundary) return;

  await tester.runAsync(() async {
    final ui.Image image = await ro.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    image.dispose();
    if (byteData == null) return;
    final File outFile = File('$outDir/$filename');
    await outFile.parent.create(recursive: true);
    await outFile.writeAsBytes(byteData.buffer.asUint8List(), flush: true);
  });
}

void main() {
  for (final ({String name, Size size}) vp in <({String name, Size size})>[
    (name: 'desktop', size: const Size(1440, 900)),
    (name: 'tablet', size: const Size(834, 1194)),
    (name: 'phone', size: const Size(390, 844)),
  ]) {
    testWidgets(
      'AgentToolsConfigCard, McpConfigCard, EmbeddedServerCard, TuneAssistantSheet, and StorageGauge layout on ${vp.name}',
      (WidgetTester tester) async {
        await _loadAppFonts(tester);
        tester.view.physicalSize = vp.size;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        // 1. AgentToolsConfigCard & McpConfigCard (with long tool names on 390px phone)
        {
          final GlobalKey repaintKey = GlobalKey();
          await tester.pumpWidget(
            ProviderScope(
              key: UniqueKey(),
              child: RepaintBoundary(
                key: repaintKey,
                child: MaterialApp(
                  debugShowCheckedModeBanner: false,
                  theme: AppTheme.dark(),
                  home: Scaffold(
                    appBar: AppBar(
                      title: const Text('MCP & Built-In Tools Configuration'),
                    ),
                    body: SingleChildScrollView(
                      padding: const EdgeInsets.all(12.0),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: <Widget>[
                          McpServersConfigCard(
                            mcpJsonText:
                                '{"mcpServers": {"filesystem": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/workspace"]}}}',
                            mcpServers: const <String, McpServerUiModel>{
                              'filesystem': McpServerUiModel(
                                id: 'filesystem',
                                enabled: true,
                                transportSummary:
                                    'stdio: npx -y @modelcontextprotocol/server-filesystem /workspace',
                              ),
                              'jujutsu-vcs': McpServerUiModel(
                                id: 'jujutsu-vcs',
                                enabled: true,
                                transportSummary:
                                    'stdio: flm-mcp-jj --repo /workspace/ferrislm',
                              ),
                            },
                            onToggleMcpServer: (_, __) {},
                            onImportMcpJson: (_) {},
                          ),
                          const SizedBox(height: 12.0),
                          AgentToolsConfigCard(
                            allowAgentConfigEdit: true,
                            enabledTools: const <String, bool>{
                              'file_read': true,
                              'edit_file': true,
                              'python': true,
                              'shell': false,
                              'mobile_calendar_create_event': true,
                            },
                            pythonToolsSandbox:
                                const PythonToolsSandboxConfig(),
                            onToggleAllowAgentConfigEdit: (_) {},
                            onToggleTool: (_, __) {},
                            onTogglePythonTool: (_, __) {},
                            onTogglePythonEnableRequests: (_) {},
                            onTogglePythonEnableVfs: (_) {},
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
          expect(find.text('filesystem'), findsOneWidget);
          expect(
            find.text('Mobile Calendar Create Event'),
            findsOneWidget,
          );
          await _capturePng(
            tester,
            repaintKey,
            'mcp_and_tools_config_${vp.name}.png',
          );
        }

        // 2. TuneAssistantSheet, StorageGauge, and EmbeddedServerCard
        {
          final GlobalKey repaintKey = GlobalKey();
          await tester.pumpWidget(
            ProviderScope(
              key: UniqueKey(),
              child: RepaintBoundary(
                key: repaintKey,
                child: MaterialApp(
                  debugShowCheckedModeBanner: false,
                  theme: AppTheme.dark(),
                  home: Scaffold(
                    appBar: AppBar(
                      title: const Text('Assistant Tuning & Server'),
                    ),
                    body: SingleChildScrollView(
                      padding: const EdgeInsets.all(12.0),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: <Widget>[
                          StorageGauge(
                            usedBytes: 1456824320,
                            onClearCache: () {},
                          ),
                          const SizedBox(height: 12.0),
                          const EmbeddedServerCard(),
                          const SizedBox(height: 12.0),
                          const SizedBox(
                            height: 520.0,
                            child: TuneAssistantSheet(),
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
          expect(
            find.text(ToolActionConstants.inspectAndCleanSpaceAction),
            findsOneWidget,
          );
          expect(find.text('Inspect Storage'), findsOneWidget);
          await _capturePng(
            tester,
            repaintKey,
            'tune_assistant_and_server_${vp.name}.png',
          );
        }
      },
    );
  }
}
