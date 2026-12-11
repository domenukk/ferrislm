import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_models.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_settings_screen.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_traffic_inspector.dart';
import 'package:ferrislm_app/src/features/review/diff_view.dart';
import 'package:ferrislm_app/src/features/review/recent_changes_view.dart';
import 'package:ferrislm_app/src/features/review/review_models.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

bool _fontsLoaded = false;

Future<void> _loadSdkFonts() async {
  if (_fontsLoaded) return;
  final Directory cacheDir =
      File(Platform.resolvedExecutable).parent.parent.parent;
  final String sdkCache =
      (Directory("${cacheDir.path}/material_fonts").existsSync()
          ? "${cacheDir.path}/material_fonts"
          : "${cacheDir.path}/artifacts/material_fonts");
  final Map<String, List<String>> families = <String, List<String>>{
    'Roboto': <String>[
      '$sdkCache/Roboto-Regular.ttf',
      '$sdkCache/Roboto-Medium.ttf',
      '$sdkCache/Roboto-Bold.ttf',
    ],
    'monospace': <String>[
      '$sdkCache/Roboto-Regular.ttf',
      '$sdkCache/Roboto-Medium.ttf',
      '$sdkCache/Roboto-Bold.ttf',
    ],
    'RobotoMono': <String>[
      '$sdkCache/Roboto-Regular.ttf',
      '$sdkCache/Roboto-Medium.ttf',
      '$sdkCache/Roboto-Bold.ttf',
    ],
    'MaterialIcons': <String>[
      '$sdkCache/MaterialIcons-Regular.otf',
    ],
  };

  for (final MapEntry<String, List<String>> entry in families.entries) {
    final FontLoader loader = FontLoader(entry.key);
    bool anyAdded = false;
    for (final String path in entry.value) {
      final File file = File(path);
      if (file.existsSync()) {
        final Uint8List bytes = await file.readAsBytes();
        loader.addFont(Future<ByteData>.value(ByteData.sublistView(bytes)));
        anyAdded = true;
      }
    }
    if (anyAdded) {
      await loader.load();
    }
  }
  _fontsLoaded = true;
}

const Map<String, Size> _viewports = <String, Size>{
  'desktop': Size(1440, 900),
  'tablet': Size(834, 1194),
  'phone': Size(390, 844),
};

Future<void> _captureScreenshot(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  final String? dirPath = Platform.environment['FLM_SCREENSHOT_DIR'];
  if (dirPath == null || dirPath.isEmpty) {
    return;
  }
  final RenderRepaintBoundary? boundary =
      repaintKey.currentContext?.findRenderObject() as RenderRepaintBoundary?;
  if (boundary == null) {
    return;
  }
  await tester.runAsync(() async {
    final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData == null) {
      return;
    }
    final File file = File('$dirPath/$filename');
    await file.parent.create(recursive: true);
    await file.writeAsBytes(byteData.buffer.asUint8List());
  });
}

List<FileChangeSet> _buildSampleFileChanges() {
  return <FileChangeSet>[
    FileChangeSet(
      turnId: 'turn-44-qwen2.5-0.5b',
      authorRunText: 'qwen2.5-0.5b-instruct · Prefill 979.8ms',
      timestamp: DateTime.utc(2026, 9, 25, 1, 40, 0),
      isApproved: false,
      filePath: 'crates/flm-runtime/src/inference/kv_cache_quant.rs',
      hunks: const <DiffHunk>[
        DiffHunk(
          header: '@@ -12,8 +12,11 @@ impl KvCacheQuantizer',
          lines: <DiffLine>[
            ContextDiffLine(
              oldLineNumber: 12,
              newLineNumber: 12,
              text: 'pub struct KvCacheQuantizer {',
            ),
            ContextDiffLine(
              oldLineNumber: 13,
              newLineNumber: 13,
              text: '    pub block_size: usize,',
            ),
            RemovedDiffLine(
              oldLineNumber: 14,
              text: '    pub scale_factor: f32,',
            ),
            AddedDiffLine(
              newLineNumber: 14,
              text: '    pub scale_factor: f32,',
            ),
            AddedDiffLine(
              newLineNumber: 15,
              text: '    pub symmetric_zero_point: bool,',
            ),
            ContextDiffLine(
              oldLineNumber: 15,
              newLineNumber: 16,
              text: '}',
            ),
          ],
        ),
      ],
      comments: const <ReviewCommentModel>[
        ReviewCommentModel(
          id: 'cmt-1',
          lineNumber: 15,
          text:
              'Verified symmetric zero-point flag against live Qwen3.5-2B-MLX-4bit & Qwen2.5-0.5B-Instruct decode runs.',
        ),
      ],
    ),
    FileChangeSet(
      turnId: 'turn-44-mcp-layout',
      authorRunText: 'qwen2.5-0.5b-instruct · MCP Wrap Layout Fix',
      timestamp: DateTime.utc(2026, 9, 25, 1, 41, 0),
      isApproved: true,
      filePath: 'app/lib/src/features/mcp/mcp_settings_screen.dart',
      hunks: const <DiffHunk>[
        DiffHunk(
          header: '@@ -112,7 +112,9 @@ Widget _buildServerCard',
          lines: <DiffLine>[
            RemovedDiffLine(
              oldLineNumber: 112,
              text: '      title: Row(children: [Text(server.serverId)]),',
            ),
            AddedDiffLine(
              newLineNumber: 112,
              text:
                  '      title: Wrap(spacing: 8, runSpacing: 6, children: [Text(server.serverId)]),',
            ),
          ],
        ),
      ],
      comments: const <ReviewCommentModel>[],
    ),
  ];
}

void main() {
  testWidgets(
    'RecentChangesView and DiffView render cleanly across desktop, tablet, and phone',
    (WidgetTester tester) async {
      await tester.runAsync(_loadSdkFonts);
      final List<FileChangeSet> changes = _buildSampleFileChanges();

      for (final MapEntry<String, Size> entry in _viewports.entries) {
        final String label = entry.key;
        final Size size = entry.value;
        await tester.binding.setSurfaceSize(size);
        tester.view.physicalSize = size;
        tester.view.devicePixelRatio = 1.0;

        final GlobalKey recentRepaintKey = GlobalKey();
        await tester.pumpWidget(
          RepaintBoundary(
            key: recentRepaintKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: Scaffold(
                appBar: AppBar(title: const Text('Recent Agent Changes')),
                body: RecentChangesView(
                  changes: changes,
                  onReviewDiff: (FileChangeSet _) {},
                  onRevertTurn: (FileChangeSet _) {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.byType(RecentChangesView), findsOneWidget);

        await _captureScreenshot(
          tester,
          recentRepaintKey,
          'recent_changes_view_$label.png',
        );

        final GlobalKey diffRepaintKey = GlobalKey();
        await tester.pumpWidget(
          RepaintBoundary(
            key: diffRepaintKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: DiffView(
                changeSet: changes.first,
                onRevertHunk: (DiffHunk hunk) {},
                onAddComment: (DiffLine line, String text) {},
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.byType(DiffView), findsOneWidget);
        expect(
          find.text(
            'Verified symmetric zero-point flag against live Qwen3.5-2B-MLX-4bit & Qwen2.5-0.5B-Instruct decode runs.',
          ),
          findsOneWidget,
        );

        await _captureScreenshot(
          tester,
          diffRepaintKey,
          'diff_view_$label.png',
        );
      }

      await tester.binding.setSurfaceSize(null);
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    },
  );

  testWidgets(
    'McpSettingsScreen and McpTrafficInspectorSheet render without overflow across desktop, tablet, and phone',
    (WidgetTester tester) async {
      await tester.runAsync(_loadSdkFonts);
      final List<McpServerConfigModel> servers = <McpServerConfigModel>[
        const McpServerConfigModel(
          serverId: 'github-enterprise-code-search-mcp',
          commandOrUrl: 'https://mcp.internal.example.org/v1/sse',
          envVars: <String, String>{'GITHUB_ENTERPRISE_RO_TOKEN': 'ghp_***'},
          isEnabled: true,
          healthStatus: McpServerHealth.connected,
          discoveredToolsCount: 2,
          taintBadge: McpTaintLevel.externalMcp,
          tools: <McpToolDescriptor>[
            McpToolDescriptor(
              fullyQualifiedName:
                  'github-enterprise-code-search-mcp__search_pull_requests',
              description:
                  'Search repository pull requests and review diff hunks with structured filters.',
              jsonSchemaPreview: '{"query": "string", "repo": "string"}',
              permissionOverride: McpToolPermissionStatus.allowSession,
            ),
            McpToolDescriptor(
              fullyQualifiedName:
                  'github-enterprise-code-search-mcp__post_inline_review_comment',
              description:
                  'Post an inline code review comment on a specific file and line range.',
              jsonSchemaPreview: '{"path": "string", "line": "integer"}',
              permissionOverride: McpToolPermissionStatus.askUser,
            ),
          ],
        ),
        const McpServerConfigModel(
          serverId: 'local-sqlite-telemetry-store',
          commandOrUrl: 'stdio://flm-mcp-sqlite --db telemetry.db',
          envVars: <String, String>{},
          isEnabled: true,
          healthStatus: McpServerHealth.connected,
          discoveredToolsCount: 1,
          taintBadge: McpTaintLevel.trustedLocal,
          tools: <McpToolDescriptor>[],
        ),
      ];

      final List<McpRpcLogEntry> trafficLogs = <McpRpcLogEntry>[
        McpRpcLogEntry(
          timestamp: DateTime.utc(2026, 9, 25, 1, 40, 12),
          direction: McpRpcDirection.inbound,
          serverId: 'github-enterprise-code-search-mcp',
          method: 'tools/call (search_pull_requests)',
          jsonPayload:
              '{"jsonrpc":"2.0","id":41,"result":{"matches":2,"elapsed_ms":18.4,"status":"verified"}}',
          latencyMs: 18,
        ),
        McpRpcLogEntry(
          timestamp: DateTime.utc(2026, 9, 25, 1, 40, 15),
          direction: McpRpcDirection.outbound,
          serverId: 'local-sqlite-telemetry-store',
          method: 'tools/list',
          jsonPayload: '{"jsonrpc":"2.0","id":42,"params":{"cursor":null}}',
          latencyMs: 4,
        ),
      ];

      for (final MapEntry<String, Size> entry in _viewports.entries) {
        final String label = entry.key;
        final Size size = entry.value;
        await tester.binding.setSurfaceSize(size);
        tester.view.physicalSize = size;
        tester.view.devicePixelRatio = 1.0;

        final GlobalKey mcpRepaintKey = GlobalKey();
        await tester.pumpWidget(
          RepaintBoundary(
            key: mcpRepaintKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: McpSettingsScreen(
                hostMcpServerEnabled: true,
                onHostMcpServerToggle: (bool enabled) {},
                connectedClientsCount: 2,
                servers: servers,
                onToolPermissionChanged: (
                  McpServerConfigModel srv,
                  McpToolDescriptor tool,
                  McpToolPermissionStatus status,
                ) {},
                onAddServer: () {},
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.byType(McpSettingsScreen), findsOneWidget);

        await _captureScreenshot(
          tester,
          mcpRepaintKey,
          'mcp_settings_screen_$label.png',
        );

        final GlobalKey trafficRepaintKey = GlobalKey();
        await tester.pumpWidget(
          RepaintBoundary(
            key: trafficRepaintKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: Scaffold(
                body: McpTrafficInspectorSheet(logs: trafficLogs),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.byType(McpTrafficInspectorSheet), findsOneWidget);

        await _captureScreenshot(
          tester,
          trafficRepaintKey,
          'mcp_traffic_inspector_sheet_$label.png',
        );
      }

      await tester.binding.setSurfaceSize(null);
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    },
  );
}
