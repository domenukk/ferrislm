import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/constants/mcp_and_reasoning_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/device/native_action_preview_card.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_models.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_settings_screen.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_traffic_inspector.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/reasoning/presentation/reasoning_card.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

bool _fontsLoaded = false;

Future<void> _loadSystemFonts() async {
  if (_fontsLoaded) {
    return;
  }
  final Directory cacheDir =
      File(Platform.resolvedExecutable).parent.parent.parent;
  final String sdkCache =
      Directory('${cacheDir.path}/material_fonts').existsSync()
          ? '${cacheDir.path}/material_fonts'
          : '${cacheDir.path}/artifacts/material_fonts';
  const String dejavuRegular =
      '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';
  const String dejavuBold =
      '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf';
  const String dejavuMono =
      '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf';
  const String dejavuMonoBold =
      '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf';

  final String regularFont = File(dejavuRegular).existsSync()
      ? dejavuRegular
      : '$sdkCache/Roboto-Regular.ttf';
  final String boldFont =
      File(dejavuBold).existsSync() ? dejavuBold : '$sdkCache/Roboto-Bold.ttf';
  final String monoFont = File(dejavuMono).existsSync()
      ? dejavuMono
      : '$sdkCache/Roboto-Regular.ttf';
  final String monoBoldFont =
      File(dejavuMonoBold).existsSync() ? dejavuMonoBold : boldFont;

  final Map<String, List<String>> fontFamilies = <String, List<String>>{
    'Roboto': <String>[regularFont, boldFont],
    'Inter': <String>[regularFont, boldFont],
    'sans-serif': <String>[regularFont, boldFont],
    'JetBrainsMono': <String>[monoFont, monoBoldFont],
    'JetBrains Mono': <String>[monoFont, monoBoldFont],
    'RobotoMono': <String>[monoFont, monoBoldFont],
    'monospace': <String>[monoFont, monoBoldFont],
    'MaterialIcons': <String>['$sdkCache/MaterialIcons-Regular.otf'],
  };

  for (final MapEntry<String, List<String>> entry in fontFamilies.entries) {
    final FontLoader loader = FontLoader(entry.key);
    bool loadedAny = false;
    for (final String path in entry.value) {
      final File file = File(path);
      if (file.existsSync()) {
        final Uint8List bytes = await file.readAsBytes();
        loader.addFont(Future<ByteData>.value(ByteData.sublistView(bytes)));
        loadedAny = true;
      }
    }
    if (loadedAny) {
      await loader.load();
    }
  }
  _fontsLoaded = true;
}

Future<void> _saveScreenshot(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  final String outDir = Platform.environment['FLM_SCREENSHOT_DIR'] ??
      '/tmp/ferrislm_visual_audit';
  await tester.runAsync(() async {
    final RenderRepaintBoundary? boundary =
        repaintKey.currentContext?.findRenderObject() as RenderRepaintBoundary?;
    if (boundary == null) {
      return;
    }
    final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData == null) {
      return;
    }
    final Directory dir = Directory(outDir);
    if (!dir.existsSync()) {
      dir.createSync(recursive: true);
    }
    final File file = File('${dir.path}/$filename');
    await file.writeAsBytes(byteData.buffer.asUint8List());
  });
}

class _ViewportSpec {
  final String label;
  final Size size;
  const _ViewportSpec(this.label, this.size);
}

const List<_ViewportSpec> _viewports = <_ViewportSpec>[
  _ViewportSpec('desktop', Size(1280, 960)),
  _ViewportSpec('tablet', Size(800, 960)),
  _ViewportSpec('phone', Size(390, 960)),
  _ViewportSpec('ultra_narrow', Size(320, 960)),
];

const List<McpServerConfigModel> _sampleServers = <McpServerConfigModel>[
  McpServerConfigModel(
    serverId: 'memory-mfs',
    commandOrUrl: 'mfs stdio --vault=local',
    envVars: <String, String>{
      'MFS_ROOT': '/home/ferris/memory',
    },
    isEnabled: true,
    healthStatus: McpServerHealth.connected,
    discoveredToolsCount: 3,
    taintBadge: McpTaintLevel.trustedLocal,
    tools: <McpToolDescriptor>[
      McpToolDescriptor(
        fullyQualifiedName: 'memory-mfs__search',
        description: 'Semantic and BM25 search across agent long-term memory.',
        jsonSchemaPreview: '{"type":"object"}',
        permissionOverride: McpToolPermissionStatus.allowSession,
      ),
      McpToolDescriptor(
        fullyQualifiedName: 'memory-mfs__read_entry',
        description: 'Read a markdown memory entry by path.',
        jsonSchemaPreview: '{"type":"object"}',
        permissionOverride: McpToolPermissionStatus.askUser,
      ),
      McpToolDescriptor(
        fullyQualifiedName: 'memory-mfs__write_entry',
        description: 'Write or append durable findings to long-term memory.',
        jsonSchemaPreview: '{"type":"object"}',
        permissionOverride: McpToolPermissionStatus.askUser,
      ),
    ],
  ),
  McpServerConfigModel(
    serverId: 'filesystem-sandbox',
    commandOrUrl: 'npx -y @modelcontextprotocol/server-filesystem /tmp/sandbox',
    envVars: <String, String>{},
    isEnabled: true,
    healthStatus: McpServerHealth.reconnecting,
    discoveredToolsCount: 2,
    taintBadge: McpTaintLevel.externalMcp,
    tools: <McpToolDescriptor>[
      McpToolDescriptor(
        fullyQualifiedName: 'filesystem__list_directory',
        description: 'List names of files and directories at path.',
        jsonSchemaPreview: '{"type":"object"}',
        permissionOverride: McpToolPermissionStatus.askUser,
      ),
    ],
  ),
  McpServerConfigModel(
    serverId: 'remote-code-runner',
    commandOrUrl: 'https://runner.example.com/mcp/sse',
    envVars: <String, String>{},
    isEnabled: false,
    healthStatus: McpServerHealth.error,
    discoveredToolsCount: 0,
    taintBadge: McpTaintLevel.externalMcp,
    tools: <McpToolDescriptor>[],
  ),
];

final List<McpRpcLogEntry> _sampleTrafficLogs = <McpRpcLogEntry>[
  McpRpcLogEntry(
    timestamp: DateTime.utc(2026, 10, 7, 14, 22, 8),
    direction: McpRpcDirection.outbound,
    serverId: 'memory-mfs',
    method: 'tools/call (memory-mfs__search)',
    jsonPayload:
        '{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "search", "arguments": {"query": "verification gates"}}}',
    latencyMs: 18,
  ),
  McpRpcLogEntry(
    timestamp: DateTime.utc(2026, 10, 7, 14, 22, 9),
    direction: McpRpcDirection.inbound,
    serverId: 'memory-mfs',
    method: 'tools/call -> result',
    jsonPayload:
        '{"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "Found 3 matching entries in /projects/ferrislm-ui-visual-audits.md"}]}}',
    latencyMs: 34,
  ),
  McpRpcLogEntry(
    timestamp: DateTime.utc(2026, 10, 7, 14, 22, 11),
    direction: McpRpcDirection.inbound,
    serverId: 'filesystem-sandbox',
    method: 'tools/call -> error',
    jsonPayload:
        '{"jsonrpc": "2.0", "id": 2, "error": {"code": -32603, "message": "Permission denied: access outside sandbox root"}}',
    latencyMs: 12,
  ),
];

void main() {
  setUpAll(() async {
    await _loadSystemFonts();
  });

  group('Pass 20 Visual Audit: MCP Settings & Traffic Inspector', () {
    for (final _ViewportSpec vp in _viewports) {
      testWidgets(
        'renders McpSettingsScreen and McpTrafficInspectorSheet on ${vp.label} (${vp.size.width.toInt()}px)',
        (WidgetTester tester) async {
          await tester.binding.setSurfaceSize(vp.size);
          addTearDown(() => tester.binding.setSurfaceSize(null));

          final GlobalKey repaintKey = GlobalKey();
          await tester.pumpWidget(
            MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: repaintKey,
                child: Scaffold(
                  body: Column(
                    children: <Widget>[
                      Expanded(
                        flex: 11,
                        child: McpSettingsScreen(
                          hostMcpServerEnabled: true,
                          onHostMcpServerToggle: (_) {},
                          connectedClientsCount: 3,
                          servers: _sampleServers,
                          onToolPermissionChanged: (_, __, ___) {},
                          onAddServer: () {},
                        ),
                      ),
                      const Divider(height: 1),
                      Expanded(
                        flex: 9,
                        child: McpTrafficInspectorSheet(
                          logs: _sampleTrafficLogs,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          );
          await tester.pump(const Duration(milliseconds: 250));

          // Expand the first server to inspect tool permission rows
          await tester.tap(find.text('memory-mfs'));
          await tester.pumpAndSettle();

          expect(tester.takeException(), isNull);
          expect(find.text('search'), findsOneWidget);
          expect(
            find.byKey(
              const Key(
                '${McpAndReasoningConstants.mcpTrafficTimestampBadgeKeyPrefix}0',
              ),
            ),
            findsOneWidget,
          );
          expect(find.text('14:22:08 UTC'), findsOneWidget);

          await _saveScreenshot(
            tester,
            repaintKey,
            'mcp_settings_and_traffic_${vp.label}.png',
          );
        },
      );
    }
  });

  group('Pass 20 Visual Audit: Native Action Preview Card', () {
    for (final _ViewportSpec vp in _viewports) {
      testWidgets(
        'renders NativeActionPreviewCard calendar and intent variants on ${vp.label} (${vp.size.width.toInt()}px)',
        (WidgetTester tester) async {
          await tester.binding.setSurfaceSize(vp.size);
          addTearDown(() => tester.binding.setSurfaceSize(null));

          final GlobalKey repaintKey = GlobalKey();
          await tester.pumpWidget(
            MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: repaintKey,
                child: Scaffold(
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(12),
                    child: Column(
                      children: <Widget>[
                        NativeActionPreviewCard(
                          initialPayload: const NativeActionDraftPayload(
                            actionType: NativeActionType.calendarCreate,
                            title: 'Vulkan Subgroup Reduction Sync',
                            location: 'Room 402 · Building B',
                            startTimeIso: '2026-10-08T10:00:00Z',
                            endTimeIso: '2026-10-08T10:45:00Z',
                            attendees: 'alice@example.com, bob@example.com',
                          ),
                          onConfirm: (_) {},
                          onCancel: () {},
                        ),
                        const SizedBox(height: 8),
                        NativeActionPreviewCard(
                          initialPayload: const NativeActionDraftPayload(
                            actionType: NativeActionType.appIntent,
                            intentUri: 'mailto:security-audit@example.com',
                            recipient: 'security-audit@example.com',
                            subject: 'Pass 20 Verification Summary',
                            body:
                                'All 4 viewports rendered cleanly with zero RenderFlex overflows.',
                          ),
                          onConfirm: (_) {},
                          onCancel: () {},
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();

          expect(tester.takeException(), isNull);
          expect(
            find.text(NativeActionType.calendarCreate.title),
            findsOneWidget,
          );
          expect(find.text(NativeActionType.appIntent.title), findsOneWidget);
          expect(find.text('MAILTO'), findsOneWidget);

          await _saveScreenshot(
            tester,
            repaintKey,
            'native_action_preview_${vp.label}.png',
          );
        },
      );
    }
  });

  group('Pass 20 Visual Audit: Reasoning Card', () {
    for (final _ViewportSpec vp in _viewports) {
      testWidgets(
        'renders collapsed generating and expanded completed ReasoningCards on ${vp.label} (${vp.size.width.toInt()}px)',
        (WidgetTester tester) async {
          await tester.binding.setSurfaceSize(vp.size);
          addTearDown(() => tester.binding.setSurfaceSize(null));

          final GlobalKey repaintKey = GlobalKey();
          await tester.pumpWidget(
            MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: repaintKey,
                child: Scaffold(
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(12),
                    child: Column(
                      children: <Widget>[
                        ReasoningCard(
                          reasoning: ReasoningState(
                            text:
                                'Step 1: Inspecting Vulkan subgroup size\nStep 2: Verifying K-tile alignment across 32-thread warps',
                            tokenCount: 128,
                            elapsedDuration: const Duration(milliseconds: 3400),
                            isGenerating: true,
                            isCollapsed: true,
                            timestamp: DateTime.utc(2026, 10, 7, 14, 20, 0),
                          ),
                          onReference: () {},
                        ),
                        const SizedBox(height: 12),
                        ReasoningCard(
                          reasoning: ReasoningState(
                            text:
                                '### Chain-of-Thought Summary\n\n- Verified `Spacer()` removal in `_buildHeader` so the duration and token counter receive full available flex width.\n- Wired `McpRpcLogEntry.timestamp` badge (`14:22:08Z`) in `McpTrafficInspectorSheet`.\n- Upgraded `NativeActionType` and `McpServerHealth` to enhanced enums.',
                            tokenCount: 312,
                            elapsedDuration: const Duration(milliseconds: 6800),
                            isGenerating: false,
                            isCollapsed: false,
                            timestamp: DateTime.utc(2026, 10, 7, 14, 21, 15),
                          ),
                          onReference: () {},
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          );
          await tester.pump(const Duration(milliseconds: 250));

          expect(tester.takeException(), isNull);
          // Collapsed + generating cards render the latest thought line inline
          // in the header followed by elapsed duration and live token count.
          expect(
            find.text(
              'Step 2: Verifying K-tile alignment across 32-thread warps',
            ),
            findsOneWidget,
          );
          expect(
            find.text('3.4s · 128 ${StringConstants.thinkingTokens}'),
            findsOneWidget,
          );
          expect(
            find.text(
              '${StringConstants.thinkingTitle} · 6.8s · 312 ${StringConstants.thinkingTokens}',
            ),
            findsOneWidget,
          );

          await _saveScreenshot(
            tester,
            repaintKey,
            'reasoning_card_${vp.label}.png',
          );
        },
      );
    }

    test('NativeActionType and McpServerHealth enhanced enums expose metadata',
        () {
      expect(NativeActionType.calendarCreate.isCalendar, isTrue);
      expect(NativeActionType.appIntent.isCalendar, isFalse);
      expect(
        NativeActionType.calendarCreate.confirmLabel,
        equals('Confirm & Create'),
      );
      expect(McpServerHealth.connected.statusText, equals('connected'));
      expect(
        McpServerHealth.error.statusText,
        equals('connection refused'),
      );
    });
  });
}
