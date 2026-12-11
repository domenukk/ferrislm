import 'dart:convert';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/constants/benchmark_constants.dart';
import 'package:ferrislm_app/src/core/constants/security_settings_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/tools_settings_constants.dart';
import 'package:ferrislm_app/src/core/l10n/app_localizations.dart';
import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/benchmark/models/model_benchmark_report.dart';
import 'package:ferrislm_app/src/features/benchmark/presentation/model_benchmark_sheet.dart';
import 'package:ferrislm_app/src/features/benchmark/providers/model_benchmark_provider.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_view.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/conversation/models/conversation_item.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_list_provider.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_settings_screen.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/reasoning/presentation/reasoning_card.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_category.dart';
import 'package:ferrislm_app/src/features/settings/presentation/security_permissions_screen.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_category_provider.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact_kind.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact_record.dart';
import 'package:ferrislm_app/src/features/studio/models/studio_tab.dart';
import 'package:ferrislm_app/src/features/studio/presentation/datasheet_view.dart';
import 'package:ferrislm_app/src/features/studio/presentation/studio_screen.dart';
import 'package:ferrislm_app/src/features/studio/presentation/visual_diagram_view.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_visualization_json.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'helpers/mock_backend_service.dart';
import 'support/test_fonts.dart';

enum AuditViewport {
  phone(slug: 'phone', size: Size(390, 844)),
  tablet(slug: 'tablet', size: Size(800, 1280)),
  desktop(slug: 'desktop', size: Size(1440, 900));

  const AuditViewport({required this.slug, required this.size});
  final String slug;
  final Size size;
  bool get isDrawerCompact => size.width < 1024;
  bool get isPhone => size.width < 600;
}

enum AuditTheme {
  dark(slug: 'dark', mode: ThemeMode.dark),
  light(slug: 'light', mode: ThemeMode.light);

  const AuditTheme({required this.slug, required this.mode});
  final String slug;
  final ThemeMode mode;
}

abstract final class _AuditConst {
  static const String envScreenshotDir = 'FLM_SCREENSHOT_DIR';
  static const double pixelRatio = 2.0;
  static const String primaryModelId = 'edge0-8b';
  static const String mcpSeedJson =
      '{"mcpServers":{"filesystem":{"command":"npx","args":["-y","@modelcontextprotocol/server-filesystem","/workspace"]},"sqlite":{"url":"http://127.0.0.1:8080/mcp","auth_token":"tok_sqlite_dev"}}}';
}

Future<void> _pumpFrames(WidgetTester tester, [int frames = 10]) async {
  await tester.pump();
  for (int i = 0; i < frames; i++) {
    await tester.pump(const Duration(milliseconds: 45));
  }
}

Future<void> _capturePng(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String filename,
) async {
  await _pumpFrames(tester);
  expect(tester.takeException(), isNull, reason: 'Render exception: $filename');
  final String outDir = Platform.environment[_AuditConst.envScreenshotDir] ??
      Directory.systemTemp.path;
  await tester.runAsync(() async {
    final Directory dir = Directory(outDir);
    if (!dir.existsSync()) dir.createSync(recursive: true);
    final RenderRepaintBoundary boundary = boundaryKey.currentContext!
        .findRenderObject()! as RenderRepaintBoundary;
    final ui.Image image =
        await boundary.toImage(pixelRatio: _AuditConst.pixelRatio);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    image.dispose();
    expect(byteData, isNotNull, reason: 'PNG encoding failed: $filename');
    await File('${dir.path}/$filename').writeAsBytes(
      byteData!.buffer.asUint8List(),
      flush: true,
    );
  });
}

ModelCatalogueEntry _entry(
  String id,
  String repo,
  String arch,
  int layers, {
  required bool ready,
  int diskBytes = 0,
  bool vision = true,
}) =>
    ModelCatalogueEntry(
      id: id,
      hubRepo: repo,
      installState:
          ready ? ModelInstallState.ready : ModelInstallState.notInstalled,
      statusMessage: null,
      localPath: ready ? 'models/$id' : null,
      diskUsageBytes: BigInt.from(diskBytes),
      appRamOverheadBytes: BigInt.from(ready ? 256000000 : 0),
      architecture: arch,
      numHiddenLayers: BigInt.from(layers),
      quantization: ModelQuantization.affine4Bit(groupSize: BigInt.from(64)),
      supportsVision: vision,
      supportsAudio: false,
      supportsThinking: true,
      supportsTools: true,
    );

List<ModelCatalogueEntry> _buildAuditCatalogue() => <ModelCatalogueEntry>[
      _entry(_AuditConst.primaryModelId, 'Edge0-AI/edge0-8b-mlx-4bit',
          'bailing_moe', 28,
          ready: true, diskBytes: 4630000000, vision: false),
      _entry('qwen3.5-4b', 'Qwen/Qwen3.5-4B-MLX-4bit', 'qwen3_5', 36,
          ready: true, diskBytes: 2510000000),
      _entry('gemma-4-12b', 'google/gemma-4-12b-it-4bit', 'gemma4', 48,
          ready: false),
      _entry('minicpm5-8b', 'openbmb/MiniCPM5-8B-4bit', 'minicpm5', 40,
          ready: false),
    ];

String _buildShellPreview() => jsonEncode(<String, Object?>{
      ToolVisualizationJson.resultKey: <String, Object?>{
        ToolVisualizationJson.kindKey: ToolVisualizationJson.kindShellCommand,
        ToolVisualizationJson.command:
            'cargo test -p flm-engine --test slot_residency -- --test-threads=2',
        ToolVisualizationJson.cwd: '/workspace/ferrislm',
        ToolVisualizationJson.exitCode: 0,
        ToolVisualizationJson.stdout:
            'running 4 tests\ntest verify_slot_admission ... ok\ntest result: ok. 4 passed; 0 failed; finished in 0.42s',
        ToolVisualizationJson.stderr: '',
        ToolVisualizationJson.durationMs: 420,
      },
    });

String _buildDiffPreview() => jsonEncode(<String, Object?>{
      ToolVisualizationJson.resultKey: <String, Object?>{
        ToolVisualizationJson.kindKey: ToolVisualizationJson.kindFileDiff,
        ToolVisualizationJson.path: 'crates/flm-stream/src/slots.rs',
        ToolVisualizationJson.beforeContent:
            'pub const DEFAULT_REPAIR_SLOTS: usize = 4;\n',
        ToolVisualizationJson.afterContent:
            'pub const DEFAULT_REPAIR_SLOTS: usize = 8;\n',
        ToolVisualizationJson.unifiedDiff:
            '@@ -1 +1 @@\n-pub const DEFAULT_REPAIR_SLOTS: usize = 4;\n+pub const DEFAULT_REPAIR_SLOTS: usize = 8;',
        ToolVisualizationJson.linesAdded: 1,
        ToolVisualizationJson.linesRemoved: 1,
        ToolVisualizationJson.canRevert: true,
        ToolVisualizationJson.hunks: <Map<String, Object?>>[
          <String, Object?>{
            ToolVisualizationJson.header: '@@ -1 +1 @@',
            ToolVisualizationJson.lines: <Map<String, Object?>>[
              <String, Object?>{
                ToolVisualizationJson.kindKey: 'removed',
                ToolVisualizationJson.lineNumberBefore: 1,
                ToolVisualizationJson.lineNumberAfter: null,
                ToolVisualizationJson.text:
                    'pub const DEFAULT_REPAIR_SLOTS: usize = 4;',
              },
              <String, Object?>{
                ToolVisualizationJson.kindKey: 'added',
                ToolVisualizationJson.lineNumberBefore: null,
                ToolVisualizationJson.lineNumberAfter: 1,
                ToolVisualizationJson.text:
                    'pub const DEFAULT_REPAIR_SLOTS: usize = 8;',
              },
            ],
          },
        ],
      },
    });

ChatState _buildActiveTurnState() {
  final DateTime t0 = DateTime.utc(2026, 11, 5, 18);
  return ChatState(
    conversationId: 'conv_kv_audit',
    conversationTitle: 'KV Cache & MoE Slot Residency Audit',
    totalTokens: 16732,
    messages: <ChatMessage>[
      ChatMessage(
        id: 'msg_u1',
        role: MessageRole.user,
        content:
            'Verify MoE `SlotPool` repair admission in `crates/flm-stream/src/slots.rs` and run the bounded test suite.',
        attachments: const <AttachmentItem>[
          AttachmentItem(
            id: 'att_spec',
            name: 'residency_trace.json',
            mimeType: 'application/json',
            sizeBytes: 38400,
            contentHash: 'sha256_trace_01',
            measuredTokens: 280,
          ),
        ],
        createdAt: t0,
      ),
      ChatMessage(
        id: 'msg_a1',
        role: MessageRole.assistant,
        reasoning: const ReasoningState(
          text:
              'Checking `SlotPool` top-8 expert routing residency across 28 decoder layers. '
              'Increasing `DEFAULT_REPAIR_SLOTS` from 4 to 8 eliminates synchronous repair I/O stalls on cold prefill.',
          tokenCount: 148,
          elapsedDuration: Duration(milliseconds: 1840),
        ),
        tools: <ToolExecution>[
          ToolExecution(
            id: 'tool_diff_1',
            name: 'edit_file',
            rawArgs: '{"path":"crates/flm-stream/src/slots.rs"}',
            lifecycle: ToolLifecycleState.done,
            duration: const Duration(milliseconds: 38),
            resultPreview: _buildDiffPreview(),
          ),
          ToolExecution(
            id: 'tool_shell_1',
            name: 'shell',
            rawArgs:
                '{"command":"cargo test -p flm-engine --test slot_residency -- --test-threads=2"}',
            lifecycle: ToolLifecycleState.done,
            duration: const Duration(milliseconds: 420),
            resultPreview: _buildShellPreview(),
            streamLines: const <ToolStreamLine>[
              ToolStreamLine.stdout('running 4 tests'),
              ToolStreamLine.stdout('test verify_slot_admission ... ok'),
            ],
          ),
        ],
        content:
            'Updated `DEFAULT_REPAIR_SLOTS` to `8` so a full top-8 routed expert miss batch resolves in one pass.\n\n'
            '- **Expert Hit Rate**: `94.2%` (`60 / 64` slots warm)\n'
            '- **Decode Throughput**: `112.4 tok/s` (`18.2 ms` TTFT)',
        stats: const MessageStats(
          tokensPerSecond: 112.4,
          totalDuration: Duration(milliseconds: 2450),
          ttftMs: 18.2,
          promptTokens: 16420,
          completionTokens: 312,
          totalTokens: 16732,
          modelId: _AuditConst.primaryModelId,
          weightsFormat: 'mlx-4bit',
          peakRssBytes: 892000000,
          peakVramBytes: 644000000,
          expertsLoadedFromDiskCount: 12,
          bytesStreamedFromDisk: 25165824,
        ),
        createdAt: t0.add(const Duration(seconds: 3)),
      ),
    ],
  );
}

List<ConversationItem> _buildSeededConversations() {
  final DateTime now = DateTime.utc(2026, 11, 5, 18, 30);
  ConversationItem item(
    String id,
    String title,
    int minsAgo,
    int count,
    String preview,
    String ago, {
    bool pinned = false,
    ConversationLiveStateModel live = const ConversationIdleState(),
    int unread = 0,
    UnreadBadgeKindModel badge = UnreadBadgeKindModel.none,
  }) =>
      ConversationItem(
        id: id,
        title: title,
        createdAt: now.subtract(Duration(minutes: minsAgo + 20)),
        updatedAt: now.subtract(Duration(minutes: minsAgo)),
        messageCount: count,
        activeBranch: 'main',
        preset: 'default',
        isPinned: pinned,
        liveState: live,
        unreadTurnCount: unread,
        unreadBadge: badge,
        lastMessagePreview: preview,
        lastMessageAgo: ago,
      );
  return <ConversationItem>[
    item('conv_kv_audit', 'KV Cache & MoE Slot Residency Audit', 2, 6,
        'Updated DEFAULT_REPAIR_SLOTS to 8 (94.2% hit rate)', '2m ago',
        pinned: true),
    item('conv_vk_shaders', 'KV Subgroup RMSNorm Kernel Parity', 14, 14,
        'Verifying Mesa Lavapipe subgroup reduction...', '14m ago',
        pinned: true,
        live: const ConversationRunningToolsState(toolName: 'shell')),
    item('conv_mcp_sandbox', 'KV Prefix Reuse & MCP Sandbox Policy', 60, 9,
        'Loopback MCP token validation complete.', '1h ago',
        unread: 2, badge: UnreadBadgeKindModel.completedUnread),
  ];
}

PhaseBreakdownEntry _phase(String k, String l, double us, double pct) =>
    PhaseBreakdownEntry(phaseKey: k, label: l, durationUs: us, percentage: pct);

ModelBenchmarkReport _buildMoeScorecard() => ModelBenchmarkReport(
      modelId: _AuditConst.primaryModelId,
      presetName: 'Standard 64-Token Decode',
      promptTokens: 128,
      decodeTokens: 64,
      warmupTokens: 8,
      prefillTokPerS: 1482.6,
      decodeTokPerS: 112.4,
      ttftMs: 18.4,
      itlP10Ms: 8.1,
      itlP50Ms: 8.8,
      itlP90Ms: 10.2,
      itlMpr: 1.16,
      gpuSaturationPct: 87.5,
      peakRssBytes: 894435328,
      peakVramBytes: 652214272,
      phaseBreakdown: <PhaseBreakdownEntry>[
        _phase('attn', 'MLA + KDA Attention', 2480.0, 28.2),
        _phase('router', 'MoE Top-8 Router', 620.0, 7.0),
        _phase('gemv', 'Routed Expert GEMV', 5120.0, 58.2),
        _phase('io', 'SlotPool Repair I/O', 580.0, 6.6),
      ],
      residencyReceipt: const ResidencyAndMemoryReceipt(
        residencyClass: 'Tier-2 Streaming',
        streamMode: 'Verify Prefetch',
        expertHitRatePct: 94.2,
        slotPoolAdmittedSlots: 60,
        slotPoolCapacitySlots: 64,
        peakRssBytes: 894435328,
        rssBudgetBytes: 1181116006,
        peakVramBytes: 652214272,
        vramBudgetBytes: 1073741824,
      ),
      generatedPreview:
          'Routed top-8 MoE experts sustained 112.4 tok/s decode with 94.2% SlotPool hit rate.',
      markdownReceipt: '# Benchmark Scorecard: edge0-8b\n- Decode: 112.4 tok/s',
      jsonReceipt: '{"model_id":"edge0-8b","decode_tok_per_s":112.4}',
    );

class _SeededChatNotifier extends ChatNotifier {
  _SeededChatNotifier(super.backend, ChatState initial) {
    state = initial;
  }
  void setSeededState(ChatState next) => state = next;
}

class _SeededConversationListNotifier extends ConversationListNotifier {
  final List<ConversationItem> _seeded;
  _SeededConversationListNotifier(super.backend, this._seeded) {
    state = ConversationListState(conversations: _seeded, isLoading: false);
  }
  @override
  Future<void> loadConversations() async {
    state = state.copyWith(conversations: _seeded, isLoading: false);
  }
}

class _SeededBenchmarkNotifier extends ModelBenchmarkNotifier {
  @override
  ModelBenchmarkSessionState build() {
    final ModelBenchmarkReport r = _buildMoeScorecard();
    return ModelBenchmarkSessionState(
      modelId: _AuditConst.primaryModelId,
      selectedPreset: ModelBenchmarkPresetKind.standard64TokenDecode,
      promptTokens: 128,
      decodeTokens: 64,
      totalDecodeTokens: 64,
      completedDecodeTokens: 64,
      currentPhaseLabel: BenchmarkConstants.completedPhaseLabel,
      instantaneousTokPerSHistory: const <double>[105, 110, 112, 114, 112.4],
      liveTokenStreamPreview: r.generatedPreview,
      liveRssBytes: r.peakRssBytes,
      rssBudgetBytes: r.residencyReceipt.rssBudgetBytes,
      liveVramBytes: r.peakVramBytes,
      vramBudgetBytes: r.residencyReceipt.vramBudgetBytes,
      completedReport: r,
    );
  }
}

Future<ProviderContainer> _createConfiguredContainer() async {
  final MockBackendService backend = MockBackendService(
    activeExecutionPath: ExecutionPath.gpuVulkan,
    catalogue: _buildAuditCatalogue(),
    firstTokenDelay: Duration.zero,
    interTokenDelay: Duration.zero,
    toolExecutionDelay: Duration.zero,
    downloadStepDelay: Duration.zero,
  );
  final ProviderContainer container = ProviderContainer(
    overrides: <Override>[
      backendServiceProvider.overrideWithValue(backend),
      settingsConfigGatewayProvider.overrideWithValue(
        BrowserSettingsConfigGateway(),
      ),
      chatProvider.overrideWith(
        (Ref ref) => _SeededChatNotifier(backend, const ChatState()),
      ),
      conversationListProvider.overrideWith(
        (Ref ref) => _SeededConversationListNotifier(
            backend, _buildSeededConversations()),
      ),
      modelBenchmarkProvider.overrideWith(_SeededBenchmarkNotifier.new),
    ],
  );
  await container.read(settingsProvider.notifier).initialLoad;
  await container
      .read(settingsProvider.notifier)
      .importMcpJson(_AuditConst.mcpSeedJson);
  await container
      .read(settingsProvider.notifier)
      .setExposeBuiltinToolsAsServer(true);
  return container;
}

void _seedStudioArtifacts(ProviderContainer container) {
  final StudioNotifier studio = container.read(studioProvider.notifier);
  final ArtifactRecord diagram = ArtifactRecord.initial(
    id: 'art_moe_diagram',
    kind: ArtifactKind.visualDiagram,
    title: 'MoE Streaming Pipeline',
    content:
        'flowchart LR\n  A["Embed"] --> B["MLA + KDA"]\n  B --> C["Top-8 Router"]\n  C --> D["SlotPool (64)"]',
  ).addVersion(
    'flowchart LR\n  A["Embed"] --> B["MLA + KDA"]\n  B --> C["Prerouter + Top-8"]\n  C --> D["SlotPool (64 + 8 Repair)"]',
    summary: 'Add prerouter verify & 8-slot repair batch',
  );
  studio.upsertArtifact(
    ArtifactRecord.initial(
      id: 'art_bench_csv',
      kind: ArtifactKind.dataSheet,
      title: 'Hardware Throughput Matrix',
      content: 'Model,Quant,Prefill_tok_s,Decode_tok_s,Hit_Rate\n'
          'edge0-8b,mlx-4bit,1482.6,112.4,94.2%\n'
          'qwen3.5-4b,mlx-4bit,1940.2,148.7,100.0%\n'
          'gemma-4-12b,mlx-4bit,980.4,76.5,91.8%\n'
          'minicpm5-8b,mlx-4bit,1310.0,98.3,95.6%',
    ),
  );
  studio.openArtifact(diagram, snapPoint: 0.92, tab: StudioTab.preview);
}

Future<void> _captureSettingsSubscreens(
  WidgetTester tester,
  ProviderContainer container,
  GlobalKey boundaryKey,
  AuditViewport viewport,
  String suffix,
  bool captureDeep,
) async {
  if (captureDeep) {
    final Finder regBtn = find.byKey(
      const Key(ToolsSettingsConstants.openMcpRegistryButtonKey),
    );
    await tester.ensureVisible(regBtn);
    await _pumpFrames(tester);
    await tester.tap(regBtn);
    await _pumpFrames(tester);
    expect(find.byType(McpSettingsScreen), findsOneWidget);
    await _capturePng(tester, boundaryKey, '05b_mcp_registry_$suffix');
    Navigator.of(tester.element(find.byType(McpSettingsScreen))).pop();
    await _pumpFrames(tester);
  }
  if (viewport.isPhone) {
    Navigator.of(tester.element(find.byType(SettingsCategoryScreen))).pop();
    await _pumpFrames(tester);
  }
  if (captureDeep) {
    container.read(settingsCategoryProvider.notifier).state =
        SettingsCategory.securityAndPrivacy;
    await _pumpFrames(tester);
    if (viewport.isPhone) {
      await tester.tap(find.byKey(SettingsCategory.securityAndPrivacy.tileKey));
      await _pumpFrames(tester);
    }
    final Finder secTile = find.byKey(
      const Key(SecuritySettingsConstants.securityPermissionsEntryKey),
    );
    await tester.ensureVisible(secTile);
    await _pumpFrames(tester);
    await tester.tap(secTile);
    await _pumpFrames(tester);
    expect(find.byType(SecurityPermissionsScreen), findsOneWidget);
    await _capturePng(tester, boundaryKey, '05c_security_permissions_$suffix');
    Navigator.of(tester.element(find.byType(SecurityPermissionsScreen))).pop();
    await _pumpFrames(tester);
    if (viewport.isPhone) {
      Navigator.of(tester.element(find.byType(SettingsCategoryScreen))).pop();
      await _pumpFrames(tester);
    }
  }
}

void main() {
  setUpAll(() async => loadRealTestFonts());

  testWidgets(
    'L173.B.1 captures 6 surfaces x 3 viewports x 2 themes using real AdaptiveScaffold widgets',
    (WidgetTester tester) async {
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      final ProviderContainer container = await _createConfiguredContainer();
      addTearDown(container.dispose);
      final GlobalKey boundaryKey = GlobalKey();
      final _SeededChatNotifier chatNotifier =
          container.read(chatProvider.notifier) as _SeededChatNotifier;

      for (final AuditViewport viewport in AuditViewport.values) {
        tester.view.physicalSize = viewport.size;
        for (final AuditTheme auditTheme in AuditTheme.values) {
          final String suffix = '${viewport.slug}_${auditTheme.slug}.png';

          chatNotifier.setSeededState(const ChatState());
          container.read(composerProvider.notifier).clear();
          container.read(conversationListProvider.notifier).setSearchQuery('');
          container.read(studioProvider.notifier).closeStudio();
          container.read(routerProvider.notifier).openChat(clearHistory: true);

          await tester.pumpWidget(
            UncontrolledProviderScope(
              container: container,
              child: RepaintBoundary(
                key: boundaryKey,
                child: MaterialApp(
                  debugShowCheckedModeBanner: false,
                  theme: AppTheme.light(),
                  darkTheme: AppTheme.dark(),
                  themeMode: auditTheme.mode,
                  localizationsDelegates: const <LocalizationsDelegate<
                      dynamic>>[
                    AppLocalizations.delegate,
                  ],
                  supportedLocales: AppLocalizations.supportedLocales,
                  home: const AdaptiveScaffold(),
                ),
              ),
            ),
          );
          await _pumpFrames(tester);
          expect(find.byType(ChatScreen), findsOneWidget);
          expect(find.byType(EmptyChatView), findsOneWidget);
          expect(find.byType(ChatComposer), findsOneWidget);
          await _capturePng(tester, boundaryKey, '01_empty_chat_$suffix');

          chatNotifier.setSeededState(_buildActiveTurnState());
          container.read(composerProvider.notifier).cycleThinkingMode();
          container
              .read(composerProvider.notifier)
              .updateText('Run lavapipe parity check on layer 10');
          await _pumpFrames(tester);
          expect(find.byType(MessageBubble), findsNWidgets(2));
          expect(find.byType(ReasoningCard), findsOneWidget);
          await _capturePng(tester, boundaryKey, '02_active_turn_$suffix');

          container
              .read(conversationListProvider.notifier)
              .setSearchQuery('KV');
          await _pumpFrames(tester);
          if (viewport.isDrawerCompact) {
            await tester.tap(find.byTooltip(StringConstants.openConvHistory));
            await _pumpFrames(tester);
          }
          expect(find.byType(ConversationRail), findsOneWidget);
          await _capturePng(tester, boundaryKey, '03_drawer_rail_$suffix');
          if (viewport.isDrawerCompact) {
            final Finder chatScaff = find.descendant(
              of: find.byType(ChatScreen),
              matching: find.byType(Scaffold),
            );
            tester.state<ScaffoldState>(chatScaff).closeDrawer();
            await _pumpFrames(tester);
          }
          container.read(conversationListProvider.notifier).setSearchQuery('');

          container.read(routerProvider.notifier).openModels();
          await _pumpFrames(tester);
          expect(find.byType(ModelManagerScreen), findsOneWidget);
          showModelBenchmarkSheet(
            tester.element(find.byType(ModelManagerScreen)),
            modelId: _AuditConst.primaryModelId,
          );
          await _pumpFrames(tester);
          expect(find.byType(ModelBenchmarkSheet), findsOneWidget);
          expect(find.byType(BenchmarkCompletedScorecard), findsOneWidget);
          await _capturePng(
              tester, boundaryKey, '04_model_hub_benchmark_$suffix');
          Navigator.of(tester.element(find.byType(ModelBenchmarkSheet))).pop();
          await _pumpFrames(tester);

          container.read(settingsCategoryProvider.notifier).state =
              SettingsCategory.toolsAndAgents;
          container.read(routerProvider.notifier).openSettings();
          await _pumpFrames(tester);
          expect(find.byType(SettingsScreen), findsOneWidget);
          if (viewport.isPhone) {
            await tester
                .tap(find.byKey(SettingsCategory.toolsAndAgents.tileKey));
            await _pumpFrames(tester);
          }
          final Finder expandFs =
              find.byKey(const Key('mcp_server_expand_tools_filesystem'));
          if (expandFs.evaluate().isNotEmpty) {
            await tester.ensureVisible(expandFs);
            await _pumpFrames(tester);
            await tester.tap(expandFs);
            await _pumpFrames(tester);
          }
          await _capturePng(
              tester, boundaryKey, '05_settings_mcp_permissions_$suffix');

          final bool captureDeep = auditTheme == AuditTheme.dark &&
              (viewport == AuditViewport.phone ||
                  viewport == AuditViewport.desktop);
          await _captureSettingsSubscreens(
              tester, container, boundaryKey, viewport, suffix, captureDeep);

          _seedStudioArtifacts(container);
          container.read(routerProvider.notifier).openStudio();
          await _pumpFrames(tester);
          expect(find.byType(StudioScreen), findsOneWidget);
          expect(find.byType(VisualDiagramView), findsOneWidget);
          await _capturePng(tester, boundaryKey, '06_studio_workbench_$suffix');

          if (captureDeep) {
            container.read(studioProvider.notifier).selectTab(StudioTab.source);
            container
                .read(studioProvider.notifier)
                .toggleCompareDiff(enabled: true, oldVersion: 1);
            await _pumpFrames(tester);
            await _capturePng(tester, boundaryKey, '06b_studio_diff_$suffix');

            container
                .read(studioProvider.notifier)
                .openArtifactById('art_bench_csv', snapPoint: 0.92);
            container
                .read(studioProvider.notifier)
                .selectTab(StudioTab.preview);
            await _pumpFrames(tester);
            expect(find.byType(DataSheetView), findsOneWidget);
            await _capturePng(
                tester, boundaryKey, '06c_studio_datasheet_$suffix');
          }

          while (container.read(composerProvider).thinkingMode.index != 0) {
            container.read(composerProvider.notifier).cycleThinkingMode();
          }
        }
      }

      await tester.pumpWidget(const SizedBox.shrink());
      await tester.pump(const Duration(seconds: 1));
    },
  );
}
