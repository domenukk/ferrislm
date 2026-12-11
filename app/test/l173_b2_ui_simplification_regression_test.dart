import 'dart:convert';
import 'dart:io';

import 'package:ferrislm_app/src/core/constants/benchmark_constants.dart';
import 'package:ferrislm_app/src/core/constants/studio_constants.dart';
import 'package:ferrislm_app/src/core/constants/terminal_constants.dart';
import 'package:ferrislm_app/src/core/l10n/app_localizations.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/benchmark/models/model_benchmark_report.dart';
import 'package:ferrislm_app/src/features/benchmark/presentation/model_benchmark_sheet.dart';
import 'package:ferrislm_app/src/features/benchmark/providers/model_benchmark_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/browser_settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/mcp_oauth_presets_bar.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact_kind.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact_record.dart';
import 'package:ferrislm_app/src/features/studio/presentation/floating_studio_pill.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_visualization_json.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_card.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_payload_field_table.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_visualization_cards.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'helpers/mock_backend_service.dart';
import 'support/test_fonts.dart';

abstract final class _L173B2Const {
  static const String modelId = 'edge0-8b';
  static const String presetLabel = 'Standard 64-Token Decode';
  static const Size tallTabletViewport = Size(800, 1280);
  static const double maxIntrinsicSheetHeight = 820.0;
  static const double maxSubtleAlpha = 0.15;
  static const String tofuBlockGlyph = '\u2588';
  static const int maxMirrorFileLines = 1200;
  static const int expectedMinMirrorFiles = 4;
  static const String mirrorDirPath = 'lib/src/rust/api/mirror';
  static const String generatedFreezedSuffix = '.freezed.dart';
  static const String generatedJsonSuffix = '.g.dart';
  static const String sampleDiffPath = 'crates/flm-stream/src/slots.rs';
  static const String sampleMcpJson =
      '{"mcpServers":{"filesystem":{"command":"mcp-server-filesystem","args":["--workspace","."]},"remote_http":{"url":"http://127.0.0.1:8090/mcp"}}}';
  static const Size phoneViewport = Size(390, 844);
  static const String expectedCompactMemorySummary =
      'App Memory 853 MB · VRAM 622 MB';
  static const List<String> forbiddenCommercialBrandTokens = <String>[
    'Google Workspace',
    'Slack',
    'GitHub',
    'Notion',
    'Home Assistant',
    'Linear',
    'googleapis.com',
    'slack.com',
    'githubcopilot.com',
    'linear.app',
    'example.com',
  ];
  static const String expectedAuthenticatedBearerEndpoint =
      'http://127.0.0.1:8789/v1/mcp';
  static const String expectedLoopbackPrefix = 'http://127.0.0.1:';
}

ModelBenchmarkReport _buildCompletedScorecardReport() => ModelBenchmarkReport(
      modelId: _L173B2Const.modelId,
      presetName: _L173B2Const.presetLabel,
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
      phaseBreakdown: const <PhaseBreakdownEntry>[
        PhaseBreakdownEntry(
          phaseKey: 'attn',
          label: 'Attention',
          durationUs: 2480.0,
          percentage: 28.2,
        ),
        PhaseBreakdownEntry(
          phaseKey: 'slot_pool_repair_io',
          label: 'SlotPool Repair I/O',
          durationUs: 580.0,
          percentage: 6.6,
        ),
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
      generatedPreview: 'Sustained 112.4 tok/s decode with 94.2% hit rate.',
      markdownReceipt: '# Hardware Scorecard\n- Decode: 112.4 tok/s',
      jsonReceipt: '{"model_id":"edge0-8b","decode_tok_per_s":112.4}',
    );

class _CompletedBenchmarkNotifier extends ModelBenchmarkNotifier {
  @override
  ModelBenchmarkSessionState build() {
    final ModelBenchmarkReport report = _buildCompletedScorecardReport();
    return ModelBenchmarkSessionState(
      modelId: _L173B2Const.modelId,
      selectedPreset: ModelBenchmarkPresetKind.standard64TokenDecode,
      promptTokens: 128,
      decodeTokens: 64,
      totalDecodeTokens: 64,
      completedDecodeTokens: 64,
      currentPhaseLabel: BenchmarkConstants.completedPhaseLabel,
      instantaneousTokPerSHistory: const <double>[108.0, 111.5, 112.4],
      liveTokenStreamPreview: report.generatedPreview,
      liveRssBytes: report.peakRssBytes,
      rssBudgetBytes: report.residencyReceipt.rssBudgetBytes,
      liveVramBytes: report.peakVramBytes,
      vramBudgetBytes: report.residencyReceipt.vramBudgetBytes,
      completedReport: report,
    );
  }
}

String _encodeFileDiffResultPreview() => jsonEncode(<String, Object?>{
      ToolVisualizationJson.resultKey: <String, Object?>{
        ToolVisualizationJson.kindKey: ToolVisualizationJson.kindFileDiff,
        ToolVisualizationJson.path: _L173B2Const.sampleDiffPath,
        ToolVisualizationJson.beforeContent: 'const int kSlots = 4;\n',
        ToolVisualizationJson.afterContent: 'const int kSlots = 8;\n',
        ToolVisualizationJson.unifiedDiff:
            '@@ -1 +1 @@\n-const int kSlots = 4;\n+const int kSlots = 8;',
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
                ToolVisualizationJson.text: 'const int kSlots = 4;',
              },
              <String, Object?>{
                ToolVisualizationJson.kindKey: 'added',
                ToolVisualizationJson.lineNumberBefore: null,
                ToolVisualizationJson.lineNumberAfter: 1,
                ToolVisualizationJson.text: 'const int kSlots = 8;',
              },
            ],
          },
        ],
      },
    });

Widget _wrapWithApp(
  Widget child, {
  required ThemeData theme,
  List<Override> overrides = const <Override>[],
}) {
  return ProviderScope(
    overrides: overrides,
    child: MaterialApp(
      theme: theme,
      localizationsDelegates: const <LocalizationsDelegate<dynamic>>[
        AppLocalizations.delegate,
      ],
      supportedLocales: AppLocalizations.supportedLocales,
      home: Scaffold(body: Center(child: child)),
    ),
  );
}

void main() {
  setUpAll(() async {
    await loadRealTestFonts();
  });

  group('L173.B.2 UI Simplification & Hygiene Regression Suite', () {
    testWidgets(
      '1. ModelBenchmarkSheet hugs intrinsic height without inner Scaffold void and renders borderless Table with clean labels',
      (WidgetTester tester) async {
        expect(
          ResidencyClassKind.fromWire('Tier-2 Streaming').label,
          BenchmarkConstants.streamingLabel,
        );
        expect(
          StreamModeKind.fromWire('Verify Prefetch').label,
          BenchmarkConstants.prefetchLabel,
        );
        expect(
          StreamModeKind.fromWire('SlotPool').label,
          BenchmarkConstants.expertCacheLabel,
        );

        await tester.binding.setSurfaceSize(_L173B2Const.tallTabletViewport);
        addTearDown(() => tester.binding.setSurfaceSize(null));

        await tester.pumpWidget(
          _wrapWithApp(
            const ModelBenchmarkSheet(modelId: _L173B2Const.modelId),
            theme: AppTheme.light(),
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
              modelBenchmarkProvider
                  .overrideWith(_CompletedBenchmarkNotifier.new),
            ],
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.descendant(
            of: find.byType(ModelBenchmarkSheet),
            matching: find.byType(Scaffold),
          ),
          findsNothing,
        );

        final Size sheetSize = tester.getSize(
          find.byKey(BenchmarkConstants.sheetKey),
        );
        expect(
          sheetSize.height,
          lessThan(_L173B2Const.maxIntrinsicSheetHeight),
        );
        expect(sheetSize.width,
            lessThanOrEqualTo(BenchmarkConstants.dialogMaxWidth));

        final Finder scorecardTable = find.descendant(
          of: find.byKey(BenchmarkConstants.completedScorecardKey),
          matching: find.byType(Table),
        );
        expect(scorecardTable, findsOneWidget);
        expect(find.text(BenchmarkConstants.streamingLabel), findsOneWidget);
        expect(find.text(BenchmarkConstants.prefetchLabel), findsOneWidget);
        expect(
          find.textContaining(BenchmarkConstants.expertCacheIoLabel),
          findsOneWidget,
        );
        expect(
            find.text(BenchmarkConstants.copyMarkdownAction), findsOneWidget);
        expect(find.textContaining('SlotPool'), findsNothing);
      },
    );

    test(
      '2. BrowserSettingsConfigGateway ImportMcpJsonPatch projects servers into dto.mcpServers',
      () async {
        final BrowserSettingsConfigGateway gateway =
            BrowserSettingsConfigGateway();
        final frb_config.ConfigOverviewDto updated = await gateway.apply(
          const ImportMcpJsonPatch(_L173B2Const.sampleMcpJson),
        );

        expect(updated.mcpJsonText, _L173B2Const.sampleMcpJson);
        expect(updated.mcpServers.map((s) => s.id).toList(), <String>[
          'filesystem',
          'remote_http',
        ]);
        expect(updated.mcpServers.every((s) => s.enabled), isTrue);
        expect(
          updated.mcpServers.every((s) => s.transportSummary.isNotEmpty),
          isTrue,
        );
      },
    );

    testWidgets(
      '3. FloatingStudioPill uses subtle Light Mode border and shadow (alpha <= 0.15)',
      (WidgetTester tester) async {
        final ArtifactRecord artifact = ArtifactRecord.initial(
          id: 'art_matrix',
          kind: ArtifactKind.dataSheet,
          title: 'Throughput Matrix',
          content: 'model,decode_tps\nedge0-8b,112.4',
        );

        await tester.pumpWidget(
          _wrapWithApp(
            FloatingStudioPill(artifact: artifact),
            theme: AppTheme.light(),
          ),
        );
        await tester.pumpAndSettle();

        final Finder pillInkWell =
            find.byKey(const Key(StudioConstants.floatingPillKey));
        expect(pillInkWell, findsOneWidget);

        final Material pillMaterial = tester.widget<Material>(
          find.ancestor(of: pillInkWell, matching: find.byType(Material)).first,
        );
        expect(pillMaterial.shadowColor, isNotNull);
        expect(
          pillMaterial.shadowColor!.a,
          lessThanOrEqualTo(_L173B2Const.maxSubtleAlpha),
        );

        expect(pillMaterial.shape, isA<StadiumBorder>());
        final StadiumBorder stadiumShape = pillMaterial.shape! as StadiumBorder;
        expect(
          stadiumShape.side.color.a,
          lessThanOrEqualTo(_L173B2Const.maxSubtleAlpha),
        );
      },
    );

    testWidgets(
      '4. ToolCard suppresses duplicate ToolPayloadFieldTable when DiffViewerCard visualization is present',
      (WidgetTester tester) async {
        final ToolExecution diffTool = ToolExecution(
          id: 'tool_diff_1',
          name: 'edit_file',
          rawArgs: '{"path":"${_L173B2Const.sampleDiffPath}"}',
          lifecycle: ToolLifecycleState.done,
          isCollapsed: false,
          resultPreview: _encodeFileDiffResultPreview(),
        );

        await tester.pumpWidget(
          _wrapWithApp(
            SingleChildScrollView(child: ToolCard(tool: diffTool)),
            theme: AppTheme.dark(),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(DiffViewerCard), findsOneWidget);
        expect(find.byType(ToolPayloadFieldTable), findsNothing);
      },
    );

    testWidgets(
      '5. UserTerminalPane renders crisp Container cursor with zero Unicode Tofu block glyph',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          _wrapWithApp(
            const SizedBox(
              width: 720,
              height: 420,
              child: UserTerminalPane(
                sessionId: 'term_l173_b2',
                cwd: '/workspace',
              ),
            ),
            theme: AppTheme.dark(),
          ),
        );
        await tester.pumpAndSettle();

        final Finder cursorFinder = find.byKey(
          const Key(TerminalConstants.promptCursorWidgetKey),
        );
        expect(cursorFinder, findsOneWidget);
        final Size cursorSize = tester.getSize(cursorFinder);
        expect(cursorSize.width, TerminalConstants.promptCursorWidth);
        expect(cursorSize.height, TerminalConstants.promptCursorHeight);
        expect(
          find.textContaining(_L173B2Const.tofuBlockGlyph, findRichText: true),
          findsNothing,
        );
      },
    );

    test(
      '6. Non-generated mirror model files under lib/src/rust/api/mirror/ each stay strictly below 1,200 lines',
      () {
        final Directory mirrorDir = Directory(_L173B2Const.mirrorDirPath);
        expect(mirrorDir.existsSync(), isTrue);

        final List<File> handMaintainedFiles = mirrorDir
            .listSync()
            .whereType<File>()
            .where(
              (File f) =>
                  f.path.endsWith('.dart') &&
                  !f.path.endsWith(_L173B2Const.generatedFreezedSuffix) &&
                  !f.path.endsWith(_L173B2Const.generatedJsonSuffix),
            )
            .toList();

        expect(
          handMaintainedFiles.length,
          greaterThanOrEqualTo(_L173B2Const.expectedMinMirrorFiles),
        );

        for (final File file in handMaintainedFiles) {
          final int lineCount = file.readAsLinesSync().length;
          expect(
            lineCount,
            lessThan(_L173B2Const.maxMirrorFileLines),
            reason:
                '${file.path} has $lineCount lines (must be < ${_L173B2Const.maxMirrorFileLines})',
          );
        }
      },
    );

    testWidgets(
      '7. McpOAuthPresetsBar renders strictly brand-free protocol templates with zero commercial brands or URLs',
      (WidgetTester tester) async {
        expect(McpOAuthPreset.values, isNotEmpty);
        expect(
          McpOAuthPreset.authenticatedBearerApi.defaultEndpointUrl,
          _L173B2Const.expectedAuthenticatedBearerEndpoint,
        );

        for (final McpOAuthPreset preset in McpOAuthPreset.values) {
          if (preset.transport.isNetworkEndpoint) {
            expect(
              preset.defaultEndpointUrl,
              startsWith(_L173B2Const.expectedLoopbackPrefix),
              reason:
                  'Network McpOAuthPreset.${preset.name} must default to local loopback',
            );
          }
          final String combinedMetadata = <String>[
            preset.id,
            preset.displayName,
            preset.defaultEndpointUrl,
            ...preset.defaultArgs,
            ...preset.defaultScopes,
          ].join(' ').toLowerCase();

          for (final String forbidden
              in _L173B2Const.forbiddenCommercialBrandTokens) {
            expect(
              combinedMetadata.contains(forbidden.toLowerCase()),
              isFalse,
              reason:
                  'McpOAuthPreset.${preset.name} contains commercial brand/URL "$forbidden"',
            );
          }
        }

        await tester.pumpWidget(
          _wrapWithApp(
            const McpOAuthPresetsBar(),
            theme: AppTheme.light().copyWith(platform: TargetPlatform.linux),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(McpOAuthPresetsBar.barKey), findsOneWidget);
        expect(find.text(McpOAuthPresetsBar.barTitle), findsOneWidget);
        // Collapsed by default inside a compact ExpansionTile
        expect(
          find.byKey(
            McpOAuthPresetsBar.presetChipKey(McpOAuthPreset.values.first),
          ),
          findsNothing,
        );

        await tester.tap(find.text(McpOAuthPresetsBar.barTitle));
        await tester.pumpAndSettle();

        for (final McpOAuthPreset preset in McpOAuthPreset.values) {
          expect(
            find.byKey(McpOAuthPresetsBar.presetChipKey(preset)),
            findsOneWidget,
          );
        }
        for (final String forbidden
            in _L173B2Const.forbiddenCommercialBrandTokens) {
          expect(find.textContaining(forbidden), findsNothing);
        }

        // On Android/iOS, local stdio preset is omitted
        await tester.pumpWidget(
          _wrapWithApp(
            const McpOAuthPresetsBar(),
            theme: AppTheme.light().copyWith(platform: TargetPlatform.android),
          ),
        );
        await tester.pumpAndSettle();
        for (final McpOAuthPreset preset in McpOAuthPreset.values) {
          if (preset == McpOAuthPreset.localStdio) {
            expect(
              find.byKey(McpOAuthPresetsBar.presetChipKey(preset)),
              findsNothing,
            );
          } else {
            expect(
              find.byKey(McpOAuthPresetsBar.presetChipKey(preset)),
              findsOneWidget,
            );
          }
        }
      },
    );

    testWidgets(
      '8. ModelBenchmarkSheet formats completed RSS/VRAM compactly in integer MB without phone truncation',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(_L173B2Const.phoneViewport);
        addTearDown(() => tester.binding.setSurfaceSize(null));

        await tester.pumpWidget(
          _wrapWithApp(
            const ModelBenchmarkSheet(modelId: _L173B2Const.modelId),
            theme: AppTheme.light(),
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
              modelBenchmarkProvider
                  .overrideWith(_CompletedBenchmarkNotifier.new),
            ],
          ),
        );
        await tester.pumpAndSettle();

        final Finder compactMemFinder = find.text(
          _L173B2Const.expectedCompactMemorySummary,
        );
        expect(compactMemFinder, findsOneWidget);
      },
    );
  });
}
