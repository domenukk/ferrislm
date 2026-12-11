import 'dart:convert';
import 'dart:typed_data';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_view.dart';
import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/services/attachment_store_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/models/slash_command.dart';
import 'package:ferrislm_app/src/features/composer/presentation/attachment_preview_dialog.dart';
import 'package:ferrislm_app/src/features/composer/presentation/context_inspector_sheet.dart';
import 'package:ferrislm_app/src/features/composer/presentation/widgets/context_zone_deep_dive_dialog.dart';
import 'package:ferrislm_app/src/features/composer/presentation/multimodal_attachment_sheet.dart';
import 'package:ferrislm_app/src/features/composer/presentation/prompt_history_sheet.dart';
import 'package:ferrislm_app/src/features/composer/presentation/queue_bottom_sheet.dart';
import 'package:ferrislm_app/src/features/composer/presentation/slash_command_row.dart';
import 'package:ferrislm_app/src/features/composer/presentation/slash_commands_sheet.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const ContextBudgetKnown _sampleBudget = ContextBudgetKnown(
  maxTokens: 32768,
  baseline: BaselineContextBreakdown(
    systemPromptTokens: 1200,
    toolsTokens: 1800,
    skillsTokens: 600,
    memoriesAndWorkspaceTokens: 900,
    attachmentsTokens: 300,
    perToolEntries: <ContextItemUsageEntry>[
      ContextItemUsageEntry(
        name: 'bash',
        category: ContextZoneCategory.toolSchemas,
        tokens: 900,
        cachedInZone0: true,
      ),
      ContextItemUsageEntry(
        name: 'read_file',
        category: ContextZoneCategory.toolSchemas,
        tokens: 900,
        cachedInZone0: true,
      ),
    ],
    perSkillEntries: <ContextItemUsageEntry>[
      ContextItemUsageEntry(
        name: 'code_cleanup',
        category: ContextZoneCategory.skills,
        tokens: 600,
        cachedInZone0: true,
      ),
    ],
  ),
);

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUp(ModalGate.resetForTesting);
  tearDown(ModalGate.resetForTesting);

  group('ContextInspectorSheet sliders, single-row header, and compaction grid',
      () {
    testWidgets(
      'ContextInspectorSheet omits unwired compactionConfig sliders while surfacing real zone usage and on-demand compaction',
      (WidgetTester tester) async {
        final List<CompactionOnDemandMode> triggered =
            <CompactionOnDemandMode>[];
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: ContextInspectorSheet(
                    budget: _sampleBudget,
                    dynamicUsedTokens: 6400,
                    onTriggerCompaction: triggered.add,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        expect(find.byType(Slider), findsNothing);
        expect(find.textContaining('Trigger at '), findsNothing);
        expect(find.textContaining('Keep last '), findsNothing);
        expect(find.textContaining('Tool Schemas ·'), findsOneWidget);
        expect(find.textContaining('Skills Catalog ·'), findsOneWidget);
        expect(find.text('code_cleanup'), findsOneWidget);

        await tester.tap(find.text(CompactionOnDemandMode.values.first.title));
        await tester.pumpAndSettle();
        expect(
          triggered,
          equals(<CompactionOnDemandMode>[CompactionOnDemandMode.values.first]),
        );
      },
    );

    testWidgets(
      'ContextInspectorSheet renders single-row header and 2x2 compaction grid on 390px phone',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  padding: EdgeInsets.all(16),
                  child: ContextInspectorSheet(
                    budget: _sampleBudget,
                    dynamicUsedTokens: 6400,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        final Rect titleRect = tester.getRect(
          find.text(StudioAndAttachmentStrings.contextInspectorTitle),
        );
        final Rect chipRect = tester.getRect(find.byType(Chip).first);
        expect(
          (titleRect.center.dy - chipRect.center.dy).abs(),
          lessThan(12.0),
          reason:
              'Title and token chip must stay on 1 single row on 390px phones',
        );

        final List<double> rowCentersY = CompactionOnDemandMode.values
            .map((mode) => tester.getRect(find.text(mode.title)).center.dy)
            .toList();
        expect(
          (rowCentersY[0] - rowCentersY[1]).abs(),
          lessThan(4.0),
          reason: 'First two compaction modes should share row 1 on phone',
        );
        expect(
          (rowCentersY[2] - rowCentersY[3]).abs(),
          lessThan(4.0),
          reason: 'Second two compaction modes should share row 2 on phone',
        );
        expect(
          rowCentersY[2],
          greaterThan(rowCentersY[0] + 16.0),
          reason: 'Phone compaction modes should form a 2x2 grid (2 rows)',
        );
      },
    );

    testWidgets(
      'ContextInspectorSheet fits all 4 compaction buttons on 1 single row on 800px tablet',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(800, 1280);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  padding: EdgeInsets.all(16),
                  child: ContextInspectorSheet(
                    budget: _sampleBudget,
                    dynamicUsedTokens: 6400,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        final List<double> rowCentersY = CompactionOnDemandMode.values
            .map((mode) => tester.getRect(find.text(mode.title)).center.dy)
            .toList();
        for (int i = 1; i < rowCentersY.length; i++) {
          expect(
            (rowCentersY[i] - rowCentersY.first).abs(),
            lessThan(4.0),
            reason:
                'All 4 CompactionOnDemandMode buttons must fit on 1 row on 800px tablet',
          );
        }
      },
    );
  });

  group(
      'ComposerNotifier.clear() state preservation and ContextBudgetKnown equality',
      () {
    test(
      'ComposerNotifier.clear() preserves planModeEnabled and runtime catalog descriptors',
      () {
        final ComposerNotifier notifier = ComposerNotifier();
        addTearDown(notifier.dispose);

        notifier.setPlanModeEnabled(true);
        notifier.applyRuntimeCatalogJson(
          '[{"name":"custom-skill","description":"Custom skill","usage":"/custom-skill","category":"Skills"}]',
        );
        notifier.updateText('Draft text to clear');

        expect(notifier.state.planModeEnabled, isTrue);
        expect(notifier.state.runtimeCatalogRefreshCount, equals(1));

        notifier.clear();

        expect(notifier.state.text, isEmpty);
        expect(notifier.state.planModeEnabled, isTrue);
        expect(notifier.state.runtimeCatalogRefreshCount, equals(1));
      },
    );

    test(
      'ContextBudgetKnown uses deep list equality and hashCode on perToolEntries and perSkillEntries',
      () {
        const ContextBudgetKnown budgetA = ContextBudgetKnown(
          maxTokens: 16384,
          baseline: BaselineContextBreakdown(
            toolsTokens: 500,
            perToolEntries: <ContextItemUsageEntry>[
              ContextItemUsageEntry(
                name: 'tool_alpha',
                category: ContextZoneCategory.toolSchemas,
                tokens: 500,
                cachedInZone0: true,
              ),
            ],
          ),
        );
        const ContextBudgetKnown budgetSame = ContextBudgetKnown(
          maxTokens: 16384,
          baseline: BaselineContextBreakdown(
            toolsTokens: 500,
            perToolEntries: <ContextItemUsageEntry>[
              ContextItemUsageEntry(
                name: 'tool_alpha',
                category: ContextZoneCategory.toolSchemas,
                tokens: 500,
                cachedInZone0: true,
              ),
            ],
          ),
        );
        const ContextBudgetKnown budgetDiffEntry = ContextBudgetKnown(
          maxTokens: 16384,
          baseline: BaselineContextBreakdown(
            toolsTokens: 500,
            perToolEntries: <ContextItemUsageEntry>[
              ContextItemUsageEntry(
                name: 'tool_beta',
                category: ContextZoneCategory.toolSchemas,
                tokens: 500,
                cachedInZone0: true,
              ),
            ],
          ),
        );

        expect(budgetA, equals(budgetSame));
        expect(budgetA.hashCode, equals(budgetSame.hashCode));
        expect(budgetA, isNot(equals(budgetDiffEntry)));
        expect(budgetA.baseline, isNot(equals(budgetDiffEntry.baseline)));
      },
    );
  });

  group('ModalGate routing, controller disposal, and compact layout', () {
    testWidgets(
      'Composer sheets and dialogs route through ModalGate.show and dispose controllers cleanly',
      (WidgetTester tester) async {
        late BuildContext hostContext;
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: Builder(
                  builder: (BuildContext context) {
                    hostContext = context;
                    return const SizedBox.shrink();
                  },
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. ContextInspectorSheet.show + QueueBottomSheet.show queue through ModalGate
        final Future<void> f1 = ContextInspectorSheet.show(
          hostContext,
          budget: _sampleBudget,
          dynamicUsedTokens: 1200,
        );
        final Future<void> f2 = QueueBottomSheet.show(hostContext);
        await tester.pumpAndSettle();

        expect(ModalGate.activeModalCount, equals(1));
        expect(ModalGate.pendingModalCount, equals(1));
        expect(find.byType(ContextInspectorSheet), findsOneWidget);
        expect(find.byType(QueueBottomSheet), findsNothing);

        Navigator.of(hostContext).pop();
        await tester.pumpAndSettle();

        expect(ModalGate.activeModalCount, equals(1));
        expect(ModalGate.pendingModalCount, equals(0));
        expect(find.byType(QueueBottomSheet), findsOneWidget);

        Navigator.of(hostContext).pop();
        await tester.pumpAndSettle();
        await Future.wait(<Future<void>>[f1, f2]);
        expect(ModalGate.activeModalCount, equals(0));

        // 2. MultimodalAttachmentSheet -> Add Text / Markdown Note opens via rootContext and disposes controllers
        final Future<void> fMulti = MultimodalAttachmentSheet.show(hostContext);
        await tester.pumpAndSettle();
        expect(find.byType(MultimodalAttachmentSheet), findsOneWidget);

        await tester.tap(find.text(StringConstants.addTextMarkdownNote));
        await tester.pumpAndSettle();
        await fMulti;

        expect(find.text(StringConstants.attachTextDocument), findsOneWidget);
        await tester.tap(find.text(StringConstants.cancel));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(ModalGate.activeModalCount, equals(0));

        // 3. PromptHistorySheet.show & SlashCommandsSheet.show
        final Future<void> fHist = PromptHistorySheet.show(
          hostContext,
          onInsertPrompt: (_) {},
        );
        await tester.pumpAndSettle();
        expect(find.byType(PromptHistorySheet), findsOneWidget);
        Navigator.of(hostContext).pop();
        await tester.pumpAndSettle();
        await fHist;

        final Future<void> fSlash = SlashCommandsSheet.show(
          hostContext,
          commands: SlashCommand.defaultCommands,
          onSelect: (_) {},
        );
        await tester.pumpAndSettle();
        expect(find.byType(SlashCommandsSheet), findsOneWidget);
        Navigator.of(hostContext).pop();
        await tester.pumpAndSettle();
        await fSlash;
      },
    );

    testWidgets(
      'SlashCommandRow constrains category badge and AttachmentPreviewDialog bounds full text scroll view to 280px',
      (WidgetTester tester) async {
        const String id = 'att_long_text';
        const String hash =
            '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef';
        final String longText = List<String>.generate(
            80, (int i) => 'Line $i: rustc --edition=2024').join('\n');
        final Uint8List bytes = Uint8List.fromList(utf8.encode(longText));
        AttachmentStoreService.instance.storeBytes(
          id: id,
          contentHash: hash,
          filename: 'lib.rs',
          mimeType: 'text/x-rust',
          bytes: bytes,
        );
        final AttachmentItem item = AttachmentItem(
          id: id,
          name: 'lib.rs',
          mimeType: 'text/x-rust',
          sizeBytes: bytes.length,
          contentHash: hash,
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Column(
                children: <Widget>[
                  SizedBox(
                    width: 360,
                    child: SlashCommandRow(
                      command: SlashCommand.defaultCommands.first,
                      onSelect: (_) {},
                    ),
                  ),
                  Expanded(
                    child: AttachmentPreviewDialog(attachment: item),
                  ),
                ],
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        final Rect textPreviewBox = tester.getRect(
          find.byKey(
              const ValueKey<String>('attachment_preview_text_att_long_text')),
        );
        expect(
          textPreviewBox.height,
          lessThanOrEqualTo(320.0),
          reason:
              'Full text preview container must be bounded by ConstrainedBox(maxHeight: 280) plus padding',
        );
      },
    );

    testWidgets(
      'ContextInspectorSheet.show dismisses cleanly on downward drag handle swipe and opens system prompt deep-dive immediately over active modal',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(420, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
          RustMarkdownBridge.debugOverrideTerminalDispatchJson = null;
        });

        RustMarkdownBridge.debugOverrideTerminalDispatchJson =
            (String reqJson) {
          final Map<String, dynamic> req =
              jsonDecode(reqJson) as Map<String, dynamic>;
          if (req['op'] == 'inspect_context_drilldown' &&
              req['target'] == 'system') {
            return jsonEncode(<String, Object?>{
              'target': 'system',
              'title': 'System Prompt & Rules',
              'zone_badge': 'Cached',
              'tokens': 1200,
              'bytes': 4800,
              'syntax': 'markdown',
              'body': 'You are ferrisLM, a helpful local assistant.',
            });
          }
          return null;
        };

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: Builder(
                  builder: (BuildContext ctx) => TextButton(
                    key: const Key('open_ctx_inspector'),
                    onPressed: () => ContextInspectorSheet.show(
                      ctx,
                      budget: _sampleBudget,
                      dynamicUsedTokens: 6400,
                    ),
                    child: const Text('Open'),
                  ),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_ctx_inspector')));
        await tester.pumpAndSettle();

        expect(find.byType(ContextInspectorSheet), findsOneWidget);
        expect(find.byKey(ContextInspectorSheet.dragHandleKey), findsOneWidget);
        expect(find.byKey(ContextInspectorSheet.usageGaugeKey), findsOneWidget);

        // 1. Tapping "System prompt" while ModalGate already holds ContextInspectorSheet
        //    must open ContextZoneDeepDiveDialog immediately (not queue behind the sheet).
        await tester.tap(
          find.byKey(ContextInspectorSheet.viewSystemPromptButtonKey),
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('context_zone_deep_dive_dialog')),
          findsOneWidget,
        );
        final FlmMarkdownDocumentView mdView =
            tester.widget<FlmMarkdownDocumentView>(
          find.descendant(
            of: find.byKey(const Key('context_zone_deep_dive_dialog')),
            matching: find.byType(FlmMarkdownDocumentView),
          ),
        );
        expect(
          mdView.markdown,
          contains('You are ferrisLM, a helpful'),
        );
        await tester.tap(find.byKey(const Key('context_deep_dive_close_btn')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('context_zone_deep_dive_dialog')),
          findsNothing,
        );
        expect(find.byType(ContextInspectorSheet), findsOneWidget);

        // 2. Swiping down on the top drag handle closes the modal completely (not stuck at 45%).
        await tester.drag(
          find.byKey(ContextInspectorSheet.dragHandleKey),
          const Offset(0.0, 480.0),
        );
        await tester.pumpAndSettle();
        expect(find.byType(ContextInspectorSheet), findsNothing);
      },
    );

    test(
      'resolveEmptyToolsSubtitle distinguishes Web on-demand lazy tools from disabled native/small-context tools',
      () {
        const BaselineContextBreakdown emptyBaseline =
            BaselineContextBreakdown(systemPromptTokens: 114, toolsTokens: 0);
        const BaselineContextBreakdown nativeDisabledBaseline =
            BaselineContextBreakdown(
          systemPromptTokens: 114,
          toolsTokens: 0,
          perToolEntries: <ContextItemUsageEntry>[
            ContextItemUsageEntry(
              name: 'read_file',
              category: ContextZoneCategory.toolSchemas,
              tokens: 120,
              bytes: 480,
              cachedInZone0: true,
            ),
          ],
        );

        expect(
          ContextInspectorSheet.resolveEmptyToolsSubtitle(
            baseline: emptyBaseline,
            maxTokens: 8192,
            isWebRuntime: true,
          ),
          ContextInspectorSheet.webOnDemandToolsSubtitle,
        );
        expect(
          ContextInspectorSheet.resolveEmptyToolsSubtitle(
            baseline: emptyBaseline,
            maxTokens: 4096,
            isWebRuntime: true,
          ),
          ContextInspectorSheet.inactiveToolsSubtitle,
        );
        expect(
          ContextInspectorSheet.resolveEmptyToolsSubtitle(
            baseline: nativeDisabledBaseline,
            maxTokens: 8192,
            isWebRuntime: true,
          ),
          ContextInspectorSheet.inactiveToolsSubtitle,
        );
        expect(
          ContextInspectorSheet.resolveEmptyToolsSubtitle(
            baseline: emptyBaseline,
            maxTokens: 8192,
            isWebRuntime: false,
          ),
          ContextInspectorSheet.inactiveToolsSubtitle,
        );
        expect(
          ContextZoneDeepDiveDialog.normalizeZoneBadge('Zone 0 (On-Demand)'),
          equals('On-demand'),
        );
        expect(
          ContextZoneDeepDiveDialog.normalizeZoneBadge('Zone 0 (Pinned KV)'),
          equals('Cached'),
        );
      },
    );

    testWidgets(
      'ContextInspectorSheet and QueueBottomSheet cap desktop width, omit empty Skills expander, and dismiss on header drag',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        const ContextBudgetKnown noSkillsBudget = ContextBudgetKnown(
          maxTokens: 8192,
          baseline: BaselineContextBreakdown(
            systemPromptTokens: 114,
            systemPromptBytes: 453,
          ),
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: Builder(
                  builder: (BuildContext ctx) => Column(
                    children: <Widget>[
                      ElevatedButton(
                        key: const Key('open_ctx_desktop'),
                        onPressed: () => ContextInspectorSheet.show(
                          ctx,
                          budget: noSkillsBudget,
                          dynamicUsedTokens: 5,
                        ),
                        child: const Text('Open Ctx'),
                      ),
                      ElevatedButton(
                        key: const Key('open_queue_desktop'),
                        onPressed: () => QueueBottomSheet.show(ctx),
                        child: const Text('Open Queue'),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_ctx_desktop')));
        await tester.pumpAndSettle();

        expect(
          tester.getSize(find.byType(ContextInspectorSheet)).width,
          lessThanOrEqualTo(680.0),
        );
        expect(find.textContaining('Skills Catalog ·'), findsNothing);
        expect(find.text('0 (0.0%)'), findsWidgets);

        // Dragging down on the title header row (even halfway) dismisses completely.
        await tester.drag(
          find.text(StudioAndAttachmentStrings.contextInspectorTitle),
          const Offset(0.0, 220.0),
        );
        await tester.pumpAndSettle();
        expect(find.byType(ContextInspectorSheet), findsNothing);

        // QueueBottomSheet also caps desktop width and dismisses via drag handle.
        await tester.tap(find.byKey(const Key('open_queue_desktop')));
        await tester.pumpAndSettle();
        expect(
          tester.getSize(find.byType(QueueBottomSheet)).width,
          lessThanOrEqualTo(600.0),
        );
        await tester.drag(
          find.byKey(QueueBottomSheet.dragHandleKey),
          const Offset(0.0, 180.0),
        );
        await tester.pumpAndSettle();
        expect(find.byType(QueueBottomSheet), findsNothing);
      },
    );
  });
}
