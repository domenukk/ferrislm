import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/markdown/flm_markdown_view.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/presentation/context_inspector_sheet.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/composer/providers/context_budget_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';

const String _artifactDirEnvVar = 'FLM_TEST_SCREENSHOT_DIR';

Future<void> _captureBoundaryIfArtifactDirExists(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String filename,
) async {
  await tester.runAsync(() async {
    final String? artifactPath = Platform.environment[_artifactDirEnvVar];
    if (artifactPath == null || artifactPath.isEmpty) {
      return;
    }
    final Directory dir = Directory(artifactPath);
    if (!dir.existsSync()) {
      return;
    }
    final RenderRepaintBoundary boundary = boundaryKey.currentContext!
        .findRenderObject()! as RenderRepaintBoundary;
    final ui.Image image = await boundary.toImage(pixelRatio: 2.0);
    final ByteData? byteData = await image.toByteData(
      format: ui.ImageByteFormat.png,
    );
    if (byteData != null) {
      final File file = File('${dir.path}/$filename');
      await file.writeAsBytes(byteData.buffer.asUint8List());
    }
  });
}

Future<void> _loadMaterialFonts() async {
  final String cacheRoot =
      File(Platform.resolvedExecutable).parent.parent.parent.path;
  final String fontsDir = Directory('$cacheRoot/material_fonts').existsSync()
      ? '$cacheRoot/material_fonts'
      : '$cacheRoot/artifacts/material_fonts';
  final Directory dir = Directory(fontsDir);
  if (!dir.existsSync()) {
    return;
  }

  for (final String family in <String>[
    'Roboto',
    'FlutterTest',
    'sans-serif',
    '.SF UI Text',
    '.SF Pro Text',
  ]) {
    final FontLoader loader = FontLoader(family);
    for (final String fontFile in <String>[
      'Roboto-Regular.ttf',
      'Roboto-Medium.ttf',
      'Roboto-Bold.ttf',
      'Roboto-Italic.ttf',
    ]) {
      final File f = File('${dir.path}/$fontFile');
      if (f.existsSync()) {
        final Uint8List bytes = f.readAsBytesSync();
        loader.addFont(Future<ByteData>.value(ByteData.view(bytes.buffer)));
      }
    }
    await loader.load();
  }

  final File iconFile = File('${dir.path}/MaterialIcons-Regular.otf');
  if (iconFile.existsSync()) {
    final Uint8List iconBytes = iconFile.readAsBytesSync();
    final FontLoader iconLoader = FontLoader('MaterialIcons');
    iconLoader.addFont(
      Future<ByteData>.value(ByteData.view(iconBytes.buffer)),
    );
    await iconLoader.load();
  }
}

void main() {
  setUpAll(() async {
    await _loadMaterialFonts();
  });

  testWidgets(
    'ContextInspectorSheet displays UTF-8 byte counts from Rust FFI and supports on-demand deep-dive into zones, skills, and tool schemas',
    (WidgetTester tester) async {
      await tester.binding.setSurfaceSize(const Size(960, 860));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendCapsProvider.overrideWith(
            (ref) async => const BackendCaps(
              supportsReasoning: true,
              supportsTools: true,
              maxContextLength: 131072,
              executionPath: ExecutionPath.mock,
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      await container.read(backendCapsProvider.future);
      final ContextBudget budget = container.read(contextBudgetProvider);
      expect(budget, isA<ContextBudgetKnown>());
      final ContextBudgetKnown knownBudget = budget as ContextBudgetKnown;
      final BaselineContextBreakdown baseline = knownBudget.baseline;

      expect(baseline.systemPromptTokens, greaterThan(0));
      expect(baseline.systemPromptBytes, greaterThan(0));
      expect(baseline.toolsTokens, greaterThan(0));
      expect(baseline.toolsBytes, greaterThan(0));
      expect(baseline.skillsTokens, greaterThan(0));
      expect(baseline.skillsBytes, greaterThan(0));
      expect(baseline.memoriesAndWorkspaceTokens, greaterThan(0));
      expect(baseline.memoriesAndWorkspaceBytes, greaterThan(0));
      expect(baseline.totalBaselineBytes, greaterThan(0));
      expect(baseline.perToolEntries, isNotEmpty);
      expect(baseline.perSkillEntries, isNotEmpty);

      final GlobalKey boundaryKey = GlobalKey();

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: RepaintBoundary(
            key: boundaryKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: Scaffold(
                body: SingleChildScrollView(
                  padding: const EdgeInsets.all(16.0),
                  child: ContextInspectorSheet(
                    budget: knownBudget,
                    dynamicUsedTokens: 420,
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // 1. Overview shows byte sizes on the base overhead subtitle, zone rows, and tool/skill tiles.
      expect(
        find.textContaining(formatCompactByteSize(baseline.totalBaselineBytes)),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('context_zone_row_systemPrompt')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('context_zone_row_toolSchemas')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('context_zone_row_skills')),
        findsOneWidget,
      );

      await _captureBoundaryIfArtifactDirExists(
        tester,
        boundaryKey,
        'context_inspector_01_overview_with_bytes.png',
      );

      // 2. Tap "System Prompt & Rules" zone row -> opens on-demand deep-dive dialog.
      await tester.tap(find.byKey(const Key('context_zone_row_systemPrompt')));
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('context_zone_deep_dive_dialog')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('context_deep_dive_metrics_pill')),
        findsOneWidget,
      );
      expect(
        find.textContaining(formatCompactByteSize(baseline.systemPromptBytes)),
        findsWidgets,
      );

      await _captureBoundaryIfArtifactDirExists(
        tester,
        boundaryKey,
        'context_inspector_02_system_prompt_deep_dive.png',
      );

      await tester.tap(find.byKey(const Key('context_deep_dive_close_btn')));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('context_zone_deep_dive_dialog')),
        findsNothing,
      );

      // 3. Tap a skill item ("code_review") -> opens SKILL.md deep-dive dialog.
      final Finder codeReviewTile = find.byKey(
        const Key('context_skill_item_code_review'),
      );
      await tester.ensureVisible(codeReviewTile);
      await tester.pumpAndSettle();
      await tester.tap(codeReviewTile);
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('context_zone_deep_dive_dialog')),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byKey(const Key('context_zone_deep_dive_dialog')),
          matching: find.textContaining('code_review'),
        ),
        findsWidgets,
      );

      await _captureBoundaryIfArtifactDirExists(
        tester,
        boundaryKey,
        'context_inspector_03_skill_deep_dive.png',
      );

      await tester.tap(find.byKey(const Key('context_deep_dive_close_btn')));
      await tester.pumpAndSettle();

      // 4. Tap the first tool item -> opens Tool Schema deep-dive dialog, then switch to Source mode.
      final String firstToolTarget =
          baseline.perToolEntries.first.drilldownTarget;
      final Finder firstToolTile = find.byKey(
        Key('context_tool_item_$firstToolTarget'),
      );
      await tester.ensureVisible(firstToolTile);
      await tester.pumpAndSettle();
      await tester.tap(firstToolTile);
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('context_zone_deep_dive_dialog')),
        findsOneWidget,
      );
      await tester.tap(find.byKey(const Key('context_deep_dive_mode_source')));
      await tester.pumpAndSettle();
      expect(find.byType(FlmHighlightedCodeView), findsOneWidget);

      await _captureBoundaryIfArtifactDirExists(
        tester,
        boundaryKey,
        'context_inspector_04_tool_schema_deep_dive.png',
      );

      await tester.tap(find.byKey(const Key('context_deep_dive_close_btn')));
      await tester.pumpAndSettle();

      // 5. Tap "Tool Schemas" zone row -> verify sub-item ChoiceChips switch between Overview and individual tools.
      final Finder toolsZoneRow = find.byKey(
        const Key('context_zone_row_toolSchemas'),
      );
      await tester.ensureVisible(toolsZoneRow);
      await tester.pumpAndSettle();
      await tester.tap(toolsZoneRow);
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('context_deep_dive_item_chip_tools')),
        findsOneWidget,
      );
      final Finder subItemChip = find.byKey(
        Key('context_deep_dive_item_chip_$firstToolTarget'),
      );
      expect(subItemChip, findsOneWidget);
      await tester.tap(subItemChip);
      await tester.pumpAndSettle();
      expect(
        find.descendant(
          of: find.byKey(const Key('context_zone_deep_dive_dialog')),
          matching: find.textContaining('Tool: $firstToolTarget'),
        ),
        findsOneWidget,
      );

      await tester.tap(find.byKey(const Key('context_deep_dive_close_btn')));
      await tester.pumpAndSettle();

      // 6. Verify adding an attachment updates attachmentsTokens, attachmentsBytes, and totalBaselineBytes live.
      final int beforeBaselineBytes =
          (container.read(contextBudgetProvider) as ContextBudgetKnown)
              .baseline
              .totalBaselineBytes;
      container.read(composerProvider.notifier).addAttachment(
            const AttachmentItem(
              id: 'att_spec_1',
              name: 'spec.md',
              mimeType: 'text/markdown',
              sizeBytes: 4096,
              contentHash: 'deadbeef',
              measuredTokens: 512,
            ),
          );
      final BaselineContextBreakdown afterAttachment =
          (container.read(contextBudgetProvider) as ContextBudgetKnown)
              .baseline;
      expect(afterAttachment.attachmentsTokens, equals(512));
      expect(afterAttachment.attachmentsBytes, equals(4096));
      expect(
        afterAttachment.totalBaselineBytes,
        equals(beforeBaselineBytes + 4096),
      );
    },
  );
}
