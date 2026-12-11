import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/composer/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/models/slash_command.dart';
import 'package:ferrislm_app/src/features/composer/presentation/context_inspector_sheet.dart';
import 'package:ferrislm_app/src/features/composer/presentation/multimodal_attachment_sheet.dart';
import 'package:ferrislm_app/src/features/composer/presentation/queue_bottom_sheet.dart';
import 'package:ferrislm_app/src/features/composer/presentation/slash_commands_sheet.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _auditOutputDir = '/tmp/ferrislm_visual_audit';

enum _AuditViewport {
  desktop('desktop', Size(1280, 920)),
  tablet('tablet', Size(800, 920)),
  phone('phone', Size(390, 920)),
  ultraNarrow('ultra_narrow', Size(320, 920));

  const _AuditViewport(this.slug, this.size);
  final String slug;
  final Size size;
}

Future<void> _captureViewportPng(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String filename,
) async {
  final RenderRepaintBoundary boundary =
      boundaryKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
  final ByteData? byteData =
      await image.toByteData(format: ui.ImageByteFormat.png);
  image.dispose();
  expect(byteData, isNotNull);
  final Directory dir = Directory(_auditOutputDir);
  if (!dir.existsSync()) {
    dir.createSync(recursive: true);
  }
  final File file = File('${dir.path}/$filename');
  await file.writeAsBytes(byteData!.buffer.asUint8List(), flush: true);
}

Future<void> _pumpAcrossViewports(
  WidgetTester tester, {
  required String surfaceSlug,
  required Widget Function() builder,
}) async {
  for (final _AuditViewport vp in _AuditViewport.values) {
    final GlobalKey boundaryKey =
        GlobalKey(debugLabel: '${surfaceSlug}_${vp.slug}');
    tester.view.physicalSize = vp.size;
    tester.view.devicePixelRatio = 1.0;
    addTearDown(() {
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    });

    await tester.pumpWidget(
      ProviderScope(
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: AppTheme.dark(),
          home: RepaintBoundary(
            key: boundaryKey,
            child: Scaffold(body: builder()),
          ),
        ),
      ),
    );
    await tester.pump(const Duration(milliseconds: 250));
    await tester.pump(const Duration(milliseconds: 250));
    expect(tester.takeException(), isNull);

    await tester.runAsync(() async {
      await _captureViewportPng(
        tester,
        boundaryKey,
        '${surfaceSlug}_${vp.slug}.png',
      );
    });
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('ChatComposer renders across 4 viewports', (tester) async {
    await _pumpAcrossViewports(
      tester,
      surfaceSlug: 'composer_chat_composer',
      builder: () => Align(
        alignment: Alignment.bottomCenter,
        child: ChatComposer(
          isStreaming: false,
          totalContextTokens: 4280,
          onSubmit: (_) {},
          onStop: () {},
        ),
      ),
    );
  });

  testWidgets('ContextInspectorSheet renders across 4 viewports',
      (tester) async {
    const ContextBudgetKnown sampleBudget = ContextBudgetKnown(
      maxTokens: 32768,
      baseline: BaselineContextBreakdown(
        systemPromptTokens: 1240,
        toolsTokens: 2150,
        skillsTokens: 680,
        memoriesAndWorkspaceTokens: 920,
        attachmentsTokens: 480,
        perToolEntries: <ContextItemUsageEntry>[
          ContextItemUsageEntry(
            name: 'bash',
            category: ContextZoneCategory.toolSchemas,
            tokens: 420,
            cachedInZone0: true,
          ),
          ContextItemUsageEntry(
            name: 'file_edit',
            category: ContextZoneCategory.toolSchemas,
            tokens: 380,
            cachedInZone0: true,
          ),
        ],
        perSkillEntries: <ContextItemUsageEntry>[
          ContextItemUsageEntry(
            name: 'rust-refactor',
            category: ContextZoneCategory.skills,
            tokens: 340,
            cachedInZone0: true,
          ),
        ],
      ),
    );
    await _pumpAcrossViewports(
      tester,
      surfaceSlug: 'composer_context_inspector_sheet',
      builder: () => SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: ContextInspectorSheet(
          budget: sampleBudget,
          dynamicUsedTokens: 8420,
          onTriggerCompaction: (_) {},
        ),
      ),
    );
  });

  testWidgets('MultimodalAttachmentSheet renders across 4 viewports',
      (tester) async {
    await _pumpAcrossViewports(
      tester,
      surfaceSlug: 'composer_multimodal_attachment_sheet',
      builder: () => const SingleChildScrollView(
        child: MultimodalAttachmentSheet(),
      ),
    );
  });

  testWidgets('PromptHistorySheet renders across 4 viewports', (tester) async {
    final PromptHistoryController history = PromptHistoryController();
    history.recordSubmission('cargo test --workspace -- --test-threads=2');
    history.recordSubmission(
      'Explain how Radix KV caching preserves Zone 0 system prompt and tool schemas across turns.',
    );
    history.recordSubmission('/compact auto');
    await _pumpAcrossViewports(
      tester,
      surfaceSlug: 'composer_prompt_history_sheet',
      builder: () => PromptHistorySheet(
        controller: history,
        onInsertPrompt: (_) {},
        onSendPrompt: (_) {},
      ),
    );
  });

  testWidgets('QueueBottomSheet renders across 4 viewports', (tester) async {
    await _pumpAcrossViewports(
      tester,
      surfaceSlug: 'composer_queue_bottom_sheet',
      builder: () => const QueueBottomSheet(),
    );
  });

  testWidgets('SlashCommandsSheet renders across 4 viewports', (tester) async {
    await _pumpAcrossViewports(
      tester,
      surfaceSlug: 'composer_slash_commands_sheet',
      builder: () => SlashCommandsSheet(
        commands: SlashCommand.defaultCommands,
        onSelect: (_) {},
      ),
    );
  });
}
