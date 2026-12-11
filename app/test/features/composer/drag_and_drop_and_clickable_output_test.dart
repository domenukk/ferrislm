import 'dart:typed_data';

import 'package:ferrislm_app/src/core/constants/composer_constants.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_view.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/message_bubble_media_and_badges.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/trajectory_link_chip.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/models/trajectory_ref.dart';
import 'package:ferrislm_app/src/features/composer/presentation/attachment_preview_dialog.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/presentation/trajectory_ref_chip.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/workspace_browser.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _testScriptPath = 'scripts/deploy.py';
const String _testScriptFilename = 'deploy.py';
const String _testPrefillPath =
    '/usr/local/path/crates/flm-engine/src/prefill.rs#L10-L20';
const String _testPrefillExpectedCleanPath =
    'usr/local/path/crates/flm-engine/src/prefill.rs';
const String _testPrefillLabel = 'prefill.rs:10–20';
const String _testSubagentId = 'sub_research_01';
const String _testSubagentHandle = 'researcher';
const String _testSubagentRole = 'Codebase Researcher';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('Drag-and-Drop to Composer & Clickable Output Cards', () {
    testWidgets(
      '1. dragging a file into ChatComposer adds a @file:... TrajectoryRef chip with filename-only label and clicking opens workbench',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        const ProjectFileItem deployItem = ProjectFileItem(
          name: _testScriptFilename,
          path: _testScriptPath,
          isDirectory: false,
          sizeBytes: 512,
          content: 'print("deploy")',
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    Draggable<WorkspaceFileDropPayload>(
                      data: const WorkspaceFileDropPayload(
                        filePath: _testScriptPath,
                        displayName: _testScriptFilename,
                        snippet: 'print("deploy")',
                      ),
                      feedback: const Material(
                        child: Text(_testScriptFilename),
                      ),
                      child: const SizedBox(
                        key: Key('draggable_workspace_file_source'),
                        width: 120,
                        height: 40,
                        child: Center(child: Text(_testScriptFilename)),
                      ),
                    ),
                    WorkspaceFileItemTile(
                      item: deployItem,
                      isSelected: false,
                      isMobile: false,
                      onTap: () {},
                      onOpenHistory: () {},
                      onRunScript: () {},
                      onMenuAction: (_) {},
                    ),
                    const Expanded(child: SizedBox()),
                    ChatComposer(
                      isStreaming: false,
                      totalContextTokens: 0,
                      onSubmit: (_) {},
                      onStop: () {},
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Offset sourceCenter = tester.getCenter(
          find.byKey(const Key('draggable_workspace_file_source')),
        );
        final Offset targetCenter = tester.getCenter(
          find.byKey(const Key(ComposerConstants.composerKey)),
        );
        await tester.dragFrom(sourceCenter, targetCenter - sourceCenter);
        await tester.pumpAndSettle();

        final List<TrajectoryRef> refs =
            container.read(composerProvider).references;
        expect(refs, hasLength(1));
        expect(refs.single.handle, equals('@file:$_testScriptPath'));
        expect(refs.single.kind, equals(TrajectoryRefKind.workspaceFile));

        expect(find.byType(TrajectoryRefChip), findsOneWidget);
        expect(
          find.descendant(
            of: find.byType(TrajectoryRefChip),
            matching: find.text(_testScriptFilename),
          ),
          findsOneWidget,
        );
        expect(
          find.descendant(
            of: find.byType(TrajectoryRefChip),
            matching: find.text(_testScriptPath),
          ),
          findsNothing,
        );

        await tester.tap(
          find.byKey(const Key('trajectory_ref_chip_@file:scripts/deploy.py')),
        );
        await tester.pumpAndSettle();

        expect(
          container.read(selectedWorkspaceFilePathProvider),
          equals(_testScriptPath),
        );
      },
    );

    testWidgets(
      '2. dragging a subagent into ChatComposer adds a @subagent:... TrajectoryRef chip and clicking opens subagent context dialog',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    Draggable<SubagentDropPayload>(
                      data: const SubagentDropPayload(
                        subagentId: _testSubagentId,
                        handle: _testSubagentHandle,
                        role: _testSubagentRole,
                        status: 'Running',
                        modelId: 'edge0-8b',
                        snippet: 'Auditing markdown link spans.',
                      ),
                      feedback: const Material(
                        child: Text('@$_testSubagentHandle'),
                      ),
                      child: const SizedBox(
                        key: Key('draggable_subagent_source'),
                        width: 120,
                        height: 40,
                        child: Center(child: Text('@$_testSubagentHandle')),
                      ),
                    ),
                    const Expanded(child: SizedBox()),
                    ChatComposer(
                      isStreaming: false,
                      totalContextTokens: 0,
                      onSubmit: (_) {},
                      onStop: () {},
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Offset sourceCenter = tester.getCenter(
          find.byKey(const Key('draggable_subagent_source')),
        );
        final Offset targetCenter = tester.getCenter(
          find.byKey(const Key(ComposerConstants.composerKey)),
        );
        await tester.dragFrom(sourceCenter, targetCenter - sourceCenter);
        await tester.pumpAndSettle();

        final List<TrajectoryRef> refs =
            container.read(composerProvider).references;
        expect(refs, hasLength(1));
        expect(refs.single.handle, equals('@subagent:$_testSubagentHandle'));
        expect(refs.single.kind, equals(TrajectoryRefKind.subagent));
        expect(find.byType(TrajectoryRefChip), findsOneWidget);

        await tester.tap(
          find.byKey(
            const Key('trajectory_ref_chip_@subagent:$_testSubagentHandle'),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(TrajectoryRefPreviewDialog), findsOneWidget);
        expect(find.textContaining('Auditing markdown link spans.'),
            findsOneWidget);
      },
    );

    testWidgets(
      '3. dragging selected text into ChatComposer inserts trajectory quote link into the prompt',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    Draggable<SelectedTextDropPayload>(
                      data: const SelectedTextDropPayload(
                        selectedText: 'Zero-copy tensor slice alignment',
                        messageId: 'msg_42',
                        turnNumber: 3,
                        roleName: 'Assistant',
                      ),
                      feedback: const Material(
                        child: Text('Zero-copy tensor slice alignment'),
                      ),
                      child: const SizedBox(
                        key: Key('draggable_selected_text_source'),
                        width: 160,
                        height: 40,
                        child: Center(
                          child: Text('Zero-copy tensor slice alignment'),
                        ),
                      ),
                    ),
                    const Expanded(child: SizedBox()),
                    ChatComposer(
                      isStreaming: false,
                      totalContextTokens: 0,
                      onSubmit: (_) {},
                      onStop: () {},
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Offset sourceCenter = tester.getCenter(
          find.byKey(const Key('draggable_selected_text_source')),
        );
        final Offset targetCenter = tester.getCenter(
          find.byKey(const Key(ComposerConstants.composerKey)),
        );
        await tester.dragFrom(sourceCenter, targetCenter - sourceCenter);
        await tester.pumpAndSettle();

        final ComposerState composerState = container.read(composerProvider);
        expect(composerState.quoteLinks, hasLength(1));
        expect(
          composerState.quoteLinks.single.fullText,
          equals('Zero-copy tensor slice alignment'),
        );
        expect(find.byType(TrajectoryLinkChip), findsOneWidget);
      },
    );

    testWidgets(
      '4. dragging external photo (image/png) and voice clip (audio/wav) into ChatComposer adds attachments and TrajectoryMediaCard opens AttachmentPreviewDialog',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        final Uint8List pngBytes = Uint8List.fromList(<int>[
          0x89,
          0x50,
          0x4E,
          0x47,
          0x0D,
          0x0A,
          0x1A,
          0x0A,
        ]);
        final Uint8List wavBytes = Uint8List.fromList(<int>[
          0x52,
          0x49,
          0x46,
          0x46,
          0x24,
          0x00,
          0x00,
          0x00,
          0x57,
          0x41,
          0x56,
          0x45,
        ]);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    Draggable<ExternalMediaOrFileDropPayload>(
                      data: ExternalMediaOrFileDropPayload(
                        filename: 'diagram.png',
                        bytes: pngBytes,
                        mimeType: 'image/png',
                      ),
                      feedback: const Material(child: Text('diagram.png')),
                      child: const SizedBox(
                        key: Key('draggable_external_photo_source'),
                        width: 120,
                        height: 36,
                        child: Center(child: Text('diagram.png')),
                      ),
                    ),
                    Draggable<ExternalMediaOrFileDropPayload>(
                      data: ExternalMediaOrFileDropPayload(
                        filename: 'voice_note.wav',
                        bytes: wavBytes,
                        mimeType: 'audio/wav',
                      ),
                      feedback: const Material(child: Text('voice_note.wav')),
                      child: const SizedBox(
                        key: Key('draggable_external_audio_source'),
                        width: 120,
                        height: 36,
                        child: Center(child: Text('voice_note.wav')),
                      ),
                    ),
                    const Expanded(child: SizedBox()),
                    ChatComposer(
                      isStreaming: false,
                      totalContextTokens: 0,
                      onSubmit: (_) {},
                      onStop: () {},
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Offset targetCenter = tester.getCenter(
          find.byKey(const Key(ComposerConstants.composerKey)),
        );
        final Offset photoCenter = tester.getCenter(
          find.byKey(const Key('draggable_external_photo_source')),
        );
        await tester.dragFrom(photoCenter, targetCenter - photoCenter);
        await tester.pumpAndSettle();

        final Offset audioCenter = tester.getCenter(
          find.byKey(const Key('draggable_external_audio_source')),
        );
        await tester.dragFrom(audioCenter, targetCenter - audioCenter);
        await tester.pumpAndSettle();

        final List<AttachmentItem> attachments =
            container.read(composerProvider).attachments;
        expect(attachments, hasLength(2));
        expect(attachments[0].name, equals('diagram.png'));
        expect(attachments[0].isImage, isTrue);
        expect(attachments[1].name, equals('voice_note.wav'));
        expect(attachments[1].isAudio, isTrue);

        // Render both attachments in TrajectoryMediaCard and verify badges & preview dialog on tap
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    TrajectoryMediaCard(attachment: attachments[0]),
                    TrajectoryMediaCard(attachment: attachments[1]),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byIcon(Icons.photo_outlined), findsOneWidget);
        expect(find.byIcon(Icons.graphic_eq_rounded), findsOneWidget);

        await tester.tap(
          find.byKey(
            ValueKey<String>(
              MessageBubbleConstants.trajectoryMediaCardKey(attachments[0].id),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byType(AttachmentPreviewDialog), findsOneWidget);
        Navigator.of(tester.element(find.byType(AttachmentPreviewDialog)))
            .pop();
        await tester.pumpAndSettle();

        await tester.tap(
          find.byKey(
            ValueKey<String>(
              MessageBubbleConstants.trajectoryMediaCardKey(attachments[1].id),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byType(AttachmentPreviewDialog), findsOneWidget);
      },
    );

    testWidgets(
      '5. FlmMarkdownDocumentView renders filename-only pills for markdown file links and inline file spans and opens them in workbench on tap',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        const String markdown =
            'Inspect [crates/flm-engine/src/prefill.rs](file://$_testPrefillPath) and `$_testScriptPath`.';

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: FlmMarkdownDocumentView(
                  markdown: markdown,
                  scrollable: false,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          FlmInlineCodeSpanChip.formatFilenameOnlyLabel(_testPrefillPath),
          equals(_testPrefillLabel),
        );
        expect(
          FlmInlineCodeSpanChip.formatFilenameOnlyLabel(_testScriptPath),
          equals(_testScriptFilename),
        );

        expect(find.text(_testPrefillLabel), findsOneWidget);
        expect(find.text(_testScriptFilename), findsOneWidget);
        expect(find.text('crates/flm-engine/src/prefill.rs'), findsNothing);
        expect(find.text(_testScriptPath), findsNothing);

        await tester.tap(
          find.byKey(const Key('inline_code_file_pill_$_testPrefillPath')),
        );
        await tester.pumpAndSettle();
        expect(
          container.read(selectedWorkspaceFilePathProvider),
          equals(_testPrefillExpectedCleanPath),
        );

        // Wait past FlmInlineCodeSpanChip tap debounce window
        await tester.pump(
          const Duration(
              milliseconds: FlmInlineCodeSpanChip.tapDebounceMs + 20),
        );

        await tester.tap(
          find.byKey(const Key('inline_code_file_pill_$_testScriptPath')),
        );
        await tester.pumpAndSettle();
        expect(
          container.read(selectedWorkspaceFilePathProvider),
          equals(_testScriptPath),
        );
      },
    );
  });
}
