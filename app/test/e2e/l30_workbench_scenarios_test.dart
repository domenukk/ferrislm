import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/timeline/timeline_models.dart';
import 'package:ferrislm_app/src/features/timeline/timeline_sheet.dart';
import 'package:ferrislm_app/src/features/timeline/rewind_confirm_dialog.dart';

import 'package:ferrislm_app/src/features/review/review_models.dart';
import 'package:ferrislm_app/src/features/review/recent_changes_view.dart';
import 'package:ferrislm_app/src/features/review/diff_view.dart';

import 'package:ferrislm_app/src/features/command_palette/command_palette_dialog.dart';
import 'package:ferrislm_app/src/features/command_palette/goal_setup_sheet.dart';

import 'package:ferrislm_app/src/features/platform/share_intake_sheet.dart';
import 'package:ferrislm_app/src/features/platform/capability_gap_card.dart';

void main() {
  group('JSON Fixtures Validation', () {
    final fixtures = [
      'e2e_subagent_swarm_attach_and_steer.json',
      'e2e_rewind_restore_and_branch.json',
      'e2e_change_review_comments_and_revert.json',
      'e2e_command_palette_and_skills.json',
      'e2e_share_intake_and_clipboard.json',
    ];

    for (final filename in fixtures) {
      test('validates $filename', () {
        final file = File('integration_test/fixtures/$filename');
        expect(file.existsSync(), isTrue);

        final content = file.readAsStringSync();
        final data = jsonDecode(content);

        expect(data, isA<Map<String, dynamic>>());
        expect(data['id'], isNotEmpty);

        final turns = data['turns'] as List?;
        expect(turns, isNotEmpty, reason: 'must have non-empty turns');

        final checkpoints = data['checkpoints'] as List?;
        expect(
          checkpoints,
          isNotEmpty,
          reason: 'must have non-empty assertions/checkpoints',
        );
      });
    }
  });

  group('Multi-Factor Responsive Verification Suite', () {
    const mobileFormat = Size(390, 844);
    const tabletFormat = Size(768, 1024);
    const desktopFormat = Size(1440, 900);

    for (final size in [mobileFormat, tabletFormat, desktopFormat]) {
      final modeName = size == mobileFormat
          ? 'Mobile'
          : (size == tabletFormat ? 'Tablet' : 'Desktop');

      testWidgets('Responsive $modeName: TimelineSheet & RewindConfirmDialog', (
        WidgetTester tester,
      ) async {
        tester.view.physicalSize = size;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final root = TurnTimelineNode(
          turnId: '1',
          branchId: 'main',
          promptSnippet: 'Hello multi-factor timeline',
          tokenCostBadge: '1k',
          touchedFilesCountBadge: 0,
          timestamp: DateTime.now(),
          childrenBranches: [],
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: TimelineSheet(
                rootNode: root,
                currentTurnId: '1',
                rewindPreviewState: RewindPreviewState(
                  plan: RewindPlan(
                    mode: RewindMode.restoreAndContinue,
                    filesRestored: [],
                    irreversible: [
                      const SideEffectRecord(
                        kind: SideEffectKind.networkMutation,
                        description: 'POST /data',
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );

        expect(find.text('Timeline'), findsOneWidget);

        if (size.width < 600) {
          expect(find.text('Hello multi-factor timeline'), findsOneWidget);
          await tester.longPress(find.text('Hello multi-factor timeline'));
        }

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: RewindConfirmDialog(
                plan: RewindPlan(
                  mode: RewindMode.restoreAndContinue,
                  filesRestored: [
                    const FileChange(
                        path: 'core.rs', changeType: FileChangeType.added),
                  ],
                  irreversible: [
                    const SideEffectRecord(
                      kind: SideEffectKind.shellExecution,
                      description: 'cargo build',
                    ),
                  ],
                ),
                conversationId: 'c1',
                branchId: 'b1',
                turnId: 't1',
              ),
            ),
          ),
        );

        await tester.pumpAndSettle();

        expect(find.text('Confirm Rewind'), findsWidgets);
        expect(find.text('added core.rs'), findsWidgets);
        expect(find.text('- cargo build'), findsWidgets);
      });

      testWidgets('Responsive $modeName: RecentChangesView & DiffView', (
        WidgetTester tester,
      ) async {
        tester.view.physicalSize = size;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final change = FileChangeSet(
          turnId: '1',
          authorRunText: 'agent',
          timestamp: DateTime.now(),
          isApproved: false,
          filePath: 'lib/main.dart',
          hunks: [
            DiffHunk(
              header: '@@ -1 +1 @@',
              lines: [
                const AddedDiffLine(newLineNumber: 1, text: 'added code'),
              ],
            ),
          ],
          comments: [
            const ReviewCommentModel(
              id: 'c',
              lineNumber: 1,
              text: 'nice',
              isObsolete: true,
            ),
          ],
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Column(
                children: [
                  Expanded(child: RecentChangesView(changes: [change])),
                  Expanded(child: DiffView(changeSet: change)),
                ],
              ),
            ),
          ),
        );

        expect(find.text('lib/main.dart'), findsWidgets);
        expect(find.text('added code'), findsOneWidget);
        expect(find.textContaining('Anchor Obsolete'), findsOneWidget);
      });

      testWidgets(
        'Responsive $modeName: CommandPaletteModal & /goal setup sheet',
        (WidgetTester tester) async {
          tester.view.physicalSize = size;
          tester.view.devicePixelRatio = 1.0;
          addTearDown(tester.view.resetPhysicalSize);
          addTearDown(tester.view.resetDevicePixelRatio);

          await tester.pumpWidget(
            MaterialApp(
              home: Scaffold(
                body: CommandPaletteModal(
                  isAnonymousMode: false,
                  onCommandSelected: (_) {},
                ),
              ),
            ),
          );

          await tester.enterText(find.byType(TextField), 'goal');
          await tester.pump();

          expect(find.text('/goal'), findsOneWidget);
          await tester.pumpWidget(
            MaterialApp(
              home: Scaffold(body: GoalSetupSheet(onSubmit: (a, b, c) {})),
            ),
          );
          await tester.pumpAndSettle();

          expect(find.byType(GoalSetupSheet), findsOneWidget);
          expect(find.text('Start Goal'), findsOneWidget);
        },
      );

      testWidgets(
        'Responsive $modeName: ShareIntakeSheet & VisionCapabilityGapCard',
        (WidgetTester tester) async {
          tester.view.physicalSize = size;
          tester.view.devicePixelRatio = 1.0;
          addTearDown(tester.view.resetPhysicalSize);
          addTearDown(tester.view.resetDevicePixelRatio);

          await tester.pumpWidget(
            MaterialApp(
              home: Scaffold(
                body: Column(
                  children: [
                    Expanded(
                      child: ShareIntakeSheet(
                        payload: SharedUrl(Uri.parse('https://example.com')),
                      ),
                    ),
                    Expanded(
                      child: VisionCapabilityGapCard(
                        modelName: 'claude-3-haiku',
                        onSwitchModel: () {},
                        onRemoveAttachments: () {},
                      ),
                    ),
                  ],
                ),
              ),
            ),
          );

          expect(find.text('Incoming Share'), findsOneWidget);
          expect(find.textContaining('Fetch & Summarize'), findsOneWidget);
          expect(
            find.textContaining('claude-3-haiku cannot read images'),
            findsOneWidget,
          );
          expect(
            find.textContaining('Remove Image Attachments'),
            findsOneWidget,
          );
        },
      );
    }
  });
}
