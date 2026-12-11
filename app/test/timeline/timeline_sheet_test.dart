import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ferrislm_app/src/features/timeline/timeline_models.dart';
import 'package:ferrislm_app/src/features/timeline/timeline_sheet.dart';
import 'package:ferrislm_app/src/features/timeline/rewind_confirm_dialog.dart';

void main() {
  testWidgets('TimelineSheet renders mobile layout with nodes', (
    WidgetTester tester,
  ) async {
    tester.view.physicalSize = const Size(400, 800);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    final root = TurnTimelineNode(
      turnId: '1',
      branchId: 'main',
      promptSnippet: 'Hello',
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
            rewindPreviewState: const RewindPreviewState(),
          ),
        ),
      ),
    );

    expect(find.text('Timeline'), findsOneWidget);
    expect(find.text('Hello'), findsOneWidget);
    expect(find.text('1k'), findsOneWidget);
    expect(find.byIcon(Icons.token_rounded), findsOneWidget);
  });

  testWidgets('TimelineSheet displays Anonymous Mode warning', (
    WidgetTester tester,
  ) async {
    final root = TurnTimelineNode(
      turnId: '1',
      branchId: 'main',
      promptSnippet: 'Hello',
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
            isAnonymousMode: true,
            rewindPreviewState: const RewindPreviewState(),
          ),
        ),
      ),
    );

    expect(
      find.textContaining('Anonymous Mode: Workspace checkpoints are disabled'),
      findsOneWidget,
    );
  });

  testWidgets('Long press shows RewindConfirmDialog with side effects', (
    WidgetTester tester,
  ) async {
    tester.view.physicalSize = const Size(400, 800);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    final root = TurnTimelineNode(
      turnId: '1',
      branchId: 'main',
      promptSnippet: 'Hello',
      tokenCostBadge: '1k',
      touchedFilesCountBadge: 0,
      timestamp: DateTime.now(),
      childrenBranches: [],
    );

    final plan = RewindPlan(
      mode: RewindMode.continueOnly,
      filesRestored: [
        const FileChange(path: 'test.dart', changeType: FileChangeType.added),
      ],
      irreversible: [
        const SideEffectRecord(
          kind: SideEffectKind.shellExecution,
          description: 'shell cmd',
        ),
      ],
    );

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: TimelineSheet(
            rootNode: root,
            currentTurnId: '1',
            rewindPreviewState: RewindPreviewState(plan: plan),
          ),
        ),
      ),
    );

    await tester.longPress(find.text('Hello'));
    await tester.pumpAndSettle();

    expect(find.byType(RewindConfirmDialog), findsOneWidget);
    expect(find.text('Confirm Rewind'), findsOneWidget);
    expect(find.text('added test.dart'), findsOneWidget);
    expect(find.text('- shell cmd'), findsOneWidget);
  });
}
