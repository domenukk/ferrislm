import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/studio/models/artifact.dart';
import 'package:ferrislm_app/src/features/studio/models/studio_tab.dart';
import 'package:ferrislm_app/src/features/studio/presentation/adaptive_studio_sheet.dart';
import 'package:ferrislm_app/src/features/studio/presentation/artifact_mini_card.dart';
import 'package:ferrislm_app/src/features/studio/presentation/studio_header.dart';
import 'package:ferrislm_app/src/features/studio/presentation/studio_workbench.dart';
import 'package:ferrislm_app/src/features/studio/presentation/tablet_studio_drawer.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';

void main() {
  group('L27.7 / L27.10 — StudioNotifier State Management Tests', () {
    test(
        'opens artifact, updates active tab, scrubs versions, and handles diff mode',
        () {
      final container = ProviderContainer();
      addTearDown(container.dispose);

      final notifier = container.read(studioProvider.notifier);
      final artifact = ArtifactRecord(
        id: 'spec_1',
        title: 'Spec Document',
        kind: ArtifactKind.document,
        versions: [
          ArtifactVersion(
            versionNumber: 1,
            content: 'Initial spec',
            createdAt: DateTime.now(),
          ),
          ArtifactVersion(
            versionNumber: 2,
            content: 'Updated spec with architecture details',
            createdAt: DateTime.now(),
          ),
        ],
      );

      notifier.openArtifact(artifact);
      expect(container.read(studioProvider).isOpen, isTrue);
      expect(
        container.read(studioProvider).activeArtifact?.id,
        equals('spec_1'),
      );

      // Scrub version
      notifier.scrubVersion('spec_1', 1);
      expect(
        container.read(studioProvider).activeArtifact?.currentVersion,
        equals(1),
      );

      // Toggle diff
      notifier.toggleCompareDiff(enabled: true);
      expect(container.read(studioProvider).compareDiff, isTrue);

      // Change tab
      notifier.selectTab(StudioTab.source);
      expect(
        container.read(studioProvider).activeTab,
        equals(StudioTab.source),
      );

      // Snap point
      notifier.setSheetSnapPoint(0.92);
      expect(container.read(studioProvider).sheetSnapPoint, equals(0.92));

      // Full screen
      notifier.setFullScreen(true);
      expect(container.read(studioProvider).isFullScreen, isTrue);

      // Close
      notifier.closeStudio();
      expect(container.read(studioProvider).isOpen, isFalse);
    });
  });

  group('L27.8 / L27.10 — StudioHeader Widget Tests', () {
    testWidgets('renders title, kind badge, version pills, and diff button', (
      tester,
    ) async {
      int? selectedVersion;
      final artifact = ArtifactRecord(
        id: 'art_header',
        title: 'Design Document',
        kind: ArtifactKind.document,
        versions: [
          ArtifactVersion(
            versionNumber: 1,
            content: 'v1 content',
            createdAt: DateTime.now(),
          ),
          ArtifactVersion(
            versionNumber: 2,
            content: 'v2 content',
            createdAt: DateTime.now(),
          ),
        ],
        currentVersion: 2,
      );

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: StudioHeader(
                artifact: artifact,
                showTabs: true,
                onVersionSelected: (v) => selectedVersion = v,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Design Document'), findsOneWidget);
      expect(find.text('Document'), findsOneWidget);
      expect(find.text('v1'), findsOneWidget);
      expect(find.text('v2 • Latest'), findsOneWidget);
      expect(find.text('Compare Diff'), findsOneWidget);

      // Tap v1 pill
      await tester.tap(find.text('v1'));
      await tester.pumpAndSettle();
      expect(selectedVersion, equals(1));
    });
  });

  group('L27.10 — AdaptiveStudioSheet Bottom Sheet Tests', () {
    testWidgets('renders 3-snap-point bottom sheet and Exit Full Screen pill', (
      tester,
    ) async {
      final container = ProviderContainer();
      addTearDown(container.dispose);

      final artifact = ArtifactRecord.initial(
        id: 'art_sheet',
        title: 'Mobile Sheet Spec',
        kind: ArtifactKind.document,
        content: '# Mobile Spec\nDetails about bottom sheet.',
      );

      container.read(studioProvider.notifier).openArtifact(artifact);
      container.read(studioProvider.notifier).setFullScreen(true);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(home: Scaffold(body: AdaptiveStudioSheet())),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Mobile Sheet Spec'), findsOneWidget);
      expect(find.text('Exit Full Screen'), findsOneWidget);

      // Tap Exit Full Screen
      await tester.tap(find.text('Exit Full Screen'));
      await tester.pumpAndSettle();

      expect(container.read(studioProvider).isFullScreen, isFalse);
    });
  });

  group('L27.10 — StudioWorkbench Desktop Split-Pane Tests', () {
    testWidgets(
      'renders desktop right workbench with tab bar and close action',
      (tester) async {
        final container = ProviderContainer();
        addTearDown(container.dispose);

        final artifact = ArtifactRecord.initial(
          id: 'art_bench',
          title: 'Workbench Spec',
          kind: ArtifactKind.codeSnippet,
          content: 'console.log("hello");',
        );

        container.read(studioProvider.notifier).openArtifact(artifact);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  width: 1200,
                  height: 800,
                  child: StudioWorkbench(),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Workbench Spec'), findsOneWidget);
        expect(find.byIcon(Icons.close_rounded), findsOneWidget);

        await tester.tap(find.byIcon(Icons.close_rounded));
        await tester.pumpAndSettle();

        expect(container.read(studioProvider).isOpen, isFalse);
      },
    );
  });

  group('L27.10 — TabletStudioDrawer Layout Tests', () {
    testWidgets('renders tablet slide-over split drawer', (tester) async {
      final container = ProviderContainer();
      addTearDown(container.dispose);

      final artifact = ArtifactRecord.initial(
        id: 'art_tablet',
        title: 'Tablet Architecture',
        kind: ArtifactKind.document,
        content: '# Tablet Layout',
      );

      container.read(studioProvider.notifier).openArtifact(artifact);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 800,
                height: 600,
                child: TabletStudioDrawer(),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Tablet Architecture'), findsOneWidget);
    });
  });

  group('L27.11 — ArtifactMiniCard & FloatingStudioPill Tests', () {
    testWidgets('ArtifactMiniCard renders summary and opens studio on tap', (
      tester,
    ) async {
      var opened = false;
      final artifact = ArtifactRecord.initial(
        id: 'mini_1',
        title: 'API Reference',
        kind: ArtifactKind.document,
        content: 'Word one two three four five.',
      );

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: ArtifactMiniCard(
                artifact: artifact,
                onOpen: () => opened = true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('API Reference'), findsOneWidget);
      expect(find.textContaining('words'), findsOneWidget);
      expect(find.text('v1'), findsOneWidget);

      await tester.tap(find.byType(ArtifactMiniCard));
      await tester.pumpAndSettle();

      expect(opened, isTrue);
    });

    testWidgets(
      'FloatingStudioPill displays active artifact and triggers expansion',
      (tester) async {
        var pillTapped = false;
        final artifact = ArtifactRecord.initial(
          id: 'pill_1',
          title: 'Active Notebook',
          kind: ArtifactKind.dataSheet,
          content: 'col1,col2\n1,2',
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: FloatingStudioPill(
                artifact: artifact,
                onTap: () => pillTapped = true,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.textContaining('Active Notebook'), findsOneWidget);
        expect(find.text('Open'), findsOneWidget);

        await tester.tap(find.byKey(const Key('floating_studio_pill')));
        await tester.pumpAndSettle();

        expect(pillTapped, isTrue);
      },
    );
  });
}
