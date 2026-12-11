import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/counted_noun.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/layout/presentation/desktop_inspector.dart';
import 'package:ferrislm_app/src/features/layout/providers/desktop_layout_provider.dart';
import 'package:ferrislm_app/src/features/swarm/run_tree_sheet.dart';
import 'package:ferrislm_app/src/features/timeline/branch_graph_view.dart';

import '../../support/seeded_chat.dart';
import '../../support/test_fonts.dart';

/// An empty workbench tab used to invent a row to fill itself — a
/// "Session Initialized (Root Checkpoint)" turn (D33) and a "Primary Agent
/// Supervisor" run (D32) — under a header band that simultaneously reported
/// zero of them. The tabs now show an explicit empty state, and the band
/// counts what is on screen instead of restating the tab's own name (D34).
void main() {
  const Size kViewport = Size(900.0, 900.0);
  const Key kTimelineEmptyKey = Key('inspector_timeline_empty');
  const Key kAgentsEmptyKey = Key('inspector_agents_empty');
  const Key kDiffsEmptyKey = Key('inspector_diffs_empty');
  const String kSyntheticTurnLabel = 'Session Initialized';
  const String kSyntheticRunLabel = 'Primary Agent Supervisor';
  const int kSeededTurnCount = 1;

  setUpAll(loadRealTestFonts);

  Future<void> pumpTab(
    WidgetTester tester,
    DesktopWorkbenchTab tab, {
    ChatState chat = const ChatState(),
  }) async {
    tester.view.physicalSize = kViewport;
    tester.view.devicePixelRatio = 1.0;
    addTearDown(() {
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    });

    final ProviderContainer container = ProviderContainer(
      overrides: <Override>[
        backendServiceProvider.overrideWithValue(MockBackendService()),
        chatProvider.overrideWith((Ref ref) => SeededChatNotifier(chat)),
      ],
    );
    addTearDown(container.dispose);
    container.read(desktopLayoutProvider.notifier).selectTab(tab);

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: AppTheme.dark(),
          home: Scaffold(body: DesktopInspector(width: kViewport.width)),
        ),
      ),
    );
    await tester.pump(const Duration(milliseconds: 250));
  }

  group('Empty tabs say they are empty instead of inventing a row', () {
    testWidgets('Timeline invents no root turn', (WidgetTester tester) async {
      await pumpTab(tester, DesktopWorkbenchTab.timeline);

      expect(find.byKey(kTimelineEmptyKey), findsOneWidget);
      expect(find.byType(BranchGraphView), findsNothing);
      expect(find.textContaining(kSyntheticTurnLabel), findsNothing);
      expect(find.text(StringConstants.timelineEmptyTitle), findsOneWidget);
    });

    testWidgets('Agents invents no supervisor run',
        (WidgetTester tester) async {
      await pumpTab(tester, DesktopWorkbenchTab.swarm);

      expect(find.byKey(kAgentsEmptyKey), findsOneWidget);
      expect(find.byType(RunTreeSheet), findsNothing);
      expect(find.textContaining(kSyntheticRunLabel), findsNothing);
      expect(find.text(StringConstants.agentsEmptyTitle), findsOneWidget);
    });

    testWidgets('Diffs shows only its empty state',
        (WidgetTester tester) async {
      await pumpTab(tester, DesktopWorkbenchTab.diffReview);

      expect(find.byKey(kDiffsEmptyKey), findsOneWidget);
      expect(find.text(StringConstants.noRecentChanges), findsOneWidget);
    });
  });

  group('A populated header band counts contents, not the tab', () {
    testWidgets('Diffs band names the changed file count',
        (WidgetTester tester) async {
      await pumpTab(
        tester,
        DesktopWorkbenchTab.diffReview,
        chat: chatStateWithOneFileDiff(),
      );

      expect(
        find.text(CountedNoun.changedFile.countLabel(kSeededTurnCount)),
        findsOneWidget,
      );
      expect(
        find.text(DesktopWorkbenchTab.diffReview.label),
        findsOneWidget,
        reason: 'only the tab strip may say "Diffs"',
      );
    });

    testWidgets('Timeline band names the turn count',
        (WidgetTester tester) async {
      await pumpTab(
        tester,
        DesktopWorkbenchTab.timeline,
        chat: chatStateWithOneFileDiff(),
      );

      expect(
        find.text(CountedNoun.turn.countLabel(kSeededTurnCount)),
        findsOneWidget,
      );
      expect(
        find.text(DesktopWorkbenchTab.timeline.label),
        findsOneWidget,
        reason: 'only the tab strip may say "Timeline"',
      );
    });
  });
}
