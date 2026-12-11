import 'package:ferrislm_app/src/core/constants/conversation_rail_constants.dart';
import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/shortcuts_help_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/conversation/models/conversation_item.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_search_bar.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_list_provider.dart';
import 'package:ferrislm_app/src/features/layout/presentation/shortcuts_help_dialog.dart';
import 'package:ferrislm_app/src/features/layout/providers/keybindings_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  setUp(ModalGate.resetForTesting);

  group('ShortcutsHelpDialog phone viewport & ScrollController isolation', () {
    testWidgets(
      'opens via ModalGate on 390x844 phone over PrimaryScrollController ListView without Scrollbar crash',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    Builder(
                      builder: (BuildContext context) => FilledButton(
                        onPressed: () => ShortcutsHelpDialog.show(context),
                        child: const Text('Show Shortcuts'),
                      ),
                    ),
                    Expanded(
                      child: ListView.builder(
                        primary: true,
                        itemCount: 30,
                        itemBuilder: (BuildContext context, int index) =>
                            ListTile(title: Text('Background row $index')),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.text('Show Shortcuts'));
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(ModalGate.activeModalCount, equals(1));
        expect(
          find.byKey(const Key(ShortcutsHelpConstants.shortcutsHelpDialogKey)),
          findsOneWidget,
        );

        final Scrollbar scrollbar = tester.widget<Scrollbar>(
          find.byKey(
            const Key(ShortcutsHelpConstants.shortcutsHelpScrollbarKey),
          ),
        );
        final SingleChildScrollView scrollView =
            tester.widget<SingleChildScrollView>(
          find.descendant(
            of: find.byKey(
              const Key(ShortcutsHelpConstants.shortcutsHelpDialogKey),
            ),
            matching: find.byType(SingleChildScrollView),
          ),
        );
        expect(scrollbar.controller, isNotNull);
        expect(scrollView.controller, same(scrollbar.controller));
        expect(scrollView.padding, equals(const EdgeInsets.only(right: 14.0)));

        final ProviderContainer container = ProviderScope.containerOf(
          tester.element(find.byType(ShortcutsHelpDialog)),
        );
        final KeybindingsState keybindingsState =
            container.read(keybindingsProvider);
        final int nonEmptyCount = KeyContextKind.values
            .where((k) => keybindingsState.entriesForContext(k).isNotEmpty)
            .length;
        final Finder dividersInDialog = find.descendant(
          of: find.byKey(
            const Key(ShortcutsHelpConstants.shortcutsHelpDialogKey),
          ),
          matching: find.byType(Divider),
        );
        expect(
          tester.widgetList(dividersInDialog).length,
          equals(nonEmptyCount - 1),
        );

        await tester.tap(
          find.byKey(
            const Key(ShortcutsHelpConstants.shortcutsHelpCloseButtonKey),
          ),
        );
        await tester.pumpAndSettle();
        expect(ModalGate.activeModalCount, equals(0));
      },
    );
  });

  group('ConversationSearchBar controller & clear behavior', () {
    testWidgets(
      'tapping clear button immediately clears TextField text and invokes onClear',
      (WidgetTester tester) async {
        String currentQuery = '';
        int clearCallCount = 0;

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: StatefulBuilder(
                builder: (BuildContext context, StateSetter setState) {
                  return ConversationSearchBar(
                    searchQuery: currentQuery,
                    onChanged: (String value) {
                      setState(() => currentQuery = value);
                    },
                    onClear: () {
                      clearCallCount += 1;
                      setState(() => currentQuery = '');
                    },
                  );
                },
              ),
            ),
          ),
        );

        final Finder textFieldFinder = find.byType(TextField);
        await tester.enterText(textFieldFinder, 'Vulkan');
        await tester.pumpAndSettle();

        expect(currentQuery, equals('Vulkan'));
        expect(
          tester.widget<TextField>(textFieldFinder).controller?.text,
          equals('Vulkan'),
        );
        expect(find.byIcon(Icons.clear), findsOneWidget);

        await tester.tap(find.byIcon(Icons.clear));
        await tester.pumpAndSettle();

        expect(clearCallCount, equals(1));
        expect(currentQuery, isEmpty);
        expect(
          tester.widget<TextField>(textFieldFinder).controller?.text,
          isEmpty,
        );
        expect(find.byIcon(Icons.clear), findsNothing);
      },
    );
  });

  group('ConversationRail in mobile drawer', () {
    testWidgets(
      'renders full 280dp drawer layout on 390x844 phone and New Chat pops drawer safely',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final DateTime now = DateTime.now();
        final MockBackendService backend = MockBackendService.instant(
          initialConversations: <ConversationSummary>[
            ConversationSummary(
              id: const ConversationId(field0: 'c1'),
              title: 'Mobile Drawer Chat 1',
              createdAt: BigInt.from(now.millisecondsSinceEpoch ~/ 1000),
              updatedAt: BigInt.from(now.millisecondsSinceEpoch ~/ 1000),
              messageCount: BigInt.from(2),
              activeBranch: const BranchId(field0: 'main'),
              preset: const PresetId(field0: 'default'),
            ),
            ConversationSummary(
              id: const ConversationId(field0: 'c2'),
              title: 'Mobile Drawer Chat 2',
              createdAt: BigInt.from(now.millisecondsSinceEpoch ~/ 1000),
              updatedAt: BigInt.from(now.millisecondsSinceEpoch ~/ 1000),
              messageCount: BigInt.from(4),
              activeBranch: const BranchId(field0: 'main'),
              preset: const PresetId(field0: 'default'),
            ),
          ],
        );

        final GlobalKey<ScaffoldState> scaffoldKey = GlobalKey<ScaffoldState>();

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
            ],
            child: MaterialApp(
              home: Scaffold(
                key: scaffoldKey,
                drawer: const Drawer(
                  width: LayoutConstants.railExpandedWidth,
                  child: SafeArea(
                    child: ConversationRail(showHeaderLogo: true),
                  ),
                ),
                body: const Center(child: Text('Chat Body')),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        scaffoldKey.currentState!.openDrawer();
        await tester.pumpAndSettle();

        expect(find.byType(ConversationRail), findsOneWidget);
        // Inside the 280dp drawer, ConversationRail is NOT forced into compact mode
        expect(
          find.byKey(const Key(ConversationRailConstants.compactHeaderRowKey)),
          findsNothing,
        );
        // Mobile phone rows omit cramped inline quick-action icons and expose actions via the overflow menu
        expect(
          find.byKey(Key(ConversationRailConstants.quickPinKey('c1'))),
          findsNothing,
        );
        expect(
          find.byKey(Key(ConversationRailConstants.contextMenuButtonKey('c1'))),
          findsOneWidget,
        );

        // Tapping New Chat pops the drawer and creates a conversation without unmounted ref.read errors
        await tester.tap(
          find.byKey(const Key(ConversationRailConstants.newChatButtonKey)),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(scaffoldKey.currentState!.isDrawerOpen, isFalse);

        final ProviderContainer container = ProviderScope.containerOf(
          tester.element(find.byType(Scaffold)),
        );
        expect(
          container.read(routerProvider).selectedConversationId,
          isNotNull,
        );
      },
    );

    test(
      'ConversationListState.copyWith(clearError: true) clears error and mergePaginatedSummaries preserves isArchived',
      () {
        final DateTime now = DateTime.now();
        final ConversationListState withError = ConversationListState(
          errorMessage: 'Network timeout',
        );
        expect(withError.errorMessage, equals('Network timeout'));
        final ConversationListState cleared =
            withError.copyWith(clearError: true);
        expect(cleared.errorMessage, isNull);

        final ConversationItem archivedItem = ConversationItem(
          id: 'conv_arch',
          title: 'Archived Thread',
          createdAt: now,
          updatedAt: now,
          lastActivityAt: now,
          messageCount: 3,
          activeBranch: 'main',
          preset: 'default',
          isArchived: true,
        );
        final List<ConversationItem> merged =
            ConversationPersistenceCoordinator.mergePaginatedSummaries(
          nextSummaries: <ConversationSummary>[
            ConversationSummary(
              id: const ConversationId(field0: 'conv_arch'),
              title: 'Archived Thread',
              createdAt: BigInt.from(now.millisecondsSinceEpoch ~/ 1000),
              updatedAt: BigInt.from(now.millisecondsSinceEpoch ~/ 1000),
              messageCount: BigInt.from(3),
              activeBranch: const BranchId(field0: 'main'),
              preset: const PresetId(field0: 'default'),
            ),
          ],
          existing: <ConversationItem>[archivedItem],
        );
        expect(merged.single.isArchived, isTrue);
      },
    );
  });
}
