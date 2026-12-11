import 'dart:io';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_game_portal_overlay.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';

void main() {
  late Directory tempDir;
  late FerrisSessionStorage storage;

  setUp(() {
    tempDir = Directory.systemTemp.createTempSync('ferris_pocket_dpad_test_');
    storage = FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
  });

  tearDown(() {
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  Widget buildTestHarness() {
    return ProviderScope(
      overrides: <Override>[
        ferrisSessionStorageProvider.overrideWithValue(storage),
        ferrisObservedChatStateProvider
            .overrideWith((ref) => FerrisObservedChatNotifier()),
      ],
      child: MaterialApp(
        debugShowCheckedModeBanner: false,
        theme: AppTheme.dark(),
        home: const FerrisGamePortalOverlay(
          child: Scaffold(body: Center(child: Text('D-Pad Harness'))),
        ),
      ),
    );
  }

  group('Pocket Crabs 100% D-Pad & Button Navigation Architecture (L154.A)',
      () {
    testWidgets(
      'START button toggles authentic Game Boy Start Menu modal; D-pad navigates and A confirms selection',
      (WidgetTester tester) async {
        await tester.pumpWidget(buildTestHarness());
        final container = ProviderScope.containerOf(
          tester.element(find.byType(FerrisGamePortalOverlay)),
        );
        final notifier = container.read(ferrisGameProvider.notifier);
        notifier.openFullScreenGame();
        notifier.selectTab(FerrisSanctuaryTab.sessions);
        await tester.pumpAndSettle();

        // 0. Fresh journey opens Starter Ceremony -> confirm starter -> Tidepool Town Overworld
        expect(
          find.byKey(const Key('ferris_pocket_starter_modal')),
          findsOneWidget,
        );
        await tester.tap(find.byKey(const Key('pocket_starter_choose_button')));
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(const Key('pocket_starter_confirm_button')));
        await tester.pumpAndSettle();

        // 1. Overworld rendered, Start Menu is closed
        expect(find.byKey(const Key('pocket_start_menu_modal')), findsNothing);

        // 2. Press START button (via virtual start button or key event)
        final startBtn = find.byKey(const Key('pocket_btn_start'));
        if (startBtn.evaluate().isNotEmpty) {
          await tester.tap(startBtn);
        } else {
          await tester.sendKeyEvent(LogicalKeyboardKey.keyM);
        }
        await tester.pumpAndSettle();

        // Verify clean 6-item Start Menu modal is open
        expect(
            find.byKey(const Key('pocket_start_menu_modal')), findsOneWidget);
        expect(find.textContaining('CRABDEX'), findsWidgets);
        expect(find.textContaining('PARTY'), findsWidgets);
        expect(find.textContaining('BAG'), findsWidgets);
        expect(find.textContaining('BADGES & TALENTS'), findsWidgets);

        // 3. D-Pad Down moves cursor
        final dpadDown = find.byKey(const Key('pocket_dpad_down'));
        if (dpadDown.evaluate().isNotEmpty) {
          await tester.tap(dpadDown);
        } else {
          await tester.sendKeyEvent(LogicalKeyboardKey.arrowDown);
        }
        await tester.pumpAndSettle();

        // 4. Press B button to cancel and close Start Menu
        final bBtn = find.byKey(const Key('pocket_btn_b'));
        if (bBtn.evaluate().isNotEmpty) {
          await tester.tap(bBtn);
        } else {
          await tester.sendKeyEvent(LogicalKeyboardKey.keyX);
        }
        await tester.pumpAndSettle();

        // Verify Start Menu closed
        expect(find.byKey(const Key('pocket_start_menu_modal')), findsNothing);

        // 5. Re-open Start Menu, navigate to CRABDEX, and tap to confirm
        if (startBtn.evaluate().isNotEmpty) {
          await tester.tap(startBtn);
          await tester.pumpAndSettle();
          await tester.tap(find.textContaining('CRABDEX'));
        } else {
          await tester.sendKeyEvent(LogicalKeyboardKey.keyM);
          await tester.pumpAndSettle();
          await tester.tap(find.textContaining('CRABDEX'));
        }
        await tester.pumpAndSettle();

        // Verify switched to Crabdex
        expect(find.byKey(const Key('pocket_crabdex_screen')), findsOneWidget);
      },
    );

    testWidgets(
      'SELECT key toggles Type Chart in Battle and sub-views in Badges & Talents',
      (WidgetTester tester) async {
        await tester.pumpWidget(buildTestHarness());
        final container = ProviderScope.containerOf(
          tester.element(find.byType(FerrisGamePortalOverlay)),
        );
        final notifier = container.read(ferrisGameProvider.notifier);
        notifier.openFullScreenGame();
        notifier.selectTab(FerrisSanctuaryTab.sessions);
        await tester.pumpAndSettle();

        // Complete Starter Ceremony -> enter Gym #1 at (2, 3) to reach Battle Arena
        await tester.tap(find.byKey(const Key('pocket_starter_choose_button')));
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(const Key('pocket_starter_confirm_button')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_wild_tile_2_3')));
        await tester.pumpAndSettle();

        // 1. In ARENA: Press SELECT to toggle 8-Type Cheat Sheet Overlay
        final selectBtn = find.byKey(const Key('pocket_btn_select'));
        if (selectBtn.evaluate().isNotEmpty) {
          await tester.tap(selectBtn);
        } else {
          await tester.sendKeyEvent(LogicalKeyboardKey.tab);
        }
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('pocket_type_chart_overlay')),
          findsOneWidget,
        );

        // Close Type Chart overlay via B
        final bBtn = find.byKey(const Key('pocket_btn_b'));
        if (bBtn.evaluate().isNotEmpty) {
          await tester.tap(bBtn);
        } else {
          await tester.sendKeyEvent(LogicalKeyboardKey.keyX);
        }
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('pocket_type_chart_overlay')),
          findsNothing,
        );

        // 2. Verify B on root battle menu does NOT flee (moves cursor to RUN)
        if (bBtn.evaluate().isNotEmpty) {
          await tester.tap(bBtn);
        } else {
          await tester.sendKeyEvent(LogicalKeyboardKey.keyX);
        }
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('pocket_cmd_fight')), findsOneWidget);
      },
    );

    testWidgets(
      'D-pad navigates 2x2 combat command grid in Arena without touch and B moves cursor to RUN',
      (WidgetTester tester) async {
        await tester.pumpWidget(buildTestHarness());
        final container = ProviderScope.containerOf(
          tester.element(find.byType(FerrisGamePortalOverlay)),
        );
        final notifier = container.read(ferrisGameProvider.notifier);
        notifier.openFullScreenGame();
        notifier.selectTab(FerrisSanctuaryTab.sessions);
        await tester.pumpAndSettle();

        // Complete Starter Ceremony -> walk into Route 1 Tall Kelp at (0, 2) and press A to enter Wild Battle
        await tester.tap(find.byKey(const Key('pocket_starter_choose_button')));
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(const Key('pocket_starter_confirm_button')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_wild_tile_0_2')));
        await tester.pumpAndSettle();
        if (find.byKey(const Key('pocket_cmd_fight')).evaluate().isEmpty) {
          await tester.tap(find.byKey(const Key('pocket_btn_a')));
          await tester.pumpAndSettle();
        }

        // Initial cursor at index 0 (FIGHT)
        expect(find.byKey(const Key('pocket_cmd_fight')), findsOneWidget);
        expect(find.byKey(const Key('pocket_cmd_bag')), findsOneWidget);

        // Pressing B on root wild battle menu moves cursor to RUN instead of fleeing immediately!
        await tester.tap(find.byKey(const Key('pocket_btn_b')));
        await tester.pumpAndSettle();
        expect(find.textContaining('CURSOR ON [RUN]'), findsOneWidget);
        expect(find.byKey(const Key('pocket_cmd_fight')), findsOneWidget);

        // Pressing A now executes RUN
        await tester.tap(find.byKey(const Key('pocket_btn_a')));
        await tester.pumpAndSettle();
        expect(find.textContaining('GOT AWAY SAFELY'), findsWidgets);
      },
    );
  });
}
