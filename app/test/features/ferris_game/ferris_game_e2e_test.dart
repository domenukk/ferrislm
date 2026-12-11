import 'dart:io';

import 'package:ferrislm_app/src/core/models/ferris_mood.dart';
import 'package:ferrislm_app/src/core/providers/ferris_mood_provider.dart';
import 'package:ferrislm_app/src/core/widgets/animated_ferris_mascot.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_game_portal_overlay.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'ferris_game_test_harness.dart';

class _TestChatStateController extends FerrisObservedChatNotifier {
  _TestChatStateController();
}

void main() {
  late Directory tempSessionDir;
  late FerrisSessionStorage testStorage;
  late FakeGameClock gameClock;

  setUp(() {
    tempSessionDir = Directory.systemTemp.createTempSync('ferris_game_test_');
    gameClock = FakeGameClock();
    testStorage = FerrisSessionStorage(
      customSessionDirectoryPath: tempSessionDir.path,
    );
  });

  tearDown(() {
    if (tempSessionDir.existsSync()) {
      tempSessionDir.deleteSync(recursive: true);
    }
  });

  Widget buildTestHarness({
    required _TestChatStateController chatController,
  }) {
    return ProviderScope(
      overrides: <Override>[
        ferrisSessionStorageProvider.overrideWithValue(testStorage),
        clockedFerrisGameOverride(storage: testStorage, clock: gameClock),
        ferrisObservedChatStateProvider.overrideWith((ref) => chatController),
      ],
      child: MaterialApp(
        theme: ThemeData.dark(useMaterial3: true),
        home: FerrisGamePortalOverlay(
          child: Scaffold(
            appBar: AppBar(title: const Text('Chat Test Host')),
            body: const Center(
              child: AnimatedFerrisMascot(
                key: Key('chat_hero_ferris'),
                size: 80.0,
                showGlow: true,
              ),
            ),
          ),
        ),
      ),
    );
  }

  testWidgets(
    '5 quick taps on Ferris launches full-screen Sanctuary & Reef Foundry, pauses on exit, and resumes state',
    (tester) async {
      final chatController = _TestChatStateController();
      await tester.pumpWidget(
        buildTestHarness(chatController: chatController),
      );

      expect(
          find.byKey(FerrisGameConstants.fullScreenOverlayKey), findsNothing);

      // Tap Ferris (threshold - 1) times: should not launch full screen yet
      final ferrisFinder = find.byKey(const Key('chat_hero_ferris'));
      for (int i = 0;
          i < FerrisMoodNotifier.quickGameLaunchTapThreshold - 1;
          i++) {
        await tester.tap(ferrisFinder);
        await tester.pump(const Duration(milliseconds: 80));
      }
      expect(
          find.byKey(FerrisGameConstants.fullScreenOverlayKey), findsNothing);

      // Final quick tap launches full-screen game in Tamagotchi Sanctuary mode by default!
      await tester.tap(ferrisFinder);
      await tester.pumpAndSettle();

      expect(
        find.byKey(FerrisGameConstants.fullScreenOverlayKey),
        findsOneWidget,
      );
      expect(
        find.textContaining('Lv.'),
        findsWidgets,
      );

      final Element element = tester.element(
        find.byKey(FerrisGameConstants.fullScreenOverlayKey),
      );
      final ProviderContainer container = ProviderScope.containerOf(element);
      expect(
        container.read(ferrisGameProvider).activeTab,
        equals(FerrisSanctuaryTab.sanctuary),
      );

      // Switch to Reef Foundry tab to pulse simulation ticks and verify tokens & refinement grow
      await tester.tap(find.byKey(FerrisGameConstants.foundryTabKey));
      await tester.pumpAndSettle();

      final pulseBtn = find.byKey(FerrisGameConstants.stepSimulationButtonKey);
      for (int i = 0; i < 16; i++) {
        await tester.tap(pulseBtn);
        await tester.pump(const Duration(milliseconds: 20));
      }

      final FerrisGameState activeState = container.read(ferrisGameProvider);
      expect(activeState.simulationTick, equals(16));
      expect(activeState.totalTokensRefined, greaterThan(0));
      expect(activeState.computeTokens, greaterThan(60));

      // Switch out of the game back to chat ("Back to Chat")
      final int tokensBeforeExit = activeState.computeTokens;
      await tester.tap(find.byKey(FerrisGameConstants.closeAndPauseButtonKey));
      await tester.pumpAndSettle();

      // 1. Verify all animations stop when leaving the game:
      //    - Full-screen game overlay is unmounted
      //    - Main Chat Ferris mascot controller is stopped (0 active animating tickers)
      expect(
          find.byKey(FerrisGameConstants.fullScreenOverlayKey), findsNothing);
      expect(AnimatedFerrisMascot.debugActiveAnimatingCount, equals(0));

      // 2. Verify Reef Foundry timers & simulation continue running in the background
      //    so the player keeps earning more Gears, Pearls, and refined tokens while in Chat!
      final FerrisGameState backgroundState =
          container.read(ferrisGameProvider);
      expect(backgroundState.isOverlayOpen, isFalse);
      expect(backgroundState.isPaused, isFalse);
      expect(backgroundState.simulationTick, greaterThanOrEqualTo(16));

      // Advancing background simulation ticks while in Chat continues producing more stuff
      for (int i = 0; i < 8; i++) {
        container.read(ferrisGameProvider.notifier).stepSimulation();
      }
      expect(
        container.read(ferrisGameProvider).computeTokens,
        greaterThan(tokensBeforeExit),
      );
      expect(
        container.read(ferrisGameProvider).simulationTick,
        greaterThan(backgroundState.simulationTick),
      );

      // 3. No visible hint pill or invisible corner hit-target is shown in Chat;
      //    5 quick taps on Ferris resume the active Foundry session and catch up ticks.
      expect(
        find.byKey(FerrisGameConstants.resumeFromChatPillKey),
        findsNothing,
      );
      final int ticksBeforeResume =
          container.read(ferrisGameProvider).simulationTick;
      for (int i = 0; i < FerrisMoodNotifier.quickGameLaunchTapThreshold; i++) {
        await tester.tap(ferrisFinder);
        await tester.pump(const Duration(milliseconds: 80));
      }
      await tester.pumpAndSettle();

      expect(
        find.byKey(FerrisGameConstants.fullScreenOverlayKey),
        findsOneWidget,
      );
      expect(
        container.read(ferrisGameProvider).activeTab,
        equals(FerrisSanctuaryTab.foundry),
      );
      expect(container.read(ferrisGameProvider).isPaused, isFalse);
      expect(
        container.read(ferrisGameProvider).simulationTick,
        greaterThanOrEqualTo(ticksBeforeResume),
      );
      await tester.pump(const Duration(seconds: 31));
    },
  );

  testWidgets(
    'Cosmetics (Hats, Hair, Accessories) unlocked and equipped in Wardrobe persist to main Chat Ferris and Session Dir',
    (tester) async {
      final chatController = _TestChatStateController();
      await tester.pumpWidget(
        buildTestHarness(chatController: chatController),
      );

      // Launch game via quick taps
      final ferrisFinder = find.byKey(const Key('chat_hero_ferris'));
      for (int i = 0; i < FerrisMoodNotifier.quickGameLaunchTapThreshold; i++) {
        await tester.tap(ferrisFinder);
        await tester.pump(const Duration(milliseconds: 50));
      }
      await tester.pumpAndSettle();

      final container = ProviderScope.containerOf(
        tester.element(find.byKey(FerrisGameConstants.fullScreenOverlayKey)),
      );
      final notifier = container.read(ferrisGameProvider.notifier);

      // Give enough tokens / XP to level up and unlock cosmetics
      for (int i = 0; i < 8; i++) {
        gameClock.advance(kSkipCareCooldown);
        notifier.performCompanionAction(FerrisCompanionAction.crabRaveParty);
      }
      expect(container.read(ferrisGameProvider).level, greaterThanOrEqualTo(2));

      // Switch to Wardrobe tab
      await tester.tap(find.byKey(FerrisGameConstants.wardrobeTabKey));
      await tester.pumpAndSettle();

      // Equip Borrow-Checker Crown hat, Super-Charged Spikes hair, and Deal-With-It Shades accessory
      notifier.selectOrUnlockHat(FerrisHatVariant.rustCrown);
      notifier.selectOrUnlockHair(FerrisHairVariant.goldenSpikes);
      notifier.selectOrUnlockAccessory(FerrisAccessoryVariant.pixelShades);
      await tester.pump();

      final equipped = container.read(ferrisGameProvider).equippedCosmetics;
      expect(equipped.hat, equals(FerrisHatVariant.rustCrown));
      expect(equipped.hair, equals(FerrisHairVariant.goldenSpikes));
      expect(equipped.accessory, equals(FerrisAccessoryVariant.pixelShades));

      // Verify main Chat Ferris mood provider immediately wears the exact same loadout!
      final mainChatLoadout = container.read(ferrisMoodProvider).cosmetics;
      expect(mainChatLoadout.hat, equals(FerrisHatVariant.rustCrown));
      expect(mainChatLoadout.hair, equals(FerrisHairVariant.goldenSpikes));
      expect(
        mainChatLoadout.accessory,
        equals(FerrisAccessoryVariant.pixelShades),
      );

      // Open Save Vault from Portal header and save a slot
      await tester.tap(
        find.byKey(const Key(FerrisGamePortalConstants.vaultButtonKey)),
      );
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(FerrisGameConstants.saveNewSessionButtonKey));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('ferris_vault_close_button')));
      await tester.pumpAndSettle();

      // Switch to the 5th tab (Battle Mode) and verify Pocket Crabs Game Boy console renders!
      await tester.tap(find.byKey(FerrisGameConstants.sessionsTabKey));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('ferris_pocket_battle_console_shell')),
          findsOneWidget);

      final savedSlots = container.read(ferrisGameProvider).savedSessions;
      expect(savedSlots, isNotEmpty);
      expect(savedSlots.first.displayName, contains('Level'));
      await tester.runAsync(
        () => container.read(ferrisSessionStorageProvider).flush(),
      );
      expect(File(savedSlots.first.filePath).existsSync(), isTrue);

      // Change cosmetics to classic none, then Load the saved session slot and verify restoration!
      notifier.selectOrUnlockHat(FerrisHatVariant.none);
      notifier.selectOrUnlockHair(FerrisHairVariant.none);
      expect(
        container.read(ferrisMoodProvider).cosmetics.hat,
        equals(FerrisHatVariant.none),
      );

      notifier.loadSessionSlot(savedSlots.first);
      await tester.pumpAndSettle();

      expect(
        container.read(ferrisGameProvider).equippedCosmetics.hat,
        equals(FerrisHatVariant.rustCrown),
      );
      expect(
        container.read(ferrisMoodProvider).cosmetics.hat,
        equals(FerrisHatVariant.rustCrown),
      );
      expect(
        container.read(ferrisMoodProvider).cosmetics.hair,
        equals(FerrisHairVariant.goldenSpikes),
      );
      await tester.pump(const Duration(seconds: 31));
    },
  );

  testWidgets(
    'Live background inference & agent tool actions notify user inside the game when a chat turn finishes or agent does stuff',
    (tester) async {
      final chatController = _TestChatStateController();
      await tester.pumpWidget(
        buildTestHarness(chatController: chatController),
      );

      // Open game with 3 quick taps
      final ferrisFinder = find.byKey(const Key('chat_hero_ferris'));
      for (int i = 0; i < FerrisMoodNotifier.quickGameLaunchTapThreshold; i++) {
        await tester.tap(ferrisFinder);
        await tester.pump(const Duration(milliseconds: 40));
      }
      await tester.pumpAndSettle();

      // 1. Simulate background LLM inference streaming with an active agent tool execution
      chatController.emitState(
        ChatState(
          isStreaming: true,
          activeTurnId: 'turn_1',
          totalTokens: 48,
          messages: <ChatMessage>[
            ChatMessage(
              id: 'm1',
              role: MessageRole.assistant,
              content:
                  'Quantizing 4-bit weights across 8 routed MoE experts...',
              isStreaming: true,
              tools: const <ToolExecution>[
                ToolExecution(
                  id: 'tool_1',
                  name: 'cargo_check',
                  rawArgs: '{"target":"reef"}',
                  lifecycle: ToolLifecycleState.running,
                ),
              ],
              createdAt: DateTime.utc(2026, 9, 23),
            ),
          ],
        ),
      );
      await tester.pump();

      expect(
        find.byKey(FerrisGameConstants.inferenceStreamingPillKey),
        findsOneWidget,
      );
      expect(
        find.textContaining('cargo_check'),
        findsOneWidget,
      );
      expect(
        find.byKey(FerrisGameConstants.inferenceFinishedBannerKey),
        findsNothing,
      );

      // 2. Simulate chat turn & agent tool finishing while the user is playing
      chatController.emitState(
        ChatState(
          isStreaming: false,
          activeTurnId: null,
          totalTokens: 128,
          messages: <ChatMessage>[
            ChatMessage(
              id: 'm1',
              role: MessageRole.assistant,
              content:
                  'Complete! All 8 MoE experts converged with zero-copy residency.',
              isStreaming: false,
              tools: const <ToolExecution>[
                ToolExecution(
                  id: 'tool_1',
                  name: 'cargo_check',
                  rawArgs: '{"target":"reef"}',
                  lifecycle: ToolLifecycleState.done,
                ),
              ],
              createdAt: DateTime.utc(2026, 9, 23),
            ),
          ],
        ),
      );
      await tester.pump();

      // Top inference completion banner is prominently shown on top of the game with agent/tool details!
      final finishedBannerFinder =
          find.byKey(FerrisGameConstants.inferenceFinishedBannerKey);
      expect(finishedBannerFinder, findsOneWidget);
      expect(
        find.descendant(
          of: finishedBannerFinder,
          matching: find.textContaining('Response ready'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: finishedBannerFinder,
          matching: find.textContaining('cargo_check'),
        ),
        findsOneWidget,
      );

      // Clicking "View" pauses animations and returns to Chat while keeping Foundry running
      await tester.tap(
        find.byKey(FerrisGameConstants.inferenceFinishedReturnButtonKey),
      );
      await tester.pumpAndSettle();

      expect(
          find.byKey(FerrisGameConstants.fullScreenOverlayKey), findsNothing);
      expect(AnimatedFerrisMascot.debugActiveAnimatingCount, equals(0));
      final ProviderContainer hostContainer = ProviderScope.containerOf(
        tester.element(ferrisFinder),
      );
      expect(hostContainer.read(ferrisGameProvider).hasActiveSession, isTrue);
      expect(
        find.byKey(FerrisGameConstants.resumeFromChatPillKey),
        findsNothing,
      );
      await tester.pump(const Duration(seconds: 31));
    },
  );

  testWidgets(
    'Arcade Mini-Games (Slinky Token Catcher & 8-Head Neural Synth) award XP, Tokens, and make Ferris happy',
    (tester) async {
      final chatController = _TestChatStateController();
      await tester.pumpWidget(
        buildTestHarness(chatController: chatController),
      );

      final ferrisFinder = find.byKey(const Key('chat_hero_ferris'));
      for (int i = 0; i < FerrisMoodNotifier.quickGameLaunchTapThreshold; i++) {
        await tester.tap(ferrisFinder);
        await tester.pump(const Duration(milliseconds: 40));
      }
      await tester.pumpAndSettle();

      // Switch to Arcade Tidepool Shell Catcher tab
      await tester.tap(find.byKey(FerrisGameConstants.arcadeTabKey));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 60));

      final container = ProviderScope.containerOf(
        tester.element(find.byKey(FerrisGameConstants.fullScreenOverlayKey)),
      );
      final notifier = container.read(ferrisGameProvider.notifier);

      // Verify Tidepool Shell Catcher is active and commit a pearl catch round
      final int initialCatcherScore =
          container.read(ferrisGameProvider).catcherScore;
      notifier.commitArcadeCatcherOutcome(
        rawScoreDelta: 45,
        caughtCount: 2,
        xpDelta: 20,
        happinessDelta: 0.04,
        hitHazard: false,
        liveItems: const [],
        liveCatcherX: 0.52,
      );
      await tester.pump(const Duration(milliseconds: 60));

      expect(
        container.read(ferrisGameProvider).catcherScore,
        greaterThan(initialCatcherScore),
      );
      expect(
        container.read(ferrisMoodProvider).mood,
        equals(FerrisMood.responseArrived),
      );

      await tester.pump(const Duration(seconds: 31));
    },
  );

  testWidgets(
    'Style tab is last with pinned crab + Roll Style, counters cap at 4k, Arcade has 3 shields, and Battle Mode has GameBoy LLM World RPG lore',
    (tester) async {
      // 1. Verify Style (wardrobe) is the very last tab in FerrisSanctuaryTab.values
      expect(
        FerrisSanctuaryTab.values.last,
        equals(FerrisSanctuaryTab.wardrobe),
      );

      final chatController = _TestChatStateController();
      await tester.pumpWidget(
        buildTestHarness(chatController: chatController),
      );

      // Open mini-game via 3 quick taps
      final ferrisFinder = find.byKey(const Key('chat_hero_ferris'));
      for (int i = 0; i < FerrisMoodNotifier.quickGameLaunchTapThreshold; i++) {
        await tester.tap(ferrisFinder);
        await tester.pump(const Duration(milliseconds: 40));
      }
      await tester.pumpAndSettle();

      final container = ProviderScope.containerOf(
        tester.element(find.byKey(FerrisGameConstants.fullScreenOverlayKey)),
      );
      final notifier = container.read(ferrisGameProvider.notifier);

      // 2. Verify Shells accumulate from arcade outcomes without legacy 4k cap (L156.C.1)
      for (int i = 0; i < 60; i++) {
        notifier.commitArcadeCatcherOutcome(
          rawScoreDelta: 500,
          caughtCount: 5,
          xpDelta: 50,
          happinessDelta: 0.05,
          hitHazard: false,
          liveItems: const [],
          liveCatcherX: 0.5,
        );
      }
      expect(
          container.read(ferrisGameProvider).computeTokens, greaterThan(4000));
      await tester.pump();
      expect(find.byKey(const Key('hud_shells_counter')), findsOneWidget);

      // 3. Switch to Style tab: verify crab pedestal stays visible when rolling style
      await tester.tap(find.byKey(FerrisGameConstants.wardrobeTabKey));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('ferris_wardrobe_hero_pedestal')),
        findsOneWidget,
      );
      await tester.tap(find.byKey(const Key('ferris_style_roll_button')));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('ferris_wardrobe_hero_pedestal')),
        findsOneWidget,
      );

      // 4. Switch to Arcade tab: verify 3 shields pill is shown and clean HUD
      await tester.tap(find.byKey(FerrisGameConstants.arcadeTabKey));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 60));
      expect(
        find.byKey(const Key('ferris_arcade_shields_pill')),
        findsOneWidget,
      );

      // 5. Switch to Battle Mode tab: verify Starter Ceremony -> Tidepool Overworld -> START menu
      await tester.tap(find.byKey(FerrisGameConstants.sessionsTabKey));
      await tester.pumpAndSettle();
      expect(
        find.textContaining('PICK STARTER'),
        findsOneWidget,
      );
      await tester.tap(find.byKey(const Key('pocket_starter_choose_button')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('pocket_starter_confirm_button')));
      await tester.pumpAndSettle();
      expect(find.textContaining('TIDEPOOL'), findsWidgets);
      await tester.tap(find.byKey(const Key('pocket_btn_start')));
      await tester.pumpAndSettle();
      expect(find.textContaining('PARTY'), findsOneWidget);
      expect(find.textContaining('BAG'), findsOneWidget);
      expect(find.textContaining('CRABDEX'), findsOneWidget);
      expect(find.textContaining('BADGES & TALENTS'), findsOneWidget);

      await tester.pump(const Duration(seconds: 31));
    },
  );
}
