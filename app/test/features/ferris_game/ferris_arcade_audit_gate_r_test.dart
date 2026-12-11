import 'dart:io';
import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/widgets/animated_ferris_mascot.dart';
import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_arcade_games_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_arcade_simulator.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/services/ferris_sound_effects.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'ferris_game_test_harness.dart';

void main() {
  late Directory tempDir;
  late FerrisSessionStorage storage;
  late FakeGameClock clock;

  setUp(() {
    tempDir =
        Directory.systemTemp.createTempSync('ferris_arcade_audit_gate_r_');
    storage = FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
    clock = FakeGameClock();
    FerrisSoundEffectsService.instance.resetStatsForTest();
  });

  tearDown(() {
    AnimatedFerrisMascot.debugForceAnimationInTests = false;
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  Widget wrapView({
    required ProviderContainer container,
    required double width,
    required double height,
  }) {
    return UncontrolledProviderScope(
      container: container,
      child: MaterialApp(
        home: Scaffold(
          body: SizedBox(
            width: width,
            height: height,
            child: const FerrisArcadeGamesView(),
          ),
        ),
      ),
    );
  }

  group('Fix 1: Decoupled Urchin Hurtbox vs Pearl Magnet Catch Radius', () {
    test(
      'Expanded Fever + Tidepool Pull pearl radius catches far pearls without expanding urchin hurtbox',
      () {
        const double maxPearlCatchRadius =
            FerrisGameConstants.catcherCatchRadius *
                FerrisArcadeConstants.feverNetBonus *
                1.60; // 0.3456 half-width
        final double desktopHazardRadius =
            FerrisArcadeSimulator.computeHazardHitRadius(
          FerrisArcadeConstants.maxArenaWidth,
        );
        expect(desktopHazardRadius, closeTo(32.0 / 680.0, 0.001));

        final ArcadeCatchStepResult step =
            FerrisArcadeSimulator.simulateArcadeCatchStep(
          currentItems: const <FallingArcadeItem>[
            FallingArcadeItem(
              id: 1,
              x: 0.50 + 0.25, // inside expanded pearl magnet radius
              y: 0.82,
              vy: 0.02,
              kind: FallingOrbKind.attentionOrb,
            ),
            FallingArcadeItem(
              id: 2,
              x: 0.50 +
                  0.12, // inside 0.3456 pearl radius, outside urchin hurtbox
              y: 0.82,
              vy: 0.02,
              kind: FallingOrbKind.segfaultBomb,
            ),
          ],
          catcherX: 0.50,
          tick: 1,
          nextItemId: 10,
          feverSecRemaining: 3.0,
          catchRadius: maxPearlCatchRadius,
          hazardHitRadius: desktopHazardRadius,
        );

        expect(step.caughtCount, equals(1));
        expect(step.hitHazard, isFalse);
        expect(step.livesLost, equals(0));
        expect(
          step.items.any((FallingArcadeItem item) => item.id == 2),
          isTrue,
        );

        // Direct sprite contact (dx = 0.03 <= 0.0471) still triggers urchin hit.
        final ArcadeCatchStepResult directHit =
            FerrisArcadeSimulator.simulateArcadeCatchStep(
          currentItems: const <FallingArcadeItem>[
            FallingArcadeItem(
              id: 3,
              x: 0.50 + 0.03,
              y: 0.82,
              vy: 0.02,
              kind: FallingOrbKind.segfaultBomb,
            ),
          ],
          catcherX: 0.50,
          tick: 1,
          nextItemId: 11,
          catchRadius: maxPearlCatchRadius,
          hazardHitRadius: desktopHazardRadius,
        );
        expect(directHit.hitHazard, isTrue);
        expect(directHit.livesLost, equals(1));
      },
    );
  });

  group('Fix 2: Clip Falling Orbs Inside Arena', () {
    testWidgets(
      'Arena surface is wrapped in ClipRect and painter restores clipped canvas cleanly',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (FerrisGameState base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: FerrisSanctuaryTab.arcade,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          wrapView(container: container, width: 800, height: 600),
        );
        await tester.pump();

        expect(
          find.ancestor(
            of: find.byKey(const Key(FerrisArcadeConstants.arenaKey)),
            matching: find.byType(ClipRect),
          ),
          findsAtLeastNWidgets(1),
        );

        // Verify TokenCatcherArenaPainter clips & restores canvas cleanly even with y < 0 orbs.
        final ui.PictureRecorder recorder = ui.PictureRecorder();
        final Canvas canvas = Canvas(recorder);
        const TokenCatcherArenaPainter painter = TokenCatcherArenaPainter(
          items: <FallingArcadeItem>[
            FallingArcadeItem(
              id: 1,
              x: 0.5,
              y: -0.15,
              vy: 0.3,
              kind: FallingOrbKind.attentionOrb,
            ),
          ],
          bursts: <CatchBurst>[],
          elapsedSec: 1.0,
          catcherX: 0.5,
          subTickPhase: 0.25,
        );
        final int beforeSaveCount = canvas.getSaveCount();
        painter.paint(canvas, const Size(400, 500));
        expect(canvas.getSaveCount(), equals(beforeSaveCount));
        recorder.endRecording().dispose();
      },
    );
  });

  group('Fix 3: Pause Enforcement & Boss Re-Spawn Prevention', () {
    testWidgets(
      'Paused state blocks keyboard, tap, drag, Dash, Parry, disables HUD/touch buttons, and shows PAUSED scrim',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (FerrisGameState base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: FerrisSanctuaryTab.arcade,
                isPaused: true,
                catcherScore: 120,
                catcherX: 0.50,
                arcadeLives: 3,
                fallingItems: const <FallingArcadeItem>[
                  FallingArcadeItem(
                    id: 401,
                    x: 0.52,
                    y: 0.80,
                    vy: 0.10,
                    kind: FallingOrbKind.segfaultBomb,
                  ),
                ],
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          wrapView(container: container, width: 390, height: 700),
        );
        await tester.pump();

        expect(
          find.byKey(const Key(FerrisArcadeConstants.pausedOverlayKey)),
          findsOneWidget,
        );
        expect(find.text(FerrisArcadeConstants.pausedTitle), findsOneWidget);

        final IconButton dashBtn = tester.widget<IconButton>(
          find.byKey(const Key(FerrisArcadeConstants.dashButtonKey)),
        );
        final IconButton snapBtn = tester.widget<IconButton>(
          find.byKey(const Key(FerrisArcadeConstants.snapButtonKey)),
        );
        final IconButton leftBtn = tester.widget<IconButton>(
          find.byKey(const Key(FerrisArcadeConstants.moveLeftButtonKey)),
        );
        expect(dashBtn.onPressed, isNull);
        expect(snapBtn.onPressed, isNull);
        expect(leftBtn.onPressed, isNull);

        await tester.sendKeyEvent(LogicalKeyboardKey.arrowLeft);
        await tester.sendKeyEvent(LogicalKeyboardKey.shiftLeft);
        await tester.sendKeyEvent(LogicalKeyboardKey.space);
        await tester.tapAt(
          tester.getTopLeft(
                find.byKey(const Key(FerrisArcadeConstants.arenaKey)),
              ) +
              const Offset(40, 200),
        );
        await tester.pump();

        final FerrisGameState after = container.read(ferrisGameProvider);
        expect(after.catcherX, closeTo(0.50, 0.001));
        expect(after.catcherScore, equals(120));
      },
    );

    test(
      'resolveLastSpawnedBossWave blocks re-spawn within same run and resets on fresh run',
      () {
        final Map<String, Object?> persistedWave5 = <String, Object?>{
          FerrisArcadeConstants.jsonKeyLastBossWave: 5,
          FerrisArcadeConstants.jsonKeyLastBossPearls: 40,
        };
        expect(
          FerrisArcadeSimulator.resolveLastSpawnedBossWave(
            pearlsCaughtThisRun: 43,
            pocketRpgState: persistedWave5,
          ),
          equals(5),
        );
        expect(
          FerrisArcadeSimulator.resolveLastSpawnedBossWave(
            pearlsCaughtThisRun: 0,
            pocketRpgState: persistedWave5,
          ),
          equals(0),
        );
        expect(
          FerrisArcadeSimulator.resolveLastSpawnedBossWave(
            pearlsCaughtThisRun: 25,
            pocketRpgState: persistedWave5,
          ),
          equals(0),
        );
      },
    );

    testWidgets(
      'Toggling Arcade view visibility on Wave 5 does not re-spawn the Abyssal Urchin King',
      (WidgetTester tester) async {
        AnimatedFerrisMascot.debugForceAnimationInTests = true;
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (FerrisGameState base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: FerrisSanctuaryTab.arcade,
                catcherScore: 500,
                arcadePearlsCaughtThisRun: 40, // Wave 5
                arcadeLives: 3,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          wrapView(container: container, width: 800, height: 600),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 33));
        await tester.pump(const Duration(milliseconds: 33));

        // Wave-5 boss spawns once and persists its boss wave marker.
        expect(
          find.byKey(const Key(FerrisArcadeConstants.bossBarKey)),
          findsOneWidget,
        );
        expect(
          container
              .read(ferrisGameProvider)
              .pocketRpgState[FerrisArcadeConstants.jsonKeyLastBossWave],
          equals(5),
        );

        // Unmount & remount the Arcade view (tab switch / overlay hide+show) while still on Wave 5.
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(home: Scaffold(body: SizedBox.shrink())),
          ),
        );
        await tester.pump();
        await tester.pumpWidget(
          wrapView(container: container, width: 800, height: 600),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 33));
        await tester.pump(const Duration(milliseconds: 33));

        expect(
          find.byKey(const Key(FerrisArcadeConstants.bossBarKey)),
          findsNothing,
        );
      },
    );
  });

  group('Fix 4: Sonic Claw Parry Parity & Distinct Catch Audio', () {
    test(
      'simulateSonicClawParry activates all power-ups and preserves >= 1.5x Fever multiplier',
      () {
        final SonicClawParryResult result =
            FerrisArcadeSimulator.simulateSonicClawParry(
          currentItems: const <FallingArcadeItem>[
            FallingArcadeItem(
              id: 1,
              x: 0.52,
              y: 0.80,
              vy: 0.1,
              kind: FallingOrbKind.goldenTensor,
            ),
            FallingArcadeItem(
              id: 2,
              x: 0.54,
              y: 0.78,
              vy: 0.1,
              kind: FallingOrbKind.bubbleAegis,
            ),
            FallingArcadeItem(
              id: 3,
              x: 0.48,
              y: 0.78,
              vy: 0.1,
              kind: FallingOrbKind.magnetWhirlpool,
            ),
            FallingArcadeItem(
              id: 4,
              x: 0.46,
              y: 0.80,
              vy: 0.1,
              kind: FallingOrbKind.tidalSlowMo,
            ),
            FallingArcadeItem(
              id: 5,
              x: 0.50,
              y: 0.76,
              vy: 0.1,
              kind: FallingOrbKind.moeStar,
            ),
          ],
          catcherX: 0.50,
          catcherCenterY: 0.82,
          nextItemId: 100,
          elapsedSec: 2.0,
          feverSecRemaining: 3.0,
        );

        expect(result.caughtCount, equals(5));
        expect(result.shieldActivated, isTrue);
        expect(result.magnetActivated, isTrue);
        expect(result.slowMoActivated, isTrue);
        expect(result.feverActivated, isTrue);
        expect(result.starfishCaughtCount, equals(1));

        // Active Fever multiplier must be >= 1.5x (not downgraded to 1.25x).
        final SonicClawParryResult feverGolden =
            FerrisArcadeSimulator.simulateSonicClawParry(
          currentItems: const <FallingArcadeItem>[
            FallingArcadeItem(
              id: 9,
              x: 0.50,
              y: 0.80,
              vy: 0.1,
              kind: FallingOrbKind.goldenTensor,
            ),
          ],
          catcherX: 0.50,
          catcherCenterY: 0.82,
          nextItemId: 101,
          elapsedSec: 2.0,
          feverSecRemaining: 3.0,
        );
        expect(
          feverGolden.rawScoreDelta,
          greaterThanOrEqualTo(
            (FallingOrbKind.goldenTensor.tokenReward *
                    FerrisArcadeConstants.feverScoreMultiplier)
                .round(),
          ),
        );
      },
    );

    testWidgets(
      'Sonic Claw Parry in live view restores heart on Bubble Aegis and activates Magnet & Slow-Mo',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (FerrisGameState base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: FerrisSanctuaryTab.arcade,
                catcherScore: 20,
                catcherX: 0.50,
                arcadeLives: 2, // missing 1 heart
                fallingItems: const <FallingArcadeItem>[
                  FallingArcadeItem(
                    id: 601,
                    x: 0.52,
                    y: 0.80,
                    vy: 0.10,
                    kind: FallingOrbKind.bubbleAegis,
                  ),
                  FallingArcadeItem(
                    id: 602,
                    x: 0.48,
                    y: 0.80,
                    vy: 0.10,
                    kind: FallingOrbKind.magnetWhirlpool,
                  ),
                  FallingArcadeItem(
                    id: 603,
                    x: 0.50,
                    y: 0.78,
                    vy: 0.10,
                    kind: FallingOrbKind.tidalSlowMo,
                  ),
                ],
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          wrapView(container: container, width: 800, height: 600),
        );
        await tester.pump();

        await tester.sendKeyEvent(LogicalKeyboardKey.space);
        await tester.pump();

        final ArcadeTopHudBar hud = tester.widget<ArcadeTopHudBar>(
          find.byType(ArcadeTopHudBar),
        );
        expect(hud.lives, equals(3));
        expect(hud.bubbleAegisCharges, equals(1));
        expect(hud.magnetSecRemaining, greaterThan(0.0));
        expect(hud.slowMoSecRemaining, greaterThan(0.0));
        expect(container.read(ferrisGameProvider).arcadeLives, equals(3));
      },
    );

    testWidgets(
      'Catching a Golden Scallop plays distinct pearlChime without duplicate arcadeComboChime blocking it',
      (WidgetTester tester) async {
        AnimatedFerrisMascot.debugForceAnimationInTests = true;
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (FerrisGameState base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: FerrisSanctuaryTab.arcade,
                catcherScore: 50,
                highScoreCatcher: 500,
                arcadeRunStartBest: 500,
                catcherX: 0.50,
                arcadeLives: 3,
                fallingItems: const <FallingArcadeItem>[
                  FallingArcadeItem(
                    id: 701,
                    x: 0.50,
                    y: 0.84,
                    vy: 0.20,
                    kind: FallingOrbKind.goldenTensor,
                  ),
                ],
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          wrapView(container: container, width: 800, height: 600),
        );
        await tester.pump();
        FerrisSoundEffectsService.instance.resetStatsForTest();
        await tester.pump(const Duration(milliseconds: 33));
        await tester.pump(const Duration(milliseconds: 33));

        expect(
          FerrisSoundEffectsService.instance.playedCueCount,
          equals(1),
        );
        expect(
          FerrisSoundEffectsService.instance.lastPlayedCue,
          equals(FerrisSoundCue.pearlChime),
        );
      },
    );
  });

  group('Fix 5: Controls, Gestures, Layout Ergonomics & Seamless Loops', () {
    testWidgets(
      'Losing focus clears held left/right keys so Ferris never gets stuck drifting',
      (WidgetTester tester) async {
        AnimatedFerrisMascot.debugForceAnimationInTests = true;
        final FocusNode externalFocus = FocusNode();
        addTearDown(externalFocus.dispose);

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (FerrisGameState base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: FerrisSanctuaryTab.arcade,
                catcherScore: 10,
                catcherX: 0.50,
                arcadeLives: 3,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    Focus(
                      focusNode: externalFocus,
                      child: const SizedBox(width: 20, height: 20),
                    ),
                    const Expanded(
                      child: SizedBox(
                        width: 800,
                        child: FerrisArcadeGamesView(),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        // Hold ArrowLeft down without releasing it.
        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowLeft);
        await tester.pump(const Duration(milliseconds: 33));
        final double xAfterHold = container.read(ferrisGameProvider).catcherX;
        expect(xAfterHold, lessThan(0.50));

        // Shift focus away -> held state must clear immediately.
        externalFocus.requestFocus();
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 50));
        await tester.pump(const Duration(milliseconds: 50));
        await tester.pump(const Duration(milliseconds: 50));

        final double xAfterUnfocus =
            container.read(ferrisGameProvider).catcherX;
        expect(xAfterUnfocus, closeTo(xAfterHold, 0.001));

        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowLeft);
      },
    );

    testWidgets(
      'Arena GestureDetector removes onDoubleTap lag and supports instant tap-to-move',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (FerrisGameState base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: FerrisSanctuaryTab.arcade,
                catcherScore: 20,
                catcherX: 0.50,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          wrapView(container: container, width: 800, height: 600),
        );
        await tester.pump();

        final Finder arenaFinder =
            find.byKey(const Key(FerrisArcadeConstants.arenaKey));
        final GestureDetector detector =
            tester.widget<GestureDetector>(arenaFinder);
        expect(detector.onDoubleTap, isNull);
        expect(detector.onTapDown, isNotNull);

        // Single tap immediately moves Ferris without waiting 300ms for double-tap.
        final Rect rect = tester.getRect(arenaFinder);
        await tester
            .tapAt(Offset(rect.left + rect.width * 0.22, rect.center.dy));
        await tester.pump();
        expect(
            container.read(ferrisGameProvider).catcherX, closeTo(0.22, 0.03));
      },
    );

    test(
      'isDashFlickGesture triggers only on short high-velocity flicks, never normal drags',
      () {
        expect(
          FerrisArcadeSimulator.isDashFlickGesture(
            velocityPxPerSec: 850.0,
            netDeltaPx: 75.0,
            durationMs: 90,
          ),
          isTrue,
        );
        // Long repositioning drag across arena must NOT trigger overshoot Dash.
        expect(
          FerrisArcadeSimulator.isDashFlickGesture(
            velocityPxPerSec: 850.0,
            netDeltaPx: 240.0,
            durationMs: 140,
          ),
          isFalse,
        );
        // Slow sustained drag must NOT trigger Dash even if lifted fast.
        expect(
          FerrisArcadeSimulator.isDashFlickGesture(
            velocityPxPerSec: 850.0,
            netDeltaPx: 90.0,
            durationMs: 320,
          ),
          isFalse,
        );
        // Below flick velocity threshold.
        expect(
          FerrisArcadeSimulator.isDashFlickGesture(
            velocityPxPerSec: 400.0,
            netDeltaPx: 75.0,
            durationMs: 80,
          ),
          isFalse,
        );
      },
    );

    testWidgets(
      'Touch direction arrows hide on wide desktop (>= 600px), appear non-overlapping and accessible on phones',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (FerrisGameState base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: FerrisSanctuaryTab.arcade,
                catcherScore: 20,
                catcherX: 0.50,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        // 1. Desktop >= 600px hides touch direction buttons.
        await tester.pumpWidget(
          wrapView(container: container, width: 800, height: 600),
        );
        await tester.pump();
        expect(
          find.byKey(const Key(FerrisArcadeConstants.moveLeftButtonKey)),
          findsNothing,
        );
        expect(
          find.byKey(const Key(FerrisArcadeConstants.moveRightButtonKey)),
          findsNothing,
        );

        // 2. Mobile 360px shows touch direction buttons strictly below Ferris sprite
        //    and their IconButton.onPressed moves Ferris via accessibility activation.
        await tester.pumpWidget(
          wrapView(container: container, width: 360, height: 680),
        );
        await tester.pump();

        final Finder leftFinder =
            find.byKey(const Key(FerrisArcadeConstants.moveLeftButtonKey));
        final Finder mascotFinder = find.byType(AnimatedFerrisMascot);
        expect(leftFinder, findsOneWidget);
        expect(mascotFinder, findsOneWidget);

        final Rect leftBtnRect = tester.getRect(leftFinder);
        final Rect mascotRect = tester.getRect(mascotFinder);
        expect(mascotRect.bottom, lessThanOrEqualTo(leftBtnRect.top));

        // Invoke IconButton.onPressed directly (TalkBack / VoiceOver tap without pointer events).
        final double xBefore = container.read(ferrisGameProvider).catcherX;
        final IconButton leftButton = tester.widget<IconButton>(leftFinder);
        expect(leftButton.onPressed, isNotNull);
        leftButton.onPressed!();
        await tester.pump();
        expect(container.read(ferrisGameProvider).catcherX, lessThan(xBefore));
      },
    );

    testWidgets(
      'Reset Run requires confirmation on an active high-wave run so mis-taps cannot wipe progress',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (FerrisGameState base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: FerrisSanctuaryTab.arcade,
                catcherScore: 1850,
                arcadePearlsCaughtThisRun: 115, // Wave 12
                arcadeLives: 3,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          wrapView(container: container, width: 800, height: 600),
        );
        await tester.pump();

        // Single mis-tap on Reset Run opens confirmation without wiping Wave-12 score.
        await tester.tap(
          find.byKey(const Key(FerrisArcadeConstants.resetRunButtonKey)),
        );
        await tester.pump();
        expect(
          find.byKey(const Key(FerrisArcadeConstants.resetConfirmOverlayKey)),
          findsOneWidget,
        );
        expect(container.read(ferrisGameProvider).catcherScore, equals(1850));

        // Cancel preserves the run.
        await tester.tap(
          find.byKey(
            const Key(FerrisArcadeConstants.resetConfirmCancelButtonKey),
          ),
        );
        await tester.pump();
        expect(
          find.byKey(const Key(FerrisArcadeConstants.resetConfirmOverlayKey)),
          findsNothing,
        );
        expect(container.read(ferrisGameProvider).catcherScore, equals(1850));

        // Confirm resets cleanly.
        await tester.tap(
          find.byKey(const Key(FerrisArcadeConstants.resetRunButtonKey)),
        );
        await tester.pump();
        await tester.tap(
          find.byKey(
            const Key(FerrisArcadeConstants.resetConfirmAcceptButtonKey),
          ),
        );
        await tester.pump();
        expect(container.read(ferrisGameProvider).catcherScore, equals(0));
      },
    );

    test(
      'computeCatcherHorizontalBounds aligns Bubble Aegis / hitbox center with sprite on narrow 340px phones',
      () {
        const double narrowArenaW = 340.0;
        final CatcherHorizontalBounds bounds =
            FerrisArcadeSimulator.computeCatcherHorizontalBounds(narrowArenaW);
        expect(
          bounds.minX * narrowArenaW,
          closeTo(FerrisArcadeConstants.mascotDisplaySize * 0.5, 0.001),
        );
        expect(
          bounds.maxX * narrowArenaW,
          closeTo(
            narrowArenaW - FerrisArcadeConstants.mascotDisplaySize * 0.5,
            0.001,
          ),
        );
      },
    );

    testWidgets(
      'ArcadeTopHudBar at 320px width and overlays at short landscape 560x220 render with zero overflow',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (FerrisGameState base) => base.copyWith(
                isOverlayOpen: true,
                activeTab: FerrisSanctuaryTab.arcade,
                catcherScore: 99999,
                highScoreCatcher: 99999,
                catcherCombo: 42,
                arcadeLives: 6,
                researchLevels: const <ReefResearchPerk, int>{
                  ReefResearchPerk.arcadeBonusShield: 3,
                  ReefResearchPerk.arcadeLongerFever: 3,
                },
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        // 1. Ultra-narrow 320px viewport.
        await tester.pumpWidget(
          wrapView(container: container, width: 320, height: 640),
        );
        await tester.pump();
        expect(tester.takeException(), isNull);

        // 2. Short landscape Ready-to-Dive overlay.
        final ProviderContainer readyContainer = ProviderContainer(
          overrides: <Override>[
            seededFerrisGameOverride(
              storage: storage,
              clock: clock,
              seed: (FerrisGameState base) =>
                  base.copyWith(activeTab: FerrisSanctuaryTab.arcade),
            ),
          ],
        );
        addTearDown(readyContainer.dispose);
        await tester.pumpWidget(
          wrapView(
            container: readyContainer,
            width: 560,
            height: 220,
          ),
        );
        await tester.pump();
        expect(tester.takeException(), isNull);

        // 3. Short landscape Game Over card.
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 560,
                height: 220,
                child: ArcadeGameOverCard(
                  palette: FerrisGameThemePalette.dark,
                  isNewBest: true,
                  currentScore: 1200,
                  bestScore: 1200,
                  waveNumber: 10,
                  payout: const ArcadeRunPayout(
                    finalScore: 1200,
                    finalWave: 10,
                    shellsAwarded: 1200,
                    sparksAwarded: 10,
                    newMilestones: <int>[5, 10],
                  ),
                  onPlayAgain: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pump();
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'ArcadeCallout.fever matches 1.5x constant and Fever ring denominator reflects research duration bonus',
      (WidgetTester tester) async {
        expect(ArcadeCallout.fever.text, equals('FEVER 1.5×'));
        expect(FerrisArcadeConstants.feverScoreMultiplier, equals(1.5));

        final double maxWithRank3 = FerrisArcadeConstants.feverDurationSec *
            ReefResearchCatalog.feverDurationMultiplier(3); // 7.875s
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 640,
                child: ArcadeTopHudBar(
                  palette: FerrisGameThemePalette.dark,
                  currentScore: 200,
                  bestScore: 300,
                  isNewBest: false,
                  waveNumber: 3,
                  waveArchetype: TidepoolWaveArchetype.urchinReef,
                  catcherCombo: 10,
                  comboMult: 2.0,
                  feverSecRemaining: FerrisArcadeConstants.feverDurationSec,
                  feverMaxDurationSec: maxWithRank3,
                  magnetSecRemaining: 0.0,
                  slowMoSecRemaining: 0.0,
                  bubbleAegisCharges: 0,
                  lives: 3,
                  gracePipsRemaining: 3,
                  isCompactWidth: false,
                  snapCooldownRemaining: 0.0,
                  isGameOver: false,
                  onRestartRun: () {},
                  onTriggerSnap: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        final ArcadeRingGauge feverRing = tester.widget<ArcadeRingGauge>(
          find.byType(ArcadeRingGauge).first,
        );
        expect(
          feverRing.progress,
          closeTo(FerrisArcadeConstants.feverDurationSec / maxWithRank3, 0.001),
        );
      },
    );

    test(
      'Repeating animation phases in effects and orb painters wrap seamlessly from 1.0 to 0.0',
      () {
        for (int i = 0; i < ArcadeEffectsPainter.ambientBubbleCount; i++) {
          expect(
            ArcadeEffectsPainter.ambientBubbleProgress(i, 1.0),
            closeTo(ArcadeEffectsPainter.ambientBubbleProgress(i, 0.0), 1e-9),
          );
        }
        for (int i = 0; i < ArcadeEffectsPainter.feverGlintCount; i++) {
          expect(
            ArcadeEffectsPainter.feverGlintProgress(i, 1.0),
            closeTo(ArcadeEffectsPainter.feverGlintProgress(i, 0.0), 1e-9),
          );
        }
        for (int i = 0; i < ArcadeEffectsPainter.slowMoFlakeCount; i++) {
          expect(
            ArcadeEffectsPainter.slowMoFlakeProgress(i, 1.0),
            closeTo(ArcadeEffectsPainter.slowMoFlakeProgress(i, 0.0), 1e-9),
          );
        }
        // Starfish 5-fold symmetry period = 2*pi/5.
        final double starTurns =
            ArcadeOrbPainters.coralStarfishSpinRadians(1.0) /
                (2.0 * math.pi / 5.0);
        expect(starTurns, closeTo(starTurns.roundToDouble(), 1e-9));

        // Freeze crystal 6-fold symmetry period = pi/3.
        final double crystalTurns =
            ArcadeOrbPainters.freezeCrystalSpinRadians(1.0) / (math.pi / 3.0);
        expect(crystalTurns, closeTo(crystalTurns.roundToDouble(), 1e-9));
      },
    );
  });
}
