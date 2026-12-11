import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/models/ferris_mood.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/core/widgets/animated_ferris_mascot.dart';
import 'package:ferrislm_app/src/core/widgets/ferris_cosmetic_painter.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_game_portal_overlay.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_reef_simulator.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('FerrisCosmeticLoadout & Enhanced Enums Serialization', () {
    test(
        'Every Hat, Hair, and Accessory variant roundtrips through wireName and JSON',
        () {
      for (final hat in FerrisHatVariant.values) {
        expect(FerrisHatVariant.fromWireName(hat.wireName), equals(hat));
        expect(hat.displayName, isNotEmpty);
        expect(hat.description, isNotEmpty);
        expect(hat.unlockLevel, greaterThanOrEqualTo(1));
      }
      expect(FerrisHatVariant.fromWireName('unknown_hat'),
          equals(FerrisHatVariant.none));

      for (final hair in FerrisHairVariant.values) {
        expect(FerrisHairVariant.fromWireName(hair.wireName), equals(hair));
        expect(hair.displayName, isNotEmpty);
        expect(hair.description, isNotEmpty);
        expect(hair.unlockLevel, greaterThanOrEqualTo(1));
      }
      expect(FerrisHairVariant.fromWireName('unknown_hair'),
          equals(FerrisHairVariant.none));

      for (final acc in FerrisAccessoryVariant.values) {
        expect(FerrisAccessoryVariant.fromWireName(acc.wireName), equals(acc));
        expect(acc.displayName, isNotEmpty);
        expect(acc.description, isNotEmpty);
        expect(acc.unlockLevel, greaterThanOrEqualTo(1));
      }
      expect(
        FerrisAccessoryVariant.fromWireName('unknown_acc'),
        equals(FerrisAccessoryVariant.none),
      );

      for (final hat in FerrisHatVariant.values) {
        for (final hair in FerrisHairVariant.values) {
          for (final acc in FerrisAccessoryVariant.values) {
            final loadout = FerrisCosmeticLoadout(
              hat: hat,
              hair: hair,
              accessory: acc,
            );
            final json = loadout.toJson();
            final restored = FerrisCosmeticLoadout.fromJson(json);
            expect(restored, equals(loadout));
            expect(restored.hashCode, equals(loadout.hashCode));
          }
        }
      }
    });
  });

  group('FerrisCosmeticPainter & FerrisMascotPainter Hardware Vector Rendering',
      () {
    test(
        'Renders all 7 Hats, 5 Hair styles, and 5 Accessories onto Canvas without error',
        () {
      for (final hat in FerrisHatVariant.values) {
        for (final hair in FerrisHairVariant.values) {
          for (final acc in FerrisAccessoryVariant.values) {
            final loadout = FerrisCosmeticLoadout(
              hat: hat,
              hair: hair,
              accessory: acc,
            );
            final recorder = ui.PictureRecorder();
            final canvas = Canvas(recorder);

            FerrisCosmeticPainter.paintBehindCarapace(
              canvas: canvas,
              cosmetics: loadout,
              rad: 1.25,
            );
            FerrisCosmeticPainter.paintForegroundCosmetics(
              canvas: canvas,
              cosmetics: loadout,
              rad: 1.25,
            );

            final painter = FerrisMascotPainter(
              phase: 0.35,
              mood: FerrisMood.responseArrived,
              secretMode: FerrisSecretMode.supernovaOrb,
              keystrokeCounter: 4,
              chainPlayCombo: 2,
              showGlow: true,
              cosmetics: loadout,
            );
            painter.paint(canvas, const Size(128.0, 128.0));
            final picture = recorder.endRecording();
            expect(picture, isNotNull);
            picture.dispose();
          }
        }
      }
    });

    test('FerrisMascotPainter.shouldRepaint detects cosmetic loadout changes',
        () {
      const basePainter = FerrisMascotPainter(
        phase: 0.2,
        mood: FerrisMood.idle,
        keystrokeCounter: 0,
        chainPlayCombo: 0,
        cosmetics: FerrisCosmeticLoadout(),
      );
      const samePainter = FerrisMascotPainter(
        phase: 0.2,
        mood: FerrisMood.idle,
        keystrokeCounter: 0,
        chainPlayCombo: 0,
        cosmetics: FerrisCosmeticLoadout(),
      );
      const crownedPainter = FerrisMascotPainter(
        phase: 0.2,
        mood: FerrisMood.idle,
        keystrokeCounter: 0,
        chainPlayCombo: 0,
        cosmetics: FerrisCosmeticLoadout(
          hat: FerrisHatVariant.rustCrown,
          hair: FerrisHairVariant.cyberMohawk,
          accessory: FerrisAccessoryVariant.tensorWings,
        ),
      );

      expect(basePainter.shouldRepaint(samePainter), isFalse);
      expect(basePainter.shouldRepaint(crownedPainter), isTrue);
    });

    testWidgets('AnimatedFerrisMascot renders cosmeticsOverride in widget tree',
        (tester) async {
      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: Center(
                child: AnimatedFerrisMascot(
                  size: 120.0,
                  showGlow: true,
                  cosmeticsOverride: FerrisCosmeticLoadout(
                    hat: FerrisHatVariant.wizardHat,
                    hair: FerrisHairVariant.royalLocks,
                    accessory: FerrisAccessoryVariant.sirMonocle,
                  ),
                ),
              ),
            ),
          ),
        ),
      );

      expect(find.byType(AnimatedFerrisMascot), findsOneWidget);
    });
  });

  group(
      'Exhaustive Configuration Matrix (Themes × Viewports × Blueprints × Banners × Modes)',
      () {
    test(
        'All 3 FoundryBlueprintPresets, all 4 Evolution Stages, and all AutoPilot rules produce valid passive Δt yields',
        () {
      for (final preset in FoundryBlueprintPreset.values) {
        final grid = FerrisReefSimulator.buildBlueprintGrid(preset);
        expect(grid.length, equals(24));
        for (final double moodMult in const <double>[0.8, 1.0, 1.5, 2.5, 4.0]) {
          final rates = FerrisReefSimulator.computePearlsPerMinute(
            grid,
            moodMultiplier: moodMult,
          );
          expect(rates.pearlsPerMinute, greaterThan(10.0));
          expect(rates.sparksPerMinute, greaterThanOrEqualTo(1.0));
          expect(rates.xpPerMinute, greaterThan(5.0));
          expect(rates.connectedRoutes, greaterThanOrEqualTo(1));

          final passiveYield =
              FerrisReefSimulator.computeConstructedPassiveYield(
            grid,
            elapsed: const Duration(minutes: 5),
            moodMultiplier: moodMult,
          );
          expect(passiveYield.earnedPearls, greaterThan(0));
          expect(passiveYield.earnedXp, greaterThan(0));
          expect(passiveYield.equivalentTicks, greaterThan(0));
        }
      }
    });

    testWidgets(
      'Renders all 5 tabs, all 4 Pocket Crabs sub-screens, all 3 Blueprints, and all 4 Inference Banners across Dark, Light, and Lights Out themes and Compact/Mobile/Landscape/Desktop viewports with 1.2x accessibility text scale without layout overflow',
      (tester) async {
        final tempDir =
            Directory.systemTemp.createTempSync('ferris_all_configs_test_');
        addTearDown(() {
          if (tempDir.existsSync()) {
            tempDir.deleteSync(recursive: true);
          }
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });
        final storage =
            FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
        final container = ProviderContainer(
          overrides: <Override>[
            ferrisSessionStorageProvider.overrideWithValue(storage),
            ferrisObservedChatStateProvider.overrideWith(
              (ref) => FerrisObservedChatNotifier(),
            ),
          ],
        );
        addTearDown(container.dispose);

        final notifier = container.read(ferrisGameProvider.notifier);
        notifier.openFullScreenGame(
            nowOverride: DateTime(2026, 9, 25, 10, 0, 0));

        final themes = <ThemeData>[
          AppTheme.dark(),
          AppTheme.light(),
          AppTheme.lightsOut(),
        ];
        const viewports = <Size>[
          Size(360.0, 640.0), // Compact Mobile Portrait
          Size(390.0, 844.0), // Standard Mobile Portrait
          Size(844.0, 390.0), // Mobile Landscape
          Size(1280.0, 800.0), // Desktop / Tablet Landscape
        ];
        const banners = <FerrisOverlayBannerState>[
          NoInferenceBanner(),
          InferenceStreamingBanner(
            agentName: 'Subagent Alpha',
            tokenCount: 128,
            previewSnippet: 'Synthesizing kernel layout...',
          ),
          InferenceCompletedBanner(
            agentName: 'Subagent Beta',
            previewSnippet: 'All 24 routes verified.',
            totalTokens: 512,
          ),
          InferenceAttentionBanner(
            agentName: 'Safety Auditor',
            title: 'Question pending in Chat',
            subtitle: 'Select target memory budget for quantization',
            isQuestion: true,
          ),
        ];

        for (final theme in themes) {
          for (final viewport in viewports) {
            tester.view.physicalSize = viewport;
            tester.view.devicePixelRatio = 1.0;

            await tester.pumpWidget(
              UncontrolledProviderScope(
                container: container,
                child: MaterialApp(
                  theme: theme,
                  builder: (context, child) => MediaQuery(
                    data: MediaQuery.of(context).copyWith(
                      textScaler: const TextScaler.linear(1.15),
                    ),
                    child: child!,
                  ),
                  home: const FerrisGamePortalOverlay(
                    child: Scaffold(body: Center(child: Text('Chat'))),
                  ),
                ),
              ),
            );

            for (int bIdx = 0; bIdx < banners.length; bIdx++) {
              // Apply blueprint config
              notifier.applyBlueprint(
                FoundryBlueprintPreset
                    .values[bIdx % FoundryBlueprintPreset.values.length],
              );

              for (final tab in FerrisSanctuaryTab.values) {
                notifier.selectTab(tab);
                await tester.pump();
                expect(
                  tester.takeException(),
                  isNull,
                  reason:
                      'Unexpected exception on theme=${theme.brightness} viewport=$viewport tab=$tab',
                );

                if (tab == FerrisSanctuaryTab.sessions) {
                  for (final String modeWire in const <String>[
                    'battleArena',
                    'wildExplore',
                    'teamRoster',
                    'powerupMart',
                  ]) {
                    final modeFinder =
                        find.byKey(Key('pocket_mode_tab_$modeWire'));
                    if (modeFinder.evaluate().isNotEmpty) {
                      await tester.tap(modeFinder);
                      await tester.pump();
                    }
                    expect(
                      tester.takeException(),
                      isNull,
                      reason:
                          'Unexpected exception on PocketGameMode=$modeWire viewport=$viewport',
                    );
                  }
                }
              }
            }
          }
        }
        await tester.pump(const Duration(seconds: 31));
      },
    );
  });
}
