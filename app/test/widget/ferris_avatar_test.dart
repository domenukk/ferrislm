import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/models/ferris_mood.dart';
import 'package:ferrislm_app/src/core/providers/ferris_mood_provider.dart';
import 'package:ferrislm_app/src/core/widgets/animated_ferris_mascot.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/ferris_avatar.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('FerrisAvatar Tests', () {
    testWidgets('renders FerrisAvatar with AnimatedFerrisMascot inside', (
      WidgetTester tester,
    ) async {
      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: Center(
                child: FerrisAvatar(
                  size: 36.0,
                  isStreaming: false,
                  isLatestAssistant: true,
                ),
              ),
            ),
          ),
        ),
      );

      await tester.pumpAndSettle();
      expect(find.byType(FerrisAvatar), findsOneWidget);
      expect(find.byType(AnimatedFerrisMascot), findsOneWidget);
    });

    testWidgets(
      'tapping FerrisAvatar triggers animations without popups and remains happy after enough taps',
      (WidgetTester tester) async {
        int tapCount = 0;
        final container = ProviderContainer();
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Center(
                  child: FerrisAvatar(
                    size: 36.0,
                    isStreaming: true,
                    isLatestAssistant: true,
                    onTap: () {
                      tapCount += 1;
                    },
                  ),
                ),
              ),
            ),
          ),
        );

        await tester.pumpAndSettle();

        // Single tap: triggers animation, zero popup text toasts
        await tester.tap(find.byType(FerrisAvatar));
        await tester.pump(const Duration(milliseconds: 50));

        expect(tapCount, equals(1));
        expect(find.byType(Text), findsNothing);
        expect(
          container.read(ferrisMoodProvider).isSustainedHappy,
          isFalse,
        );

        // Tap 2 & 3: reaches sustained happy threshold (3 taps)
        await tester.tap(find.byType(FerrisAvatar));
        await tester.pump(const Duration(milliseconds: 50));
        await tester.tap(find.byType(FerrisAvatar));
        await tester.pump(const Duration(milliseconds: 50));

        expect(tapCount, equals(3));
        expect(find.byType(Text), findsNothing);
        expect(
          container.read(ferrisMoodProvider).isSustainedHappy,
          isTrue,
        );
        expect(
          container.read(ferrisMoodProvider).mood.hasHappyEyes,
          isTrue,
        );

        // After 10 seconds (well past normal 3.2s celebration), Ferris is STILL happy!
        await tester.pump(const Duration(seconds: 10));
        expect(
          container.read(ferrisMoodProvider).isSustainedHappy,
          isTrue,
        );
        expect(
          container.read(ferrisMoodProvider).mood,
          equals(FerrisMood.responseArrived),
        );

        // After full 30s sustainedHappyDuration elapses, Ferris calmly returns to idle
        await tester.pump(const Duration(seconds: 21));
        expect(
          container.read(ferrisMoodProvider).isSustainedHappy,
          isFalse,
        );
        expect(
          container.read(ferrisMoodProvider).mood,
          equals(FerrisMood.idle),
        );
      },
    );

    testWidgets('FerrisAvatar renders streaming glow state cleanly', (
      WidgetTester tester,
    ) async {
      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: Center(
                child: FerrisAvatar(
                  size: 48.0,
                  isStreaming: true,
                  isLatestAssistant: false,
                ),
              ),
            ),
          ),
        ),
      );

      await tester.pumpAndSettle();
      expect(find.byType(FerrisAvatar), findsOneWidget);
      expect(find.byType(AnimatedFerrisMascot), findsOneWidget);
    });

    testWidgets(
      'C1 smooth transition & optional 60fps video frame capture across rapid multi-variant taps',
      (WidgetTester tester) async {
        final String? captureDir =
            Platform.environment['CAPTURE_FERRIS_VIDEO_DIR'];
        AnimatedFerrisMascot.debugForceAnimationInTests = true;
        addTearDown(() {
          AnimatedFerrisMascot.debugForceAnimationInTests = false;
        });

        final GlobalKey boundaryKey = GlobalKey();
        final container = ProviderContainer();
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: ThemeData.dark(useMaterial3: true),
              home: Scaffold(
                backgroundColor: const Color(0xFF0E1118),
                body: Center(
                  child: RepaintBoundary(
                    key: boundaryKey,
                    child: Container(
                      width: 360.0,
                      height: 360.0,
                      color: const Color(0xFF0E1118),
                      alignment: Alignment.center,
                      child: const FerrisAvatar(
                        size: 220.0,
                        isStreaming: false,
                        isLatestAssistant: true,
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        );

        await tester.pump(const Duration(milliseconds: 16));

        final int totalFrames = captureDir != null ? 240 : 60;
        for (int frame = 0; frame < totalFrames; frame++) {
          // Trigger taps at frames 20, 55 (mid-animation!), 90 (mid-animation! -> sustained happy), and 135
          if (frame == 20 || frame == 55 || frame == 90 || frame == 135) {
            await tester.tap(find.byType(FerrisAvatar));
          }
          await tester.pump(const Duration(milliseconds: 16));

          if (captureDir != null) {
            await tester.runAsync(() async {
              final RenderRepaintBoundary boundary = boundaryKey.currentContext!
                  .findRenderObject()! as RenderRepaintBoundary;
              final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
              final byteData = await image.toByteData(
                format: ui.ImageByteFormat.png,
              );
              image.dispose();
              if (byteData != null) {
                final String framePath =
                    '$captureDir/frame_${frame.toString().padLeft(4, '0')}.png';
                await File(framePath).writeAsBytes(
                  byteData.buffer.asUint8List(),
                );
              }
            });
          }
        }

        // Flush remaining timers
        await tester.pump(const Duration(seconds: 35));
        expect(find.byType(Text), findsNothing);
      },
    );

    test(
      'AvatarSpringPhysics keeps streaming motion calm and subtle without horizontal scuttle',
      () {
        final physics = AvatarSpringPhysics();
        for (int frame = 0; frame < 180; frame++) {
          physics.step(0.016, isStreaming: true, comboCount: 0);
          expect(physics.dx.abs(), lessThan(0.001));
          expect(physics.dy.abs(), lessThan(1.0));
          expect((physics.scaleX - 1.0).abs(), lessThan(0.015));
          expect((physics.scaleY - 1.0).abs(), lessThan(0.015));
          expect(physics.tiltAngle.abs(), lessThan(0.03));
          expect(physics.chainAuroraIntensity, lessThan(0.50));
        }

        // When streaming stops, springs settle smoothly back to rest without a jump
        for (int frame = 0; frame < 120; frame++) {
          physics.step(0.016, isStreaming: false, comboCount: 0);
        }
        expect(
          physics.isAtRest(isStreaming: false, comboCount: 0),
          isTrue,
        );
      },
    );
  });
}
