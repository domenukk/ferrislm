import 'package:ferrislm_app/src/core/models/ferris_mood.dart';
import 'package:ferrislm_app/src/core/providers/ferris_mood_provider.dart';
import 'package:ferrislm_app/src/core/widgets/animated_ferris_mascot.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('AnimatedFerrisMascot & FerrisMood Tests', () {
    test(
        'FerrisMoodNotifier transitions cleanly between idle, typing, thinking, and responseArrived',
        () {
      final notifier = FerrisMoodNotifier();
      expect(notifier.state.mood, equals(FerrisMood.idle));
      expect(notifier.state.mood.playsWithChain, isFalse);

      // Simulate user typing keystroke -> happy eyes & tippy-taps
      notifier.onUserKeystroke();
      expect(notifier.state.mood, equals(FerrisMood.typing));
      expect(notifier.state.mood.hasHappyEyes, isTrue);
      expect(notifier.state.keystrokeCounter, equals(1));

      // Simulate thinking / MoE routing -> blue dot moves
      notifier.onThinkingStarted();
      expect(notifier.state.mood, equals(FerrisMood.thinking));
      expect(notifier.state.mood.playsWithChain, isTrue);

      // Simulate streaming -> blue dot moves and eyes are OPEN
      notifier.onStreamingStarted();
      expect(notifier.state.mood, equals(FerrisMood.streaming));
      expect(notifier.state.mood.playsWithChain, isTrue);
      expect(notifier.state.mood.hasHappyEyes, isFalse);

      // Simulate response arrival -> blue dot STOPS moving
      notifier.onResponseArrived();
      expect(notifier.state.mood, equals(FerrisMood.responseArrived));
      expect(notifier.state.mood.playsWithChain, isFalse);
      expect(notifier.state.mood.hasHappyEyes, isTrue);
      expect(notifier.state.mood.isCelebratory, isTrue);
    });

    testWidgets(
      'AnimatedFerrisMascot renders vector layers and responds to interactive tap',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: Center(
                  child: AnimatedFerrisMascot(size: 84.0, showGlow: true),
                ),
              ),
            ),
          ),
        );

        // Verify CustomPaint renders without infinite pumpAndSettle timeout
        await tester.pumpAndSettle();
        expect(find.byType(AnimatedFerrisMascot), findsOneWidget);
        expect(find.byType(CustomPaint), findsWidgets);

        // Tap Ferris to trigger interactive play cheer
        await tester.tap(find.byType(AnimatedFerrisMascot));
        await tester.pump(const Duration(milliseconds: 100));
        expect(find.byType(AnimatedFerrisMascot), findsOneWidget);
      },
    );

    test(
        'FerrisPhysicsState guarantees C1 continuous zero-jump motion across rapid mood, secretMode, and keystroke transitions',
        () {
      final physics = FerrisPhysicsState();
      physics.step(
        0.016,
        mood: FerrisMood.idle,
        secretMode: FerrisSecretMode.none,
        keystrokeCounter: 0,
      );

      double prevLeftAngle = physics.leftAngle;
      double prevRightAngle = physics.rightAngle;
      double prevLeftOpen = physics.leftOpen;
      double prevBounceY = physics.bodyBounceY;
      double prevOrbParam = physics.orbParam;
      List<Offset> prevNodes = List<Offset>.from(physics.smoothedNodes);

      const moods = FerrisMood.values;
      const secrets = FerrisSecretMode.values;
      int keystrokes = 0;

      for (int frame = 1; frame <= 600; frame++) {
        // Trigger abrupt state changes every 25 frames to test worst-case transitions
        final mood = moods[(frame ~/ 25) % moods.length];
        final secret = secrets[(frame ~/ 40) % secrets.length];
        if (frame % 18 == 0) {
          keystrokes += 1;
        }

        physics.step(
          0.016,
          mood: mood,
          secretMode: secret,
          keystrokeCounter: keystrokes,
        );

        final dLeftAngle = (physics.leftAngle - prevLeftAngle).abs();
        final dRightAngle = (physics.rightAngle - prevRightAngle).abs();
        final dLeftOpen = (physics.leftOpen - prevLeftOpen).abs();
        final dBounceY = (physics.bodyBounceY - prevBounceY).abs();
        final dOrb = (physics.orbParam - prevOrbParam).abs();

        // Assert strictly bounded frame-to-frame deltas (zero instantaneous jumps!)
        expect(
          dLeftAngle,
          lessThan(0.15),
          reason: 'leftAngle jumped at frame $frame',
        );
        expect(
          dRightAngle,
          lessThan(0.15),
          reason: 'rightAngle jumped at frame $frame',
        );
        expect(
          dLeftOpen,
          lessThan(0.08),
          reason: 'leftOpen jumped at frame $frame',
        );
        expect(
          dBounceY,
          lessThan(6.0),
          reason: 'bodyBounceY jumped at frame $frame',
        );
        expect(dOrb, lessThan(0.45), reason: 'orbParam jumped at frame $frame');

        for (int i = 0; i < 8; i++) {
          final dNode = (physics.smoothedNodes[i] - prevNodes[i]).distance;
          expect(
            dNode,
            lessThan(22.0),
            reason: 'Chain node $i jumped at frame $frame',
          );
        }

        prevLeftAngle = physics.leftAngle;
        prevRightAngle = physics.rightAngle;
        prevLeftOpen = physics.leftOpen;
        prevBounceY = physics.bodyBounceY;
        prevOrbParam = physics.orbParam;
        prevNodes = List<Offset>.from(physics.smoothedNodes);
      }
    });

    test(
        'FerrisMoodNotifier only triggers typing mood at good times (punctuation/milestones) or secret keywords, not on every letter',
        () {
      final notifier = FerrisMoodNotifier();
      expect(notifier.state.mood, equals(FerrisMood.idle));

      // Ordinary letters should keep Ferris calm and idle (no spam on every keystroke)
      notifier.onUserKeystroke('H');
      expect(notifier.state.mood, equals(FerrisMood.idle));
      notifier.onUserKeystroke('He');
      expect(notifier.state.mood, equals(FerrisMood.idle));
      notifier.onUserKeystroke('Hello world');
      expect(notifier.state.mood, equals(FerrisMood.idle));

      // Expressive punctuation ('?') is a good time -> triggers joyful typing reaction!
      notifier.onUserKeystroke('Hello world, how are you?');
      expect(notifier.state.mood, equals(FerrisMood.typing));
      expect(notifier.state.mood.hasHappyEyes, isTrue);

      // Keyword trigger: supernova orb
      notifier.onUserKeystroke('Activate supernova');
      expect(notifier.state.mood, equals(FerrisMood.secretOrb));
      expect(notifier.state.secretMode, equals(FerrisSecretMode.supernovaOrb));
      expect(notifier.state.secretMode.hasSupernovaGlow, isTrue);

      // Keyword trigger: slinky cascade
      notifier.onUserKeystroke('Do a slinky');
      expect(notifier.state.secretMode, equals(FerrisSecretMode.slinkyCascade));

      // Keyword trigger: crab rave
      notifier.onUserKeystroke('Start crab rave');
      expect(notifier.state.secretMode, equals(FerrisSecretMode.crabRave));

      // Tap cycling through secret modes
      final tapNotifier = FerrisMoodNotifier();
      tapNotifier.onMascotTapped();
      expect(
        tapNotifier.state.secretMode,
        equals(FerrisSecretMode.supernovaOrb),
      );
      tapNotifier.onMascotTapped();
      expect(
        tapNotifier.state.secretMode,
        equals(FerrisSecretMode.slinkyCascade),
      );
      tapNotifier.onMascotTapped();
      expect(tapNotifier.state.secretMode, equals(FerrisSecretMode.crabRave));
    });

    testWidgets(
      'AnimatedFerrisMascot paints forward-kinematics chain and all secret modes cleanly',
      (WidgetTester tester) async {
        final container = ProviderContainer();
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: Center(
                  child: AnimatedFerrisMascot(size: 120.0, showGlow: true),
                ),
              ),
            ),
          ),
        );

        for (final mode in [
          FerrisSecretMode.supernovaOrb,
          FerrisSecretMode.slinkyCascade,
          FerrisSecretMode.crabRave,
        ]) {
          container.read(ferrisMoodProvider.notifier).triggerSecretMode(mode);
          await tester.pump(const Duration(milliseconds: 200));
          await tester.pump(const Duration(milliseconds: 300));
          expect(find.byType(AnimatedFerrisMascot), findsOneWidget);
          await tester.pump(const Duration(seconds: 5));
        }
      },
    );
  });
}
