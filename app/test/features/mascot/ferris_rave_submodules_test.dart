import 'dart:math' as math;
import 'dart:ui';

import 'package:ferrislm_app/src/core/widgets/ferris_rave_painter.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('FerrisRavePalette & SceneAnchors Unit Tests', () {
    test('FerrisRavePalette exposes 6 distinct vibrant sweep colors', () {
      expect(FerrisRavePalette.sweepPalette.length, equals(6));
      expect(FerrisRavePalette.sweepPalette[0], equals(FerrisRavePalette.aqua));
      expect(
          FerrisRavePalette.sweepPalette[1], equals(FerrisRavePalette.magenta));
      expect(
          FerrisRavePalette.sweepPalette[2], equals(FerrisRavePalette.amber));
      expect(
          FerrisRavePalette.sweepPalette[3], equals(FerrisRavePalette.violet));
      expect(FerrisRavePalette.sweepPalette[4],
          equals(FerrisRavePalette.seaGlass));
      expect(
          FerrisRavePalette.sweepPalette[5], equals(FerrisRavePalette.coral));

      final Set<Color> uniqueHues = FerrisRavePalette.sweepPalette.toSet();
      expect(uniqueHues.length, equals(6));
    });

    test('FerrisRavePainter re-exports palette colors with 100% parity', () {
      expect(FerrisRavePainter.coral, equals(FerrisRavePalette.coral));
      expect(FerrisRavePainter.amber, equals(FerrisRavePalette.amber));
      expect(FerrisRavePainter.seaGlass, equals(FerrisRavePalette.seaGlass));
      expect(FerrisRavePainter.aqua, equals(FerrisRavePalette.aqua));
      expect(FerrisRavePainter.magenta, equals(FerrisRavePalette.magenta));
      expect(FerrisRavePainter.violet, equals(FerrisRavePalette.violet));
    });

    test('FerrisRaveSceneAnchors coordinates match viewBox space', () {
      expect(FerrisRaveSceneAnchors.sceneCenterX, equals(600.0));
      expect(FerrisRaveSceneAnchors.sceneTopY, equals(-195.0));
      expect(FerrisRaveSceneAnchors.floorY, equals(806.0));
      expect(FerrisRaveSceneAnchors.twoPi, closeTo(2.0 * math.pi, 1e-6));
      expect(FerrisRaveSceneAnchors.halfPi, closeTo(math.pi / 2.0, 1e-6));
    });
  });

  group('FerrisDiscoBallPainter Unit Tests', () {
    test('resolveBallCenter clamps X within [460.0, 740.0]', () {
      final Offset leftClamped = FerrisDiscoBallPainter.resolveBallCenter(
        apexPos: const Offset(100.0, -80.0),
        rad: 0.0,
      );
      expect(leftClamped.dx, equals(460.0));

      final Offset rightClamped = FerrisDiscoBallPainter.resolveBallCenter(
        apexPos: const Offset(999.0, -80.0),
        rad: 0.0,
      );
      expect(rightClamped.dx, equals(740.0));

      final Offset centerInBounds = FerrisDiscoBallPainter.resolveBallCenter(
        apexPos: const Offset(600.0, -80.0),
        rad: 0.0,
      );
      expect(centerInBounds.dx, equals(600.0));
    });

    test('resolveBallCenter applies hover oscillation over rad frames', () {
      final Offset at0 = FerrisDiscoBallPainter.resolveBallCenter(
        apexPos: const Offset(600.0, -80.0),
        rad: 0.0,
      );
      final Offset atQuarterCycle = FerrisDiscoBallPainter.resolveBallCenter(
        apexPos: const Offset(600.0, -80.0),
        rad: math.pi / (2.0 * 2.2),
      );
      expect((atQuarterCycle.dy - at0.dy).abs(), closeTo(8.0, 0.1));
    });

    test('paintDiscoBall executes without errors across intensity levels', () {
      final PictureRecorder recorder = PictureRecorder();
      final Canvas canvas = Canvas(recorder);

      for (final double intensity in <double>[0.0, 0.25, 0.75, 1.0]) {
        FerrisDiscoBallPainter.paintDiscoBall(
          canvas: canvas,
          apexPos: const Offset(600.0, -80.0),
          rad: 1.2,
          intensity: intensity,
        );
      }

      final Picture picture = recorder.endRecording();
      expect(picture, isNotNull);
    });
  });

  group('FerrisRaveLightingPainter Unit Tests', () {
    test('paintStageLights paints beams, pools, and speckles without errors',
        () {
      final PictureRecorder recorder = PictureRecorder();
      final Canvas canvas = Canvas(recorder);

      for (final double intensity in <double>[0.0, 0.5, 1.0]) {
        FerrisRaveLightingPainter.paintStageLights(
          canvas: canvas,
          apexPos: const Offset(600.0, -80.0),
          rad: 0.8,
          intensity: intensity,
        );
      }

      final Picture picture = recorder.endRecording();
      expect(picture, isNotNull);
    });

    test('paintCarapaceSpeckles renders body stardust without errors', () {
      final PictureRecorder recorder = PictureRecorder();
      final Canvas canvas = Canvas(recorder);

      for (final double intensity in <double>[0.0, 0.3, 0.9]) {
        FerrisRaveLightingPainter.paintCarapaceSpeckles(
          canvas: canvas,
          rad: 2.1,
          intensity: intensity,
        );
      }

      final Picture picture = recorder.endRecording();
      expect(picture, isNotNull);
    });

    test('FerrisRavePainter delegates seamlessly to lighting and disco ball',
        () {
      final Offset viaCoordinator = FerrisRavePainter.resolveBallCenter(
        apexPos: const Offset(600.0, -80.0),
        rad: 0.5,
      );
      final Offset viaDirect = FerrisDiscoBallPainter.resolveBallCenter(
        apexPos: const Offset(600.0, -80.0),
        rad: 0.5,
      );
      expect(viaCoordinator, equals(viaDirect));

      final PictureRecorder recorder = PictureRecorder();
      final Canvas canvas = Canvas(recorder);

      expect(
        () => FerrisRavePainter.paintStageLights(
          canvas: canvas,
          apexPos: const Offset(600.0, -80.0),
          rad: 0.5,
          intensity: 1.0,
        ),
        returnsNormally,
      );

      expect(
        () => FerrisRavePainter.paintDiscoBall(
          canvas: canvas,
          apexPos: const Offset(600.0, -80.0),
          rad: 0.5,
          intensity: 1.0,
        ),
        returnsNormally,
      );

      expect(
        () => FerrisRavePainter.paintCarapaceSpeckles(
          canvas: canvas,
          rad: 0.5,
          intensity: 1.0,
        ),
        returnsNormally,
      );

      final Picture picture = recorder.endRecording();
      expect(picture, isNotNull);
    });
  });
}
