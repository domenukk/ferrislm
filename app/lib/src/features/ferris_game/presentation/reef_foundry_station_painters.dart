import 'dart:math' as math;
import 'package:flutter/material.dart';

import '../../../core/constants/reef_foundry_constants.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../providers/reef_tide_run.dart';

part 'reef_foundry_station_congestion_painter.dart';

/// Data class representing a dynamic visual burst on the Foundry grid.
class ReefBoardBurst {
  final int col;
  final int row;
  final double progress;
  final Color color;

  const ReefBoardBurst({
    required this.col,
    required this.row,
    required this.progress,
    required this.color,
  });
}

/// Actionable hint icons rendered inside floating board node captions.
enum BoardHintIcon {
  none,
  upgradeChevron,
  forkArrow,
  connectLink,
}

/// Zero-allocation, high-performance static station painters for Ocean Reef stations,
/// aura halos, upgrade level pips, and tactical status captions.
abstract final class ReefStationPainter {
  static final Paint _sharedStrokePaint = Paint()
    ..style = PaintingStyle.stroke
    ..strokeJoin = StrokeJoin.round;

  static final Paint _sharedFillPaint = Paint()..style = PaintingStyle.fill;
  static final Paint _sharedShaderPaint = Paint()..style = PaintingStyle.fill;
  static final Path _sharedPath = Path();
  static final TextPainter _sharedTextPainter = TextPainter(
    textDirection: TextDirection.ltr,
    maxLines: 1,
  );

  static Paint stroke(
    Color color,
    double width, [
    StrokeCap cap = StrokeCap.round,
  ]) {
    _sharedStrokePaint
      ..shader = null
      ..maskFilter = null
      ..strokeWidth = width
      ..strokeCap = cap
      ..color = color;
    return _sharedStrokePaint;
  }

  static Paint fill(Color color) {
    _sharedFillPaint
      ..shader = null
      ..maskFilter = null
      ..color = color;
    return _sharedFillPaint;
  }

  static Paint shader(Shader shader) {
    _sharedShaderPaint
      ..maskFilter = null
      ..shader = shader;
    return _sharedShaderPaint;
  }

  /// Soft warm aura behind Ferris (`coreNestCol`, `coreNestRow`) destination terminal,
  /// with zero tacky text captions underneath.
  static void paintCoreNestTerminal(
    Canvas canvas,
    Offset center,
    double r, {
    required bool isDark,
  }) {
    final double auraR = r * 1.85;
    canvas.drawCircle(
      center,
      auraR,
      shader(
        RadialGradient(
          colors: <Color>[
            ReefFoundryConstants.coralLineColor
                .withValues(alpha: isDark ? 0.24 : 0.28),
            ReefFoundryConstants.amberLineColor
                .withValues(alpha: isDark ? 0.10 : 0.14),
            Colors.transparent,
          ],
          stops: const <double>[0.0, 0.58, 1.0],
        ).createShader(Rect.fromCircle(center: center, radius: auraR)),
      ),
    );
  }

  static void _paintBoardHintIcon(
    Canvas canvas,
    double iconCenterX,
    double iconCenterY,
    Color accentColor,
    BoardHintIcon icon,
  ) {
    final Paint iconPaint = stroke(accentColor, 1.7);
    switch (icon) {
      case BoardHintIcon.upgradeChevron:
        final Path chevron = _sharedPath
          ..reset()
          ..moveTo(iconCenterX - 3.2, iconCenterY + 2.0)
          ..lineTo(iconCenterX, iconCenterY - 2.2)
          ..lineTo(iconCenterX + 3.2, iconCenterY + 2.0);
        canvas.drawPath(chevron, iconPaint);
      case BoardHintIcon.forkArrow:
        final Path arrow = _sharedPath
          ..reset()
          ..moveTo(iconCenterX - 3.0, iconCenterY - 2.2)
          ..lineTo(iconCenterX + 1.2, iconCenterY - 2.2)
          ..lineTo(iconCenterX + 3.2, iconCenterY)
          ..lineTo(iconCenterX + 1.2, iconCenterY + 2.2)
          ..lineTo(iconCenterX - 3.0, iconCenterY + 2.2);
        canvas.drawPath(arrow, iconPaint);
      case BoardHintIcon.connectLink:
        canvas.drawCircle(
          Offset(iconCenterX - 2.2, iconCenterY),
          1.8,
          iconPaint,
        );
        canvas.drawLine(
          Offset(iconCenterX - 0.8, iconCenterY),
          Offset(iconCenterX + 1.5, iconCenterY),
          iconPaint,
        );
        canvas.drawCircle(
          Offset(iconCenterX + 2.8, iconCenterY),
          1.8,
          iconPaint,
        );
      case BoardHintIcon.none:
        break;
    }
  }

  static void paintBoardNodeCaption({
    required Canvas canvas,
    required Offset center,
    required String text,
    required Color accentColor,
    required bool isHighlighted,
    required bool isDark,
    BoardHintIcon icon = BoardHintIcon.none,
  }) {
    final TextPainter tp = _sharedTextPainter
      ..text = TextSpan(
        text: text,
        style: TextStyle(
          fontFamily: 'Roboto',
          fontSize: 9.0,
          fontWeight: FontWeight.w800,
          color: isHighlighted
              ? accentColor
              : (isDark
                  ? ReefFoundryConstants.stationCreamFill
                  : ReefFoundryConstants.stationDarkCasing),
          letterSpacing: 0.5,
          fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
        ),
      )
      ..layout();

    final bool hasIcon = icon != BoardHintIcon.none;
    final double iconSlotWidth = hasIcon ? 10.0 : 0.0;
    final double pillWidth = tp.width + (hasIcon ? 18.0 : 10.0);
    final double pillHeight = tp.height + 4.0;

    final RRect pill = RRect.fromRectAndRadius(
      Rect.fromCenter(center: center, width: pillWidth, height: pillHeight),
      const Radius.circular(5.0),
    );
    canvas.drawRRect(
      pill,
      fill(
        (isDark
                ? ReefFoundryConstants.stationDarkCasing
                : ReefFoundryConstants.stationCreamFill)
            .withValues(alpha: 0.90),
      ),
    );
    canvas.drawRRect(
      pill,
      stroke(accentColor.withValues(alpha: isHighlighted ? 0.92 : 0.45), 1.2),
    );

    if (hasIcon) {
      _paintBoardHintIcon(
        canvas,
        center.dx - (pillWidth * 0.5) + 7.0,
        center.dy,
        accentColor,
        icon,
      );
      tp.paint(
        canvas,
        Offset(
          center.dx - (pillWidth * 0.5) + iconSlotWidth + 5.0,
          center.dy - tp.height * 0.5,
        ),
      );
    } else {
      tp.paint(
        canvas,
        Offset(center.dx - tp.width * 0.5, center.dy - tp.height * 0.5),
      );
    }
  }

  static void paintCircleStation(
    Canvas canvas,
    Offset center,
    double r,
    Color borderColor,
  ) {
    canvas.drawCircle(
      center,
      r + 1.8,
      fill(ReefFoundryConstants.stationDarkCasing.withValues(alpha: 0.88)),
    );
    canvas.drawCircle(center, r, fill(ReefFoundryConstants.stationCreamFill));
    canvas.drawCircle(center, r, stroke(borderColor, 3.6));
    canvas.drawCircle(center, r * 0.34, fill(borderColor));
  }

  static void paintTriangleStation(
    Canvas canvas,
    Offset center,
    double r,
    Color borderColor,
  ) {
    final double triR = r * 1.14;
    final Path triangle = _sharedPath
      ..reset()
      ..moveTo(center.dx, center.dy - triR)
      ..lineTo(center.dx + triR * 0.92, center.dy + triR * 0.68)
      ..lineTo(center.dx - triR * 0.92, center.dy + triR * 0.68)
      ..close();

    canvas.drawPath(
      triangle,
      stroke(
          ReefFoundryConstants.stationDarkCasing.withValues(alpha: 0.88), 6.8),
    );
    canvas.drawPath(triangle, fill(ReefFoundryConstants.stationCreamFill));
    canvas.drawPath(triangle, stroke(borderColor, 3.8));
  }

  static void paintDiamondStation(
    Canvas canvas,
    Offset center,
    double r,
    Color borderColor,
  ) {
    canvas.save();
    canvas.translate(center.dx, center.dy);
    canvas.rotate(math.pi / 4);
    final RRect diamond = RRect.fromRectAndRadius(
      Rect.fromCenter(center: Offset.zero, width: r * 1.52, height: r * 1.52),
      const Radius.circular(4.5),
    );
    canvas.drawRRect(
      diamond.inflate(1.8),
      fill(ReefFoundryConstants.stationDarkCasing.withValues(alpha: 0.88)),
    );
    canvas.drawRRect(diamond, fill(ReefFoundryConstants.stationCreamFill));
    canvas.drawRRect(diamond, stroke(borderColor, 3.6));
    canvas.restore();
  }

  static void paintInterchangeStation(
    Canvas canvas,
    Offset center,
    double r,
    Color accentColor, {
    required bool isTripleHub,
  }) {
    final double outerR = isTripleHub ? r * 1.06 : r * 0.96;
    canvas.drawCircle(
      center,
      outerR + 1.8,
      fill(ReefFoundryConstants.stationDarkCasing.withValues(alpha: 0.88)),
    );
    canvas.drawCircle(
        center, outerR, fill(ReefFoundryConstants.stationCreamFill));
    canvas.drawCircle(center, outerR, stroke(accentColor, 3.2));
    canvas.drawCircle(center, outerR * 0.56,
        stroke(ReefFoundryConstants.stationDarkCasing, 2.4));
    if (isTripleHub) {
      canvas.drawCircle(center, outerR * 0.24, fill(accentColor));
    }
  }

  static void paintPowerSubstation(
    Canvas canvas,
    Offset center,
    double r, {
    double charge = 0.0,
    double phase = 0.0,
  }) {
    final RRect box = RRect.fromRectAndRadius(
      Rect.fromCenter(center: center, width: r * 1.62, height: r * 1.62),
      const Radius.circular(6.5),
    );
    canvas.drawRRect(
      box.inflate(1.8),
      fill(ReefFoundryConstants.stationDarkCasing.withValues(alpha: 0.88)),
    );
    canvas.drawRRect(box, fill(ReefFoundryConstants.stationCreamFill));
    canvas.drawRRect(box, stroke(ReefFoundryConstants.tealLineColor, 3.4));

    final Path bolt = _sharedPath
      ..reset()
      ..moveTo(center.dx + r * 0.10, center.dy - r * 0.46)
      ..lineTo(center.dx - r * 0.26, center.dy + r * 0.04)
      ..lineTo(center.dx + r * 0.04, center.dy + r * 0.04)
      ..lineTo(center.dx - r * 0.10, center.dy + r * 0.46)
      ..lineTo(center.dx + r * 0.26, center.dy - r * 0.04)
      ..lineTo(center.dx - r * 0.04, center.dy - r * 0.04)
      ..close();
    canvas.drawPath(bolt, fill(ReefFoundryConstants.tealLineColor));

    final double safeCharge = charge.isFinite ? charge.clamp(0.0, 1.0) : 0.0;
    if (safeCharge > 0.0) {
      final bool isReady =
          safeCharge >= FerrisGameConstants.capacitorReadyChargeThreshold;
      final double arcR = r + 3.4;
      final Rect arcRect = Rect.fromCircle(center: center, radius: arcR);
      canvas.drawCircle(
        center,
        arcR,
        stroke(ReefFoundryConstants.tealLineColor.withValues(alpha: 0.22), 2.2),
      );
      final Color arcColor = isReady
          ? ReefFoundryConstants.goldHighlightColor
          : ReefFoundryConstants.tealLineColor;
      canvas.drawArc(
        arcRect,
        -math.pi / 2,
        2 * math.pi * safeCharge,
        false,
        stroke(arcColor, 2.8),
      );
      if (isReady) {
        final double pulse = 0.5 + 0.5 * math.sin(phase * 2.4);
        canvas.drawCircle(
          center,
          arcR + 2.0 + pulse * 2.4,
          stroke(
            ReefFoundryConstants.goldHighlightColor
                .withValues(alpha: 0.28 + 0.30 * pulse),
            1.6,
          ),
        );
      }
    }
  }

  static void paintBeaconStation(Canvas canvas, Offset center, double r) {
    canvas.drawCircle(
      center,
      r + 1.8,
      fill(ReefFoundryConstants.stationDarkCasing.withValues(alpha: 0.88)),
    );
    canvas.drawCircle(center, r, fill(ReefFoundryConstants.stationCreamFill));
    canvas.drawCircle(
        center, r, stroke(ReefFoundryConstants.warningRoseColor, 3.4));
    paintMiniStar(
        canvas, center, r * 0.52, ReefFoundryConstants.warningRoseColor);
  }

  static void paintSpikySeaUrchin(
    Canvas canvas,
    Offset center,
    double r, {
    required double phase,
  }) {
    final Paint spinePaint = stroke(ReefFoundryConstants.urchinSpineColor, 1.8);
    for (int i = 0; i < 8; i++) {
      final double a = i * math.pi / 4 + phase * 0.2;
      canvas.drawLine(
        center,
        Offset(
          center.dx + math.cos(a) * r * 1.38,
          center.dy + math.sin(a) * r * 1.38,
        ),
        spinePaint,
      );
    }
    canvas.drawCircle(
        center, r * 0.85, fill(ReefFoundryConstants.urchinCoreColor));
  }

  static void paintMiniStar(
    Canvas canvas,
    Offset center,
    double r,
    Color fillColor,
  ) {
    final Path star = _sharedPath
      ..reset()
      ..moveTo(center.dx, center.dy - r)
      ..lineTo(center.dx + r * 0.34, center.dy - r * 0.34)
      ..lineTo(center.dx + r, center.dy)
      ..lineTo(center.dx + r * 0.34, center.dy + r * 0.34)
      ..lineTo(center.dx, center.dy + r)
      ..lineTo(center.dx - r * 0.34, center.dy + r * 0.34)
      ..lineTo(center.dx - r, center.dy)
      ..lineTo(center.dx - r * 0.34, center.dy - r * 0.34)
      ..close();
    canvas.drawPath(star, fill(fillColor));
  }

  static String _paintStationShapeAndResolveRoleLabel(
    Canvas canvas,
    Offset center,
    double stationR,
    ReefTile tile, {
    double phase = 0.0,
  }) {
    switch (tile.kind) {
      case ReefNodeKind.harvester:
        paintCircleStation(
          canvas,
          center,
          stationR,
          ReefFoundryConstants.coralLineColor,
        );
        return tile.level > 1 ? 'Clam Lv.${tile.level}' : 'Clam +1';
      case ReefNodeKind.quantizer:
        paintTriangleStation(
          canvas,
          center,
          stationR,
          ReefFoundryConstants.amberLineColor,
        );
        return tile.level > 1
            ? 'Coral Lv.${tile.level}'
            : 'Coral ×${FerrisGameConstants.quantizerMultiplierBase.toStringAsFixed(1)}';
      case ReefNodeKind.prism:
        paintDiamondStation(
          canvas,
          center,
          stationR,
          ReefFoundryConstants.violetLineColor,
        );
        return tile.level > 1
            ? 'Prism Lv.${tile.level}'
            : 'Prism ×${FerrisGameConstants.prismMultiplierBase.toStringAsFixed(1)}';
      case ReefNodeKind.splitter:
        paintInterchangeStation(
          canvas,
          center,
          stationR,
          ReefFoundryConstants.amberLineColor,
          isTripleHub: false,
        );
        return tile.level > 1 ? 'Eddy Lv.${tile.level}' : 'Eddy Split';
      case ReefNodeKind.moeRouter:
        paintInterchangeStation(
          canvas,
          center,
          stationR,
          ReefFoundryConstants.violetLineColor,
          isTripleHub: true,
        );
        return tile.level > 1 ? 'Tide Gate Lv.${tile.level}' : 'Tide Gate 2×';
      case ReefNodeKind.capacitor:
        paintPowerSubstation(
          canvas,
          center,
          stationR,
          charge: tile.charge,
          phase: phase,
        );
        return tile.level > 1 ? 'Geyser Lv.${tile.level}' : 'Geyser 2×';
      case ReefNodeKind.turret:
        paintBeaconStation(canvas, center, stationR);
        return tile.level > 1 ? 'Anemone Lv.${tile.level}' : 'Anemone 3×3';
      case ReefNodeKind.conveyor:
      case ReefNodeKind.empty:
      case ReefNodeKind.coreNest:
        return 'Clam';
    }
  }

  static void _paintStationPortArrow(
    Canvas canvas,
    Offset center,
    double stationR,
    GridDirection direction,
    Color accentColor,
  ) {
    final double angle = direction.angleRadians;
    final Offset tip = Offset(
      center.dx + math.cos(angle) * (stationR + 5.8),
      center.dy + math.sin(angle) * (stationR + 5.8),
    );
    final Offset leftWing = Offset(
      center.dx + math.cos(angle - 0.38) * (stationR + 0.6),
      center.dy + math.sin(angle - 0.38) * (stationR + 0.6),
    );
    final Offset rightWing = Offset(
      center.dx + math.cos(angle + 0.38) * (stationR + 0.6),
      center.dy + math.sin(angle + 0.38) * (stationR + 0.6),
    );
    final Path port = _sharedPath
      ..reset()
      ..moveTo(tip.dx, tip.dy)
      ..lineTo(leftWing.dx, leftWing.dy)
      ..lineTo(rightWing.dx, rightWing.dy)
      ..close();
    canvas.drawPath(
      port,
      stroke(
          ReefFoundryConstants.stationDarkCasing.withValues(alpha: 0.88), 2.2),
    );
    canvas.drawPath(port, fill(accentColor));
  }

  static void _paintUpgradeLevelPips(
    Canvas canvas,
    Offset center,
    double stationR,
    int level,
  ) {
    if (level <= 1) return;
    final int pipCount = (level - 1).clamp(1, 4);
    const double spacing = 5.4;
    final double startX = center.dx - ((pipCount - 1) * spacing * 0.5);
    final double y = center.dy + stationR + 4.8;
    for (int i = 0; i < pipCount; i++) {
      final Offset p = Offset(startX + i * spacing, y);
      canvas.drawCircle(
        p,
        2.6,
        fill(ReefFoundryConstants.stationDarkCasing.withValues(alpha: 0.85)),
      );
      canvas.drawCircle(p, 1.8, fill(ReefFoundryConstants.goldHighlightColor));
    }
  }

  /// Paints geometric Ocean Reef stations with output port arrows, level pips,
  /// stacked pearl queue indicators, overflow rings, and disconnected `?` cues.
  static void paintMiniMetroStation({
    required Canvas canvas,
    required Offset center,
    required double r,
    required ReefTile tile,
    required double flowAngle,
    double phase = 0.0,
    required int localTraffic,
    required bool isDeadEndStation,
    bool isDisconnectedOrLooping = false,
    required bool isFocused,
    required List<PacketEntity> packets,
    StationQueueState? tideQueue,
    required bool isDark,
    required Color emptyTileColor,
  }) {
    if (tile.kind == ReefNodeKind.empty) {
      canvas.drawCircle(
        center,
        2.2,
        fill(emptyTileColor.withValues(alpha: isDark ? 0.45 : 0.55)),
      );
      return;
    }

    if (tile.kind == ReefNodeKind.coreNest) {
      paintCoreNestTerminal(canvas, center, r, isDark: isDark);
      return;
    }

    if (tile.kind == ReefNodeKind.conveyor) {
      final double jointR = r * 0.30;
      canvas.drawCircle(
        center,
        jointR + 1.6,
        fill(ReefFoundryConstants.stationDarkCasing.withValues(alpha: 0.85)),
      );
      canvas.drawCircle(
        center,
        jointR,
        fill(ReefFoundryConstants.stationCreamFill),
      );
      canvas.drawCircle(
        center,
        jointR,
        stroke(ReefFoundryConstants.tealLineColor, 2.2),
      );
      if (isDisconnectedOrLooping) {
        _paintDisconnectedBadge(
          canvas: canvas,
          center: center,
          stationR: jointR + 2.0,
          isDark: isDark,
        );
      }
      return;
    }

    final double stationR = r * 0.78;
    _paintStationPortArrow(
      canvas,
      center,
      stationR,
      tile.direction,
      ReefFoundryConstants.goldHighlightColor,
    );
    final String shortRoleLabel = _paintStationShapeAndResolveRoleLabel(
      canvas,
      center,
      stationR,
      tile,
      phase: phase,
    );
    _paintUpgradeLevelPips(canvas, center, stationR, tile.level);

    _paintCongestionRingAndCaption(
      canvas: canvas,
      center: center,
      stationR: stationR,
      tile: tile,
      flowAngle: flowAngle,
      phase: phase,
      isDeadEndStation: isDeadEndStation,
      isDisconnectedOrLooping: isDisconnectedOrLooping,
      isFocused: isFocused,
      packets: packets,
      tideQueue: tideQueue,
      isDark: isDark,
      shortRoleLabel: shortRoleLabel,
    );
  }
}
