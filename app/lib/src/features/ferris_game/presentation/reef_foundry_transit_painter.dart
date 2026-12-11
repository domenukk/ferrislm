import 'dart:math' as math;
import 'package:flutter/material.dart';

import '../../../core/constants/reef_foundry_constants.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../providers/ferris_reef_simulator.dart';
import '../providers/reef_tide_run.dart';
import 'reef_foundry_station_painters.dart';

/// Zero-allocation, high-performance static current, terrain, and pearl capsule
/// painter for the Ocean Reef Foundry lagoon canvas.
abstract final class ReefFoundryTransitPainter {
  static const Color coralLineColor = ReefFoundryConstants.coralLineColor;
  static const Color amberLineColor = ReefFoundryConstants.amberLineColor;
  static const Color goldHighlightColor =
      ReefFoundryConstants.goldHighlightColor;
  static const Color tealLineColor = ReefFoundryConstants.tealLineColor;
  static const Color violetLineColor = ReefFoundryConstants.violetLineColor;
  static const Color warningRoseColor = ReefFoundryConstants.warningRoseColor;
  static const Color stationCreamFill = ReefFoundryConstants.stationCreamFill;
  static const Color stationDarkCasing = ReefFoundryConstants.stationDarkCasing;
  static const Color lightLineCasing = ReefFoundryConstants.lightLineCasing;

  static const double tier2MultiplierThreshold =
      ReefFoundryConstants.tier2MultiplierThreshold;
  static const double tier3MultiplierThreshold =
      ReefFoundryConstants.tier3MultiplierThreshold;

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

  static Paint _stroke(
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

  static Paint _fill(Color color) {
    _sharedFillPaint
      ..shader = null
      ..maskFilter = null
      ..color = color;
    return _sharedFillPaint;
  }

  static Paint _shader(Shader shader) {
    _sharedShaderPaint
      ..maskFilter = null
      ..shader = shader;
    return _sharedShaderPaint;
  }

  /// Resolves the signature Ocean Reef current line color for a route originating at [tile].
  static Color resolveMetroLineColor(ReefTile tile, ReefTile destTile) {
    if (destTile.kind == ReefNodeKind.prism ||
        tile.kind == ReefNodeKind.prism ||
        tile.kind == ReefNodeKind.moeRouter) {
      return violetLineColor;
    }
    if (destTile.kind == ReefNodeKind.quantizer ||
        tile.kind == ReefNodeKind.quantizer ||
        tile.kind == ReefNodeKind.splitter) {
      return amberLineColor;
    }
    if (tile.kind == ReefNodeKind.capacitor ||
        destTile.kind == ReefNodeKind.capacitor ||
        tile.row == 1) {
      return tealLineColor;
    }
    return switch (tile.row % 4) {
      0 => coralLineColor,
      1 => tealLineColor,
      2 => amberLineColor,
      _ => violetLineColor,
    };
  }

  /// Calculates center point of a grid tile coordinate.
  static Offset nodeCenter(int col, int row, double cellW, double cellH) {
    final int c = col.clamp(0, FerrisGameConstants.gridCols - 1);
    final int r = row.clamp(0, FerrisGameConstants.gridRows - 1);
    return Offset((c + 0.5) * cellW, (r + 0.5) * cellH);
  }

  /// Layered tidal lagoon bathymetric rings, soft ocean current waves, and
  /// crisp seabed tile guide lines.
  static void paintSubtleMetroGridAndWaterContour({
    required Canvas canvas,
    required Size size,
    required double cellW,
    required double cellH,
    required Color emptyTileColor,
    required bool isDark,
    double phase = 0.0,
  }) {
    // 1. Soft bathymetric depth gradient radiating from Ferris Cove
    final Offset coveCenter = nodeCenter(
      FerrisGameConstants.coreNestCol,
      FerrisGameConstants.coreNestRow,
      cellW,
      cellH,
    );
    final double maxR = math.max(size.width, size.height) * 1.15;
    final Color shallowTint = isDark
        ? const Color(0xFF193238).withValues(alpha: 0.42)
        : const Color(0xFFCCF0EE).withValues(alpha: 0.34);
    final Color midTint = isDark
        ? const Color(0xFF152229).withValues(alpha: 0.28)
        : const Color(0xFFE7F5F2).withValues(alpha: 0.22);
    canvas.drawRect(
      Offset.zero & size,
      _shader(
        RadialGradient(
          center: Alignment(
            (coveCenter.dx / math.max(1.0, size.width)) * 2.0 - 1.0,
            (coveCenter.dy / math.max(1.0, size.height)) * 2.0 - 1.0,
          ),
          radius: 1.15,
          colors: <Color>[shallowTint, midTint, Colors.transparent],
          stops: const <double>[0.0, 0.48, 1.0],
        ).createShader(Offset.zero & size),
      ),
    );

    // 2. Bathymetric contour rings around Ferris Cove
    final Paint ringPaint = _stroke(
      tealLineColor.withValues(alpha: isDark ? 0.11 : 0.14),
      1.2,
    );
    for (int i = 1; i <= 4; i++) {
      final double r = maxR * (i * 0.21) + math.sin(phase + i * 0.7) * 2.5;
      canvas.drawCircle(coveCenter, r, ringPaint);
    }

    // 3. Subtle animated ocean current ribbons flowing gently across the lagoon
    final Paint wavePaint = _stroke(
      tealLineColor.withValues(alpha: isDark ? 0.08 : 0.11),
      1.3,
    );
    for (int r = 0; r < FerrisGameConstants.gridRows; r++) {
      final double baseY = (r + 0.5) * cellH;
      final Path wavePath = _sharedPath..reset();
      const int steps = 16;
      for (int s = 0; s <= steps; s++) {
        final double frac = s / steps;
        final double x = frac * size.width;
        final double y = baseY +
            math.sin(frac * math.pi * 3.0 - phase + r * 1.1) * (cellH * 0.06);
        if (s == 0) {
          wavePath.moveTo(x, y);
        } else {
          wavePath.lineTo(x, y);
        }
      }
      canvas.drawPath(wavePath, wavePaint);
    }

    // 4. Crisp seabed tile guide intersections
    final Paint gridGuidePaint = _stroke(
      emptyTileColor.withValues(alpha: isDark ? 0.18 : 0.24),
      1.0,
    );
    for (int r = 0; r < FerrisGameConstants.gridRows; r++) {
      canvas.drawLine(
        nodeCenter(0, r, cellW, cellH),
        nodeCenter(FerrisGameConstants.gridCols - 1, r, cellW, cellH),
        gridGuidePaint,
      );
    }
    for (int c = 0; c < FerrisGameConstants.gridCols; c++) {
      canvas.drawLine(
        nodeCenter(c, 0, cellW, cellH),
        nodeCenter(c, FerrisGameConstants.gridRows - 1, cellW, cellH),
        gridGuidePaint,
      );
    }
  }

  /// Paints Tide Run terrain tiles: glowing `×2` hydrothermal vents and
  /// dredgeable coral boulder obstacles.
  static void paintTerrainOverlays({
    required Canvas canvas,
    required TideMapLayout? mapLayout,
    required Set<String> clearedRocks,
    required double cellW,
    required double cellH,
    required double podRadius,
    required double phase,
    required bool isDark,
    required bool highlightDredgeTargets,
  }) {
    if (mapLayout == null) return;
    final double pulse = 0.5 + 0.5 * math.sin(phase * 1.5);
    for (int r = 0; r < FerrisGameConstants.gridRows; r++) {
      for (int c = 0; c < FerrisGameConstants.gridCols; c++) {
        final Offset center = nodeCenter(c, r, cellW, cellH);
        if (mapLayout.isThermalVent(c, r)) {
          _paintThermalVentTile(
            canvas: canvas,
            center: center,
            podRadius: podRadius,
            pulse: pulse,
            isDark: isDark,
          );
        }
        final bool isRock =
            mapLayout.isRock(c, r) && !clearedRocks.contains('$c,$r');
        if (isRock) {
          _paintCoralBoulderObstacle(
            canvas: canvas,
            center: center,
            podRadius: podRadius,
            pulse: pulse,
            highlightDredge: highlightDredgeTargets,
          );
        }
      }
    }
  }

  static void _paintThermalVentTile({
    required Canvas canvas,
    required Offset center,
    required double podRadius,
    required double pulse,
    required bool isDark,
  }) {
    final double glowR = podRadius * (1.58 + 0.14 * pulse);
    canvas.drawCircle(
      center,
      glowR,
      _shader(
        RadialGradient(
          colors: <Color>[
            ReefFoundryConstants.thermalVentGoldColor
                .withValues(alpha: isDark ? 0.30 : 0.34),
            ReefFoundryConstants.thermalVentTealColor
                .withValues(alpha: isDark ? 0.20 : 0.24),
            Colors.transparent,
          ],
          stops: const <double>[0.0, 0.55, 1.0],
        ).createShader(Rect.fromCircle(center: center, radius: glowR)),
      ),
    );
    canvas.drawCircle(
      center,
      podRadius * (0.95 + 0.12 * pulse),
      _stroke(
        ReefFoundryConstants.thermalVentTealColor
            .withValues(alpha: 0.45 + 0.25 * pulse),
        1.6,
      ),
    );
    final TextPainter tp = _sharedTextPainter
      ..text = TextSpan(
        text: '×2',
        style: TextStyle(
          fontFamily: 'Roboto',
          fontSize: 9.0,
          fontWeight: FontWeight.w900,
          color: isDark
              ? ReefFoundryConstants.thermalVentGoldColor
              : const Color(0xFF0F766E),
        ),
      )
      ..layout();
    tp.paint(
      canvas,
      Offset(
        center.dx - tp.width * 0.5,
        center.dy + podRadius * 0.96 - tp.height * 0.5,
      ),
    );
  }

  static void _paintCoralBoulderObstacle({
    required Canvas canvas,
    required Offset center,
    required double podRadius,
    required double pulse,
    required bool highlightDredge,
  }) {
    final double r = podRadius * 0.96;
    // Seabed shadow
    canvas.drawCircle(
      Offset(center.dx + 1.5, center.dy + 2.5),
      r * 1.04,
      _fill(stationDarkCasing.withValues(alpha: 0.55)),
    );
    // Faceted coral boulder polygon
    final Path rock = _sharedPath
      ..reset()
      ..moveTo(center.dx - r * 0.78, center.dy + r * 0.48)
      ..lineTo(center.dx - r * 0.92, center.dy - r * 0.15)
      ..lineTo(center.dx - r * 0.36, center.dy - r * 0.84)
      ..lineTo(center.dx + r * 0.42, center.dy - r * 0.76)
      ..lineTo(center.dx + r * 0.92, center.dy - r * 0.10)
      ..lineTo(center.dx + r * 0.72, center.dy + r * 0.58)
      ..lineTo(center.dx - r * 0.08, center.dy + r * 0.78)
      ..close();
    canvas.drawPath(rock, _fill(ReefFoundryConstants.boulderSlateColor));
    canvas.drawPath(
      rock,
      _stroke(
        highlightDredge
            ? goldHighlightColor.withValues(alpha: 0.75 + 0.25 * pulse)
            : stationDarkCasing.withValues(alpha: 0.85),
        highlightDredge ? 2.6 : 2.0,
      ),
    );
    // Ridge highlight facet
    final Path ridge = _sharedPath
      ..reset()
      ..moveTo(center.dx - r * 0.42, center.dy - r * 0.20)
      ..lineTo(center.dx - r * 0.16, center.dy - r * 0.62)
      ..lineTo(center.dx + r * 0.34, center.dy - r * 0.46)
      ..lineTo(center.dx + r * 0.10, center.dy - r * 0.06)
      ..close();
    canvas.drawPath(
      ridge,
      _fill(ReefFoundryConstants.boulderHighlightColor.withValues(alpha: 0.70)),
    );
  }

  /// Paints hovered placement ghost preview, `3×3` Anemone tactical range,
  /// 4-way Geyser surge highlights, and golden synergy preview links.
  static void paintPlacementPreviewAndSynergies({
    required Canvas canvas,
    required List<ReefTile> gridTiles,
    required int cursorCol,
    required int cursorRow,
    required ReefNodeKind? previewNodeKind,
    required GridDirection? previewDirection,
    required double cellW,
    required double cellH,
    required double podRadius,
    required double phase,
    required bool isDark,
  }) {
    if (cursorCol < 0 ||
        cursorCol >= FerrisGameConstants.gridCols ||
        cursorRow < 0 ||
        cursorRow >= FerrisGameConstants.gridRows) {
      return;
    }
    final int cursorIdx = cursorRow * FerrisGameConstants.gridCols + cursorCol;
    if (cursorIdx < 0 || cursorIdx >= gridTiles.length) return;
    final ReefTile hoveredTile = gridTiles[cursorIdx];
    final ReefNodeKind? activeKind = hoveredTile.kind != ReefNodeKind.empty
        ? hoveredTile.kind
        : previewNodeKind;
    if (activeKind == null || activeKind == ReefNodeKind.empty) return;

    final double pulse = 0.5 + 0.5 * math.sin(phase * 1.6);

    // 1. 3×3 Anemone range highlight
    if (activeKind == ReefNodeKind.turret) {
      for (int dr = -1; dr <= 1; dr++) {
        for (int dc = -1; dc <= 1; dc++) {
          final int nc = cursorCol + dc;
          final int nr = cursorRow + dr;
          if (nc < 0 ||
              nc >= FerrisGameConstants.gridCols ||
              nr < 0 ||
              nr >= FerrisGameConstants.gridRows) {
            continue;
          }
          final Rect cellRect = Rect.fromLTWH(
            nc * cellW + 3.0,
            nr * cellH + 3.0,
            cellW - 6.0,
            cellH - 6.0,
          );
          final RRect rr =
              RRect.fromRectAndRadius(cellRect, const Radius.circular(8.0));
          canvas.drawRRect(
            rr,
            _fill(
              warningRoseColor.withValues(
                alpha: (isDark ? 0.12 : 0.14) + 0.04 * pulse,
              ),
            ),
          );
          canvas.drawRRect(
            rr,
            _stroke(
              warningRoseColor.withValues(alpha: 0.40 + 0.20 * pulse),
              1.2,
            ),
          );
        }
      }
    }

    // 2. 4-neighbor Geyser surge radius highlight
    if (activeKind == ReefNodeKind.capacitor) {
      for (final GridDirection d in GridDirection.values) {
        final int nc = cursorCol + d.dx;
        final int nr = cursorRow + d.dy;
        if (nc < 0 ||
            nc >= FerrisGameConstants.gridCols ||
            nr < 0 ||
            nr >= FerrisGameConstants.gridRows) {
          continue;
        }
        final Rect cellRect = Rect.fromLTWH(
          nc * cellW + 4.0,
          nr * cellH + 4.0,
          cellW - 8.0,
          cellH - 8.0,
        );
        final RRect rr =
            RRect.fromRectAndRadius(cellRect, const Radius.circular(8.0));
        canvas.drawRRect(
          rr,
          _fill(
            tealLineColor.withValues(
              alpha: (isDark ? 0.14 : 0.16) + 0.05 * pulse,
            ),
          ),
        );
        canvas.drawRRect(
          rr,
          _stroke(tealLineColor.withValues(alpha: 0.55 + 0.25 * pulse), 1.4),
        );
      }
    }

    // 3. Ghost placement preview + synergy links on empty tile
    if (hoveredTile.kind == ReefNodeKind.empty &&
        previewNodeKind != null &&
        previewNodeKind.isBuildablePaletteItem) {
      final Offset center = nodeCenter(cursorCol, cursorRow, cellW, cellH);
      final GridDirection dir = previewDirection ?? GridDirection.east;
      canvas.drawCircle(
        center,
        podRadius * 0.78,
        _fill(previewNodeKind.accentColor.withValues(alpha: 0.18)),
      );
      canvas.drawCircle(
        center,
        podRadius * 0.78,
        _stroke(
          previewNodeKind.accentColor.withValues(alpha: 0.78),
          2.0,
        ),
      );
      // Glowing directional output port arrow
      final Offset tip = Offset(
        center.dx + dir.dx * (podRadius * 1.32),
        center.dy + dir.dy * (podRadius * 1.32),
      );
      canvas.drawLine(
        center,
        tip,
        _stroke(goldHighlightColor.withValues(alpha: 0.85), 2.4),
      );
      final double a = dir.angleRadians;
      final Path head = _sharedPath
        ..reset()
        ..moveTo(
          tip.dx - math.cos(a - 0.55) * 6.5,
          tip.dy - math.sin(a - 0.55) * 6.5,
        )
        ..lineTo(tip.dx, tip.dy)
        ..lineTo(
          tip.dx - math.cos(a + 0.55) * 6.5,
          tip.dy - math.sin(a + 0.55) * 6.5,
        );
      canvas.drawPath(head, _stroke(goldHighlightColor, 2.2));

      // Highlight outgoing & incoming synergies + twin clusters
      for (final GridDirection d in GridDirection.values) {
        final int nc = cursorCol + d.dx;
        final int nr = cursorRow + d.dy;
        if (nc < 0 ||
            nc >= FerrisGameConstants.gridCols ||
            nr < 0 ||
            nr >= FerrisGameConstants.gridRows) {
          continue;
        }
        final ReefTile neighbor =
            gridTiles[nr * FerrisGameConstants.gridCols + nc];
        if (neighbor.kind == ReefNodeKind.empty) continue;
        final bool outSynergy = d == dir &&
            FerrisReefSimulator.resolveLinkSynergy(
                  previewNodeKind,
                  neighbor.kind,
                ) !=
                null;
        final bool inSynergy =
            (neighbor.col + neighbor.direction.dx == cursorCol &&
                    neighbor.row + neighbor.direction.dy == cursorRow) &&
                FerrisReefSimulator.resolveLinkSynergy(
                      neighbor.kind,
                      previewNodeKind,
                    ) !=
                    null;
        final bool twinCluster = (previewNodeKind == ReefNodeKind.quantizer ||
                previewNodeKind == ReefNodeKind.prism) &&
            neighbor.kind == previewNodeKind;
        if (outSynergy || inSynergy || twinCluster) {
          final Offset nCenter = nodeCenter(nc, nr, cellW, cellH);
          canvas.drawLine(
            center,
            nCenter,
            _stroke(
              goldHighlightColor.withValues(alpha: 0.55 + 0.30 * pulse),
              2.6,
            ),
          );
        }
      }
    }
  }

  /// Paints a pulsing golden drag arrow hint across the starter gap so new
  /// players understand drag-to-connect in under 5 seconds.
  static void paintOnboardingDragArrow({
    required Canvas canvas,
    required ({int fromCol, int fromRow, int toCol, int toRow}) arrow,
    required double cellW,
    required double cellH,
    required double podRadius,
    required double phase,
  }) {
    final Offset start = nodeCenter(arrow.fromCol, arrow.fromRow, cellW, cellH);
    final Offset end = nodeCenter(arrow.toCol, arrow.toRow, cellW, cellH);
    final Offset delta = end - start;
    if (delta.distance < 4.0) return;
    final double angle = math.atan2(delta.dy, delta.dx);
    final double pulse = 0.5 + 0.5 * math.sin(phase * 1.8);
    final Offset lineStart = Offset(
      start.dx + math.cos(angle) * (podRadius * 0.95),
      start.dy + math.sin(angle) * (podRadius * 0.95),
    );
    final Offset lineEnd = Offset(
      end.dx - math.cos(angle) * (podRadius * 0.95),
      end.dy - math.sin(angle) * (podRadius * 0.95),
    );

    canvas.drawLine(
      lineStart,
      lineEnd,
      _stroke(
        goldHighlightColor.withValues(alpha: 0.35 + 0.35 * pulse),
        4.0,
      ),
    );
    // Arrowhead
    final Path head = _sharedPath
      ..reset()
      ..moveTo(
        lineEnd.dx - math.cos(angle - 0.55) * 9.0,
        lineEnd.dy - math.sin(angle - 0.55) * 9.0,
      )
      ..lineTo(lineEnd.dx, lineEnd.dy)
      ..lineTo(
        lineEnd.dx - math.cos(angle + 0.55) * 9.0,
        lineEnd.dy - math.sin(angle + 0.55) * 9.0,
      );
    canvas.drawPath(
      head,
      _stroke(goldHighlightColor.withValues(alpha: 0.70 + 0.30 * pulse), 2.8),
    );
    // Animated gliding pearl bead showing the drag motion
    final double t = (phase / (2 * math.pi)) % 1.0;
    final Offset beadPos = Offset.lerp(lineStart, lineEnd, t)!;
    canvas.drawCircle(
      beadPos,
      5.2,
      _fill(goldHighlightColor.withValues(alpha: 0.92)),
    );
    canvas.drawCircle(
      beadPos,
      5.2,
      _stroke(stationDarkCasing.withValues(alpha: 0.75), 1.4),
    );
  }

  /// Paints subtle circular aura glows around Geyser (`capacitor`) and
  /// Anemone (`turret`) stations.
  static void paintReefAuraZones({
    required Canvas canvas,
    required List<ReefTile> gridTiles,
    required double cellW,
    required double cellH,
    required double podRadius,
    required bool isDark,
  }) {
    for (final tile in gridTiles) {
      final Offset center = nodeCenter(tile.col, tile.row, cellW, cellH);

      if (tile.kind == ReefNodeKind.capacitor) {
        final double glowR = podRadius * 1.95;
        canvas.drawCircle(
          center,
          glowR,
          _shader(
            RadialGradient(
              colors: <Color>[
                tealLineColor.withValues(alpha: isDark ? 0.16 : 0.20),
                tealLineColor.withValues(alpha: isDark ? 0.05 : 0.07),
                Colors.transparent,
              ],
              stops: const <double>[0.0, 0.55, 1.0],
            ).createShader(Rect.fromCircle(center: center, radius: glowR)),
          ),
        );
      }

      if (tile.kind == ReefNodeKind.turret) {
        final double glowR = podRadius * 1.65;
        canvas.drawCircle(
          center,
          glowR,
          _shader(
            RadialGradient(
              colors: <Color>[
                warningRoseColor.withValues(alpha: isDark ? 0.14 : 0.18),
                Colors.transparent,
              ],
            ).createShader(Rect.fromCircle(center: center, radius: glowR)),
          ),
        );
      }
    }
  }

  /// Paints a T-bar buffer stop when a station points into an empty tile,
  /// plus a gentle pulsing coral/amber warning ring for interior dead-ends.
  static void paintMiniMetroBufferStop({
    required Canvas canvas,
    required Offset center,
    required GridDirection dir,
    required double podRadius,
    required bool isInteriorDeadEnd,
    required double phase,
  }) {
    final Offset stubEnd = Offset(
      center.dx + dir.dx * (podRadius * 1.28),
      center.dy + dir.dy * (podRadius * 1.28),
    );
    final double pulse = 0.5 + 0.5 * math.sin(phase);

    if (isInteriorDeadEnd) {
      final Color warningColor =
          Color.lerp(warningRoseColor, amberLineColor, pulse)!;
      final double ringRadius = podRadius * (0.34 + 0.12 * pulse);
      canvas.drawCircle(
        stubEnd,
        ringRadius,
        _fill(warningColor.withValues(alpha: 0.16 + 0.10 * pulse)),
      );
      canvas.drawCircle(
        stubEnd,
        ringRadius,
        _stroke(warningColor.withValues(alpha: 0.72 + 0.22 * pulse), 1.6),
      );
    }

    canvas.drawLine(
      center,
      stubEnd,
      _stroke(warningRoseColor.withValues(alpha: 0.70), 4.0),
    );

    final Offset perp = Offset(-dir.dy * 5.5, dir.dx * 5.5);
    canvas.drawLine(
      stubEnd - perp,
      stubEnd + perp,
      _stroke(isInteriorDeadEnd ? amberLineColor : warningRoseColor, 3.0),
    );
  }

  /// Paints a smooth, continuous center-to-center ocean current line
  /// with a directional flow chevron (`›`) at the segment midpoint.
  static void paintMiniMetroTransitLine({
    required Canvas canvas,
    required Offset start,
    required Offset end,
    required Color color,
    required bool isExpressSynergy,
    required bool isDark,
  }) {
    final Offset delta = end - start;
    if (delta.distance < 2.0) return;
    final double angle = math.atan2(delta.dy, delta.dx);

    canvas.drawLine(
      start,
      end,
      _stroke(
        (isDark ? stationDarkCasing : lightLineCasing).withValues(alpha: 0.85),
        isExpressSynergy ? 8.6 : 6.4,
      ),
    );

    if (isExpressSynergy) {
      final Offset perp = Offset(-math.sin(angle) * 2.0, math.cos(angle) * 2.0);
      final Paint expressPaint = _stroke(color, 3.0);
      canvas.drawLine(start + perp, end + perp, expressPaint);
      canvas.drawLine(start - perp, end - perp, expressPaint);
      canvas.drawLine(
        start,
        end,
        _stroke(stationCreamFill.withValues(alpha: isDark ? 0.55 : 0.75), 1.0),
      );
    } else {
      canvas.drawLine(start, end, _stroke(color, 4.2));
    }

    // Directional chevron at segment midpoint so flow direction is unmistakable
    final Offset mid = Offset.lerp(start, end, 0.52)!;
    final Offset fwd = Offset(math.cos(angle) * 3.8, math.sin(angle) * 3.8);
    final Offset back = Offset(-math.cos(angle) * 2.6, -math.sin(angle) * 2.6);
    final Offset wing = Offset(-math.sin(angle) * 3.6, math.cos(angle) * 3.6);
    final Path chevron = _sharedPath
      ..reset()
      ..moveTo(mid.dx + back.dx + wing.dx, mid.dy + back.dy + wing.dy)
      ..lineTo(mid.dx + fwd.dx, mid.dy + fwd.dy)
      ..lineTo(mid.dx + back.dx - wing.dx, mid.dy + back.dy - wing.dy);
    canvas.drawPath(
      chevron,
      _stroke(stationDarkCasing.withValues(alpha: 0.75), 3.0),
    );
    canvas.drawPath(
      chevron,
      _stroke(stationCreamFill.withValues(alpha: 0.92), 1.6),
    );
  }

  /// Paints a sleek pearl capsule with distinct cargo value tiers:
  /// - Tier 1 (Regular Pearls): 1 cream dot
  /// - Tier 2 (Refined Coral Pearls): 2 golden dots
  /// - Tier 3 (Crystallized Prism / Tide Gate Pearls): 3 glowing violet/cyan stars
  static void paintMiniMetroCapsuleTrain({
    required Canvas canvas,
    required Offset center,
    required double angle,
    required PacketEntity packet,
    required double podRadius,
    required Color lineColor,
  }) {
    final int cargoTier = packet.valueMultiplier >= tier3MultiplierThreshold
        ? 3
        : (packet.valueMultiplier >= tier2MultiplierThreshold ? 2 : 1);
    final double capsuleLength =
        (podRadius * (0.58 + cargoTier * 0.15)).clamp(12.0, 23.0);
    final double capsuleWidth = (podRadius * 0.43).clamp(7.8, 12.0);

    canvas.save();
    canvas.translate(center.dx, center.dy);
    canvas.rotate(angle);

    final RRect carBody = RRect.fromRectAndRadius(
      Rect.fromCenter(
        center: Offset.zero,
        width: capsuleLength,
        height: capsuleWidth,
      ),
      Radius.circular(capsuleWidth * 0.5),
    );

    if (cargoTier == 3) {
      canvas.drawRRect(
        carBody.inflate(2.6),
        _fill(tealLineColor.withValues(alpha: 0.32)),
      );
    }

    canvas.drawRRect(
      carBody.inflate(1.2),
      _fill(stationDarkCasing.withValues(alpha: 0.85)),
    );

    final Color carColor = cargoTier == 3
        ? violetLineColor
        : (cargoTier == 2 ? amberLineColor : lineColor);
    canvas.drawRRect(carBody, _fill(carColor));

    if (cargoTier >= 2) {
      final Color rimColor =
          (cargoTier == 3 ? tealLineColor : goldHighlightColor)
              .withValues(alpha: 0.85);
      canvas.drawRRect(carBody, _stroke(rimColor, 1.1));
    }

    final double spacing = capsuleLength / (cargoTier + 1);
    for (int i = 0; i < cargoTier; i++) {
      final Offset symbolCenter =
          Offset(-capsuleLength * 0.5 + spacing * (i + 1), 0.0);
      if (cargoTier == 3) {
        final Color starGlow = i.isEven ? tealLineColor : stationCreamFill;
        ReefStationPainter.paintMiniStar(
          canvas,
          symbolCenter,
          capsuleWidth * 0.34,
          starGlow,
        );
      } else if (cargoTier == 2) {
        canvas.drawCircle(
          symbolCenter,
          capsuleWidth * 0.28,
          _fill(stationDarkCasing.withValues(alpha: 0.65)),
        );
        canvas.drawCircle(
          symbolCenter,
          capsuleWidth * 0.22,
          _fill(goldHighlightColor),
        );
      } else {
        canvas.drawCircle(
          symbolCenter,
          capsuleWidth * 0.25,
          _fill(stationCreamFill),
        );
      }
    }

    canvas.restore();
  }
}
