import 'dart:math' as math;
import 'package:flutter/material.dart';

import '../../../core/constants/reef_foundry_constants.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../providers/ferris_reef_simulator.dart';
import '../providers/reef_tide_run.dart';
import 'reef_foundry_station_painters.dart';
import 'reef_foundry_transit_painter.dart';

export '../../../core/constants/reef_foundry_constants.dart';
export 'reef_foundry_station_painters.dart';
export 'reef_foundry_transit_painter.dart';

/// Tactile Ocean Reef Foundry lagoon map, current streams, terrain obstacles,
/// overflow countdown rings, placement previews, and moving pearl painter.
class ReefFoundryBoardPainter extends CustomPainter {
  final List<ReefTile> gridTiles;
  final List<PacketEntity> packets;
  final int simulationTick;
  final double phase;
  final bool overclockActive;
  final bool isDark;
  final Color boardBgColor;
  final Color emptyTileColor;
  final int cursorCol;
  final int cursorRow;
  final List<ReefBoardBurst> bursts;
  final Map<String, StationQueueState>? tideStationQueues;
  final TideMapLayout? tideMapLayout;
  final Set<String> clearedRocks;
  final Set<int> disconnectedTileIndices;
  final ReefNodeKind? previewNodeKind;
  final GridDirection? previewDirection;
  final bool highlightDredgeTargets;
  final ({int fromCol, int fromRow, int toCol, int toRow})? onboardingArrow;

  static const Color _coralLineColor = ReefFoundryConstants.coralLineColor;
  static const Color _amberLineColor = ReefFoundryConstants.amberLineColor;
  static const Color _goldHighlightColor =
      ReefFoundryConstants.goldHighlightColor;
  static const Color _violetLineColor = ReefFoundryConstants.violetLineColor;

  static const double _podRadiusFactor = ReefFoundryConstants.podRadiusFactor;
  static const double _minPodRadius = ReefFoundryConstants.minPodRadius;
  static const double _maxPodRadius = ReefFoundryConstants.maxPodRadius;
  static const double _smoothSubTickSpan =
      ReefFoundryConstants.smoothSubTickSpan;
  static const double _minPacketLerp = ReefFoundryConstants.minPacketLerp;
  static const double _maxPacketLerp = ReefFoundryConstants.maxPacketLerp;

  const ReefFoundryBoardPainter({
    required this.gridTiles,
    required this.packets,
    required this.simulationTick,
    this.phase = 0.0,
    required this.overclockActive,
    this.isDark = true,
    this.boardBgColor = const Color(0xFF110807),
    this.emptyTileColor = const Color(0xFF331D17),
    this.cursorCol = -1,
    this.cursorRow = -1,
    this.bursts = const <ReefBoardBurst>[],
    this.tideStationQueues,
    this.tideMapLayout,
    this.clearedRocks = const <String>{},
    this.disconnectedTileIndices = const <int>{},
    this.previewNodeKind,
    this.previewDirection,
    this.highlightDredgeTargets = false,
    this.onboardingArrow,
  });

  static final Paint _sharedStrokePaint = Paint()
    ..style = PaintingStyle.stroke
    ..strokeJoin = StrokeJoin.round;

  static final Paint _sharedFillPaint = Paint()..style = PaintingStyle.fill;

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

  static Offset nodeCenter(int col, int row, double cellW, double cellH) =>
      ReefFoundryTransitPainter.nodeCenter(col, row, cellW, cellH);

  void _paintTransitLines(
    Canvas canvas,
    double cellW,
    double cellH,
    double podRadius,
  ) {
    for (final tile in gridTiles) {
      if (tile.kind == ReefNodeKind.empty ||
          tile.kind == ReefNodeKind.coreNest) {
        continue;
      }
      final Offset from = nodeCenter(tile.col, tile.row, cellW, cellH);
      final int nextCol = (tile.col + tile.direction.dx)
          .clamp(0, FerrisGameConstants.gridCols - 1);
      final int nextRow = (tile.row + tile.direction.dy)
          .clamp(0, FerrisGameConstants.gridRows - 1);
      final bool hitsWall = nextCol == tile.col && nextRow == tile.row;
      if (hitsWall) {
        ReefFoundryTransitPainter.paintMiniMetroBufferStop(
          canvas: canvas,
          center: from,
          dir: tile.direction,
          podRadius: podRadius,
          isInteriorDeadEnd: false,
          phase: phase,
        );
      } else {
        final ReefTile destTile =
            gridTiles[nextRow * FerrisGameConstants.gridCols + nextCol];
        if (destTile.kind == ReefNodeKind.empty) {
          ReefFoundryTransitPainter.paintMiniMetroBufferStop(
            canvas: canvas,
            center: from,
            dir: tile.direction,
            podRadius: podRadius,
            isInteriorDeadEnd: true,
            phase: phase,
          );
        } else {
          final Offset to = nodeCenter(nextCol, nextRow, cellW, cellH);
          final ReefLinkSynergy? synergy =
              FerrisReefSimulator.resolveLinkSynergy(tile.kind, destTile.kind);
          final Color lineColor =
              ReefFoundryTransitPainter.resolveMetroLineColor(tile, destTile);
          ReefFoundryTransitPainter.paintMiniMetroTransitLine(
            canvas: canvas,
            start: from,
            end: to,
            color: lineColor,
            isExpressSynergy:
                synergy != null || tile.kind == ReefNodeKind.conveyor,
            isDark: isDark,
          );
        }
      }

      if (tile.kind == ReefNodeKind.moeRouter ||
          tile.kind == ReefNodeKind.splitter) {
        final GridDirection? branchDir =
            FerrisReefSimulator.resolveSecondaryBranchDirection(
          gridTiles,
          tile.col,
          tile.row,
          tile.direction,
        );
        if (branchDir != null) {
          final int bCol = (tile.col + branchDir.dx)
              .clamp(0, FerrisGameConstants.gridCols - 1);
          final int bRow = (tile.row + branchDir.dy)
              .clamp(0, FerrisGameConstants.gridRows - 1);
          if (bCol != tile.col || bRow != tile.row) {
            final Offset bTo = nodeCenter(bCol, bRow, cellW, cellH);
            ReefFoundryTransitPainter.paintMiniMetroTransitLine(
              canvas: canvas,
              start: from,
              end: bTo,
              color: tile.kind == ReefNodeKind.moeRouter
                  ? _violetLineColor
                  : _amberLineColor,
              isExpressSynergy: true,
              isDark: isDark,
            );
          }
        }
      }
    }
  }

  void _paintCapsuleTrains(
    Canvas canvas,
    double cellW,
    double cellH,
    double podRadius,
  ) {
    final double smoothSubTick =
        ((phase / (2 * math.pi)) * _smoothSubTickSpan) % _smoothSubTickSpan;
    for (final packet in packets) {
      final ReefTile hostTile =
          gridTiles[packet.row * FerrisGameConstants.gridCols + packet.col];
      final Offset from = nodeCenter(packet.col, packet.row, cellW, cellH);
      GridDirection moveDir = packet.directionOverride ?? hostTile.direction;
      if (packet.directionOverride == null &&
          hostTile.kind == ReefNodeKind.splitter) {
        final GridDirection? branchDir =
            FerrisReefSimulator.resolveSecondaryBranchDirection(
          gridTiles,
          packet.col,
          packet.row,
          hostTile.direction,
        );
        if (branchDir != null && packet.id.isEven) {
          moveDir = branchDir;
        }
      }
      final int nextCol =
          (packet.col + moveDir.dx).clamp(0, FerrisGameConstants.gridCols - 1);
      final int nextRow =
          (packet.row + moveDir.dy).clamp(0, FerrisGameConstants.gridRows - 1);
      final ReefTile destTile =
          gridTiles[nextRow * FerrisGameConstants.gridCols + nextCol];
      if (destTile.kind == ReefNodeKind.empty ||
          (nextCol == packet.col && nextRow == packet.row)) {
        final Offset stopPos = Offset(
          from.dx + moveDir.dx * (podRadius * 1.05),
          from.dy + moveDir.dy * (podRadius * 1.05),
        );
        if (packet.isBug) {
          ReefStationPainter.paintSpikySeaUrchin(
            canvas,
            stopPos,
            podRadius * 0.36,
            phase: phase,
          );
        } else {
          ReefFoundryTransitPainter.paintMiniMetroCapsuleTrain(
            canvas: canvas,
            center: stopPos,
            angle: moveDir.angleRadians,
            packet: packet,
            podRadius: podRadius,
            lineColor: _coralLineColor,
          );
        }
        continue;
      }
      final Offset to = nodeCenter(nextCol, nextRow, cellW, cellH);
      final double t = (packet.progress + smoothSubTick)
          .clamp(_minPacketLerp, _maxPacketLerp);
      final Offset pos = Offset.lerp(from, to, t)!;
      final double trackAngle = math.atan2(to.dy - from.dy, to.dx - from.dx);
      if (packet.isBug) {
        ReefStationPainter.paintSpikySeaUrchin(
          canvas,
          pos,
          podRadius * 0.36,
          phase: phase,
        );
      } else {
        ReefFoundryTransitPainter.paintMiniMetroCapsuleTrain(
          canvas: canvas,
          center: pos,
          angle: trackAngle,
          packet: packet,
          podRadius: podRadius,
          lineColor: ReefFoundryTransitPainter.resolveMetroLineColor(
              hostTile, destTile),
        );
      }
    }
  }

  void _paintStationsAndBursts(
    Canvas canvas,
    double cellW,
    double cellH,
    double podRadius,
  ) {
    for (final tile in gridTiles) {
      final Offset center = nodeCenter(tile.col, tile.row, cellW, cellH);
      final int nextCol = (tile.col + tile.direction.dx)
          .clamp(0, FerrisGameConstants.gridCols - 1);
      final int nextRow = (tile.row + tile.direction.dy)
          .clamp(0, FerrisGameConstants.gridRows - 1);
      final Offset nextCenter = nodeCenter(nextCol, nextRow, cellW, cellH);
      final double flowAngle = (nextCenter - center).distance > 1.0
          ? math.atan2(nextCenter.dy - center.dy, nextCenter.dx - center.dx)
          : tile.direction.angleRadians;
      int localTraffic = 0;
      for (int i = 0; i < packets.length; i++) {
        final PacketEntity p = packets[i];
        if (p.col == tile.col && p.row == tile.row && !p.isBug) {
          localTraffic++;
        }
      }
      final bool isDeadEndStation = tile.kind.isBuildablePaletteItem &&
          (nextCol != tile.col || nextRow != tile.row) &&
          gridTiles[nextRow * FerrisGameConstants.gridCols + nextCol].kind ==
              ReefNodeKind.empty;
      final int tileIdx = tile.row * FerrisGameConstants.gridCols + tile.col;
      final StationQueueState? tideQueue =
          tideStationQueues?[TideRunState.queueKey(tile.col, tile.row)];

      ReefStationPainter.paintMiniMetroStation(
        canvas: canvas,
        center: center,
        r: podRadius,
        tile: tile,
        flowAngle: flowAngle,
        phase: phase,
        localTraffic: localTraffic,
        isDeadEndStation: isDeadEndStation,
        isDisconnectedOrLooping: disconnectedTileIndices.contains(tileIdx),
        isFocused: tile.col == cursorCol && tile.row == cursorRow,
        packets: packets,
        tideQueue: tideQueue,
        isDark: isDark,
        emptyTileColor: emptyTileColor,
      );
    }

    if (onboardingArrow != null) {
      ReefFoundryTransitPainter.paintOnboardingDragArrow(
        canvas: canvas,
        arrow: onboardingArrow!,
        cellW: cellW,
        cellH: cellH,
        podRadius: podRadius,
        phase: phase,
      );
    }

    for (final burst in bursts) {
      final double p = burst.progress.clamp(0.0, 1.0);
      final double alpha = (1.0 - p).clamp(0.0, 1.0);
      final Offset center = nodeCenter(burst.col, burst.row, cellW, cellH);
      final double radius = podRadius * (0.65 + p * 1.15);
      canvas.drawCircle(
        center,
        radius,
        _stroke(burst.color.withValues(alpha: alpha * 0.85), 2.8 - p * 1.4),
      );
      for (int i = 0; i < 6; i++) {
        final double a = (i * math.pi / 3) + p * 0.9;
        final Offset sparkPos = Offset(
          center.dx + math.cos(a) * (radius * 1.05),
          center.dy + math.sin(a) * (radius * 1.05),
        );
        canvas.drawCircle(
          sparkPos,
          (2.8 * alpha).clamp(0.8, 3.0),
          _fill(_goldHighlightColor.withValues(alpha: alpha * 0.9)),
        );
      }
    }
  }

  @override
  void paint(Canvas canvas, Size size) {
    final Rect fullRect = Offset.zero & size;
    canvas.save();
    canvas.clipRect(fullRect);

    final double cellW = size.width / FerrisGameConstants.gridCols;
    final double cellH = size.height / FerrisGameConstants.gridRows;
    final double podRadius = (math.min(cellW, cellH) * _podRadiusFactor)
        .clamp(_minPodRadius, _maxPodRadius);

    canvas.drawRect(fullRect, _fill(boardBgColor));

    ReefFoundryTransitPainter.paintSubtleMetroGridAndWaterContour(
      canvas: canvas,
      size: size,
      cellW: cellW,
      cellH: cellH,
      emptyTileColor: emptyTileColor,
      isDark: isDark,
      phase: phase,
    );

    ReefFoundryTransitPainter.paintTerrainOverlays(
      canvas: canvas,
      mapLayout: tideMapLayout,
      clearedRocks: clearedRocks,
      cellW: cellW,
      cellH: cellH,
      podRadius: podRadius,
      phase: phase,
      isDark: isDark,
      highlightDredgeTargets: highlightDredgeTargets,
    );

    ReefFoundryTransitPainter.paintReefAuraZones(
      canvas: canvas,
      gridTiles: gridTiles,
      cellW: cellW,
      cellH: cellH,
      podRadius: podRadius,
      isDark: isDark,
    );

    ReefFoundryTransitPainter.paintPlacementPreviewAndSynergies(
      canvas: canvas,
      gridTiles: gridTiles,
      cursorCol: cursorCol,
      cursorRow: cursorRow,
      previewNodeKind: previewNodeKind,
      previewDirection: previewDirection,
      cellW: cellW,
      cellH: cellH,
      podRadius: podRadius,
      phase: phase,
      isDark: isDark,
    );

    _paintTransitLines(canvas, cellW, cellH, podRadius);
    _paintCapsuleTrains(canvas, cellW, cellH, podRadius);
    _paintStationsAndBursts(canvas, cellW, cellH, podRadius);

    if (overclockActive) {
      _paintOverclockShimmerBorder(canvas, fullRect);
    }

    canvas.restore();
  }

  void _paintOverclockShimmerBorder(Canvas canvas, Rect fullRect) {
    final double pulse = 0.5 + 0.5 * math.sin(phase * 2.0);
    final RRect borderRRect = RRect.fromRectAndRadius(
      fullRect.deflate(2.0),
      const Radius.circular(16.0),
    );
    final Paint glowPaint = _stroke(
      ReefFoundryConstants.tealLineColor.withValues(alpha: 0.14 + 0.08 * pulse),
      5.2,
    );
    canvas.drawRRect(borderRRect, glowPaint);

    final Paint shimmerPaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.4
      ..shader = SweepGradient(
        startAngle: 0.0,
        endAngle: math.pi * 2,
        transform: GradientRotation(phase * 0.65),
        colors: <Color>[
          ReefFoundryConstants.tealLineColor
              .withValues(alpha: 0.36 + 0.20 * pulse),
          _goldHighlightColor.withValues(alpha: 0.56 + 0.24 * pulse),
          ReefFoundryConstants.tealLineColor
              .withValues(alpha: 0.26 + 0.14 * pulse),
          _goldHighlightColor.withValues(alpha: 0.50 + 0.20 * pulse),
          ReefFoundryConstants.tealLineColor
              .withValues(alpha: 0.36 + 0.20 * pulse),
        ],
      ).createShader(fullRect);
    canvas.drawRRect(borderRRect, shimmerPaint);
  }

  @override
  bool shouldRepaint(covariant ReefFoundryBoardPainter oldDelegate) =>
      oldDelegate.simulationTick != simulationTick ||
      oldDelegate.phase != phase ||
      oldDelegate.isDark != isDark ||
      oldDelegate.gridTiles != gridTiles ||
      oldDelegate.packets != packets ||
      oldDelegate.overclockActive != overclockActive ||
      oldDelegate.emptyTileColor != emptyTileColor ||
      oldDelegate.cursorCol != cursorCol ||
      oldDelegate.cursorRow != cursorRow ||
      oldDelegate.bursts.length != bursts.length ||
      oldDelegate.tideStationQueues != tideStationQueues ||
      oldDelegate.tideMapLayout != tideMapLayout ||
      oldDelegate.clearedRocks.length != clearedRocks.length ||
      oldDelegate.disconnectedTileIndices.length !=
          disconnectedTileIndices.length ||
      oldDelegate.previewNodeKind != previewNodeKind ||
      oldDelegate.previewDirection != previewDirection ||
      oldDelegate.highlightDredgeTargets != highlightDredgeTargets ||
      oldDelegate.onboardingArrow != onboardingArrow;
}
