import 'dart:math' as math;
import 'package:flutter/material.dart';

import '../../../core/widgets/animated_ferris_mascot.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../providers/reef_tide_run.dart';
import 'reef_foundry_board_painter.dart';

/// Monotonic timestamped particle burst event on the Reef Foundry lagoon board.
@immutable
class ReefBoardBurstEvent {
  /// Monotonic lifetime of a single board burst in milliseconds.
  static const int lifetimeMs = 840;

  final int col;
  final int row;
  final int createdAtElapsedMs;
  final Color color;

  const ReefBoardBurstEvent({
    required this.col,
    required this.row,
    required this.createdAtElapsedMs,
    required this.color,
  });

  /// Returns normalized animation progress in `[0.0, 1.0)` while active,
  /// or `null` once expired.
  double? progressAt(int currentElapsedMs) {
    final int ageMs = currentElapsedMs - createdAtElapsedMs;
    if (ageMs < 0 || ageMs >= lifetimeMs) return null;
    return (ageMs / lifetimeMs).clamp(0.0, 1.0);
  }
}

/// Tactile Ocean Reef Lagoon Canvas:
/// - Layered bathymetric tidal lagoon backdrop with animated current lines.
/// - Geometric reef stations with glowing output port arrows, level pips,
///   pearl queue pips, amber→crimson overflow rings, and terrain obstacles.
/// - Tap to place/inspect, drag to connect currents, long-press to upgrade.
/// - Animated Ferris companion resting in Ferris Cove.
class ReefFoundryLagoonCanvas extends StatefulWidget {
  final FerrisGameThemePalette palette;
  final FerrisGameState game;
  final Animation<double> animController;
  final int cursorCol;
  final int cursorRow;
  final int hoverCol;
  final int hoverRow;
  final List<ReefBoardBurstEvent> boardBursts;
  final int Function()? currentElapsedMs;
  final Map<String, StationQueueState>? tideStationQueues;
  final TideMapLayout? tideMapLayout;
  final Set<String> clearedRocks;
  final Set<int> disconnectedTileIndices;
  final ReefNodeKind? previewNodeKind;
  final GridDirection? previewDirection;
  final bool highlightDredgeTargets;
  final ({int fromCol, int fromRow, int toCol, int toRow})? onboardingArrow;
  final void Function(int col, int row)? onHover;
  final VoidCallback? onHoverExit;
  final void Function(int col, int row)? onTapTile;
  final void Function(int fromCol, int fromRow, int toCol, int toRow)?
      onDragConnect;
  final void Function(int col, int row)? onLongPressTile;

  const ReefFoundryLagoonCanvas({
    super.key,
    required this.palette,
    required this.game,
    required this.animController,
    this.cursorCol = -1,
    this.cursorRow = -1,
    this.hoverCol = -1,
    this.hoverRow = -1,
    this.boardBursts = const <ReefBoardBurstEvent>[],
    this.currentElapsedMs,
    this.tideStationQueues,
    this.tideMapLayout,
    this.clearedRocks = const <String>{},
    this.disconnectedTileIndices = const <int>{},
    this.previewNodeKind,
    this.previewDirection,
    this.highlightDredgeTargets = false,
    this.onboardingArrow,
    this.onHover,
    this.onHoverExit,
    this.onTapTile,
    this.onDragConnect,
    this.onLongPressTile,
  });

  /// Resolves the grid tile (col, row) coordinate from a local canvas offset.
  static ({int col, int row}) resolveCell(
    Offset pos,
    double cellW,
    double cellH,
  ) {
    if (cellW <= 0 ||
        cellH <= 0 ||
        !cellW.isFinite ||
        !cellH.isFinite ||
        !pos.dx.isFinite ||
        !pos.dy.isFinite) {
      return (col: 0, row: 0);
    }
    return (
      col: (pos.dx / cellW).floor().clamp(0, FerrisGameConstants.gridCols - 1),
      row: (pos.dy / cellH).floor().clamp(0, FerrisGameConstants.gridRows - 1),
    );
  }

  @override
  State<ReefFoundryLagoonCanvas> createState() =>
      _ReefFoundryLagoonCanvasState();
}

class _ReefFoundryLagoonCanvasState extends State<ReefFoundryLagoonCanvas> {
  int _lastDragCol = -1;
  int _lastDragRow = -1;

  void _handlePanUpdate(
    DragUpdateDetails details,
    double cellW,
    double cellH,
  ) {
    final cell = ReefFoundryLagoonCanvas.resolveCell(
      details.localPosition,
      cellW,
      cellH,
    );
    if (_lastDragCol >= 0 &&
        _lastDragRow >= 0 &&
        (cell.col != _lastDragCol || cell.row != _lastDragRow)) {
      widget.onDragConnect?.call(
        _lastDragCol,
        _lastDragRow,
        cell.col,
        cell.row,
      );
      _lastDragCol = cell.col;
      _lastDragRow = cell.row;
      widget.onHover?.call(cell.col, cell.row);
    }
  }

  int _resolveElapsedMs() {
    final int Function()? getter = widget.currentElapsedMs;
    if (getter != null) return getter();
    final Animation<double> anim = widget.animController;
    if (anim is AnimationController) {
      return anim.lastElapsedDuration?.inMilliseconds ?? 0;
    }
    return 0;
  }

  Widget _buildAnimatedBoardPaint(double boardW, double boardH) {
    return AnimatedBuilder(
      animation: widget.animController,
      builder: (context, _) {
        final int nowMs = _resolveElapsedMs();
        final List<ReefBoardBurst> activeBursts = <ReefBoardBurst>[];
        for (final ReefBoardBurstEvent b in widget.boardBursts) {
          final double? progress = b.progressAt(nowMs);
          if (progress != null) {
            activeBursts.add(
              ReefBoardBurst(
                col: b.col,
                row: b.row,
                progress: progress,
                color: b.color,
              ),
            );
          }
        }
        final double phase = widget.animController.value * 2 * math.pi;
        final bool hasDistinctHover = widget.hoverCol >= 0 &&
            widget.hoverRow >= 0 &&
            (widget.hoverCol != widget.cursorCol ||
                widget.hoverRow != widget.cursorRow);
        return CustomPaint(
          size: Size(boardW, boardH),
          painter: ReefFoundryBoardPainter(
            gridTiles: widget.game.gridTiles,
            packets: widget.game.packets,
            simulationTick: widget.game.simulationTick,
            phase: phase,
            overclockActive: widget.game.overclockTicksRemaining > 0,
            isDark: widget.palette.isDark,
            boardBgColor: widget.palette.boardBg,
            emptyTileColor: widget.palette.emptyTileBg,
            cursorCol: widget.cursorCol,
            cursorRow: widget.cursorRow,
            bursts: activeBursts,
            tideStationQueues: widget.tideStationQueues,
            tideMapLayout: widget.tideMapLayout,
            clearedRocks: widget.clearedRocks,
            disconnectedTileIndices: widget.disconnectedTileIndices,
            previewNodeKind: widget.previewNodeKind,
            previewDirection: widget.previewDirection,
            highlightDredgeTargets: widget.highlightDredgeTargets,
            onboardingArrow: widget.onboardingArrow,
          ),
          foregroundPainter: hasDistinctHover
              ? _ReefHoverOverlayPainter(
                  gridTiles: widget.game.gridTiles,
                  hoverCol: widget.hoverCol,
                  hoverRow: widget.hoverRow,
                  previewNodeKind: widget.previewNodeKind,
                  previewDirection: widget.previewDirection,
                  phase: phase,
                  isDark: widget.palette.isDark,
                )
              : null,
        );
      },
    );
  }

  Widget _buildMascotOverlay(
    Offset nestPos,
    double mascotSize,
    double boardW,
    double boardH,
  ) {
    const double edgeInset = 6.0;
    return Positioned(
      left: (nestPos.dx - mascotSize * 0.5).clamp(
        edgeInset,
        math.max(edgeInset, boardW - mascotSize - edgeInset),
      ),
      top: (nestPos.dy - mascotSize * 0.5).clamp(
        edgeInset,
        math.max(edgeInset, boardH - mascotSize - edgeInset),
      ),
      child: IgnorePointer(
        child: AnimatedFerrisMascot(
          size: mascotSize,
          showGlow: false,
          cosmeticsOverride: widget.game.equippedCosmetics,
          enableTapToPlay: false,
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, constraints) {
        final double boardW = constraints.maxWidth;
        final double boardH = constraints.maxHeight;
        final double cellW = boardW / FerrisGameConstants.gridCols;
        final double cellH = boardH / FerrisGameConstants.gridRows;
        final Offset nestPos = ReefFoundryBoardPainter.nodeCenter(
          FerrisGameConstants.coreNestCol,
          FerrisGameConstants.coreNestRow,
          cellW,
          cellH,
        );
        final double mascotSize =
            (math.min(cellW, cellH) * 0.78).clamp(36.0, 82.0);

        return MouseRegion(
          onHover: (event) {
            if (cellW <= 0 || cellH <= 0) return;
            final cell = ReefFoundryLagoonCanvas.resolveCell(
              event.localPosition,
              cellW,
              cellH,
            );
            widget.onHover?.call(cell.col, cell.row);
          },
          onExit: (_) => widget.onHoverExit?.call(),
          child: GestureDetector(
            key: FerrisGameConstants.foundryGridCanvasKey,
            behavior: HitTestBehavior.opaque,
            onTapUp: (details) {
              final cell = ReefFoundryLagoonCanvas.resolveCell(
                details.localPosition,
                cellW,
                cellH,
              );
              widget.onTapTile?.call(cell.col, cell.row);
            },
            onPanStart: (details) {
              final cell = ReefFoundryLagoonCanvas.resolveCell(
                details.localPosition,
                cellW,
                cellH,
              );
              _lastDragCol = cell.col;
              _lastDragRow = cell.row;
              widget.onHover?.call(cell.col, cell.row);
            },
            onPanUpdate: (details) => _handlePanUpdate(details, cellW, cellH),
            onPanEnd: (_) {
              _lastDragCol = -1;
              _lastDragRow = -1;
            },
            onPanCancel: () {
              _lastDragCol = -1;
              _lastDragRow = -1;
            },
            onLongPressStart: (details) {
              final cell = ReefFoundryLagoonCanvas.resolveCell(
                details.localPosition,
                cellW,
                cellH,
              );
              widget.onLongPressTile?.call(cell.col, cell.row);
            },
            child: ClipRRect(
              borderRadius: BorderRadius.circular(18.0),
              child: Stack(
                children: <Widget>[
                  _buildAnimatedBoardPaint(boardW, boardH),
                  _buildMascotOverlay(nestPos, mascotSize, boardW, boardH),
                  if (widget.onboardingArrow != null)
                    Positioned(
                      left: 12.0,
                      right: 12.0,
                      bottom: 8.0,
                      child: IgnorePointer(
                        child: Center(
                          child: Container(
                            key: const Key(
                              ReefFoundryConstants.onboardingHintKey,
                            ),
                            padding: const EdgeInsets.symmetric(
                              horizontal: 10.0,
                              vertical: 5.0,
                            ),
                            decoration: BoxDecoration(
                              color:
                                  widget.palette.cardBg.withValues(alpha: 0.88),
                              borderRadius: BorderRadius.circular(999.0),
                            ),
                            child: Text(
                              ReefFoundryConstants.onboardingHintText,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: TextStyle(
                                fontFamily: 'Roboto',
                                fontSize: 10.5,
                                fontWeight: FontWeight.w700,
                                color: widget.palette.isDark
                                    ? ReefFoundryConstants.goldHighlightColor
                                    : widget.palette.primaryText,
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                ],
              ),
            ),
          ),
        );
      },
    );
  }
}

/// Lightweight foreground painter for distinct mouse-hover highlight and empty-tile
/// placement preview without overwriting click/keyboard selection.
class _ReefHoverOverlayPainter extends CustomPainter {
  final List<ReefTile> gridTiles;
  final int hoverCol;
  final int hoverRow;
  final ReefNodeKind? previewNodeKind;
  final GridDirection? previewDirection;
  final double phase;
  final bool isDark;

  const _ReefHoverOverlayPainter({
    required this.gridTiles,
    required this.hoverCol,
    required this.hoverRow,
    required this.previewNodeKind,
    required this.previewDirection,
    required this.phase,
    required this.isDark,
  });

  static final Paint _hoverRingPaint = Paint()
    ..style = PaintingStyle.stroke
    ..strokeWidth = 1.6;

  @override
  void paint(Canvas canvas, Size size) {
    final double cellW = size.width / FerrisGameConstants.gridCols;
    final double cellH = size.height / FerrisGameConstants.gridRows;
    final double podRadius =
        (math.min(cellW, cellH) * ReefFoundryConstants.podRadiusFactor).clamp(
      ReefFoundryConstants.minPodRadius,
      ReefFoundryConstants.maxPodRadius,
    );
    ReefFoundryTransitPainter.paintPlacementPreviewAndSynergies(
      canvas: canvas,
      gridTiles: gridTiles,
      cursorCol: hoverCol,
      cursorRow: hoverRow,
      previewNodeKind: previewNodeKind,
      previewDirection: previewDirection,
      cellW: cellW,
      cellH: cellH,
      podRadius: podRadius,
      phase: phase,
      isDark: isDark,
    );
    final Offset center = ReefFoundryBoardPainter.nodeCenter(
      hoverCol,
      hoverRow,
      cellW,
      cellH,
    );
    _hoverRingPaint.color = ReefFoundryConstants.tealLineColor.withValues(
      alpha: isDark ? 0.52 : 0.44,
    );
    canvas.drawCircle(center, podRadius * 1.18, _hoverRingPaint);
  }

  @override
  bool shouldRepaint(covariant _ReefHoverOverlayPainter oldDelegate) =>
      oldDelegate.hoverCol != hoverCol ||
      oldDelegate.hoverRow != hoverRow ||
      oldDelegate.phase != phase ||
      oldDelegate.isDark != isDark ||
      oldDelegate.gridTiles != gridTiles ||
      oldDelegate.previewNodeKind != previewNodeKind ||
      oldDelegate.previewDirection != previewDirection;
}
