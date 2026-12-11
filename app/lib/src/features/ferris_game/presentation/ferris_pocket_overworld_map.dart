import 'dart:math' as math;

import 'package:flutter/material.dart';

import 'ferris_multiverse_svg_painter.dart';
import 'ferris_pocket_rpg_widgets.dart';
import 'ferris_pocket_tile_painter.dart';

part 'ferris_pocket_overworld_models.dart';
part 'ferris_pocket_overworld_player_effects.dart';
part 'ferris_pocket_overworld_tile_cell.dart';

/// Seamless 8-Bit Overworld Exploration Map (`MAP` sub-screen) with 5 distinct
/// pixel-art landmarks (`CENTER`, `DEX LAB`, `MART`, `TOP 4`, `GYM`), 3 distinct
/// encounter biomes, player facing direction, and responsive landmark interaction prompts.
class PocketWildExploreGrid extends StatefulWidget {
  final int wildPlayerX;
  final int wildPlayerY;
  final int facingX;
  final int facingY;
  final int chestX;
  final int chestY;
  final MultiverseFerrisId leadFerris;
  final int badgeCount;
  final String? objectiveBanner;
  final Set<String> defeatedRivalIds;
  final void Function(int dx, int dy) onDpadDirection;

  const PocketWildExploreGrid({
    super.key,
    required this.wildPlayerX,
    required this.wildPlayerY,
    this.facingX = 0,
    this.facingY = 1,
    this.chestX = 2,
    this.chestY = 1,
    required this.leadFerris,
    this.badgeCount = 0,
    this.objectiveBanner,
    this.defeatedRivalIds = const <String>{},
    required this.onDpadDirection,
  });

  @override
  State<PocketWildExploreGrid> createState() => _PocketWildExploreGridState();
}

class _PocketWildExploreGridState extends State<PocketWildExploreGrid> {
  late int _facingX;
  late int _facingY;

  @override
  void initState() {
    super.initState();
    _facingX = widget.facingX != 0 || widget.facingY != 0 ? widget.facingX : 0;
    _facingY = widget.facingX != 0 || widget.facingY != 0 ? widget.facingY : 1;
  }

  @override
  void didUpdateWidget(covariant PocketWildExploreGrid oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.facingX != oldWidget.facingX ||
        widget.facingY != oldWidget.facingY) {
      if (widget.facingX != 0 || widget.facingY != 0) {
        _facingX = widget.facingX;
        _facingY = widget.facingY;
      }
    } else if (widget.wildPlayerX != oldWidget.wildPlayerX ||
        widget.wildPlayerY != oldWidget.wildPlayerY) {
      final int dx = widget.wildPlayerX - oldWidget.wildPlayerX;
      final int dy = widget.wildPlayerY - oldWidget.wildPlayerY;
      if (dx != 0 || dy != 0) {
        _facingX = dx.clamp(-1, 1);
        _facingY = dy.clamp(-1, 1);
      }
    }
  }

  void _handleCellTap(int gx, int gy) {
    final int dx = (gx - widget.wildPlayerX).clamp(-1, 1);
    final int dy = (gy - widget.wildPlayerY).clamp(-1, 1);
    if (dx != 0 || dy != 0) {
      setState(() {
        _facingX = dx;
        _facingY = dy;
      });
    }
    widget.onDpadDirection(
      gx - widget.wildPlayerX,
      gy - widget.wildPlayerY,
    );
  }

  (OverworldLandmarkKind?, OverworldRouteRival?, bool) _resolveFacedTarget() {
    final int targetX = widget.wildPlayerX + _facingX;
    final int targetY = widget.wildPlayerY + _facingY;

    final OverworldLandmarkKind? faced =
        OverworldLandmarkKind.findAt(targetX, targetY);
    if (faced != null) {
      return (faced, null, false);
    }
    final OverworldRouteRival? facedRival =
        OverworldRouteRival.findAt(targetX, targetY);
    if (facedRival != null &&
        !widget.defeatedRivalIds.contains(facedRival.id)) {
      return (null, facedRival, false);
    }
    if (targetX == widget.chestX && targetY == widget.chestY) {
      return (null, null, true);
    }

    final OverworldLandmarkKind? onTile =
        OverworldLandmarkKind.findAt(widget.wildPlayerX, widget.wildPlayerY);
    if (onTile != null) {
      return (onTile, null, false);
    }
    final OverworldRouteRival? onRival =
        OverworldRouteRival.findAt(widget.wildPlayerX, widget.wildPlayerY);
    if (onRival != null && !widget.defeatedRivalIds.contains(onRival.id)) {
      return (null, onRival, false);
    }
    if (widget.wildPlayerX == widget.chestX &&
        widget.wildPlayerY == widget.chestY) {
      return (null, null, true);
    }

    return (null, null, false);
  }

  @override
  Widget build(BuildContext context) {
    final (
      OverworldLandmarkKind? facedLandmark,
      OverworldRouteRival? facedRival,
      bool isFacingChest,
    ) = _resolveFacedTarget();
    final PocketOverworldBiome currentBiome =
        PocketOverworldBiome.fromCoordinates(
      widget.wildPlayerX,
      widget.wildPlayerY,
    );

    return Container(
      color: _OverworldUiConstants.screenBg,
      padding: const EdgeInsets.symmetric(
        horizontal: _OverworldUiConstants.cardPaddingH,
        vertical: _OverworldUiConstants.cardPaddingV,
      ),
      child: Column(
        children: <Widget>[
          _PocketOverworldTooltipPromptBar(
            facedLandmark: facedLandmark,
            facedRival: facedRival,
            isFacingChest: isFacingChest,
            currentBiome: currentBiome,
            playerX: widget.wildPlayerX,
            playerY: widget.wildPlayerY,
            badgeCount: widget.badgeCount,
            objectiveBanner: widget.objectiveBanner,
          ),
          const SizedBox(height: 3.5),
          Expanded(
            child: LayoutBuilder(
              builder: (BuildContext context, BoxConstraints gridArea) {
                final bool useCompactLocks =
                    gridArea.maxHeight > gridArea.maxWidth;
                return Center(
                  child: AspectRatio(
                    aspectRatio: _OverworldUiConstants.gridWidth /
                        _OverworldUiConstants.gridHeight,
                    child: PocketRpgCard(
                      padding: const EdgeInsets.all(
                        _OverworldUiConstants.gridInnerPadding,
                      ),
                      backgroundColor: _OverworldUiConstants.ink,
                      borderWidth: _OverworldUiConstants.borderWidthThick,
                      shadowOffset: _OverworldUiConstants.shadowOffsetStandard,
                      child: Column(
                        children: <Widget>[
                          for (int gy = 0;
                              gy < _OverworldUiConstants.gridHeight;
                              gy++)
                            Expanded(
                              child: Row(
                                crossAxisAlignment: CrossAxisAlignment.stretch,
                                children: <Widget>[
                                  for (int gx = 0;
                                      gx < _OverworldUiConstants.gridWidth;
                                      gx++)
                                    Expanded(
                                      child: _PocketOverworldTileCell(
                                        gx: gx,
                                        gy: gy,
                                        isPlayer: gx == widget.wildPlayerX &&
                                            gy == widget.wildPlayerY,
                                        isFacedTile: (gx ==
                                                    widget.wildPlayerX +
                                                        _facingX &&
                                                gy ==
                                                    widget.wildPlayerY +
                                                        _facingY) ||
                                            (facedLandmark?.gx == gx &&
                                                facedLandmark?.gy == gy),
                                        facingX: _facingX,
                                        facingY: _facingY,
                                        hasTreasureChest: gx == widget.chestX &&
                                            gy == widget.chestY,
                                        routeRival:
                                            OverworldRouteRival.findAt(gx, gy),
                                        isRivalDefeated: OverworldRouteRival
                                                    .findAt(gx, gy) !=
                                                null &&
                                            widget.defeatedRivalIds.contains(
                                              OverworldRouteRival.findAt(
                                                gx,
                                                gy,
                                              )!
                                                  .id,
                                            ),
                                        leadFerris: widget.leadFerris,
                                        biome: PocketOverworldBiome
                                            .fromCoordinates(gx, gy),
                                        badgeCount: widget.badgeCount,
                                        isBiomeLocked: !PocketOverworldLayout
                                            .isTileUnlocked(
                                          gx,
                                          gy,
                                          widget.badgeCount,
                                        ),
                                        useCompactLockBadges: useCompactLocks,
                                        onTap: () => _handleCellTap(gx, gy),
                                      ),
                                    ),
                                ],
                              ),
                            ),
                        ],
                      ),
                    ),
                  ),
                );
              },
            ),
          ),
        ],
      ),
    );
  }
}
