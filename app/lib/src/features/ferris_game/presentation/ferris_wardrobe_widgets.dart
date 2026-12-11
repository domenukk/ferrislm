import 'package:flutter/material.dart';

import '../../../core/constants/ferris_wardrobe_constants.dart';
import '../../../core/widgets/animated_ferris_mascot.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import 'ferris_svg_icons.dart';

export '../../../core/constants/ferris_wardrobe_constants.dart';
export 'ferris_svg_icons.dart';

/// Font styling helper for the wardrobe and session widgets.
TextStyle wardrobeText({
  required Color color,
  required double size,
  FontWeight weight = FontWeight.w700,
}) {
  return TextStyle(
    fontFamily: FerrisWardrobeConstants.fontFamily,
    color: color,
    fontSize: size,
    fontWeight: weight,
  );
}

/// One tappable cosmetic in the wardrobe grid, fully described.
@immutable
class CosmeticEntry {
  final Key cardKey;
  final String label;
  final String perkBadge;
  final Color accentColor;
  final FerrisCosmeticLoadout previewLoadout;
  final bool isUnlocked;
  final bool isEquipped;
  final int unlockLevel;
  final int? petUnlockThreshold;
  final bool canAffordTokenUnlock;
  final String tooltip;
  final VoidCallback onTap;

  const CosmeticEntry({
    required this.cardKey,
    required this.label,
    required this.perkBadge,
    required this.accentColor,
    required this.previewLoadout,
    required this.isUnlocked,
    required this.isEquipped,
    required this.unlockLevel,
    this.petUnlockThreshold,
    required this.canAffordTokenUnlock,
    required this.tooltip,
    required this.onTap,
  });
}

/// A titled row of cosmetics (shells, headwear, hair, gear).
@immutable
class CosmeticSection {
  final IconData icon;
  final FerrisSvgGlyph? svgGlyph;
  final String title;
  final List<CosmeticEntry> entries;

  const CosmeticSection({
    required this.icon,
    this.svgGlyph,
    required this.title,
    required this.entries,
  });
}

/// Hero pedestal: large centered live mascot showcase with zero equipped-item text clutter.
class HeroPedestal extends StatelessWidget {
  final FerrisGameState game;
  final FerrisGameThemePalette palette;

  const HeroPedestal({
    super.key,
    required this.game,
    required this.palette,
  });

  @override
  Widget build(BuildContext context) {
    final FerrisCosmeticLoadout worn = game.equippedCosmetics;
    return Center(
      child: Container(
        key: FerrisWardrobeConstants.heroPedestalKey,
        width: FerrisWardrobeConstants.heroStageWidth,
        height: FerrisWardrobeConstants.heroStageHeight,
        clipBehavior: Clip.none,
        alignment: Alignment.center,
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(
            FerrisWardrobeConstants.heroStageRadius,
          ),
          gradient: RadialGradient(
            colors: <Color>[
              worn.shellColor.baseColor.withValues(
                alpha: FerrisWardrobeConstants.heroAuraAlpha,
              ),
              palette.cardBg.withValues(
                alpha: FerrisWardrobeConstants.heroCardAlpha,
              ),
              Colors.transparent,
            ],
            stops: const <double>[
              0.0,
              FerrisWardrobeConstants.heroStopMid,
              FerrisWardrobeConstants.heroStopEnd,
            ],
          ),
        ),
        child: FittedBox(
          fit: BoxFit.contain,
          child: AnimatedFerrisMascot(
            size: FerrisWardrobeConstants.heroMascotSize,
            showGlow: true,
            cosmeticsOverride: worn,
            enableTapToPlay: false,
          ),
        ),
      ),
    );
  }
}

/// Quiet inline summary of collection progress and active outfit perks.
class ActiveLoadoutSynergyStrip extends StatelessWidget {
  final FerrisCosmeticLoadout worn;
  final int unlockedCount;
  final int totalCount;
  final FerrisGameThemePalette palette;

  const ActiveLoadoutSynergyStrip({
    super.key,
    required this.worn,
    required this.unlockedCount,
    required this.totalCount,
    required this.palette,
  });

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(
        vertical: FerrisWardrobeConstants.synergyStripPadV,
      ),
      child: Tooltip(
        message: FerrisWardrobeConstants.collectionTooltip,
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              Icons.checkroom_rounded,
              size: 13.5,
              color: palette.secondaryText,
            ),
            const SizedBox(width: 4.0),
            Text(
              'Owned ${FerrisWardrobeConstants.synergySummary(
                unlockedCount,
                totalCount,
                worn,
              )}',
              style: wardrobeText(
                color: palette.secondaryText,
                size: FerrisWardrobeConstants.labelFontSize,
                weight: FontWeight.w600,
              ).copyWith(
                fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

/// Section title header with icon or custom SVG glyph.
class WardrobeSectionHeader extends StatelessWidget {
  final IconData icon;
  final FerrisSvgGlyph? svgGlyph;
  final String title;
  final FerrisGameThemePalette palette;

  const WardrobeSectionHeader({
    super.key,
    required this.icon,
    this.svgGlyph,
    required this.title,
    required this.palette,
  });

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.center,
      children: <Widget>[
        if (svgGlyph != null)
          FerrisSvgIcon(
            glyph: svgGlyph!,
            size: FerrisWardrobeConstants.sectionIconSize,
            color: palette.secondaryText,
          )
        else
          Icon(
            icon,
            size: FerrisWardrobeConstants.sectionIconSize,
            color: palette.secondaryText,
          ),
        const SizedBox(width: FerrisWardrobeConstants.rowGap),
        Text(
          title,
          style: wardrobeText(
            color: palette.primaryText,
            size: FerrisWardrobeConstants.titleFontSize,
            weight: FontWeight.w700,
          ),
        ),
      ],
    );
  }
}

/// Static cosmetic preview: full-body unclipped crab medallion + name + single quiet subtitle line.
class CosmeticCard extends StatelessWidget {
  final CosmeticEntry entry;
  final FerrisGameThemePalette palette;

  const CosmeticCard({
    super.key,
    required this.entry,
    required this.palette,
  });

  String? _resolveSubtitle() {
    final bool hasCustomPerk = entry.perkBadge.isNotEmpty &&
        entry.perkBadge != FerrisWardrobeConstants.shellPerk &&
        entry.perkBadge != FerrisCosmeticConstants.cosmeticPerkBadge &&
        !entry.perkBadge.contains(
          FerrisWardrobeConstants.baseMultiplierPrefix,
        );
    if (!entry.isUnlocked) {
      return entry.petUnlockThreshold != null
          ? FerrisWardrobeConstants.petPointsChipLabel(
              entry.petUnlockThreshold!,
            )
          : FerrisWardrobeConstants.unlockChipLabel(entry.unlockLevel);
    }
    return hasCustomPerk ? entry.perkBadge : null;
  }

  Color _resolveSubtitleColor() {
    if (!entry.isUnlocked) {
      return entry.canAffordTokenUnlock
          ? FerrisWardrobeConstants.unlockReadyAccent
          : palette.secondaryText;
    }
    if (entry.isEquipped) {
      return palette.isDark ? entry.accentColor : const Color(0xFF8B2500);
    }
    return palette.secondaryText;
  }

  Widget _buildPreviewMascot() {
    return SizedBox(
      width: FerrisWardrobeConstants.previewMedallionWidth - 8.0,
      height: FerrisWardrobeConstants.previewMedallionHeight - 6.0,
      child: FittedBox(
        fit: BoxFit.contain,
        alignment: Alignment.center,
        child: AnimatedFerrisMascot(
          size: FerrisWardrobeConstants.previewMascotSize,
          cosmeticsOverride: entry.previewLoadout,
          enableTapToPlay: false,
          isAnimated: false,
        ),
      ),
    );
  }

  Widget _buildSubtitleRow(String subtitle, Color subtitleColor) {
    final Text textWidget = Text(
      subtitle,
      maxLines: 1,
      textAlign: TextAlign.center,
      style: wardrobeText(
        color: subtitleColor,
        size: FerrisWardrobeConstants.chipFontSize,
        weight: FontWeight.w500,
      ),
    );
    if (entry.isUnlocked) return textWidget;
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (entry.petUnlockThreshold != null) ...<Widget>[
          const FerrisSvgIcon.heart(size: 10.5),
          const SizedBox(width: 2.5),
          textWidget,
        ] else ...<Widget>[
          textWidget,
          const SizedBox(width: 2.5),
          const FerrisSvgIcon.shell(size: 10.5),
        ],
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final String? subtitle = _resolveSubtitle();
    final Color subtitleColor = _resolveSubtitleColor();

    return Tooltip(
      message: entry.tooltip,
      child: GestureDetector(
        key: entry.cardKey,
        onTap: entry.onTap,
        child: SizedBox(
          width: FerrisWardrobeConstants.cosmeticCardWidth,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              WardrobeMedallion(
                width: FerrisWardrobeConstants.previewMedallionWidth,
                height: FerrisWardrobeConstants.previewMedallionHeight,
                accentColor: entry.accentColor,
                isHighlighted: entry.isEquipped,
                child: Opacity(
                  opacity: entry.isUnlocked
                      ? 1.0
                      : FerrisWardrobeConstants.lockedOpacity,
                  child: _buildPreviewMascot(),
                ),
              ),
              const SizedBox(height: FerrisWardrobeConstants.tightGap),
              FittedBox(
                fit: BoxFit.scaleDown,
                child: Text(
                  entry.label,
                  maxLines: 1,
                  textAlign: TextAlign.center,
                  style: wardrobeText(
                    color: palette.primaryText,
                    size: FerrisWardrobeConstants.labelFontSize,
                    weight:
                        entry.isEquipped ? FontWeight.w700 : FontWeight.w600,
                  ),
                ),
              ),
              if (subtitle != null)
                FittedBox(
                  fit: BoxFit.scaleDown,
                  child: _buildSubtitleRow(subtitle, subtitleColor),
                ),
            ],
          ),
        ),
      ),
    );
  }
}

/// Clean flat pedestal shared by full-body cosmetic crab previews.
class WardrobeMedallion extends StatelessWidget {
  final double width;
  final double height;
  final Color accentColor;
  final bool isHighlighted;
  final Widget child;

  const WardrobeMedallion({
    super.key,
    required this.width,
    required this.height,
    required this.accentColor,
    required this.isHighlighted,
    required this.child,
  });

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: width,
      height: height,
      child: Stack(
        alignment: Alignment.center,
        clipBehavior: Clip.none,
        children: <Widget>[
          if (isHighlighted)
            Positioned(
              bottom: FerrisWardrobeConstants.tightGap,
              child: Container(
                width: FerrisWardrobeConstants.activeUnderlineWidth,
                height: FerrisWardrobeConstants.activeUnderlineHeight,
                decoration: BoxDecoration(
                  color: accentColor,
                  borderRadius: BorderRadius.circular(
                    FerrisWardrobeConstants.activeUnderlineRadius,
                  ),
                ),
              ),
            ),
          child,
        ],
      ),
    );
  }
}
