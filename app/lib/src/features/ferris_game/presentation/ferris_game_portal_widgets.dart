import 'package:flutter/material.dart';

import '../../../core/constants/ferris_game_portal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import 'ferris_svg_icons.dart';

export 'ferris_game_portal_banners.dart';
export 'ferris_game_portal_nav.dart';
export 'ferris_svg_icons.dart';

/// Formats integer game currencies (Shells, Sparks) into human-friendly strings (e.g. 1.2k, 3.4M).
String formatFerrisCurrency(int raw) {
  final int value = raw < 0 ? 0 : raw;
  if (value >= 1000000) {
    final double m = value / 1000000.0;
    return '${m.toStringAsFixed(1)}M';
  }
  if (value >= 1000) {
    final double k = value / 1000.0;
    return '${k.toStringAsFixed(1)}k';
  }
  return '$value';
}

/// A compact HUD counter row displaying a vector SVG glyph (or icon), value, optional badge, and tooltip.
class FerrisHudStatCounter extends StatelessWidget {
  final IconData icon;
  final FerrisSvgGlyph? svgGlyph;
  final Color color;
  final String value;
  final String? label;
  final String? tooltip;
  final Color textColor;
  final Color? secondaryColor;

  const FerrisHudStatCounter({
    super.key,
    this.icon = Icons.circle,
    this.svgGlyph,
    required this.color,
    required this.value,
    required this.textColor,
    this.label,
    this.tooltip,
    this.secondaryColor,
  });

  @override
  Widget build(BuildContext context) {
    final row = Padding(
      padding: const EdgeInsets.symmetric(horizontal: 4.0, vertical: 2.0),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          if (svgGlyph != null)
            FerrisSvgIcon(glyph: svgGlyph!, size: 14.0, color: color)
          else
            Icon(icon, size: 13.5, color: color),
          const SizedBox(width: 4.0),
          Text(
            value,
            style: TextStyle(
              fontFamily: 'Roboto',
              color: textColor,
              fontSize: 11.5,
              fontWeight: FontWeight.w700,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
          if (label != null && label!.isNotEmpty) ...<Widget>[
            const SizedBox(width: 3.5),
            Text(
              label!,
              style: TextStyle(
                fontFamily: 'Roboto',
                color: secondaryColor ?? textColor.withValues(alpha: 0.72),
                fontSize: 10.5,
                fontWeight: FontWeight.w700,
              ),
            ),
          ],
        ],
      ),
    );
    if (tooltip == null) return row;
    return Tooltip(message: tooltip!, child: row);
  }
}

/// Clean 48px HUD top bar showing:
/// `←` Back to Chat, `Lv.X` + XP progress, Pause, Research Lab Flask, Quests,
/// Logbook, Vault/Saves, Shells, Sparks, Mood boost, and Sound toggle.
/// Destructive Start Over lives safely inside the Save Vault modal.
class FerrisGameHudTopBar extends StatelessWidget {
  final FerrisGameThemePalette palette;
  final FerrisGameState game;
  final VoidCallback onBackToChat;
  final VoidCallback onTogglePause;
  final VoidCallback onOpenResearch;
  final VoidCallback onToggleSound;
  final VoidCallback? onOpenVault;
  final VoidCallback? onOpenDailyQuests;
  final VoidCallback? onOpenLogbook;
  final VoidCallback? onOpenWelcomeBack;
  final bool hasClaimableQuests;
  final bool hasClaimableLogbook;
  final String levelTooltip;

  const FerrisGameHudTopBar({
    super.key,
    required this.palette,
    required this.game,
    required this.onBackToChat,
    required this.onTogglePause,
    required this.onOpenResearch,
    required this.onToggleSound,
    required this.levelTooltip,
    this.onOpenVault,
    this.onOpenDailyQuests,
    this.onOpenLogbook,
    this.onOpenWelcomeBack,
    this.hasClaimableQuests = false,
    this.hasClaimableLogbook = false,
  });

  @override
  Widget build(BuildContext context) {
    final double screenW = MediaQuery.sizeOf(context).width;
    final bool isCompactMobile =
        screenW < FerrisGamePortalConstants.compactMobileWidthBreakpoint;
    const BoxConstraints compactBtn = BoxConstraints(
      minWidth: FerrisGamePortalConstants.compactBtnMinSize,
      minHeight: FerrisGamePortalConstants.compactBtnMinSize,
    );
    final ButtonStyle compactIconStyle = IconButton.styleFrom(
      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
      padding: EdgeInsets.zero,
      minimumSize: const Size(
        FerrisGamePortalConstants.compactBtnMinSize,
        FerrisGamePortalConstants.compactBtnMinSize,
      ),
    );

    return Container(
      height: FerrisGamePortalConstants.topBarHeight,
      padding: EdgeInsets.symmetric(horizontal: isCompactMobile ? 4.0 : 10.0),
      decoration: BoxDecoration(
        color: palette.headerBg,
        border: Border(
          bottom: BorderSide(
            color: palette.subtleBorder.withValues(alpha: 0.65),
          ),
        ),
      ),
      child: Row(
        children: <Widget>[
          IconButton(
            key: const Key(FerrisGamePortalConstants.closeAndPauseButtonKey),
            tooltip: FerrisGamePortalConstants.backToChatTooltip,
            style: compactIconStyle,
            padding: EdgeInsets.zero,
            constraints: compactBtn,
            icon: Icon(
              Icons.arrow_back_rounded,
              color: palette.primaryText,
              size: 19.0,
            ),
            onPressed: onBackToChat,
          ),
          SizedBox(width: isCompactMobile ? 2.0 : 6.0),
          _buildLevelProgressBadge(isCompactMobile, screenW < 380.0),
          SizedBox(width: isCompactMobile ? 2.0 : 6.0),
          Expanded(
            child: SingleChildScrollView(
              scrollDirection: Axis.horizontal,
              child: _buildQuickActionHitTargets(isCompactMobile),
            ),
          ),
          const SizedBox(width: 4.0),
          _buildRightStatCounters(
            compactBtn,
            compactIconStyle,
            isCompactMobile: isCompactMobile,
          ),
        ],
      ),
    );
  }

  Widget _buildLevelProgressBadge(bool isCompactMobile, bool isUltraNarrow) {
    final bool isSanctuaryTab = game.activeTab == FerrisSanctuaryTab.sanctuary;
    return Tooltip(
      message: levelTooltip,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Text(
            'Lv.${game.level}',
            style: TextStyle(
              fontFamily: 'Roboto',
              color: palette.primaryText,
              fontWeight: FontWeight.w800,
              fontSize: isCompactMobile ? 12.0 : 13.0,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
          if (!isSanctuaryTab && !isCompactMobile) ...<Widget>[
            const SizedBox(width: 6.0),
            SizedBox(
              width: isUltraNarrow
                  ? 24.0
                  : FerrisGamePortalConstants.levelProgressBarWidthStandard,
              height: FerrisGamePortalConstants.levelProgressBarHeight,
              child: ClipRRect(
                borderRadius: BorderRadius.circular(4.0),
                child: LinearProgressIndicator(
                  value: game.levelProgress,
                  backgroundColor: palette.subtleBorder,
                  valueColor: const AlwaysStoppedAnimation<Color>(
                    ThemeConstants.rustAccentGlow,
                  ),
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildHudActionIcon({
    Key? buttonKey,
    IconData icon = Icons.circle,
    FerrisSvgGlyph? svgGlyph,
    OnboardingSvgGlyph? onboardingGlyph,
    required String tooltip,
    required VoidCallback onTap,
    required double hitSize,
    required double iconSize,
    Color? iconColor,
    bool showAttentionDot = false,
  }) {
    final Color effectiveColor = showAttentionDot
        ? const Color(0xFFFFD54F)
        : (iconColor ?? palette.secondaryText.withValues(alpha: 0.85));
    return Tooltip(
      message: tooltip,
      excludeFromSemantics: true,
      child: Semantics(
        button: true,
        label: tooltip,
        excludeSemantics: true,
        onTap: onTap,
        child: GestureDetector(
          key: buttonKey,
          behavior: HitTestBehavior.opaque,
          onTap: onTap,
          child: SizedBox(
            width: hitSize,
            height: hitSize,
            child: Stack(
              alignment: Alignment.center,
              children: <Widget>[
                svgGlyph != null
                    ? FerrisSvgIcon(
                        glyph: svgGlyph,
                        size: iconSize,
                        color: effectiveColor,
                      )
                    : (onboardingGlyph != null
                        ? OnboardingSvgIcon(
                            glyph: onboardingGlyph,
                            fallbackIcon: icon,
                            size: iconSize,
                            color: effectiveColor,
                          )
                        : Icon(icon, size: iconSize, color: effectiveColor)),
                if (showAttentionDot)
                  Positioned(
                    top: 6.0,
                    right: 6.0,
                    child: Container(
                      width: 6.0,
                      height: 6.0,
                      decoration: const BoxDecoration(
                        color: Color(0xFFFFB74D),
                        shape: BoxShape.circle,
                      ),
                    ),
                  ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildQuickActionHitTargets(bool isCompactMobile) {
    final double hitSize = FerrisGamePortalConstants.compactBtnMinSize;
    final double iconSize = isCompactMobile ? 15.0 : 15.5;
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        _buildHudActionIcon(
          buttonKey: const Key(FerrisGamePortalConstants.togglePauseButtonKey),
          icon: game.isPaused ? Icons.play_arrow_rounded : Icons.pause_rounded,
          onboardingGlyph: game.isPaused
              ? OnboardingSvgGlyph.resume
              : OnboardingSvgGlyph.pause,
          tooltip: game.isPaused
              ? FerrisGamePortalConstants.resumeTooltip
              : FerrisGamePortalConstants.pauseTooltip,
          onTap: onTogglePause,
          hitSize: hitSize,
          iconSize: iconSize,
          iconColor: game.isPaused
              ? ThemeConstants.rustAccentGlow
              : palette.secondaryText.withValues(alpha: 0.85),
        ),
        _buildHudActionIcon(
          buttonKey: const Key(FerrisGamePortalConstants.researchLabButtonKey),
          svgGlyph: FerrisSvgGlyph.researchFlask,
          tooltip: FerrisGamePortalConstants.researchLabTooltip,
          onTap: onOpenResearch,
          hitSize: hitSize,
          iconSize: iconSize,
        ),
        if (onOpenDailyQuests != null)
          _buildHudActionIcon(
            buttonKey:
                const Key(FerrisGamePortalConstants.dailyQuestsButtonKey),
            svgGlyph: FerrisSvgGlyph.questScroll,
            tooltip: FerrisGamePortalConstants.dailyQuestsTooltip,
            onTap: onOpenDailyQuests!,
            hitSize: hitSize,
            iconSize: iconSize,
            showAttentionDot: hasClaimableQuests,
          ),
        if (onOpenLogbook != null)
          _buildHudActionIcon(
            buttonKey: const Key(FerrisGamePortalConstants.logbookButtonKey),
            svgGlyph: FerrisSvgGlyph.trophyCup,
            tooltip: FerrisGamePortalConstants.logbookTooltip,
            onTap: onOpenLogbook!,
            hitSize: hitSize,
            iconSize: iconSize,
            showAttentionDot: hasClaimableLogbook,
          ),
        if (onOpenVault != null)
          _buildHudActionIcon(
            buttonKey: const Key(FerrisGamePortalConstants.vaultButtonKey),
            svgGlyph: FerrisSvgGlyph.vaultChest,
            tooltip: FerrisGamePortalConstants.vaultTooltip,
            onTap: onOpenVault!,
            hitSize: hitSize,
            iconSize: iconSize,
          ),
        if (onOpenWelcomeBack != null)
          _buildHudActionIcon(
            buttonKey:
                const Key(FerrisGamePortalConstants.welcomeBackButtonKey),
            icon: Icons.schedule_rounded,
            onboardingGlyph: OnboardingSvgGlyph.compass,
            tooltip: FerrisGamePortalConstants.welcomeBackTooltip,
            onTap: onOpenWelcomeBack!,
            hitSize: hitSize,
            iconSize: iconSize,
            showAttentionDot: true,
          ),
      ],
    );
  }

  Widget _buildSparksResearchPill() {
    final String formattedSparks = formatFerrisCurrency(game.goldenSparks);
    return Tooltip(
      message: FerrisGamePortalConstants.sparksTooltip,
      excludeFromSemantics: true,
      child: Semantics(
        button: true,
        excludeSemantics: true,
        label:
            '${FerrisGamePortalConstants.sparksLabel}: $formattedSparks — ${FerrisGamePortalConstants.sparksTooltip}',
        onTap: onOpenResearch,
        child: GestureDetector(
          key: const Key(FerrisGamePortalConstants.hudSparksCounterKey),
          behavior: HitTestBehavior.opaque,
          onTap: onOpenResearch,
          child: FerrisHudStatCounter(
            svgGlyph: FerrisSvgGlyph.spark,
            color: const Color(0xFFFFD54F),
            value: formattedSparks,
            textColor: palette.primaryText,
            secondaryColor: palette.secondaryText,
          ),
        ),
      ),
    );
  }

  Widget _buildRightStatCounters(
    BoxConstraints compactBtn,
    ButtonStyle compactIconStyle, {
    required bool isCompactMobile,
  }) {
    final bool isSanctuaryTab = game.activeTab == FerrisSanctuaryTab.sanctuary;
    final bool hasHappyBoost =
        game.happiness >= FerrisGameConstants.happyMultiplierThreshold;
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        FerrisHudStatCounter(
          key: const Key(FerrisGamePortalConstants.hudShellsCounterKey),
          svgGlyph: FerrisSvgGlyph.shell,
          color: const Color(0xFFD49B54),
          value: formatFerrisCurrency(game.computeTokens),
          tooltip: FerrisGamePortalConstants.shellsTooltip,
          textColor: palette.primaryText,
          secondaryColor: palette.secondaryText,
        ),
        SizedBox(width: isCompactMobile ? 2.0 : 6.0),
        _buildSparksResearchPill(),
        if (!isSanctuaryTab && !isCompactMobile) ...<Widget>[
          const SizedBox(width: 6.0),
          FerrisHudStatCounter(
            svgGlyph: FerrisSvgGlyph.moodHeart,
            color: const Color(0xFFC25953),
            value: '${(game.happiness * 100).round()}%',
            label: hasHappyBoost
                ? FerrisGamePortalConstants.happyBoostLabel
                : null,
            tooltip: FerrisGamePortalConstants.moodTooltip,
            textColor: palette.primaryText,
            secondaryColor: const Color(0xFFE59A5C),
          ),
        ],
        SizedBox(width: isCompactMobile ? 0.0 : 4.0),
        _buildSoundToggleButton(compactBtn, compactIconStyle),
      ],
    );
  }

  Widget _buildSoundToggleButton(
    BoxConstraints compactBtn,
    ButtonStyle compactIconStyle,
  ) {
    return IconButton(
      key: const Key(FerrisGamePortalConstants.toggleSoundButtonKey),
      tooltip: game.soundEnabled
          ? FerrisGamePortalConstants.soundMuteTooltip
          : FerrisGamePortalConstants.soundEnableTooltip,
      style: compactIconStyle,
      padding: EdgeInsets.zero,
      constraints: compactBtn,
      icon: FerrisSvgIcon(
        glyph: game.soundEnabled
            ? FerrisSvgGlyph.soundOn
            : FerrisSvgGlyph.soundOff,
        size: 16.0,
        color: game.soundEnabled
            ? palette.secondaryText
            : palette.secondaryText.withValues(alpha: 0.55),
      ),
      onPressed: onToggleSound,
    );
  }
}
