import 'package:flutter/material.dart';

import '../../../core/constants/ferris_game_portal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../models/ferris_level_rewards.dart';

/// Top inference notification strip: displays live streaming status,
/// finished turn response alerts, or interactive agent question prompts.
class FerrisGameInferenceBannerStrip extends StatelessWidget {
  final FerrisGameThemePalette palette;
  final FerrisOverlayBannerState banner;
  final VoidCallback onReturnToChat;
  final VoidCallback onDismiss;

  const FerrisGameInferenceBannerStrip({
    super.key,
    required this.palette,
    required this.banner,
    required this.onReturnToChat,
    required this.onDismiss,
  });

  @override
  Widget build(BuildContext context) {
    return switch (banner) {
      NoInferenceBanner() => const SizedBox.shrink(),
      InferenceStreamingBanner(
        :final agentName,
        :final tokenCount,
        :final previewSnippet,
      ) =>
        _buildStreamingBanner(agentName, tokenCount, previewSnippet),
      InferenceCompletedBanner(
        :final agentName,
        :final totalTokens,
        :final previewSnippet,
      ) =>
        _buildCompletedBanner(agentName, totalTokens, previewSnippet),
      InferenceAttentionBanner(
        :final title,
        :final subtitle,
        :final isQuestion,
      ) =>
        _buildAttentionBanner(title, subtitle, isQuestion),
    };
  }

  Widget _buildStreamingBanner(
    String agentName,
    int tokenCount,
    String previewSnippet,
  ) {
    return Container(
      key: const Key(FerrisGamePortalConstants.inferenceStreamingPillKey),
      height: FerrisGamePortalConstants.inferenceStreamingBarHeight,
      padding: const EdgeInsets.symmetric(horizontal: 12.0),
      color: ThemeConstants.secondarySeedColor.withValues(alpha: 0.32),
      child: Row(
        children: <Widget>[
          const SizedBox(
            width: 12.0,
            height: 12.0,
            child: CircularProgressIndicator(
              strokeWidth: 2.0,
              color: ThemeConstants.rustAccentGlow,
            ),
          ),
          const SizedBox(width: 8.0),
          Expanded(
            child: Text(
              previewSnippet.isEmpty
                  ? '$agentName working ($tokenCount tok)…'
                  : '$agentName ($tokenCount tok) • $previewSnippet',
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                fontFamily: 'Roboto',
                color: palette.primaryText,
                fontSize: 11.5,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildCompletedBanner(
    String agentName,
    int totalTokens,
    String previewSnippet,
  ) {
    return Container(
      key: const Key(FerrisGamePortalConstants.inferenceFinishedBannerKey),
      constraints: const BoxConstraints(
        minHeight: FerrisGamePortalConstants.inferenceCompletedBarMinHeight,
      ),
      padding: const EdgeInsets.symmetric(horizontal: 12.0, vertical: 5.0),
      decoration: const BoxDecoration(
        color: Color(0xFF281510),
        border: Border(
          bottom: BorderSide(color: Color(0xFFD97757), width: 1.2),
        ),
      ),
      child: Row(
        children: <Widget>[
          const OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.readyCheck,
            fallbackIcon: Icons.check_circle_rounded,
            color: Color(0xFFE59A5C),
            size: 17.0,
            isHighlighted: true,
          ),
          const SizedBox(width: 8.0),
          Expanded(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Builder(
                  builder: (BuildContext ctx) {
                    final bool isCompact = MediaQuery.sizeOf(ctx).width <
                        FerrisGamePortalConstants
                            .compactInferenceHeaderBreakpoint;
                    final String headerText = isCompact
                        ? 'Response ready ($totalTokens tok)'
                        : '$agentName • Response ready ($totalTokens tok)';
                    return Text(
                      headerText,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: const TextStyle(
                        fontFamily: 'Roboto',
                        color: Color(0xFFF7E9E2),
                        fontWeight: FontWeight.w800,
                        fontSize: 11.5,
                      ),
                    );
                  },
                ),
                if (previewSnippet.isNotEmpty)
                  Text(
                    previewSnippet,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(
                      fontFamily: 'Roboto',
                      color: Color(0xFFE2C3B5),
                      fontWeight: FontWeight.w500,
                      fontSize: 11.0,
                    ),
                  ),
              ],
            ),
          ),
          const SizedBox(width: 6.0),
          ..._buildCompletedBannerActions(),
        ],
      ),
    );
  }

  List<Widget> _buildCompletedBannerActions() {
    return <Widget>[
      TextButton.icon(
        key: const Key(
          FerrisGamePortalConstants.inferenceFinishedReturnButtonKey,
        ),
        style: TextButton.styleFrom(
          foregroundColor: const Color(0xFFF2A679),
          backgroundColor: const Color(0xFF3D2017),
          padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 4.0),
          minimumSize: const Size(0.0, 28.0),
          tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        ),
        icon: const Icon(Icons.arrow_outward_rounded, size: 14.0),
        label: const Text(
          FerrisGamePortalConstants.viewInferenceActionLabel,
          style: TextStyle(
            fontFamily: 'Roboto',
            fontWeight: FontWeight.w700,
            fontSize: 11.5,
          ),
        ),
        onPressed: () {
          onDismiss();
          onReturnToChat();
        },
      ),
      const SizedBox(width: 2.0),
      IconButton(
        padding: EdgeInsets.zero,
        constraints: const BoxConstraints(minWidth: 26.0, minHeight: 26.0),
        icon: const Icon(
          Icons.close_rounded,
          color: Color(0xFFD2B4A6),
          size: 16.0,
        ),
        onPressed: onDismiss,
      ),
    ];
  }

  Widget _buildAttentionBanner(
    String title,
    String subtitle,
    bool isQuestion,
  ) {
    return Container(
      key: const Key(FerrisGamePortalConstants.inferenceAttentionBannerKey),
      constraints: const BoxConstraints(
        minHeight: FerrisGamePortalConstants.inferenceAttentionBarMinHeight,
      ),
      padding: const EdgeInsets.symmetric(horizontal: 12.0, vertical: 5.0),
      decoration: const BoxDecoration(
        color: Color(0xFF472315),
        border: Border(
          bottom: BorderSide(color: Color(0xFFF2A679), width: 1.2),
        ),
      ),
      child: Row(
        children: <Widget>[
          Icon(
            isQuestion
                ? Icons.help_rounded
                : Icons.notifications_active_rounded,
            color: const Color(0xFFF2A679),
            size: 17.0,
          ),
          const SizedBox(width: 8.0),
          Expanded(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text(
                  title,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(
                    fontFamily: 'Roboto',
                    color: Color(0xFFF7E9E2),
                    fontWeight: FontWeight.w800,
                    fontSize: 11.5,
                  ),
                ),
                if (subtitle.isNotEmpty)
                  Text(
                    subtitle,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(
                      fontFamily: 'Roboto',
                      color: Color(0xFFE8C8B8),
                      fontWeight: FontWeight.w500,
                      fontSize: 11.0,
                    ),
                  ),
              ],
            ),
          ),
          const SizedBox(width: 6.0),
          TextButton.icon(
            style: TextButton.styleFrom(
              foregroundColor: const Color(0xFFF2A679),
              backgroundColor: const Color(0xFF33180E),
              padding: const EdgeInsets.symmetric(
                horizontal: 10.0,
                vertical: 4.0,
              ),
              minimumSize: const Size(0.0, 28.0),
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
            ),
            icon: const Icon(Icons.reply_rounded, size: 14.0),
            label: Text(
              isQuestion
                  ? FerrisGamePortalConstants.answerInferenceActionLabel
                  : FerrisGamePortalConstants.openInferenceActionLabel,
              style: const TextStyle(
                fontFamily: 'Roboto',
                fontWeight: FontWeight.w700,
                fontSize: 11.5,
              ),
            ),
            onPressed: onReturnToChat,
          ),
        ],
      ),
    );
  }
}

/// Broadcasts whether the floating [FerrisGameLevelUpBanner] is currently
/// visible so tab views (e.g. Cozy Den) can yield confirm keys cleanly without
/// relying on fragile ancestor layout lookups.
class FerrisPortalBannerScope extends InheritedWidget {
  final bool hasLevelUpBanner;

  const FerrisPortalBannerScope({
    super.key,
    required this.hasLevelUpBanner,
    required super.child,
  });

  static bool hasLevelUpBannerOf(BuildContext context) {
    return context
            .dependOnInheritedWidgetOfExactType<FerrisPortalBannerScope>()
            ?.hasLevelUpBanner ??
        false;
  }

  @override
  bool updateShouldNotify(covariant FerrisPortalBannerScope oldWidget) =>
      oldWidget.hasLevelUpBanner != hasLevelUpBanner;
}

/// Level-up celebration banner displaying rewarded cosmetic/facility unlocks and a Claim action.
class FerrisGameLevelUpBanner extends StatelessWidget {
  final FerrisGameThemePalette palette;
  final int level;
  final VoidCallback onClaim;

  const FerrisGameLevelUpBanner({
    super.key,
    required this.palette,
    required this.level,
    required this.onClaim,
  });

  @override
  Widget build(BuildContext context) {
    final FerrisLevelReward? reward = FerrisLevelRewards.rewardForLevel(level);
    final bool isMaxLevel = level >= FerrisGameConstants.maxLevel;
    return Container(
      key: const Key(FerrisGamePortalConstants.levelUpBannerKey),
      constraints: const BoxConstraints(
        minHeight: FerrisGamePortalConstants.levelUpBannerMinHeight,
      ),
      padding: const EdgeInsets.symmetric(horizontal: 14.0, vertical: 8.0),
      decoration: BoxDecoration(
        color:
            palette.isDark ? const Color(0xFF2E170F) : const Color(0xFFFFF1EB),
        border: const Border(
          bottom: BorderSide(color: ThemeConstants.rustAccentGlow, width: 1.6),
        ),
      ),
      child: Row(
        children: <Widget>[
          const OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.recommendedStar,
            fallbackIcon: Icons.auto_awesome_rounded,
            color: ThemeConstants.rustAccentGlow,
            size: 20.0,
            isHighlighted: true,
          ),
          const SizedBox(width: 10.0),
          Expanded(child: _buildLevelUpTextColumn(reward, isMaxLevel)),
          const SizedBox(width: 8.0),
          _buildClaimButton(),
        ],
      ),
    );
  }

  Widget _buildLevelUpTextColumn(FerrisLevelReward? reward, bool isMaxLevel) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        FittedBox(
          fit: BoxFit.scaleDown,
          alignment: Alignment.centerLeft,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Text(
                isMaxLevel
                    ? 'MAX LEVEL $level REACHED!'
                    : 'LEVEL UP! LEVEL $level REACHED!',
                style: TextStyle(
                  fontFamily: 'Roboto',
                  color: palette.primaryText,
                  fontWeight: FontWeight.w800,
                  fontSize: 12.5,
                ),
              ),
              if (reward != null) ...<Widget>[
                const SizedBox(width: 8.0),
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 6.0,
                    vertical: 2.0,
                  ),
                  decoration: BoxDecoration(
                    color:
                        ThemeConstants.rustAccentGlow.withValues(alpha: 0.22),
                    borderRadius: BorderRadius.circular(4.0),
                    border: Border.all(
                      color:
                          ThemeConstants.rustAccentGlow.withValues(alpha: 0.65),
                      width: 0.8,
                    ),
                  ),
                  child: Text(
                    reward.kind.badgeLabel,
                    style: const TextStyle(
                      fontFamily: 'Roboto',
                      fontSize: 9.5,
                      fontWeight: FontWeight.w700,
                      color: ThemeConstants.rustAccentGlow,
                    ),
                  ),
                ),
              ],
            ],
          ),
        ),
        const SizedBox(height: 2.0),
        Text(
          reward != null
              ? 'Unlocked: ${reward.title} — ${reward.description}'
              : (isMaxLevel
                  ? 'All milestones completed! Excess XP converts to Sparks.'
                  : 'Sanctuary harmony enriched!'),
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            fontFamily: 'Roboto',
            color: palette.secondaryText,
            fontSize: 11.0,
            fontWeight: FontWeight.w500,
          ),
        ),
      ],
    );
  }

  Widget _buildClaimButton() {
    return Material(
      key: const Key(FerrisGamePortalConstants.levelUpDismissButtonKey),
      color: ThemeConstants.rustAccentGlow,
      borderRadius: BorderRadius.circular(6.0),
      child: InkWell(
        borderRadius: BorderRadius.circular(6.0),
        onTap: onClaim,
        child: const Padding(
          padding: EdgeInsets.symmetric(horizontal: 10.0, vertical: 6.0),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.readyCheck,
                fallbackIcon: Icons.check_rounded,
                size: 14.0,
                color: Colors.white,
                isHighlighted: true,
              ),
              SizedBox(width: 4.0),
              Text(
                FerrisGamePortalConstants.claimRewardLabel,
                style: TextStyle(
                  fontFamily: 'Roboto',
                  fontSize: 11.5,
                  fontWeight: FontWeight.w700,
                  color: Colors.white,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
