import 'package:flutter/material.dart';

import '../../../core/constants/ferris_quests_logbook_constants.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_daily_quests.dart';
import 'ferris_game_portal_nav.dart';
import 'ferris_svg_icons.dart';

const Color _questAccentRust = Color(0xFFE86F4A);
const Color _questAccentGold = Color(0xFFF4A836);
const Color _questAccentTeal = Color(0xFF2AA198);
const List<FontFeature> _questDigits = <FontFeature>[
  FontFeature.tabularFigures(),
];

/// Header row for the Daily Quests dialog adapting to Light, Dark, and OLED themes.
class QuestsDialogHeader extends StatelessWidget {
  final String dateStr;
  final int sparks;

  const QuestsDialogHeader({
    super.key,
    required this.dateStr,
    required this.sparks,
  });

  @override
  Widget build(BuildContext context) {
    final FerrisGameThemePalette palette = FerrisGameThemePalette.of(context);
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 4.0, vertical: 2.0),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: <Widget>[
          Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              FerrisSvgIcon(
                glyph: FerrisSvgGlyph.questScroll,
                size: 16.0,
                color: palette.secondaryText,
              ),
              const SizedBox(width: 8.0),
              Text(
                FerrisDailyQuestConstants.dialogTitle,
                style: TextStyle(
                  fontFamily: 'Roboto',
                  fontSize: FerrisQuestsLogbookConstants.titleFontSize,
                  color: palette.primaryText,
                  fontWeight: FontWeight.w900,
                ),
              ),
            ],
          ),
          Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: 6.0,
                  vertical: 3.5,
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    const FerrisSvgIcon.spark(
                      size: 13.0,
                      color: _questAccentGold,
                    ),
                    const SizedBox(width: 4.5),
                    Text(
                      '$sparks',
                      style: const TextStyle(
                        fontFamily: 'Roboto',
                        fontSize: FerrisQuestsLogbookConstants.badgeFontSize,
                        color: _questAccentGold,
                        fontWeight: FontWeight.w900,
                        fontFeatures: _questDigits,
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(width: FerrisQuestsLogbookConstants.tabSpacing),
              IconButton(
                icon: Icon(
                  Icons.close_rounded,
                  size: FerrisQuestsLogbookConstants.headerCloseIconSize,
                  color: palette.secondaryText,
                ),
                tooltip: FerrisQuestsLogbookConstants.headerCloseTooltip,
                visualDensity: VisualDensity.compact,
                padding: EdgeInsets.zero,
                constraints: const BoxConstraints(
                  minWidth:
                      FerrisQuestsLogbookConstants.headerCloseButtonMinSize,
                  minHeight:
                      FerrisQuestsLogbookConstants.headerCloseButtonMinSize,
                ),
                onPressed: () => Navigator.of(context).pop(),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

/// Banner showcasing streak progression and claimable Sparks bonus.
class DailyStreakBonusBanner extends StatelessWidget {
  final DailyStreakState streak;
  final bool isFocused;
  final VoidCallback onTap;

  const DailyStreakBonusBanner({
    super.key,
    required this.streak,
    required this.isFocused,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final FerrisGameThemePalette palette = FerrisGameThemePalette.of(context);
    final bool canClaim = streak.canClaimBonus;
    final int bonusSparks = streak.streakBonusSparks;
    final String daySuffix = streak.streakDays == 1
        ? FerrisDailyQuestConstants.streakSingleDaySuffix
        : FerrisDailyQuestConstants.streakDaysSuffix;
    final String badgeText =
        '${FerrisDailyQuestConstants.streakBadgePrefix}${streak.streakDays}$daySuffix';

    return GestureDetector(
      key: const Key(FerrisQuestsLogbookConstants.focusStreakKey),
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.all(
          FerrisQuestsLogbookConstants.cardPadding,
        ),
        decoration: BoxDecoration(
          color: isFocused ? palette.elevatedCardBg : palette.pillUnselectedBg,
          borderRadius: BorderRadius.circular(10.0),
          border: (isFocused || canClaim)
              ? Border.all(
                  color: isFocused ? _questAccentRust : _questAccentGold,
                  width: isFocused ? 1.8 : 1.2,
                )
              : null,
        ),
        child: Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: <Widget>[
            Expanded(
              child: Row(
                children: <Widget>[
                  const FerrisSvgIcon.bolt(
                    size: 14.0,
                    color: _questAccentGold,
                  ),
                  const SizedBox(width: 6.0),
                  Flexible(
                    child: Text(
                      badgeText,
                      key: FerrisQuestsLogbookConstants.dailyStreakBadgeKey,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        fontFamily: 'Roboto',
                        fontSize: FerrisQuestsLogbookConstants.streakFontSize,
                        color: palette.primaryText,
                        fontWeight: FontWeight.w800,
                        fontFeatures: _questDigits,
                      ),
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(width: 8.0),
            _buildStreakStatusPill(palette, canClaim, bonusSparks),
          ],
        ),
      ),
    );
  }

  Widget _buildStreakStatusPill(
    FerrisGameThemePalette palette,
    bool canClaim,
    int bonusSparks,
  ) {
    if (canClaim) {
      return Container(
        padding: const EdgeInsets.symmetric(horizontal: 9.0, vertical: 4.5),
        decoration: BoxDecoration(
          color: isFocused
              ? _questAccentRust
              : _questAccentGold.withValues(alpha: 0.22),
          borderRadius: BorderRadius.circular(6.0),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Text(
              '${FerrisDailyQuestConstants.claimBonusLabel} (${FerrisDailyQuestConstants.plusSymbol}$bonusSparks)',
              style: TextStyle(
                fontFamily: 'Roboto',
                fontSize: FerrisQuestsLogbookConstants.badgeFontSize,
                color: isFocused ? Colors.white : palette.primaryText,
                fontWeight: FontWeight.w800,
                fontFeatures: _questDigits,
              ),
            ),
            const SizedBox(width: 4.0),
            const FerrisSvgIcon.spark(size: 11.0, color: _questAccentGold),
          ],
        ),
      );
    }
    return Text(
      '${FerrisDailyQuestConstants.checkmarkSymbol} ${FerrisDailyQuestConstants.bonusClaimedLabel}',
      style: const TextStyle(
        fontFamily: 'Roboto',
        fontSize: FerrisQuestsLogbookConstants.badgeFontSize,
        color: _questAccentTeal,
        fontWeight: FontWeight.w800,
      ),
    );
  }
}

/// A single Daily Quest card with consistent category icon, description, progress bar, and claim CTA.
class DailyQuestCard extends StatelessWidget {
  final DailyQuest quest;
  final int index;
  final bool isFocused;
  final VoidCallback onTap;

  const DailyQuestCard({
    super.key,
    required this.quest,
    required this.index,
    required this.isFocused,
    required this.onTap,
  });

  static Widget _buildCategoryIcon(
    DailyQuestCategory cat, {
    required double size,
    required Color color,
  }) {
    if (cat == DailyQuestCategory.pocket) {
      return RetroBattleShieldTabIcon(color: color, size: size);
    }
    final FerrisSvgGlyph glyph = switch (cat) {
      DailyQuestCategory.reef => FerrisSvgGlyph.waveTide,
      DailyQuestCategory.arcade => FerrisSvgGlyph.arcadePad,
      DailyQuestCategory.pocket => FerrisSvgGlyph.trophyCup,
      DailyQuestCategory.sanctuary => FerrisSvgGlyph.moodHeart,
    };
    return FerrisSvgIcon(glyph: glyph, size: size, color: color);
  }

  static Color _colorForCategory(DailyQuestCategory cat) => switch (cat) {
        DailyQuestCategory.reef => const Color(0xFF0284C7),
        DailyQuestCategory.arcade => const Color(0xFFD97706),
        DailyQuestCategory.pocket => const Color(0xFFE86F4A),
        DailyQuestCategory.sanctuary => const Color(0xFFDB2777),
      };

  @override
  Widget build(BuildContext context) {
    final FerrisGameThemePalette palette = FerrisGameThemePalette.of(context);
    final bool canClaim = quest.canClaim;

    return GestureDetector(
      key: Key('${FerrisQuestsLogbookConstants.questCardKeyPrefix}$index'),
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.all(
          FerrisQuestsLogbookConstants.cardPadding,
        ),
        decoration: BoxDecoration(
          color: isFocused ? palette.elevatedCardBg : palette.pillUnselectedBg,
          borderRadius: BorderRadius.circular(10.0),
          border: (isFocused || canClaim)
              ? Border.all(
                  color: isFocused ? _questAccentRust : _questAccentGold,
                  width: isFocused ? 1.6 : 1.2,
                )
              : null,
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            _buildQuestHeaderRow(palette),
            const SizedBox(height: 4.0),
            Text(
              quest.description,
              style: TextStyle(
                fontFamily: 'Roboto',
                fontSize: FerrisQuestsLogbookConstants.itemDescFontSize + 1.0,
                color: palette.secondaryText,
                fontWeight: FontWeight.w500,
              ),
            ),
            const SizedBox(height: 7.0),
            _buildProgressBar(palette),
            const SizedBox(height: 6.0),
            _buildQuestActionState(palette),
          ],
        ),
      ),
    );
  }

  Widget _buildProgressBar(FerrisGameThemePalette palette) {
    final Color fillColor =
        quest.isCompleted ? _questAccentTeal : _questAccentGold;
    return Row(
      children: <Widget>[
        Expanded(
          child: Container(
            height: FerrisQuestsLogbookConstants.progressBarHeight,
            decoration: BoxDecoration(
              color: palette.subtleBorder.withValues(alpha: 0.45),
              borderRadius: BorderRadius.circular(999.0),
            ),
            alignment: Alignment.centerLeft,
            child: ClipRRect(
              borderRadius: BorderRadius.circular(999.0),
              child: FractionallySizedBox(
                widthFactor: quest.progressRatio.clamp(0.0, 1.0),
                child: Container(color: fillColor),
              ),
            ),
          ),
        ),
        const SizedBox(width: 8.0),
        Text(
          '${quest.currentCount}${FerrisDailyQuestConstants.slash}${quest.targetCount}',
          style: TextStyle(
            fontFamily: 'Roboto',
            fontSize: FerrisQuestsLogbookConstants.badgeFontSize,
            color: quest.isCompleted ? _questAccentTeal : palette.primaryText,
            fontWeight: FontWeight.w800,
            fontFeatures: _questDigits,
          ),
        ),
      ],
    );
  }

  Widget _buildQuestHeaderRow(FerrisGameThemePalette palette) {
    final Color catColor = _colorForCategory(quest.category);
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: <Widget>[
        Expanded(
          child: Row(
            children: <Widget>[
              _buildCategoryIcon(
                quest.category,
                size: 13.5,
                color: isFocused ? catColor : palette.secondaryText,
              ),
              const SizedBox(width: 6.0),
              Flexible(
                child: Text(
                  quest.title,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontFamily: 'Roboto',
                    fontSize: FerrisQuestsLogbookConstants.itemTitleFontSize,
                    color: palette.primaryText,
                    fontWeight: FontWeight.w800,
                  ),
                ),
              ),
            ],
          ),
        ),
        const SizedBox(width: 8.0),
        Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Text(
              '${FerrisDailyQuestConstants.plusSymbol}${quest.rewardSparks}',
              style: const TextStyle(
                fontFamily: 'Roboto',
                fontSize: FerrisQuestsLogbookConstants.badgeFontSize,
                color: _questAccentGold,
                fontWeight: FontWeight.w900,
                fontFeatures: _questDigits,
              ),
            ),
            const SizedBox(width: 3.5),
            const FerrisSvgIcon.spark(size: 11.0, color: _questAccentGold),
          ],
        ),
      ],
    );
  }

  Widget _buildQuestActionState(FerrisGameThemePalette palette) {
    if (quest.isClaimed) {
      return Container(
        key: Key('${FerrisQuestsLogbookConstants.questClaimedKeyPrefix}$index'),
        alignment: Alignment.centerRight,
        child: Text(
          '${FerrisDailyQuestConstants.checkmarkSymbol} ${FerrisDailyQuestConstants.claimedLabel} (${FerrisDailyQuestConstants.plusSymbol}${quest.rewardSparks} ${FerrisDailyQuestConstants.sparksLabel})',
          style: const TextStyle(
            fontFamily: 'Roboto',
            fontSize: FerrisQuestsLogbookConstants.badgeFontSize,
            color: _questAccentTeal,
            fontWeight: FontWeight.w800,
            fontFeatures: _questDigits,
          ),
        ),
      );
    }

    if (quest.canClaim) {
      final buttonText =
          '${FerrisDailyQuestConstants.claimButtonLabel} ${quest.rewardSparks} ${FerrisDailyQuestConstants.sparksLabel}';
      return Align(
        alignment: Alignment.centerRight,
        child: GestureDetector(
          key: Key('${FerrisQuestsLogbookConstants.questClaimKeyPrefix}$index'),
          onTap: onTap,
          child: Container(
            key: Key(
              '${FerrisQuestsLogbookConstants.questClaimButtonKeyPrefix}${quest.id}',
            ),
            padding: const EdgeInsets.symmetric(
              horizontal: 10.0,
              vertical: 4.5,
            ),
            decoration: BoxDecoration(
              color: isFocused
                  ? _questAccentRust
                  : _questAccentGold.withValues(alpha: 0.22),
              borderRadius: BorderRadius.circular(6.0),
            ),
            child: Text(
              buttonText,
              style: TextStyle(
                fontFamily: 'Roboto',
                fontSize: FerrisQuestsLogbookConstants.badgeFontSize,
                color: isFocused ? Colors.white : palette.primaryText,
                fontWeight: FontWeight.w800,
                fontFeatures: _questDigits,
              ),
            ),
          ),
        ),
      );
    }

    final remaining = quest.targetCount - quest.currentCount;
    return Container(
      alignment: Alignment.centerRight,
      child: Text(
        '${FerrisDailyQuestConstants.inProgressLabel} ($remaining${FerrisQuestsLogbookConstants.remainingSuffix})',
        style: TextStyle(
          fontFamily: 'Roboto',
          fontSize: FerrisQuestsLogbookConstants.badgeFontSize,
          color: palette.secondaryText,
          fontWeight: FontWeight.w600,
          fontFeatures: _questDigits,
        ),
      ),
    );
  }
}
