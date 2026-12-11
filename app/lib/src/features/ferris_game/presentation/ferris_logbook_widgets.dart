import 'package:flutter/material.dart';

import '../../../core/constants/ferris_quests_logbook_constants.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_logbook.dart';
import 'ferris_game_portal_nav.dart';
import 'ferris_svg_icons.dart';

const Color _logbookAccentRust = Color(0xFFE86F4A);
const Color _logbookAccentGold = Color(0xFFF4A836);
const Color _logbookAccentTeal = Color(0xFF2AA198);
const List<FontFeature> _logbookDigits = <FontFeature>[
  FontFeature.tabularFigures(),
];

/// Header row for the Logbook achievements dialog adapting cleanly to all themes.
class LogbookDialogHeader extends StatelessWidget {
  final int unlockedCount;
  final int totalCount;
  final int sparks;

  const LogbookDialogHeader({
    super.key,
    required this.unlockedCount,
    required this.totalCount,
    required this.sparks,
  });

  @override
  Widget build(BuildContext context) {
    final FerrisGameThemePalette palette = FerrisGameThemePalette.of(context);
    final headerText =
        '${FerrisLogbookConstants.logbookHeaderPrefix}$unlockedCount${FerrisLogbookConstants.logbookHeaderSlash}$totalCount${FerrisLogbookConstants.logbookHeaderSuffix}';

    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 4.0, vertical: 2.0),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: <Widget>[
          Flexible(
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                FerrisSvgIcon(
                  glyph: FerrisSvgGlyph.trophyCup,
                  size: 16.0,
                  color: palette.secondaryText,
                ),
                const SizedBox(width: 8.0),
                Flexible(
                  child: Text(
                    headerText,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      fontFamily: 'Roboto',
                      fontSize: FerrisQuestsLogbookConstants.titleFontSize,
                      color: palette.primaryText,
                      fontWeight: FontWeight.w900,
                      fontFeatures: _logbookDigits,
                    ),
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(width: 8.0),
          Padding(
            key: const Key(FerrisQuestsLogbookConstants.sparksBadgeKey),
            padding: const EdgeInsets.symmetric(
              horizontal: 6.0,
              vertical: 3.5,
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                const FerrisSvgIcon.spark(
                  size: 13.0,
                  color: _logbookAccentGold,
                ),
                const SizedBox(width: 4.5),
                Text(
                  '$sparks',
                  style: const TextStyle(
                    fontFamily: 'Roboto',
                    fontSize: FerrisQuestsLogbookConstants.badgeFontSize,
                    color: _logbookAccentGold,
                    fontWeight: FontWeight.w900,
                    fontFeatures: _logbookDigits,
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
              minWidth: FerrisQuestsLogbookConstants.headerCloseButtonMinSize,
              minHeight: FerrisQuestsLogbookConstants.headerCloseButtonMinSize,
            ),
            onPressed: () => Navigator.of(context).pop(),
          ),
        ],
      ),
    );
  }
}

/// Category filter option pairing display label with optional [LogbookCategory].
class FilterTabOption {
  final String label;
  final String keyName;
  final LogbookCategory? category;

  const FilterTabOption({
    required this.label,
    required this.keyName,
    this.category,
  });
}

/// Category filter tab bar for switching logbook categories with unified Shield icon for Battle.
class LogbookFilterTabs extends StatelessWidget {
  final List<FilterTabOption> tabs;
  final int selectedIndex;
  final ValueChanged<int> onTabSelected;

  const LogbookFilterTabs({
    super.key,
    required this.tabs,
    required this.selectedIndex,
    required this.onTabSelected,
  });

  static Widget _buildTabIcon(
    LogbookCategory? category, {
    required double size,
    required Color color,
  }) {
    if (category == LogbookCategory.pocket) {
      return RetroBattleShieldTabIcon(color: color, size: size);
    }
    final FerrisSvgGlyph glyph = switch (category) {
      null => FerrisSvgGlyph.trophyCup,
      LogbookCategory.reef => FerrisSvgGlyph.waveTide,
      LogbookCategory.arcade => FerrisSvgGlyph.arcadePad,
      LogbookCategory.pocket => FerrisSvgGlyph.trophyCup,
      LogbookCategory.sanctuary => FerrisSvgGlyph.moodHeart,
    };
    return FerrisSvgIcon(glyph: glyph, size: size, color: color);
  }

  @override
  Widget build(BuildContext context) {
    final FerrisGameThemePalette palette = FerrisGameThemePalette.of(context);
    return Row(
      children: List<Widget>.generate(tabs.length, (idx) {
        final tab = tabs[idx];
        final isSelected = selectedIndex == idx;

        return Expanded(
          child: Padding(
            padding: EdgeInsets.only(
              right: idx == tabs.length - 1
                  ? 0.0
                  : FerrisQuestsLogbookConstants.tabSpacing,
            ),
            child: GestureDetector(
              key: Key(
                '${FerrisQuestsLogbookConstants.tabKeyPrefix}${tab.keyName}',
              ),
              onTap: () => onTabSelected(idx),
              child: Container(
                padding: const EdgeInsets.symmetric(vertical: 6.0),
                decoration: BoxDecoration(
                  color: isSelected
                      ? _logbookAccentRust.withValues(
                          alpha: palette.isDark ? 0.24 : 0.16,
                        )
                      : palette.pillUnselectedBg,
                  borderRadius: BorderRadius.circular(8.0),
                ),
                alignment: Alignment.center,
                child: FittedBox(
                  fit: BoxFit.scaleDown,
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      _buildTabIcon(
                        tab.category,
                        size: 12.0,
                        color: isSelected
                            ? _logbookAccentRust
                            : palette.secondaryText,
                      ),
                      const SizedBox(width: 4.0),
                      Text(
                        tab.label,
                        style: TextStyle(
                          fontFamily: 'Roboto',
                          fontSize: FerrisQuestsLogbookConstants.tabFontSize,
                          color: isSelected
                              ? palette.primaryText
                              : palette.secondaryText,
                          fontWeight:
                              isSelected ? FontWeight.w800 : FontWeight.w600,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );
      }),
    );
  }
}

/// Achievement card with progress bar, consistent category icon, and reward pill.
class LogbookAchievementCard extends StatelessWidget {
  final LogbookAchievement achievement;
  final int index;
  final bool isFocused;
  final VoidCallback onTap;

  const LogbookAchievementCard({
    super.key,
    required this.achievement,
    required this.index,
    required this.isFocused,
    required this.onTap,
  });

  static Widget _buildCategoryIcon(
    LogbookCategory cat, {
    required double size,
    required Color color,
  }) {
    if (cat == LogbookCategory.pocket) {
      return RetroBattleShieldTabIcon(color: color, size: size);
    }
    final FerrisSvgGlyph glyph = switch (cat) {
      LogbookCategory.reef => FerrisSvgGlyph.waveTide,
      LogbookCategory.arcade => FerrisSvgGlyph.arcadePad,
      LogbookCategory.pocket => FerrisSvgGlyph.trophyCup,
      LogbookCategory.sanctuary => FerrisSvgGlyph.moodHeart,
    };
    return FerrisSvgIcon(glyph: glyph, size: size, color: color);
  }

  static Color _colorForCategory(LogbookCategory cat) => switch (cat) {
        LogbookCategory.reef => const Color(0xFF0284C7),
        LogbookCategory.arcade => const Color(0xFFD97706),
        LogbookCategory.pocket => const Color(0xFFE86F4A),
        LogbookCategory.sanctuary => const Color(0xFFDB2777),
      };

  @override
  Widget build(BuildContext context) {
    final FerrisGameThemePalette palette = FerrisGameThemePalette.of(context);
    final bool canClaim = achievement.canClaim;
    final bool hasHat = achievement.rewardCosmeticHat != null;

    return GestureDetector(
      key:
          Key('${FerrisQuestsLogbookConstants.cardKeyPrefix}${achievement.id}'),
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
                  color: isFocused ? _logbookAccentRust : _logbookAccentGold,
                  width: isFocused ? 1.6 : 1.2,
                )
              : null,
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            _buildAchievementHeaderRow(palette, hasHat),
            const SizedBox(height: FerrisQuestsLogbookConstants.smallSpacing),
            Text(
              achievement.description,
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
            _buildActionState(palette),
          ],
        ),
      ),
    );
  }

  Widget _buildProgressBar(FerrisGameThemePalette palette) {
    final Color fillColor =
        achievement.isCompleted ? _logbookAccentTeal : _logbookAccentGold;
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
                widthFactor: achievement.progressFraction.clamp(0.0, 1.0),
                child: Container(color: fillColor),
              ),
            ),
          ),
        ),
        const SizedBox(width: 8.0),
        Text(
          '${achievement.currentCount}${FerrisLogbookConstants.slash}${achievement.targetCount}',
          style: TextStyle(
            fontFamily: 'Roboto',
            fontSize: FerrisQuestsLogbookConstants.badgeFontSize,
            color: achievement.isCompleted
                ? _logbookAccentTeal
                : palette.primaryText,
            fontWeight: FontWeight.w800,
            fontFeatures: _logbookDigits,
          ),
        ),
      ],
    );
  }

  Widget _buildAchievementHeaderRow(
    FerrisGameThemePalette palette,
    bool hasHat,
  ) {
    final Color catColor = _colorForCategory(achievement.category);
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: <Widget>[
        Expanded(
          child: Row(
            children: <Widget>[
              _buildCategoryIcon(
                achievement.category,
                size: 13.5,
                color: isFocused ? catColor : palette.secondaryText,
              ),
              const SizedBox(width: 6.0),
              Flexible(
                child: Text(
                  achievement.title,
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
        _buildRewardBadge(hasHat),
      ],
    );
  }

  Widget _buildRewardBadge(bool hasHat) {
    final Color badgeColor = hasHat ? _logbookAccentGold : _logbookAccentTeal;
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Text(
          hasHat
              ? '${FerrisLogbookConstants.cosmeticPillLabel} ${FerrisLogbookConstants.plusSymbol}${achievement.rewardSparks}'
              : '${FerrisLogbookConstants.plusSymbol}${achievement.rewardSparks}',
          style: TextStyle(
            fontFamily: 'Roboto',
            fontSize: FerrisQuestsLogbookConstants.badgeFontSize,
            color: badgeColor,
            fontWeight: FontWeight.w900,
            fontFeatures: _logbookDigits,
          ),
        ),
        const SizedBox(width: 3.5),
        FerrisSvgIcon.spark(size: 11.0, color: badgeColor),
      ],
    );
  }

  Widget _buildActionState(FerrisGameThemePalette palette) {
    if (achievement.isClaimed) {
      return Container(
        key: Key(
          '${FerrisQuestsLogbookConstants.claimedKeyPrefix}${achievement.id}',
        ),
        alignment: Alignment.centerRight,
        child: const Text(
          '${FerrisLogbookConstants.checkmarkSymbol} ${FerrisLogbookConstants.claimedLabel}',
          style: TextStyle(
            fontFamily: 'Roboto',
            fontSize: FerrisQuestsLogbookConstants.badgeFontSize,
            color: _logbookAccentTeal,
            fontWeight: FontWeight.w800,
          ),
        ),
      );
    }

    if (achievement.canClaim) {
      return Align(
        alignment: Alignment.centerRight,
        child: GestureDetector(
          key: Key(
            '${FerrisQuestsLogbookConstants.claimKeyPrefix}${achievement.id}',
          ),
          onTap: onTap,
          child: Container(
            padding: const EdgeInsets.symmetric(
              horizontal: 10.0,
              vertical: 4.5,
            ),
            decoration: BoxDecoration(
              color: isFocused
                  ? _logbookAccentRust
                  : _logbookAccentGold.withValues(alpha: 0.22),
              borderRadius: BorderRadius.circular(6.0),
            ),
            child: Text(
              FerrisLogbookConstants.claimButtonLabel,
              style: TextStyle(
                fontFamily: 'Roboto',
                fontSize: FerrisQuestsLogbookConstants.badgeFontSize,
                color: isFocused ? Colors.white : palette.primaryText,
                fontWeight: FontWeight.w800,
              ),
            ),
          ),
        ),
      );
    }

    final remaining = achievement.targetCount - achievement.currentCount;
    return Container(
      alignment: Alignment.centerRight,
      child: Text(
        '${FerrisLogbookConstants.inProgressLabel} ($remaining${FerrisQuestsLogbookConstants.remainingSuffix})',
        style: TextStyle(
          fontFamily: 'Roboto',
          fontSize: FerrisQuestsLogbookConstants.badgeFontSize,
          color: palette.secondaryText,
          fontWeight: FontWeight.w600,
          fontFeatures: _logbookDigits,
        ),
      ),
    );
  }
}
