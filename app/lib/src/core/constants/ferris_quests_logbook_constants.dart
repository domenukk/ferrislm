import 'package:flutter/material.dart';

/// Centralized UI constants, tokens, sizing, colors, keys, and copy
/// for the Retro Game Boy LCD Daily Quests, Streak Bonuses, and Logbook Dialogs (`L156.F.1`, `L156.F.2`).
abstract final class FerrisQuestsLogbookConstants {
  const FerrisQuestsLogbookConstants._();

  // ===========================================================================
  // Dialog Dimensions & Geometry
  // ===========================================================================
  static const double dialogMaxWidth = 540.0;
  static const double dialogMaxHeight = 612.0;
  static const double headerPadding = 12.0;
  static const double cardPadding = 10.0;
  static const double itemSpacing = 8.0;
  static const double smallSpacing = 4.0;
  static const double tabSpacing = 6.0;
  static const double sectionSpacing = 12.0;
  static const double borderWidth = 2.0;
  static const double focusedBorderWidth = 2.5;
  static const double shadowOffset = 3.0;
  static const double progressBarHeight = 8.0;
  static const double headerCloseIconSize = 18.0;
  static const double headerCloseButtonMinSize = 26.0;
  static const String headerCloseTooltip = 'Close';

  // ===========================================================================
  // Typography Sizing
  // ===========================================================================
  static const double titleFontSize = 13.5;
  static const double streakFontSize = 12.0;
  static const double tabFontSize = 11.0;
  static const double itemTitleFontSize = 11.5;
  static const double itemDescFontSize = 9.5;
  static const double badgeFontSize = 10.0;
  static const double footerFontSize = 9.0;

  // ===========================================================================
  // Navigation & Focus Indices
  // ===========================================================================
  static const int tabCount = 5;
  static const int focusItemCount = 5;
  static const int streakBonusFocusIndex = 0;
  static const int firstQuestFocusIndex = 1;
  static const int lastQuestFocusIndex = 3;
  static const int closeButtonFocusIndex = 4;

  // ===========================================================================
  // Semantic Widget Keys & String Prefixes
  // ===========================================================================
  static const Key questsDialogKey = Key('ferris_daily_quests_dialog');
  static const Key dailyStreakBadgeKey = Key('daily_streak_badge');
  static const String focusStreakKey = 'daily_streak_claim_button';
  static const String focusCloseKey = 'daily_quests_close_button';
  static const String logbookDialogKey = 'ferris_logbook_dialog';
  static const String tabKeyPrefix = 'logbook_tab_';
  static const String cardKeyPrefix = 'logbook_card_';
  static const String claimKeyPrefix = 'logbook_claim_button_';
  static const String claimedKeyPrefix = 'logbook_claimed_';
  static const String questCardKeyPrefix = 'daily_quest_card_';
  static const String questClaimKeyPrefix = 'daily_quest_claim_';
  static const String questClaimedKeyPrefix = 'daily_quest_claimed_';
  static const String questClaimButtonKeyPrefix = 'daily_quest_claim_button_';
  static const String closeButtonKey = 'logbook_close_button';
  static const String sparksBadgeKey = 'ferris_logbook_sparks_badge';

  // ===========================================================================
  // Retro Terminal & Cursor Symbols
  // ===========================================================================
  static const String cursorPrefix = '> ';
  static const String cursorSuffix = ' <';
  static const String remainingSuffix = ' left';
  static const String space = '  ';
  static const String closeBracketB = '[B] ';
}
