import 'package:flutter/material.dart';

import '../../features/ferris_game/presentation/ferris_pocket_league_models.dart';
import '../../features/ferris_game/presentation/ferris_pocket_rpg_widgets.dart';

/// Centralized styling, metrics, keys, and labels for the Game Boy dot-matrix
/// Pocket Spec Tree, Talents, and Silicon League views.
@immutable
abstract final class PocketSpecConstants {
  const PocketSpecConstants._();

  // Layout & Breakpoints
  static const double minWideWidth = 440.0;
  static const double mainPaddingH = 7.0;
  static const double mainPaddingV = 5.0;
  static const double sectionSpacing = 6.0;
  static const double badgeSpacing = 4.0;
  static const double borderWidthThick = 2.4;
  static const double borderWidthStandard = 2.0;
  static const double borderWidthThin = 1.8;
  static const double shadowOffsetStandard = 2.0;
  static const double shadowOffsetActive = 1.5;
  static const double shadowOffsetNone = 0.0;

  // Typography (strictly >= 13.0px for primary text, calibrated mono for badges)
  static const double fontHeader = 14.0;
  static const double fontSub = 13.0;
  static const double fontNodeTitle = 11.5;
  static const double fontNodeDesc = 9.8;
  static const double fontBadge = 10.0;
  static const double fontBadgeSmall = 9.5;
  static const double fontBranchBadge = 10.4;

  // Icon & Painter Dimensions
  static const double bossBadgeSize = 22.0;
  static const double bossLadderStripHeight = 28.0;
  static const double conduitSize = 14.0;
  static const double nodeIconSize = 24.0;
  static const double prismPainterSize = 26.0;
  static const double lockIconSize = 10.0;
  static const double lockIconSizeMedium = 13.0;

  // Elemental Mastery Mechanics
  static const int elementalMasterySpCost = 1;
  static const int elementalMasteryBonusPctPerRank = 5;

  // Colors
  static const Color ink = PocketRpgPalette.ink;
  static const Color dotMatrixBg = PocketRpgPalette.screenBg;
  static const Color cardCream = PocketRpgPalette.cream;
  static const Color rowIdle = PocketRpgPalette.rowIdle;
  static const Color rowSelected = PocketRpgPalette.leadGoldBg;
  static const Color caughtMint = PocketRpgPalette.caughtMintBg;
  static const Color uncaughtBg = PocketRpgPalette.uncaughtOliveBg;
  static const Color activeGreen = PocketRpgPalette.healGreen;
  static const Color goldTag = PocketRpgPalette.goldTag;
  static const Color top4Gold = Color(0xFFB45309);
  static const Color forestGreenText = PocketRpgPalette.forestGreenText;
  static const Color darkGreenSubtext = PocketRpgPalette.darkGreenSubtext;
  static const Color meadowMint = PocketRpgPalette.meadowMint;
  static const Color mutedSlate = PocketRpgPalette.mutedSlate;

  // Keys
  static const String screenKey = 'pocket_spec_and_league_screen';
  static const String subtabTalentsKey = 'pocket_spec_subtab_talents';
  static const String subtabLeagueKey = 'pocket_spec_subtab_league';
  static const String rematchToggleKey = 'pocket_league_rematch_toggle_btn';
  static const String elementalMasteryCardKey = 'pocket_spec_elemental_mastery';
  static const String elementalMasteryNodeKey =
      'pocket_spec_node_elementalMastery';
  static const String bossPrevButtonKey = 'pocket_boss_prev_btn';
  static const String bossNextButtonKey = 'pocket_boss_next_btn';

  static String specNodeKey(PocketSpecNodeId node) =>
      'pocket_spec_node_${node.name}';
  static String specNodeKeyByName(String nodeName) =>
      'pocket_spec_node_$nodeName';
  static String challengeTrainerKey(String trainerId) =>
      'pocket_challenge_$trainerId';
  static String focusedBossChallengeKey(String trainerId) =>
      'pocket_challenge_focused_$trainerId';

  // Labels & Text
  static const String specTreeTalentsTitle = 'SPEC TREE • TALENTS';
  static const String gymLeagueTop4Title = 'GYM LEAGUE & TOP 4';
  static const String rematchLeagueTitle = 'REMATCH LEAGUE (+8)';
  static const String elementalMasteryTitle = 'ELEMENTAL MASTERY';
  static const String elementalMasteryDescription =
      '+5% PERM ELEM ATK & DEF ACROSS ALL 12 SPECIES';
  static const String investSpPrompt = 'INVEST SP TO UNLOCK ACTIVE TALENTS';
  static const String activeBonusPrefix = 'ACTIVE: ';
  static const String lockedBossTooltip =
      '>LOCKED (DEFEAT PREVIOUS BOSS FIRST)';
}
