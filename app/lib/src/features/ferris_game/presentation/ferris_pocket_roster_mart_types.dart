import 'package:flutter/material.dart';

import 'ferris_pocket_rpg_widgets.dart';

/// Styling and layout constants for the authentic Game Boy dot-matrix Roster and Mart.
abstract final class PocketRosterMartUiConstants {
  static const double minWideWidth = 460.0;
  static const double mainPaddingH = 7.0;
  static const double mainPaddingV = 5.0;
  static const double borderWidthThick = 2.4;
  static const double borderWidthStandard = 2.0;
  static const double borderWidthThin = 1.8;
  static const double shadowOffsetStandard = 2.0;

  // Typography (strictly >= 13.0px)
  static const double fontHeader = 14.0;
  static const double fontBody = 13.5;
  static const double fontSub = 13.0;

  // Dimensions
  static const double shopIconSize = 28.0;
  static const double podTrayWidth = 40.0;
  static const double podTrayHeight = 24.0;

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
  static const Color leadOrange = Color(0xFFB45309);
  static const double highMoodThreshold = 0.75;
  static const int computeTokensPerShellBuck = 1;
  static const int borrowAmuletCost = 160;
  static const int thermalHeatsinkCost = 180;
  static const int overdriveBatteryCost = 200;
}

/// The 3 Held Gear & Consumable Battle Items for endgame progression and tactical synergy.
enum PocketHeldGearItem {
  borrowCheckerAmulet(
    id: 'borrow_checker_amulet',
    name: 'BORROW-CHECKER AMULET',
    costBucks: PocketRosterMartUiConstants.borrowAmuletCost,
    shortEffect: 'Prevents Panic / Confusion once per battle',
    gearCategory: 'HELD GEAR',
    iconIndex: 4,
  ),
  thermalHeatsink(
    id: 'thermal_heatsink',
    name: 'THERMAL HEATSINK',
    costBucks: PocketRosterMartUiConstants.thermalHeatsinkCost,
    shortEffect: 'Halves Burn dmg & boosts Cryo/Mecha +15%',
    gearCategory: 'HELD GEAR',
    iconIndex: 5,
  ),
  overdriveBattery(
    id: 'overdrive_battery',
    name: 'OVERDRIVE BATTERY',
    costBucks: PocketRosterMartUiConstants.overdriveBatteryCost,
    shortEffect: 'Starts combat with +50% Overdrive charge',
    gearCategory: 'BATTLE GEAR',
    iconIndex: 6,
  );

  static const double overdriveStartFraction = 0.50;

  final String id;
  final String name;
  final int costBucks;
  final String shortEffect;
  final String gearCategory;
  final int iconIndex;

  const PocketHeldGearItem({
    required this.id,
    required this.name,
    required this.costBucks,
    required this.shortEffect,
    required this.gearCategory,
    required this.iconIndex,
  });

  /// Nullable lookup by persistent wire id or enum name.
  static PocketHeldGearItem? tryParseId(String raw) {
    for (final PocketHeldGearItem item in PocketHeldGearItem.values) {
      if (item.id == raw || item.name == raw) {
        return item;
      }
    }
    return null;
  }
}
