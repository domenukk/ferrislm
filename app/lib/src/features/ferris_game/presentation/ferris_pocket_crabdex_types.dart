import 'package:flutter/material.dart';

import 'ferris_pocket_rpg_widgets.dart';

/// Styling and layout constants for the authentic Game Boy dot-matrix CRABDEX.
abstract final class CrabdexUiConstants {
  static const double minWideWidth = 480.0;
  static const double mainPaddingH = 7.0;
  static const double mainPaddingV = 5.0;
  static const double sectionSpacing = 6.0;
  static const double badgeSpacing = 4.0;
  static const double borderWidthThick = 2.4;
  static const double borderWidthStandard = 2.0;
  static const double borderWidthThin = 1.8;
  static const double shadowOffsetStandard = 2.0;
  static const double shadowOffsetSmall = 1.5;

  // Typography (strictly >= 13.0px)
  static const double fontTitle = 15.0;
  static const double fontHeader = 14.0;
  static const double fontBody = 13.5;
  static const double fontSub = 13.0;

  // Icon and Sprite sizes
  static const double podIconSize = 14.0;
  static const double previewSpriteSize = 72.0;
  static const double dossierHeroSpriteSize = 92.0;

  // Colors
  static const Color ink = PocketRpgPalette.ink;
  static const Color dotMatrixBg = PocketRpgPalette.screenBg;
  static const Color cardCream = PocketRpgPalette.cream;
  static const Color listRowIdle = PocketRpgPalette.rowIdle;
  static const Color listRowSelected = PocketRpgPalette.leadGoldBg;
  static const Color caughtMint = PocketRpgPalette.caughtMintBg;
  static const Color uncaughtBg = PocketRpgPalette.uncaughtOliveBg;
  static const Color activeGreen = PocketRpgPalette.healGreen;
  static const Color evolveOrange = Color(0xFFB45309);
}
