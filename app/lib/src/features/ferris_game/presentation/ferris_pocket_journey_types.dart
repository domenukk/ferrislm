import 'package:flutter/material.dart';

import 'ferris_pocket_models.dart';
import 'ferris_pocket_rpg_widgets.dart';

/// Screen modes for the Pocket Crabs handheld battle console.
enum PocketBattleScreenMode {
  battle(label: 'ARENA', icon: Icons.bolt),
  wildExplore(label: 'MAP', icon: Icons.grass_rounded),
  crabdex(label: 'DEX', icon: Icons.menu_book_rounded),
  specTree(label: 'SPECS', icon: Icons.account_tree_rounded),
  teamRoster(label: 'CENTER', icon: Icons.groups_rounded),
  powerupMart(label: 'MART', icon: Icons.storefront_rounded);

  final String label;
  final IconData icon;
  const PocketBattleScreenMode({required this.label, required this.icon});
}

/// Navigation options in the clean Pokémon-style START Pause Menu.
enum PocketStartMenuItem {
  party(label: 'PARTY'),
  bag(label: 'BAG'),
  crabdex(label: 'CRABDEX'),
  badgesTalents(label: 'BADGES & TALENTS'),
  newJourney(label: 'NEW JOURNEY'),
  close(label: 'CLOSE');

  final String label;
  const PocketStartMenuItem({required this.label});
}

/// Starting constants for a fresh Pocket Crabs journey (`L156.E.1`).
abstract final class PocketJourneyConstants {
  static const int initialShellBucks = 150;
  static const int initialCrabPods = 5;
  static const int initialFieldPotions = 2;
  static const int initialSpecPoints = 0;
  static const int starterLevel = 5;
  static const int initialPlayerX = 1;
  static const int initialPlayerY = 1;

  static const List<MultiverseFerrisId> starters = <MultiverseFerrisId>[
    MultiverseFerrisId.primeFerris,
    MultiverseFerrisId.mechaFerris,
    MultiverseFerrisId.chronoFerris,
  ];

  static const Map<MultiverseFerrisId, String> starterDescriptions =
      <MultiverseFerrisId, String>{
    MultiverseFerrisId.primeFerris:
        'Rust Guardian • High HP & stalwart borrow defense. Protects comrades with Memory Shield.',
    MultiverseFerrisId.mechaFerris:
        'Impeller Titan • Steel-plated attack power & fast SIMD compute. Pierces foes with Logic Gate.',
    MultiverseFerrisId.chronoFerris:
        'Quantum Warp Crab • Temporal speed & critical Overdrive. Manipulates turns with Time Warp.',
  };
}

/// UI dimensions & typography tokens for the starter picker modal.
abstract final class StarterModalTokens {
  static const double modalPadding = 8.0;
  static const double cardPadding = 6.0;
  static const double spriteSize = 58.0;
  static const double miniSpriteSize = 32.0;
  static const double borderWidthThick = 2.4;
  static const double borderWidthThin = 1.6;
  static const double shadowOffset = 2.0;

  static const double fontTitle = 12.0;
  static const double fontSubtitle = 9.5;
  static const double fontBody = 9.0;
  static const double fontPrompt = 8.5;

  static const Color ink = PocketRpgPalette.ink;
  static const Color bgCream = PocketRpgPalette.screenBg;
  static const Color cardSelected = PocketRpgPalette.rowSelected;
  static const Color cardIdle = PocketRpgPalette.rowIdle;
  static const Color goldTag = PocketRpgPalette.goldTag;
  static const Color warningRed = Color(0xFFDC2626);
  static const Color confirmGreen = Color(0xFF16A34A);
  static const Color darkOverlay = Color(0xEB101810);
  static const Color alertPink = Color(0xFFFCA5A5);
}
