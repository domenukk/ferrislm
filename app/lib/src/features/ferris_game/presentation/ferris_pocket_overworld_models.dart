part of 'ferris_pocket_overworld_map.dart';

/// Styling, dimensions, and typography constants for the overworld exploration grid.
abstract final class _OverworldUiConstants {
  static const int gridWidth = 7;
  static const int gridHeight = 4;

  static const double cardPaddingH = 6.0;
  static const double cardPaddingV = 5.0;
  static const double gridInnerPadding = 2.5;
  static const double borderWidthThick = 2.2;
  static const double shadowOffsetStandard = 2.0;

  static const double fontPrompt = 11.5;
  static const double fontTagCompact = 7.2;
  static const double fontTagStandard = 8.4;

  static const double tileCompactBreakpoint = 64.0;
  static const Size spriteCompact = Size(40.0, 30.0);
  static const Size spriteStandard = Size(76.0, 58.0);

  static const Color ink = PocketRpgPalette.ink;
  static const Color screenBg = PocketRpgPalette.screenBg;
  static const Color goldTag = PocketRpgPalette.goldTag;
  static const Color promptBg = Color(0xFF1E293B);
  static const Color facingGaze = Color(0xFFFACC15);
}

/// The 3 distinct encounter biomes across the 7×4 overworld grid.
enum PocketOverworldBiome {
  shallowTidepool(
    name: 'TIDEPOOL TOWN & ROUTE 1',
    tag: 'TIDEPOOL',
    subtitle: 'Town Hub, Route 1 Kelp & Gym #1',
    accentColor: Color(0xFF0284C7),
    bannerBg: Color(0xFFDCECC4),
    levelOffset: 0,
    minWildLevel: 3,
    maxWildLevel: 10,
    requiredBadges: 0,
    wildPool: <MultiverseFerrisId>[
      MultiverseFerrisId.primeFerris,
      MultiverseFerrisId.mechaFerris,
      MultiverseFerrisId.channelGopher,
      MultiverseFerrisId.dartRaptor,
    ],
  ),
  deepAbyssTrench(
    name: 'DEEP ABYSS & ROUTE 2',
    tag: 'DEEP ABYSS',
    subtitle: 'Midnight Kelp Trench & Gyms #2–#3',
    accentColor: Color(0xFFA855F7),
    bannerBg: Color(0xFFE9D5FF),
    levelOffset: 3,
    minWildLevel: 8,
    maxWildLevel: 16,
    requiredBadges: 1,
    wildPool: <MultiverseFerrisId>[
      MultiverseFerrisId.unsafeFerris,
      MultiverseFerrisId.kernelPenguin,
      MultiverseFerrisId.cryoFerris,
      MultiverseFerrisId.astralFerris,
    ],
  ),
  volcanicHydrothermalVent(
    name: 'VOLCANIC VENT & ROUTE 3',
    tag: 'VOLCANIC VENT',
    subtitle: 'Molten Basalt, Gym #4 & Top 4 League',
    accentColor: Color(0xFFEF4444),
    bannerBg: Color(0xFFFED7AA),
    levelOffset: 6,
    minWildLevel: 14,
    maxWildLevel: 25,
    requiredBadges: 2,
    wildPool: <MultiverseFerrisId>[
      MultiverseFerrisId.magmaFerris,
      MultiverseFerrisId.shogunFerris,
      MultiverseFerrisId.chronoFerris,
      MultiverseFerrisId.tensorLlama,
    ],
  );

  final String name;
  final String tag;
  final String subtitle;
  final Color accentColor;
  final Color bannerBg;
  final int levelOffset;
  final int minWildLevel;
  final int maxWildLevel;
  final int requiredBadges;
  final List<MultiverseFerrisId> wildPool;

  const PocketOverworldBiome({
    required this.name,
    required this.tag,
    required this.subtitle,
    required this.accentColor,
    required this.bannerBg,
    required this.levelOffset,
    required this.minWildLevel,
    required this.maxWildLevel,
    required this.requiredBadges,
    required this.wildPool,
  });

  /// Calculates scaled wild encounter level from [partyAvg] level and [levelOffset].
  int wildLevelForParty(int partyAvg) =>
      (partyAvg + levelOffset).clamp(minWildLevel, maxWildLevel);

  /// True if the player has won enough gym badges to enter this biome.
  bool isUnlocked(int badgeCount) => badgeCount >= requiredBadges;

  /// Maps any overworld grid coordinate `(gx, gy)` to one of the 3 biomes.
  static PocketOverworldBiome fromCoordinates(int gx, int gy) {
    if (gx <= 2) {
      return PocketOverworldBiome.shallowTidepool;
    } else if (gx <= 4) {
      return PocketOverworldBiome.deepAbyssTrench;
    } else {
      return PocketOverworldBiome.volcanicHydrothermalVent;
    }
  }
}

/// Optional Route Rival NPCs standing beside cobblestone roads.
enum OverworldRouteRival {
  tidepoolScout(
    id: 'rival_route1_kai',
    gx: 2,
    gy: 2,
    name: 'RIVAL KAI',
    tag: 'RIVAL',
    species: MultiverseFerrisId.mechaFerris,
    levelOffset: 0,
    requiredBadges: 0,
    quote: 'HEY! TEST YOUR STARTER AGAINST MY MECHA CRAB!',
  ),
  abyssDiver(
    id: 'rival_route2_nyx',
    gx: 4,
    gy: 1,
    name: 'ABYSS NYX',
    tag: 'RIVAL',
    species: MultiverseFerrisId.unsafeFerris,
    levelOffset: 2,
    requiredBadges: 1,
    quote: 'DEEP ABYSS RIVAL! SHOW ME YOUR FIRST BADGE!',
  ),
  magmaAce(
    id: 'rival_route3_blaze',
    gx: 6,
    gy: 1,
    name: 'ACE BLAZE',
    tag: 'RIVAL',
    species: MultiverseFerrisId.magmaFerris,
    levelOffset: 4,
    requiredBadges: 2,
    quote: 'VOLCANIC VENT WARM-UP BEFORE THE TOP 4!',
  );

  final String id;
  final int gx;
  final int gy;
  final String name;
  final String tag;
  final MultiverseFerrisId species;
  final int levelOffset;
  final int requiredBadges;
  final String quote;

  const OverworldRouteRival({
    required this.id,
    required this.gx,
    required this.gy,
    required this.name,
    required this.tag,
    required this.species,
    required this.levelOffset,
    required this.requiredBadges,
    required this.quote,
  });

  static OverworldRouteRival? findAt(int gx, int gy) {
    for (final OverworldRouteRival rival in OverworldRouteRival.values) {
      if (rival.gx == gx && rival.gy == gy) {
        return rival;
      }
    }
    return null;
  }
}

/// Landmark destinations on the overworld exploration map.
enum OverworldLandmarkKind {
  center(
    gx: 0,
    gy: 0,
    tag: 'CENTER',
    name: 'CRAB CENTER',
    tooltipPrompt: '> [A] ENTER CRAB CENTER • FREE FULL HEAL & PARTY PC',
    badgeColor: Color(0xFF16A34A),
    requiredBadges: 0,
  ),
  mart(
    gx: 1,
    gy: 0,
    tag: 'MART',
    name: 'SHELL MART',
    tooltipPrompt: '> [A] ENTER SHELL MART • BUY PODS, TONICS & GEAR',
    badgeColor: Color(0xFFD97706),
    requiredBadges: 0,
  ),
  dexLab(
    gx: 2,
    gy: 0,
    tag: 'DEX LAB',
    name: 'PROF. DEX LAB',
    tooltipPrompt: '> [A] ENTER DEX LAB • INSPECT CRABDEX & EVOLVE',
    badgeColor: Color(0xFF2563EB),
    requiredBadges: 0,
  ),
  gym(
    gx: 2,
    gy: 3,
    tag: 'GYM #1',
    name: 'TIDEPOOL GYM #1',
    tooltipPrompt: '> [A] ENTER GYM #1 • EARN YOUR FIRST BADGE!',
    badgeColor: Color(0xFFDC2626),
    requiredBadges: 0,
    trainerMinIndex: 0,
    trainerMaxIndex: 0,
  ),
  abyssGym(
    gx: 4,
    gy: 3,
    tag: 'GYM 2-3',
    name: 'ABYSS DOJO (GYMS #2-#3)',
    tooltipPrompt: '> [A] ENTER ABYSS DOJO • CHALLENGE GYMS #2 & #3',
    badgeColor: Color(0xFF7C3AED),
    requiredBadges: 1,
    trainerMinIndex: 1,
    trainerMaxIndex: 2,
  ),
  volcanicGym(
    gx: 6,
    gy: 2,
    tag: 'GYM #4',
    name: 'VOLCANIC GYM #4',
    tooltipPrompt: '> [A] ENTER VOLCANIC GYM #4 • FINAL REGIONAL BADGE',
    badgeColor: Color(0xFFEA580C),
    requiredBadges: 3,
    trainerMinIndex: 3,
    trainerMaxIndex: 3,
  ),
  specs(
    gx: 6,
    gy: 3,
    tag: 'TOP 4',
    name: 'TOP 4 LEAGUE',
    tooltipPrompt: '> [A] ENTER TOP 4 SILICON LEAGUE & TALENT TREE',
    badgeColor: Color(0xFF9333EA),
    requiredBadges: 4,
    trainerMinIndex: 4,
    trainerMaxIndex: 7,
  );

  final int gx;
  final int gy;
  final String tag;
  final String name;
  final String tooltipPrompt;
  final Color badgeColor;
  final int requiredBadges;
  final int? trainerMinIndex;
  final int? trainerMaxIndex;

  const OverworldLandmarkKind({
    required this.gx,
    required this.gy,
    required this.tag,
    required this.name,
    required this.tooltipPrompt,
    required this.badgeColor,
    required this.requiredBadges,
    this.trainerMinIndex,
    this.trainerMaxIndex,
  });

  bool isUnlocked(int badgeCount) => badgeCount >= requiredBadges;

  static OverworldLandmarkKind? findAt(int gx, int gy) {
    for (final OverworldLandmarkKind landmark in OverworldLandmarkKind.values) {
      if (landmark.gx == gx && landmark.gy == gy) {
        return landmark;
      }
    }
    return null;
  }
}

/// Single Source of Truth for overworld terrain, tall kelp patches, bridge gates,
/// and unlocked treasure chest locations across the 7×4 Tidepool/Abyss/Volcanic map.
abstract final class PocketOverworldLayout {
  static const int topFourRequiredBadges = 4;

  static const Set<(int, int)> tallKelpTiles = <(int, int)>{
    // Route 1: Tidepool Town (0 Badges)
    (0, 2),
    (1, 2),
    (0, 3),
    (1, 3),
    // Route 2: Deep Abyss (1 Badge)
    (3, 0),
    (4, 0),
    (3, 2),
    (3, 3),
    // Route 3: Volcanic Vent (2 Badges)
    (5, 0),
    (6, 0),
    (5, 2),
  };

  static bool isKelpAt(int gx, int gy) => tallKelpTiles.contains((gx, gy));

  /// Returns required badge count if `(gx, gy)` is a bridge/league signpost gate.
  static int? signpostGateRequiredBadges(int gx, int gy) {
    if (gx == 3 && gy == 1) return 1;
    if (gx == 5 && gy == 1) return 2;
    if (gx == 6 && gy == 3) return topFourRequiredBadges;
    return null;
  }

  /// True when the player can walk onto `(gx, gy)` with [badgeCount] badges.
  static bool isTileUnlocked(int gx, int gy, int badgeCount) {
    final PocketOverworldBiome biome =
        PocketOverworldBiome.fromCoordinates(gx, gy);
    if (!biome.isUnlocked(badgeCount)) return false;
    final OverworldLandmarkKind? landmark =
        OverworldLandmarkKind.findAt(gx, gy);
    if (landmark != null && !landmark.isUnlocked(badgeCount)) {
      return false;
    }
    return true;
  }

  /// Treasure chest candidate tiles strictly inside unlocked zones.
  static List<(int, int)> unlockedChestCandidates(int badgeCount) {
    final List<(int, int)> pool = <(int, int)>[
      (0, 1),
      (2, 1),
      (1, 2),
    ];
    if (badgeCount >= 1) {
      pool.addAll(const <(int, int)>[(4, 2), (3, 1)]);
    }
    if (badgeCount >= 2) {
      pool.addAll(const <(int, int)>[(5, 3), (5, 1)]);
    }
    return pool;
  }
}
