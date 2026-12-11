import 'package:flutter/material.dart';

import '../../../core/constants/ferris_arcade_constants.dart';
import '../constants/ferris_game_constants.dart';
import '../providers/reef_research.dart';
import 'ferris_arcade_models.dart';
import 'ferris_cosmetics_model.dart';
import 'ferris_game_enums.dart';
import 'ferris_reef_models.dart';
import 'ferris_save_slot_models.dart';

export '../providers/reef_research.dart';
export 'ferris_arcade_models.dart';
export 'ferris_cosmetics_model.dart';
export 'ferris_game_enums.dart';
export 'ferris_reef_models.dart';
export 'ferris_save_slot_models.dart';

part 'ferris_game_models_restore.dart';

/// Complete immutable state of the Ferris Companion Sanctuary, Reef Foundry,
/// Arcade Mini-Games, Cosmetic Wardrobe, and Session Persistence.
@immutable
class FerrisGameState {
  static const String jsonKeyLevel = 'level';
  static const String jsonKeyXp = 'xp';
  static const String jsonKeyComputeTokens = 'computeTokens';
  static const String jsonKeyGoldenSparks = 'goldenSparks';
  static const String jsonKeyHappiness = 'happiness';
  static const String jsonKeyEnergy = 'energy';
  static const String jsonKeyResonance = 'resonance';
  static const String jsonKeyEquippedCosmetics = 'equippedCosmetics';
  static const String jsonKeyUnlockedHats = 'unlockedHats';
  static const String jsonKeyUnlockedHair = 'unlockedHair';
  static const String jsonKeyUnlockedAccessories = 'unlockedAccessories';
  static const String jsonKeyUnlockedShellColors = 'unlockedShellColors';
  static const String jsonKeyPetInteractionsCount = 'petInteractionsCount';
  static const String jsonKeyEnabledAutoRules = 'enabledAutoRules';
  static const String jsonKeyGridTiles = 'gridTiles';
  static const String jsonKeyTotalTokensRefined = 'totalTokensRefined';
  static const String jsonKeyTotalBugsZapped = 'totalBugsZapped';
  static const String jsonKeyHighScoreCatcher = 'highScoreCatcher';
  static const String jsonKeyLastActiveEpochMs = 'lastActiveEpochMs';
  static const String jsonKeyPocketRpgState = 'pocketRpgState';
  static const String jsonKeyCareDayUtc = 'careDayUtc';
  static const String jsonKeyCareActionsTodayCount = 'careActionsTodayCount';
  static const String jsonKeyCareReadyAtEpochMs = 'careReadyAtEpochMs';
  static const String jsonKeyResearchLevels = 'researchLevels';
  static const String jsonKeySoundEnabled = 'soundEnabled';
  static const String jsonKeyActiveTab = 'activeTab';
  static const String jsonKeySelectedBuildKind = 'selectedBuildKind';
  static const String jsonKeySelectedBuildDirection = 'selectedBuildDirection';
  static const String jsonKeyOverclockTicksRemaining =
      'overclockTicksRemaining';
  static const String jsonKeySimulationTick = 'simulationTick';
  static const String jsonKeyCatcherX = 'catcherX';
  static const String jsonKeyCatcherScore = 'catcherScore';
  static const String jsonKeyCatcherCombo = 'catcherCombo';
  static const String jsonKeyArcadeLives = 'arcadeLives';
  static const String jsonKeyArcadeMissedPearls = 'arcadeMissedPearls';
  static const String jsonKeyArcadePearlsCaughtThisRun =
      'arcadePearlsCaughtThisRun';
  static const String jsonKeyArcadeIsGameOver = 'arcadeIsGameOver';
  static const String jsonKeyArcadeRunStartBest = 'arcadeRunStartBest';
  static const String jsonKeyPackets = 'packets';
  static const String jsonKeyActiveTideRun = 'activeTideRun';
  static const String jsonKeyTideRunBestScore = 'tideRunBestScore';

  final bool isOverlayOpen;
  final bool isPaused;
  final bool hasActiveSession;
  final FerrisSanctuaryTab activeTab;
  final int level;
  final int xp;
  final int computeTokens;
  final int goldenSparks;
  final double happiness;
  final double energy;
  final double resonance;
  final FerrisCosmeticLoadout equippedCosmetics;
  final Set<FerrisHatVariant> unlockedHats;
  final Set<FerrisHairVariant> unlockedHair;
  final Set<FerrisAccessoryVariant> unlockedAccessories;
  final Set<FerrisShellColorVariant> unlockedShellColors;
  final int petInteractionsCount;
  final ReefNodeKind selectedBuildKind;
  final GridDirection selectedBuildDirection;
  final List<ReefTile> gridTiles;
  final List<PacketEntity> packets;
  final Set<AutoPilotRuleKind> enabledAutoRules;
  final int overclockTicksRemaining;
  final int simulationTick;
  final int totalTokensRefined;
  final int totalBugsZapped;
  final double catcherX;
  final List<FallingArcadeItem> fallingItems;
  final int catcherScore;
  final int catcherCombo;
  final int highScoreCatcher;
  final String statusTickerMessage;
  final String sessionDirectoryPath;
  final List<FerrisSaveSlotSummary> savedSessions;
  final FerrisOverlayBannerState inferenceBanner;
  final bool soundEnabled;
  final int lastActiveEpochMs;
  final Map<String, Object?> pocketRpgState;

  /// Wall-clock epoch (ms) at which each care action becomes usable again.
  final Map<FerrisCompanionAction, int> careReadyAtEpochMs;
  final int careDayUtc;
  final int careActionsTodayCount;
  final int arcadeLives;
  final int arcadeMissedPearls;
  final int arcadePearlsCaughtThisRun;
  final bool arcadeIsGameOver;
  final int arcadeRunStartBest;
  final Map<ReefResearchPerk, int> researchLevels;

  const FerrisGameState({
    this.isOverlayOpen = false,
    this.isPaused = false,
    this.hasActiveSession = false,
    this.soundEnabled = true,
    this.activeTab = FerrisSanctuaryTab.sanctuary,
    this.level = FerrisGameConstants.initialLevel,
    this.xp = 0,
    this.computeTokens = FerrisGameConstants.initialComputeTokens,
    this.goldenSparks = FerrisGameConstants.initialGoldenSparks,
    this.happiness = FerrisGameConstants.initialHappiness,
    this.energy = FerrisGameConstants.initialEnergy,
    this.resonance = FerrisGameConstants.initialResonance,
    this.equippedCosmetics = const FerrisCosmeticLoadout(),
    this.unlockedHats = const <FerrisHatVariant>{FerrisHatVariant.none},
    this.unlockedHair = const <FerrisHairVariant>{FerrisHairVariant.none},
    this.unlockedAccessories = const <FerrisAccessoryVariant>{
      FerrisAccessoryVariant.none,
      FerrisAccessoryVariant.classicChain,
    },
    this.unlockedShellColors = const <FerrisShellColorVariant>{
      FerrisShellColorVariant.classicRust,
    },
    this.petInteractionsCount = 0,
    this.selectedBuildKind = ReefNodeKind.quantizer,
    this.selectedBuildDirection = GridDirection.east,
    required this.gridTiles,
    this.packets = const <PacketEntity>[],
    this.enabledAutoRules = const <AutoPilotRuleKind>{
      AutoPilotRuleKind.autoOverclock,
    },
    this.overclockTicksRemaining = 0,
    this.simulationTick = 0,
    this.totalTokensRefined = 0,
    this.totalBugsZapped = 0,
    this.catcherX = FerrisGameConstants.catcherInitialX,
    this.fallingItems = const <FallingArcadeItem>[],
    this.catcherScore = 0,
    this.catcherCombo = 0,
    this.highScoreCatcher = 0,
    this.statusTickerMessage =
        'Welcome to Ferris\'s Lagoon! Care for Ferris & stream warm tide pearls.',
    this.sessionDirectoryPath = '',
    this.savedSessions = const <FerrisSaveSlotSummary>[],
    this.inferenceBanner = const NoInferenceBanner(),
    this.lastActiveEpochMs = 0,
    this.pocketRpgState = const <String, Object?>{},
    this.careReadyAtEpochMs = const <FerrisCompanionAction, int>{},
    this.careDayUtc = 0,
    this.careActionsTodayCount = 0,
    this.arcadeLives = FerrisGameConstants.arcadeMaxLives,
    this.arcadeMissedPearls = 0,
    this.arcadePearlsCaughtThisRun = 0,
    this.arcadeIsGameOver = false,
    this.arcadeRunStartBest = 0,
    this.researchLevels = const <ReefResearchPerk, int>{},
  });

  FerrisCosmeticsModelCatalog get cosmeticsCatalog =>
      FerrisCosmeticsModelCatalog(
        playerLevel: level,
        petInteractionsCount: petInteractionsCount,
      );

  int get xpForNextLevel =>
      FerrisGameConstants.baseXpPerLevel +
      (level.clamp(
                FerrisGameConstants.initialLevel,
                FerrisGameConstants.maxLevel,
              ) -
              1) *
          FerrisGameConstants.xpGrowthPerLevel;

  int get sparks => goldenSparks;

  int researchRank(ReefResearchPerk perk) => researchLevels[perk] ?? 0;

  /// Permanent Research Perk multipliers & bonuses exposed cleanly for all 5 games.
  double get energyRegenMultiplier => ReefResearchCatalog.energyRegenMultiplier(
        researchRank(ReefResearchPerk.sanctuaryEnergyRegen),
      );

  double get coveDeliveryMultiplier =>
      ReefResearchCatalog.coveDeliveryMultiplier(
        researchRank(ReefResearchPerk.coveDeliveryBonus),
      );

  int get dailyTideBonusSparks => ReefResearchCatalog.dailyTideBonusSparks(
        researchRank(ReefResearchPerk.dailyTideBonusSparks),
      );

  int get pocketWildLevelOffset => ReefResearchCatalog.wildLevelOffset(
        researchRank(ReefResearchPerk.pocketWildScout),
      );

  double get pocketWildShellsMultiplier =>
      ReefResearchCatalog.wildShellsMultiplier(
        researchRank(ReefResearchPerk.pocketWildScout),
      );

  int get pocketExtraPotionUses => ReefResearchCatalog.extraPotionUses(
        researchRank(ReefResearchPerk.pocketFieldPotions),
      );

  int get bonusArcadeShields => ReefResearchCatalog.bonusArcadeShields(
        researchRank(ReefResearchPerk.arcadeBonusShield),
      );

  int get arcadeMaxLivesWithResearch =>
      FerrisGameConstants.arcadeMaxLives + bonusArcadeShields;

  double get arcadeFeverDurationMultiplier =>
      ReefResearchCatalog.feverDurationMultiplier(
        researchRank(ReefResearchPerk.arcadeLongerFever),
      );

  double get arcadePaddleMagnetMultiplier =>
      ReefResearchCatalog.paddleMagnetMultiplier(
        researchRank(ReefResearchPerk.arcadeMagnetRange),
      );

  /// Persisted set of Arcade wave milestones (5, 10, 15, 20) already rewarded.
  Set<int> get achievedArcadeMilestones {
    final Object? raw =
        pocketRpgState[FerrisArcadeConstants.jsonKeyAchievedMilestones];
    if (raw is List) {
      final Set<int> parsed = <int>{};
      for (final Object? entry in raw) {
        if (entry is int) {
          parsed.add(entry);
        } else if (entry is num) {
          parsed.add(entry.toInt());
        }
      }
      return Set<int>.unmodifiable(parsed);
    }
    return const <int>{};
  }

  double get levelProgress {
    final int next = xpForNextLevel;
    if (next <= 0) return 0.0;
    return (xp / next).clamp(0.0, 1.0);
  }

  bool get hasHappyMultiplier =>
      happiness.isFinite &&
      happiness >= FerrisGameConstants.happyMultiplierThreshold;

  double get effectiveFoundryMultiplier {
    double mult = FerrisCosmeticConstants.neutralMultiplier;
    if (hasHappyMultiplier) {
      mult *= FerrisGameConstants.happyProductionMultiplier;
    }
    if (overclockTicksRemaining > 0) {
      mult *= FerrisGameConstants.capacitorOverclockMultiplier;
    }
    return mult;
  }

  ReefTile tileAt(int col, int row) {
    if (col < 0 ||
        col >= FerrisGameConstants.gridCols ||
        row < 0 ||
        row >= FerrisGameConstants.gridRows) {
      return ReefTile(
        col: col.clamp(0, FerrisGameConstants.gridCols - 1),
        row: row.clamp(0, FerrisGameConstants.gridRows - 1),
      );
    }
    final int idx = row * FerrisGameConstants.gridCols + col;
    if (idx >= 0 && idx < gridTiles.length) {
      return gridTiles[idx];
    }
    return ReefTile(col: col, row: row);
  }

  FerrisGameState copyWith({
    bool? isOverlayOpen,
    bool? isPaused,
    bool? hasActiveSession,
    FerrisSanctuaryTab? activeTab,
    int? level,
    int? xp,
    int? computeTokens,
    int? goldenSparks,
    double? happiness,
    double? energy,
    double? resonance,
    FerrisCosmeticLoadout? equippedCosmetics,
    Set<FerrisHatVariant>? unlockedHats,
    Set<FerrisHairVariant>? unlockedHair,
    Set<FerrisAccessoryVariant>? unlockedAccessories,
    Set<FerrisShellColorVariant>? unlockedShellColors,
    int? petInteractionsCount,
    ReefNodeKind? selectedBuildKind,
    GridDirection? selectedBuildDirection,
    List<ReefTile>? gridTiles,
    List<PacketEntity>? packets,
    Set<AutoPilotRuleKind>? enabledAutoRules,
    int? overclockTicksRemaining,
    int? simulationTick,
    int? totalTokensRefined,
    int? totalBugsZapped,
    double? catcherX,
    List<FallingArcadeItem>? fallingItems,
    int? catcherScore,
    int? catcherCombo,
    int? highScoreCatcher,
    String? statusTickerMessage,
    String? sessionDirectoryPath,
    List<FerrisSaveSlotSummary>? savedSessions,
    FerrisOverlayBannerState? inferenceBanner,
    bool? soundEnabled,
    int? lastActiveEpochMs,
    Map<String, Object?>? pocketRpgState,
    Map<FerrisCompanionAction, int>? careReadyAtEpochMs,
    int? careDayUtc,
    int? careActionsTodayCount,
    int? arcadeLives,
    int? arcadeMissedPearls,
    int? arcadePearlsCaughtThisRun,
    bool? arcadeIsGameOver,
    int? arcadeRunStartBest,
    Map<ReefResearchPerk, int>? researchLevels,
  }) {
    return FerrisGameState(
      isOverlayOpen: isOverlayOpen ?? this.isOverlayOpen,
      isPaused: isPaused ?? this.isPaused,
      hasActiveSession: hasActiveSession ?? this.hasActiveSession,
      soundEnabled: soundEnabled ?? this.soundEnabled,
      activeTab: activeTab ?? this.activeTab,
      level: level ?? this.level,
      xp: xp ?? this.xp,
      computeTokens: computeTokens ?? this.computeTokens,
      goldenSparks: goldenSparks ?? this.goldenSparks,
      happiness: happiness ?? this.happiness,
      energy: energy ?? this.energy,
      resonance: resonance ?? this.resonance,
      equippedCosmetics: equippedCosmetics ?? this.equippedCosmetics,
      unlockedHats: unlockedHats ?? this.unlockedHats,
      unlockedHair: unlockedHair ?? this.unlockedHair,
      unlockedAccessories: unlockedAccessories ?? this.unlockedAccessories,
      unlockedShellColors: unlockedShellColors ?? this.unlockedShellColors,
      petInteractionsCount: petInteractionsCount ?? this.petInteractionsCount,
      selectedBuildKind: selectedBuildKind ?? this.selectedBuildKind,
      selectedBuildDirection:
          selectedBuildDirection ?? this.selectedBuildDirection,
      gridTiles: gridTiles ?? this.gridTiles,
      packets: packets ?? this.packets,
      enabledAutoRules: enabledAutoRules ?? this.enabledAutoRules,
      overclockTicksRemaining:
          overclockTicksRemaining ?? this.overclockTicksRemaining,
      simulationTick: simulationTick ?? this.simulationTick,
      totalTokensRefined: totalTokensRefined ?? this.totalTokensRefined,
      totalBugsZapped: totalBugsZapped ?? this.totalBugsZapped,
      catcherX: catcherX ?? this.catcherX,
      fallingItems: fallingItems ?? this.fallingItems,
      catcherScore: catcherScore ?? this.catcherScore,
      catcherCombo: catcherCombo ?? this.catcherCombo,
      highScoreCatcher: highScoreCatcher ?? this.highScoreCatcher,
      statusTickerMessage: statusTickerMessage ?? this.statusTickerMessage,
      sessionDirectoryPath: sessionDirectoryPath ?? this.sessionDirectoryPath,
      savedSessions: savedSessions ?? this.savedSessions,
      inferenceBanner: inferenceBanner ?? this.inferenceBanner,
      lastActiveEpochMs: lastActiveEpochMs ?? this.lastActiveEpochMs,
      pocketRpgState: pocketRpgState ?? this.pocketRpgState,
      careReadyAtEpochMs: careReadyAtEpochMs ?? this.careReadyAtEpochMs,
      careDayUtc: careDayUtc ?? this.careDayUtc,
      careActionsTodayCount:
          careActionsTodayCount ?? this.careActionsTodayCount,
      arcadeLives: arcadeLives ?? this.arcadeLives,
      arcadeMissedPearls: arcadeMissedPearls ?? this.arcadeMissedPearls,
      arcadePearlsCaughtThisRun:
          arcadePearlsCaughtThisRun ?? this.arcadePearlsCaughtThisRun,
      arcadeIsGameOver: arcadeIsGameOver ?? this.arcadeIsGameOver,
      arcadeRunStartBest: arcadeRunStartBest ?? this.arcadeRunStartBest,
      researchLevels: researchLevels ?? this.researchLevels,
    );
  }

  /// Time left before [action] can be used again at [nowEpochMs], clamped to
  /// `[Duration.zero, action.cooldown]` so backward clock skew never locks care.
  Duration careCooldownRemaining(FerrisCompanionAction action, int nowEpochMs) {
    final int readyAt = careReadyAtEpochMs[action] ?? 0;
    if (readyAt <= 0 || readyAt <= nowEpochMs) {
      return Duration.zero;
    }
    final int clampedMs =
        (readyAt - nowEpochMs).clamp(0, action.cooldown.inMilliseconds);
    return Duration(milliseconds: clampedMs);
  }

  /// Clamps any persisted care cooldown timestamps that sit further in the
  /// future than `nowEpochMs + action.cooldown` (e.g. after backward NTP skew).
  Map<FerrisCompanionAction, int> clampFutureCareCooldowns(int nowEpochMs) {
    if (careReadyAtEpochMs.isEmpty) {
      return careReadyAtEpochMs;
    }
    Map<FerrisCompanionAction, int>? rebased;
    for (final MapEntry<FerrisCompanionAction, int> entry
        in careReadyAtEpochMs.entries) {
      final int maxReadyAt = nowEpochMs + entry.key.cooldown.inMilliseconds;
      if (entry.value > maxReadyAt) {
        rebased ??= Map<FerrisCompanionAction, int>.from(careReadyAtEpochMs);
        rebased[entry.key] = maxReadyAt;
      }
    }
    return rebased ?? careReadyAtEpochMs;
  }

  /// Whether Ferris has enough care stamina to perform [action].
  /// Power nap can always be taken regardless of current energy.
  bool canPerformCareAction(FerrisCompanionAction action) {
    if (action == FerrisCompanionAction.powerNap) return true;
    final double safeEnergy =
        energy.isFinite ? energy : FerrisGameConstants.initialEnergy;
    return safeEnergy >= action.energyCost;
  }

  /// Calculates elapsed wall-clock time since [lastActiveEpochMs] and applies
  /// passive energy stamina regeneration (+0.05/min up to 1.0) and gentle
  /// happiness decay (-0.02/10min down to floor 0.10).
  ///
  /// On backward clock rollback (`currentMs < lastActiveEpochMs`), rebases
  /// `lastActiveEpochMs` to `currentMs` and clamps overly-future care cooldowns
  /// without drifting vitals.
  FerrisGameState applyWallClockVitals({int? nowEpochMs}) {
    final int currentMs = nowEpochMs ?? DateTime.now().millisecondsSinceEpoch;
    final double baseEnergy =
        energy.isFinite ? energy : FerrisGameConstants.initialEnergy;
    final double baseHappiness =
        happiness.isFinite ? happiness : FerrisGameConstants.initialHappiness;
    if (lastActiveEpochMs <= 0) {
      return copyWith(
        energy: baseEnergy.clamp(
          FerrisGameConstants.minEnergyVitalStat,
          FerrisGameConstants.maxVitalStat,
        ),
        happiness: baseHappiness.clamp(
          FerrisGameConstants.minVitalStat,
          FerrisGameConstants.maxVitalStat,
        ),
        lastActiveEpochMs: currentMs,
        careReadyAtEpochMs: clampFutureCareCooldowns(currentMs),
      );
    }
    if (currentMs <= lastActiveEpochMs) {
      return copyWith(
        energy: baseEnergy.clamp(
          FerrisGameConstants.minEnergyVitalStat,
          FerrisGameConstants.maxVitalStat,
        ),
        happiness: baseHappiness.clamp(
          FerrisGameConstants.minVitalStat,
          FerrisGameConstants.maxVitalStat,
        ),
        lastActiveEpochMs: currentMs,
        careReadyAtEpochMs: currentMs < lastActiveEpochMs
            ? clampFutureCareCooldowns(currentMs)
            : careReadyAtEpochMs,
      );
    }
    final double elapsedSeconds = (currentMs - lastActiveEpochMs) / 1000.0;
    final double regen = elapsedSeconds *
        (FerrisGameConstants.energyRegenPerMinute / 60.0) *
        energyRegenMultiplier;
    final double decay = elapsedSeconds *
        (FerrisGameConstants.happinessDecayPerTenMinutes / 600.0);

    final double nextEnergy = (baseEnergy + regen).clamp(
      FerrisGameConstants.minEnergyVitalStat,
      FerrisGameConstants.maxVitalStat,
    );
    final double nextHappiness = (baseHappiness - decay).clamp(
      FerrisGameConstants.minVitalStat,
      FerrisGameConstants.maxVitalStat,
    );

    return copyWith(
      energy: nextEnergy,
      happiness: nextHappiness,
      lastActiveEpochMs: currentMs,
    );
  }

  Map<String, Object?> toPersistentJson() => <String, Object?>{
        jsonKeyLevel: level,
        jsonKeyXp: xp,
        jsonKeyComputeTokens: computeTokens,
        jsonKeyGoldenSparks: goldenSparks,
        jsonKeyHappiness: happiness,
        jsonKeyEnergy: energy,
        jsonKeyResonance: resonance,
        jsonKeySoundEnabled: soundEnabled,
        jsonKeyActiveTab: activeTab.wireName,
        jsonKeySelectedBuildKind: selectedBuildKind.wireName,
        jsonKeySelectedBuildDirection: selectedBuildDirection.wireName,
        jsonKeyOverclockTicksRemaining: overclockTicksRemaining,
        jsonKeySimulationTick: simulationTick,
        jsonKeyCatcherX: catcherX,
        jsonKeyCatcherScore: catcherScore,
        jsonKeyCatcherCombo: catcherCombo,
        jsonKeyArcadeLives: arcadeLives,
        jsonKeyArcadeMissedPearls: arcadeMissedPearls,
        jsonKeyArcadePearlsCaughtThisRun: arcadePearlsCaughtThisRun,
        jsonKeyArcadeIsGameOver: arcadeIsGameOver,
        jsonKeyArcadeRunStartBest: arcadeRunStartBest,
        jsonKeyEquippedCosmetics: equippedCosmetics.toJson(),
        jsonKeyUnlockedHats:
            unlockedHats.map((h) => h.wireName).toList(growable: false),
        jsonKeyUnlockedHair:
            unlockedHair.map((h) => h.wireName).toList(growable: false),
        jsonKeyUnlockedAccessories:
            unlockedAccessories.map((a) => a.wireName).toList(growable: false),
        jsonKeyUnlockedShellColors:
            unlockedShellColors.map((c) => c.wireName).toList(growable: false),
        jsonKeyPetInteractionsCount: petInteractionsCount,
        jsonKeyEnabledAutoRules:
            enabledAutoRules.map((r) => r.wireName).toList(growable: false),
        jsonKeyGridTiles:
            gridTiles.map((t) => t.toJson()).toList(growable: false),
        jsonKeyPackets: packets.map((p) => p.toJson()).toList(growable: false),
        jsonKeyTotalTokensRefined: totalTokensRefined,
        jsonKeyTotalBugsZapped: totalBugsZapped,
        jsonKeyHighScoreCatcher: highScoreCatcher,
        jsonKeyLastActiveEpochMs: lastActiveEpochMs > 0
            ? lastActiveEpochMs
            : DateTime.now().millisecondsSinceEpoch,
        jsonKeyCareDayUtc: careDayUtc,
        jsonKeyCareActionsTodayCount: careActionsTodayCount,
        jsonKeyCareReadyAtEpochMs: careReadyAtEpochMs.map(
          (k, v) => MapEntry<String, Object?>(k.wireName, v),
        ),
        if (researchLevels.isNotEmpty)
          jsonKeyResearchLevels: researchLevels.map(
            (k, v) => MapEntry<String, Object?>(k.id, v),
          ),
        jsonKeyPocketRpgState: sanitizeJsonEncodableMap(pocketRpgState),
      };

  FerrisGameState applyPersistentJson(Map<String, Object?> json) {
    final int restoredLevel = safeJsonInt(
      json[jsonKeyLevel],
      level,
      min: FerrisGameConstants.initialLevel,
      max: FerrisGameConstants.maxLevel,
    );
    final int restoredPetCount = safeJsonInt(
      json[jsonKeyPetInteractionsCount],
      petInteractionsCount,
      min: 0,
      max: 1000000,
    );
    final rawCosmetics = json[jsonKeyEquippedCosmetics];
    final FerrisCosmeticLoadout restoredCosmetics = rawCosmetics is Map
        ? FerrisCosmeticLoadout.fromJson(rawCosmetics.cast<String, Object?>())
        : equippedCosmetics;
    final int restoredLastActiveEpochMs = safeJsonInt(
      json[jsonKeyLastActiveEpochMs],
      0,
      min: 0,
      max: 99999999999999,
    );
    final Object? rawPocket = json[jsonKeyPocketRpgState];
    final String? rawActiveTab = safeJsonString(json[jsonKeyActiveTab]);
    final String? rawBuildKind = safeJsonString(json[jsonKeySelectedBuildKind]);
    final String? rawBuildDir =
        safeJsonString(json[jsonKeySelectedBuildDirection]);

    final FerrisGameState restored = copyWith(
      soundEnabled: safeJsonBool(json[jsonKeySoundEnabled], soundEnabled),
      activeTab: rawActiveTab != null
          ? FerrisSanctuaryTab.fromWireName(rawActiveTab)
          : activeTab,
      selectedBuildKind: rawBuildKind != null
          ? ReefNodeKind.fromWireName(rawBuildKind)
          : selectedBuildKind,
      selectedBuildDirection: rawBuildDir != null
          ? GridDirection.fromWireName(rawBuildDir)
          : selectedBuildDirection,
      overclockTicksRemaining: safeJsonInt(
        json[jsonKeyOverclockTicksRemaining],
        overclockTicksRemaining,
        min: 0,
        max: 100000,
      ),
      simulationTick: safeJsonInt(
        json[jsonKeySimulationTick],
        simulationTick,
        min: 0,
        max: 1000000000,
      ),
      catcherX: safeJsonDouble(
        json[jsonKeyCatcherX],
        catcherX,
        min: 0.06,
        max: 0.94,
      ),
      catcherScore: safeJsonInt(
        json[jsonKeyCatcherScore],
        catcherScore,
        min: 0,
        max: 100000000,
      ),
      catcherCombo: safeJsonInt(
        json[jsonKeyCatcherCombo],
        catcherCombo,
        min: 0,
        max: 1000000,
      ),
      arcadeLives: safeJsonInt(
        json[jsonKeyArcadeLives],
        arcadeLives,
        min: 0,
        max: 99,
      ),
      arcadeMissedPearls: safeJsonInt(
        json[jsonKeyArcadeMissedPearls],
        arcadeMissedPearls,
        min: 0,
        max: 1000000,
      ),
      arcadePearlsCaughtThisRun: safeJsonInt(
        json[jsonKeyArcadePearlsCaughtThisRun],
        arcadePearlsCaughtThisRun,
        min: 0,
        max: 1000000,
      ),
      arcadeIsGameOver:
          safeJsonBool(json[jsonKeyArcadeIsGameOver], arcadeIsGameOver),
      arcadeRunStartBest: safeJsonInt(
        json[jsonKeyArcadeRunStartBest],
        arcadeRunStartBest,
        min: 0,
        max: 100000000,
      ),
      level: restoredLevel,
      xp: safeJsonInt(json[jsonKeyXp], xp, min: 0, max: 1000000),
      computeTokens: safeJsonInt(
        json[jsonKeyComputeTokens],
        computeTokens,
        min: 0,
        max: FerrisGameConstants.maxAccountTokens,
      ),
      goldenSparks: safeJsonInt(
        json[jsonKeyGoldenSparks],
        goldenSparks,
        min: 0,
        max: FerrisGameConstants.maxAccountSparks,
      ),
      happiness: safeJsonDouble(
        json[jsonKeyHappiness],
        happiness,
        min: FerrisGameConstants.minVitalStat,
        max: FerrisGameConstants.maxVitalStat,
      ),
      energy: safeJsonDouble(
        json[jsonKeyEnergy],
        energy,
        min: FerrisGameConstants.minEnergyVitalStat,
        max: FerrisGameConstants.maxVitalStat,
      ),
      resonance: safeJsonDouble(
        json[jsonKeyResonance],
        resonance,
        min: FerrisGameConstants.minVitalStat,
        max: FerrisGameConstants.maxVitalStat,
      ),
      equippedCosmetics: restoredCosmetics,
      unlockedHats:
          _restoreUnlockedHats(json, restoredLevel, restoredCosmetics.hat),
      unlockedHair:
          _restoreUnlockedHair(json, restoredLevel, restoredCosmetics.hair),
      unlockedAccessories: _restoreUnlockedAccessories(
        json,
        restoredLevel,
        restoredCosmetics.accessory,
      ),
      unlockedShellColors: _restoreUnlockedShellColors(
        json,
        restoredLevel,
        restoredPetCount,
        restoredCosmetics.shellColor,
      ),
      petInteractionsCount: restoredPetCount,
      enabledAutoRules: _restoreAutoRules(json),
      gridTiles: _restoreGridTiles(json),
      packets: _restorePackets(json),
      totalTokensRefined: safeJsonInt(
        json[jsonKeyTotalTokensRefined],
        totalTokensRefined,
        min: 0,
        max: 100000000,
      ),
      totalBugsZapped: safeJsonInt(
        json[jsonKeyTotalBugsZapped],
        totalBugsZapped,
        min: 0,
        max: 100000000,
      ),
      highScoreCatcher: safeJsonInt(
        json[jsonKeyHighScoreCatcher],
        highScoreCatcher,
        min: 0,
        max: 100000000,
      ),
      lastActiveEpochMs: restoredLastActiveEpochMs,
      careDayUtc: safeJsonInt(json[jsonKeyCareDayUtc], careDayUtc, min: 0),
      careActionsTodayCount: safeJsonInt(
        json[jsonKeyCareActionsTodayCount],
        careActionsTodayCount,
        min: 0,
        max: 10000,
      ),
      careReadyAtEpochMs: _restoreCareReadyAtEpochMs(json),
      pocketRpgState: rawPocket is Map
          ? sanitizeJsonEncodableMap(rawPocket)
          : const <String, Object?>{},
      researchLevels: _restoreResearchLevels(json),
    );

    return restored;
  }
}
