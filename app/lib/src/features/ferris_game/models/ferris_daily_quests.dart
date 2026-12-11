import 'package:flutter/material.dart';

import '../constants/ferris_game_constants.dart';
import 'ferris_reef_models.dart';

/// Centralized constants for Daily Quests and consecutive streak progression (`L156.F.1`).
abstract final class FerrisDailyQuestConstants {
  const FerrisDailyQuestConstants._();

  static const int questsPerDay = 3;
  static const int streakBonusMultiplier = 5;
  static const int streakBonusMinDays = 1;
  static const int streakBonusMaxDays = 7;

  // Sparks reward tiers
  static const int rewardSparksTier1 = 15;
  static const int rewardSparksTier2 = 20;
  static const int rewardSparksTier3 = 25;

  // Quest target counts
  static const int targetReefPearls = 15;
  static const int targetReefTideRun = 1;
  static const int targetReefZapBugs = 3;

  static const int targetArcadeCatchTokens =
      FerrisGameConstants.targetArcadeCatchTokens;
  static const int targetArcadeScore = 100;
  static const int targetArcadeCombo = 10;

  static const int targetPocketBattleWin = 2;
  static const int targetPocketCatchWild = 1;
  static const int targetPocketCombatDamage = 3;

  static const int targetSanctuaryCareActions = 4;
  static const int targetSanctuaryFeedTreats = 2;
  static const int targetSanctuaryCrabRave = 1;

  // Dialog and UI labels
  static const String dialogTitle = 'Daily Quests';
  static const String streakBadgePrefix = 'Streak: ';
  static const String streakSingleDaySuffix = ' day';
  static const String streakDaysSuffix = ' days';
  static const String sparksSymbol = '*';
  static const String sparksLabel = 'Sparks';
  static const String flameEmoji = '*';
  static const String checkmarkSymbol = '✓';
  static const String claimButtonLabel = 'Claim';
  static const String claimedLabel = 'Claimed';
  static const String claimBonusLabel = 'Claim Streak Bonus';
  static const String bonusClaimedLabel = 'Streak Bonus Claimed';
  static const String inProgressLabel = 'In Progress';
  static const String dpadHint = 'Enter: Claim · Esc: Close';
  static const String closeButtonLabel = 'Close';
  static const String leftParen = '(';
  static const String rightParen = ')';
  static const String slash = ' / ';
  static const String plusSymbol = '+';
  static const String space = ' ';
  static const String jsonKeyDailyQuestsData = 'daily_quests_data';
  static const String jsonKeyDate = 'date';
  static const String jsonKeyQuests = 'quests';
  static const String jsonKeyStreak = 'streak';
  static const String questCompleteStatusPrefix = 'Quest Complete: ';
  static const String streakBonusStatusPrefix = 'Streak Bonus Claimed! ';
  static const String streakBonusStatusSuffix = '-Day Streak';
}

/// Category of daily quests spanning the four major gameplay pillars (`L156.F.1`).
enum DailyQuestCategory {
  reef(
    id: 'reef',
    displayName: 'Reef',
    tag: '[REEF]',
    color: Color(0xFF0284C7),
    icon: Icons.waves_rounded,
  ),
  arcade(
    id: 'arcade',
    displayName: 'Arcade',
    tag: '[ARCADE]',
    color: Color(0xFFD97706),
    icon: Icons.sports_esports_rounded,
  ),
  pocket(
    id: 'pocket',
    displayName: 'Battle',
    tag: '[BATTLE]',
    color: Color(0xFF059669),
    icon: Icons.shield_rounded,
  ),
  sanctuary(
    id: 'sanctuary',
    displayName: 'Cozy',
    tag: '[COZY]',
    color: Color(0xFF7C3AED),
    icon: Icons.favorite_rounded,
  );

  final String id;
  final String displayName;
  final String tag;
  final Color color;
  final IconData icon;

  const DailyQuestCategory({
    required this.id,
    required this.displayName,
    required this.tag,
    required this.color,
    required this.icon,
  });

  static DailyQuestCategory? fromId(String id) {
    for (final c in DailyQuestCategory.values) {
      if (c.id == id || c.name == id) return c;
    }
    return null;
  }
}

/// Strongly-typed gameplay event kinds matching specific daily quest templates
/// so progress only increments the exact matching quest objective.
enum DailyQuestEventKind {
  reefPearlsRefined('reef_pearls', DailyQuestCategory.reef),
  reefTideRunCompleted('reef_tide_run', DailyQuestCategory.reef),
  reefBugsZapped('reef_zap_bugs', DailyQuestCategory.reef),
  arcadePearlsCaught('arcade_catch_tokens', DailyQuestCategory.arcade),
  arcadeScoreReached(
    'arcade_score',
    DailyQuestCategory.arcade,
    isHighWaterMark: true,
  ),
  arcadeComboReached(
    'arcade_combo',
    DailyQuestCategory.arcade,
    isHighWaterMark: true,
  ),
  pocketBattleWon('pocket_battle_win', DailyQuestCategory.pocket),
  pocketWildCaught('pocket_catch_wild', DailyQuestCategory.pocket),
  pocketSuperEffective('pocket_combat_damage', DailyQuestCategory.pocket),
  sanctuaryCareAction('sanctuary_care_actions', DailyQuestCategory.sanctuary),
  sanctuarySnackFed('sanctuary_feed_treats', DailyQuestCategory.sanctuary),
  sanctuaryRaveOrZoomies('sanctuary_crab_rave', DailyQuestCategory.sanctuary);

  final String templateId;
  final DailyQuestCategory category;
  final bool isHighWaterMark;

  const DailyQuestEventKind(
    this.templateId,
    this.category, {
    this.isHighWaterMark = false,
  });
}

/// Immutable model representing an active daily quest (`L156.F.1`).
@immutable
class DailyQuest {
  final String id;
  final String title;
  final String description;
  final DailyQuestCategory category;
  final int targetCount;
  final int currentCount;
  final int rewardSparks;
  final bool isClaimed;

  const DailyQuest({
    required this.id,
    required this.title,
    required this.description,
    required this.category,
    required this.targetCount,
    this.currentCount = 0,
    required this.rewardSparks,
    this.isClaimed = false,
  });

  bool get isCompleted => currentCount >= targetCount;

  bool get canClaim => isCompleted && !isClaimed;

  double get progressRatio =>
      targetCount > 0 ? (currentCount / targetCount).clamp(0.0, 1.0) : 0.0;

  /// Whether this quest's template matches the strongly-typed [event].
  bool matchesEvent(DailyQuestEventKind event) =>
      category == event.category &&
      (id == event.templateId || id.endsWith('_${event.templateId}'));

  DailyQuest copyWith({
    String? id,
    String? title,
    String? description,
    DailyQuestCategory? category,
    int? targetCount,
    int? currentCount,
    int? rewardSparks,
    bool? isClaimed,
  }) {
    return DailyQuest(
      id: id ?? this.id,
      title: title ?? this.title,
      description: description ?? this.description,
      category: category ?? this.category,
      targetCount: targetCount ?? this.targetCount,
      currentCount: currentCount ?? this.currentCount,
      rewardSparks: rewardSparks ?? this.rewardSparks,
      isClaimed: isClaimed ?? this.isClaimed,
    );
  }

  Map<String, Object?> toJson() => <String, Object?>{
        'id': id,
        'title': title,
        'description': description,
        'category': category.id,
        'targetCount': targetCount,
        'currentCount': currentCount,
        'rewardSparks': rewardSparks,
        'isClaimed': isClaimed,
      };

  factory DailyQuest.fromJson(Map<String, Object?> json) {
    final String catId = safeJsonString(json['category']) ?? '';
    final category =
        DailyQuestCategory.fromId(catId) ?? DailyQuestCategory.reef;
    return DailyQuest(
      id: safeJsonString(json['id']) ?? '',
      title: safeJsonString(json['title']) ?? '',
      description: safeJsonString(json['description']) ?? '',
      category: category,
      targetCount: safeJsonInt(json['targetCount'], 1, min: 1, max: 1000000),
      currentCount: safeJsonInt(json['currentCount'], 0, min: 0, max: 1000000),
      rewardSparks: safeJsonInt(
        json['rewardSparks'],
        FerrisDailyQuestConstants.rewardSparksTier1,
        min: 0,
        max: 1000000,
      ),
      isClaimed: safeJsonBool(json['isClaimed'], false),
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is DailyQuest &&
          runtimeType == other.runtimeType &&
          id == other.id &&
          title == other.title &&
          description == other.description &&
          category == other.category &&
          targetCount == other.targetCount &&
          currentCount == other.currentCount &&
          rewardSparks == other.rewardSparks &&
          isClaimed == other.isClaimed;

  @override
  int get hashCode => Object.hash(
        id,
        title,
        description,
        category,
        targetCount,
        currentCount,
        rewardSparks,
        isClaimed,
      );
}

/// State tracking consecutive daily play streaks and daily bonus eligibility (`L156.F.1`).
@immutable
class DailyStreakState {
  final int streakDays;
  final String lastActiveDate;
  final bool isBonusClaimedToday;

  const DailyStreakState({
    this.streakDays = 1,
    this.lastActiveDate = '',
    this.isBonusClaimedToday = false,
  });

  int get streakBonusSparks =>
      FerrisDailyQuestConstants.streakBonusMultiplier *
      streakDays.clamp(
        FerrisDailyQuestConstants.streakBonusMinDays,
        FerrisDailyQuestConstants.streakBonusMaxDays,
      );

  bool get canClaimBonus => !isBonusClaimedToday;

  DailyStreakState claimBonus() => copyWith(isBonusClaimedToday: true);

  /// Advances streak state for a target date according to consecutive calendar rules:
  /// - Initial/empty date: begins day 1 streak.
  /// - Same date: preserves existing streak and bonus claim status.
  /// - Consecutive date (1 calendar day): increments streak, resets bonus claim status.
  /// - Skipped date (>1 calendar day): resets streak to 1, resets bonus claim status.
  DailyStreakState advanceToDate(DateTime date) {
    final String todayStr = DailyQuestGenerator.formatDate(date);
    if (lastActiveDate.isEmpty) {
      return DailyStreakState(
        streakDays: 1,
        lastActiveDate: todayStr,
        isBonusClaimedToday: false,
      );
    }
    if (lastActiveDate == todayStr) {
      return this;
    }

    final lastDate = DateTime.tryParse(lastActiveDate);
    if (lastDate == null) {
      return DailyStreakState(
        streakDays: 1,
        lastActiveDate: todayStr,
        isBonusClaimedToday: false,
      );
    }

    final lastCal = DateTime.utc(lastDate.year, lastDate.month, lastDate.day);
    final todayCal = DateTime.utc(date.year, date.month, date.day);
    final diffDays = todayCal.difference(lastCal).inDays;

    if (diffDays == 1) {
      return DailyStreakState(
        streakDays: streakDays + 1,
        lastActiveDate: todayStr,
        isBonusClaimedToday: false,
      );
    } else if (diffDays > 1) {
      return DailyStreakState(
        streakDays: 1,
        lastActiveDate: todayStr,
        isBonusClaimedToday: false,
      );
    } else {
      return this;
    }
  }

  DailyStreakState copyWith({
    int? streakDays,
    String? lastActiveDate,
    bool? isBonusClaimedToday,
  }) {
    return DailyStreakState(
      streakDays: streakDays ?? this.streakDays,
      lastActiveDate: lastActiveDate ?? this.lastActiveDate,
      isBonusClaimedToday: isBonusClaimedToday ?? this.isBonusClaimedToday,
    );
  }

  Map<String, Object?> toJson() => <String, Object?>{
        'streakDays': streakDays,
        'lastActiveDate': lastActiveDate,
        'isBonusClaimedToday': isBonusClaimedToday,
      };

  factory DailyStreakState.fromJson(Map<String, Object?> json) {
    return DailyStreakState(
      streakDays: safeJsonInt(json['streakDays'], 1, min: 1, max: 100000),
      lastActiveDate: safeJsonString(json['lastActiveDate']) ?? '',
      isBonusClaimedToday: safeJsonBool(json['isBonusClaimedToday'], false),
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is DailyStreakState &&
          runtimeType == other.runtimeType &&
          streakDays == other.streakDays &&
          lastActiveDate == other.lastActiveDate &&
          isBonusClaimedToday == other.isBonusClaimedToday;

  @override
  int get hashCode => Object.hash(
        streakDays,
        lastActiveDate,
        isBonusClaimedToday,
      );
}

/// Template from which date-seeded daily quests are instantiated (`L156.F.1`).
@immutable
class DailyQuestTemplate {
  final String templateId;
  final String title;
  final String description;
  final DailyQuestCategory category;
  final int targetCount;
  final int rewardSparks;

  const DailyQuestTemplate({
    required this.templateId,
    required this.title,
    required this.description,
    required this.category,
    required this.targetCount,
    required this.rewardSparks,
  });

  DailyQuest toQuest(String dateStr) {
    return DailyQuest(
      id: '${dateStr}_$templateId',
      title: title,
      description: description,
      category: category,
      targetCount: targetCount,
      currentCount: 0,
      rewardSparks: rewardSparks,
      isClaimed: false,
    );
  }
}

/// Catalog of pre-configured daily quest templates across all gameplay domains (`L156.F.1`).
abstract final class DailyQuestCatalog {
  const DailyQuestCatalog._();

  static const List<DailyQuestTemplate> reefTemplates = <DailyQuestTemplate>[
    DailyQuestTemplate(
      templateId: 'reef_pearls',
      title: 'Reef Pearl Harvest',
      description:
          'Refine and deliver 15 pearls to Ferris Cove in Reef Foundry.',
      category: DailyQuestCategory.reef,
      targetCount: FerrisDailyQuestConstants.targetReefPearls,
      rewardSparks: FerrisDailyQuestConstants.rewardSparksTier1,
    ),
    DailyQuestTemplate(
      templateId: 'reef_tide_run',
      title: 'Tide Run Expedition',
      description:
          'Complete a Reef Tide Run expedition and brave the currents.',
      category: DailyQuestCategory.reef,
      targetCount: FerrisDailyQuestConstants.targetReefTideRun,
      rewardSparks: FerrisDailyQuestConstants.rewardSparksTier2,
    ),
    DailyQuestTemplate(
      templateId: 'reef_zap_bugs',
      title: 'Anemone Defense Patrol',
      description: 'Sweep 3 stray sea urchins with Anemone stations.',
      category: DailyQuestCategory.reef,
      targetCount: FerrisDailyQuestConstants.targetReefZapBugs,
      rewardSparks: FerrisDailyQuestConstants.rewardSparksTier3,
    ),
  ];

  static const List<DailyQuestTemplate> arcadeTemplates = <DailyQuestTemplate>[
    DailyQuestTemplate(
      templateId: 'arcade_catch_tokens',
      title: 'Arcade Pearl Catch',
      description: 'Catch 20 falling pearls or shells in Tide Dash & Parry.',
      category: DailyQuestCategory.arcade,
      targetCount: FerrisDailyQuestConstants.targetArcadeCatchTokens,
      rewardSparks: FerrisDailyQuestConstants.rewardSparksTier1,
    ),
    DailyQuestTemplate(
      templateId: 'arcade_score',
      title: 'Arcade High Roller',
      description: 'Score 100 points in a single Tide Dash & Parry run.',
      category: DailyQuestCategory.arcade,
      targetCount: FerrisDailyQuestConstants.targetArcadeScore,
      rewardSparks: FerrisDailyQuestConstants.rewardSparksTier2,
    ),
    DailyQuestTemplate(
      templateId: 'arcade_combo',
      title: 'Tide Fever Master',
      description:
          'Chain a 10× combo in Arcade without taking an urchin sting.',
      category: DailyQuestCategory.arcade,
      targetCount: FerrisDailyQuestConstants.targetArcadeCombo,
      rewardSparks: FerrisDailyQuestConstants.rewardSparksTier3,
    ),
  ];

  static const List<DailyQuestTemplate> pocketTemplates = <DailyQuestTemplate>[
    DailyQuestTemplate(
      templateId: 'pocket_battle_win',
      title: 'Battle Arena Victory',
      description: 'Win 2 battles against wild crabs or tidepool trainers.',
      category: DailyQuestCategory.pocket,
      targetCount: FerrisDailyQuestConstants.targetPocketBattleWin,
      rewardSparks: FerrisDailyQuestConstants.rewardSparksTier2,
    ),
    DailyQuestTemplate(
      templateId: 'pocket_catch_wild',
      title: 'Wild Crab Capture',
      description: 'Successfully capture a wild crab in a Crab Pod.',
      category: DailyQuestCategory.pocket,
      targetCount: FerrisDailyQuestConstants.targetPocketCatchWild,
      rewardSparks: FerrisDailyQuestConstants.rewardSparksTier3,
    ),
    DailyQuestTemplate(
      templateId: 'pocket_combat_damage',
      title: 'Arena Power Strike',
      description: 'Land 3 super-effective strikes in Battle.',
      category: DailyQuestCategory.pocket,
      targetCount: FerrisDailyQuestConstants.targetPocketCombatDamage,
      rewardSparks: FerrisDailyQuestConstants.rewardSparksTier1,
    ),
  ];

  static const List<DailyQuestTemplate> sanctuaryTemplates =
      <DailyQuestTemplate>[
    DailyQuestTemplate(
      templateId: 'sanctuary_care_actions',
      title: 'Cozy Den Caretaker',
      description: 'Perform 4 care actions for Ferris in Cozy Den.',
      category: DailyQuestCategory.sanctuary,
      targetCount: FerrisDailyQuestConstants.targetSanctuaryCareActions,
      rewardSparks: FerrisDailyQuestConstants.rewardSparksTier1,
    ),
    DailyQuestTemplate(
      templateId: 'sanctuary_feed_treats',
      title: 'Kelp Snack Feast',
      description:
          'Feed Ferris 2 Kelp Snacks in Cozy Den to boost Mood and Bond.',
      category: DailyQuestCategory.sanctuary,
      targetCount: FerrisDailyQuestConstants.targetSanctuaryFeedTreats,
      rewardSparks: FerrisDailyQuestConstants.rewardSparksTier2,
    ),
    DailyQuestTemplate(
      templateId: 'sanctuary_crab_rave',
      title: 'Cozy Den Rave',
      description: 'Trigger a Rave or Zoomies session in Cozy Den.',
      category: DailyQuestCategory.sanctuary,
      targetCount: FerrisDailyQuestConstants.targetSanctuaryCrabRave,
      rewardSparks: FerrisDailyQuestConstants.rewardSparksTier3,
    ),
  ];

  static List<DailyQuestTemplate> templatesForCategory(
      DailyQuestCategory category) {
    return switch (category) {
      DailyQuestCategory.reef => reefTemplates,
      DailyQuestCategory.arcade => arcadeTemplates,
      DailyQuestCategory.pocket => pocketTemplates,
      DailyQuestCategory.sanctuary => sanctuaryTemplates,
    };
  }
}

/// 32-bit linear congruential generator with Murmur3 hash mixing for seed dispersion.
class _DailyRng {
  int _state;

  _DailyRng(int seed) : _state = _mix32(seed & 0xFFFFFFFF);

  static int _mix32(int z) {
    int v = z;
    v = ((v ^ (v >> 16)) * 0x45d9f3b) & 0xFFFFFFFF;
    v = ((v ^ (v >> 16)) * 0x45d9f3b) & 0xFFFFFFFF;
    v = (v ^ (v >> 16)) & 0xFFFFFFFF;
    return v;
  }

  int nextInt(int max) {
    if (max <= 1) return 0;
    _state = ((_state * 1664525) + 1013904223) & 0xFFFFFFFF;
    final int value = _state % max;
    return value.abs();
  }
}

/// Deterministic, date-seeded generator creating exactly 3 distinct quests per calendar day (`L156.F.1`).
abstract final class DailyQuestGenerator {
  const DailyQuestGenerator._();

  /// Formats a [DateTime] into a standard `YYYY-MM-DD` string.
  static String formatDate(DateTime date) {
    final y = date.year.toString().padLeft(4, '0');
    final m = date.month.toString().padLeft(2, '0');
    final d = date.day.toString().padLeft(2, '0');
    return '$y-$m-$d';
  }

  /// Calculates a deterministic integer seed from a [DateTime]'s calendar date.
  static int dateSeed(DateTime date) {
    return (date.year * 10000) + (date.month * 100) + date.day;
  }

  /// Generates exactly 3 quests for [date] picked from distinct game categories.
  static List<DailyQuest> generateForDate(DateTime date) {
    final dateStr = formatDate(date);
    final rng = _DailyRng(dateSeed(date));

    // Fisher-Yates partial shuffle to pick exactly 3 distinct categories
    final availableCategories =
        List<DailyQuestCategory>.of(DailyQuestCategory.values);
    for (int i = 0; i < FerrisDailyQuestConstants.questsPerDay; i++) {
      final swapIdx = i + rng.nextInt(availableCategories.length - i);
      final temp = availableCategories[i];
      availableCategories[i] = availableCategories[swapIdx];
      availableCategories[swapIdx] = temp;
    }
    final chosenCategories = availableCategories.sublist(
      0,
      FerrisDailyQuestConstants.questsPerDay,
    );

    // For each distinct category, select 1 template from its pool
    final quests = <DailyQuest>[];
    for (final category in chosenCategories) {
      final pool = DailyQuestCatalog.templatesForCategory(category);
      final templateIdx = rng.nextInt(pool.length);
      quests.add(pool[templateIdx].toQuest(dateStr));
    }
    return List<DailyQuest>.unmodifiable(quests);
  }
}
