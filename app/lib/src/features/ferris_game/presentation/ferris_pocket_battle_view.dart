import 'dart:async';
import 'dart:convert';
import 'dart:math' as math;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import '../../../core/constants/pocket_battle_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/widgets/animated_ferris_mascot.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../providers/ferris_game_provider.dart';
import '../services/ferris_sound_effects.dart';
import 'ferris_multiverse_svg_painter.dart';
import 'ferris_pocket_battle_ai_engine.dart';
import 'ferris_pocket_bottom_bar.dart';
import 'ferris_pocket_combat_calculator.dart';
import 'ferris_pocket_evolution_widgets.dart';
import 'ferris_pocket_postgame_models.dart';
import 'ferris_pocket_screens.dart';
import 'ferris_pocket_starter_modal.dart';
export '../../../core/constants/pocket_battle_constants.dart';
export 'ferris_multiverse_svg_painter.dart';
export 'ferris_pocket_battle_ai_engine.dart';
export 'ferris_pocket_combat_calculator.dart';
export 'ferris_pocket_evolution_widgets.dart';

part 'ferris_pocket_battle_animator.dart';
part 'ferris_pocket_battle_combat_engine.dart';
part 'ferris_pocket_battle_command_bar.dart';
part 'ferris_pocket_battle_enemy_turn.dart';
part 'ferris_pocket_battle_navigation.dart';
part 'ferris_pocket_battle_overlays.dart';
part 'ferris_pocket_battle_shop_and_capture.dart';
part 'ferris_pocket_battle_state_and_encounters.dart';
part 'ferris_pocket_battle_view_parts.dart';
part 'ferris_pocket_battle_widgets.dart';

class FerrisPocketBattleView extends ConsumerStatefulWidget {
  const FerrisPocketBattleView({super.key, this.random});
  final math.Random? random;
  @override
  ConsumerState<FerrisPocketBattleView> createState() =>
      _FerrisPocketBattleViewState();
}

class _FerrisPocketBattleViewState extends ConsumerState<FerrisPocketBattleView>
    with TickerProviderStateMixin {
  late final AnimationController _lcdAnimController;
  late final AnimationController _attackFxController;
  final FocusNode _focusNode = FocusNode();
  bool _isTestEnv = false;
  PocketBattleScreenMode _modeVal = PocketBattleScreenMode.wildExplore;
  PocketBattleScreenMode get _mode => _modeVal;
  set _mode(PocketBattleScreenMode value) {
    if (_modeVal != value) {
      _modeVal = value;
      _activeLevelUp = null;
      _activeEvolution = null;
      _inMoveMenu = false;
      _inBagMenu = false;
      _isTypeChartOpen = false;
    }
  }

  bool _hasChosenStarter = false;
  bool _inMoveMenu = false;
  bool _inBagMenu = false;
  int _cursorIndex = 0;
  bool _isStartMenuOpen = false;
  int _startMenuCursorIndex = 0;
  int _dexSubTabIndex = 0;
  int _specsSubTabIndex = 0;
  bool _isTypeChartOpen = false;
  bool _showMapOverlay = false;
  // Player progression, Crabdex, Evolution stages & Spec Tree state
  int _shellBucks = PocketJourneyConstants.initialShellBucks;
  int _crabPods = PocketJourneyConstants.initialCrabPods;
  int _fieldPotions = PocketJourneyConstants.initialFieldPotions;
  int _specPoints = PocketJourneyConstants.initialSpecPoints;
  double _permAtkBonus = 0.0;
  double _permDefBonus = 0.0;
  double _catchBonus = 0.0;
  static const int maxElementalMasteryRank = 5;
  static const int elementalMasteryCostSp = 1;
  static const int elementalMasteryBonusPctPerRank = 5;
  static const int chestRespawnCooldownSteps = 12;

  double _battleAtkBuff = 0.0;
  int _elementalMasteryRank = 0;
  final Map<MultiverseSpecialtyType, int> _elementalMasteryRanks =
      <MultiverseSpecialtyType, int>{};
  final Set<PocketHeldGearItem> _ownedHeldGear = <PocketHeldGearItem>{};
  final Map<MultiverseFerrisId, PocketHeldGearItem> _equippedHeldGear =
      <MultiverseFerrisId, PocketHeldGearItem>{};
  final Set<MultiverseFerrisId> _seenRoster = <MultiverseFerrisId>{
    MultiverseFerrisId.primeFerris,
  };
  final Set<MultiverseFerrisId> _caughtRoster = <MultiverseFerrisId>{
    MultiverseFerrisId.primeFerris,
  };
  final List<MultiverseFerrisId> _activeParty = <MultiverseFerrisId>[
    MultiverseFerrisId.primeFerris,
  ];
  int _activeLeadIdx = 0;
  MultiverseFerrisId _selectedDexSpecies = MultiverseFerrisId.primeFerris;
  bool _isStarterModalOpen = false;
  final GlobalKey<FerrisPocketStarterModalState> _starterModalKey =
      GlobalKey<FerrisPocketStarterModalState>();
  final Map<MultiverseFerrisId, int> _partyHp = <MultiverseFerrisId, int>{};
  final Map<MultiverseFerrisId, int> _evolutionStages =
      <MultiverseFerrisId, int>{};
  final Map<MultiverseFerrisId, int> _creatureLevels =
      <MultiverseFerrisId, int>{};
  final Map<MultiverseFerrisId, int> _creatureXp = <MultiverseFerrisId, int>{};
  final Set<PocketSpecNodeId> _unlockedSpecs = <PocketSpecNodeId>{};
  final Set<String> _defeatedTrainerIds = <String>{};
  final Set<String> _defeatedRivalIds = <String>{};
  final Set<MultiverseFerrisId> _shinyCaughtSpecies = <MultiverseFerrisId>{};
  final Set<CrabdexMilestoneTier> _claimedMilestones = <CrabdexMilestoneTier>{};
  OverworldRouteRival? _activeRouteRival;
  bool _isRematchBattle = false;
  int? _pendingSecondBeatPlayerMoveIdx;
  PocketBattleTurnPhase _turnPhase = PocketBattleTurnPhase.idle;
  PocketLevelUpStats? _activeLevelUp;
  PocketEvolutionEvent? _activeEvolution;
  final List<PocketLevelUpStats> _pendingLevelUps = <PocketLevelUpStats>[];
  final List<PocketEvolutionEvent> _pendingEvolutions =
      <PocketEvolutionEvent>[];
  Timer? _turnSequenceTimer;
  // Per-battle instance state (never top-level globals)
  math.Random get _rng => widget.random ?? PocketBattleStateRegistry.random;
  MultiverseFerrisId? _lastActivePlayerSpecies;
  bool _aiHasSwitchedThisBattle = false;
  bool _borrowAmuletConsumedThisBattle = false;
  bool _aegisDropGuardConsumedThisBattle = false;
  double _enemyBattleAtkBuff = 0.0;
  int _battleTurnCount = 0;
  String? _lastEnemyMoveName;
  String? _lastPlayerBeatSummary;
  String? _lastEnemyBeatSummary;
  bool _isCurrentWildShiny = false;
  int _wildEncounterCounter = 0;
  int _lastAiSwapTurn = -1;
  final List<int> _trainerPartyHp = <int>[];
  final List<int> _trainerPartyMaxHp = <int>[];
  // Current encounter (Wild or Gym / Top 4) & Live Arena FX
  bool _isWildEncounter = true;
  int _trainerIndex = -1;
  int _trainerCrabIndex = 0;
  MultiverseFerrisId _enemySpecies = MultiverseFerrisId.unsafeFerris;
  int _enemyHp = 0;
  int _enemyMaxHp = 88;
  int _enemyLevel = 5;
  int _enemyEvolutionStage = 1;
  double _overdriveCharge = 0.0;
  double _attackFxProgress = 0.0;
  bool _attackFromPlayer = true;
  MoveAnimStyle _activeAnimStyle = MoveAnimStyle.rustClawSlash;
  bool _podCaptureActive = false;
  bool _awaitingNextMoveChoice = false;
  bool _isCombatEngaged = false;
  int _gymsDefeated = 0;
  double _screenShakeIntensity = 0.0;
  final List<PocketCombatFloater> _combatFloaters = <PocketCombatFloater>[];
  bool _isPodWobbling = false;
  bool _podWobbleSuccess = false;
  String? _combatPopupText;
  String _battleLog = 'Walk into Tall Kelp to battle & catch, or visit Gym #1!';
  // Wild Reef exploration 7x4 grid coordinates
  int _wildPlayerX = PocketJourneyConstants.initialPlayerX;
  int _wildPlayerY = PocketJourneyConstants.initialPlayerY;
  int _wildFacingX = 0;
  int _wildFacingY = 1;
  int _stepCount = 0;
  int? _lastChestClaimedStep;
  bool _isSyncingPocketState = false;
  String _lastObservedPocketFingerprint = '';
  @override
  void initState() {
    super.initState();
    _isTestEnv =
        WidgetsBinding.instance.runtimeType.toString().contains('Test');
    _lcdAnimController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 2200),
    );
    _attackFxController = AnimationController(
      vsync: this,
      duration: PocketBattleAnimationConstants.attackFxDuration,
    )..addListener(() {
        if (!mounted) return;
        setState(() {
          _attackFxProgress = _attackFxController.value;
        });
      });
    _attackFxController.addStatusListener((AnimationStatus status) {
      if (status == AnimationStatus.completed && mounted) {
        setState(() {
          _attackFxProgress = 0.0;
        });
      }
    });
    if (!_isTestEnv || AnimatedFerrisMascot.debugForceAnimationInTests) {
      _lcdAnimController.repeat();
    } else {
      _lcdAnimController.value = 0.35;
    }
    final Map<String, Object?> initialPocket =
        ref.read(ferrisGameProvider).pocketRpgState;
    _resetAndHydratePocketState(initialPocket);
    _lastObservedPocketFingerprint = _pocketRpgFingerprint(initialPocket);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted && !_isStarterModalOpen) _focusNode.requestFocus();
    });
  }

  @override
  void dispose() {
    _turnSequenceTimer?.cancel();
    _focusNode.dispose();
    _attackFxController.dispose();
    _lcdAnimController.dispose();
    super.dispose();
  }

  void _mutate(VoidCallback fn) {
    setState(fn);
    _syncPocketState();
  }

  void _update(VoidCallback fn) => setState(fn);

  static const FerrisSoundCue _pocketSelectBeep = FerrisSoundCue.bubblePop;
  void _playSelectBeep() => _playCue(_pocketSelectBeep);

  void _playCue(FerrisSoundCue cue) {
    final bool soundOn = ref.read(ferrisGameProvider).soundEnabled;
    FerrisSoundEffectsService.instance.play(
      cue,
      enabled: soundOn,
      isTestEnvironment: _isTestEnv,
    );
  }

  int _stageFor(MultiverseFerrisId id) =>
      (_evolutionStages[id] ?? 1).clamp(1, 3);
  int _levelFor(MultiverseFerrisId id) =>
      (_creatureLevels[id] ?? 5).clamp(1, 99);
  int _xpFor(MultiverseFerrisId id) => (_creatureXp[id] ?? 0).clamp(0, 99999);
  double _xpRatioFor(MultiverseFerrisId id) {
    final int lv = _levelFor(id);
    final int need = id.xpForNextLevel(lv);
    return (_xpFor(id) / math.max(1, need)).clamp(0.0, 1.0);
  }

  bool get _inActiveBattle => !_awaitingNextMoveChoice && _enemyHp > 0;
  bool get _isLockedInTrainerBattle => _inActiveBattle && !_isWildEncounter;
  int get _atkUpgradeSteps => BattleShopItemKind.simdOverclockChip
      .completedStepsForBonus(_permAtkBonus);
  int get _defUpgradeSteps =>
      BattleShopItemKind.zeroCostPlating.completedStepsForBonus(_permDefBonus);
  bool _hasHeldGear(MultiverseFerrisId species, PocketHeldGearItem gear) =>
      _equippedHeldGear[species] == gear;
  double get _startingOverdriveForLead =>
      _hasHeldGear(_leadFerris, PocketHeldGearItem.overdriveBattery)
          ? PocketHeldGearItem.overdriveStartFraction
          : 0.0;
  int _masteryRankFor(MultiverseSpecialtyType type) =>
      math.max(_elementalMasteryRank, _elementalMasteryRanks[type] ?? 0);

  int get _partyAverageLevel {
    if (_activeParty.isEmpty) return PocketJourneyConstants.starterLevel;
    final int total =
        _activeParty.fold<int>(0, (sum, id) => sum + _levelFor(id));
    return (total / _activeParty.length).round();
  }

  int _maxHpFor(MultiverseFerrisId id) {
    final int stage = _stageFor(id);
    final int cLv = _levelFor(id);
    final double aegisBonus =
        _unlockedSpecs.contains(PocketSpecNodeId.aegisCarapace) ? 0.25 : 0.0;
    final int base = id.baseHp + (cLv * 6) + (stage - 1) * 18;
    final double safeDef = _permDefBonus.isFinite ? _permDefBonus : 0.0;
    return math.max(1, (base * (1.0 + safeDef + aegisBonus)).round());
  }

  int _currentHpFor(MultiverseFerrisId id) =>
      (_partyHp[id] ?? _maxHpFor(id)).clamp(0, _maxHpFor(id));
  int get _livingPartyCount =>
      _activeParty.where((id) => _currentHpFor(id) > 0).length;

  void _resetAllPartyHp() {
    for (final s in MultiverseFerrisId.values) {
      _partyHp[s] = _maxHpFor(s);
    }
  }

  MultiverseFerrisId get _leadFerris => _activeParty.isEmpty
      ? MultiverseFerrisId.primeFerris
      : _activeParty[_activeLeadIdx.clamp(0, _activeParty.length - 1)];
  List<MultiverseMove> get _leadMoves => _leadFerris.movesForStage(
        _stageFor(_leadFerris),
        hasUltimateSpec:
            _unlockedSpecs.contains(PocketSpecNodeId.strikerUltimateAwaken),
      );

  @override
  Widget build(BuildContext context) {
    ref.listen<Map<String, Object?>>(
      ferrisGameProvider.select((FerrisGameState s) => s.pocketRpgState),
      (Map<String, Object?>? previous, Map<String, Object?> next) {
        if (_isSyncingPocketState) return;
        final String nextFingerprint = _pocketRpgFingerprint(next);
        if (nextFingerprint == _lastObservedPocketFingerprint) return;
        _lastObservedPocketFingerprint = nextFingerprint;
        if (!mounted) return;
        setState(() {
          _resetAndHydratePocketState(next);
        });
      },
    );
    final FerrisGameThemePalette palette = FerrisGameThemePalette.of(context);
    return ColoredBox(
      color: palette.scaffoldBg,
      child: Focus(
        focusNode: _focusNode,
        autofocus: true,
        onKeyEvent: _handleKeyEvent,
        child: LayoutBuilder(
          builder: (context, constraints) {
            final bool isLandscape = constraints.maxWidth >= 700.0 &&
                constraints.maxWidth >= constraints.maxHeight;
            return PocketBattleConsoleShell(
              isLandscape: isLandscape,
              lcdScreen: _buildLcdWithOverlays(isLandscape),
              onDirection: _onDpadDirection,
              onSelect: _onPressSelect,
              onStart: _onPressStart,
              onPressA: _onPressA,
              onPressB: _onPressB,
            );
          },
        ),
      ),
    );
  }
}
