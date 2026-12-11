import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/ferris_arcade_constants.dart';
import '../../../core/models/ferris_mood.dart';
import '../../../core/providers/ferris_mood_provider.dart';
import '../../../core/router/app_router.dart';
import '../../../core/router/route_paths.dart';
import '../../../core/utils/platform_utils.dart';
import '../../chat/models/chat_state.dart';
import '../constants/ferris_game_constants.dart';
import '../data/ferris_session_storage.dart';
import '../models/ferris_daily_quests.dart';
import '../models/ferris_game_models.dart';
import '../models/ferris_level_rewards.dart';
import '../models/ferris_logbook.dart';
import '../models/ferris_welcome_back_models.dart';
import '../services/ferris_sound_effects.dart';
import 'ferris_chat_activity_watcher.dart';
import 'ferris_companion_mechanics.dart';
import 'ferris_reef_simulator.dart';
import 'reef_tide_run.dart';

export '../models/ferris_daily_quests.dart';
export '../models/ferris_logbook.dart';
export '../models/ferris_welcome_back_models.dart';
export 'ferris_chat_activity_watcher.dart';

part 'ferris_game_grid_extension.dart';
part 'ferris_game_logbook_extension.dart';
part 'ferris_game_provider_actions.dart';
part 'ferris_game_providers.dart';
part 'ferris_game_quests_extension.dart';
part 'ferris_game_simulation_extension.dart';

/// Wraps [FerrisSessionStorage] so `writeAutosave` cannot overwrite persisted
/// disk saves while initial cold-boot disk hydration is still in flight.
final class _HydrationGatedSessionStorage {
  final FerrisSessionStorage _inner;
  final bool Function() _isHydrationComplete;
  final void Function() _onAutosaveDeferred;

  const _HydrationGatedSessionStorage({
    required FerrisSessionStorage inner,
    required bool Function() isHydrationComplete,
    required void Function() onAutosaveDeferred,
  })  : _inner = inner,
        _isHydrationComplete = isHydrationComplete,
        _onAutosaveDeferred = onAutosaveDeferred;

  String resolveSessionDirectoryPath() => _inner.resolveSessionDirectoryPath();

  void writeAutosave(FerrisGameState state) {
    if (!_isHydrationComplete()) {
      _onAutosaveDeferred();
      return;
    }
    _inner.writeAutosave(state);
  }

  Map<String, Object?>? readAutosave() => _inner.readAutosave();

  Future<Map<String, Object?>?> readAutosaveAsync() =>
      _inner.readAutosaveAsync();

  FerrisSaveSlotSummary saveNamedSlot({
    required String slotId,
    required String displayName,
    required FerrisGameState gameState,
  }) =>
      _inner.saveNamedSlot(
        slotId: slotId,
        displayName: displayName,
        gameState: gameState,
      );

  List<FerrisSaveSlotSummary> listSavedSlots() => _inner.listSavedSlots();

  Future<List<FerrisSaveSlotSummary>> listSavedSlotsAsync() =>
      _inner.listSavedSlotsAsync();

  void deleteSlot(String slotId) => _inner.deleteSlot(slotId);

  bool hasPendingDiskHydration() => _inner.hasPendingDiskHydration();

  void dispose() => _inner.dispose();
}

/// StateNotifier managing the full-screen Ferris Cozy Den,
/// Coral Reef Foundry strategy & automation grid, Tide Dash & Parry Arcade,
/// Style Wardrobe, pause/resume lifecycle, and session storage.
class FerrisGameNotifier extends StateNotifier<FerrisGameState>
    implements ReefFoundryActionHandler {
  final Ref _ref;
  late final _HydrationGatedSessionStorage _storage;
  final FerrisChatActivityWatcher _chatWatcher = FerrisChatActivityWatcher();
  final InactiveChatTracker _inactiveChatTracker = InactiveChatTracker();
  final DateTime Function() _clock;
  Timer? _simulationTimer;
  int _nextPacketId = 200;
  int _nextFallingItemId = 1;
  int? _arcadeRunStartBest;
  bool _arcadeBestCelebrated = false;
  DateTime? _leftGameAt;
  bool _isInitializing = true;
  bool _isDiskHydrationComplete = false;
  bool _hasDeferredAutosave = false;
  bool _hydrationSupersededByExplicitReset = false;
  FerrisSanctuaryTab? _explicitTabBeforeHydration;
  bool? _explicitSoundEnabledBeforeHydration;
  bool _suppressGridPlacementTracking = false;
  bool _suppressBlueprintPlacementTracking = false;
  bool _isHydratingOrResetting = false;
  List<DailyQuest> _dailyQuests = const <DailyQuest>[];
  DailyStreakState _dailyStreak = const DailyStreakState();
  String? _dailyQuestsDate;
  Set<String> _claimedLogbookAchievements = <String>{};
  WelcomeBackReport? _pendingWelcomeReport;

  int get tokensStreamedWhileInactive => _inactiveChatTracker.tokensStreamed;
  int get streamSecondsWhileInactive => _inactiveChatTracker.streamSeconds;
  bool get hasPendingWelcomeReport =>
      _inactiveChatTracker.hasPendingReport || _pendingWelcomeReport != null;
  set hasPendingWelcomeReport(bool value) =>
      _inactiveChatTracker.hasPendingReport = value;
  WelcomeBackReport? get welcomeBackReport => _pendingWelcomeReport;

  void recordStreamingActivityWhileInactive({
    required int tokens,
    required int durationSeconds,
  }) {
    _inactiveChatTracker.record(
      tokens: tokens,
      durationSeconds: durationSeconds,
    );
  }

  static int _countPlayerPlacedGridNodes(
    List<ReefTile> previous,
    List<ReefTile> next,
  ) {
    if (previous.length != next.length || previous.isEmpty) return 0;
    int placed = 0;
    for (int i = 0; i < next.length; i++) {
      if (previous[i].kind == ReefNodeKind.empty &&
          next[i].kind != ReefNodeKind.empty &&
          next[i].kind != ReefNodeKind.coreNest) {
        placed++;
      }
    }
    return placed;
  }

  void _setEphemeralState(FerrisGameState next) {
    state = next;
  }

  void _resetTransientSessionCaches() {
    _dailyQuests = const <DailyQuest>[];
    _dailyStreak = const DailyStreakState();
    _dailyQuestsDate = null;
    _claimedLogbookAchievements = <String>{};
    _pendingWelcomeReport = null;
    _leftGameAt = null;
    _arcadeRunStartBest = null;
    _arcadeBestCelebrated = false;
    _inactiveChatTracker.reset();
  }

  @override
  set state(FerrisGameState value) {
    FerrisGameState nextValue = value;
    if (!_isInitializing &&
        !_suppressGridPlacementTracking &&
        !_suppressBlueprintPlacementTracking) {
      final int newlyPlaced =
          _countPlayerPlacedGridNodes(super.state.gridTiles, value.gridTiles);
      if (newlyPlaced > 0 && newlyPlaced <= 3) {
        final int prevPlaced = safeJsonInt(
          value.pocketRpgState[
              FerrisLogbookConstants.keyReefNodesPlacedByPlayer],
          0,
        );
        final Map<String, Object?> updatedPocket =
            Map<String, Object?>.from(value.pocketRpgState)
              ..[FerrisLogbookConstants.keyReefNodesPlacedByPlayer] =
                  prevPlaced + newlyPlaced;
        nextValue = value.copyWith(pocketRpgState: updatedPocket);
      }
    }
    super.state = nextValue;
    if (!_isInitializing &&
        _suppressGridPlacementTracking &&
        !_isHydratingOrResetting) {
      _isHydratingOrResetting = true;
      try {
        _resetTransientSessionCaches();
        _syncDailyQuestsFromStorage();
        _syncLogbookFromStorage();
        _ensureSimulationTimerRunning();
      } finally {
        _isHydratingOrResetting = false;
      }
    }
  }

  /// Library-private state accessor for extension methods in `ferris_game_provider_actions.dart`.
  FerrisGameState get _currentState => state;
  set _currentState(FerrisGameState next) => state = next;

  @override
  void selectBuildNodeKind(ReefNodeKind kind) {
    if (kind.unlockLevel > _currentState.level) {
      _currentState = _currentState.copyWith(
        statusTickerMessage:
            'Reach Level ${kind.unlockLevel} to unlock ${kind.displayName}!',
      );
      return;
    }
    _currentState = _currentState.copyWith(selectedBuildKind: kind);
    if (!_isInitializing) {
      _storage.writeAutosave(_currentState);
    }
  }

  /// Whether the background Reef Foundry timer is actively running.
  bool get isBackgroundFoundryTimerRunning =>
      _simulationTimer != null && _simulationTimer!.isActive;

  bool get _isTestEnvironment => PlatformUtils.isTestEnvironment;

  FerrisGameNotifier({
    required Ref ref,
    required FerrisSessionStorage storage,
    DateTime Function() clock = DateTime.now,
  })  : _ref = ref,
        _clock = clock,
        super(FerrisGameState(
          gridTiles: FerrisReefSimulator.buildBlueprintGrid(
            FoundryBlueprintPreset.starterPipeline,
          ),
          packets: FerrisReefSimulator.defaultStarterPackets,
          sessionDirectoryPath: storage.resolveSessionDirectoryPath(),
        )) {
    _storage = _HydrationGatedSessionStorage(
      inner: storage,
      isHydrationComplete: () => _isDiskHydrationComplete,
      onAutosaveDeferred: () => _hasDeferredAutosave = true,
    );
    _initializeFromSessionDirectory();
    _setupMascotAndChatListeners();
    _isInitializing = false;
  }

  static List<ReefTile> buildBlueprintGrid(FoundryBlueprintPreset preset) =>
      FerrisReefSimulator.buildBlueprintGrid(preset);

  void _initializeFromSessionDirectory() {
    final Map<String, Object?>? autosave = _storage.readAutosave();
    final List<FerrisSaveSlotSummary> slots = _storage.listSavedSlots();
    if (autosave != null || slots.isNotEmpty) {
      _isDiskHydrationComplete = true;
      _applyHydratedSessionData(autosave: autosave, slots: slots);
    } else if (!_storage.hasPendingDiskHydration()) {
      _isDiskHydrationComplete = true;
      _syncDailyQuestsFromStorage();
      _syncLogbookFromStorage();
    } else {
      _isDiskHydrationComplete = false;
      _syncDailyQuestsFromStorage();
      _syncLogbookFromStorage();
      unawaited(_hydrateFromDiskAsync());
    }
  }

  void _applyHydratedSessionData({
    required Map<String, Object?>? autosave,
    required List<FerrisSaveSlotSummary> slots,
    bool mergeTransientUiFlags = false,
  }) {
    final bool preservedOverlayOpen = state.isOverlayOpen;
    final bool preservedPaused = state.isPaused;
    final bool preservedHasActiveSession = state.hasActiveSession;
    final FerrisOverlayBannerState preservedBanner = state.inferenceBanner;
    FerrisGameState nextState = state.copyWith(
      sessionDirectoryPath: _storage.resolveSessionDirectoryPath(),
      savedSessions: slots,
    );
    if (autosave != null) {
      nextState = nextState.applyPersistentJson(autosave);
    }
    if (mergeTransientUiFlags) {
      nextState = nextState.copyWith(
        isOverlayOpen: preservedOverlayOpen,
        isPaused: preservedPaused,
        hasActiveSession: preservedHasActiveSession || preservedOverlayOpen,
        inferenceBanner: preservedBanner,
        activeTab: _explicitTabBeforeHydration ?? nextState.activeTab,
        soundEnabled:
            _explicitSoundEnabledBeforeHydration ?? nextState.soundEnabled,
      );
    }
    _explicitTabBeforeHydration = null;
    _explicitSoundEnabledBeforeHydration = null;
    _resetTransientSessionCaches();
    _suppressGridPlacementTracking = true;
    _isHydratingOrResetting = true;
    try {
      state = nextState;
      _syncDailyQuestsFromStorage();
      _syncLogbookFromStorage();
    } finally {
      _isHydratingOrResetting = false;
      _suppressGridPlacementTracking = false;
    }
    if (state.isOverlayOpen && state.lastActiveEpochMs > 0) {
      final DateTime now = _clock();
      final int nowMs = now.millisecondsSinceEpoch;
      final int effectiveDeltaMs =
          sanitizeElapsedDelta(nowMs, state.lastActiveEpochMs);
      final bool absenceThresholdMet = effectiveDeltaMs >=
          FerrisWelcomeBackConstants.kWelcomeBackAbsenceThresholdMs;
      final double energyBeforeCatchUp = state.energy;
      final catchUp = applyElapsedTimeYield(nowOverride: now);
      final double actualEnergyRefilled =
          (state.energy - energyBeforeCatchUp).clamp(
        FerrisWelcomeBackConstants.minEnergy,
        FerrisWelcomeBackConstants.maxEnergy,
      );
      if (absenceThresholdMet || hasPendingWelcomeReport) {
        _generateWelcomeBackReport(
          effectiveDeltaMs: effectiveDeltaMs,
          catchUpPearls: catchUp.earnedPearls,
          catchUpSparks: catchUp.earnedSparks,
          energyRefilledOverride: actualEnergyRefilled,
        );
      }
      _syncOverlayStateToMainMascot(isOpen: true, hasSession: true);
      _ensureSimulationTimerRunning();
    }
    if (!state.equippedCosmetics.isDefault) {
      final initialLoadout = state.equippedCosmetics;
      Future.microtask(() {
        if (mounted) _syncCosmeticsToMainMascot(initialLoadout);
      });
    }
  }

  Future<void> _hydrateFromDiskAsync() async {
    final Map<String, Object?>? autosave = await _storage.readAutosaveAsync();
    final List<FerrisSaveSlotSummary> slots =
        await _storage.listSavedSlotsAsync();
    if (!mounted || _hydrationSupersededByExplicitReset) {
      return;
    }
    _isDiskHydrationComplete = true;
    if (autosave == null && slots.isEmpty) {
      if (_hasDeferredAutosave) {
        _hasDeferredAutosave = false;
        _storage.writeAutosave(state);
      }
      return;
    }
    _applyHydratedSessionData(
      autosave: autosave,
      slots: slots,
      mergeTransientUiFlags: true,
    );
    if (_hasDeferredAutosave) {
      _hasDeferredAutosave = false;
      _storage.writeAutosave(state);
    }
  }

  void _setupMascotAndChatListeners() {
    _ref.listen<int>(
      ferrisMoodProvider.select((s) => s.gameLaunchTriggerCount),
      (previous, next) {
        if (next > (previous ?? 0)) {
          if (_ref.read(routerProvider).currentRoute != AppRoute.chat) {
            return;
          }
          if (state.hasActiveSession) {
            resumeGameFromChat();
          } else {
            openFullScreenGame(initialTab: FerrisSanctuaryTab.sanctuary);
          }
        }
      },
    );

    try {
      final initialChat = _ref.read(ferrisObservedChatStateProvider);
      _chatWatcher.seed(initialChat);
      _inactiveChatTracker.seed(initialChat);
      _ref.listen<ChatState>(ferrisObservedChatStateProvider, (_, next) {
        _onChatStateChanged(next);
      });
    } on StateError catch (err, stackTrace) {
      debugPrint(
          '[FerrisGameNotifier] ferrisObservedChatStateProvider listener StateError: $err\n$stackTrace');
    }
  }

  /// Seeds baseline chat counters when [ChatScreen] mounts so pre-existing
  /// history never awards turn-completion rewards or starts celebration timers.
  void seedInitialChatState(ChatState initial) {
    _chatWatcher.seed(initial);
    _inactiveChatTracker.seed(initial);
    if (initial.isStreaming ||
        initial.activeTurnId != null ||
        initial.pendingApproval != null ||
        initial.pendingQuestion != null) {
      switch (_chatWatcher.observe(initial)) {
        case FerrisChatBannerUpdate(:final banner):
          _setEphemeralState(state.copyWith(inferenceBanner: banner));
        case FerrisChatQuiet() || FerrisChatTurnCompleted():
          break;
      }
    }
  }

  void _onChatStateChanged(ChatState next) {
    _inactiveChatTracker.observe(
      next,
      isGameInactive: !state.isOverlayOpen,
      clock: _clock,
    );
    switch (_chatWatcher.observe(next)) {
      case FerrisChatQuiet():
        return;
      case FerrisChatBannerUpdate(:final banner):
        _setEphemeralState(state.copyWith(inferenceBanner: banner));
      case FerrisChatTurnCompleted(:final banner, :final summary):
        _setEphemeralState(state.copyWith(inferenceBanner: banner));
        _awardRewards(
          source: FerrisXpSource.unspecified,
          tokensDelta: 12,
          sparksDelta: 3,
          happinessDelta: 0.10,
          statusMessage: summary,
        );
        _playSound(FerrisSoundCue.chatTurnReady);
        _triggerMascotCelebration(FerrisSecretMode.supernovaOrb);
    }
  }

  void _playSound(FerrisSoundCue cue, {FerrisSoundImpact? impact}) {
    if (!state.isOverlayOpen) {
      return;
    }

    FerrisSoundEffectsService.instance.play(
      cue,
      enabled: state.soundEnabled,
      isTestEnvironment: _isTestEnvironment,
      impactOverride: impact,
    );
  }

  void toggleSoundEffects() {
    final bool nextEnabled = !state.soundEnabled;
    if (!_isDiskHydrationComplete) {
      _explicitSoundEnabledBeforeHydration = nextEnabled;
    }
    state = state.copyWith(
      soundEnabled: nextEnabled,
      statusTickerMessage: nextEnabled
          ? 'Lagoon chimes & gentle bubble sounds enabled!'
          : 'Lagoon sound effects muted.',
    );
    if (nextEnabled) _playSound(FerrisSoundCue.bubblePop);
    _storage.writeAutosave(state);
  }

  void _syncCosmeticsToMainMascot(FerrisCosmeticLoadout loadout) {
    try {
      _ref.read(ferrisMoodProvider.notifier).setCosmetics(loadout);
    } on StateError catch (err, stackTrace) {
      debugPrint(
          '[FerrisGameNotifier] _syncCosmeticsToMainMascot: $err\n$stackTrace');
    }
  }

  void _syncOverlayStateToMainMascot(
      {required bool isOpen, required bool hasSession}) {
    try {
      _ref
          .read(ferrisMoodProvider.notifier)
          .setGameOverlayState(isOpen: isOpen, hasSession: hasSession);
    } on StateError catch (err, stackTrace) {
      debugPrint(
          '[FerrisGameNotifier] _syncOverlayStateToMainMascot StateError: $err\n$stackTrace');
    }
  }

  void _triggerMascotCelebration(FerrisSecretMode secret) {
    if (_isInitializing) {
      Future.microtask(() {
        if (mounted) _triggerMascotCelebration(secret);
      });
      return;
    }
    try {
      final notifier = _ref.read(ferrisMoodProvider.notifier);
      notifier.onResponseArrived();
      if (secret != FerrisSecretMode.none && state.isOverlayOpen) {
        notifier.triggerSecret(secret);
      }
    } on StateError catch (err, stackTrace) {
      debugPrint(
          '[FerrisGameNotifier] _triggerMascotCelebration StateError: $err\n$stackTrace');
    }
  }

  void _stopSimulationTimer() {
    _simulationTimer?.cancel();
    _simulationTimer = null;
  }

  void _ensureSimulationTimerRunning() {
    if (!state.isOverlayOpen ||
        state.isPaused ||
        state.activeTab != FerrisSanctuaryTab.foundry) {
      _stopSimulationTimer();
      return;
    }
    if (_isTestEnvironment) return;
    if (_simulationTimer != null && _simulationTimer!.isActive) return;
    _simulationTimer = Timer.periodic(
      const Duration(milliseconds: FerrisGameConstants.defaultTickIntervalMs),
      (_) {
        if (mounted &&
            state.hasActiveSession &&
            state.isOverlayOpen &&
            !state.isPaused &&
            state.activeTab == FerrisSanctuaryTab.foundry) {
          stepSimulation();
        } else {
          _stopSimulationTimer();
        }
      },
    );
  }

  void openFullScreenGame({
    DateTime? nowOverride,
    FerrisSanctuaryTab? initialTab,
  }) {
    if (!_isDiskHydrationComplete && initialTab != null) {
      _explicitTabBeforeHydration = initialTab;
    }
    final DateTime now = nowOverride ?? _clock();
    final int nowMs = now.millisecondsSinceEpoch;
    final int baselineMs = _leftGameAt?.millisecondsSinceEpoch ??
        (state.lastActiveEpochMs > 0 ? state.lastActiveEpochMs : nowMs);
    final int effectiveDeltaMs = sanitizeElapsedDelta(nowMs, baselineMs);
    final bool absenceThresholdMet = effectiveDeltaMs >=
        FerrisWelcomeBackConstants.kWelcomeBackAbsenceThresholdMs;
    final bool shouldGenerateReport =
        absenceThresholdMet || hasPendingWelcomeReport;

    final double energyBeforeCatchUp = state.energy;
    final catchUp = applyElapsedTimeYield(nowOverride: now);
    final double actualEnergyRefilled =
        (state.energy - energyBeforeCatchUp).clamp(
      FerrisWelcomeBackConstants.minEnergy,
      FerrisWelcomeBackConstants.maxEnergy,
    );

    if (shouldGenerateReport) {
      _generateWelcomeBackReport(
        effectiveDeltaMs: effectiveDeltaMs,
        catchUpPearls: catchUp.earnedPearls,
        catchUpSparks: catchUp.earnedSparks,
        energyRefilledOverride: actualEnergyRefilled,
      );
    }

    state = state.copyWith(
      isOverlayOpen: true,
      isPaused: false,
      hasActiveSession: true,
      activeTab: initialTab ?? state.activeTab,
      lastActiveEpochMs: nowMs,
      statusTickerMessage: catchUp.earnedPearls > 0
          ? 'Welcome back! Reef earned +${catchUp.earnedPearls} Shells${catchUp.earnedSparks > 0 ? ' & +${catchUp.earnedSparks} Sparks' : ''} (${catchUp.pearlsPerMinuteRate}/min)!'
          : 'Welcome to Ferris\'s Lagoon! Connect reef stations to stream warm tide pearls.',
    );
    _syncOverlayStateToMainMascot(isOpen: true, hasSession: true);
    _ensureSimulationTimerRunning();
    _triggerMascotCelebration(FerrisSecretMode.slinkyCascade);
    _storage.writeAutosave(state);
  }

  void pauseAndMinimizeToChat({DateTime? nowOverride}) {
    _stopSimulationTimer();
    final DateTime exitTime = nowOverride ?? _clock();
    applyElapsedTimeYield(nowOverride: exitTime);
    _leftGameAt = exitTime;
    final rates = FerrisReefSimulator.computePearlsPerMinute(
      state.gridTiles,
      moodMultiplier:
          state.effectiveFoundryMultiplier * state.coveDeliveryMultiplier,
    );
    _syncOverlayStateToMainMascot(isOpen: false, hasSession: true);
    state = state.copyWith(
      isOverlayOpen: false,
      isPaused: false,
      hasActiveSession: true,
      lastActiveEpochMs: exitTime.millisecondsSinceEpoch,
      statusTickerMessage:
          '0% CPU Background Mode — Your Reef earns +${rates.pearlsPerMinute.round()} Shells/min while you chat!',
    );
    _storage.writeAutosave(state);
  }

  void togglePauseInGame({DateTime? nowOverride}) {
    final DateTime now = nowOverride ?? _clock();
    final bool nextPaused = !state.isPaused;
    if (nextPaused) {
      _stopSimulationTimer();
      applyElapsedTimeYield(nowOverride: now);
      _leftGameAt = now;
    } else {
      applyElapsedTimeYield(nowOverride: now);
    }
    state = state.copyWith(
      isPaused: nextPaused,
      lastActiveEpochMs: now.millisecondsSinceEpoch,
      statusTickerMessage: nextPaused
          ? 'Simulation paused — 0% CPU used, your reef layout is saved.'
          : 'Simulation resumed!',
    );
    _ensureSimulationTimerRunning();
    _storage.writeAutosave(state);
  }

  void onAppLifecyclePaused({DateTime? nowOverride}) {
    _stopSimulationTimer();
    if (!state.isOverlayOpen) {
      return;
    }
    final DateTime now = nowOverride ?? _clock();
    if (!state.isPaused) {
      applyElapsedTimeYield(nowOverride: now);
      _leftGameAt = now;
      state = state.copyWith(
        isPaused: true,
        lastActiveEpochMs: now.millisecondsSinceEpoch,
        statusTickerMessage:
            'Auto-paused — Your Reef continues earning by elapsed time with 0% CPU.',
      );
      _storage.writeAutosave(state);
    }
  }

  void resumeGameFromChat() => openFullScreenGame();

  void dismissInferenceBanner() => _setEphemeralState(
        state.copyWith(inferenceBanner: const NoInferenceBanner()),
      );

  void selectTab(FerrisSanctuaryTab tab) {
    if (tab == state.activeTab) return;
    if (!_isDiskHydrationComplete) {
      _explicitTabBeforeHydration = tab;
    }
    final DateTime now = _clock();
    if (state.activeTab == FerrisSanctuaryTab.foundry &&
        tab != FerrisSanctuaryTab.foundry) {
      _stopSimulationTimer();
      _leftGameAt = now;
      state = state.copyWith(
        activeTab: tab,
        lastActiveEpochMs: now.millisecondsSinceEpoch,
      );
    } else {
      if (tab == FerrisSanctuaryTab.foundry &&
          state.isOverlayOpen &&
          !state.isPaused) {
        applyElapsedTimeYield(nowOverride: now);
      }
      state = state.copyWith(activeTab: tab);
    }
    _ensureSimulationTimerRunning();
    if (!_isInitializing) {
      _storage.writeAutosave(state);
    }
  }

  void setCompanionPose(FerrisCompanionPose pose) {
    final nextLoadout = state.equippedCosmetics.copyWith(activePose: pose);
    state = state.copyWith(equippedCosmetics: nextLoadout);
    _syncCosmeticsToMainMascot(nextLoadout);
    _storage.writeAutosave(state);
  }

  /// Surfaces low-stamina care feedback in the inline status toast without
  /// spending resources or triggering cooldowns.
  void notifyLowEnergyForAction(FerrisCompanionAction action) {
    state = state.copyWith(
      statusTickerMessage:
          'Low energy for ${action.label} — take a Nap to restore stamina!',
    );
  }

  void performCompanionAction(FerrisCompanionAction action) {
    final int nowMs = _clock().millisecondsSinceEpoch;
    final Duration remaining = state.careCooldownRemaining(action, nowMs);
    if (remaining > Duration.zero) {
      final Map<FerrisCompanionAction, int> clampedCooldowns =
          state.clampFutureCareCooldowns(nowMs);
      state = state.copyWith(
        careReadyAtEpochMs: clampedCooldowns,
        statusTickerMessage:
            '${action.label} ready in ${remaining.inSeconds + 1}s.',
      );
      return;
    }
    if (!state.canPerformCareAction(action)) {
      notifyLowEnergyForAction(action);
      return;
    }
    if (state.computeTokens < action.tokenCost) {
      state = state.copyWith(
          statusTickerMessage:
              'Need ${action.tokenCost} Shells for ${action.label}!');
      return;
    }

    final eval =
        FerrisCompanionMechanics.evaluateCompanionAction(state, action);
    final int todayUtc = nowMs ~/ Duration.millisecondsPerDay;
    final int prevTodayCount =
        state.careDayUtc == todayUtc ? state.careActionsTodayCount : 0;
    final int gatedXp =
        prevTodayCount < FerrisGameConstants.maxDailyCareXpActions
            ? eval.effectiveXp
            : 0;
    final Map<String, Object?> updatedPocket =
        Map<String, Object?>.from(state.pocketRpgState);
    if (action == FerrisCompanionAction.feedRustTreat) {
      final int prevSnacks = safeJsonInt(
        updatedPocket[FerrisLogbookConstants.keySanctuarySnacksFed],
        0,
      );
      updatedPocket[FerrisLogbookConstants.keySanctuarySnacksFed] =
          prevSnacks + 1;
    }
    final double projectedHappy =
        (state.happiness + eval.effectiveHappinessDelta).clamp(
      FerrisGameConstants.minVitalStat,
      FerrisGameConstants.maxVitalStat,
    );
    final int projectedHappyPct = (projectedHappy * 100).round();
    final int prevMaxHappy = safeJsonInt(
      updatedPocket[FerrisLogbookConstants.keySanctuaryMaxHappiness],
      0,
    );
    if (projectedHappyPct > prevMaxHappy) {
      updatedPocket[FerrisLogbookConstants.keySanctuaryMaxHappiness] =
          projectedHappyPct;
    }

    state = state.copyWith(
      petInteractionsCount: eval.nextPetCount,
      unlockedShellColors: eval.nextUnlockedColors,
      equippedCosmetics: eval.nextLoadout,
      pocketRpgState: updatedPocket,
      careReadyAtEpochMs: <FerrisCompanionAction, int>{
        ...state.careReadyAtEpochMs,
        action: nowMs + action.cooldown.inMilliseconds,
      },
      careDayUtc: todayUtc,
      careActionsTodayCount: prevTodayCount + 1,
    );
    _syncCosmeticsToMainMascot(eval.nextLoadout);

    _awardRewards(
      source: FerrisXpSource.dailyCare,
      tokensDelta: -action.tokenCost,
      sparksDelta: action == FerrisCompanionAction.crabRaveParty ? 4 : 2,
      xpDelta: gatedXp,
      happinessDelta: eval.effectiveHappinessDelta,
      energyDelta: eval.effectiveEnergyDelta,
      resonanceDelta: action.resonanceDelta,
      overclockTicks: eval.nextOverclockTicks,
      statusMessage: gatedXp > 0
          ? '${action.label}! Ferris is happy (+$gatedXp XP)'
          : '${action.label}! (Daily care XP cap reached)',
    );
    recordQuestProgress(
      DailyQuestCategory.sanctuary,
      1,
      eventKind: DailyQuestEventKind.sanctuaryCareAction,
    );
    if (action == FerrisCompanionAction.feedRustTreat) {
      recordQuestProgress(
        DailyQuestCategory.sanctuary,
        1,
        eventKind: DailyQuestEventKind.sanctuarySnackFed,
      );
    }
    if (action == FerrisCompanionAction.crabRaveParty ||
        action == FerrisCompanionAction.supernovaHarmony) {
      recordQuestProgress(
        DailyQuestCategory.sanctuary,
        1,
        eventKind: DailyQuestEventKind.sanctuaryRaveOrZoomies,
      );
    }

    _playSound(action == FerrisCompanionAction.crabRaveParty ||
            action == FerrisCompanionAction.supernovaHarmony
        ? FerrisSoundCue.tideSurge
        : FerrisSoundCue.crabPurr);

    try {
      final moodNotifier = _ref.read(ferrisMoodProvider.notifier);
      moodNotifier.setMood(action.targetMood);
      if (action.secretMode != FerrisSecretMode.none &&
          eval.nextPose != FerrisCompanionPose.still) {
        moodNotifier.triggerSecret(action.secretMode);
      }
    } on StateError catch (err, stackTrace) {
      debugPrint(
          '[FerrisGameNotifier] performCompanionAction: $err\n$stackTrace');
    }
  }

  /// Starts a fresh Level 1 game while preserving unlocked wardrobe cosmetics.
  void startNewGame({bool keepUnlockedCosmetics = true}) {
    _hydrationSupersededByExplicitReset = true;
    _isDiskHydrationComplete = true;
    _hasDeferredAutosave = false;
    _resetTransientSessionCaches();
    _suppressGridPlacementTracking = true;
    _isHydratingOrResetting = true;
    try {
      state = FerrisGameState(
        gridTiles: FerrisReefSimulator.buildBlueprintGrid(
            FoundryBlueprintPreset.starterPipeline),
        packets: FerrisReefSimulator.defaultStarterPackets,
        sessionDirectoryPath: state.sessionDirectoryPath,
        isOverlayOpen: state.isOverlayOpen,
        hasActiveSession: state.hasActiveSession || state.isOverlayOpen,
        soundEnabled: state.soundEnabled,
        activeTab: state.activeTab,
        equippedCosmetics: keepUnlockedCosmetics
            ? state.equippedCosmetics
            : const FerrisCosmeticLoadout(),
        unlockedHats: keepUnlockedCosmetics
            ? state.unlockedHats
            : const <FerrisHatVariant>{FerrisHatVariant.none},
        unlockedHair: keepUnlockedCosmetics
            ? state.unlockedHair
            : const <FerrisHairVariant>{FerrisHairVariant.none},
        unlockedAccessories: keepUnlockedCosmetics
            ? state.unlockedAccessories
            : const <FerrisAccessoryVariant>{
                FerrisAccessoryVariant.none,
                FerrisAccessoryVariant.classicChain,
              },
        unlockedShellColors: keepUnlockedCosmetics
            ? state.unlockedShellColors
            : const <FerrisShellColorVariant>{
                FerrisShellColorVariant.classicRust,
              },
        savedSessions: state.savedSessions,
        statusTickerMessage: 'Started a fresh Level 1 Reef Sanctuary!',
      );
      _syncDailyQuestsFromStorage();
      _syncLogbookFromStorage();
    } finally {
      _isHydratingOrResetting = false;
      _suppressGridPlacementTracking = false;
    }
    _syncCosmeticsToMainMascot(state.equippedCosmetics);
    _ensureSimulationTimerRunning();
    _playSound(FerrisSoundCue.bubblePop);
    _storage.writeAutosave(state);
  }

  @override
  void dispose() {
    _simulationTimer?.cancel();
    _simulationTimer = null;
    _storage.dispose();
    super.dispose();
  }
}
