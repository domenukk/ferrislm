import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../models/ferris_cosmetics.dart';
import '../models/ferris_mood.dart';

export '../models/ferris_cosmetics.dart';

/// Immutable state container for the interactive Ferris mascot.
@immutable
class FerrisMascotState {
  /// Current emotional and animation mood of Ferris.
  final FerrisMood mood;

  /// Active secret easter-egg animation mode (if any).
  final FerrisSecretMode secretMode;

  /// Monotonically increasing counter incremented on each user keystroke
  /// to trigger immediate claw tippy-tap impulses and catenary chain waves.
  final int keystrokeCounter;

  /// Monotonically increasing counter incremented when the user taps Ferris.
  final int chainPlayCombo;

  /// Whether Ferris has been tapped enough times to remain in a sustained
  /// happy state for an extended period.
  final bool isSustainedHappy;

  /// Equipped unlockable cosmetics (Hat, Hair, Accessory) worn by Ferris
  /// across both the companion sanctuary and the main chat interface.
  final FerrisCosmeticLoadout cosmetics;

  /// Monotonically increasing counter incremented whenever the user taps
  /// Ferris 5 times in quick succession to launch the full-screen game.
  final int gameLaunchTriggerCount;

  /// Whether the full-screen Ferris Sanctuary & Reef Foundry overlay is open.
  final bool isGameOverlayOpen;

  /// Whether a Reef Foundry session is running in the background after leaving the game.
  final bool hasBackgroundGameSession;

  const FerrisMascotState({
    this.mood = FerrisMood.idle,
    this.secretMode = FerrisSecretMode.none,
    this.keystrokeCounter = 0,
    this.chainPlayCombo = 0,
    this.isSustainedHappy = false,
    this.cosmetics = const FerrisCosmeticLoadout(),
    this.gameLaunchTriggerCount = 0,
    this.isGameOverlayOpen = false,
    this.hasBackgroundGameSession = false,
  });

  FerrisMascotState copyWith({
    FerrisMood? mood,
    FerrisSecretMode? secretMode,
    int? keystrokeCounter,
    int? chainPlayCombo,
    bool? isSustainedHappy,
    FerrisCosmeticLoadout? cosmetics,
    int? gameLaunchTriggerCount,
    bool? isGameOverlayOpen,
    bool? hasBackgroundGameSession,
  }) {
    return FerrisMascotState(
      mood: mood ?? this.mood,
      secretMode: secretMode ?? this.secretMode,
      keystrokeCounter: keystrokeCounter ?? this.keystrokeCounter,
      chainPlayCombo: chainPlayCombo ?? this.chainPlayCombo,
      isSustainedHappy: isSustainedHappy ?? this.isSustainedHappy,
      cosmetics: cosmetics ?? this.cosmetics,
      gameLaunchTriggerCount:
          gameLaunchTriggerCount ?? this.gameLaunchTriggerCount,
      isGameOverlayOpen: isGameOverlayOpen ?? this.isGameOverlayOpen,
      hasBackgroundGameSession:
          hasBackgroundGameSession ?? this.hasBackgroundGameSession,
    );
  }

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) return true;
    return other is FerrisMascotState &&
        other.mood == mood &&
        other.secretMode == secretMode &&
        other.keystrokeCounter == keystrokeCounter &&
        other.chainPlayCombo == chainPlayCombo &&
        other.isSustainedHappy == isSustainedHappy &&
        other.cosmetics == cosmetics &&
        other.gameLaunchTriggerCount == gameLaunchTriggerCount &&
        other.isGameOverlayOpen == isGameOverlayOpen &&
        other.hasBackgroundGameSession == hasBackgroundGameSession;
  }

  @override
  int get hashCode => Object.hash(
        mood,
        secretMode,
        keystrokeCounter,
        chainPlayCombo,
        isSustainedHappy,
        cosmetics,
        gameLaunchTriggerCount,
        isGameOverlayOpen,
        hasBackgroundGameSession,
      );
}

/// Reactive state notifier managing Ferris's mood transitions, physics impulses,
/// and secret easter-egg triggers.
class FerrisMoodNotifier extends StateNotifier<FerrisMascotState> {
  Timer? _cooldownTimer;
  Timer? _secretTimer;

  /// Timestamp of the last typing mood reaction to enforce calm cadence.
  DateTime? _lastReactionTime;

  /// Draft length at the last typing mood reaction.
  int _lastReactionLength = 0;

  /// Timestamp of the last interactive tap to track consecutive tap streaks.
  DateTime? _lastTapTime;

  /// Number of taps accumulated within the current tap streak window.
  int _tapStreakCount = 0;

  /// Timestamp of the last quick tap for the 5-tap full-screen game launch.
  DateTime? _lastQuickGameTapTime;

  /// Number of rapid taps within [quickGameTapWindow].
  int _quickGameTapCount = 0;

  /// Minimum cooldown between ordinary typing reactions so Ferris never spams.
  static const Duration minReactionInterval = Duration(milliseconds: 3800);

  /// Minimum character growth required for a milestone reaction.
  static const int milestoneCharStep = 28;

  /// Duration after a good-time typing reaction before Ferris returns to idle.
  static const Duration typingCooldownDuration = Duration(milliseconds: 1350);

  /// Duration of celebratory cheer when a response arrives or on a single tap.
  static const Duration responseCelebrationDuration = Duration(
    milliseconds: 3200,
  );

  /// Number of taps required within [tapStreakResetWindow] for Ferris to
  /// remain in a sustained happy state for [sustainedHappyDuration].
  static const int sustainedHappyTapThreshold = 3;

  /// Number of quick taps required to launch the full-screen Ferris game.
  static const int quickGameLaunchTapThreshold = 5;

  /// Time window within which 5 quick taps launch the full-screen Ferris game.
  static const Duration quickGameTapWindow = Duration(milliseconds: 2400);

  /// Time window within which consecutive taps accumulate toward [sustainedHappyTapThreshold].
  static const Duration tapStreakResetWindow = Duration(seconds: 6);

  /// Extended duration Ferris stays extra happy after being tapped enough times.
  static const Duration sustainedHappyDuration = Duration(seconds: 30);

  FerrisMoodNotifier() : super(const FerrisMascotState());

  /// Evaluates whether the current composer draft represents a "good time"
  /// for Ferris to perk up with a joyful reaction rather than reacting on
  /// every single keystroke.
  bool _isGoodTimeForReaction(String draft) {
    final trimmed = draft.trimRight();
    if (trimmed.isEmpty) {
      _lastReactionLength = 0;
      return false;
    }

    final now = DateTime.now();
    final bool cooldownElapsed = _lastReactionTime == null ||
        now.difference(_lastReactionTime!) >= minReactionInterval;

    // 1. Expressive punctuation ('?' or '!') triggers a reaction if at least 1.5s elapsed
    if (draft.endsWith('?') || draft.endsWith('!')) {
      final bool shortCooldownElapsed = _lastReactionTime == null ||
          now.difference(_lastReactionTime!) >=
              const Duration(milliseconds: 1500);
      if (shortCooldownElapsed && draft.length != _lastReactionLength) {
        return true;
      }
    }

    // 2. Sentence completion ('. ') or meaningful thought milestone on word boundary
    if (cooldownElapsed) {
      final int charsSinceLast = (draft.length - _lastReactionLength).abs();
      if (draft.endsWith('. ') && charsSinceLast >= 12) {
        return true;
      }
      if (draft.endsWith(' ') && charsSinceLast >= milestoneCharStep) {
        return true;
      }
    }

    return false;
  }

  /// Called on keystrokes in the ChatComposer.
  /// Checks for secret easter-egg keywords ('orb', 'glow', 'supernova',
  /// 'rave', 'party', 'crab', 'slinky') and only triggers typing animations
  /// at good times (punctuation, sentence completions, or thought milestones).
  void onUserKeystroke([String? currentDraft]) {
    FerrisSecretMode nextSecret = state.secretMode;
    bool secretDetected = false;

    if (currentDraft != null) {
      final lower = currentDraft.toLowerCase();
      if (lower.endsWith('orb') ||
          lower.endsWith('glow') ||
          lower.endsWith('supernova') ||
          lower.endsWith('plasma')) {
        nextSecret = FerrisSecretMode.supernovaOrb;
        secretDetected = true;
        _scheduleSecretReset(nextSecret.durationSeconds);
      } else if ((lower.endsWith('rave') ||
              lower.endsWith('party') ||
              lower.endsWith('dance')) &&
          state.cosmetics.activePose != FerrisCompanionPose.still) {
        nextSecret = FerrisSecretMode.crabRave;
        secretDetected = true;
        _scheduleSecretReset(nextSecret.durationSeconds);
      } else if (lower.endsWith('slinky') || lower.endsWith('juggle')) {
        nextSecret = FerrisSecretMode.slinkyCascade;
        secretDetected = true;
        _scheduleSecretReset(nextSecret.durationSeconds);
      }
    }

    // If currentDraft is provided (live composer typing) and neither a secret
    // keyword nor a "good time" milestone was reached, leave Ferris calmly idle!
    final bool shouldReact = currentDraft == null ||
        secretDetected ||
        _isGoodTimeForReaction(currentDraft);

    if (!shouldReact) {
      return;
    }

    _cooldownTimer?.cancel();
    _lastReactionTime = DateTime.now();
    if (currentDraft != null) {
      _lastReactionLength = currentDraft.length;
    }

    final nextMood = (nextSecret == FerrisSecretMode.supernovaOrb)
        ? FerrisMood.secretOrb
        : FerrisMood.typing;

    state = state.copyWith(
      mood: nextMood,
      secretMode: nextSecret,
      keystrokeCounter: state.keystrokeCounter + 1,
    );

    _cooldownTimer = Timer(typingCooldownDuration, () {
      if (mounted &&
          (state.mood == FerrisMood.typing ||
              state.mood == FerrisMood.secretOrb)) {
        state = state.copyWith(
          mood: state.isSustainedHappy
              ? FerrisMood.responseArrived
              : FerrisMood.idle,
        );
      }
    });
  }

  void _scheduleSecretReset(double seconds) {
    _secretTimer?.cancel();
    _secretTimer = Timer(Duration(milliseconds: (seconds * 1000).round()), () {
      if (mounted) {
        state = state.copyWith(secretMode: FerrisSecretMode.none);
      }
    });
  }

  /// Triggers a specific secret easter-egg animation!
  void triggerSecret(FerrisSecretMode secret) {
    _secretTimer?.cancel();
    state = state.copyWith(
      secretMode: secret,
      chainPlayCombo: state.chainPlayCombo + 1,
      keystrokeCounter: state.keystrokeCounter + 1,
    );
    if (secret != FerrisSecretMode.none) {
      _scheduleSecretReset(secret.durationSeconds);
    }
  }

  /// Called when prompt submission or reasoning trace begins.
  void onThinkingStarted() {
    _cooldownTimer?.cancel();
    if (state.mood != FerrisMood.thinking || state.isSustainedHappy) {
      state =
          state.copyWith(mood: FerrisMood.thinking, isSustainedHappy: false);
    }
  }

  /// Called when streaming tokens start arriving.
  void onStreamingStarted() {
    _cooldownTimer?.cancel();
    if (state.mood != FerrisMood.streaming) {
      state = state.copyWith(
        mood: FerrisMood.streaming,
        isSustainedHappy: false,
      );
    }
  }

  /// Called when a model response finishes arriving!
  void onResponseArrived() {
    _cooldownTimer?.cancel();
    final Duration holdDuration = state.isSustainedHappy
        ? sustainedHappyDuration
        : responseCelebrationDuration;
    state = state.copyWith(
      mood: FerrisMood.responseArrived,
      chainPlayCombo: state.chainPlayCombo + 1,
    );
    _cooldownTimer = Timer(holdDuration, () {
      if (mounted && state.mood == FerrisMood.responseArrived) {
        _tapStreakCount = 0;
        state = state.copyWith(
          mood: FerrisMood.idle,
          isSustainedHappy: false,
        );
      }
    });
  }

  /// Called when a tool execution requests user permission approval.
  void onToolApprovalRequested() {
    _cooldownTimer?.cancel();
    state = state.copyWith(
      mood: FerrisMood.toolApproval,
      isSustainedHappy: false,
    );
  }

  /// Called when the user taps directly on the Ferris mascot widget.
  /// Cycles through fun secret easter eggs: Supernova Orb -> Slinky Cascade -> Crab Rave,
  /// and if tapped enough times ([sustainedHappyTapThreshold]+), keeps Ferris in a
  /// sustained happy state for [sustainedHappyDuration].
  void triggerInteractivePlay() {
    _cooldownTimer?.cancel();
    final now = DateTime.now();
    if (_lastTapTime == null ||
        (now.difference(_lastTapTime!) > tapStreakResetWindow &&
            !state.isSustainedHappy)) {
      _tapStreakCount = 1;
    } else {
      _tapStreakCount += 1;
    }
    _lastTapTime = now;

    if (_lastQuickGameTapTime == null ||
        now.difference(_lastQuickGameTapTime!) > quickGameTapWindow) {
      _quickGameTapCount = 1;
    } else {
      _quickGameTapCount += 1;
    }
    _lastQuickGameTapTime = now;

    int nextGameLaunchCount = state.gameLaunchTriggerCount;
    if (_quickGameTapCount >= quickGameLaunchTapThreshold) {
      _quickGameTapCount = 0;
      nextGameLaunchCount += 1;
    }

    final bool reachedSustainedHappy =
        state.isSustainedHappy || _tapStreakCount >= sustainedHappyTapThreshold;

    final nextCombo = state.chainPlayCombo + 1;
    final FerrisSecretMode chosenSecret;
    if (state.cosmetics.activePose == FerrisCompanionPose.still) {
      chosenSecret = FerrisSecretMode.none;
    } else {
      switch (nextCombo % 3) {
        case 1:
          chosenSecret = FerrisSecretMode.supernovaOrb;
        case 2:
          chosenSecret = FerrisSecretMode.slinkyCascade;
        default:
          chosenSecret = FerrisSecretMode.crabRave;
      }
    }

    state = state.copyWith(
      mood: FerrisMood.responseArrived,
      secretMode: chosenSecret,
      chainPlayCombo: nextCombo,
      keystrokeCounter: state.keystrokeCounter + 1,
      isSustainedHappy: reachedSustainedHappy,
      gameLaunchTriggerCount: nextGameLaunchCount,
    );
    _scheduleSecretReset(1.1);

    final Duration happyHoldDuration = reachedSustainedHappy
        ? sustainedHappyDuration
        : responseCelebrationDuration;
    _cooldownTimer = Timer(happyHoldDuration, () {
      if (mounted) {
        _tapStreakCount = 0;
        state = state.copyWith(
          mood: FerrisMood.idle,
          isSustainedHappy: false,
        );
      }
    });
  }

  /// Updates the equipped cosmetic loadout worn by Ferris across chat and games.
  void setCosmetics(FerrisCosmeticLoadout cosmetics) {
    state = state.copyWith(cosmetics: cosmetics);
  }

  /// Synchronizes the full-screen game overlay state so animations can stop when leaving the game.
  void setGameOverlayState({required bool isOpen, required bool hasSession}) {
    if (!isOpen) {
      _cooldownTimer?.cancel();
      _secretTimer?.cancel();
    }
    state = state.copyWith(
      isGameOverlayOpen: isOpen,
      hasBackgroundGameSession: hasSession,
      secretMode: isOpen ? state.secretMode : FerrisSecretMode.none,
    );
  }

  /// Explicitly sets the mascot mood.
  void setMood(FerrisMood mood) {
    _cooldownTimer?.cancel();
    state = state.copyWith(mood: mood, isSustainedHappy: false);
  }

  /// Alias for triggerInteractivePlay matching test conventions.
  void onMascotTapped() => triggerInteractivePlay();

  /// Alias for triggerSecret matching test conventions.
  void triggerSecretMode(FerrisSecretMode mode) => triggerSecret(mode);

  @override
  void dispose() {
    _cooldownTimer?.cancel();
    _secretTimer?.cancel();
    super.dispose();
  }
}

/// Global Riverpod provider for the interactive Ferris mascot state.
final ferrisMoodProvider =
    StateNotifierProvider<FerrisMoodNotifier, FerrisMascotState>((ref) {
  return FerrisMoodNotifier();
});
