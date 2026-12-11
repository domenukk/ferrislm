import 'package:flutter/material.dart';

/// Centralized layout metrics, keys, labels, and tooltips for the
/// full-screen Ferris Game Portal overlay, HUD, and Inference notification banners.
@immutable
abstract final class FerrisGamePortalConstants {
  const FerrisGamePortalConstants._();

  // Layout & Breakpoints
  static const double topBarHeight = 48.0;
  static const double bottomNavBarHeight = 52.0;
  static const double inferenceStreamingBarHeight = 32.0;
  static const double inferenceCompletedBarMinHeight = 42.0;
  static const double inferenceAttentionBarMinHeight = 42.0;
  static const double levelUpBannerMinHeight = 46.0;
  static const double compactMobileWidthBreakpoint = 460.0;
  static const double compactInferenceHeaderBreakpoint = 480.0;
  static const double touchControlsBreakpoint = 600.0;
  static const double compactFoundryToastBreakpoint = 620.0;
  static const double toastTopCompactOffset = 62.0;
  static const double toastTopCompactFoundryOffset = 128.0;
  static const double toastTopExpandedOffset = 58.0;

  // Dimensions
  static const double avatarSize = 26.0;
  static const double tabIndicatorWidth = 24.0;
  static const double tabIndicatorHeight = 2.5;
  static const double levelProgressBarHeight = 5.0;
  static const double levelProgressBarWidthCompact = 32.0;
  static const double levelProgressBarWidthStandard = 48.0;
  static const double compactBtnMinSize = 36.0;
  static const int feedbackToastDurationMs = 2800;

  // Widget Keys
  static const String fullScreenOverlayKey = 'ferris_game_fullscreen_overlay';
  static const String resumeFromChatPillKey = 'ferris_game_resume_chat_pill';
  static const String inferenceStreamingPillKey =
      'ferris_game_inference_streaming_pill';
  static const String inferenceFinishedBannerKey =
      'ferris_game_inference_finished_banner';
  static const String inferenceFinishedReturnButtonKey =
      'ferris_game_inference_return_button';
  static const String inferenceAttentionBannerKey =
      'ferris_game_inference_attention_banner';
  static const String levelUpBannerKey = 'ferris_level_up_banner';
  static const String levelUpDismissButtonKey =
      'ferris_level_up_dismiss_button';
  static const String feedbackToastKey = 'ferris_game_feedback_toast';
  static const String closeAndPauseButtonKey = 'ferris_game_close_pause_button';
  static const String newGameButtonKey = 'ferris_new_game_button';
  static const String togglePauseButtonKey = 'ferris_game_toggle_pause_button';
  static const String researchLabButtonKey = 'ferris_research_lab_button';
  static const String vaultButtonKey = 'ferris_style_open_vault_button';
  static const String hudShellsCounterKey = 'hud_shells_counter';
  static const String hudSparksCounterKey = 'hud_sparks_counter';
  static const String toggleSoundButtonKey = 'ferris_game_toggle_sound_button';
  static const String dailyQuestsButtonKey = 'ferris_daily_quests_button';
  static const String logbookButtonKey = 'ferris_logbook_button';
  static const String welcomeBackButtonKey = 'ferris_welcome_back_button';
  static const String confirmNewGameButtonKey =
      'ferris_new_game_confirm_button';
  static const String cancelNewGameButtonKey = 'ferris_new_game_cancel_button';

  // Labels & Strings
  static const String backToChatTooltip = 'Back to Chat';
  static const String newGameTooltip = 'Start a new reef (N)';
  static const String pauseTooltip = 'Pause simulation (P)';
  static const String resumeTooltip = 'Resume simulation (P)';
  static const String researchLabTooltip = 'Reef Research Lab';
  static const String vaultTooltip = 'Save Vault & Reset';
  static const String dailyQuestsTooltip = 'Daily Quests & Streak (Q)';
  static const String logbookTooltip = 'Logbook Achievements (L)';
  static const String welcomeBackTooltip = 'Offline Harvest Summary';
  static const String newGameTitle = 'Start a new reef?';
  static const String newGameBody =
      'Levels, Shells, and stations reset. Unlocked cosmetics stay.';
  static const String newGameCancel = 'Keep playing';
  static const String newGameConfirm = 'Start over';
  static const String shellsLabel = 'Shells';
  static const String shellsTooltip =
      'Shells — shared currency earned & spent across Reef, Battle Mart, Cozy Den, and Style';
  static const String sparksLabel = 'Sparks';
  static const String sparksTooltip =
      'Sparks — meta currency for permanent Reef Research (Tap to open Research Lab)';
  static const String moodLabel = 'Mood';
  static const String happyBoostLabel = '2×';
  static const String moodTooltip =
      'Ferris Mood — keep ≥75% in Cozy Den for 2× Reef production & +20% Battle Crit/Catch rate!';
  static const String soundMuteTooltip = 'Mute sound effects';
  static const String soundEnableTooltip = 'Enable sound effects';
  static const String viewInferenceActionLabel = 'View';
  static const String answerInferenceActionLabel = 'Answer';
  static const String openInferenceActionLabel = 'Open';
  static const String claimRewardLabel = 'Claim';

  // Bottom Navigation Short Labels
  static const String tabCozyLabel = 'Cozy';
  static const String tabReefLabel = 'Reef';
  static const String tabArcadeLabel = 'Arcade';
  static const String tabBattleLabel = 'Battle';
  static const String tabStyleLabel = 'Style';
}
