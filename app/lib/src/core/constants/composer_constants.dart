import 'package:flutter/material.dart';

import 'layout_constants.dart';
import 'string_constants.dart';
import 'tool_action_constants.dart';

/// Centralized UI keys, semantic labels, formatters, and layout metrics for the Chat Composer suite.
@immutable
abstract final class ComposerConstants {
  // --- Widget Keys ---
  static const String composerKey = 'chat_composer';
  static const String textFieldKey = 'chat_composer_text_field';
  static const String swipeAreaKey = 'composer_swipe_area';
  static const String submitButtonKey =
      ComposerAndCardActionConstants.composerSendMultimodalButtonKey;
  static const String stopButtonKey =
      ComposerAndCardActionConstants.composerStopButtonKey;
  static const String pauseResumeButtonKey = 'composer_pause_resume_button';
  static const String queueButtonKey =
      ComposerAndCardActionConstants.composerQueueNextButtonKey;
  static const String attachButtonKey = 'composer_attach_file_button';
  static const String voiceButtonKey = 'composer_voice_input_button';
  static const String slashButtonKey = 'composer_quick_slash_button';
  static const String leadingActionsKey = 'composer_leading_actions';
  static const String unfoldChevronKey =
      StudioAndAttachmentStrings.composerUnfoldActionsButtonKey;
  static const String foldChevronKey =
      StudioAndAttachmentStrings.composerFoldActionsButtonKey;
  static const String toolbarKey = 'composer_toolbar';
  static const String modelPickerPillKey =
      ComposerAndCardActionConstants.composerModelPickerPillKey;
  static const String thinkingModePillKey =
      ComposerAndCardActionConstants.composerThinkingModePillKey;
  static const String thinkingPillUnsupportedKey = 'thinking_pill_unsupported';
  static const String thinkingPillCapsUnavailableKey =
      'thinking_pill_caps_unavailable';
  static const String thinkingPillCapsLoadingKey = 'thinking_pill_caps_loading';
  static const String ttsSpeakingPillKey = 'composer_tts_speaking_pill';
  static const String ttsStopButtonKey =
      ComposerAndCardActionConstants.composerTtsSpeakingStopKey;
  static const String promptHistoryPillKey =
      ComposerAndCardActionConstants.composerPromptHistoryPillKey;
  static const String contextBudgetBarKey = 'composer_context_budget_bar';
  static const String queuePillBarKey = 'composer_queue_pill_bar';
  static const String attachmentTrayKey = 'composer_attachment_tray';
  static const String inlineShellPillKey =
      ComposerAndCardActionConstants.composerInlineShellPillKey;
  static const String inlineShellExitButtonKey =
      'composer_inline_shell_exit_button';
  static const String speechToTextBannerKey =
      ComposerAndCardActionConstants.composerSttNoticeBannerKey;
  static const String errorBannerKey =
      ComposerAndCardActionConstants.composerErrorBannerKey;
  static const String sendEnsembleGestureWrapperKey =
      'composer_send_ensemble_gesture_wrapper';

  /// Key generator for line comment pills in the attachment tray.
  static String lineCommentPillKey(String id) => 'composer_line_comment_$id';

  /// Key generator for ensemble dispatch preset menu items.
  static String ensemblePresetKey(String name) => 'ensemble_preset_$name';

  // --- Semantic Labels & Descriptions ---
  static const String placeholderDefault = StringConstants.composerPlaceholder;
  static const String placeholderMobile =
      StringConstants.composerPlaceholderMobile;
  static const String sendTooltip = 'Send message';
  static const String queueTooltip = 'Queue message';
  static const String stopTooltip = 'Stop generating';
  static const String pauseTurnTooltip = 'Pause generation';
  static const String resumeTurnTooltip = 'Resume generation';
  static const String attachTooltip = 'Attach files, images, or audio';
  static const String voiceTooltip = 'Voice input';
  static const String voiceRecordingTooltip = 'Stop recording';
  static const String slashTooltip = 'Browse slash commands (/)';
  static const String chevronExpandTooltip = 'Show actions';
  static const String chevronCollapseTooltip = 'Hide actions';
  static const String historyTooltip = 'Prompt history';
  static const String shellModeLabel = 'Shell Mode';
  static const String shellModeExitTooltip = 'Exit shell mode';
  static const String ttsSpeakingLabel = 'Speaking…';
  static const String ttsStopTooltip = 'Stop reading aloud';

  // --- Layout Metrics & Styling ---
  static const double capsuleRadius = LayoutConstants.radiusCapsule;
  static const double capsuleBorderWidth = 1.0;
  static const double capsuleBorderOpacityFocused = 0.28;
  static const double capsuleBorderOpacityUnfocusedDark = 0.10;
  static const double capsuleBorderOpacityUnfocusedLight = 0.14;
  static const double capsuleFillAlphaDark = 0.72;
  static const double capsuleShadowBlurRadius = 18.0;
  static const double capsuleShadowSpreadRadius = 1.0;
  static const Offset capsuleShadowOffset = Offset(0.0, 4.0);
  static const double chevronButtonWidth = 28.0;
  static const double chevronIconSize = 20.0;
  static const double slashBadgeSize = 26.0;
  static const double slashGlyphFontSize = 15.0;
  static const double slashBadgeBgAlpha = 0.55;
  static const double minInputTouchTarget = LayoutConstants.minTouchTargetSize;
  static const double verticalSwipeThreshold = 18.0;
  static const double verticalSwipeVelocityThreshold = 140.0;
  static const Duration leadingActionsAnimationDuration =
      Duration(milliseconds: 200);

  // Model Picker Responsive Breakpoints
  static const double modelPickerUltraNarrowBreakpoint = 360.0;
  static const double modelPickerCompactBreakpoint = 480.0;
  static const double modelPickerUltraNarrowTextMaxWidth = 148.0;
  static const double modelPickerCompactTextMaxWidth = 186.0;
  static const double modelPickerStandardTextMaxWidth = 220.0;
  static const double modelPickerPopupMenuMinWidth = 220.0;
  static const double modelPickerPopupMenuMaxWidth = 360.0;

  /// Mirrors `flm-web::backend::DEFAULT_WEB_MAX_CONTEXT_LENGTH` (`4096`): web models
  /// with context strictly above this floor expose on-demand browser tools.
  static const int webOnDemandToolsContextFloorTokens = 4096;
}
