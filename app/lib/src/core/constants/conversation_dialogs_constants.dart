import 'package:flutter/material.dart';

import 'layout_constants.dart';
import 'string_constants.dart';
import 'tool_action_constants.dart';

/// Centralized UI keys, semantic labels, formatters, and layout metrics
/// for Conversation Management Dialogs: Details, Export, Rename, and Edit Branch.
@immutable
abstract final class ConversationDialogsConstants {
  // --- Conversation Details Dialog Keys ---
  static const String detailsDialogKey = 'conversation_details_dialog';
  static const String detailsCloseButtonKey =
      'conversation_details_close_button';
  static const String detailsLoadingKey =
      'conversation_details_loading_indicator';
  static const String detailsErrorKey = 'conversation_details_error_message';
  static const String detailsHeaderCardKey = 'conversation_details_header_card';
  static const String detailsTokensSectionKey =
      'conversation_details_tokens_section';
  static const String detailsPerformanceSectionKey =
      'conversation_details_performance_section';
  static const String detailsReadStateSectionKey =
      'conversation_details_read_state_section';
  static const String detailsSubagentsSectionKey =
      'conversation_details_subagents_section';

  /// Key generator for metric tiles inside the conversation details dialog.
  static String detailsMetricTileKey(String label) =>
      'details_metric_${label.toLowerCase().replaceAll(RegExp(r'\s+'), '_')}';

  /// Key generator for subagent row items in the details dialog.
  static String detailsSubagentTileKey(String role) =>
      'details_subagent_${role.toLowerCase().replaceAll(RegExp(r'\s+'), '_')}';

  /// Key generator for header pill tags in the details dialog.
  static String detailsPillKey(String label) =>
      'details_pill_${label.toLowerCase().replaceAll(RegExp(r'[^a-z0-9]'), '_')}';

  // --- Export Dialog Keys ---
  static const String exportDialogKey = 'conversation_export_dialog';
  static const String exportMarkdownCardKey = 'export_format_markdown_card';
  static const String exportTrajectoryCardKey = 'export_format_trajectory_card';
  static const String trajectoryFileExtension = '.flm.jsonl';
  static const String markdownFileExtension = '.md';
  static const String exportFallbackFileStem = 'conversation_export';
  static const String trajectoryHighlightLang = 'json';
  static const String markdownHighlightLang = 'markdown';
  static const String exportPreviewContainerKey = 'export_preview_container';
  static const String exportCancelButtonKey = 'export_cancel_button';
  static const String exportOpenInStudioButtonKey =
      'export_open_in_studio_button';
  static const String exportCopyClipboardButtonKey =
      'export_copy_clipboard_button';
  static const String exportNowButtonKey = 'export_now_button';

  // --- Rename Dialog Keys ---
  static const String renameDialogKey = 'conversation_rename_dialog';
  static const String renameInputFieldKey = 'conversation_rename_input_field';
  static const String renameCancelButtonKey =
      'conversation_rename_cancel_button';
  static const String renameConfirmButtonKey =
      'conversation_rename_confirm_button';

  // --- Edit & Branch Dialog Keys ---
  static const String editBranchDialogKey = 'conversation_edit_branch_dialog';
  static const String editBranchInputFieldKey =
      'conversation_edit_branch_input_field';
  static const String editBranchCancelButtonKey =
      ToolActionConstants.editBranchCancelButtonKey;
  static const String editBranchConfirmButtonKey =
      ToolActionConstants.editBranchConfirmButtonKey;

  // --- Semantic Labels & Descriptions ---
  static const String detailsTitle =
      StudioAndAttachmentStrings.trajectoryDetailsTitle;
  static const String exportTitle = StringConstants.exportConversation;
  static const String renameTitle = StringConstants.renameTitle;
  static const String editBranchTitle = StringConstants.editPromptTitle;
  static const String closeTooltip = StringConstants.close;
  static const String cancelLabel = StringConstants.cancel;
  static const String closeLabel = StringConstants.close;
  static const String renameLabel = StringConstants.renameConversation;
  static const String exportNowLabel =
      StudioAndAttachmentStrings.exportNowAction;
  static const String exportNowCompactLabel =
      StudioAndAttachmentStrings.exportAction;
  static const String openInStudioLabel =
      StudioAndAttachmentStrings.openInStudioAction;
  static const String openInStudioCompactLabel =
      StudioAndAttachmentStrings.openInStudioCompact;
  static const String copyLabel = StudioAndAttachmentStrings.copyAction;
  static const String copiedLabel = StudioAndAttachmentStrings.copiedFeedback;
  static const String editAndBranchLabel = StringConstants.editAndBranch;

  // --- Layout Metrics & Breakpoints ---
  static const double detailsCompactBreakpoint = 560.0;
  static const double detailsDesktopMaxWidth = 520.0;
  static const double exportDesktopMaxWidth = 620.0;
  static const double exportCodePreviewHeightDesktop = 280.0;
  static const double exportCodePreviewHeightCompact = 200.0;
  static const double renameCompactBreakpoint = 480.0;
  static const double renameDialogMaxWidth = 420.0;
  static const double editBranchDialogMaxWidth =
      LayoutConstants.dialogDefaultMaxWidth;

  // --- Details Dialog Spacing, Font Sizes & Opacities ---
  static const double detailsInsetHorizontalCompact = 16.0;
  static const double detailsInsetHorizontalDesktop = 40.0;
  static const double detailsInsetVertical = 24.0;
  static const double detailsTitlePaddingLeft = 20.0;
  static const double detailsTitlePaddingTop = 16.0;
  static const double detailsTitlePaddingRight = 16.0;
  static const double detailsTitlePaddingBottom = 8.0;
  static const double detailsContentPaddingHorizontal = 20.0;
  static const double detailsContentPaddingVertical = 8.0;
  static const double detailsActionsPaddingHorizontal = 16.0;
  static const double detailsActionsPaddingTop = 8.0;
  static const double detailsActionsPaddingBottom = 12.0;
  static const double detailsCloseIconSize = 20.0;
  static const double detailsLoadingVerticalPadding = 40.0;
  static const double detailsErrorVerticalPadding = 20.0;
  static const double detailsHeaderCardPadding = 12.0;
  static const double detailsSectionSpacing = 12.0;
  static const double detailsRowSpacing = 8.0;
  static const double detailsHeaderGap = 6.0;
  static const double detailsWrapRunSpacing = 4.0;
  static const double detailsSubagentHorizontalPadding = 10.0;
  static const double detailsSubagentVerticalPadding = 8.0;
  static const double detailsSubagentIconSize = 16.0;
  static const double detailsSectionIconSize = 14.0;
  static const double detailsPillIconSize = 12.0;
  static const double detailsPillHorizontalPadding = 6.0;
  static const double detailsPillVerticalPadding = 2.0;
  static const double detailsMetricHorizontalPadding = 8.0;
  static const double detailsMetricVerticalPadding = 6.0;
  static const double detailsMetricValueGap = 2.0;
  static const double detailsFontSizeTiny = 10.0;
  static const double detailsFontSizeCaption = 10.5;
  static const double detailsFontSizeMetricValue = 12.0;
  static const double detailsDurationMillisPerSecond = 1000.0;
  static const int detailsDurationFractionDigits = 1;
  static const double alphaSurfaceMedium = 0.4;
  static const double alphaOutlineStrong = 0.5;
  static const double alphaSurfaceSubtle = 0.3;
  static const double alphaSurfaceFaint = 0.25;
  static const double alphaStatusFill = 0.15;

  // --- Details Dialog Metric Labels & Formatters ---
  static const String promptMetricLabel = 'Prompt';
  static const String completionMetricLabel = 'Completion';
  static const String totalMetricLabel = 'Total';
  static const String throughputMetricLabel = 'Throughput';
  static const String ttftMetricLabel = 'TTFT';
  static const String durationMetricLabel = 'Duration';
  static const String zeroDurationText = '0 s';
  static const String statusCompleted = 'completed';
  static const String statusIdle = 'idle';
  static const String statusSuccess = 'success';

  static String formatLoadError(String error) =>
      'Failed to load details: $error';
  static String formatPresetPill(String preset) => 'Preset: $preset';
  static String formatBranchPill(String branch) => 'Branch: $branch';
  static String formatMessagesPill(int count) => '$count messages';
  static String formatTokens(int tokens) => '$tokens tok';
  static String formatThroughput(int tokPerSec) => '$tokPerSec tok/s';
  static String formatLatencyMs(int ms) => '$ms ms';
  static String formatDurationSeconds(double durationMs) => durationMs > 0
      ? '${(durationMs / detailsDurationMillisPerSecond).toStringAsFixed(detailsDurationFractionDigits)} s'
      : zeroDurationText;
}
