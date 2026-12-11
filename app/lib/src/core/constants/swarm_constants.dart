import 'package:flutter/foundation.dart';

/// Centralized semantic constants, widget keys, layout metrics, and display strings
/// for multi-agent swarm supervision, run tree sheets, child focus views, and budget grant flows.
@immutable
abstract final class SwarmConstants {
  // Widget Keys
  static const String runTreeSheetKey = 'swarm_run_tree_sheet';
  static const String runTreeSearchFieldKey = 'swarm_run_tree_search_field';
  static const String runTreeSearchClearButtonKey =
      'swarm_run_tree_search_clear_button';
  static const String budgetExhaustedBannerKey =
      'swarm_budget_exhausted_banner';
  static const String budgetResolveButtonKey = 'swarm_budget_resolve_button';
  static const String collapsibleTranscriptCardKey =
      'swarm_collapsible_transcript_card';
  static const String childFocusViewKey = 'swarm_child_focus_view';
  static const String childTakeOverButtonKey = 'swarm_child_take_over_button';
  static const String childSteerFieldKey = 'swarm_child_steer_field';
  static const String childSteerSendButtonKey = 'swarm_child_steer_send_button';
  static const String childTranscriptContainerKey =
      'swarm_child_transcript_container';
  static const String budgetGrantDialogKey = 'swarm_budget_grant_dialog';
  static const String budgetTerminateButtonKey =
      'swarm_budget_terminate_button';
  static const String budgetGrantButtonKey = 'swarm_budget_grant_button';
  static const String steerDialogKey = 'swarm_steer_note_dialog';
  static const String steerDialogFieldKey = 'swarm_steer_note_field';
  static const String steerDialogSubmitKey = 'swarm_steer_note_submit_button';

  static String grantBudgetButtonKey(String runId) =>
      'swarm_grant_budget_$runId';
  static String focusChildButtonKey(String runId) => 'swarm_focus_child_$runId';
  static String pauseChildButtonKey(String runId) => 'swarm_pause_child_$runId';
  static String cancelChildButtonKey(String runId) =>
      'swarm_cancel_child_$runId';
  static String steerChildButtonKey(String runId) => 'swarm_steer_child_$runId';

  // System IDs & Defaults
  static const String rootSupervisorId = 'root_supervisor';
  static const int defaultBudgetIncrementTokens = 5000;

  // Labels & Messages
  static const String grantBudget = 'Grant Budget';
  static const String grantBudgetCompact = 'Budget';
  static const String budget = 'Budget';
  static const String steerDialogTitle = 'Steer subagent';
  static const String sendSteerLabel = 'Send';
  static const String filterRunsCompactHint =
      'Filter swarm runs by role, ID, or status...';
  static const String filterRunsUltraCompactHint = 'Filter swarm runs...';
  static const String budgetExhaustedDialogBody =
      'This subagent reached its token budget. Partial output so far:';
  static const String subagentTokenConsumptionLabel =
      'Subagent token consumption';
  static const String runIdPrefix = 'ID: ';

  static String queuedSteeringNotice(String runId) =>
      'Queued steering for agent run $runId';
  static String failedSteeringNotice(String runId, Object error) =>
      'Failed to steer agent run $runId: $error';
  static String tookOverRunNotice(String role) =>
      'Took over from $role and added context to composer';

  static String formatTakeOverHandoff({
    required String role,
    required String runId,
    required String snippet,
  }) {
    final String cleanSnippet = snippet.replaceAll(RegExp(r'\s+'), ' ').trim();
    if (cleanSnippet.isEmpty) {
      return 'Taking over from $role ($runId): ';
    }
    final String clipped = cleanSnippet.length > 140
        ? '${cleanSnippet.substring(0, 140)}…'
        : cleanSnippet;
    return 'Taking over from $role ($runId) — last state: $clipped';
  }

  static String formatTokensAndTools({
    required int tokensUsed,
    required int? tokenBudget,
    required int toolCallsUsed,
    required int? toolCallBudget,
  }) {
    final String tokenPart = tokenBudget != null && tokenBudget > 0
        ? 'Tokens: $tokensUsed / $tokenBudget'
        : 'Tokens: $tokensUsed';
    final String toolPart = toolCallBudget != null && toolCallBudget > 0
        ? 'Tools: $toolCallsUsed / $toolCallBudget'
        : 'Tools: $toolCallsUsed';
    return '$tokenPart  |  $toolPart';
  }

  static String formatTokenConsumptionValue({
    required double ratio,
    required int tokensUsed,
    required int tokenBudget,
  }) =>
      '${(ratio * 100).toStringAsFixed(0)}% ($tokensUsed of $tokenBudget tokens)';

  static String formatTranscriptSubtitle({
    required int totalCostTokens,
    required double tokensPerSecond,
  }) =>
      tokensPerSecond > 0
          ? '$totalCostTokens tokens · ${tokensPerSecond.toStringAsFixed(1)} tok/s'
          : '$totalCostTokens tokens';

  // Layout Metrics & Breakpoints
  static const double headerBreakpoint = 460.0;
  static const double compactButtonsBreakpoint = 420.0;
  static const double ultraCompactBreakpoint = 360.0;
  static const double stackExhaustedBadgesBreakpoint = 360.0;
  static const double stackBadgesBreakpoint = 310.0;
  static const double shortSheetBreakpoint = 180.0;
  static const double actionIconSize = 14.0;
  static const double badgeFontSize = 10.0;
  static const double compactButtonFontSize = 11.0;
  static const double standardButtonFontSize = 12.5;
  static const double snippetFontSize = 11.5;
  static const double indentStep = 16.0;
  static const double compactIndent = 8.0;
  static const double childSheetHeightFraction = 0.75;
}
