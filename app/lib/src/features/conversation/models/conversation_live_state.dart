import 'dart:convert';

import 'package:flutter/material.dart';

/// Shared constants for the conversation overview rail, live state indicators,
/// pending decision badges, and unread indicators (`L95.A`, `L95.D`, `L95.E`).
abstract final class ConversationOverviewConstants {
  static const int millisecondsPerSecond = 1000;
  static const double liveSpinnerSize = 16.0;
  static const double liveSpinnerStrokeWidth = 2.0;
  static const double badgeHorizontalPadding = 6.0;
  static const double badgeVerticalPadding = 2.0;
  static const double badgeBorderRadius = 8.0;
  static const String jumpToChatLabel = 'Open';
  static const String dismissAlertLabel = 'Dismiss';
  static const String archiveConversation = 'Archive conversation';
  static const String unarchiveConversation = 'Unarchive conversation';
  static const String markAsRead = 'Mark as read';
  static const String markAsUnread = 'Mark as unread';
  static const String detailsAndMetrics = 'Details & Metrics';
  static const String loadMoreChats = 'Load more chats';
  static const String backToActive = 'Back to Active';
  static const String archivedPrefix = 'Archived (';
  static const String conversationOptionsTooltip = 'Conversation options';

  // --- Canonical Default Values ---
  static const String defaultConversationTitle = 'New Conversation';
  static const String defaultBranchId = 'b_1';
  static const String defaultDetailsBranchId = 'main';
  static const String defaultPresetId = 'default';
  static const String defaultSubagentRole = 'Subagent';
  static const String defaultSubagentStatus = 'unknown';

  // --- JSON Field Keys ---
  static const String keyTuple0 = '0';
  static const String keyField0 = 'field0';
  static const String keyId = 'id';
  static const String keyTitle = 'title';
  static const String keyCreatedAt = 'created_at';
  static const String keyUpdatedAt = 'updated_at';
  static const String keyLastActivityAtMs = 'last_activity_at_ms';
  static const String keyMessageCount = 'message_count';
  static const String keyActiveBranch = 'active_branch';
  static const String keyPreset = 'preset';
  static const String keyIsPinned = 'is_pinned';
  static const String keyIsArchived = 'is_archived';
  static const String keyUnreadTurnCount = 'unread_turn_count';
  static const String keyLastReadAtMs = 'last_read_at_ms';
  static const String keyLastReadMessageId = 'last_read_message_id';
  static const String keyTotalPromptTokens = 'total_prompt_tokens';
  static const String keyTotalCompletionTokens = 'total_completion_tokens';
  static const String keyTotalTokens = 'total_tokens';
  static const String keyTokensPerSecond = 'tokens_per_second';
  static const String keyTtftMs = 'ttft_ms';
  static const String keyTotalDurationMs = 'total_duration_ms';
  static const String keyTotalToolCalls = 'total_tool_calls';
  static const String keyLastMessagePreview = 'last_message_preview';
  static const String keyUnreadBadge = 'unread_badge';
  static const String keyLiveState = 'live_state';
  static const String keyState = 'state';
  static const String keyDecision = 'decision';
  static const String keyKind = 'kind';
  static const String keyRiskSummary = 'risk_summary';
  static const String keyToolName = 'tool_name';
  static const String keyPrompt = 'prompt';
  static const String keyReason = 'reason';
  static const String keySubagentsRunning = 'subagents_running';
  static const String keyActiveTools = 'active_tools';
  static const String keyErrorPreview = 'error_preview';
  static const String keySubagents = 'subagents';
  static const String keyRunId = 'run_id';
  static const String keyRole = 'role';
  static const String keyStatus = 'status';
  static const String keyModel = 'model';
  static const String keyModelId = 'model_id';
  static const String keyModelTier = 'model_tier';
  static const String keyTokensGenerated = 'tokens_generated';
  static const String keyPosition = 'position';
  static const String keyPhase = 'phase';
  static const String keyLastMessageAgo = 'last_message_ago';
  static const String keyLiveStatusLabel = 'live_status_label';

  // --- Relative Time Labels ---
  static const String relativeTimeJustNow = 'just now';
  static const String relativeTimeYesterday = 'yesterday';
  static const int justNowThresholdSecs = 10;
  static const int secondsPerMinute = 60;
  static const int secondsPerHour = 3600;
  static const int secondsPerDay = 86400;
  static const int secondsPerTwoDays = 172800;
  static const int secondsPerWeek = 604800;
  static const int secondsPerMonth = 2592000;
  static const int secondsPerYear = 31536000;

  // --- Unread Badge Tags ---
  static const String badgeCompletedUnreadSnake = 'completed_unread';
  static const String badgeCompletedUnreadFlat = 'completedunread';
  static const String badgeDecisionRequiredSnake = 'decision_required';
  static const String badgeDecisionRequiredFlat = 'decisionrequired';
  static const String badgeErrorUnreadSnake = 'error_unread';
  static const String badgeErrorUnreadFlat = 'errorunread';
  static const String badgeFailedUnreadSnake = 'failed_unread';
  static const String badgeFailedUnreadFlat = 'failedunread';

  // --- Live State & Decision Tags ---
  static const String stateAwaitingDecision = 'awaiting_decision';
  static const String stateQueued = 'queued';
  static const String stateInferring = 'inferring';
  static const String stateRunningTools = 'running_tools';
  static const String stateWaiting = 'waiting';
  static const String stateFailed = 'failed';
  static const String decisionKindToolApproval = 'tool_approval';
  static const String decisionKindUserQuestion = 'user_question';

  // --- Live Status Subtitle Templates ---
  static const String queuedLabel = 'Queued…';
  static const String generatingLabel = 'Generating…';
  static const String subtitleRunning = 'Generating…';
  static const String runningToolsLabel = 'Running tools…';
  static const String defaultToolLabel = 'tool';
  static const String waitingLabel = 'Waiting…';
  static const String subtitleWaitingForSubagents = 'Waiting for subagents';
  static const String turnFailedLabel = 'Turn failed';
}

/// Strongly-typed kind of user decision required by a background or active conversation (`L95.B`, `L95.D`).
enum PendingDecisionKindModel {
  toolApproval(
    badgeLabel: 'Approval',
    icon: Icons.gpp_maybe_outlined,
  ),
  askQuestion(
    badgeLabel: 'Question',
    icon: Icons.help_outline_rounded,
  ),
  permissionRequest(
    badgeLabel: 'Permission',
    icon: Icons.lock_open_rounded,
  );

  final String badgeLabel;
  final IconData icon;

  const PendingDecisionKindModel({
    required this.badgeLabel,
    required this.icon,
  });
}

/// Strongly-typed unread indicator badge kind (`L95.C`).
enum UnreadBadgeKindModel {
  none(hasUnreadIndicator: false),
  completedUnread(hasUnreadIndicator: true),
  decisionRequired(hasUnreadIndicator: true),
  failedUnread(hasUnreadIndicator: true);

  final bool hasUnreadIndicator;

  const UnreadBadgeKindModel({required this.hasUnreadIndicator});
}

/// Sealed hierarchy representing the live execution state of a conversation (`L95.A.1`).
sealed class ConversationLiveStateModel {
  const ConversationLiveStateModel();

  bool get isAwaitingDecision => this is ConversationAwaitingDecisionState;

  bool get isActive => switch (this) {
        ConversationQueuedState() ||
        ConversationGeneratingState() ||
        ConversationRunningToolsState() ||
        ConversationRunningSubagentsState() ||
        ConversationWaitingState() =>
          true,
        ConversationIdleState() ||
        ConversationAwaitingDecisionState() ||
        ConversationFailedState() =>
          false,
      };

  bool get isRunning => isActive;

  String? get statusSubtitle => switch (this) {
        ConversationIdleState() => null,
        ConversationQueuedState(:final position) => position > 0
            ? 'Queued (#$position)…'
            : ConversationOverviewConstants.queuedLabel,
        ConversationGeneratingState(:final phase, :final tokensGenerated) =>
          _formatGeneratingSubtitle(phase, tokensGenerated),
        ConversationRunningToolsState(:final toolName) =>
          toolName != null && toolName.trim().isNotEmpty
              ? 'Running ${toolName.trim()}…'
              : ConversationOverviewConstants.runningToolsLabel,
        ConversationRunningSubagentsState(
          :final activeSubagents,
          :final activeRoleOrTool,
        ) =>
          activeRoleOrTool != null && activeRoleOrTool.trim().isNotEmpty
              ? '${activeRoleOrTool.trim()} · $activeSubagents ${activeSubagents == 1 ? 'subagent' : 'subagents'}…'
              : 'Running $activeSubagents ${activeSubagents == 1 ? 'subagent' : 'subagents'}…',
        ConversationWaitingState(:final reason, :final subagentsRunning) =>
          reason.trim().isNotEmpty
              ? '${reason.trim()}…'
              : (subagentsRunning > 0
                  ? 'Waiting for $subagentsRunning ${subagentsRunning == 1 ? 'subagent' : 'subagents'}…'
                  : ConversationOverviewConstants.waitingLabel),
        ConversationAwaitingDecisionState(:final kind, :final promptPreview) =>
          () {
            final String cleanPreview = _sanitizeDecisionPreview(promptPreview);
            return cleanPreview.isNotEmpty
                ? '${kind.badgeLabel}: $cleanPreview'
                : 'Awaiting ${kind.badgeLabel.toLowerCase()}';
          }(),
        ConversationFailedState(:final reason) => reason.isNotEmpty
            ? 'Failed: $reason'
            : ConversationOverviewConstants.turnFailedLabel,
      };

  static const String _jsonObjectPrefix = '\x7B';

  /// Summarizes `(toolName, formattedArgs)` into a concise human preview without raw JSON blobs.
  static String summarizeToolApprovalPreview(
    String toolName,
    String formattedArgs,
  ) {
    final String cleanTool = toolName.trim();
    final String trimmedArgs = formattedArgs.trim();
    if (trimmedArgs.isEmpty) {
      return cleanTool;
    }
    if (!trimmedArgs.startsWith(_jsonObjectPrefix)) {
      return '$cleanTool · ${trimmedArgs.replaceAll(RegExp(r'\s+'), ' ')}';
    }
    final String? extracted = _extractTargetFromJsonArgs(trimmedArgs);
    if (extracted == null || extracted.isEmpty) {
      return cleanTool;
    }
    return '$cleanTool · $extracted';
  }

  static String _sanitizeDecisionPreview(String rawPreview) {
    final String trimmed = rawPreview.trim();
    if (trimmed.isEmpty) {
      return '';
    }
    final int jsonIdx = trimmed.indexOf(_jsonObjectPrefix);
    if (jsonIdx == -1) {
      return trimmed.replaceAll(RegExp(r'\s+'), ' ');
    }
    final String prefix =
        trimmed.substring(0, jsonIdx).replaceFirst(RegExp(r'[:·\s]+$'), '');
    final String jsonPart = trimmed.substring(jsonIdx);
    final String? extracted = _extractTargetFromJsonArgs(jsonPart);
    if (prefix.isEmpty) {
      return extracted ?? '';
    }
    if (extracted == null || extracted.isEmpty) {
      return prefix;
    }
    return '$prefix · $extracted';
  }

  static String? _extractTargetFromJsonArgs(String rawJson) {
    try {
      final Object? decoded = jsonDecode(rawJson);
      if (decoded is! Map) {
        return null;
      }
      for (final String pathKey in const <String>[
        'path',
        'file_path',
        'target_file',
      ]) {
        final Object? val = decoded[pathKey];
        if (val is String && val.trim().isNotEmpty) {
          final List<String> parts = val
              .trim()
              .split(RegExp(r'[/\\]'))
              .where((String s) => s.isNotEmpty)
              .toList(growable: false);
          return parts.isEmpty ? val.trim() : parts.last;
        }
      }
      for (final String cmdKey in const <String>[
        'command',
        'cmd',
        'url',
        'uri',
        'question',
      ]) {
        final Object? val = decoded[cmdKey];
        if (val is String && val.trim().isNotEmpty) {
          return val.trim().replaceAll(RegExp(r'\s+'), ' ');
        }
      }
    } on FormatException {
      return null;
    }
    return null;
  }

  static String _formatGeneratingSubtitle(
    String? phase,
    int tokensGenerated,
  ) {
    final cleanPhase = phase?.trim() ?? '';
    final base = cleanPhase.isNotEmpty
        ? cleanPhase
        : ConversationOverviewConstants.generatingLabel;
    if (tokensGenerated > 0) {
      final prefix =
          base.endsWith('…') ? base.substring(0, base.length - 1) : base;
      return '$prefix ($tokensGenerated tok)…';
    }
    return base.endsWith('…') ? base : '$base…';
  }
}

/// Conversation is idle with no active turn or pending decision.
final class ConversationIdleState extends ConversationLiveStateModel {
  const ConversationIdleState();
}

/// Conversation turn is queued waiting for execution slot.
final class ConversationQueuedState extends ConversationLiveStateModel {
  final int position;

  const ConversationQueuedState({this.position = 0});
}

/// Conversation is actively generating tokens or prefilling.
final class ConversationGeneratingState extends ConversationLiveStateModel {
  final String? phase;
  final int tokensGenerated;

  const ConversationGeneratingState({
    this.phase,
    this.tokensGenerated = 0,
  });
}

/// Conversation is executing a tool call.
final class ConversationRunningToolsState extends ConversationLiveStateModel {
  final String? toolName;

  const ConversationRunningToolsState({this.toolName});
}

/// Conversation is supervising one or more active child subagents.
final class ConversationRunningSubagentsState
    extends ConversationLiveStateModel {
  final int activeSubagents;
  final String? activeRoleOrTool;

  const ConversationRunningSubagentsState({
    this.activeSubagents = 1,
    this.activeRoleOrTool,
  });
}

/// Conversation is waiting on a subagent, external condition, or server backoff.
final class ConversationWaitingState extends ConversationLiveStateModel {
  final String reason;
  final int subagentsRunning;

  const ConversationWaitingState({
    this.reason = '',
    this.subagentsRunning = 0,
  });
}

/// Conversation is paused awaiting an explicit user decision (`toolApproval`, `askQuestion`, or `permissionRequest`).
final class ConversationAwaitingDecisionState
    extends ConversationLiveStateModel {
  final PendingDecisionKindModel kind;
  final String promptPreview;

  const ConversationAwaitingDecisionState({
    required this.kind,
    this.promptPreview = '',
  });
}

/// Conversation turn terminated with an unhandled failure.
final class ConversationFailedState extends ConversationLiveStateModel {
  final String reason;

  const ConversationFailedState({
    String reason = '',
    String? errorPreview,
  }) : reason = errorPreview ?? reason;
}
