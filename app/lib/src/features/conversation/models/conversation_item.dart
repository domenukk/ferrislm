import '../../../rust/api/mirror/models.dart';
import 'conversation_live_state.dart';

export 'conversation_live_state.dart';

/// Presentation model representing a conversation entry with live execution state,
/// pending decision badges, unread completion count, pin status, archive status,
/// and canonical overview ordering (`L95`, `L116`).
class ConversationItem {
  final String id;
  final String title;
  final DateTime createdAt;
  final DateTime updatedAt;
  final DateTime lastActivityAt;
  final int messageCount;
  final String activeBranch;
  final String preset;
  final bool isPinned;
  final bool isArchived;
  final ConversationLiveStateModel liveState;
  final UnreadBadgeKindModel unreadBadge;
  final int unreadTurnCount;
  final DateTime lastReadAt;
  final String? lastMessagePreview;
  final String? lastMessageAgo;
  final String? liveStatusLabel;
  final String? lastReadMessageId;
  final int totalPromptTokens;
  final int totalCompletionTokens;
  final int tokensPerSecond;
  final int ttftMs;

  const ConversationItem({
    required this.id,
    required this.title,
    required this.createdAt,
    required this.updatedAt,
    DateTime? lastActivityAt,
    required this.messageCount,
    required this.activeBranch,
    required this.preset,
    this.isPinned = false,
    this.isArchived = false,
    this.liveState = const ConversationIdleState(),
    this.unreadBadge = UnreadBadgeKindModel.none,
    this.unreadTurnCount = 0,
    DateTime? lastReadAt,
    this.lastMessagePreview,
    this.lastMessageAgo,
    this.liveStatusLabel,
    this.lastReadMessageId,
    this.totalPromptTokens = 0,
    this.totalCompletionTokens = 0,
    this.tokensPerSecond = 0,
    this.ttftMs = 0,
  })  : lastActivityAt = lastActivityAt ?? updatedAt,
        lastReadAt = lastReadAt ?? createdAt;

  /// Returns total tokens spent across prompt and completion.
  int get totalTokens => totalPromptTokens + totalCompletionTokens;

  /// Returns `true` when this conversation has an unread completion or pending decision indicator.
  bool get hasUnreadIndicator =>
      unreadTurnCount > 0 || unreadBadge.hasUnreadIndicator;

  /// Returns `true` when an agent or subagent is actively executing (`Queued`, `Generating`, `RunningTools`, `RunningSubagents`, `Waiting`).
  bool get isRunning => switch (liveState) {
        ConversationQueuedState() ||
        ConversationGeneratingState() ||
        ConversationRunningToolsState() ||
        ConversationRunningSubagentsState() ||
        ConversationWaitingState() =>
          true,
        _ => false,
      };

  /// Returns the Rust-computed relative time string (`lastMessageAgo`) when present,
  /// or formats `lastActivityAt` relative to [now] (`DateTime.now()` by default).
  String formatRelativeTimeAgo({DateTime? now}) {
    final String? rustAgo = lastMessageAgo?.trim();
    if (rustAgo != null && rustAgo.isNotEmpty && now == null) {
      return rustAgo;
    }
    final DateTime refNow = now ?? DateTime.now();
    final int elapsedSecs = refNow.difference(lastActivityAt).inSeconds;
    if (elapsedSecs < ConversationOverviewConstants.justNowThresholdSecs) {
      return ConversationOverviewConstants.relativeTimeJustNow;
    }
    if (elapsedSecs < ConversationOverviewConstants.secondsPerMinute) {
      return '${elapsedSecs}s ago';
    }
    if (elapsedSecs < ConversationOverviewConstants.secondsPerHour) {
      final int mins =
          elapsedSecs ~/ ConversationOverviewConstants.secondsPerMinute;
      return '${mins}m ago';
    }
    if (elapsedSecs < ConversationOverviewConstants.secondsPerDay) {
      final int hours =
          elapsedSecs ~/ ConversationOverviewConstants.secondsPerHour;
      return '${hours}h ago';
    }
    if (elapsedSecs < ConversationOverviewConstants.secondsPerTwoDays) {
      return ConversationOverviewConstants.relativeTimeYesterday;
    }
    if (elapsedSecs < ConversationOverviewConstants.secondsPerWeek) {
      final int days =
          elapsedSecs ~/ ConversationOverviewConstants.secondsPerDay;
      return '${days}d ago';
    }
    if (elapsedSecs < ConversationOverviewConstants.secondsPerMonth) {
      final int weeks =
          elapsedSecs ~/ ConversationOverviewConstants.secondsPerWeek;
      return '${weeks}w ago';
    }
    if (elapsedSecs < ConversationOverviewConstants.secondsPerYear) {
      final int months =
          elapsedSecs ~/ ConversationOverviewConstants.secondsPerMonth;
      return '${months}mo ago';
    }
    final int years =
        elapsedSecs ~/ ConversationOverviewConstants.secondsPerYear;
    return '${years}y ago';
  }

  /// Compact tabular relative age (`now`, `15s`, `5m`, `1h`, `1d`, `3d`) for icon-paired badges.
  String formatCompactActivityAge({DateTime? now}) {
    final String full = formatRelativeTimeAgo(now: now);
    if (full == ConversationOverviewConstants.relativeTimeJustNow) {
      return 'now';
    }
    if (full == ConversationOverviewConstants.relativeTimeYesterday) {
      return '1d';
    }
    const String agoSuffix = ' ago';
    if (full.endsWith(agoSuffix)) {
      return full.substring(0, full.length - agoSuffix.length);
    }
    return full;
  }

  /// Returns the effective ongoing status text (`liveStatusLabel` from Rust or `liveState.statusSubtitle`).
  String? get effectiveLiveStatusSubtitle {
    if (liveState is ConversationIdleState) {
      return null;
    }
    final String? rustStatus = liveStatusLabel?.trim();
    if (rustStatus != null && rustStatus.isNotEmpty) {
      return rustStatus;
    }
    return liveState.statusSubtitle;
  }

  /// Canonical strict total ordering for the conversation overview list (`L95.A.1`),
  /// identical to Rust `ConversationSummary::cmp_overview_order`:
  /// 1. Non-archived (`!isArchived`) before Archived (`isArchived`).
  /// 2. `AwaitingDecision` (`liveState.isAwaitingDecision`) first.
  /// 3. `isPinned` (`true` before `false`) second.
  /// 4. Active / running unpinned conversations (`isRunning`) trickle to the top of the unpinned list third.
  /// 5. `lastActivityAt` descending fourth.
  /// 6. Lexicographical `id` ascending tie-breaker fifth.
  static int compareOverviewOrder(ConversationItem a, ConversationItem b) {
    if (a.isArchived != b.isArchived) {
      return a.isArchived ? 1 : -1;
    }
    if (a.liveState.isAwaitingDecision != b.liveState.isAwaitingDecision) {
      return a.liveState.isAwaitingDecision ? -1 : 1;
    }
    if (a.isPinned != b.isPinned) {
      return a.isPinned ? -1 : 1;
    }
    if (a.isRunning != b.isRunning) {
      return a.isRunning ? -1 : 1;
    }
    final int timeCmp = b.lastActivityAt.compareTo(a.lastActivityAt);
    if (timeCmp != 0) {
      return timeCmp;
    }
    return a.id.compareTo(b.id);
  }

  factory ConversationItem.fromSummary(ConversationSummary summary) {
    final DateTime created = DateTime.fromMillisecondsSinceEpoch(
      summary.createdAt.toInt() *
          ConversationOverviewConstants.millisecondsPerSecond,
    );
    final DateTime updated = DateTime.fromMillisecondsSinceEpoch(
      summary.updatedAt.toInt() *
          ConversationOverviewConstants.millisecondsPerSecond,
    );
    return ConversationItem(
      id: summary.id.field0,
      title: summary.title,
      createdAt: created,
      updatedAt: updated,
      lastActivityAt: updated,
      messageCount: summary.messageCount.toInt(),
      activeBranch: summary.activeBranch.field0,
      preset: summary.preset.field0,
    );
  }

  /// Extracts a newtype string field from either a bare JSON string or `{ "0": "...", "field0": "..." }`.
  static String? extractNewtypeString(dynamic raw) {
    if (raw is Map) {
      return (raw[ConversationOverviewConstants.keyTuple0] ??
              raw[ConversationOverviewConstants.keyField0])
          ?.toString();
    }
    return raw?.toString();
  }

  /// Deserializes a [ConversationItem] directly from the Rust overview index JSON payload.
  factory ConversationItem.fromJson(Map<String, dynamic> json) {
    final String id =
        extractNewtypeString(json[ConversationOverviewConstants.keyId]) ?? '';

    final String title =
        json[ConversationOverviewConstants.keyTitle] as String? ??
            ConversationOverviewConstants.defaultConversationTitle;
    final int createdSec =
        _intField(json, ConversationOverviewConstants.keyCreatedAt);
    final int updatedSec =
        _intField(json, ConversationOverviewConstants.keyUpdatedAt);
    final DateTime created = DateTime.fromMillisecondsSinceEpoch(
      createdSec * ConversationOverviewConstants.millisecondsPerSecond,
    );
    final DateTime updated = DateTime.fromMillisecondsSinceEpoch(
      updatedSec * ConversationOverviewConstants.millisecondsPerSecond,
    );
    final int? lastActMs =
        (json[ConversationOverviewConstants.keyLastActivityAtMs] as num?)
            ?.toInt();
    final DateTime lastActivityAt = lastActMs != null && lastActMs > 0
        ? DateTime.fromMillisecondsSinceEpoch(lastActMs)
        : updated;
    final int messageCount =
        _intField(json, ConversationOverviewConstants.keyMessageCount);
    final String activeBranch = extractNewtypeString(
            json[ConversationOverviewConstants.keyActiveBranch]) ??
        ConversationOverviewConstants.defaultBranchId;
    final String preset =
        extractNewtypeString(json[ConversationOverviewConstants.keyPreset]) ??
            ConversationOverviewConstants.defaultPresetId;
    final bool isPinned =
        json[ConversationOverviewConstants.keyIsPinned] as bool? ?? false;
    final bool isArchived =
        json[ConversationOverviewConstants.keyIsArchived] as bool? ?? false;
    final int unreadTurnCount =
        _intField(json, ConversationOverviewConstants.keyUnreadTurnCount);
    final int? lastReadMs =
        (json[ConversationOverviewConstants.keyLastReadAtMs] as num?)?.toInt();
    final DateTime lastReadAt = lastReadMs != null && lastReadMs > 0
        ? DateTime.fromMillisecondsSinceEpoch(lastReadMs)
        : created;
    final String? lastReadMessageId = extractNewtypeString(
      json[ConversationOverviewConstants.keyLastReadMessageId],
    );
    final int totalPromptTokens =
        _intField(json, ConversationOverviewConstants.keyTotalPromptTokens);
    final int totalCompletionTokens =
        _intField(json, ConversationOverviewConstants.keyTotalCompletionTokens);
    final int tokensPerSecond =
        _intField(json, ConversationOverviewConstants.keyTokensPerSecond);
    final int ttftMs = _intField(json, ConversationOverviewConstants.keyTtftMs);
    final String? lastMessagePreview =
        json[ConversationOverviewConstants.keyLastMessagePreview] as String?;
    final String? lastMessageAgo =
        json[ConversationOverviewConstants.keyLastMessageAgo] as String?;
    final String? liveStatusLabel =
        json[ConversationOverviewConstants.keyLiveStatusLabel] as String?;

    final UnreadBadgeKindModel unreadBadge = _parseUnreadBadge(
      json[ConversationOverviewConstants.keyUnreadBadge],
    );
    final ConversationLiveStateModel liveState = _parseLiveState(
      json[ConversationOverviewConstants.keyLiveState],
    );

    return ConversationItem(
      id: id,
      title: title,
      createdAt: created,
      updatedAt: updated,
      lastActivityAt: lastActivityAt,
      messageCount: messageCount,
      activeBranch: activeBranch,
      preset: preset,
      isPinned: isPinned,
      isArchived: isArchived,
      liveState: liveState,
      unreadBadge: unreadBadge,
      unreadTurnCount: unreadTurnCount,
      lastReadAt: lastReadAt,
      lastMessagePreview: lastMessagePreview,
      lastMessageAgo: lastMessageAgo,
      liveStatusLabel: liveStatusLabel,
      lastReadMessageId: lastReadMessageId,
      totalPromptTokens: totalPromptTokens,
      totalCompletionTokens: totalCompletionTokens,
      tokensPerSecond: tokensPerSecond,
      ttftMs: ttftMs,
    );
  }

  static int _intField(Map<String, dynamic> json, String key) =>
      (json[key] as num?)?.toInt() ?? 0;

  static UnreadBadgeKindModel _parseUnreadBadge(dynamic rawBadge) {
    final String? badgeStr = rawBadge?.toString().toLowerCase();
    return switch (badgeStr) {
      ConversationOverviewConstants.badgeCompletedUnreadSnake ||
      ConversationOverviewConstants.badgeCompletedUnreadFlat =>
        UnreadBadgeKindModel.completedUnread,
      ConversationOverviewConstants.badgeDecisionRequiredSnake ||
      ConversationOverviewConstants.badgeDecisionRequiredFlat =>
        UnreadBadgeKindModel.decisionRequired,
      ConversationOverviewConstants.badgeErrorUnreadSnake ||
      ConversationOverviewConstants.badgeErrorUnreadFlat ||
      ConversationOverviewConstants.badgeFailedUnreadSnake ||
      ConversationOverviewConstants.badgeFailedUnreadFlat =>
        UnreadBadgeKindModel.failedUnread,
      _ => UnreadBadgeKindModel.none,
    };
  }

  static ConversationLiveStateModel _parseLiveState(dynamic rawLive) {
    if (rawLive is! Map) {
      return const ConversationIdleState();
    }
    final String? stateTag = rawLive[ConversationOverviewConstants.keyState]
        ?.toString()
        .toLowerCase();
    if (stateTag == ConversationOverviewConstants.stateAwaitingDecision) {
      return _parseAwaitingDecisionState(
        rawLive[ConversationOverviewConstants.keyDecision],
      );
    }
    if (stateTag == ConversationOverviewConstants.stateQueued) {
      final int position =
          (rawLive[ConversationOverviewConstants.keyPosition] as num?)
                  ?.toInt() ??
              0;
      return ConversationQueuedState(position: position);
    }
    if (stateTag == ConversationOverviewConstants.stateInferring) {
      final String? phase =
          rawLive[ConversationOverviewConstants.keyPhase]?.toString();
      final int tokens =
          (rawLive[ConversationOverviewConstants.keyTokensGenerated] as num?)
                  ?.toInt() ??
              0;
      return ConversationGeneratingState(
        phase: phase,
        tokensGenerated: tokens,
      );
    }
    if (stateTag == ConversationOverviewConstants.stateRunningTools) {
      final int subagents =
          (rawLive[ConversationOverviewConstants.keySubagentsRunning] as num?)
                  ?.toInt() ??
              0;
      final dynamic tools =
          rawLive[ConversationOverviewConstants.keyActiveTools];
      final String? firstTool =
          (tools is List && tools.isNotEmpty) ? tools.first?.toString() : null;
      if (subagents > 0) {
        return ConversationRunningSubagentsState(
          activeSubagents: subagents,
          activeRoleOrTool: firstTool,
        );
      }
      return ConversationRunningToolsState(toolName: firstTool);
    }
    if (stateTag == ConversationOverviewConstants.stateWaiting) {
      final String reason =
          rawLive[ConversationOverviewConstants.keyReason]?.toString() ?? '';
      final int subagents =
          (rawLive[ConversationOverviewConstants.keySubagentsRunning] as num?)
                  ?.toInt() ??
              0;
      return ConversationWaitingState(
        reason: reason,
        subagentsRunning: subagents,
      );
    }
    if (stateTag == ConversationOverviewConstants.stateFailed) {
      return ConversationFailedState(
        reason: rawLive[ConversationOverviewConstants.keyErrorPreview]
                ?.toString() ??
            '',
      );
    }
    return const ConversationIdleState();
  }

  static ConversationAwaitingDecisionState _parseAwaitingDecisionState(
    dynamic dec,
  ) {
    PendingDecisionKindModel kind = PendingDecisionKindModel.askQuestion;
    String promptPreview = '';
    if (dec is Map) {
      final String? kindTag =
          dec[ConversationOverviewConstants.keyKind]?.toString().toLowerCase();
      if (kindTag == ConversationOverviewConstants.decisionKindToolApproval) {
        kind = PendingDecisionKindModel.toolApproval;
        promptPreview =
            dec[ConversationOverviewConstants.keyRiskSummary]?.toString() ??
                dec[ConversationOverviewConstants.keyToolName]?.toString() ??
                '';
      } else if (kindTag ==
          ConversationOverviewConstants.decisionKindUserQuestion) {
        kind = PendingDecisionKindModel.askQuestion;
        promptPreview =
            dec[ConversationOverviewConstants.keyPrompt]?.toString() ?? '';
      } else {
        kind = PendingDecisionKindModel.permissionRequest;
        promptPreview =
            dec[ConversationOverviewConstants.keyReason]?.toString() ?? '';
      }
    }
    return ConversationAwaitingDecisionState(
      kind: kind,
      promptPreview: promptPreview,
    );
  }

  ConversationItem copyWith({
    String? id,
    String? title,
    DateTime? createdAt,
    DateTime? updatedAt,
    DateTime? lastActivityAt,
    int? messageCount,
    String? activeBranch,
    String? preset,
    bool? isPinned,
    bool? isArchived,
    ConversationLiveStateModel? liveState,
    UnreadBadgeKindModel? unreadBadge,
    int? unreadTurnCount,
    DateTime? lastReadAt,
    String? lastMessagePreview,
    String? lastMessageAgo,
    String? liveStatusLabel,
    bool clearLiveStatusLabel = false,
    String? lastReadMessageId,
    int? totalPromptTokens,
    int? totalCompletionTokens,
    int? tokensPerSecond,
    int? ttftMs,
  }) {
    return ConversationItem(
      id: id ?? this.id,
      title: title ?? this.title,
      createdAt: createdAt ?? this.createdAt,
      updatedAt: updatedAt ?? this.updatedAt,
      lastActivityAt: lastActivityAt ?? this.lastActivityAt,
      messageCount: messageCount ?? this.messageCount,
      activeBranch: activeBranch ?? this.activeBranch,
      preset: preset ?? this.preset,
      isPinned: isPinned ?? this.isPinned,
      isArchived: isArchived ?? this.isArchived,
      liveState: liveState ?? this.liveState,
      unreadBadge: unreadBadge ?? this.unreadBadge,
      unreadTurnCount: unreadTurnCount ?? this.unreadTurnCount,
      lastReadAt: lastReadAt ?? this.lastReadAt,
      lastMessagePreview: lastMessagePreview ?? this.lastMessagePreview,
      lastMessageAgo: lastMessageAgo ?? this.lastMessageAgo,
      liveStatusLabel: clearLiveStatusLabel
          ? null
          : (liveStatusLabel ?? this.liveStatusLabel),
      lastReadMessageId: lastReadMessageId ?? this.lastReadMessageId,
      totalPromptTokens: totalPromptTokens ?? this.totalPromptTokens,
      totalCompletionTokens:
          totalCompletionTokens ?? this.totalCompletionTokens,
      tokensPerSecond: tokensPerSecond ?? this.tokensPerSecond,
      ttftMs: ttftMs ?? this.ttftMs,
    );
  }
}

/// Strongly-typed presentation model for a subagent row in [ConversationDetailsDialog] (`L158.E.1`).
class ConversationSubagentDetailModel {
  final String runId;
  final String role;
  final String status;
  final String model;
  final int tokensGenerated;

  const ConversationSubagentDetailModel({
    required this.runId,
    required this.role,
    required this.status,
    required this.model,
    required this.tokensGenerated,
  });

  factory ConversationSubagentDetailModel.fromJson(Map<String, dynamic> json) {
    final String runId =
        json[ConversationOverviewConstants.keyRunId]?.toString() ?? '';
    final String role =
        json[ConversationOverviewConstants.keyRole]?.toString() ??
            ConversationOverviewConstants.defaultSubagentRole;
    final String status =
        json[ConversationOverviewConstants.keyStatus]?.toString() ??
            ConversationOverviewConstants.defaultSubagentStatus;
    final String model = (json[ConversationOverviewConstants.keyModel] ??
                json[ConversationOverviewConstants.keyModelId] ??
                json[ConversationOverviewConstants.keyModelTier])
            ?.toString() ??
        '';
    final int tokensGenerated =
        (json[ConversationOverviewConstants.keyTokensGenerated] as num?)
                ?.toInt() ??
            0;

    return ConversationSubagentDetailModel(
      runId: runId,
      role: role,
      status: status,
      model: model,
      tokensGenerated: tokensGenerated,
    );
  }
}

/// Strongly-typed presentation model for [ConversationDetailsDialog] (`L158.E.1`).
class ConversationDetailsModel {
  final String id;
  final String title;
  final String preset;
  final String activeBranch;
  final int messageCount;
  final int promptTokens;
  final int completionTokens;
  final int tokensPerSecond;
  final int ttftMs;
  final double durationMs;
  final int toolCalls;
  final String? lastReadMessageId;
  final int unreadTurnCount;
  final List<ConversationSubagentDetailModel> subagents;

  const ConversationDetailsModel({
    required this.id,
    required this.title,
    required this.preset,
    required this.activeBranch,
    required this.messageCount,
    required this.promptTokens,
    required this.completionTokens,
    required this.tokensPerSecond,
    required this.ttftMs,
    required this.durationMs,
    required this.toolCalls,
    required this.lastReadMessageId,
    required this.unreadTurnCount,
    required this.subagents,
  });

  int get totalTokens => promptTokens + completionTokens;

  factory ConversationDetailsModel.fromConversationItem(ConversationItem item) {
    return ConversationDetailsModel(
      id: item.id,
      title: item.title,
      preset: item.preset,
      activeBranch: item.activeBranch,
      messageCount: item.messageCount,
      promptTokens: item.totalPromptTokens,
      completionTokens: item.totalCompletionTokens,
      tokensPerSecond: item.tokensPerSecond,
      ttftMs: item.ttftMs,
      durationMs: item.tokensPerSecond > 0 && item.totalCompletionTokens > 0
          ? (item.totalCompletionTokens * 1000.0 / item.tokensPerSecond)
          : 0.0,
      toolCalls: 0,
      lastReadMessageId: item.lastReadMessageId,
      unreadTurnCount: item.unreadTurnCount,
      subagents: const <ConversationSubagentDetailModel>[],
    );
  }

  factory ConversationDetailsModel.fromJson(
    Map<String, dynamic> json, {
    required String fallbackId,
  }) {
    final String id = ConversationItem.extractNewtypeString(
            json[ConversationOverviewConstants.keyId]) ??
        fallbackId;
    final String title =
        json[ConversationOverviewConstants.keyTitle]?.toString() ?? fallbackId;
    final String preset = ConversationItem.extractNewtypeString(
            json[ConversationOverviewConstants.keyPreset]) ??
        ConversationOverviewConstants.defaultPresetId;
    final String activeBranch = ConversationItem.extractNewtypeString(
            json[ConversationOverviewConstants.keyActiveBranch]) ??
        ConversationOverviewConstants.defaultDetailsBranchId;
    final int messageCount =
        (json[ConversationOverviewConstants.keyMessageCount] as num?)
                ?.toInt() ??
            0;
    final int promptTokens =
        (json[ConversationOverviewConstants.keyTotalPromptTokens] as num?)
                ?.toInt() ??
            0;
    final int completionTokens =
        (json[ConversationOverviewConstants.keyTotalCompletionTokens] as num?)
                ?.toInt() ??
            0;
    final int tokensPerSecond =
        (json[ConversationOverviewConstants.keyTokensPerSecond] as num?)
                ?.toInt() ??
            0;
    final int ttftMs =
        (json[ConversationOverviewConstants.keyTtftMs] as num?)?.toInt() ?? 0;
    final double durationMs =
        (json[ConversationOverviewConstants.keyTotalDurationMs] as num?)
                ?.toDouble() ??
            0.0;
    final int toolCalls =
        (json[ConversationOverviewConstants.keyTotalToolCalls] as num?)
                ?.toInt() ??
            0;
    final String? lastReadMessageId = ConversationItem.extractNewtypeString(
        json[ConversationOverviewConstants.keyLastReadMessageId]);
    final int unreadTurnCount =
        (json[ConversationOverviewConstants.keyUnreadTurnCount] as num?)
                ?.toInt() ??
            0;

    final dynamic rawSubagents =
        json[ConversationOverviewConstants.keySubagents];
    final List<ConversationSubagentDetailModel> subagents = rawSubagents is List
        ? rawSubagents
            .whereType<Map<Object?, Object?>>()
            .map(
              (Map<Object?, Object?> m) =>
                  ConversationSubagentDetailModel.fromJson(
                Map<String, dynamic>.from(m),
              ),
            )
            .toList(growable: false)
        : const <ConversationSubagentDetailModel>[];

    return ConversationDetailsModel(
      id: id,
      title: title,
      preset: preset,
      activeBranch: activeBranch,
      messageCount: messageCount,
      promptTokens: promptTokens,
      completionTokens: completionTokens,
      tokensPerSecond: tokensPerSecond,
      ttftMs: ttftMs,
      durationMs: durationMs,
      toolCalls: toolCalls,
      lastReadMessageId: lastReadMessageId,
      unreadTurnCount: unreadTurnCount,
      subagents: subagents,
    );
  }
}
