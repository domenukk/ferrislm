import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:flutter/material.dart';

import 'trajectory_quote_link.dart';

/// Lifecycle resolution status of a [TrajectoryRef] or [TrajectoryQuoteLink]
/// relative to the active conversation trajectory and branch (`L150.G.3`).
enum TrajectoryRefResolutionStatus {
  /// Reference points to an active, reachable turn or message in the current branch.
  active(
    badgeLabel: 'Active',
    tooltipSummary: 'Referenced turn is active in the current branch.',
    statusIcon: Icons.link_rounded,
    accentColor: ThemeConstants.budgetGreenColor,
  ),

  /// Reference points to a turn or message on an inactive sibling branch
  /// (e.g. after switching branches or regenerating a response).
  branchInactive(
    badgeLabel: 'Other branch',
    tooltipSummary:
        'Referenced turn belongs to an inactive conversation branch.',
    statusIcon: Icons.history_toggle_off_rounded,
    accentColor: ThemeConstants.budgetAmberColor,
  ),

  /// Reference points to a deleted turn/message or an invalid/unresolvable identifier.
  deletedOrObsolete(
    badgeLabel: 'Obsolete',
    tooltipSummary:
        'Referenced turn was deleted or has an invalid message identifier.',
    statusIcon: Icons.link_off_rounded,
    accentColor: ThemeConstants.trajectoryBadgeGray,
  );

  final String badgeLabel;
  final String tooltipSummary;
  final IconData statusIcon;
  final Color accentColor;

  const TrajectoryRefResolutionStatus({
    required this.badgeLabel,
    required this.tooltipSummary,
    required this.statusIcon,
    required this.accentColor,
  });

  bool get isActive => this == TrajectoryRefResolutionStatus.active;
  bool get isBranchInactive =>
      this == TrajectoryRefResolutionStatus.branchInactive;
  bool get isDeletedOrObsolete =>
      this == TrajectoryRefResolutionStatus.deletedOrObsolete;
  bool get isDegraded => this != TrajectoryRefResolutionStatus.active;
}

/// Strongly-typed taxonomy of referenceable conversation trajectory items.
enum TrajectoryRefKind {
  message(
    prefix: '@msg',
    altPrefix: '@turn',
    displayName: 'Message',
    icon: Icons.chat_bubble_outline_rounded,
    badgeColor: ThemeConstants.primarySeedColor,
  ),
  thought(
    prefix: '@think',
    altPrefix: '@think',
    displayName: 'Thought',
    icon: Icons.psychology_outlined,
    badgeColor: ThemeConstants.trajectoryBadgePurple,
  ),
  toolCall(
    prefix: '@tool',
    altPrefix: '@tool',
    displayName: 'Tool Execution',
    icon: Icons.build_circle_outlined,
    badgeColor: ThemeConstants.trajectoryBadgeBlue,
  ),
  artifact(
    prefix: '@artifact',
    altPrefix: '@artifact',
    displayName: 'Artifact',
    icon: Icons.description_outlined,
    badgeColor: ThemeConstants.trajectoryBadgeGreen,
  ),
  workspaceFile(
    prefix: '@file',
    altPrefix: '@file',
    displayName: 'File',
    icon: Icons.insert_drive_file_outlined,
    badgeColor: ThemeConstants.trajectoryBadgeBlue,
  ),
  subagent(
    prefix: '@subagent',
    altPrefix: '@agent',
    displayName: 'Subagent',
    icon: Icons.smart_toy_outlined,
    badgeColor: ThemeConstants.trajectoryBadgePurple,
  );

  final String prefix;
  final String altPrefix;
  final String displayName;
  final IconData icon;
  final Color badgeColor;

  const TrajectoryRefKind({
    required this.prefix,
    required this.altPrefix,
    required this.displayName,
    required this.icon,
    required this.badgeColor,
  });

  /// Determines the kind of trajectory reference from a token string.
  static TrajectoryRefKind? fromToken(String token) {
    final cleaned = token.trim();
    if (cleaned.startsWith('@turn:') || cleaned.startsWith('@msg:')) {
      return TrajectoryRefKind.message;
    }
    if (cleaned.startsWith('@think:')) {
      return TrajectoryRefKind.thought;
    }
    if (cleaned.startsWith('@tool:')) {
      return TrajectoryRefKind.toolCall;
    }
    if (cleaned.startsWith('@artifact:')) {
      return TrajectoryRefKind.artifact;
    }
    if (cleaned.startsWith('@file:')) {
      return TrajectoryRefKind.workspaceFile;
    }
    if (cleaned.startsWith('@subagent:') || cleaned.startsWith('@agent:')) {
      return TrajectoryRefKind.subagent;
    }
    return null;
  }
}

/// Immutable reference to a specific slice of the conversation trajectory or UI state.
@immutable
class TrajectoryRef {
  static const int defaultMaxSnippetChars = 140;
  static const String invalidFallbackKey = 'invalid_ref';

  /// Canonical token handle (e.g., `@turn:2`, `@msg:msg_123`, `@think:msg_123`, `@tool:call_1`, `@artifact:art_1@v1`).
  final String handle;

  /// Strongly-typed trajectory reference kind.
  final TrajectoryRefKind kind;

  /// Short human-readable title displayed on the reference chip (e.g., `Turn #2 · Assistant`).
  final String title;

  /// Concise preview snippet of the referenced content for hover/tap inspection.
  final String snippet;

  /// Canonical target message identifier in the trajectory when known.
  final String? messageId;

  /// Optional 1-based turn number in the conversation when known.
  final int? turnNumber;

  /// Lifecycle resolution state against the active conversation branch (`L150.G.3`).
  final TrajectoryRefResolutionStatus resolutionStatus;

  const TrajectoryRef({
    required this.handle,
    required this.kind,
    required this.title,
    required this.snippet,
    this.messageId,
    this.turnNumber,
    this.resolutionStatus = TrajectoryRefResolutionStatus.active,
  });

  /// Creates a message turn reference.
  factory TrajectoryRef.message({
    required String messageId,
    int? turnNumber,
    required String roleName,
    required String content,
    TrajectoryRefResolutionStatus? resolutionStatus,
  }) {
    final trimmedId = messageId.trim();
    final hasValidTurn = turnNumber != null && turnNumber > 0;
    final isValid =
        trimmedId.isNotEmpty && (turnNumber == null || hasValidTurn);
    final handle = hasValidTurn ? '@turn:$turnNumber' : '@msg:$trimmedId';
    final safeRole = roleName.trim().isEmpty ? 'Message' : roleName.trim();
    final label =
        hasValidTurn ? 'Turn #$turnNumber ($safeRole)' : 'Msg ($safeRole)';
    return TrajectoryRef(
      handle: handle,
      kind: TrajectoryRefKind.message,
      title: label,
      snippet: _truncateSnippet(content),
      messageId: trimmedId,
      turnNumber: turnNumber,
      resolutionStatus: resolutionStatus ??
          (isValid
              ? TrajectoryRefResolutionStatus.active
              : TrajectoryRefResolutionStatus.deletedOrObsolete),
    );
  }

  /// Creates a reasoning/thinking trace reference.
  factory TrajectoryRef.thought({
    required String messageId,
    int? turnNumber,
    required String reasoningText,
    TrajectoryRefResolutionStatus? resolutionStatus,
  }) {
    final trimmedId = messageId.trim();
    final hasValidTurn = turnNumber != null && turnNumber > 0;
    final isValid =
        trimmedId.isNotEmpty && (turnNumber == null || hasValidTurn);
    final label =
        hasValidTurn ? 'Thought · Turn #$turnNumber' : 'Thought Trace';
    return TrajectoryRef(
      handle: '@think:$trimmedId',
      kind: TrajectoryRefKind.thought,
      title: label,
      snippet: _truncateSnippet(reasoningText),
      messageId: trimmedId,
      turnNumber: turnNumber,
      resolutionStatus: resolutionStatus ??
          (isValid
              ? TrajectoryRefResolutionStatus.active
              : TrajectoryRefResolutionStatus.deletedOrObsolete),
    );
  }

  /// Creates a tool call execution reference.
  factory TrajectoryRef.toolCall({
    required String toolCallId,
    required String toolName,
    required String summary,
    String? messageId,
    int? turnNumber,
    TrajectoryRefResolutionStatus? resolutionStatus,
  }) {
    final trimmedToolId = toolCallId.trim();
    final trimmedMsgId = messageId?.trim();
    final isValid = trimmedToolId.isNotEmpty &&
        (trimmedMsgId == null || trimmedMsgId.isNotEmpty);
    return TrajectoryRef(
      handle: '@tool:$trimmedToolId',
      kind: TrajectoryRefKind.toolCall,
      title: 'Tool · $toolName',
      snippet: _truncateSnippet(summary),
      messageId: trimmedMsgId,
      turnNumber: turnNumber,
      resolutionStatus: resolutionStatus ??
          (isValid
              ? TrajectoryRefResolutionStatus.active
              : TrajectoryRefResolutionStatus.deletedOrObsolete),
    );
  }

  /// Creates a Studio or Workspace artifact reference.
  factory TrajectoryRef.artifact({
    required String artifactId,
    required String title,
    int version = 1,
    String? content,
    String? snippet,
    String? kindLabel,
    String? messageId,
    int? turnNumber,
    TrajectoryRefResolutionStatus? resolutionStatus,
  }) {
    final trimmedArtifactId = artifactId.trim();
    final trimmedMsgId = messageId?.trim();
    final isValid = trimmedArtifactId.isNotEmpty &&
        version > 0 &&
        (trimmedMsgId == null || trimmedMsgId.isNotEmpty);
    final prefixLabel = kindLabel ?? 'Artifact';
    final rawPreview = content ?? snippet ?? title;
    return TrajectoryRef(
      handle: '@artifact:$trimmedArtifactId@v$version',
      kind: TrajectoryRefKind.artifact,
      title: '$prefixLabel · $title (v$version)',
      snippet: _truncateSnippet(rawPreview),
      messageId: trimmedMsgId,
      turnNumber: turnNumber,
      resolutionStatus: resolutionStatus ??
          (isValid
              ? TrajectoryRefResolutionStatus.active
              : TrajectoryRefResolutionStatus.deletedOrObsolete),
    );
  }

  /// Extracts the clean filename/basename from [rawPath], stripping any
  /// `@file:` prefix, `#L...` anchor, or `:line` suffix.
  static String extractFileBasename(String rawPath) {
    String cleaned = rawPath.trim();
    if (cleaned.startsWith('@file:')) {
      cleaned = cleaned.substring(6).trim();
    }
    final int hashIdx = cleaned.indexOf('#');
    if (hashIdx != -1) {
      cleaned = cleaned.substring(0, hashIdx);
    }
    cleaned = cleaned.replaceFirst(RegExp(r':\d+(?:[-–]\d+)?$'), '');
    final String normalized = cleaned.replaceAll('\\', '/');
    final List<String> segments = normalized
        .split('/')
        .map((String s) => s.trim())
        .where((String s) => s.isNotEmpty)
        .toList(growable: false);
    if (segments.isEmpty) {
      return cleaned.trim();
    }
    return segments.last;
  }

  /// Creates a workspace file reference (`@file:<path>`), displaying only the
  /// filename/basename (with optional line range) on the reference chip title.
  factory TrajectoryRef.workspaceFile({
    required String filePath,
    int? startLine,
    int? endLine,
    String? snippet,
    TrajectoryRefResolutionStatus? resolutionStatus,
  }) {
    String cleanPath = filePath.trim();
    if (cleanPath.startsWith('@file:')) {
      cleanPath = cleanPath.substring(6).trim();
    }
    int? resolvedStart = startLine;
    int? resolvedEnd = endLine;
    final RegExp hashLineMatch = RegExp(r'#L(\d+)(?:[-–]L?(\d+))?$');
    final Match? hashMatch = hashLineMatch.firstMatch(cleanPath);
    if (hashMatch != null) {
      resolvedStart ??= int.tryParse(hashMatch.group(1) ?? '');
      if (hashMatch.group(2) != null) {
        resolvedEnd ??= int.tryParse(hashMatch.group(2)!);
      }
      cleanPath = cleanPath.substring(0, hashMatch.start);
    } else {
      final RegExp colonLineMatch = RegExp(r':(\d+)(?:[-–](\d+))?$');
      final Match? colonMatch = colonLineMatch.firstMatch(cleanPath);
      if (colonMatch != null) {
        resolvedStart ??= int.tryParse(colonMatch.group(1) ?? '');
        if (colonMatch.group(2) != null) {
          resolvedEnd ??= int.tryParse(colonMatch.group(2)!);
        }
        cleanPath = cleanPath.substring(0, colonMatch.start);
      }
    }
    final String basename = extractFileBasename(cleanPath);
    final String handle = resolvedStart != null
        ? (resolvedEnd != null && resolvedEnd > resolvedStart
            ? '@file:$cleanPath#L$resolvedStart-$resolvedEnd'
            : '@file:$cleanPath:$resolvedStart')
        : '@file:$cleanPath';
    final String title = resolvedStart != null
        ? (resolvedEnd != null && resolvedEnd > resolvedStart
            ? '$basename:$resolvedStart–$resolvedEnd'
            : '$basename:$resolvedStart')
        : basename;
    final String effectiveSnippet =
        (snippet != null && snippet.trim().isNotEmpty)
            ? _truncateSnippet(snippet)
            : 'File: $cleanPath';
    return TrajectoryRef(
      handle: handle,
      kind: TrajectoryRefKind.workspaceFile,
      title: title,
      snippet: effectiveSnippet,
      resolutionStatus: resolutionStatus ??
          (cleanPath.isNotEmpty
              ? TrajectoryRefResolutionStatus.active
              : TrajectoryRefResolutionStatus.deletedOrObsolete),
    );
  }

  /// Creates a subagent reference (`@subagent:<handle>`).
  factory TrajectoryRef.subagent({
    required String subagentId,
    required String handle,
    String? role,
    String? status,
    String? modelId,
    String? snippet,
    TrajectoryRefResolutionStatus? resolutionStatus,
  }) {
    String cleanHandle = handle.trim();
    if (cleanHandle.startsWith('@subagent:')) {
      cleanHandle = cleanHandle.substring(10).trim();
    } else if (cleanHandle.startsWith('@agent:')) {
      cleanHandle = cleanHandle.substring(7).trim();
    }
    if (cleanHandle.startsWith('@')) {
      cleanHandle = cleanHandle.substring(1).trim();
    }
    if (cleanHandle.isEmpty) {
      cleanHandle = subagentId.trim();
    }
    final String cleanRole = role?.trim() ?? '';
    final String cleanStatus = status?.trim() ?? '';
    final String cleanModel = modelId?.trim() ?? '';
    final String title =
        cleanRole.isNotEmpty ? '$cleanRole (@$cleanHandle)' : '@$cleanHandle';
    final String defaultSnippet =
        'Subagent @$cleanHandle (${cleanRole.isNotEmpty ? cleanRole : "worker"}'
        '${cleanStatus.isNotEmpty ? " · $cleanStatus" : ""}'
        '${cleanModel.isNotEmpty ? " · $cleanModel" : ""})';
    final String effectiveSnippet =
        (snippet != null && snippet.trim().isNotEmpty)
            ? _truncateSnippet(snippet)
            : defaultSnippet;
    return TrajectoryRef(
      handle: '@subagent:$cleanHandle',
      kind: TrajectoryRefKind.subagent,
      title: title,
      snippet: effectiveSnippet,
      resolutionStatus: resolutionStatus ??
          (cleanHandle.isNotEmpty
              ? TrajectoryRefResolutionStatus.active
              : TrajectoryRefResolutionStatus.deletedOrObsolete),
    );
  }

  /// Converts a [TrajectoryQuoteLink] into a canonical [TrajectoryRef] preserving
  /// its target `messageId`, `turnNumber`, `roleName`, and lifecycle [resolutionStatus].
  factory TrajectoryRef.fromQuoteLink(
    TrajectoryQuoteLink link, {
    TrajectoryRefResolutionStatus? resolutionStatus,
  }) {
    return TrajectoryRef.message(
      messageId: link.messageId,
      turnNumber: link.turnNumber,
      roleName: link.roleName,
      content: link.fullText,
      resolutionStatus: resolutionStatus,
    );
  }

  /// Whether this reference has a syntactically non-empty, valid target identifier.
  bool get hasValidTargetIdentifier {
    if (messageId != null && messageId!.trim().isEmpty) {
      return false;
    }
    if (turnNumber != null && turnNumber! <= 0) {
      return false;
    }
    final trimmedHandle = handle.trim();
    if (trimmedHandle.isEmpty ||
        TrajectoryRefKind.fromToken(trimmedHandle) == null) {
      return false;
    }
    final colonIdx = trimmedHandle.indexOf(':');
    if (colonIdx == -1 || colonIdx + 1 >= trimmedHandle.length) {
      return false;
    }
    final payload = trimmedHandle.substring(colonIdx + 1).trim();
    if (payload.isEmpty) {
      return false;
    }
    if (trimmedHandle.startsWith('@turn:')) {
      final parsedTurn = int.tryParse(payload);
      if (parsedTurn == null || parsedTurn <= 0) {
        return false;
      }
    }
    return true;
  }

  /// Effective lifecycle resolution status, automatically degrading to
  /// [TrajectoryRefResolutionStatus.deletedOrObsolete] when the target handle or
  /// message identifier is empty or malformed.
  TrajectoryRefResolutionStatus get effectiveResolutionStatus {
    if (resolutionStatus != TrajectoryRefResolutionStatus.active) {
      return resolutionStatus;
    }
    if (!hasValidTargetIdentifier) {
      return TrajectoryRefResolutionStatus.deletedOrObsolete;
    }
    return TrajectoryRefResolutionStatus.active;
  }

  /// Returns the canonical target message ID if present on the reference or encoded in `@msg:` / `@think:`.
  String? get resolvedMessageId {
    final explicit = messageId?.trim();
    if (explicit != null && explicit.isNotEmpty) {
      return explicit;
    }
    final trimmed = handle.trim();
    if (trimmed.startsWith('@msg:')) {
      final raw = trimmed.substring(5).split('#').first.trim();
      return raw.isEmpty ? null : raw;
    }
    if (trimmed.startsWith('@think:')) {
      final raw = trimmed.substring(7).split('#').first.trim();
      return raw.isEmpty ? null : raw;
    }
    return null;
  }

  /// Returns the 1-based turn number if present on the reference or encoded in `@turn:N`.
  int? get resolvedTurnNumber {
    if (turnNumber != null && turnNumber! > 0) {
      return turnNumber;
    }
    final trimmed = handle.trim();
    if (trimmed.startsWith('@turn:')) {
      final parsed = int.tryParse(trimmed.substring(6).trim());
      if (parsed != null && parsed > 0) {
        return parsed;
      }
    }
    return null;
  }

  /// Safe non-empty identifier suitable for widget keys.
  String get safeKeyId {
    final cleanHandle = handle.trim();
    if (cleanHandle.isNotEmpty) {
      return cleanHandle;
    }
    final cleanMsg = messageId?.trim();
    if (cleanMsg != null && cleanMsg.isNotEmpty) {
      return cleanMsg;
    }
    return invalidFallbackKey;
  }

  TrajectoryRef copyWith({
    String? handle,
    TrajectoryRefKind? kind,
    String? title,
    String? snippet,
    String? messageId,
    int? turnNumber,
    TrajectoryRefResolutionStatus? resolutionStatus,
  }) {
    return TrajectoryRef(
      handle: handle ?? this.handle,
      kind: kind ?? this.kind,
      title: title ?? this.title,
      snippet: snippet ?? this.snippet,
      messageId: messageId ?? this.messageId,
      turnNumber: turnNumber ?? this.turnNumber,
      resolutionStatus: resolutionStatus ?? this.resolutionStatus,
    );
  }

  /// Reconciles this reference against the active branch message IDs and optional
  /// inactive sibling branch message IDs (`L150.G.3`).
  TrajectoryRef reconcileWithTrajectory({
    required Set<String> activeMessageIds,
    Set<String> inactiveBranchMessageIds = const <String>{},
    Map<String, int>? activeTurnNumbersByMessageId,
  }) {
    if (!hasValidTargetIdentifier) {
      return copyWith(
        resolutionStatus: TrajectoryRefResolutionStatus.deletedOrObsolete,
      );
    }
    if (kind == TrajectoryRefKind.workspaceFile ||
        kind == TrajectoryRefKind.subagent) {
      return copyWith(
        resolutionStatus: TrajectoryRefResolutionStatus.active,
      );
    }
    final String? targetMsgId = resolvedMessageId;
    if (targetMsgId != null) {
      if (activeMessageIds.contains(targetMsgId)) {
        final int? updatedTurn = activeTurnNumbersByMessageId?[targetMsgId];
        if (updatedTurn != null &&
            updatedTurn > 0 &&
            updatedTurn != turnNumber) {
          final String updatedHandle = handle.trim().startsWith('@turn:')
              ? '@turn:$updatedTurn'
              : handle;
          return copyWith(
            handle: updatedHandle,
            turnNumber: updatedTurn,
            resolutionStatus: TrajectoryRefResolutionStatus.active,
          );
        }
        return copyWith(
          resolutionStatus: TrajectoryRefResolutionStatus.active,
        );
      }
      if (inactiveBranchMessageIds.contains(targetMsgId)) {
        return copyWith(
          resolutionStatus: TrajectoryRefResolutionStatus.branchInactive,
        );
      }
      return copyWith(
        resolutionStatus: TrajectoryRefResolutionStatus.deletedOrObsolete,
      );
    }

    final int? targetTurn = resolvedTurnNumber;
    if (targetTurn != null) {
      if (activeTurnNumbersByMessageId != null) {
        if (activeTurnNumbersByMessageId.values.contains(targetTurn)) {
          return copyWith(
            resolutionStatus: TrajectoryRefResolutionStatus.active,
          );
        }
      } else if (targetTurn <= activeMessageIds.length) {
        return copyWith(
          resolutionStatus: TrajectoryRefResolutionStatus.active,
        );
      }
      if (inactiveBranchMessageIds.isNotEmpty &&
          targetTurn <=
              activeMessageIds.length + inactiveBranchMessageIds.length) {
        return copyWith(
          resolutionStatus: TrajectoryRefResolutionStatus.branchInactive,
        );
      }
      return copyWith(
        resolutionStatus: TrajectoryRefResolutionStatus.deletedOrObsolete,
      );
    }

    if (activeMessageIds.isEmpty) {
      return copyWith(
        resolutionStatus: inactiveBranchMessageIds.isNotEmpty
            ? TrajectoryRefResolutionStatus.branchInactive
            : TrajectoryRefResolutionStatus.deletedOrObsolete,
      );
    }
    return copyWith(resolutionStatus: TrajectoryRefResolutionStatus.active);
  }

  /// Resolves the lifecycle status of a [TrajectoryQuoteLink] against the active
  /// branch message IDs and optional inactive sibling branch message IDs (`L150.G.3`).
  static TrajectoryRefResolutionStatus resolveQuoteLinkStatus(
    TrajectoryQuoteLink link, {
    required Set<String> activeMessageIds,
    Set<String> inactiveBranchMessageIds = const <String>{},
  }) {
    final String targetId = link.messageId.trim();
    if (targetId.isEmpty ||
        (link.turnNumber != null && link.turnNumber! <= 0)) {
      return TrajectoryRefResolutionStatus.deletedOrObsolete;
    }
    if (activeMessageIds.contains(targetId)) {
      return TrajectoryRefResolutionStatus.active;
    }
    if (inactiveBranchMessageIds.contains(targetId)) {
      return TrajectoryRefResolutionStatus.branchInactive;
    }
    return TrajectoryRefResolutionStatus.deletedOrObsolete;
  }

  /// Extracts all unique trajectory reference tokens (`@turn:...`, `@msg:...`, `@think:...`, `@tool:...`, `@artifact:...`) from a message string.
  static List<String> extractHandles(String text) {
    final results = <String>[];
    final words = text.split(RegExp(r'\s+'));
    for (final word in words) {
      final cleaned = word.replaceAll(
        RegExp(r'^[,.;:?!()\[\]"\x27]+|[.,;:?!()\[\]"\x27]+$'),
        '',
      );
      if (TrajectoryRefKind.fromToken(cleaned) != null &&
          !results.contains(cleaned)) {
        results.add(cleaned);
      }
    }
    return results;
  }

  static String _truncateSnippet(
    String input, {
    int maxChars = defaultMaxSnippetChars,
  }) {
    final normalized = input
        .split('\n')
        .map((l) => l.trim())
        .where((l) => l.isNotEmpty)
        .join(' ');
    if (normalized.length <= maxChars) {
      return normalized;
    }
    return '${normalized.substring(0, maxChars)}…';
  }

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) return true;
    return other is TrajectoryRef &&
        other.handle == handle &&
        other.kind == kind &&
        other.title == title &&
        other.snippet == snippet &&
        other.messageId == messageId &&
        other.turnNumber == turnNumber &&
        other.resolutionStatus == resolutionStatus;
  }

  @override
  int get hashCode => Object.hash(
        handle,
        kind,
        title,
        snippet,
        messageId,
        turnNumber,
        resolutionStatus,
      );
}
