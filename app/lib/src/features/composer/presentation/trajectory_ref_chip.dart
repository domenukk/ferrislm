import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/markdown/flm_inline_code_span_chip.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../project/presentation/workspace_browser.dart';
import '../models/trajectory_ref.dart';

/// Subtle inline badge indicating that a [TrajectoryRef] points to an inactive
/// conversation branch or a deleted/invalid message (`L150.G.3`).
class TrajectoryRefStatusBadge extends StatelessWidget {
  static const double _badgeHorizontalPadding = 5.0;
  static const double _badgeVerticalPadding = 1.5;
  static const double _badgeIconSize = 11.5;
  static const double _badgeIconGap = 3.0;
  static const double _badgeFontSize = 10.0;
  static const double _badgeBgOpacity = 0.16;

  final TrajectoryRefResolutionStatus status;

  const TrajectoryRefStatusBadge({
    super.key,
    required this.status,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final Color tone = status.isDeletedOrObsolete
        ? theme.colorScheme.error
        : status.accentColor;

    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: _badgeHorizontalPadding,
        vertical: _badgeVerticalPadding,
      ),
      decoration: BoxDecoration(
        color: tone.withValues(alpha: _badgeBgOpacity),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(status.statusIcon, size: _badgeIconSize, color: tone),
          const SizedBox(width: _badgeIconGap),
          Text(
            status.badgeLabel,
            style: theme.textTheme.labelSmall?.copyWith(
              fontSize: _badgeFontSize,
              fontWeight: FontWeight.w700,
              color: tone,
            ),
          ),
        ],
      ),
    );
  }
}

/// Interactive pill chip representing a structured trajectory reference in the composer tray.
class TrajectoryRefChip extends StatelessWidget {
  static const String fallbackInvalidRefLabel = 'Unresolved ref';
  static const double _chipVerticalPadding = 4.0;
  static const double _leadingIconSize = 13.5;
  static const double _actionIconSize = 14.0;
  static const double _jumpIconSize = 12.5;
  static const double _closeButtonPadding = 2.0;
  static const double _activeLabelMaxWidth = 180.0;
  static const double _degradedLabelMaxWidth = 140.0;
  static const double _activeBgOpacity = 0.12;
  static const double _degradedBgOpacity = 0.08;
  static const double _degradedTextOpacity = 0.78;

  final TrajectoryRef reference;
  final VoidCallback onRemove;
  final ValueChanged<String>? onJumpToMessage;
  final Set<String>? activeMessageIds;
  final Set<String>? inactiveBranchMessageIds;

  const TrajectoryRefChip({
    super.key,
    required this.reference,
    required this.onRemove,
    this.onJumpToMessage,
    this.activeMessageIds,
    this.inactiveBranchMessageIds,
  });

  /// Computes the effective [TrajectoryRefResolutionStatus] for [reference],
  /// reconciling against [activeMessageIds] and [inactiveBranchMessageIds] when supplied.
  TrajectoryRefResolutionStatus resolveEffectiveStatus() {
    final String cleanHandle = reference.handle.trim();
    if ((cleanHandle.startsWith(_fileHandlePrefix) ||
            cleanHandle.startsWith(_subagentHandlePrefix) ||
            cleanHandle.startsWith(_agentHandlePrefix)) &&
        cleanHandle.split(':').last.trim().isNotEmpty &&
        reference.resolutionStatus == TrajectoryRefResolutionStatus.active) {
      return TrajectoryRefResolutionStatus.active;
    }
    if (activeMessageIds != null) {
      return reference
          .reconcileWithTrajectory(
            activeMessageIds: activeMessageIds!,
            inactiveBranchMessageIds:
                inactiveBranchMessageIds ?? const <String>{},
          )
          .effectiveResolutionStatus;
    }
    return reference.effectiveResolutionStatus;
  }

  static const String _fileHandlePrefix = '@file:';
  static const String _subagentHandlePrefix = '@subagent:';
  static const String _agentHandlePrefix = '@agent:';

  static String _compactChipLabel(TrajectoryRef reference) {
    final String cleanHandle = reference.handle.trim();
    if (cleanHandle.startsWith(_fileHandlePrefix)) {
      final String filePart =
          cleanHandle.substring(_fileHandlePrefix.length).trim();
      if (filePart.isNotEmpty) {
        return FlmInlineCodeSpanChip.formatFilenameOnlyLabel(cleanHandle);
      }
    }
    if (cleanHandle.startsWith(_subagentHandlePrefix) ||
        cleanHandle.startsWith(_agentHandlePrefix)) {
      final String rawSub = reference.title.trim();
      for (final String prefix in const <String>[
        'Subagent · ',
        'Agent · ',
      ]) {
        if (rawSub.startsWith(prefix)) {
          final String stripped = rawSub.substring(prefix.length).trim();
          if (stripped.isNotEmpty) {
            return stripped;
          }
        }
      }
      final String target = cleanHandle.split(':').last.trim();
      if (rawSub.isNotEmpty &&
          rawSub != '${reference.kind.displayName} ($cleanHandle)') {
        return rawSub;
      }
      if (target.isNotEmpty) {
        return '@$target';
      }
    }
    final String raw = reference.title.trim();
    if (raw.isNotEmpty) {
      for (final String prefix in const <String>[
        'Tool · ',
        'Workspace Script · ',
        'Workspace File · ',
        'Script Output · ',
        'Artifact · ',
        'Reasoning · ',
        'Thought · ',
        'Message · ',
        'Subagent · ',
        'Agent · ',
      ]) {
        if (raw.startsWith(prefix)) {
          final String stripped = raw.substring(prefix.length).trim();
          if (stripped.isNotEmpty) {
            return stripped;
          }
        }
      }
      return raw;
    }
    if (cleanHandle.isNotEmpty) {
      return cleanHandle;
    }
    return fallbackInvalidRefLabel;
  }

  static String _buildTooltipMessage(
    TrajectoryRef reference,
    TrajectoryRefResolutionStatus status,
  ) {
    final String label = _compactChipLabel(reference);
    if (status.isDegraded) {
      return '$label — ${status.tooltipSummary}';
    }
    final String cleanHandle = reference.handle.trim();
    if (cleanHandle.startsWith(_fileHandlePrefix)) {
      final String fullPath =
          FlmInlineCodeSpanChip.extractCleanFilePath(cleanHandle);
      return '$label ($fullPath · $cleanHandle)';
    }
    return cleanHandle.isEmpty ? label : '$label ($cleanHandle)';
  }

  List<Widget> _buildTrailingChipControls(
    ThemeData theme,
    TrajectoryRefResolutionStatus status,
    Color baseAccent,
    bool isDegraded,
    bool canJump,
    String? targetMessageId,
  ) {
    return <Widget>[
      if (isDegraded) ...<Widget>[
        const SizedBox(width: LayoutConstants.spacingTiny),
        TrajectoryRefStatusBadge(
          key: Key('trajectory_ref_warning_badge_${reference.safeKeyId}'),
          status: status,
        ),
      ] else if (canJump) ...<Widget>[
        const SizedBox(width: LayoutConstants.spacingTiny),
        InkWell(
          key: Key('trajectory_ref_jump_${reference.safeKeyId}'),
          onTap: () => onJumpToMessage!(targetMessageId!),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          child: Padding(
            padding: const EdgeInsets.all(_closeButtonPadding),
            child: Icon(
              Icons.north_east_rounded,
              size: _jumpIconSize,
              color: baseAccent,
            ),
          ),
        ),
      ],
      const SizedBox(width: LayoutConstants.spacingTiny),
      InkWell(
        key: Key('trajectory_ref_remove_${reference.safeKeyId}'),
        onTap: onRemove,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        child: Padding(
          padding: const EdgeInsets.all(_closeButtonPadding),
          child: Icon(
            Icons.close,
            size: _actionIconSize,
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      ),
    ];
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final status = resolveEffectiveStatus();
    final isDegraded = status.isDegraded;
    final Color baseAccent = isDegraded
        ? (status.isDeletedOrObsolete
            ? theme.colorScheme.outline
            : status.accentColor)
        : reference.kind.badgeColor;
    final String cleanHandle = reference.handle.trim();
    final bool isFileRef = cleanHandle.startsWith(_fileHandlePrefix);
    final bool isSubagentRef = cleanHandle.startsWith(_subagentHandlePrefix) ||
        cleanHandle.startsWith(_agentHandlePrefix);
    final IconData leadingIcon = isSubagentRef
        ? Icons.smart_toy_outlined
        : (isFileRef ? Icons.insert_drive_file_outlined : reference.kind.icon);
    final String? targetMessageId = reference.resolvedMessageId;
    final bool canJump =
        status.isActive && targetMessageId != null && onJumpToMessage != null;

    return Tooltip(
      message: _buildTooltipMessage(reference, status),
      child: Material(
        color: baseAccent.withValues(
          alpha: isDegraded ? _degradedBgOpacity : _activeBgOpacity,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        child: InkWell(
          key: Key('trajectory_ref_chip_${reference.safeKeyId}'),
          onTap: () {
            if (isFileRef) {
              openWorkspaceFileInWorkbench(
                context,
                FlmInlineCodeSpanChip.extractCleanFilePath(cleanHandle),
              );
              return;
            }
            if (canJump) {
              onJumpToMessage!(targetMessageId);
              return;
            }
            TrajectoryRefPreviewDialog.show(
              context,
              reference.copyWith(resolutionStatus: status),
              onJumpToMessage: onJumpToMessage,
            );
          },
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          child: Container(
            padding: const EdgeInsets.only(
              left: LayoutConstants.spacingSmall,
              right: LayoutConstants.spacingTiny,
              top: _chipVerticalPadding,
              bottom: _chipVerticalPadding,
            ),
            decoration: BoxDecoration(
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Icon(
                  leadingIcon,
                  size: _leadingIconSize,
                  color: baseAccent,
                ),
                const SizedBox(width: LayoutConstants.spacingTiny),
                Flexible(
                  child: ConstrainedBox(
                    constraints: BoxConstraints(
                      maxWidth: isDegraded
                          ? _degradedLabelMaxWidth
                          : _activeLabelMaxWidth,
                    ),
                    child: Text(
                      _compactChipLabel(reference),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.labelSmall?.copyWith(
                        fontWeight: FontWeight.w600,
                        color: isDegraded
                            ? theme.colorScheme.onSurface
                                .withValues(alpha: _degradedTextOpacity)
                            : theme.colorScheme.onSurface,
                      ),
                    ),
                  ),
                ),
                ..._buildTrailingChipControls(
                  theme,
                  status,
                  baseAccent,
                  isDegraded,
                  canJump,
                  targetMessageId,
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

/// Clickable inline badge rendered inside a `MessageBubble` when a message references trajectory items (`@turn:N`, `@think:id`, `@tool:id`, `@artifact:id`).
class TrajectoryRefBadge extends StatelessWidget {
  static const double _badgeVerticalPadding = 3.0;
  static const double _badgeIconSize = 13.0;
  static const double _badgeBgOpacity = 0.12;
  static const double _darkPrimaryBubbleBgOpacity = 0.28;
  static const double _lightPrimaryBubbleBgOpacity = 0.11;

  final String handle;
  final String? previewSnippet;
  final TrajectoryRefResolutionStatus? resolutionStatus;
  final ValueChanged<String>? onJumpToMessage;
  final bool isOnPrimaryBubble;

  const TrajectoryRefBadge({
    super.key,
    required this.handle,
    this.previewSnippet,
    this.resolutionStatus,
    this.onJumpToMessage,
    this.isOnPrimaryBubble = false,
  });

  static String _friendlyBadgeLabel(String handle) {
    final String cleaned = handle.trim();
    if (cleaned.isEmpty) {
      return TrajectoryRefChip.fallbackInvalidRefLabel;
    }
    if (cleaned.startsWith(TrajectoryRefChip._fileHandlePrefix)) {
      final String target =
          cleaned.substring(TrajectoryRefChip._fileHandlePrefix.length).trim();
      return target.isEmpty
          ? 'File (unresolved)'
          : FlmInlineCodeSpanChip.formatFilenameOnlyLabel(cleaned);
    }
    if (cleaned.startsWith(TrajectoryRefChip._subagentHandlePrefix) ||
        cleaned.startsWith(TrajectoryRefChip._agentHandlePrefix)) {
      final String target = cleaned.split(':').last.trim();
      return target.isEmpty ? 'Subagent (unresolved)' : '@$target';
    }
    if (cleaned.startsWith('@turn:')) {
      final String target = cleaned.substring(6).trim();
      return target.isEmpty ? 'Turn (unresolved)' : 'Turn #$target';
    }
    if (cleaned.startsWith('@msg:')) {
      final String target = cleaned.substring(5).trim();
      return target.isEmpty ? 'Message (unresolved)' : 'Msg · $target';
    }
    if (cleaned.startsWith('@tool:')) {
      final String target = cleaned.substring(6).trim();
      return target.isEmpty ? 'Tool (unresolved)' : 'Tool · $target';
    }
    if (cleaned.startsWith('@think:')) {
      final String target = cleaned.substring(7).trim();
      return target.isEmpty ? 'Reasoning (unresolved)' : 'Reasoning · $target';
    }
    if (cleaned.startsWith('@thought:')) {
      final String target = cleaned.substring(9).trim();
      return target.isEmpty ? 'Reasoning (unresolved)' : 'Reasoning · $target';
    }
    if (cleaned.startsWith('@artifact:')) {
      final String target = cleaned.substring(10).trim();
      return target.isEmpty ? 'Artifact (unresolved)' : 'Artifact · $target';
    }
    if (cleaned.startsWith('@script:')) {
      final String target = cleaned.substring(8).trim();
      return target.isEmpty ? 'Script (unresolved)' : 'Script · $target';
    }
    if (cleaned.startsWith('@output:')) {
      final String target = cleaned.substring(8).trim();
      return target.isEmpty ? 'Output (unresolved)' : 'Output · $target';
    }
    if (cleaned.startsWith('@selection:')) {
      final String target = cleaned.substring(11).trim();
      return target.isEmpty ? 'Selection (unresolved)' : 'Selection · $target';
    }
    return cleaned;
  }

  static OnboardingSvgGlyph _glyphFor({
    required bool isFileRef,
    required bool isSubagentRef,
    required TrajectoryRefKind kind,
  }) {
    if (isFileRef) return OnboardingSvgGlyph.fileNote;
    if (isSubagentRef) return OnboardingSvgGlyph.moeRouter;
    return switch (kind) {
      TrajectoryRefKind.thought => OnboardingSvgGlyph.reasoningSpark,
      TrajectoryRefKind.toolCall => OnboardingSvgGlyph.terminal,
      TrajectoryRefKind.artifact => OnboardingSvgGlyph.fileNote,
      TrajectoryRefKind.workspaceFile => OnboardingSvgGlyph.fileNote,
      TrajectoryRefKind.subagent => OnboardingSvgGlyph.moeRouter,
      TrajectoryRefKind.message => OnboardingSvgGlyph.linkChain,
    };
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;
    final String cleanedHandle = handle.trim();
    final bool isFileRef =
        cleanedHandle.startsWith(TrajectoryRefChip._fileHandlePrefix);
    final bool isSubagentRef =
        cleanedHandle.startsWith(TrajectoryRefChip._subagentHandlePrefix) ||
            cleanedHandle.startsWith(TrajectoryRefChip._agentHandlePrefix);
    final String cleanFilePath = isFileRef
        ? FlmInlineCodeSpanChip.extractCleanFilePath(cleanedHandle)
        : '';
    final kind =
        TrajectoryRefKind.fromToken(handle) ?? TrajectoryRefKind.message;
    final String badgeLabel = _friendlyBadgeLabel(handle);
    final String resolvedTitle = isFileRef
        ? 'Workspace File · $cleanFilePath'
        : (isSubagentRef
            ? 'Subagent · $badgeLabel'
            : '${kind.displayName} ($handle)');
    final refModel = TrajectoryRef(
      handle: handle,
      kind: kind,
      title: resolvedTitle,
      snippet: previewSnippet ??
          (isFileRef
              ? 'Workspace file $cleanFilePath ($cleanedHandle)'
              : (isSubagentRef
                  ? 'Subagent conversation reference $cleanedHandle.'
                  : 'Quote $handle from this conversation.')),
      resolutionStatus:
          resolutionStatus ?? TrajectoryRefResolutionStatus.active,
    );
    final bool hasCustomNonDegradedKind = (isFileRef &&
            cleanFilePath.isNotEmpty) ||
        (isSubagentRef && cleanedHandle.split(':').last.trim().isNotEmpty) ||
        ((cleanedHandle.startsWith('@thought:') ||
                cleanedHandle.startsWith('@script:') ||
                cleanedHandle.startsWith('@output:') ||
                cleanedHandle.startsWith('@selection:')) &&
            cleanedHandle.split(':').last.trim().isNotEmpty);
    final TrajectoryRefResolutionStatus effectiveStatus =
        (resolutionStatus == null && hasCustomNonDegradedKind)
            ? TrajectoryRefResolutionStatus.active
            : refModel.effectiveResolutionStatus;
    final accentColor = effectiveStatus.isDegraded
        ? effectiveStatus.accentColor
        : kind.badgeColor;
    final (Color pillBg, Color pillFg) = isOnPrimaryBubble
        ? (isDark
            ? (
                Colors.black.withValues(alpha: _darkPrimaryBubbleBgOpacity),
                ThemeConstants.darkOnPrimaryBubble,
              )
            : (
                theme.colorScheme.onPrimaryContainer.withValues(
                  alpha: _lightPrimaryBubbleBgOpacity,
                ),
                theme.colorScheme.onPrimaryContainer,
              ))
        : (accentColor.withValues(alpha: _badgeBgOpacity), accentColor);
    final IconData badgeIcon = isSubagentRef
        ? Icons.smart_toy_outlined
        : (isFileRef ? Icons.insert_drive_file_outlined : kind.icon);

    final Widget pillBox = Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: _badgeVerticalPadding,
      ),
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: _glyphFor(
              isFileRef: isFileRef,
              isSubagentRef: isSubagentRef,
              kind: kind,
            ),
            fallbackIcon: badgeIcon,
            size: _badgeIconSize,
            color: pillFg,
          ),
          const SizedBox(width: LayoutConstants.spacingTiny),
          Text(
            badgeLabel,
            style: theme.textTheme.labelSmall?.copyWith(
              fontWeight: FontWeight.w600,
              color: pillFg,
            ),
          ),
          if (effectiveStatus.isDegraded) ...<Widget>[
            const SizedBox(width: LayoutConstants.spacingTiny),
            TrajectoryRefStatusBadge(status: effectiveStatus),
          ],
        ],
      ),
    );

    final Widget interactiveBadge = Tooltip(
      message: isFileRef ? '$badgeLabel ($cleanFilePath)' : resolvedTitle,
      child: Material(
        color: pillBg,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        child: InkWell(
          key: Key('trajectory_ref_badge_${refModel.safeKeyId}'),
          onTap: () {
            if (isFileRef) {
              openWorkspaceFileInWorkbench(context, cleanFilePath);
              return;
            }
            final String? targetId = refModel.resolvedMessageId;
            if (effectiveStatus.isActive &&
                targetId != null &&
                onJumpToMessage != null) {
              onJumpToMessage!(targetId);
              return;
            }
            TrajectoryRefPreviewDialog.show(
              context,
              refModel.copyWith(resolutionStatus: effectiveStatus),
              onJumpToMessage: onJumpToMessage,
            );
          },
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          child: pillBox,
        ),
      ),
    );

    return Draggable<TrajectoryRef>(
      data: refModel,
      feedback: Material(
        color: Colors.transparent,
        child: pillBox,
      ),
      child: interactiveBadge,
    );
  }
}

/// Dialog presenting the full preview snippet of a trajectory reference.
class TrajectoryRefPreviewDialog extends StatelessWidget {
  static const double _dialogContentWidth = 480.0;
  static const double _snippetFontSize = 12.5;
  static const double _surfaceOpacity = 0.5;

  final TrajectoryRef reference;
  final ValueChanged<String>? onJumpToMessage;

  const TrajectoryRefPreviewDialog({
    super.key,
    required this.reference,
    this.onJumpToMessage,
  });

  static Future<void> show(
    BuildContext context,
    TrajectoryRef reference, {
    ValueChanged<String>? onJumpToMessage,
  }) {
    return showDialog<void>(
      context: context,
      builder: (ctx) => TrajectoryRefPreviewDialog(
        reference: reference,
        onJumpToMessage: onJumpToMessage,
      ),
    );
  }

  Widget _buildDialogTitle(
    ThemeData theme,
    TrajectoryRefResolutionStatus status,
    Color accentColor,
  ) {
    final String cleanHandle = reference.handle.trim();
    final bool isSubagentRef =
        cleanHandle.startsWith(TrajectoryRefChip._subagentHandlePrefix) ||
            cleanHandle.startsWith(TrajectoryRefChip._agentHandlePrefix);
    final bool isFileRef =
        cleanHandle.startsWith(TrajectoryRefChip._fileHandlePrefix);
    final IconData dialogIcon = isSubagentRef
        ? Icons.smart_toy_outlined
        : (isFileRef ? Icons.insert_drive_file_outlined : reference.kind.icon);
    return Row(
      children: <Widget>[
        Icon(dialogIcon, color: accentColor),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Text(
                reference.title.trim().isEmpty
                    ? TrajectoryRefChip.fallbackInvalidRefLabel
                    : reference.title,
                style: theme.textTheme.titleMedium?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),
              Text(
                reference.handle.trim().isEmpty
                    ? TrajectoryRef.invalidFallbackKey
                    : reference.handle,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  color: accentColor,
                ),
              ),
            ],
          ),
        ),
        if (status.isDegraded) TrajectoryRefStatusBadge(status: status),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final status = reference.effectiveResolutionStatus;
    final accentColor = reference.kind.badgeColor;
    final String? targetMessageId = reference.resolvedMessageId;
    final double screenWidth = MediaQuery.sizeOf(context).width;
    final bool isCompact = screenWidth < LayoutConstants.phoneBreakpoint;
    final bool canJump =
        status.isActive && targetMessageId != null && onJumpToMessage != null;

    return AlertDialog(
      insetPadding: EdgeInsets.symmetric(
        horizontal: isCompact ? 16.0 : 40.0,
        vertical: 24.0,
      ),
      actionsOverflowDirection: VerticalDirection.up,
      actionsOverflowButtonSpacing: LayoutConstants.spacingSmall,
      title: _buildDialogTitle(theme, status, accentColor),
      content: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: _dialogContentWidth),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            if (status.isDegraded)
              Padding(
                padding: const EdgeInsets.only(
                  bottom: LayoutConstants.spacingSmall,
                ),
                child: Text(
                  status.tooltipSummary,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ),
            Container(
              padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
              decoration: BoxDecoration(
                color: theme.colorScheme.surfaceContainerHighest.withValues(
                  alpha: _surfaceOpacity,
                ),
                borderRadius:
                    BorderRadius.circular(LayoutConstants.radiusMedium),
              ),
              child: SelectableText(
                reference.snippet,
                style: theme.textTheme.bodyMedium?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: _snippetFontSize,
                ),
              ),
            ),
          ],
        ),
      ),
      actions: <Widget>[
        if (canJump)
          TextButton.icon(
            key: const Key('trajectory_ref_dialog_jump_btn'),
            onPressed: () {
              Navigator.of(context).pop();
              onJumpToMessage!(targetMessageId);
            },
            icon: const Icon(
              Icons.north_east_rounded,
              size: LayoutConstants.iconSizeSmall,
            ),
            label: const Text('Jump to message'),
          ),
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(StringConstants.ok),
        ),
      ],
    );
  }
}
