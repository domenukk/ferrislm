import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/widgets/flm_commentable_selection_area.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../review/diff_view.dart';
import '../../review/review_models.dart';
import '../../swarm/collapsible_swarm_transcript_card.dart';
import '../../tool/models/tool_execution.dart';
import '../../tool/models/tool_lifecycle.dart';
import '../../tool/models/tool_visualization.dart' as tool_viz;

/// Strongly-typed classification of tool invocations for progressive disclosure (`L134.B.1`).
enum ToolMutationKind {
  editFile(
    canonicalName: 'edit_file',
    verbLabel: 'Edited',
    glyph: OnboardingSvgGlyph.editPen,
    icon: Icons.edit_note_rounded,
    isFileMutation: true,
  ),
  writeFile(
    canonicalName: 'write_file',
    verbLabel: 'Wrote',
    glyph: OnboardingSvgGlyph.fileNote,
    icon: Icons.note_add_outlined,
    isFileMutation: true,
  ),
  applyPatch(
    canonicalName: 'apply_patch',
    verbLabel: 'Patched',
    glyph: OnboardingSvgGlyph.diffCompare,
    icon: Icons.difference_outlined,
    isFileMutation: true,
  ),
  readOnlyExploration(
    canonicalName: 'read_file',
    verbLabel: 'Read',
    glyph: OnboardingSvgGlyph.bookMemory,
    icon: Icons.menu_book_outlined,
    isFileMutation: false,
  ),
  shellCommand(
    canonicalName: 'shell',
    verbLabel: 'Ran',
    glyph: OnboardingSvgGlyph.terminal,
    icon: Icons.terminal_rounded,
    isFileMutation: false,
  ),
  subagentInvocation(
    canonicalName: 'subagent',
    verbLabel: 'Subagent',
    glyph: OnboardingSvgGlyph.moeRouter,
    icon: Icons.hub_outlined,
    isFileMutation: false,
  ),
  webAppPreview(
    canonicalName: 'webview_inspect',
    verbLabel: 'Previewed',
    glyph: OnboardingSvgGlyph.globe,
    icon: Icons.web_rounded,
    isFileMutation: false,
  ),
  otherTool(
    canonicalName: 'tool',
    verbLabel: 'Executed',
    glyph: OnboardingSvgGlyph.taskList,
    icon: Icons.build_circle_outlined,
    isFileMutation: false,
  );

  final String canonicalName;
  final String verbLabel;
  final OnboardingSvgGlyph glyph;
  final IconData icon;
  final bool isFileMutation;

  const ToolMutationKind({
    required this.canonicalName,
    required this.verbLabel,
    required this.glyph,
    required this.icon,
    required this.isFileMutation,
  });

  /// Resolves a [ToolMutationKind] from a tool identifier without stringly-typed UI branching.
  static ToolMutationKind fromToolName(String rawName) {
    final normalized = rawName.trim().toLowerCase();
    return switch (normalized) {
      'edit_file' ||
      'file_edit' ||
      'replace_file_content' =>
        ToolMutationKind.editFile,
      'write_file' ||
      'file_write' ||
      'write_to_file' ||
      'create_file' =>
        ToolMutationKind.writeFile,
      'apply_patch' || 'patch_file' => ToolMutationKind.applyPatch,
      'read_file' ||
      'file_read' ||
      'view_file' ||
      'list_dir' ||
      'find_files' ||
      'glob' ||
      'grep' ||
      'search_web' ||
      'web_search' =>
        ToolMutationKind.readOnlyExploration,
      'shell' ||
      'bash' ||
      'run_command' ||
      'terminal_exec' ||
      'python' =>
        ToolMutationKind.shellCommand,
      'subagent' ||
      'spawn_subagent' ||
      'delegate_task' =>
        ToolMutationKind.subagentInvocation,
      'webview_inspect' => ToolMutationKind.webAppPreview,
      _ => ToolMutationKind.otherTool,
    };
  }
}

/// Progressive disclosure tier for an individual [ToolCallCard] (`L134.B.1`).
enum ToolDisclosureTier {
  tier1Pill(
    label: 'Compact',
    shortcutHint: 'Ctrl+O',
  ),
  tier2InlineDiff(
    label: 'Summary',
    shortcutHint: 'Enter',
  ),
  tier3ModalDiff(
    label: 'Details',
    shortcutHint: 'Esc',
  );

  final String label;
  final String shortcutHint;

  const ToolDisclosureTier({
    required this.label,
    required this.shortcutHint,
  });
}

/// Calm, flat progressive-disclosure card for a single [ToolExecution] (`L134.B.1`).
///
/// Wires [DiffView] directly into `edit_file`, `write_file`, and `apply_patch` tool executions,
/// and mounts [CollapsibleSwarmTranscriptCard] for delegated subagent runs.
class ToolCallCard extends StatefulWidget {
  final ToolExecution tool;
  final String turnId;
  final ToolDisclosureTier initialTier;
  final ValueChanged<FileChangeSet>? onOpenDiffDrawer;
  final ValueChanged<String>? onFocusSubagent;
  final ValueChanged<String>? onStopToolCall;
  final VoidCallback? onReference;

  const ToolCallCard({
    super.key,
    required this.tool,
    this.turnId = '1',
    this.initialTier = ToolDisclosureTier.tier1Pill,
    this.onOpenDiffDrawer,
    this.onFocusSubagent,
    this.onStopToolCall,
    this.onReference,
  });

  /// Builds a typed [FileChangeSet] from a completed, non-errored file-mutating [ToolExecution]
  /// (`edit_file`, `write_file`, `file_write`, `apply_patch`).
  static FileChangeSet? resolveFileChangeSet(
    ToolExecution tool, {
    String turnId = '1',
    DateTime? timestamp,
  }) {
    if (tool.lifecycle != ToolLifecycleState.done || tool.isError) {
      return null;
    }
    final kind = ToolMutationKind.fromToolName(tool.name);
    final viz = tool.visualization;
    if (viz is tool_viz.FileDiffVisualization) {
      return FileChangeSet.fromToolFileDiff(
        diff: viz,
        turnId: turnId,
        authorRunText: tool.name,
        timestamp: timestamp ?? DateTime.fromMillisecondsSinceEpoch(0),
      );
    }
    if (!kind.isFileMutation) {
      return null;
    }

    final extractedPath = _extractPathFromArgs(tool.rawArgs);
    final filePath =
        extractedPath ?? (tool.name.isNotEmpty ? tool.name : 'diff');
    final lines = <DiffLine>[];
    final sourceText =
        (tool.resultPreview != null && tool.resultPreview!.trim().isNotEmpty)
            ? tool.resultPreview!
            : tool.rawArgs;

    int oldLine = 1;
    int newLine = 1;
    bool hasDeltaLines = false;
    for (final rawLine in sourceText.split('\n')) {
      if (rawLine.startsWith('+++') ||
          rawLine.startsWith('---') ||
          rawLine.startsWith('@@')) {
        continue;
      }
      if (rawLine.startsWith('+')) {
        hasDeltaLines = true;
        lines.add(AddedDiffLine(
            newLineNumber: newLine++, text: rawLine.substring(1)));
      } else if (rawLine.startsWith('-')) {
        hasDeltaLines = true;
        lines.add(RemovedDiffLine(
            oldLineNumber: oldLine++, text: rawLine.substring(1)));
      } else if (rawLine.trim().isNotEmpty) {
        lines.add(ContextDiffLine(
          oldLineNumber: oldLine++,
          newLineNumber: newLine++,
          text: rawLine,
        ));
      }
    }
    if (!hasDeltaLines) {
      return null;
    }

    return FileChangeSet(
      turnId: turnId,
      authorRunText: tool.name,
      timestamp: timestamp ?? DateTime.fromMillisecondsSinceEpoch(0),
      isApproved: false,
      filePath: filePath,
      hunks: <DiffHunk>[
        DiffHunk(
          header:
              '@@ -1,${oldLine > 1 ? oldLine - 1 : 1} +1,${newLine > 1 ? newLine - 1 : 1} @@',
          lines: lines,
        ),
      ],
      comments: const <ReviewCommentModel>[],
    );
  }

  /// Collects unique [FileChangeSet]s across a conversation's messages, merging repeated edits
  /// to the same normalized file path so re-edits count as one unique modified file.
  static List<FileChangeSet> extractConversationChanges(
    Iterable<({String turnId, DateTime createdAt, List<ToolExecution> tools})>
        turns,
  ) {
    final List<FileChangeSet> rawChanges = <FileChangeSet>[];
    for (final turn in turns) {
      for (final tool in turn.tools) {
        final cs = resolveFileChangeSet(
          tool,
          turnId: turn.turnId,
          timestamp: turn.createdAt,
        );
        if (cs != null) {
          rawChanges.add(cs);
        }
      }
    }
    return FileChangeSet.mergeByPath(rawChanges);
  }

  static String? _extractPathFromArgs(String rawArgs) {
    final pathMatch =
        RegExp(r'"(?:path|file_path|target_file)"\s*:\s*"([^"]+)"')
            .firstMatch(rawArgs);
    if (pathMatch != null) {
      return pathMatch.group(1);
    }
    final trimmed = rawArgs.trim();
    if (trimmed.isNotEmpty && !trimmed.startsWith('{')) {
      return trimmed.split(RegExp(r'\s+')).first;
    }
    return null;
  }

  @override
  State<ToolCallCard> createState() => _ToolCallCardState();
}

class _ToolCallCardState extends State<ToolCallCard> {
  static const double _cardSurfaceAlpha = 0.42;
  static const double _actionBtnMinWidth = 26.0;
  static const double _actionBtnMinHeight = 24.0;
  static const double _inlineDiffHeight = 240.0;
  static const double _modalDiffHeight = 360.0;

  late ToolDisclosureTier _tier = widget.initialTier;

  void _cycleTier() {
    setState(() {
      _tier = switch (_tier) {
        ToolDisclosureTier.tier1Pill => ToolDisclosureTier.tier2InlineDiff,
        ToolDisclosureTier.tier2InlineDiff => ToolDisclosureTier.tier1Pill,
        ToolDisclosureTier.tier3ModalDiff => ToolDisclosureTier.tier1Pill,
      };
    });
  }

  String _formatPillSummary(ToolMutationKind kind, FileChangeSet? changeSet) {
    final durationSuffix = widget.tool.duration != null
        ? ' (${(widget.tool.duration!.inMilliseconds / 1000.0).toStringAsFixed(1)}s, exit ${widget.tool.isError ? 1 : 0})'
        : (widget.tool.isError ? ' (exit 1)' : '');
    return switch (kind) {
      ToolMutationKind.editFile ||
      ToolMutationKind.writeFile ||
      ToolMutationKind.applyPatch =>
        '${kind.verbLabel} ${changeSet?.filePath ?? "file"} (+${changeSet?.totalLinesAdded ?? 0} -${changeSet?.totalLinesRemoved ?? 0})',
      ToolMutationKind.readOnlyExploration =>
        'Read ${ToolCallCard._extractPathFromArgs(widget.tool.rawArgs) ?? "file"}',
      ToolMutationKind.shellCommand =>
        'Ran ${widget.tool.rawArgs.isEmpty ? widget.tool.name : widget.tool.rawArgs}$durationSuffix',
      ToolMutationKind.subagentInvocation => 'Subagent · ${widget.tool.name}',
      ToolMutationKind.webAppPreview => '${kind.verbLabel} WebView',
      ToolMutationKind.otherTool => '${kind.verbLabel} ${widget.tool.name}',
    };
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final kind = ToolMutationKind.fromToolName(widget.tool.name);
    final changeSet = ToolCallCard.resolveFileChangeSet(
      widget.tool,
      turnId: widget.turnId,
    );
    final pillSummary = _formatPillSummary(kind, changeSet);

    return Container(
      key: Key('tool_call_card_${widget.tool.id}'),
      margin:
          const EdgeInsets.symmetric(vertical: LayoutConstants.spacingMicro),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow.withValues(
          alpha: _cardSurfaceAlpha,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          _buildHeaderRow(context, theme, kind, changeSet, pillSummary),
          _buildExpandedBody(context, theme, kind, changeSet),
        ],
      ),
    );
  }

  Widget _buildHeaderRow(
    BuildContext context,
    ThemeData theme,
    ToolMutationKind kind,
    FileChangeSet? changeSet,
    String pillSummary,
  ) {
    final bool isExpanded = _tier != ToolDisclosureTier.tier1Pill;
    final Color restingColor = theme.colorScheme.onSurfaceVariant;
    final Color leadIconColor =
        widget.tool.isError ? theme.colorScheme.error : restingColor;
    const BoxConstraints compactActionConstraints = BoxConstraints(
      minWidth: _actionBtnMinWidth,
      minHeight: _actionBtnMinHeight,
    );

    return Tooltip(
      message: '${_tier.label} (${_tier.shortcutHint})',
      child: InkWell(
        key: Key('tool_call_card_header_${widget.tool.id}'),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        onTap: _cycleTier,
        child: Padding(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall,
            vertical: LayoutConstants.spacingFine,
          ),
          child: Row(
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: kind.glyph,
                fallbackIcon: kind.icon,
                size: LayoutConstants.iconSizeSmall,
                color: leadIconColor,
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                child: Text(
                  pillSummary,
                  style: theme.textTheme.labelMedium?.copyWith(
                    color: restingColor,
                    fontWeight: FontWeight.w500,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                  overflow: TextOverflow.ellipsis,
                ),
              ),
              if (widget.tool.lifecycle.isInFlight &&
                  widget.onStopToolCall != null)
                Tooltip(
                  message: StringConstants.stop,
                  child: IconButton(
                    key: Key('tool_call_stop_${widget.tool.id}'),
                    icon: OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.stopSquare,
                      fallbackIcon: Icons.stop_rounded,
                      size: LayoutConstants.iconSizeMiniStandard,
                      color: restingColor,
                    ),
                    visualDensity: VisualDensity.compact,
                    padding: const EdgeInsets.symmetric(
                      horizontal: LayoutConstants.spacingTiny,
                    ),
                    constraints: compactActionConstraints,
                    onPressed: () => widget.onStopToolCall!(widget.tool.id),
                  ),
                ),
              if (widget.onReference != null)
                Tooltip(
                  message: StringConstants.referenceTool,
                  child: IconButton(
                    key: Key('tool_call_reference_${widget.tool.id}'),
                    icon: OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.linkChain,
                      fallbackIcon: Icons.alternate_email_rounded,
                      size: LayoutConstants.iconSizeMiniStandard,
                      color: restingColor,
                    ),
                    visualDensity: VisualDensity.compact,
                    padding: const EdgeInsets.symmetric(
                      horizontal: LayoutConstants.spacingTiny,
                    ),
                    constraints: compactActionConstraints,
                    onPressed: widget.onReference,
                  ),
                ),
              if (changeSet != null && widget.onOpenDiffDrawer != null)
                Tooltip(
                  message: StringConstants.reviewDiff,
                  child: IconButton(
                    key: Key('tool_call_open_diff_drawer_${widget.tool.id}'),
                    icon: OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.diffCompare,
                      fallbackIcon: Icons.difference_outlined,
                      size: LayoutConstants.iconSizeMiniStandard,
                      color: restingColor,
                    ),
                    visualDensity: VisualDensity.compact,
                    padding: const EdgeInsets.symmetric(
                      horizontal: LayoutConstants.spacingTiny,
                    ),
                    constraints: compactActionConstraints,
                    onPressed: () => widget.onOpenDiffDrawer!(changeSet),
                  ),
                ),
              OnboardingSvgIcon(
                glyph: isExpanded
                    ? OnboardingSvgGlyph.chevronUp
                    : OnboardingSvgGlyph.chevronDown,
                fallbackIcon: isExpanded
                    ? Icons.expand_more_rounded
                    : Icons.chevron_right_rounded,
                size: LayoutConstants.iconSizeSmall,
                color: restingColor,
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildExpandedBody(
    BuildContext context,
    ThemeData theme,
    ToolMutationKind kind,
    FileChangeSet? changeSet,
  ) {
    return switch (_tier) {
      ToolDisclosureTier.tier1Pill => const SizedBox.shrink(),
      ToolDisclosureTier.tier2InlineDiff ||
      ToolDisclosureTier.tier3ModalDiff =>
        Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            if (changeSet != null)
              SizedBox(
                key: Key('tool_call_mounted_diff_view_${widget.tool.id}'),
                height: _tier == ToolDisclosureTier.tier3ModalDiff
                    ? _modalDiffHeight
                    : _inlineDiffHeight,
                child: DiffView(
                  changeSet: changeSet,
                  onAddComment: (DiffLine line, String commentText) {
                    if (!mounted) return;
                    final int lineNumber =
                        line.newLineNumber ?? line.oldLineNumber ?? 1;
                    FlmCommentableSelectionArea.tryAttachLineComment(
                      context,
                      filePath: changeSet.filePath,
                      lineNumber: lineNumber,
                      lineContent: line.text,
                      commentText: commentText,
                      isDiffAddition: line is AddedDiffLine,
                      isDiffDeletion: line is RemovedDiffLine,
                    );
                  },
                ),
              )
            else if (kind == ToolMutationKind.subagentInvocation)
              Padding(
                padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
                child: CollapsibleSwarmTranscriptCard(
                  role: widget.tool.name,
                  summary: widget.tool.resultPreview ?? widget.tool.rawArgs,
                  artifactRefs: const <String>[],
                  totalCostTokens: 0,
                  tokensPerSecond: 0.0,
                ),
              )
            else
              Padding(
                padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
                child: Text(
                  widget.tool.resultPreview ?? widget.tool.rawArgs,
                  style: theme.textTheme.bodySmall,
                ),
              ),
          ],
        ),
    };
  }
}
