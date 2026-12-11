import 'package:flutter/material.dart';

import '../../../core/constants/chat_screen_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../review/diff_view.dart';
import '../../review/recent_changes_view.dart';
import '../../review/review_models.dart';
import '../../tool/models/tool_execution.dart';
import '../models/chat_message.dart';
import 'chat_mounted_workbench_section.dart';
import 'grounded_smart_card.dart';
import 'markdown_renderer.dart';
import 'tool_call_card.dart';

export 'chat_mounted_workbench_section.dart';

/// Strongly-typed wire identifiers for search-oriented read-only exploration tools.
enum _ExplorationToolName {
  grep('grep'),
  glob('glob'),
  searchFiles('search_files'),
  codeSearch('codesearch'),
  webSearch('web_search');

  const _ExplorationToolName(this.wireName);

  final String wireName;

  static _ExplorationToolName? tryFromWire(String raw) {
    final String normalized = raw.trim().toLowerCase();
    for (final _ExplorationToolName tool in _ExplorationToolName.values) {
      if (tool.wireName == normalized) {
        return tool;
      }
    }
    return null;
  }
}

/// Progressive-disclosure message & turn wrapper (`L134.B.1`) that mounts:
/// - Tier 1A coalesced read-only exploration pill (`Explored N files · Searched M patterns`)
/// - Tier 1B topic-extracted auto-collapsing thinking header (`Thought · <topic>`)
/// - [ToolCallCard] with mounted [DiffView] for `edit_file` / `write_file` / `apply_patch`
/// - Collapsible per-turn summary bar mounting [RecentChangesView] with `Undo` (`Ctrl+X U`)
///   and `Redo` (`Ctrl+X R`) buttons.
class ChatMessageBubble extends StatefulWidget {
  final ChatMessage message;
  final String turnId;
  final VoidCallback? onUndoTurn;
  final VoidCallback? onRedoTurn;
  final ValueChanged<FileChangeSet>? onReviewFileDiff;
  final ValueChanged<String>? onFocusSubagent;

  const ChatMessageBubble({
    super.key,
    required this.message,
    this.turnId = '1',
    this.onUndoTurn,
    this.onRedoTurn,
    this.onReviewFileDiff,
    this.onFocusSubagent,
  });

  @override
  State<ChatMessageBubble> createState() => _ChatMessageBubbleState();
}

class _ChatMessageBubbleState extends State<ChatMessageBubble> {
  static const double _thinkingHeaderHeight = 20.0;
  static const double _thinkingSparkIconSize = 13.0;
  static const String _markdownHeadingPrefix = '#';
  static const String _lineBreak = '\n';
  static const String _defaultThinkingTopic = 'Thinking…';
  static final RegExp _headingPrefixRegex = RegExp(r'^#+\s*');
  static final RegExp _boldTopicRegex = RegExp(r'\*\*([^*]+)\*\*');

  TurnChangesDisclosureState _changesState =
      TurnChangesDisclosureState.collapsedBanner;
  FileChangeSet? _selectedChangeSet;
  bool _explorationExpanded = false;
  bool _thinkingExpanded = false;

  static String _extractThinkingTopic(String reasoningText) {
    for (final String rawLine in reasoningText.split(_lineBreak)) {
      final String trimmed = rawLine.trim();
      if (trimmed.startsWith(_markdownHeadingPrefix)) {
        final String heading =
            trimmed.replaceFirst(_headingPrefixRegex, '').trim();
        if (heading.isNotEmpty) {
          return heading;
        }
      }
      final RegExpMatch? boldMatch = _boldTopicRegex.firstMatch(trimmed);
      if (boldMatch != null) {
        final String topic = boldMatch.group(1)!.trim();
        if (topic.isNotEmpty) {
          return topic;
        }
      }
    }
    return _defaultThinkingTopic;
  }

  static String _formatExplorationPillLabel(
    List<ToolExecution> explorationTools,
  ) {
    int searchCount = 0;
    int readCount = 0;
    for (final ToolExecution tool in explorationTools) {
      if (_ExplorationToolName.tryFromWire(tool.name) != null) {
        searchCount += 1;
      } else {
        readCount += 1;
      }
    }
    if (readCount > 0 && searchCount > 0) {
      return 'Explored $readCount files · Searched $searchCount patterns';
    }
    if (searchCount > 0) {
      return 'Searched $searchCount patterns';
    }
    return 'Explored ${explorationTools.length} files';
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final tools = widget.message.tools;
    final explorationTools = tools
        .where(
          (t) =>
              ToolMutationKind.fromToolName(t.name) ==
              ToolMutationKind.readOnlyExploration,
        )
        .toList(growable: false);
    final actionTools = tools
        .where(
          (t) =>
              ToolMutationKind.fromToolName(t.name) !=
              ToolMutationKind.readOnlyExploration,
        )
        .toList(growable: false);

    final turnChanges = ToolCallCard.extractConversationChanges([
      (
        turnId: widget.turnId,
        createdAt: widget.message.createdAt,
        tools: tools,
      ),
    ]);

    final totalAdded =
        turnChanges.fold<int>(0, (sum, c) => sum + c.totalLinesAdded);
    final totalRemoved =
        turnChanges.fold<int>(0, (sum, c) => sum + c.totalLinesRemoved);

    return Container(
      key: Key('chat_message_bubble_${widget.message.id}'),
      margin: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingSmall,
        horizontal: LayoutConstants.spacingMedium,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLowest,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          if (!widget.message.reasoning.isEmpty) _buildThinkingSection(theme),
          if (explorationTools.isNotEmpty)
            _buildExplorationSection(theme, explorationTools),
          if (actionTools.isNotEmpty) _buildActionToolsSection(actionTools),
          if (turnChanges.isNotEmpty)
            ..._buildTurnChangesSection(
              theme,
              turnChanges,
              totalAdded: totalAdded,
              totalRemoved: totalRemoved,
            ),
          if (widget.message.content.trim().isNotEmpty)
            Padding(
              padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
              child: StreamingMarkdownRenderer(
                content: widget.message.content,
                isStreaming: widget.message.isStreaming,
                groundingSourceText: collectSmartCardToolGroundingSource(
                  widget.message.content,
                  widget.message.tools
                      .map((ToolExecution t) => t.resultPreview),
                ),
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildActionToolsSection(List<ToolExecution> actionTools) {
    return Padding(
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          for (final tool in actionTools)
            ToolCallCard(
              tool: tool,
              turnId: widget.turnId,
              onOpenDiffDrawer: (changeSet) {
                setState(() {
                  _selectedChangeSet = changeSet;
                  _changesState = TurnChangesDisclosureState.activeFileDiff;
                });
                widget.onReviewFileDiff?.call(changeSet);
              },
              onFocusSubagent: widget.onFocusSubagent,
            ),
        ],
      ),
    );
  }

  Widget _buildThinkingSection(ThemeData theme) {
    final String topic = _extractThinkingTopic(widget.message.reasoning.text);
    return Tooltip(
      message: 'Toggle reasoning (Alt+T)',
      child: InkWell(
        key: Key('chat_message_thinking_header_${widget.message.id}'),
        onTap: () => setState(() => _thinkingExpanded = !_thinkingExpanded),
        child: Padding(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingSmall,
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              SizedBox(
                key: Key(
                    'chat_message_thinking_header_row_${widget.message.id}'),
                height: _thinkingHeaderHeight,
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.center,
                  children: <Widget>[
                    OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.reasoningSpark,
                      size: _thinkingSparkIconSize,
                      color: theme.colorScheme.onSurfaceVariant,
                      isHighlighted: widget.message.reasoning.isGenerating,
                    ),
                    const SizedBox(width: LayoutConstants.spacingIntermediate),
                    Flexible(
                      child: Text(
                        widget.message.reasoning.isGenerating
                            ? 'Thinking: $topic…'
                            : 'Thought · $topic',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.labelMedium?.copyWith(
                          color: theme.colorScheme.onSurfaceVariant,
                        ),
                      ),
                    ),
                    const SizedBox(width: LayoutConstants.spacingMicro),
                    Icon(
                      _thinkingExpanded
                          ? Icons.expand_more_rounded
                          : Icons.chevron_right_rounded,
                      size: LayoutConstants.iconSizeMiniStandard,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ],
                ),
              ),
              if (_thinkingExpanded) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingTiny),
                Text(
                  widget.message.reasoning.text,
                  style: theme.textTheme.bodySmall,
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildExplorationSection(
    ThemeData theme,
    List<ToolExecution> explorationTools,
  ) {
    return Tooltip(
      message: 'Toggle explored files (Ctrl+O)',
      child: InkWell(
        key: Key('chat_message_exploration_pill_${widget.message.id}'),
        onTap: () =>
            setState(() => _explorationExpanded = !_explorationExpanded),
        child: Container(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingSmall,
          ),
          color: theme.colorScheme.surfaceContainerLow,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Row(
                children: <Widget>[
                  OnboardingSvgIcon(
                    glyph: OnboardingSvgGlyph.compass,
                    size: 13.0,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                  const SizedBox(width: 5.0),
                  Expanded(
                    child: Text(
                      _formatExplorationPillLabel(explorationTools),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.labelMedium?.copyWith(
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  Icon(
                    _explorationExpanded
                        ? Icons.expand_more_rounded
                        : Icons.chevron_right_rounded,
                    size: 15.0,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ],
              ),
              if (_explorationExpanded)
                for (final expTool in explorationTools)
                  ToolCallCard(
                    tool: expTool,
                    turnId: widget.turnId,
                  ),
            ],
          ),
        ),
      ),
    );
  }

  List<Widget> _buildTurnChangesSection(
    ThemeData theme,
    List<FileChangeSet> turnChanges, {
    required int totalAdded,
    required int totalRemoved,
  }) {
    return <Widget>[
      Container(
        key: Key('turn_changes_summary_bar_${widget.message.id}'),
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingSmall,
          vertical: LayoutConstants.spacingTiny,
        ),
        color: theme.colorScheme.surfaceContainerLow,
        child: _buildTurnChangesSummaryContent(
          theme,
          turnChanges,
          totalAdded: totalAdded,
          totalRemoved: totalRemoved,
        ),
      ),
      switch (_changesState) {
        TurnChangesDisclosureState.collapsedBanner => const SizedBox.shrink(),
        TurnChangesDisclosureState.recentChangesList => SizedBox(
            key: Key('mounted_recent_changes_view_${widget.message.id}'),
            height: 220.0,
            child: RecentChangesView(
              changes: turnChanges,
              onReviewDiff: (changeSet) {
                setState(() {
                  _selectedChangeSet = changeSet;
                  _changesState = TurnChangesDisclosureState.activeFileDiff;
                });
                widget.onReviewFileDiff?.call(changeSet);
              },
              onRevertTurn: (_) => widget.onUndoTurn?.call(),
            ),
          ),
        TurnChangesDisclosureState.activeFileDiff => SizedBox(
            key: Key('mounted_turn_diff_view_${widget.message.id}'),
            height: 260.0,
            child: DiffView(
              changeSet: _selectedChangeSet ?? turnChanges.first,
            ),
          ),
      },
    ];
  }

  Widget _buildTurnChangesSummaryContent(
    ThemeData theme,
    List<FileChangeSet> turnChanges, {
    required int totalAdded,
    required int totalRemoved,
  }) {
    final bool isExpanded =
        _changesState != TurnChangesDisclosureState.collapsedBanner;
    final compactBtnStyle = TextButton.styleFrom(
      foregroundColor: theme.colorScheme.onSurfaceVariant,
      visualDensity: VisualDensity.compact,
      padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 2.0),
      minimumSize: Size.zero,
      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
      textStyle: theme.textTheme.labelSmall?.copyWith(
        fontWeight: FontWeight.w600,
      ),
    );
    final activeBtnStyle = compactBtnStyle.copyWith(
      foregroundColor: WidgetStatePropertyAll<Color>(
        theme.colorScheme.primary,
      ),
    );
    return Wrap(
      alignment: WrapAlignment.spaceBetween,
      crossAxisAlignment: WrapCrossAlignment.center,
      spacing: LayoutConstants.spacingSmall,
      runSpacing: 2.0,
      children: <Widget>[
        Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.editPen,
              fallbackIcon: Icons.edit_note_rounded,
              size: 13.5,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(width: 4.0),
            Flexible(
              child: Text(
                ChatScreenConstants.modifiedFilesLabel(
                  turnChanges.length,
                  totalAdded,
                  totalRemoved,
                ),
                style: theme.textTheme.labelMedium?.copyWith(
                  fontWeight: FontWeight.w600,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            ),
          ],
        ),
        Wrap(
          spacing: 4.0,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: <Widget>[
            Tooltip(
              message: 'Undo turn changes (Ctrl+X U)',
              child: TextButton.icon(
                key: Key('bubble_undo_turn_button_${widget.message.id}'),
                style: compactBtnStyle,
                icon: const Icon(Icons.undo_rounded, size: 14.0),
                label: const Text('Undo'),
                onPressed: widget.onUndoTurn,
              ),
            ),
            Tooltip(
              message: 'Redo turn changes (Ctrl+X R)',
              child: TextButton.icon(
                key: Key('bubble_redo_turn_button_${widget.message.id}'),
                style: compactBtnStyle,
                icon: const Icon(Icons.redo_rounded, size: 14.0),
                label: const Text('Redo'),
                onPressed: widget.onRedoTurn,
              ),
            ),
            Tooltip(
              message: _changesState.toggleHint,
              child: TextButton.icon(
                key: Key('turn_changes_toggle_button_${widget.message.id}'),
                style: isExpanded ? activeBtnStyle : compactBtnStyle,
                icon: const Icon(Icons.difference_outlined, size: 14.0),
                label: Text(_changesState.toggleHint),
                onPressed: () {
                  setState(() {
                    _changesState = switch (_changesState) {
                      TurnChangesDisclosureState.collapsedBanner =>
                        TurnChangesDisclosureState.recentChangesList,
                      TurnChangesDisclosureState.recentChangesList =>
                        TurnChangesDisclosureState.collapsedBanner,
                      TurnChangesDisclosureState.activeFileDiff =>
                        TurnChangesDisclosureState.recentChangesList,
                    };
                  });
                },
              ),
            ),
          ],
        ),
      ],
    );
  }
}
