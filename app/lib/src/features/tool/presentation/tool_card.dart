import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../studio/providers/studio_provider.dart';
import '../../terminal/models/terminal_models.dart';
import '../../terminal/terminal_agent_tool_dispatcher.dart';
import '../models/tool_execution.dart';
import '../models/tool_lifecycle.dart';
import '../models/tool_payload_preview.dart';
import '../models/tool_visualization.dart';
import 'interactive_file_diff_modal.dart';
import 'tool_payload_field_table.dart';
import 'tool_result_view.dart';
import 'tool_visualization_cards.dart';
import 'widgets/compact_shrunken_file_pill.dart';
import 'widgets/tool_card_header.dart';
import 'widgets/tool_card_resolvers.dart';
import 'widgets/tool_stream_lines_section.dart';

export 'widgets/compact_shrunken_file_pill.dart';
export 'widgets/tool_card_header.dart';
export 'widgets/tool_card_resolvers.dart';
export 'widgets/tool_status_badge.dart';
export 'widgets/tool_stream_lines_section.dart';

/// Card widget rendering an invocation of a tool with lifecycle state, timer,
/// labelled input arguments, live output stream, and typed result view.
class ToolCard extends StatefulWidget {
  final ToolExecution tool;
  final VoidCallback? onToggleCollapse;
  final VoidCallback? onReference;
  final VoidCallback? onOpenInConsole;
  final ValueChanged<String>? onRevertFile;
  final ValueChanged<String>? onStopToolCall;

  const ToolCard({
    super.key,
    required this.tool,
    this.onToggleCollapse,
    this.onReference,
    this.onOpenInConsole,
    this.onRevertFile,
    this.onStopToolCall,
  });

  @override
  State<ToolCard> createState() => _ToolCardState();
}

class _ToolCardState extends State<ToolCard> {
  bool _collapsed = true;
  bool _showArgsWithVisualization = false;

  @override
  void initState() {
    _collapsed = widget.tool.isCollapsed;
    super.initState();
  }

  @override
  void didUpdateWidget(ToolCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.tool.isCollapsed != oldWidget.tool.isCollapsed) {
      _collapsed = widget.tool.isCollapsed;
    }
  }

  void _toggle() {
    setState(() => _collapsed = !_collapsed);
    widget.onToggleCollapse?.call();
  }

  void _openInConsole() {
    if (widget.onOpenInConsole != null) {
      widget.onOpenInConsole!();
      return;
    }
    try {
      final ProviderContainer container = ProviderScope.containerOf(
        context,
        listen: false,
      );
      final TerminalCommandBlock? block =
          TerminalAgentToolDispatcher.blockFromToolExecution(widget.tool);
      if (block != null) {
        container.read(agentConsoleBridgeProvider.notifier).upsertBlock(block);
      }
      container.read(studioProvider.notifier).openTerminalConsole();
    } on StateError {
      TerminalAgentToolDispatcher.syncToolExecution(widget.tool);
    }
  }

  @override
  Widget build(BuildContext context) {
    final tool = widget.tool;
    final isFileTool = FileToolInspectionMetadata.isFileOrSearchTool(tool.name);
    final bool isConsoleTool = ToolCardResolvers.isConsoleToolName(tool.name);

    if (isFileTool && _collapsed && tool.streamLines.isEmpty) {
      return CompactShrunkenFilePill(
        tool: tool,
        onToggle: _toggle,
        onReference: widget.onReference,
        onRevertFile: widget.onRevertFile,
      );
    }

    final ShellCommandVisualization? shellViz =
        ToolCardResolvers.resolveShellVisualization(tool);

    return Semantics(
      label: '${StringConstants.toolCalling} ${tool.name}',
      child: Card(
        key: Key(
            '${ComposerAndCardActionConstants.toolCardKeyPrefix}${tool.id}'),
        elevation: 0,
        color: Theme.of(context).colorScheme.surfaceContainerLow,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
          side: BorderSide.none,
        ),
        margin: const EdgeInsets.symmetric(
          vertical: LayoutConstants.spacingTiny,
        ),
        child: InkWell(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
          onTap: _toggle,
          child: Padding(
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingMedium,
              vertical: LayoutConstants.spacingSmall,
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                ToolCardHeader(
                  tool: tool,
                  collapsed: _collapsed,
                  onReference: widget.onReference,
                  onOpenInConsole: isConsoleTool ? _openInConsole : null,
                  onStopToolCall: widget.onStopToolCall,
                  onRevertFile: widget.onRevertFile,
                ),
                if (_collapsed &&
                    tool.lifecycle == ToolLifecycleState.running &&
                    tool.liveTail.isNotEmpty) ...<Widget>[
                  const SizedBox(height: LayoutConstants.spacingSmall),
                  ToolStreamLinesSection(
                    sectionKey: Key(
                      '${ComposerAndCardActionConstants.toolCardLiveTailPrefix}${tool.id}',
                    ),
                    lines: tool.liveTail,
                    dimStdout: true,
                  ),
                ],
                if (!_collapsed)
                  ..._buildExpandedSection(context, tool, shellViz),
              ],
            ),
          ),
        ),
      ),
    );
  }

  List<Widget> _buildExpandedSection(
    BuildContext context,
    ToolExecution tool,
    ShellCommandVisualization? shellViz,
  ) {
    final bool hasRichVisualization = shellViz != null ||
        (tool.visualization != null &&
            tool.visualization is! MalformedToolVisualization);
    final bool hasNonEmptyArgs =
        tool.rawArgs.trim().isNotEmpty && tool.rawArgs.trim() != '{}';

    return <Widget>[
      const SizedBox(height: LayoutConstants.spacingTiny),
      if (!hasRichVisualization)
        _buildArgsSection(context, tool)
      else if (hasNonEmptyArgs) ...<Widget>[
        _buildVisualizationArgsToggle(context, tool),
        if (_showArgsWithVisualization) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingTiny),
          _buildArgsSection(context, tool),
        ],
      ],
      if (tool.streamLines.isNotEmpty &&
          (shellViz == null ||
              tool.lifecycle == ToolLifecycleState.running)) ...<Widget>[
        const SizedBox(height: LayoutConstants.spacingSmall),
        ToolStreamLinesSection(
          sectionKey: Key(
            '${ComposerAndCardActionConstants.toolCardRingBufferPrefix}${tool.id}',
          ),
          lines: tool.streamLines,
          dimStdout: false,
        ),
      ],
      ..._buildResultSection(context, tool, shellViz),
    ];
  }

  Widget _buildVisualizationArgsToggle(
    BuildContext context,
    ToolExecution tool,
  ) {
    final ThemeData theme = Theme.of(context);
    return Align(
      alignment: Alignment.centerLeft,
      child: TextButton.icon(
        key: Key(
          '${ComposerAndCardActionConstants.toolCardToggleArgsPrefix}${tool.id}',
        ),
        style: TextButton.styleFrom(
          visualDensity: VisualDensity.compact,
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingTiny,
            vertical: LayoutConstants.spacingMicro,
          ),
          minimumSize: Size.zero,
          tapTargetSize: MaterialTapTargetSize.shrinkWrap,
          foregroundColor: theme.colorScheme.onSurfaceVariant,
        ),
        onPressed: () {
          setState(
            () => _showArgsWithVisualization = !_showArgsWithVisualization,
          );
        },
        icon: Icon(
          _showArgsWithVisualization
              ? Icons.expand_less_rounded
              : Icons.data_object_rounded,
          size: LayoutConstants.iconSizeSmall,
        ),
        label: Text(
          _showArgsWithVisualization
              ? StringConstants.toolHideInput
              : StringConstants.toolShowInput,
          style: theme.textTheme.labelSmall?.copyWith(
            fontWeight: FontWeight.w600,
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      ),
    );
  }

  List<Widget> _buildResultSection(
    BuildContext context,
    ToolExecution tool,
    ShellCommandVisualization? shellViz,
  ) {
    if (shellViz != null) {
      return <Widget>[
        const SizedBox(height: LayoutConstants.spacingSmall),
        ShellCommandCard(result: shellViz, embeddedInToolCard: true),
      ];
    }
    final String? preview = tool.resultPreview;
    if (preview == null || preview.trim().isEmpty) {
      if (tool.streamLines.isNotEmpty ||
          tool.lifecycle == ToolLifecycleState.pendingAsync) {
        return const <Widget>[];
      }
      return <Widget>[
        const SizedBox(height: LayoutConstants.spacingMicro),
        _buildEmptyOutputRow(context, tool),
      ];
    }
    final bool isShellTool = ToolCardResolvers.isShellToolName(tool.name);
    if (isShellTool &&
        tool.streamLines.isNotEmpty &&
        tool.visualization == null &&
        _isRedundantShellPreview(preview, tool.streamLines)) {
      return const <Widget>[];
    }
    return switch (tool.visualization) {
      null => <Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          ToolResultView(result: preview),
        ],
      final MalformedToolVisualization malformed => <Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          MalformedVisualizationChip(malformed: malformed),
          const SizedBox(height: LayoutConstants.spacingSmall),
          ToolResultView(result: preview),
        ],
      final ToolVisualization visualization => <Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          ToolVisualizationView(
            visualization: visualization,
            embeddedInToolCard: true,
            onRevertFile: widget.onRevertFile,
            onStopSubagent: widget.onStopToolCall,
          ),
        ],
    };
  }

  Widget _buildEmptyOutputRow(BuildContext context, ToolExecution tool) {
    final ThemeData theme = Theme.of(context);
    final bool isFailed =
        tool.isError || tool.lifecycle == ToolLifecycleState.failed;
    final String label = switch (tool.lifecycle) {
      ToolLifecycleState.queued => StringConstants.toolQueuedForExecution,
      ToolLifecycleState.running => StringConstants.toolWaitingForOutput,
      ToolLifecycleState.failed => StringConstants.toolFailedNoDetails,
      ToolLifecycleState.done => isFailed
          ? StringConstants.toolFailedNoDetails
          : StringConstants.toolEmptyOutput,
      ToolLifecycleState.pendingAsync => StringConstants.toolStatusPendingAsync,
    };
    return Padding(
      key: Key(
        '${ComposerAndCardActionConstants.toolCardEmptyOutputPrefix}${tool.id}',
      ),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingTiny,
      ),
      child: Text(
        label,
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        style: theme.textTheme.labelSmall?.copyWith(
          fontSize: 10.5,
          height: 1.15,
          color: isFailed
              ? theme.colorScheme.error
              : theme.colorScheme.onSurfaceVariant,
          fontStyle: FontStyle.italic,
        ),
      ),
    );
  }

  static bool _isRedundantShellPreview(
    String preview,
    List<ToolStreamLine> streamLines,
  ) {
    final String trimmedPreview = preview.trim();
    if (trimmedPreview.isEmpty) {
      return true;
    }
    final String joinedStream = streamLines
        .map((l) => l.text.trim())
        .where((s) => s.isNotEmpty)
        .join('\n');
    if (joinedStream.isEmpty) {
      return false;
    }
    return trimmedPreview == joinedStream ||
        trimmedPreview.contains(joinedStream) ||
        joinedStream.contains(trimmedPreview);
  }

  Widget _buildArgsSection(BuildContext context, ToolExecution tool) {
    final ThemeData theme = Theme.of(context);
    final String trimmed = tool.rawArgs.trim();
    final bool isEmpty = trimmed.isEmpty || trimmed == '{}';
    final ToolPayloadPreview preview = ToolPayloadPreview.fromRaw(tool.rawArgs);
    return Container(
      key: Key(
        '${ComposerAndCardActionConstants.toolCardArgsSectionPrefix}${tool.id}',
      ),
      width: double.infinity,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: 4.0,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: ThemeConstants.codeBlockBgOpacity * 2,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: <Widget>[
              Text(
                StringConstants.toolInput,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontSize: 10.5,
                  height: 1.1,
                  fontWeight: FontWeight.bold,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
              if (!isEmpty)
                Tooltip(
                  message: StringConstants.copyMessage,
                  child: InkWell(
                    key: Key(
                      '${ComposerAndCardActionConstants.toolCardArgsCopyButtonPrefix}${tool.id}',
                    ),
                    borderRadius:
                        BorderRadius.circular(LayoutConstants.radiusSmall),
                    onTap: () {
                      Clipboard.setData(ClipboardData(text: tool.rawArgs));
                      NotificationCoordinator.notifyFromSnackBar(
                        context,
                        SnackBar(
                          content:
                              const Text(StringConstants.copiedToClipboard),
                          duration: ThemeConstants.snackBarDisplayDuration,
                        ),
                      );
                    },
                    child: Padding(
                      padding: const EdgeInsets.all(2.0),
                      child: Icon(
                        Icons.copy_rounded,
                        size: 13.0,
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                  ),
                ),
            ],
          ),
          const SizedBox(height: LayoutConstants.spacingMicro),
          if (isEmpty)
            Text(
              StringConstants.toolNoArguments,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
                fontStyle: FontStyle.italic,
              ),
            )
          else
            ToolPayloadFieldTable(preview: preview),
        ],
      ),
    );
  }
}
