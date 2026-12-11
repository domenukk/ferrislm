import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../models/tool_execution.dart';
import '../../models/tool_lifecycle.dart';
import '../../models/tool_visualization.dart';
import 'tool_card_resolvers.dart';
import 'tool_status_badge.dart';

/// Header row of a tool card rendering icon, tool name, optional inline shell
/// command preview, status badge, stop action, revert action, reference action, and expand chevron.
class ToolCardHeader extends StatelessWidget {
  final ToolExecution tool;
  final bool collapsed;
  final VoidCallback? onReference;
  final VoidCallback? onOpenInConsole;
  final ValueChanged<String>? onStopToolCall;
  final ValueChanged<String>? onRevertFile;

  const ToolCardHeader({
    super.key,
    required this.tool,
    required this.collapsed,
    this.onReference,
    this.onOpenInConsole,
    this.onStopToolCall,
    this.onRevertFile,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final String? inlineCmd =
        ToolCardResolvers.extractShellCommandPreview(tool);
    final String? inlineSummary = collapsed && inlineCmd == null
        ? ToolCardResolvers.extractCollapsedSummary(tool)
        : null;
    final ShellCommandVisualization? shellVis =
        collapsed ? ToolCardResolvers.resolveShellVisualization(tool) : null;
    final int? collapsedExitCode = shellVis?.exitCode;
    final String? mutatedPath = tool.lifecycle == ToolLifecycleState.done &&
            onRevertFile != null &&
            tool.visualization is! FileDiffVisualization
        ? ToolCardResolvers.extractMutatedFilePath(tool)
        : null;

    final bool isFailed =
        tool.isError || tool.lifecycle == ToolLifecycleState.failed;
    final bool isRunning = tool.lifecycle == ToolLifecycleState.running;
    final Color mutedIconColor = theme.colorScheme.onSurfaceVariant;
    final Color leadingIconColor = isFailed
        ? theme.colorScheme.error
        : (isRunning ? theme.colorScheme.primary : mutedIconColor);

    return Row(
      children: <Widget>[
        Icon(
          ToolCardResolvers.getToolIcon(tool.name),
          size: LayoutConstants.iconSizeMedium,
          color: leadingIconColor,
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: Row(
            children: <Widget>[
              Flexible(
                child: Text(
                  tool.name,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.titleSmall?.copyWith(
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
              if (collapsed &&
                  inlineCmd != null &&
                  inlineCmd.isNotEmpty) ...<Widget>[
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: Text(
                    '\$ $inlineCmd',
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelSmall?.copyWith(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      color: mutedIconColor,
                    ),
                  ),
                ),
              ] else if (collapsed &&
                  inlineSummary != null &&
                  inlineSummary.isNotEmpty) ...<Widget>[
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: Text(
                    inlineSummary,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelSmall?.copyWith(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      color: mutedIconColor,
                    ),
                  ),
                ),
              ],
              if (collapsed && collapsedExitCode != null) ...<Widget>[
                const SizedBox(width: LayoutConstants.spacingTiny),
                Text(
                  'exit $collapsedExitCode',
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: 10.0,
                    color: collapsedExitCode == 0
                        ? mutedIconColor
                        : theme.colorScheme.error,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                ),
              ],
            ],
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingTiny),
        ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 180.0),
          child: ToolStatusBadge(tool: tool),
        ),
        if (isRunning) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingTiny),
          TextButton.icon(
            key: Key(
              '${ComposerAndCardActionConstants.toolCardStopButtonPrefix}${tool.id}',
            ),
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.stopSquare,
              fallbackIcon: Icons.stop_circle_outlined,
              size: LayoutConstants.iconSizeSmall,
              color: theme.colorScheme.error,
            ),
            label: Text(
              'Stop',
              style: theme.textTheme.labelSmall?.copyWith(
                color: theme.colorScheme.error,
                fontWeight: FontWeight.w600,
              ),
            ),
            style: TextButton.styleFrom(
              visualDensity: VisualDensity.compact,
              padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
              minimumSize: const Size(0, 24),
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
            ),
            onPressed: () => onStopToolCall?.call(tool.id),
          ),
        ],
        if (mutatedPath != null) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingTiny),
          TextButton.icon(
            key: Key(
              '${ComposerAndCardActionConstants.toolCardRevertButtonPrefix}${tool.id}',
            ),
            icon: Icon(
              Icons.undo_rounded,
              size: LayoutConstants.iconSizeSmall,
              color: mutedIconColor,
            ),
            label: Text(
              ComposerAndCardActionConstants.toolCardRevertActionLabel,
              style: theme.textTheme.labelSmall?.copyWith(
                color: mutedIconColor,
                fontWeight: FontWeight.w600,
              ),
            ),
            style: TextButton.styleFrom(
              visualDensity: VisualDensity.compact,
              padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
              minimumSize: const Size(0, 24),
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
            ),
            onPressed: () => onRevertFile?.call(mutatedPath),
          ),
        ],
        if (onOpenInConsole != null) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingTiny),
          if (isRunning)
            // While the agent is executing, make following along live the
            // obvious action: opens the console pinned to the streaming entry.
            TextButton.icon(
              key: Key('tool_card_open_console_${tool.id}'),
              style: TextButton.styleFrom(
                visualDensity: VisualDensity.compact,
                tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                padding: const EdgeInsets.symmetric(horizontal: 6),
                minimumSize: const Size(24, 24),
                textStyle: theme.textTheme.labelSmall?.copyWith(
                  fontWeight: FontWeight.w700,
                ),
              ),
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.terminal,
                fallbackIcon: Icons.terminal_rounded,
                size: LayoutConstants.iconSizeSmall,
                color: theme.colorScheme.primary,
              ),
              label: const Text('Watch live'),
              onPressed: onOpenInConsole,
            )
          else
            IconButton(
              key: Key('tool_card_open_console_${tool.id}'),
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.externalOpen,
                fallbackIcon: Icons.open_in_new_rounded,
                size: LayoutConstants.iconSizeSmall,
                color: mutedIconColor,
              ),
              tooltip: 'Open in interactive console',
              visualDensity: VisualDensity.compact,
              padding: EdgeInsets.zero,
              constraints:
                  const BoxConstraints(minWidth: 24.0, minHeight: 24.0),
              onPressed: onOpenInConsole,
            ),
        ],
        if (onReference != null) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingTiny),
          IconButton(
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.linkChain,
              fallbackIcon: Icons.add_link_rounded,
              size: LayoutConstants.iconSizeSmall,
              color: mutedIconColor,
            ),
            tooltip: StringConstants.referenceTool,
            visualDensity: VisualDensity.compact,
            padding: EdgeInsets.zero,
            constraints: const BoxConstraints(minWidth: 24.0, minHeight: 24.0),
            onPressed: onReference,
          ),
        ],
        const SizedBox(width: LayoutConstants.spacingSmall),
        OnboardingSvgIcon(
          glyph: collapsed
              ? OnboardingSvgGlyph.chevronDown
              : OnboardingSvgGlyph.chevronUp,
          fallbackIcon: collapsed ? Icons.expand_more : Icons.expand_less,
          size: LayoutConstants.iconSizeMedium,
          color: mutedIconColor,
        ),
      ],
    );
  }
}
