import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../models/tool_execution.dart';
import '../../models/tool_lifecycle.dart';
import '../interactive_file_diff_modal.dart';
import 'tool_card_resolvers.dart';
import 'tool_status_badge.dart';

/// Compact 1-line pill for file-read, search, and file-edit tools in collapsed state.
///
/// Tapping opens [InteractiveFileDiffModal] with syntax highlighting, diffs, and comments.
class CompactShrunkenFilePill extends StatelessWidget {
  final ToolExecution tool;
  final VoidCallback onToggle;
  final VoidCallback? onReference;
  final ValueChanged<String>? onRevertFile;

  const CompactShrunkenFilePill({
    super.key,
    required this.tool,
    required this.onToggle,
    this.onReference,
    this.onRevertFile,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final bool isNarrow = MediaQuery.sizeOf(context).width < 480.0;
    final FileToolInspectionMetadata? meta =
        FileToolInspectionMetadata.fromTool(tool);

    final String? fallbackSummary =
        meta == null ? ToolCardResolvers.extractCollapsedSummary(tool) : null;
    final String pillLabel = meta == null
        ? (fallbackSummary != null
            ? '${tool.name} · $fallbackSummary'
            : tool.name)
        : (isNarrow
            ? '${meta.actionVerb} ${meta.basename} (${meta.detailSummary})'
            : meta.pillLabel(tool.name));
    final IconData pillIcon = switch (meta) {
      null => ToolCardResolvers.getToolIcon(tool.name),
      FileToolInspectionMetadata(isMutation: true) => Icons.difference_outlined,
      FileToolInspectionMetadata(isMutation: false) =>
        Icons.description_outlined,
    };
    final bool isFailed =
        tool.isError || tool.lifecycle == ToolLifecycleState.failed;
    final Color pillIconColor = isFailed
        ? theme.colorScheme.error
        : (tool.lifecycle == ToolLifecycleState.running
            ? theme.colorScheme.primary
            : theme.colorScheme.onSurfaceVariant);
    final int addedCount = meta == null ? 0 : meta.addedCount;
    final int removedCount = meta == null ? 0 : meta.removedCount;

    return Align(
      alignment: Alignment.centerLeft,
      child: Semantics(
        label: '${StringConstants.toolCalling} ${tool.name}',
        child: Padding(
          padding: const EdgeInsets.symmetric(
            vertical: LayoutConstants.spacingMicro,
          ),
          child: InkWell(
            key: Key(
              '${ComposerAndCardActionConstants.toolCardCompactFilePillPrefix}${tool.id}',
            ),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
            onTap: () => InteractiveFileDiffModal.showForTool(
              context,
              tool: tool,
              onRevert: onRevertFile,
            ),
            child: Container(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingCompact,
                vertical: LayoutConstants.spacingIntermediate,
              ),
              decoration: BoxDecoration(
                color: theme.colorScheme.surfaceContainerHighest.withValues(
                  alpha: ThemeConstants.filePillBgAlpha,
                ),
                borderRadius:
                    BorderRadius.circular(LayoutConstants.radiusLarge),
              ),
              child: _buildPillContents(
                theme,
                pillIcon: pillIcon,
                pillIconColor: pillIconColor,
                pillLabel: pillLabel,
                addedCount: addedCount,
                removedCount: removedCount,
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildPillContents(
    ThemeData theme, {
    required IconData pillIcon,
    required Color pillIconColor,
    required String pillLabel,
    required int addedCount,
    required int removedCount,
  }) {
    final bool isDark = theme.brightness == Brightness.dark;
    final Color addedColor = isDark
        ? ThemeConstants.githubTextGreenDark
        : ThemeConstants.githubTextGreenLight;
    final Color removedColor = isDark
        ? ThemeConstants.githubTextRedDark
        : ThemeConstants.githubTextRedLight;
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Icon(
          pillIcon,
          size: LayoutConstants.iconSizeMini,
          color: pillIconColor,
        ),
        const SizedBox(width: LayoutConstants.spacingFine),
        Flexible(
          child: Text(
            pillLabel,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelSmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontWeight: FontWeight.w600,
            ),
          ),
        ),
        if (addedCount > 0) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingFine),
          Text(
            '+$addedCount',
            style: TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: LayoutConstants.fontSizeMonospaceSmall,
              fontWeight: FontWeight.w700,
              color: addedColor,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ],
        if (removedCount > 0) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingTiny),
          Text(
            '-$removedCount',
            style: TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: LayoutConstants.fontSizeMonospaceSmall,
              fontWeight: FontWeight.w700,
              color: removedColor,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ],
        const SizedBox(width: LayoutConstants.spacingFine),
        ToolStatusBadge(tool: tool),
        if (onReference != null) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingTiny),
          IconButton(
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.linkChain,
              fallbackIcon: Icons.add_link_rounded,
              size: LayoutConstants.iconSizeMini,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            tooltip: StringConstants.referenceTool,
            visualDensity: VisualDensity.compact,
            padding: EdgeInsets.zero,
            constraints: const BoxConstraints(
              minWidth: LayoutConstants.iconSizeLarge,
              minHeight: LayoutConstants.iconSizeLarge,
            ),
            onPressed: onReference,
          ),
        ],
        const SizedBox(width: LayoutConstants.spacingTiny),
        Tooltip(
          message: 'Expand tool output',
          child: Semantics(
            button: true,
            label: 'Expand tool output',
            child: InkWell(
              key: Key(
                '${ComposerAndCardActionConstants.toolCardExpandRawPrefix}${tool.id}',
              ),
              borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
              onTap: onToggle,
              child: Padding(
                padding: const EdgeInsets.all(LayoutConstants.spacingMicro),
                child: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.chevronDown,
                  fallbackIcon: Icons.expand_more,
                  size: LayoutConstants.iconSizeMiniStandard,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ),
          ),
        ),
      ],
    );
  }
}
