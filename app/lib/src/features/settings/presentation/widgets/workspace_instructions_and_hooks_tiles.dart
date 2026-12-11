import 'package:flutter/material.dart';

import '../../../../core/constants/agent_settings_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../data/instructions_and_hooks_config_dto.dart';
import 'workspace_instructions_and_hooks_card.dart';

/// Single item tile for displaying a discovered workspace instruction file (`L151.B.4`).
class WorkspaceInstructionItemTile extends StatelessWidget {
  final InstructionDocumentDto doc;
  final int index;

  const WorkspaceInstructionItemTile({
    super.key,
    required this.doc,
    required this.index,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme scheme = theme.colorScheme;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isNarrow = constraints.maxWidth <
            LayoutConstants.workspaceInstructionsNarrowBreakpoint;
        final Widget chip = Chip(
          label: Text(
            doc.scope,
            style: isNarrow
                ? theme.textTheme.labelSmall
                : theme.textTheme.labelMedium,
          ),
          padding: EdgeInsets.zero,
          visualDensity: VisualDensity.compact,
          materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
        );

        if (isNarrow) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Row(
                children: <Widget>[
                  Icon(
                    Icons.description_outlined,
                    size: LayoutConstants.iconSizeSmall,
                    color: scheme.primary,
                  ),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  Expanded(
                    child: Text(
                      doc.path,
                      style: theme.textTheme.bodyMedium?.copyWith(
                        fontFamily: ThemeConstants.monospaceFontFamily,
                        fontFamilyFallback:
                            ThemeConstants.monospaceFontFallback,
                      ),
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: LayoutConstants.spacingTiny),
              chip,
            ],
          );
        }

        return Row(
          children: <Widget>[
            Icon(
              Icons.description_outlined,
              size: LayoutConstants.iconSizeSmall,
              color: scheme.primary,
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: Text(
                doc.path,
                style: theme.textTheme.bodyMedium?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                ),
                overflow: TextOverflow.ellipsis,
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            chip,
          ],
        );
      },
    );
  }
}

/// Single item container for displaying a configured lifecycle hook with remove action (`L151.B.4`).
class WorkspaceHookItemTile extends StatelessWidget {
  final HookConfigDto hook;
  final int index;
  final bool saving;
  final VoidCallback? onRemove;

  const WorkspaceHookItemTile({
    super.key,
    required this.hook,
    required this.index,
    this.saving = false,
    this.onRemove,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme scheme = theme.colorScheme;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            LayoutConstants.workspaceHookItemCompactBreakpoint;

        final Widget eventChip = Chip(
          label: Text(hook.event.label),
          visualDensity: VisualDensity.compact,
          padding: EdgeInsets.zero,
          materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
        );

        final Widget policyChip = Chip(
          label: Text(hook.onError.label),
          visualDensity: VisualDensity.compact,
          padding: EdgeInsets.zero,
          materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
          backgroundColor: hook.onError == HookErrorPolicyUi.failTurn
              ? scheme.errorContainer.withValues(
                  alpha: LayoutConstants.subtleBorderAlpha,
                )
              : scheme.tertiaryContainer.withValues(
                  alpha: LayoutConstants.subtleBorderAlpha,
                ),
        );

        final Widget deleteBtn = IconButton(
          key: WorkspaceInstructionsAndHooksCard.hookRemoveKey(index),
          icon: Icon(
            Icons.delete_outline,
            size: LayoutConstants.iconSizeMedium,
            color: scheme.error,
          ),
          tooltip: AgentSettingsConstants.tooltipRemoveHook,
          visualDensity: VisualDensity.compact,
          onPressed: saving ? null : onRemove,
        );

        if (isCompact) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Row(
                children: <Widget>[
                  Expanded(
                    child: Wrap(
                      spacing: LayoutConstants.spacingSmall,
                      runSpacing: LayoutConstants.spacingTiny,
                      children: <Widget>[eventChip, policyChip],
                    ),
                  ),
                  deleteBtn,
                ],
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              Text(
                hook.command,
                style: theme.textTheme.bodyMedium?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ],
          );
        }

        return Row(
          children: <Widget>[
            eventChip,
            const SizedBox(width: LayoutConstants.spacingSmall),
            policyChip,
            const SizedBox(width: LayoutConstants.spacingMedium),
            Expanded(
              child: Text(
                hook.command,
                style: theme.textTheme.bodyMedium?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                ),
                overflow: TextOverflow.ellipsis,
              ),
            ),
            deleteBtn,
          ],
        );
      },
    );
  }
}
