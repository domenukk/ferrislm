import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../models/config_change_preview.dart';

/// Renders a before-and-after diff card for an agent-proposed configuration modification (`L69.F.2`).
class ConfigApprovalCard extends StatelessWidget {
  final ConfigChangePreview preview;

  const ConfigApprovalCard({super.key, required this.preview});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);

    return Container(
      key: key ??
          const Key(ComposerAndCardActionConstants.configApprovalCardKey),
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          LayoutBuilder(
            builder: (BuildContext context, BoxConstraints headerConstraints) {
              final Widget keyWidget = Text(
                preview.key,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontWeight: FontWeight.bold,
                  color: theme.colorScheme.primary,
                ),
              );
              if (headerConstraints.maxWidth <
                  LayoutConstants.configHeaderBreakpoint) {
                return Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    keyWidget,
                    const SizedBox(height: LayoutConstants.spacingSmall),
                    _buildProvenanceBadge(context),
                  ],
                );
              }
              return Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: <Widget>[
                  Expanded(child: keyWidget),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  _buildProvenanceBadge(context),
                ],
              );
            },
          ),
          const SizedBox(height: LayoutConstants.spacingMedium),
          _buildDiffRow(context),
          if (preview.reason != null &&
              preview.reason!.trim().isNotEmpty) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingMedium),
            _buildReasonSection(context),
          ],
        ],
      ),
    );
  }

  Widget _buildProvenanceBadge(BuildContext context) {
    final theme = Theme.of(context);

    return Container(
      key: const Key(ComposerAndCardActionConstants.configProvenanceBadgeKey),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: ThemeConstants.configProvenanceAlpha,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Text(
        '${StringConstants.configDiffProvenance} ${preview.provenance}',
        style: theme.textTheme.labelSmall?.copyWith(
          color: theme.colorScheme.onSurfaceVariant,
          fontWeight: FontWeight.w600,
        ),
      ),
    );
  }

  Widget _buildDiffRow(BuildContext context) {
    final theme = Theme.of(context);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.configDiffBreakpoint;
        if (isCompact) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              _buildValueBox(
                context,
                key: const Key(
                    ComposerAndCardActionConstants.configBeforeValueKey),
                label: StringConstants.configDiffBefore,
                value: preview.before,
                isAddition: false,
              ),
              Padding(
                padding: const EdgeInsets.symmetric(
                  vertical: LayoutConstants.spacingTiny,
                ),
                child: Center(
                  child: Icon(
                    Icons.arrow_downward_rounded,
                    size: LayoutConstants.iconSizeSmall,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ),
              _buildValueBox(
                context,
                key: const Key(
                    ComposerAndCardActionConstants.configAfterValueKey),
                label: StringConstants.configDiffAfter,
                value: preview.after,
                isAddition: true,
              ),
            ],
          );
        }
        return Row(
          children: <Widget>[
            Expanded(
              child: _buildValueBox(
                context,
                key: const Key(
                    ComposerAndCardActionConstants.configBeforeValueKey),
                label: StringConstants.configDiffBefore,
                value: preview.before,
                isAddition: false,
              ),
            ),
            Padding(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingSmall,
              ),
              child: Icon(
                Icons.arrow_forward_rounded,
                size: LayoutConstants.iconSizeSmall,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            Expanded(
              child: _buildValueBox(
                context,
                key: const Key(
                    ComposerAndCardActionConstants.configAfterValueKey),
                label: StringConstants.configDiffAfter,
                value: preview.after,
                isAddition: true,
              ),
            ),
          ],
        );
      },
    );
  }

  Widget _buildValueBox(
    BuildContext context, {
    Key? key,
    required String label,
    required String value,
    required bool isAddition,
  }) {
    final theme = Theme.of(context);
    final color =
        isAddition ? theme.colorScheme.primary : theme.colorScheme.error;
    final containerColor = isAddition
        ? theme.colorScheme.primaryContainer.withValues(
            alpha: ThemeConstants.configBoxBgAlpha,
          )
        : theme.colorScheme.errorContainer.withValues(
            alpha: ThemeConstants.configBoxBgAlpha,
          );

    return Container(
      key: key,
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: containerColor,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(
            label,
            style: theme.textTheme.labelSmall?.copyWith(
              color: color,
              fontWeight: FontWeight.bold,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingMicro),
          Text(
            value,
            style: theme.textTheme.bodyMedium?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontWeight: FontWeight.w600,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildReasonSection(BuildContext context) {
    final theme = Theme.of(context);

    return Row(
      key: const Key(ComposerAndCardActionConstants.configReasonSectionKey),
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          StringConstants.configDiffReason,
          style: theme.textTheme.labelMedium?.copyWith(
            fontWeight: FontWeight.bold,
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: Text(
            preview.reason ?? '',
            style: theme.textTheme.bodySmall?.copyWith(
              fontStyle: FontStyle.italic,
              color: theme.colorScheme.onSurface,
            ),
          ),
        ),
      ],
    );
  }
}
