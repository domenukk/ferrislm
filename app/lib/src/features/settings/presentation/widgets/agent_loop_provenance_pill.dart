import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../rust/api/config.dart' as frb_config;

/// Monospace badge displaying configuration provenance layer (e.g. `user`, `workspace`, `env`)
/// with detailed source information tooltip.
class AgentLoopProvenancePill extends StatelessWidget {
  const AgentLoopProvenancePill({
    super.key,
    required this.item,
  });

  final frb_config.ConfigProvenanceItemDto item;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme scheme = theme.colorScheme;
    final String tooltip = item.sourceDetail != null
        ? '${item.key} (${item.layer}: ${item.sourceDetail})'
        : '${item.key} (${item.layer})';
    return Tooltip(
      message: tooltip,
      child: Container(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingSmall,
          vertical: LayoutConstants.spacingMicro,
        ),
        decoration: BoxDecoration(
          color: scheme.surfaceContainerHighest,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        ),
        child: Text(
          item.layer,
          style: theme.textTheme.labelSmall?.copyWith(
            color: scheme.onSurfaceVariant,
            fontFamily: ThemeConstants.monospaceFontFamily,
          ),
        ),
      ),
    );
  }
}
