import 'package:flutter/material.dart';

import '../constants/layout_constants.dart';
import '../constants/theme_constants.dart';

/// Bottom bar for collapsing or expanding long code blocks beyond threshold lines.
class FlmCodeBlockCollapseBar extends StatelessWidget {
  const FlmCodeBlockCollapseBar({
    super.key,
    required this.isExpanded,
    required this.initialVisibleLines,
    required this.totalLines,
    required this.visibleCount,
    required this.onToggle,
  });

  final bool isExpanded;
  final int initialVisibleLines;
  final int totalLines;
  final int visibleCount;
  final VoidCallback onToggle;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return InkWell(
      key: const Key('code_inline_collapse_toggle'),
      onTap: onToggle,
      child: Container(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: 6,
        ),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerHighest.withValues(
            alpha: 0.35,
          ),
          border: Border(
            top: BorderSide(
              color: theme.colorScheme.outlineVariant.withValues(
                alpha: ThemeConstants.borderOpacitySubtle,
              ),
            ),
          ),
        ),
        child: Row(
          mainAxisAlignment: MainAxisAlignment.center,
          children: <Widget>[
            Icon(
              isExpanded
                  ? Icons.unfold_less_rounded
                  : Icons.unfold_more_rounded,
              size: 14,
              color: theme.colorScheme.primary,
            ),
            const SizedBox(width: 4),
            Flexible(
              child: Text(
                isExpanded
                    ? 'Collapse to $initialVisibleLines lines'
                    : 'Show all $totalLines lines (${totalLines - visibleCount} more)',
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontSize: 11,
                  fontWeight: FontWeight.w600,
                  color: theme.colorScheme.primary,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
