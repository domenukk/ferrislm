import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/swarm_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:flutter/material.dart';

enum BudgetAction { grantTokens, terminate }

class BudgetGrantDialog extends StatelessWidget {
  final String role;
  final String partialOutput;

  const BudgetGrantDialog({
    super.key,
    required this.role,
    required this.partialOutput,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isCompact =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    return AlertDialog(
      key: const Key(SwarmConstants.budgetGrantDialogKey),
      insetPadding: isCompact
          ? const EdgeInsets.symmetric(horizontal: 16.0, vertical: 24.0)
          : const EdgeInsets.symmetric(horizontal: 40.0, vertical: 24.0),
      actionsOverflowButtonSpacing: 8.0,
      title: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          const Icon(
            Icons.warning_amber_rounded,
            color: ThemeConstants.budgetAmberColor,
            size: 22.0,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              '${StringConstants.budgetExhaustedPrefix}$role',
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
      content: SingleChildScrollView(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(
              SwarmConstants.budgetExhaustedDialogBody,
              style: theme.textTheme.bodyMedium,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Container(
              width: double.infinity,
              padding: const EdgeInsets.all(10),
              decoration: BoxDecoration(
                color: theme.colorScheme.surfaceContainerHighest,
                borderRadius: BorderRadius.circular(
                  LayoutConstants.radiusSmall,
                ),
              ),
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxHeight: 160),
                child: SingleChildScrollView(
                  child: Text(
                    partialOutput,
                    style: const TextStyle(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontSize: 12,
                    ),
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
      actions: [
        Wrap(
          spacing: 8.0,
          runSpacing: 8.0,
          alignment: WrapAlignment.end,
          children: [
            TextButton.icon(
              key: const Key(SwarmConstants.budgetTerminateButtonKey),
              style: isCompact
                  ? TextButton.styleFrom(
                      visualDensity: VisualDensity.compact,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 8.0,
                        vertical: 4.0,
                      ),
                    )
                  : null,
              onPressed: () =>
                  Navigator.of(context).pop(BudgetAction.terminate),
              icon: const Icon(Icons.stop_circle_outlined, size: 16.0),
              label: const Text(StudioAndAttachmentStrings.terminateAndKeep),
            ),
            FilledButton.icon(
              key: const Key(SwarmConstants.budgetGrantButtonKey),
              style: isCompact
                  ? FilledButton.styleFrom(
                      visualDensity: VisualDensity.compact,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 10.0,
                        vertical: 6.0,
                      ),
                    )
                  : null,
              onPressed: () =>
                  Navigator.of(context).pop(BudgetAction.grantTokens),
              icon: const Icon(Icons.add_circle_outline_rounded, size: 16.0),
              label:
                  const Text(StudioAndAttachmentStrings.grantTokensAndResume),
            ),
          ],
        ),
      ],
    );
  }
}

class BudgetExhaustedBanner extends StatelessWidget {
  final VoidCallback onResolve;

  const BudgetExhaustedBanner({
    super.key,
    required this.onResolve,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall,
      ),
      decoration: BoxDecoration(
        color: ThemeConstants.budgetAmberColor.withValues(alpha: 0.12),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        border: Border.all(
          color: ThemeConstants.budgetAmberColor.withValues(alpha: 0.45),
        ),
      ),
      child: Row(
        children: <Widget>[
          const Icon(
            Icons.warning_amber_rounded,
            size: LayoutConstants.iconSizeMedium,
            color: ThemeConstants.budgetAmberColor,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              StudioAndAttachmentStrings.budgetExhausted,
              style: theme.textTheme.bodySmall?.copyWith(
                fontWeight: FontWeight.w600,
                color: ThemeConstants.budgetAmberColor,
              ),
            ),
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          TextButton(
            key: const Key(SwarmConstants.budgetResolveButtonKey),
            style: TextButton.styleFrom(
              visualDensity: VisualDensity.compact,
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingSmall,
              ),
            ),
            onPressed: onResolve,
            child: const Text(StringConstants.resolve),
          ),
        ],
      ),
    );
  }
}
