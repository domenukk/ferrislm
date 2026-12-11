import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:flutter/material.dart';

class VisionCapabilityGapCard extends StatelessWidget {
  final String modelName;
  final VoidCallback onSwitchModel;
  final VoidCallback onRemoveAttachments;

  const VisionCapabilityGapCard({
    super.key,
    required this.modelName,
    required this.onSwitchModel,
    required this.onRemoveAttachments,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;

    return Card(
      elevation: 0,
      color: colors.surfaceContainerHighest,
      shape: RoundedRectangleBorder(
        side: BorderSide(
          color: colors.error.withValues(alpha: 0.35),
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      margin: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
      child: Padding(
        padding: const EdgeInsets.all(16.0),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                Icon(
                  Icons.warning_amber_rounded,
                  color: colors.error,
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: Text(
                    '$modelName${StringConstants.visionUnsupportedSuffix}',
                    style: theme.textTheme.titleSmall?.copyWith(
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            Align(
              alignment: Alignment.centerRight,
              child: FittedBox(
                fit: BoxFit.scaleDown,
                alignment: Alignment.centerRight,
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    TextButton.icon(
                      icon: const Icon(Icons.delete_outline, size: 16),
                      label: const Text(StringConstants.removeImageAttachments),
                      onPressed: onRemoveAttachments,
                    ),
                    const SizedBox(width: 8.0),
                    FilledButton.icon(
                      icon: const Icon(Icons.swap_horiz, size: 16),
                      label: const Text(StringConstants.switchToVisionModel),
                      onPressed: onSwitchModel,
                    ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
