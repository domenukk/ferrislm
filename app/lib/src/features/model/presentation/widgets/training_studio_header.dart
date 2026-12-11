import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../model_training_studio_types.dart';
import 'onboarding_svg_icons.dart';

/// Top header bar for the Model Training Studio modal sheet.
class TrainingStudioHeader extends StatelessWidget {
  final VoidCallback onClose;
  final bool isCompact;

  const TrainingStudioHeader({
    super.key,
    required this.onClose,
    this.isCompact = false,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Padding(
      padding: EdgeInsets.fromLTRB(
        isCompact
            ? LayoutConstants.spacingMedium
            : LayoutConstants.spacingLarge,
        isCompact
            ? LayoutConstants.spacingSmall
            : LayoutConstants.spacingMedium,
        LayoutConstants.spacingSmall,
        LayoutConstants.spacingTiny,
      ),
      child: Row(
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.reasoningSpark,
            fallbackIcon: Icons.model_training_rounded,
            size: isCompact ? 20.0 : 24.0,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              isCompact
                  ? 'Training & Distillation Studio'
                  : ModelTrainingStudioConstants.studioTitle,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: (isCompact
                      ? theme.textTheme.titleSmall
                      : theme.textTheme.titleMedium)
                  ?.copyWith(
                fontWeight: FontWeight.bold,
              ),
            ),
          ),
          IconButton(
            key: const Key('model_training_studio_close_button'),
            visualDensity: isCompact ? VisualDensity.compact : null,
            icon: const Icon(Icons.close_rounded),
            onPressed: onClose,
          ),
        ],
      ),
    );
  }
}

/// Dynamic status or refusal feedback banner for the Model Training Studio.
class TrainingStudioStatusBanner extends StatelessWidget {
  final String statusMessage;

  const TrainingStudioStatusBanner({
    super.key,
    required this.statusMessage,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isRefused = statusMessage.startsWith('Training job refused');
    final Color bgColor = isRefused
        ? theme.colorScheme.errorContainer
        : theme.colorScheme.primaryContainer;
    final Color fgColor = isRefused
        ? theme.colorScheme.onErrorContainer
        : theme.colorScheme.onPrimaryContainer;
    final IconData icon = isRefused
        ? Icons.error_outline_rounded
        : Icons.check_circle_outline_rounded;

    return Container(
      key: const Key('training_studio_status_banner'),
      margin: const EdgeInsets.only(bottom: 12.0),
      padding: const EdgeInsets.all(12.0),
      decoration: BoxDecoration(
        color: bgColor,
        borderRadius: BorderRadius.circular(10.0),
      ),
      child: Row(
        children: <Widget>[
          Icon(
            icon,
            color: fgColor,
          ),
          const SizedBox(width: 8.0),
          Expanded(
            child: Text(
              statusMessage,
              style: theme.textTheme.bodySmall?.copyWith(
                color: fgColor,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
