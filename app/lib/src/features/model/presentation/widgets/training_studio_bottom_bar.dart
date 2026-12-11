import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../model_training_studio_types.dart';

/// Sticky bottom action bar for admitting plan and launching training jobs.
class TrainingStudioBottomBar extends StatelessWidget {
  final bool isAdmitted;
  final VoidCallback? onStartJob;

  const TrainingStudioBottomBar({
    super.key,
    required this.isAdmitted,
    required this.onStartJob,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Container(
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        border: Border(
          top: BorderSide(color: theme.colorScheme.outlineVariant),
        ),
      ),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.end,
        children: <Widget>[
          FilledButton.icon(
            key: const Key('training_studio_start_job_button'),
            icon: const Icon(Icons.play_arrow_rounded),
            label: const Text(
              ModelTrainingStudioConstants.startJobButtonLabel,
            ),
            onPressed: isAdmitted ? onStartJob : null,
          ),
        ],
      ),
    );
  }
}
