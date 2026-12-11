import 'package:flutter/material.dart';

import '../model_training_studio_types.dart';

/// Card configuring scratch pre-training student model architecture.
class TrainingPretrainCard extends StatelessWidget {
  final ScratchPretrainPreset selectedPreset;
  final ValueChanged<ScratchPretrainPreset> onPresetChanged;

  const TrainingPretrainCard({
    super.key,
    required this.selectedPreset,
    required this.onPresetChanged,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          'Select Student Model Architecture',
          style: theme.textTheme.labelLarge?.copyWith(
            fontWeight: FontWeight.bold,
          ),
        ),
        const SizedBox(height: 6.0),
        for (final ScratchPretrainPreset preset in ScratchPretrainPreset.values)
          RadioListTile<ScratchPretrainPreset>(
            key: Key('pretrain_preset_${preset.id}'),
            dense: true,
            visualDensity: VisualDensity.compact,
            contentPadding: EdgeInsets.zero,
            value: preset,
            groupValue: selectedPreset,
            title: Text(preset.label),
            subtitle: Text(preset.subtitle),
            onChanged: (ScratchPretrainPreset? next) {
              if (next != null) {
                onPresetChanged(next);
              }
            },
          ),
      ],
    );
  }
}
