import 'package:flutter/material.dart';

import 'model_training_studio_types.dart';

/// Selection list of parameter filtering presets for on-device training & fine-tuning.
///
/// Supports Attention & Router QLoRA, Sparse Active-Expert MoE QLoRA, and Layer-Streamed LOMO/GaLore.
class ParamFilterSelector extends StatelessWidget {
  final ParamFilterPreset selectedFilter;
  final ValueChanged<ParamFilterPreset> onFilterChanged;

  const ParamFilterSelector({
    super.key,
    required this.selectedFilter,
    required this.onFilterChanged,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          'Parameter Selection Filter',
          style: theme.textTheme.labelLarge?.copyWith(
            fontWeight: FontWeight.bold,
          ),
        ),
        const SizedBox(height: 4.0),
        for (final ParamFilterPreset preset in ParamFilterPreset.values)
          RadioListTile<ParamFilterPreset>(
            key: Key('param_filter_${preset.id}'),
            dense: true,
            visualDensity: VisualDensity.compact,
            contentPadding: EdgeInsets.zero,
            value: preset,
            groupValue: selectedFilter,
            title: Text(preset.label),
            subtitle: Text(preset.subtitle),
            onChanged: (ParamFilterPreset? next) {
              if (next != null) onFilterChanged(next);
            },
          ),
      ],
    );
  }
}
