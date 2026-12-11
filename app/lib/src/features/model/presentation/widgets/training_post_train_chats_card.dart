import 'package:flutter/material.dart';

import '../model_training_studio_types.dart';
import '../param_filter_selector.dart';

/// Card configuring post-training dataset curation from recent conversation trajectories.
class TrainingPostTrainChatsCard extends StatelessWidget {
  final ConversationPostTrainFilter selectedChatFilter;
  final ValueChanged<ConversationPostTrainFilter> onChatFilterChanged;
  final ParamFilterPreset selectedParamFilter;
  final ValueChanged<ParamFilterPreset> onParamFilterChanged;

  const TrainingPostTrainChatsCard({
    super.key,
    required this.selectedChatFilter,
    required this.onChatFilterChanged,
    required this.selectedParamFilter,
    required this.onParamFilterChanged,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          '1. Curate Recent Conversation Trajectories',
          style: theme.textTheme.labelLarge?.copyWith(
            fontWeight: FontWeight.bold,
          ),
        ),
        const SizedBox(height: 6.0),
        for (final ConversationPostTrainFilter f
            in ConversationPostTrainFilter.values)
          RadioListTile<ConversationPostTrainFilter>(
            key: Key('post_train_filter_${f.id}'),
            dense: true,
            visualDensity: VisualDensity.compact,
            contentPadding: EdgeInsets.zero,
            value: f,
            groupValue: selectedChatFilter,
            title: Text(f.label),
            subtitle: Text(f.subtitle),
            onChanged: (ConversationPostTrainFilter? next) {
              if (next != null) {
                onChatFilterChanged(next);
              }
            },
          ),
        const SizedBox(height: 8.0),
        ParamFilterSelector(
          selectedFilter: selectedParamFilter,
          onFilterChanged: onParamFilterChanged,
        ),
      ],
    );
  }
}
