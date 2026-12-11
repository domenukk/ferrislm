import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../model_training_studio_types.dart';
import '../param_filter_selector.dart';

/// Card configuring Fine-Tune checkpoint hyperparameters (ParamFilter and LoRA Rank).
class TrainingFineTuneCard extends StatelessWidget {
  final ParamFilterPreset selectedParamFilter;
  final ValueChanged<ParamFilterPreset> onParamFilterChanged;
  final int loraRank;
  final ValueChanged<int> onLoraRankChanged;
  final int seqLen;

  const TrainingFineTuneCard({
    super.key,
    required this.selectedParamFilter,
    required this.onParamFilterChanged,
    required this.loraRank,
    required this.onLoraRankChanged,
    this.seqLen = 1024,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isCompact =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;

    final Widget rankLabel = Text(
      'LoRA Rank (r = $loraRank) • Sequence Length ($seqLen)',
      style: theme.textTheme.bodySmall,
    );

    final Widget rankSelector = SegmentedButton<int>(
      showSelectedIcon: false,
      style: SegmentedButton.styleFrom(
        visualDensity: VisualDensity.compact,
      ),
      segments: const <ButtonSegment<int>>[
        ButtonSegment<int>(value: 8, label: Text('r=8')),
        ButtonSegment<int>(value: 16, label: Text('r=16')),
        ButtonSegment<int>(value: 32, label: Text('r=32')),
      ],
      selected: <int>{loraRank},
      onSelectionChanged: (Set<int> s) {
        onLoraRankChanged(s.first);
      },
    );

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        ParamFilterSelector(
          selectedFilter: selectedParamFilter,
          onFilterChanged: onParamFilterChanged,
        ),
        const SizedBox(height: 8.0),
        if (isCompact) ...<Widget>[
          rankLabel,
          const SizedBox(height: 6.0),
          rankSelector,
        ] else
          Row(
            children: <Widget>[
              Expanded(child: rankLabel),
              rankSelector,
            ],
          ),
      ],
    );
  }
}
