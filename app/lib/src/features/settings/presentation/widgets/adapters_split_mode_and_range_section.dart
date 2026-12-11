import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../data/adapters_and_placement_config_dto.dart';
import 'adapters_and_placement_card.dart';

/// Section rendering Multi-GPU split mode and Worker Layer Range settings.
class AdaptersSplitModeAndRangeSection extends StatelessWidget {
  final SplitModeUi splitMode;
  final TextEditingController workerRangeController;
  final ValueChanged<SplitModeUi> onSplitModeChanged;
  final ValueChanged<String> onWorkerRangeSubmitted;

  const AdaptersSplitModeAndRangeSection({
    super.key,
    required this.splitMode,
    required this.workerRangeController,
    required this.onSplitModeChanged,
    required this.onWorkerRangeSubmitted,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          EngineSettingsConstants.adaptersSplitModeLabel,
          style: theme.textTheme.labelMedium?.copyWith(
            fontWeight: FontWeight.bold,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingTiny),
        SizedBox(
          width: double.infinity,
          child: _buildSplitModeSelector(),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        Text(
          EngineSettingsConstants.adaptersWorkerLayerRangeLabel,
          style: theme.textTheme.labelMedium?.copyWith(
            fontWeight: FontWeight.bold,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingTiny),
        TextField(
          key: AdaptersAndPlacementCard.workerLayerRangeFieldKey,
          controller: workerRangeController,
          style: theme.textTheme.bodyMedium?.copyWith(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          ),
          decoration: const InputDecoration(
            hintText: EngineSettingsConstants.adaptersWorkerLayerRangeHint,
            isDense: true,
            prefixIcon: Icon(
              Icons.crop_free,
              size: LayoutConstants.iconSizeSmallMedium,
            ),
          ),
          onSubmitted: onWorkerRangeSubmitted,
        ),
      ],
    );
  }

  Widget _buildSplitModeSelector() {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool showIcon = constraints.maxWidth >=
            LayoutConstants.adaptersSplitModeCompactBreakpoint;
        return SegmentedButton<SplitModeUi>(
          key: AdaptersAndPlacementCard.splitModeSegmentedButtonKey,
          showSelectedIcon: showIcon,
          style: ButtonStyle(
            visualDensity:
                showIcon ? VisualDensity.standard : VisualDensity.compact,
            padding: WidgetStateProperty.all(
              EdgeInsets.symmetric(
                horizontal: showIcon
                    ? LayoutConstants.spacingMedium
                    : LayoutConstants.spacingTiny,
              ),
            ),
          ),
          selected: <SplitModeUi>{splitMode},
          onSelectionChanged: (Set<SplitModeUi> selected) {
            if (selected.isNotEmpty) {
              onSplitModeChanged(selected.first);
            }
          },
          segments: <ButtonSegment<SplitModeUi>>[
            _buildSplitModeSegment(
              mode: SplitModeUi.none,
              label: AdaptersAndPlacementCard.splitModeNoneLabel,
              icon: Icons.computer,
              showIcon: showIcon,
            ),
            _buildSplitModeSegment(
              mode: SplitModeUi.layer,
              label: AdaptersAndPlacementCard.splitModeLayerLabel,
              icon: Icons.reorder,
              showIcon: showIcon,
            ),
            _buildSplitModeSegment(
              mode: SplitModeUi.row,
              label: AdaptersAndPlacementCard.splitModeRowLabel,
              icon: Icons.view_week,
              showIcon: showIcon,
            ),
          ],
        );
      },
    );
  }

  ButtonSegment<SplitModeUi> _buildSplitModeSegment({
    required SplitModeUi mode,
    required String label,
    required IconData icon,
    required bool showIcon,
  }) {
    return ButtonSegment<SplitModeUi>(
      value: mode,
      label: KeyedSubtree(
        key: AdaptersAndPlacementCard.splitModeSegmentKey(mode),
        child: Text(
          label,
          maxLines: 1,
          softWrap: false,
          overflow: TextOverflow.ellipsis,
        ),
      ),
      icon: showIcon ? Icon(icon, size: LayoutConstants.iconSizeSmall) : null,
    );
  }
}
