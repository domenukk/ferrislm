import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../model_training_studio_types.dart';
import 'onboarding_svg_icons.dart';

/// Workflow mode selector chips for the Model Training Studio.
class TrainingStudioWorkflowTabs extends StatelessWidget {
  final TrainingStudioWorkflowTab activeTab;
  final ValueChanged<TrainingStudioWorkflowTab> onTabSelected;
  final bool isCompact;

  const TrainingStudioWorkflowTabs({
    super.key,
    required this.activeTab,
    required this.onTabSelected,
    this.isCompact = false,
  });

  @override
  Widget build(BuildContext context) {
    final List<Widget> chips = <Widget>[
      for (final TrainingStudioWorkflowTab tab
          in TrainingStudioWorkflowTab.values)
        ChoiceChip(
          key: Key('training_studio_tab_${tab.id}'),
          avatar: OnboardingSvgIcon(
            glyph: tab.svgGlyph,
            fallbackIcon: tab.icon,
            size: isCompact ? 13.0 : 15.0,
            isHighlighted: activeTab == tab,
          ),
          labelPadding: EdgeInsets.symmetric(
            horizontal: isCompact ? 3.0 : 6.0,
          ),
          padding: EdgeInsets.symmetric(
            horizontal: isCompact ? 6.0 : 10.0,
            vertical: 2.0,
          ),
          label: Text(
            isCompact ? tab.compactLabel : tab.shortLabel,
            softWrap: false,
            overflow: TextOverflow.visible,
            style: TextStyle(fontSize: isCompact ? 11.0 : 12.0),
          ),
          visualDensity: VisualDensity.compact,
          selected: activeTab == tab,
          onSelected: (_) => onTabSelected(tab),
        ),
    ];

    final Widget chipRow = Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        for (int i = 0; i < chips.length; i++) ...<Widget>[
          if (i > 0) SizedBox(width: isCompact ? 4.0 : 6.0),
          chips[i],
        ],
      ],
    );

    return Padding(
      padding: EdgeInsets.symmetric(
        horizontal: isCompact
            ? LayoutConstants.spacingSmall
            : LayoutConstants.spacingMedium,
      ),
      child: Align(
        alignment: isCompact ? Alignment.centerLeft : Alignment.center,
        child: FittedBox(
          fit: BoxFit.scaleDown,
          alignment: Alignment.centerLeft,
          child: chipRow,
        ),
      ),
    );
  }
}

/// Description card summarizing the currently active workflow mode.
class TrainingStudioWorkflowDescriptionCard extends StatelessWidget {
  final TrainingStudioWorkflowTab activeTab;

  const TrainingStudioWorkflowDescriptionCard({
    super.key,
    required this.activeTab,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Container(
      padding: const EdgeInsets.all(12.0),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        borderRadius: BorderRadius.circular(10.0),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(
            activeTab.label,
            style: theme.textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.bold,
            ),
          ),
          const SizedBox(height: 4.0),
          Text(
            activeTab.description,
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ],
      ),
    );
  }
}
