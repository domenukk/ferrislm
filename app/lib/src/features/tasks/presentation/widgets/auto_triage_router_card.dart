import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/scheduled_tasks_constants.dart';
import '../../../model/presentation/cloud_tier_controls.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import 'auto_triage_tier_models.dart';

/// Card section displaying tiered complexity routing steps with tier model pickers
/// and cloud escalation fallback switch.
class AutoTriageRouterCard extends StatelessWidget {
  final Map<ModelTierSlotOption, String?> activeTierRoster;
  final String cleanMainModelName;
  final List<String> localCandidateIds;
  final int Function(String modelId) contextLengthFor;
  final void Function(ModelTierSlotOption slot, String modelId)
      onSelectTierModel;
  final bool allowCloudEscalation;
  final String cloudEscalationModel;
  final ValueChanged<bool> onCloudEscalationChanged;

  const AutoTriageRouterCard({
    super.key,
    required this.activeTierRoster,
    required this.cleanMainModelName,
    required this.localCandidateIds,
    required this.contextLengthFor,
    required this.onSelectTierModel,
    required this.allowCloudEscalation,
    required this.cloudEscalationModel,
    required this.onCloudEscalationChanged,
  });

  static const double _kStackPickerBreakpoint = 300.0;
  static const double _kPickerMaxWidthFraction = 0.50;
  static const double _kMinPickerMaxWidth = 128.0;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool stackPicker = constraints.maxWidth < _kStackPickerBreakpoint;
        final double pickerMaxWidth =
            (constraints.maxWidth * _kPickerMaxWidthFraction).clamp(
          _kMinPickerMaxWidth,
          ScheduledTasksConstants.tierPickerMaxWidth,
        );
        return Container(
          key: const Key(ScheduledTasksConstants.autoTriageCardKey),
          decoration: BoxDecoration(
            color: colors.surface.withValues(alpha: 0.55),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
          ),
          child: Column(
            children: <Widget>[
              for (int i = 0; i < kAutoTriageTierSteps.length; i++) ...<Widget>[
                if (i > 0)
                  Divider(
                    height: 1.0,
                    color: colors.outlineVariant.withValues(alpha: 0.14),
                  ),
                _buildTierStepRow(
                  step: kAutoTriageTierSteps[i],
                  theme: theme,
                  colors: colors,
                  stackPicker: stackPicker,
                  pickerMaxWidth: pickerMaxWidth,
                ),
              ],
              Divider(
                height: 1.0,
                color: colors.outlineVariant.withValues(alpha: 0.14),
              ),
              _buildCloudFallbackRow(theme, colors),
            ],
          ),
        );
      },
    );
  }

  Widget _buildTierStepRow({
    required AutoTriageTierStep step,
    required ThemeData theme,
    required ColorScheme colors,
    required bool stackPicker,
    required double pickerMaxWidth,
  }) {
    final String? assignedModelId = activeTierRoster[step.slot]?.trim();
    final bool hasAssignedModel =
        assignedModelId != null && assignedModelId.isNotEmpty;
    final String resolvedModelId =
        hasAssignedModel ? assignedModelId : cleanMainModelName;
    final String shortModel =
        hasAssignedModel ? shortDisplayModelId(assignedModelId) : 'Auto';
    final int resolvedCtx = contextLengthFor(resolvedModelId);
    final Widget picker = _buildTierPickerPopup(
      step: step,
      shortModel: shortModel,
      resolvedCtx: resolvedCtx,
      theme: theme,
      colors: colors,
      maxWidth: pickerMaxWidth,
    );
    return Padding(
      key: Key(ScheduledTasksConstants.autoTriageStepKey(step.slot.slug)),
      padding: const EdgeInsets.symmetric(
        horizontal: 10.0,
        vertical: 4.5,
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Row(
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: step.slot.svgGlyph,
                fallbackIcon: step.icon,
                size: 15.0,
                color: colors.onSurfaceVariant,
                isHighlighted: false,
              ),
              const SizedBox(width: 8.0),
              Expanded(
                child: Text(
                  step.stepTitle,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.bodySmall?.copyWith(
                    fontWeight: FontWeight.w700,
                    height: 1.15,
                  ),
                ),
              ),
              if (!stackPicker) ...<Widget>[
                const SizedBox(width: 6.0),
                picker,
              ],
            ],
          ),
          const SizedBox(height: 1.5),
          Padding(
            padding: const EdgeInsets.only(left: 23.0),
            child: Text(
              step.routingRule,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                color: colors.onSurfaceVariant,
                fontSize: 10.5,
                height: 1.2,
              ),
            ),
          ),
          if (stackPicker) ...<Widget>[
            const SizedBox(height: 4.0),
            Padding(
              padding: const EdgeInsets.only(left: 23.0),
              child: picker,
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildTierPickerPopup({
    required AutoTriageTierStep step,
    required String shortModel,
    required int resolvedCtx,
    required ThemeData theme,
    required ColorScheme colors,
    required double maxWidth,
  }) {
    return PopupMenuButton<String>(
      key: Key(ScheduledTasksConstants.autoTriageTierPickerKey(step.slot.slug)),
      tooltip:
          'Select model for ${step.slot.shortTag} tier (${formatContextWindowBadge(resolvedCtx)})',
      onSelected: (modelId) => onSelectTierModel(step.slot, modelId),
      itemBuilder: (ctx) => localCandidateIds.map((id) {
        return PopupMenuItem<String>(
          value: id,
          child: Text(
            '${step.slot.shortTag} · ${shortDisplayModelId(id)} (${formatContextWindowBadge(contextLengthFor(id))})',
          ),
        );
      }).toList(growable: false),
      child: ConstrainedBox(
        constraints: BoxConstraints(
          maxWidth: maxWidth,
        ),
        child: Container(
          padding: const EdgeInsets.symmetric(
            horizontal: 7.0,
            vertical: 3.5,
          ),
          decoration: BoxDecoration(
            color: colors.secondaryContainer.withValues(alpha: 0.65),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Flexible(
                child: Text(
                  '${step.slot.shortTag} · $shortModel',
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontSize: 10.5,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
              const SizedBox(width: 2.0),
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.chevronDown,
                fallbackIcon: Icons.arrow_drop_down_rounded,
                size: LayoutConstants.iconSizeTiny,
                color: colors.onSecondaryContainer,
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildCloudFallbackRow(ThemeData theme, ColorScheme colors) {
    return Padding(
      padding: const EdgeInsets.symmetric(
        horizontal: 10.0,
        vertical: 5.0,
      ),
      child: Row(
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.tierCloudLarge,
            fallbackIcon: Icons.cloud_outlined,
            size: 15.5,
            color: colors.onSurfaceVariant,
            isHighlighted: false,
          ),
          const SizedBox(width: 8.0),
          Expanded(
            child: Text(
              allowCloudEscalation
                  ? ScheduledTasksConstants.cloudFallbackEnabled(
                      cloudEscalationModel,
                    )
                  : ScheduledTasksConstants.localOnlyRouting,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                color: colors.onSurfaceVariant,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
          Switch(
            key: const Key(ScheduledTasksConstants.cloudEscalationSwitchKey),
            value: allowCloudEscalation,
            materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
            onChanged: onCloudEscalationChanged,
          ),
        ],
      ),
    );
  }
}
