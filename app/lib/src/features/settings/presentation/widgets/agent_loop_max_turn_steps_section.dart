import 'package:flutter/material.dart';

import '../../../../core/constants/agent_settings_constants.dart';
import '../../../../core/widgets/flm_setting_slider.dart';
import '../../../../rust/api/config.dart' as frb_config;
import '../../data/agent_tunables_config_patches.dart';
import 'agent_loop_provenance_pill.dart';
import 'agent_loop_tunables_card_constants.dart';

/// Section widget for inspecting and adjusting `agent.max_turn_steps`.
class AgentLoopMaxTurnStepsSection extends StatelessWidget {
  const AgentLoopMaxTurnStepsSection({
    super.key,
    required this.tunables,
    required this.clampedSteps,
    required this.isNarrow,
    required this.saving,
    this.provenance,
    required this.onChanged,
  });

  final ConfigAgentTunablesDto tunables;
  final int clampedSteps;
  final bool isNarrow;
  final bool saving;
  final frb_config.ConfigProvenanceItemDto? provenance;
  final ValueChanged<int> onChanged;

  static const Key sliderKey =
      Key(AgentSettingsConstants.agentMaxTurnStepsSliderKey);
  static const Key decrementKey =
      Key(AgentSettingsConstants.agentMaxTurnStepsDecrementKey);
  static const Key incrementKey =
      Key(AgentSettingsConstants.agentMaxTurnStepsIncrementKey);
  static const Key valueKey =
      Key(AgentSettingsConstants.agentMaxTurnStepsValueKey);

  @override
  Widget build(BuildContext context) {
    final String valueLabel =
        '${tunables.maxTurnSteps}${AgentLoopTunablesCardConstants.stepsSuffix}';
    return FlmSettingSlider(
      label: isNarrow
          ? AgentSettingsConstants.maxTurnStepsCompactLabel
          : AgentSettingsConstants.maxTurnStepsLabel,
      caption: AgentLoopTunablesCardConstants.maxTurnStepsCaption(),
      valueLabel: valueLabel,
      valueKey: valueKey,
      sliderKey: sliderKey,
      leadingBadge: provenance != null
          ? AgentLoopProvenancePill(item: provenance!)
          : null,
      value: clampedSteps.toDouble(),
      min: ConfigAgentTunablesDto.minMaxTurnSteps.toDouble(),
      max: ConfigAgentTunablesDto.maxMaxTurnSteps.toDouble(),
      divisions: AgentLoopTunablesCardConstants.maxTurnStepsDivisions,
      decrementKey: decrementKey,
      incrementKey: incrementKey,
      decrementTooltip: AgentSettingsConstants.tooltipDecreaseSteps,
      incrementTooltip: AgentSettingsConstants.tooltipIncreaseSteps,
      onDecrement:
          saving || clampedSteps <= ConfigAgentTunablesDto.minMaxTurnSteps
              ? null
              : () => onChanged(
                    clampedSteps - ConfigAgentTunablesDto.maxTurnStepsStep,
                  ),
      onIncrement:
          saving || clampedSteps >= ConfigAgentTunablesDto.maxMaxTurnSteps
              ? null
              : () => onChanged(
                    clampedSteps + ConfigAgentTunablesDto.maxTurnStepsStep,
                  ),
      onChanged: saving
          ? null
          : (double val) {
              final int rounded = val.round().clamp(
                    ConfigAgentTunablesDto.minMaxTurnSteps,
                    ConfigAgentTunablesDto.maxMaxTurnSteps,
                  );
              if (rounded != tunables.maxTurnSteps) {
                onChanged(rounded);
              }
            },
    );
  }
}
