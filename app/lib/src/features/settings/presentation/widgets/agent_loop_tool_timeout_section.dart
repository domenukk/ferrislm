import 'package:flutter/material.dart';

import '../../../../core/constants/agent_settings_constants.dart';
import '../../../../core/widgets/flm_setting_slider.dart';
import '../../../../rust/api/config.dart' as frb_config;
import '../../data/agent_tunables_config_patches.dart';
import 'agent_loop_provenance_pill.dart';
import 'agent_loop_tunables_card_constants.dart';

/// Section widget for inspecting and adjusting `agent.tool_timeout_secs`.
class AgentLoopToolTimeoutSection extends StatelessWidget {
  const AgentLoopToolTimeoutSection({
    super.key,
    required this.tunables,
    required this.clampedTimeoutSecs,
    required this.isNarrow,
    required this.saving,
    this.provenance,
    required this.onChanged,
  });

  final ConfigAgentTunablesDto tunables;
  final int clampedTimeoutSecs;
  final bool isNarrow;
  final bool saving;
  final frb_config.ConfigProvenanceItemDto? provenance;
  final ValueChanged<int> onChanged;

  static const Key sliderKey =
      Key(AgentSettingsConstants.agentToolTimeoutSliderKey);
  static const Key decrementKey =
      Key(AgentSettingsConstants.agentToolTimeoutDecrementKey);
  static const Key incrementKey =
      Key(AgentSettingsConstants.agentToolTimeoutIncrementKey);
  static const Key valueKey =
      Key(AgentSettingsConstants.agentToolTimeoutValueKey);

  @override
  Widget build(BuildContext context) {
    final String valueLabel =
        '${tunables.toolTimeoutSecs}${AgentLoopTunablesCardConstants.secondsSuffix}';
    return FlmSettingSlider(
      label: isNarrow
          ? AgentSettingsConstants.toolTimeoutCompactLabel
          : AgentSettingsConstants.toolTimeoutLabel,
      caption: AgentLoopTunablesCardConstants.toolTimeoutCaption(),
      valueLabel: valueLabel,
      valueKey: valueKey,
      sliderKey: sliderKey,
      leadingBadge: provenance != null
          ? AgentLoopProvenancePill(item: provenance!)
          : null,
      value: clampedTimeoutSecs.toDouble(),
      min: ConfigAgentTunablesDto.minToolTimeoutSecs.toDouble(),
      max: ConfigAgentTunablesDto.maxToolTimeoutSecs.toDouble(),
      divisions: AgentLoopTunablesCardConstants.toolTimeoutDivisions,
      decrementKey: decrementKey,
      incrementKey: incrementKey,
      decrementTooltip: AgentSettingsConstants.tooltipDecreaseTimeout,
      incrementTooltip: AgentSettingsConstants.tooltipIncreaseTimeout,
      onDecrement: saving ||
              clampedTimeoutSecs <= ConfigAgentTunablesDto.minToolTimeoutSecs
          ? null
          : () => onChanged(
                (clampedTimeoutSecs -
                        ConfigAgentTunablesDto.toolTimeoutStepSecs)
                    .clamp(
                  ConfigAgentTunablesDto.minToolTimeoutSecs,
                  ConfigAgentTunablesDto.maxToolTimeoutSecs,
                ),
              ),
      onIncrement: saving ||
              clampedTimeoutSecs >= ConfigAgentTunablesDto.maxToolTimeoutSecs
          ? null
          : () => onChanged(
                (clampedTimeoutSecs +
                        ConfigAgentTunablesDto.toolTimeoutStepSecs)
                    .clamp(
                  ConfigAgentTunablesDto.minToolTimeoutSecs,
                  ConfigAgentTunablesDto.maxToolTimeoutSecs,
                ),
              ),
      onChanged: saving
          ? null
          : (double val) {
              final int snapped =
                  ((val / ConfigAgentTunablesDto.toolTimeoutStepSecs).round() *
                          ConfigAgentTunablesDto.toolTimeoutStepSecs)
                      .clamp(
                ConfigAgentTunablesDto.minToolTimeoutSecs,
                ConfigAgentTunablesDto.maxToolTimeoutSecs,
              );
              if (snapped != tunables.toolTimeoutSecs) {
                onChanged(snapped);
              }
            },
    );
  }
}
