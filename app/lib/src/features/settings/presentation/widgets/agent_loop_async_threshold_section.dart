import 'package:flutter/material.dart';

import '../../../../core/constants/agent_settings_constants.dart';
import '../../../../core/widgets/flm_setting_slider.dart';
import '../../../../rust/api/config.dart' as frb_config;
import '../../data/agent_tunables_config_patches.dart';
import 'agent_loop_provenance_pill.dart';
import 'agent_loop_tunables_card_constants.dart';

/// Section widget for inspecting and adjusting `agent.async_upgrade_threshold_ms`.
class AgentLoopAsyncThresholdSection extends StatelessWidget {
  const AgentLoopAsyncThresholdSection({
    super.key,
    required this.tunables,
    required this.clampedAsyncMs,
    required this.isNarrow,
    required this.saving,
    this.provenance,
    required this.onChanged,
  });

  final ConfigAgentTunablesDto tunables;
  final int clampedAsyncMs;
  final bool isNarrow;
  final bool saving;
  final frb_config.ConfigProvenanceItemDto? provenance;
  final ValueChanged<int> onChanged;

  static const Key sliderKey =
      Key(AgentSettingsConstants.agentAsyncThresholdSliderKey);
  static const Key decrementKey =
      Key(AgentSettingsConstants.agentAsyncThresholdDecrementKey);
  static const Key incrementKey =
      Key(AgentSettingsConstants.agentAsyncThresholdIncrementKey);
  static const Key valueKey =
      Key(AgentSettingsConstants.agentAsyncThresholdValueKey);

  @override
  Widget build(BuildContext context) {
    final String valueLabel =
        '${tunables.asyncUpgradeThresholdMs}${AgentLoopTunablesCardConstants.millisecondsSuffix}';
    return FlmSettingSlider(
      label: isNarrow
          ? AgentSettingsConstants.asyncThresholdCompactLabel
          : AgentSettingsConstants.asyncThresholdLabel,
      caption: AgentLoopTunablesCardConstants.asyncThresholdCaption(),
      valueLabel: valueLabel,
      valueKey: valueKey,
      sliderKey: sliderKey,
      leadingBadge: provenance != null
          ? AgentLoopProvenancePill(item: provenance!)
          : null,
      value: clampedAsyncMs.toDouble(),
      min: ConfigAgentTunablesDto.minAsyncUpgradeThresholdMs.toDouble(),
      max: ConfigAgentTunablesDto.maxAsyncUpgradeThresholdMs.toDouble(),
      divisions: AgentLoopTunablesCardConstants.asyncThresholdDivisions,
      decrementKey: decrementKey,
      incrementKey: incrementKey,
      decrementTooltip: AgentSettingsConstants.tooltipDecreaseAsync,
      incrementTooltip: AgentSettingsConstants.tooltipIncreaseAsync,
      onDecrement: saving ||
              clampedAsyncMs <=
                  ConfigAgentTunablesDto.minAsyncUpgradeThresholdMs
          ? null
          : () => onChanged(
                (clampedAsyncMs -
                        ConfigAgentTunablesDto.asyncUpgradeThresholdStepMs)
                    .clamp(
                  ConfigAgentTunablesDto.minAsyncUpgradeThresholdMs,
                  ConfigAgentTunablesDto.maxAsyncUpgradeThresholdMs,
                ),
              ),
      onIncrement: saving ||
              clampedAsyncMs >=
                  ConfigAgentTunablesDto.maxAsyncUpgradeThresholdMs
          ? null
          : () => onChanged(
                (clampedAsyncMs +
                        ConfigAgentTunablesDto.asyncUpgradeThresholdStepMs)
                    .clamp(
                  ConfigAgentTunablesDto.minAsyncUpgradeThresholdMs,
                  ConfigAgentTunablesDto.maxAsyncUpgradeThresholdMs,
                ),
              ),
      onChanged: saving
          ? null
          : (double val) {
              final int snapped =
                  ((val / ConfigAgentTunablesDto.asyncUpgradeThresholdStepMs)
                              .round() *
                          ConfigAgentTunablesDto.asyncUpgradeThresholdStepMs)
                      .clamp(
                ConfigAgentTunablesDto.minAsyncUpgradeThresholdMs,
                ConfigAgentTunablesDto.maxAsyncUpgradeThresholdMs,
              );
              if (snapped != tunables.asyncUpgradeThresholdMs) {
                onChanged(snapped);
              }
            },
    );
  }
}
