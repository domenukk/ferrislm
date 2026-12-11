import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/agent_settings_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/utils/safe_async_helpers.dart';
import '../../../../rust/api/config.dart' as frb_config;
import '../../data/settings_config_gateway.dart';
import 'agent_loop_async_threshold_section.dart';
import 'agent_loop_max_turn_steps_section.dart';
import 'agent_loop_tool_timeout_section.dart';
import 'agent_loop_tunables_card_constants.dart';
import 'settings_card_header.dart';

export 'agent_loop_async_threshold_section.dart';
export 'agent_loop_max_turn_steps_section.dart';
export 'agent_loop_provenance_pill.dart';
export 'agent_loop_tool_timeout_section.dart';
export 'agent_loop_tunables_card_constants.dart';

/// Settings › Tools & Agents card exposing `[agent]` runtime loop and tool
/// execution tunables (`L150.B.3`):
/// - `agent.max_turn_steps` (`1..200`, default `25`)
/// - `agent.tool_timeout_secs` (`5..600` seconds, default `30`)
/// - `agent.async_upgrade_threshold_ms` (`500..30000` ms, default `2500`)
class AgentLoopTunablesCard extends ConsumerStatefulWidget {
  const AgentLoopTunablesCard({
    super.key,
    this.gateway,
    this.initialConfig,
    this.onChanged,
  });

  final SettingsConfigGateway? gateway;
  final ConfigAgentTunablesDto? initialConfig;
  final ValueChanged<ConfigAgentTunablesDto>? onChanged;

  static const Key cardKey =
      Key(AgentSettingsConstants.agentLoopTunablesCardKey);
  static const Key resetDefaultsKey =
      Key(AgentSettingsConstants.agentLoopResetDefaultsKey);

  static const Key maxTurnStepsSliderKey =
      AgentLoopMaxTurnStepsSection.sliderKey;
  static const Key maxTurnStepsDecrementKey =
      AgentLoopMaxTurnStepsSection.decrementKey;
  static const Key maxTurnStepsIncrementKey =
      AgentLoopMaxTurnStepsSection.incrementKey;
  static const Key maxTurnStepsValueKey = AgentLoopMaxTurnStepsSection.valueKey;

  static const Key toolTimeoutSecsSliderKey =
      AgentLoopToolTimeoutSection.sliderKey;
  static const Key toolTimeoutSecsDecrementKey =
      AgentLoopToolTimeoutSection.decrementKey;
  static const Key toolTimeoutSecsIncrementKey =
      AgentLoopToolTimeoutSection.incrementKey;
  static const Key toolTimeoutSecsValueKey =
      AgentLoopToolTimeoutSection.valueKey;

  static const Key asyncThresholdMsSliderKey =
      AgentLoopAsyncThresholdSection.sliderKey;
  static const Key asyncThresholdMsDecrementKey =
      AgentLoopAsyncThresholdSection.decrementKey;
  static const Key asyncThresholdMsIncrementKey =
      AgentLoopAsyncThresholdSection.incrementKey;
  static const Key asyncThresholdMsValueKey =
      AgentLoopAsyncThresholdSection.valueKey;
  static const Key errorBannerKey =
      Key(AgentSettingsConstants.agentLoopTunablesErrorBannerKey);

  static const String cardTitle = AgentSettingsConstants.agentTunablesCardTitle;
  static const String cardCompactTitle =
      AgentSettingsConstants.agentTunablesCardCompactTitle;
  static const String cardSubtitle =
      AgentSettingsConstants.agentTunablesCardSubtitle;
  static const String resetLabel =
      AgentSettingsConstants.agentTunablesResetLabel;
  static const String resetCompactLabel =
      AgentSettingsConstants.agentTunablesResetCompactLabel;
  static const String stepsSuffix = AgentLoopTunablesCardConstants.stepsSuffix;
  static const String secondsSuffix =
      AgentLoopTunablesCardConstants.secondsSuffix;
  static const String millisecondsSuffix =
      AgentLoopTunablesCardConstants.millisecondsSuffix;

  @override
  ConsumerState<AgentLoopTunablesCard> createState() =>
      _AgentLoopTunablesCardState();
}

class _AgentLoopTunablesCardState extends ConsumerState<AgentLoopTunablesCard> {
  late ConfigAgentTunablesDto _config;
  List<frb_config.ConfigProvenanceItemDto> _provenance =
      const <frb_config.ConfigProvenanceItemDto>[];
  StreamSubscription<frb_config.ConfigOverviewDto>? _updatesSub;
  bool _saving = false;
  String? _errorText;

  SettingsConfigGateway get _effectiveGateway =>
      widget.gateway ?? ref.read(settingsConfigGatewayProvider);

  @override
  void initState() {
    super.initState();
    _config = widget.initialConfig ?? const ConfigAgentTunablesDto();
    _hydrateFromGateway();
  }

  @override
  void didUpdateWidget(covariant AgentLoopTunablesCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.gateway != oldWidget.gateway) {
      unawaited(
        cancelSubscriptionSafely(_updatesSub, tag: 'AgentLoopTunablesCard'),
      );
      _updatesSub = null;
      _hydrateFromGateway();
    } else if (widget.initialConfig != null &&
        widget.initialConfig != oldWidget.initialConfig) {
      setState(() {
        _config = widget.initialConfig!;
      });
    }
  }

  @override
  void dispose() {
    unawaited(
      cancelSubscriptionSafely(_updatesSub, tag: 'AgentLoopTunablesCard'),
    );
    super.dispose();
  }

  void _hydrateFromGateway() {
    final SettingsConfigGateway gateway = _effectiveGateway;
    runFutureSafely<frb_config.ConfigOverviewDto>(
      gateway.snapshot,
      tag: 'AgentLoopTunablesCard',
      onValue: (frb_config.ConfigOverviewDto dto) {
        if (!mounted) {
          return;
        }
        setState(() {
          _config = ConfigAgentTunablesDto.fromTomlText(dto.tomlText);
          _provenance = dto.provenance;
        });
      },
    );

    try {
      _updatesSub = gateway.updates().listen(
        (frb_config.ConfigOverviewDto dto) {
          if (!mounted) {
            return;
          }
          setState(() {
            _config = ConfigAgentTunablesDto.fromTomlText(dto.tomlText);
            _provenance = dto.provenance;
          });
        },
        onError: (Object err, StackTrace st) {
          debugPrint(
            '[AgentLoopTunablesCard] stream update error: $err\n$st',
          );
        },
      );
    } on Object catch (err) {
      debugPrint(
        '[AgentLoopTunablesCard] updates subscription skipped: $err',
      );
    }
  }

  frb_config.ConfigProvenanceItemDto? _provenanceFor(String key) {
    for (final frb_config.ConfigProvenanceItemDto item in _provenance) {
      if (item.key == key) {
        return item;
      }
    }
    return null;
  }

  Future<void> _applyTunables(ConfigAgentTunablesDto next) async {
    setState(() {
      _config = next;
      _saving = true;
      _errorText = null;
    });
    widget.onChanged?.call(next);
    try {
      final frb_config.ConfigOverviewDto saved =
          await _effectiveGateway.applyPatch(
        SettingsAgentTunablesPatch.fromDto(next),
      );
      if (!mounted) {
        return;
      }
      setState(() {
        _config = ConfigAgentTunablesDto.fromTomlText(saved.tomlText);
        _provenance = saved.provenance;
        _saving = false;
      });
    } on Object catch (err, st) {
      debugPrint('[AgentLoopTunablesCard] applyPatch failed: $err\n$st');
      if (mounted) {
        setState(() {
          _saving = false;
          _errorText = err.toString();
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme scheme = theme.colorScheme;
    final ConfigAgentTunablesDto tunables = _config;

    final bool isDefault =
        tunables.maxTurnSteps == ConfigAgentTunablesDto.defaultMaxTurnSteps &&
            tunables.toolTimeoutSecs ==
                ConfigAgentTunablesDto.defaultToolTimeoutSecs &&
            tunables.asyncUpgradeThresholdMs ==
                ConfigAgentTunablesDto.defaultAsyncUpgradeThresholdMs;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isNarrow = constraints.maxWidth <
            LayoutConstants.agentTunablesCompactWidthBreakpoint;

        return Card(
          key: AgentLoopTunablesCard.cardKey,
          child: Padding(
            padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                _buildHeaderRow(isNarrow, isDefault),
                const SizedBox(height: LayoutConstants.spacingTiny),
                Text(
                  AgentLoopTunablesCard.cardSubtitle,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
                ),
                const SizedBox(height: LayoutConstants.spacingMedium),
                _buildSections(tunables, isNarrow),
                if (_errorText != null) ...<Widget>[
                  const SizedBox(height: LayoutConstants.spacingSmall),
                  Text(
                    _errorText!,
                    key: AgentLoopTunablesCard.errorBannerKey,
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: scheme.error,
                    ),
                  ),
                ],
              ],
            ),
          ),
        );
      },
    );
  }

  Widget _buildHeaderRow(bool isNarrow, bool isDefault) {
    final String title = isNarrow
        ? AgentLoopTunablesCard.cardCompactTitle
        : AgentLoopTunablesCard.cardTitle;
    return Row(
      children: <Widget>[
        Expanded(
          child: SettingsCardHeader(
            icon: Icons.loop_rounded,
            title: title,
          ),
        ),
        if (_saving)
          const Padding(
            padding: EdgeInsets.only(right: LayoutConstants.spacingSmall),
            child: SizedBox(
              width: LayoutConstants.iconSizeSmall,
              height: LayoutConstants.iconSizeSmall,
              child: CircularProgressIndicator(
                strokeWidth: LayoutConstants.progressIndicatorStrokeWidth,
              ),
            ),
          ),
        TextButton.icon(
          key: AgentLoopTunablesCard.resetDefaultsKey,
          onPressed: _saving || isDefault
              ? null
              : () => _applyTunables(const ConfigAgentTunablesDto()),
          icon: const Icon(
            Icons.restart_alt,
            size: LayoutConstants.iconSizeSmall,
          ),
          label: Text(
            isNarrow
                ? AgentLoopTunablesCard.resetCompactLabel
                : AgentLoopTunablesCard.resetLabel,
          ),
        ),
      ],
    );
  }

  Widget _buildSections(ConfigAgentTunablesDto tunables, bool isNarrow) {
    final int clampedSteps = tunables.maxTurnSteps.clamp(
      ConfigAgentTunablesDto.minMaxTurnSteps,
      ConfigAgentTunablesDto.maxMaxTurnSteps,
    );
    final int clampedTimeoutSecs = tunables.toolTimeoutSecs.clamp(
      ConfigAgentTunablesDto.minToolTimeoutSecs,
      ConfigAgentTunablesDto.maxToolTimeoutSecs,
    );
    final int clampedAsyncMs = tunables.asyncUpgradeThresholdMs.clamp(
      ConfigAgentTunablesDto.minAsyncUpgradeThresholdMs,
      ConfigAgentTunablesDto.maxAsyncUpgradeThresholdMs,
    );

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        AgentLoopMaxTurnStepsSection(
          tunables: tunables,
          clampedSteps: clampedSteps,
          isNarrow: isNarrow,
          saving: _saving,
          provenance: _provenanceFor(
            AgentLoopTunablesCardConstants.maxTurnStepsProvenanceKey,
          ),
          onChanged: (int nextSteps) => _applyTunables(
            tunables.copyWith(maxTurnSteps: nextSteps),
          ),
        ),
        const Divider(height: LayoutConstants.spacingLarge),
        AgentLoopToolTimeoutSection(
          tunables: tunables,
          clampedTimeoutSecs: clampedTimeoutSecs,
          isNarrow: isNarrow,
          saving: _saving,
          provenance: _provenanceFor(
            AgentLoopTunablesCardConstants.toolTimeoutProvenanceKey,
          ),
          onChanged: (int nextTimeout) => _applyTunables(
            tunables.copyWith(toolTimeoutSecs: nextTimeout),
          ),
        ),
        const Divider(height: LayoutConstants.spacingLarge),
        AgentLoopAsyncThresholdSection(
          tunables: tunables,
          clampedAsyncMs: clampedAsyncMs,
          isNarrow: isNarrow,
          saving: _saving,
          provenance: _provenanceFor(
            AgentLoopTunablesCardConstants.asyncThresholdProvenanceKey,
          ),
          onChanged: (int nextAsync) => _applyTunables(
            tunables.copyWith(asyncUpgradeThresholdMs: nextAsync),
          ),
        ),
      ],
    );
  }
}
