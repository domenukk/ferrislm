import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/utils/safe_async_helpers.dart';
import '../../../../core/widgets/flm_setting_slider.dart';
import '../../../../rust/api/config.dart' as frb_config;
import '../../data/settings_config_gateway.dart';
import '../../data/settings_patch.dart';
import 'collapsible_settings_card.dart';
import 'wgpu_shader_bounds_selector.dart';

/// Settings › Models & Hardware card exposing `[engine.moe]` dynamic Top-$p$
/// routing, active expert bounds (`min_k` / `max_k`), and prefill cold-expert
/// cache limits (`L150.B.2`).
class EngineMoeConfigCard extends ConsumerStatefulWidget {
  const EngineMoeConfigCard({
    super.key,
    this.gateway,
    this.initialConfig,
    this.initialShaderBounds,
    this.onChanged,
    this.onShaderBoundsChanged,
    this.collapsible = false,
    this.initiallyExpanded = true,
  });

  final SettingsConfigGateway? gateway;
  final ConfigEngineMoeDto? initialConfig;
  final WgpuShaderBoundsOption? initialShaderBounds;
  final ValueChanged<ConfigEngineMoeDto>? onChanged;
  final ValueChanged<WgpuShaderBoundsOption>? onShaderBoundsChanged;
  final bool collapsible;
  final bool initiallyExpanded;

  static const Key cardKey = Key(EngineSettingsConstants.engineMoeCardKey);
  static const Key presetSelectorKey = Key(
    EngineSettingsConstants.engineMoePresetSelectorKey,
  );
  static const String cardTitle = EngineSettingsConstants.engineMoeCardTitle;

  static const Key minKDecrementButtonKey = Key(
    EngineSettingsConstants.engineMoeMinKDecrementKey,
  );
  static const Key minKIncrementButtonKey = Key(
    EngineSettingsConstants.engineMoeMinKIncrementKey,
  );
  static const Key minKSliderKey =
      Key(EngineSettingsConstants.engineMoeMinKSliderKey);
  static const Key minKValueKey =
      Key(EngineSettingsConstants.engineMoeMinKValueKey);

  static const Key maxKDecrementButtonKey = Key(
    EngineSettingsConstants.engineMoeMaxKDecrementKey,
  );
  static const Key maxKIncrementButtonKey = Key(
    EngineSettingsConstants.engineMoeMaxKIncrementKey,
  );
  static const Key maxKSliderKey =
      Key(EngineSettingsConstants.engineMoeMaxKSliderKey);
  static const Key maxKValueKey =
      Key(EngineSettingsConstants.engineMoeMaxKValueKey);

  static const Key topPExpertsToggleKey = Key(
    EngineSettingsConstants.engineMoeTopPExpertsToggleKey,
  );
  static const Key topPExpertsSliderKey = Key(
    EngineSettingsConstants.engineMoeTopPExpertsSliderKey,
  );
  static const Key topPExpertsValueKey = Key(
    EngineSettingsConstants.engineMoeTopPExpertsValueKey,
  );

  static const Key maxColdExpertsDecrementButtonKey = Key(
    EngineSettingsConstants.engineMoeMaxColdExpertsDecrementKey,
  );
  static const Key maxColdExpertsIncrementButtonKey = Key(
    EngineSettingsConstants.engineMoeMaxColdExpertsIncrementKey,
  );
  static const Key maxColdExpertsSliderKey = Key(
    EngineSettingsConstants.engineMoeMaxColdExpertsSliderKey,
  );
  static const Key maxColdExpertsValueKey = Key(
    EngineSettingsConstants.engineMoeMaxColdExpertsValueKey,
  );
  static const Key errorBannerKey = Key(
    EngineSettingsConstants.engineMoeErrorBannerKey,
  );

  static const int minStepperK = ConfigEngineMoeDto.minExpertsK;
  static const int maxStepperK = ConfigEngineMoeDto.maxStepperExpertsK;
  static const int expertsKDivisions = maxStepperK - minStepperK;

  static const double minTopP = ConfigEngineMoeDto.minTopPExperts;
  static const double maxTopP = ConfigEngineMoeDto.maxTopPExperts;
  static const int topPDivisions = 19;

  static const int minColdExperts = 4;
  static const int maxColdExperts = 256;
  static const int coldExpertsStep = 4;
  static const int coldExpertsDivisions =
      (maxColdExperts - minColdExperts) ~/ coldExpertsStep;

  static const double _compactWidthBreakpoint =
      LayoutConstants.engineMoeCompactWidthBreakpoint;

  @override
  ConsumerState<EngineMoeConfigCard> createState() =>
      _EngineMoeConfigCardState();
}

class _EngineMoeConfigCardState extends ConsumerState<EngineMoeConfigCard> {
  late ConfigEngineMoeDto _config;
  late WgpuShaderBoundsOption _shaderBounds;
  bool _forceCustomPreset = false;
  String? _errorMessage;
  StreamSubscription<frb_config.ConfigOverviewDto>? _updatesSub;

  SettingsConfigGateway get _effectiveGateway =>
      widget.gateway ?? ref.read(settingsConfigGatewayProvider);

  EngineMoePreset get _activePreset =>
      _forceCustomPreset ? EngineMoePreset.custom : _config.preset;

  @override
  void initState() {
    super.initState();
    _config = widget.initialConfig ?? ConfigEngineMoeDto.classR;
    _shaderBounds =
        widget.initialShaderBounds ?? WgpuShaderBoundsOption.checked;
    _hydrateFromGateway();
  }

  @override
  void didUpdateWidget(covariant EngineMoeConfigCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.gateway != oldWidget.gateway) {
      unawaited(
        cancelSubscriptionSafely(_updatesSub, tag: 'EngineMoeConfigCard'),
      );
      _updatesSub = null;
      _hydrateFromGateway();
    } else {
      final bool moeChanged = widget.initialConfig != null &&
          widget.initialConfig != oldWidget.initialConfig;
      final bool boundsChanged = widget.initialShaderBounds != null &&
          widget.initialShaderBounds != oldWidget.initialShaderBounds;
      if (moeChanged || boundsChanged) {
        setState(() {
          if (moeChanged) {
            _config = widget.initialConfig!;
            _forceCustomPreset = _config.preset == EngineMoePreset.custom;
          }
          if (boundsChanged) {
            _shaderBounds = widget.initialShaderBounds!;
          }
        });
      }
    }
  }

  @override
  void dispose() {
    unawaited(
      cancelSubscriptionSafely(_updatesSub, tag: 'EngineMoeConfigCard'),
    );
    super.dispose();
  }

  void _hydrateFromGateway() {
    final SettingsConfigGateway gateway = _effectiveGateway;
    runFutureSafely<frb_config.ConfigOverviewDto>(
      gateway.snapshot,
      tag: 'EngineMoeConfigCard',
      onValue: (frb_config.ConfigOverviewDto dto) {
        if (!mounted) {
          return;
        }
        setState(() {
          _config = ConfigEngineMoeDto.fromTomlText(dto.tomlText);
          _shaderBounds = WgpuShaderBoundsOption.fromWireOrDefault(
            dto.wgpuShaderBounds,
          );
          _forceCustomPreset = _config.preset == EngineMoePreset.custom;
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
            _config = ConfigEngineMoeDto.fromTomlText(dto.tomlText);
            _shaderBounds = WgpuShaderBoundsOption.fromWireOrDefault(
              dto.wgpuShaderBounds,
            );
            _forceCustomPreset = _config.preset == EngineMoePreset.custom;
          });
        },
        onError: (Object err, StackTrace st) {
          debugPrint('[EngineMoeConfigCard] stream update error: $err\n$st');
        },
      );
    } on Object catch (err) {
      debugPrint(
        '[EngineMoeConfigCard] updates subscription skipped: $err',
      );
    }
  }

  Future<void> _applyMoeUpdate(
    ConfigEngineMoeDto next, {
    bool forceCustom = false,
  }) async {
    setState(() {
      _errorMessage = null;
      _config = next;
      _forceCustomPreset = forceCustom || next.preset == EngineMoePreset.custom;
    });
    widget.onChanged?.call(next);
    try {
      final frb_config.ConfigOverviewDto saved =
          await _effectiveGateway.applyPatch(
        SettingsEngineMoePatch.fromDto(next),
      );
      if (!mounted) {
        return;
      }
      setState(() {
        _config = ConfigEngineMoeDto.fromTomlText(saved.tomlText);
        _forceCustomPreset =
            forceCustom || _config.preset == EngineMoePreset.custom;
      });
    } on Object catch (err, st) {
      debugPrint('[EngineMoeConfigCard] applyPatch failed: $err\n$st');
      if (!mounted) {
        return;
      }
      setState(() {
        _errorMessage = err.toString();
      });
    }
  }

  Future<void> _applyShaderBoundsUpdate(WgpuShaderBoundsOption next) async {
    setState(() {
      _errorMessage = null;
      _shaderBounds = next;
    });
    widget.onShaderBoundsChanged?.call(next);
    try {
      final frb_config.ConfigOverviewDto saved =
          await _effectiveGateway.apply(WgpuShaderBoundsPatch(next));
      if (!mounted) {
        return;
      }
      setState(() {
        _shaderBounds = WgpuShaderBoundsOption.fromWireOrDefault(
          saved.wgpuShaderBounds,
        );
      });
    } on Object catch (err, st) {
      debugPrint(
        '[EngineMoeConfigCard] apply WgpuShaderBoundsPatch failed: $err\n$st',
      );
      if (!mounted) {
        return;
      }
      setState(() {
        _errorMessage = err.toString();
      });
    }
  }

  void _updateMinK(int rawMinK) {
    final int nextMinK = rawMinK.clamp(
      EngineMoeConfigCard.minStepperK,
      EngineMoeConfigCard.maxStepperK,
    );
    final int nextMaxK = math.max(_config.maxK, nextMinK).clamp(
          EngineMoeConfigCard.minStepperK,
          EngineMoeConfigCard.maxStepperK,
        );
    if (nextMinK != _config.minK || nextMaxK != _config.maxK) {
      _applyMoeUpdate(
        _config.copyWith(minK: nextMinK, maxK: nextMaxK),
        forceCustom: true,
      );
    }
  }

  void _updateMaxK(int rawMaxK) {
    final int nextMaxK = rawMaxK.clamp(
      EngineMoeConfigCard.minStepperK,
      EngineMoeConfigCard.maxStepperK,
    );
    final int nextMinK = math.min(_config.minK, nextMaxK).clamp(
          EngineMoeConfigCard.minStepperK,
          EngineMoeConfigCard.maxStepperK,
        );
    if (nextMinK != _config.minK || nextMaxK != _config.maxK) {
      _applyMoeUpdate(
        _config.copyWith(minK: nextMinK, maxK: nextMaxK),
        forceCustom: true,
      );
    }
  }

  static double _snapTopP(double rawValue) {
    final double stepped =
        ((rawValue * LayoutConstants.samplingSnapGridMultiplier).round() /
                LayoutConstants.samplingSnapGridMultiplier)
            .clamp(
      EngineMoeConfigCard.minTopP,
      EngineMoeConfigCard.maxTopP,
    );
    return double.parse(stepped.toStringAsFixed(2));
  }

  static int _snapColdExperts(int rawValue) {
    final int stepped =
        ((rawValue / EngineMoeConfigCard.coldExpertsStep).round() *
                EngineMoeConfigCard.coldExpertsStep)
            .clamp(
      EngineMoeConfigCard.minColdExperts,
      EngineMoeConfigCard.maxColdExperts,
    );
    return stepped;
  }

  Widget _buildErrorBanner(ThemeData theme) {
    return Container(
      key: EngineMoeConfigCard.errorBannerKey,
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: theme.colorScheme.errorContainer,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        children: <Widget>[
          Icon(
            Icons.error_outline,
            size: LayoutConstants.iconSizeSmallMedium,
            color: theme.colorScheme.onErrorContainer,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              _errorMessage!,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onErrorContainer,
              ),
            ),
          ),
        ],
      ),
    );
  }

  ButtonStyle _buildPresetButtonStyle(ThemeData theme, bool compact) {
    return ButtonStyle(
      visualDensity: compact ? VisualDensity.compact : VisualDensity.standard,
      padding: WidgetStateProperty.all(
        EdgeInsets.symmetric(
          horizontal: compact
              ? LayoutConstants.spacingTiny
              : LayoutConstants.spacingMedium,
        ),
      ),
      backgroundColor: WidgetStateProperty.resolveWith(
        (Set<WidgetState> states) {
          if (states.contains(WidgetState.selected)) {
            return theme.colorScheme.primaryContainer.withValues(
              alpha: LayoutConstants.selectedChipFillAlpha,
            );
          }
          return null;
        },
      ),
      foregroundColor: WidgetStateProperty.resolveWith(
        (Set<WidgetState> states) {
          if (states.contains(WidgetState.selected)) {
            return theme.colorScheme.primary;
          }
          return theme.colorScheme.onSurface;
        },
      ),
    );
  }

  List<ButtonSegment<EngineMoePreset>> _buildPresetSegments(bool compact) {
    return <ButtonSegment<EngineMoePreset>>[
      ButtonSegment<EngineMoePreset>(
        value: EngineMoePreset.classR,
        label: Text(
          compact
              ? EngineSettingsConstants.engineMoePresetClassRCompactLabel
              : EngineSettingsConstants.engineMoePresetClassRLabel,
          maxLines: 1,
          softWrap: false,
          overflow: TextOverflow.ellipsis,
        ),
      ),
      ButtonSegment<EngineMoePreset>(
        value: EngineMoePreset.classS,
        label: Text(
          compact
              ? EngineSettingsConstants.engineMoePresetClassSCompactLabel
              : EngineSettingsConstants.engineMoePresetClassSLabel,
          maxLines: 1,
          softWrap: false,
          overflow: TextOverflow.ellipsis,
        ),
      ),
      const ButtonSegment<EngineMoePreset>(
        value: EngineMoePreset.custom,
        label: Text(
          EngineSettingsConstants.engineMoePresetCustomLabel,
          maxLines: 1,
          softWrap: false,
          overflow: TextOverflow.ellipsis,
        ),
      ),
    ];
  }

  Widget _buildPresetSelector(ThemeData theme) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool compact =
            constraints.maxWidth < EngineMoeConfigCard._compactWidthBreakpoint;
        return SizedBox(
          width: double.infinity,
          child: SegmentedButton<EngineMoePreset>(
            key: EngineMoeConfigCard.presetSelectorKey,
            showSelectedIcon: !compact,
            style: _buildPresetButtonStyle(theme, compact),
            segments: _buildPresetSegments(compact),
            selected: <EngineMoePreset>{_activePreset},
            onSelectionChanged: (Set<EngineMoePreset> selection) {
              if (selection.isEmpty) {
                return;
              }
              final EngineMoePreset chosen = selection.first;
              if (chosen == EngineMoePreset.classR) {
                _applyMoeUpdate(ConfigEngineMoeDto.classR);
              } else if (chosen == EngineMoePreset.classS) {
                _applyMoeUpdate(ConfigEngineMoeDto.classS);
              } else {
                setState(() {
                  _forceCustomPreset = true;
                });
              }
            },
          ),
        );
      },
    );
  }

  Widget _buildTopPSection(
    ThemeData theme,
    double? topP,
    double effectiveTopP,
  ) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: <Widget>[
            Expanded(
              child: Text(
                EngineSettingsConstants.engineMoeTopPLabel,
                style: theme.textTheme.bodyMedium?.copyWith(
                  fontWeight: FontWeight.w500,
                ),
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Text(
              key: EngineMoeConfigCard.topPExpertsValueKey,
              topP == null
                  ? EngineSettingsConstants.engineMoeTopPOffLabel
                  : topP.toStringAsFixed(2),
              style: theme.textTheme.bodySmall?.copyWith(
                fontWeight: FontWeight.w600,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            Switch(
              key: EngineMoeConfigCard.topPExpertsToggleKey,
              value: topP != null,
              onChanged: (bool enabled) {
                if (enabled) {
                  _applyMoeUpdate(
                    _config.copyWith(
                      topPExperts: ConfigEngineMoeDto.defaultClassSTopPExperts,
                    ),
                    forceCustom: true,
                  );
                } else {
                  _applyMoeUpdate(
                    _config.copyWith(clearTopPExperts: true),
                    forceCustom: true,
                  );
                }
              },
            ),
          ],
        ),
        const SizedBox(height: LayoutConstants.spacingMicro),
        Text(
          EngineSettingsConstants.engineMoeTopPCaption,
          style: theme.textTheme.bodySmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
        if (topP != null)
          Slider(
            key: EngineMoeConfigCard.topPExpertsSliderKey,
            value: effectiveTopP,
            min: EngineMoeConfigCard.minTopP,
            max: EngineMoeConfigCard.maxTopP,
            divisions: EngineMoeConfigCard.topPDivisions,
            label: effectiveTopP.toStringAsFixed(2),
            onChanged: (double value) {
              final double nextTopP = _snapTopP(value);
              if (nextTopP != _config.topPExperts) {
                _applyMoeUpdate(
                  _config.copyWith(topPExperts: nextTopP),
                  forceCustom: true,
                );
              }
            },
          ),
      ],
    );
  }

  Widget _buildColdExpertsRow(int clampedColdExperts) {
    return _ExpertStepperRow(
      label: EngineSettingsConstants.engineMoeMaxColdExpertsLabel,
      caption: EngineSettingsConstants.engineMoeMaxColdExpertsCaption,
      valueLabel: clampedColdExperts >=
              ConfigEngineMoeDto.defaultClassRMaxColdExpertsPerLayer
          ? '$clampedColdExperts${EngineSettingsConstants.engineMoeResidentSuffix}'
          : '$clampedColdExperts${EngineSettingsConstants.engineMoePerLayerSuffix}',
      valueKey: EngineMoeConfigCard.maxColdExpertsValueKey,
      decrementKey: EngineMoeConfigCard.maxColdExpertsDecrementButtonKey,
      incrementKey: EngineMoeConfigCard.maxColdExpertsIncrementButtonKey,
      sliderKey: EngineMoeConfigCard.maxColdExpertsSliderKey,
      value: clampedColdExperts,
      min: EngineMoeConfigCard.minColdExperts,
      max: EngineMoeConfigCard.maxColdExperts,
      step: EngineMoeConfigCard.coldExpertsStep,
      divisions: EngineMoeConfigCard.coldExpertsDivisions,
      onChanged: (int value) {
        final int nextCold = _snapColdExperts(value);
        if (nextCold != _config.maxColdExpertsPerLayer) {
          _applyMoeUpdate(
            _config.copyWith(maxColdExpertsPerLayer: nextCold),
            forceCustom: true,
          );
        }
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final int clampedMinK = _config.minK.clamp(
      EngineMoeConfigCard.minStepperK,
      EngineMoeConfigCard.maxStepperK,
    );
    final int clampedMaxK = _config.maxK.clamp(
      clampedMinK,
      EngineMoeConfigCard.maxStepperK,
    );
    final double? topP = _config.topPExperts;
    final double effectiveTopP =
        (topP ?? ConfigEngineMoeDto.defaultClassSTopPExperts)
            .clamp(EngineMoeConfigCard.minTopP, EngineMoeConfigCard.maxTopP);
    final int clampedColdExperts = _config.maxColdExpertsPerLayer.clamp(
      EngineMoeConfigCard.minColdExperts,
      EngineMoeConfigCard.maxColdExperts,
    );

    final String profileLabel = switch (_activePreset) {
      EngineMoePreset.classR =>
        EngineSettingsConstants.engineMoePresetClassRCompactLabel,
      EngineMoePreset.classS =>
        EngineSettingsConstants.engineMoePresetClassSCompactLabel,
      EngineMoePreset.custom =>
        EngineSettingsConstants.engineMoePresetCustomLabel,
    };
    final String summary = '$profileLabel · $clampedMinK–$clampedMaxK experts'
        '${topP != null ? ' · Top-p ${topP.toStringAsFixed(2)}' : ''}';

    return CollapsibleSettingsCard(
      cardKey: EngineMoeConfigCard.cardKey,
      icon: Icons.hub_outlined,
      title: EngineMoeConfigCard.cardTitle,
      summary: summary,
      collapsible: widget.collapsible,
      initiallyExpanded: widget.initiallyExpanded,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          const SizedBox(height: LayoutConstants.spacingTiny),
          Text(
            EngineSettingsConstants.engineMoeCardSubtitle,
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          if (_errorMessage != null) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildErrorBanner(theme),
          ],
          const SizedBox(height: LayoutConstants.spacingMedium),
          Text(
            EngineSettingsConstants.engineMoeRoutingProfileLabel,
            style: theme.textTheme.bodyMedium?.copyWith(
              fontWeight: FontWeight.w500,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingTiny),
          _buildPresetSelector(theme),
          const Divider(height: LayoutConstants.spacingLarge),
          _ExpertStepperRow(
            label: EngineSettingsConstants.engineMoeMinKLabel,
            caption: EngineSettingsConstants.engineMoeMinKCaption,
            valueLabel:
                '$clampedMinK${EngineSettingsConstants.engineMoeExpertsSuffix}',
            valueKey: EngineMoeConfigCard.minKValueKey,
            decrementKey: EngineMoeConfigCard.minKDecrementButtonKey,
            incrementKey: EngineMoeConfigCard.minKIncrementButtonKey,
            sliderKey: EngineMoeConfigCard.minKSliderKey,
            value: clampedMinK,
            min: EngineMoeConfigCard.minStepperK,
            max: EngineMoeConfigCard.maxStepperK,
            divisions: EngineMoeConfigCard.expertsKDivisions,
            onChanged: _updateMinK,
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          _ExpertStepperRow(
            label: EngineSettingsConstants.engineMoeMaxKLabel,
            caption: EngineSettingsConstants.engineMoeMaxKCaption,
            valueLabel:
                '$clampedMaxK${EngineSettingsConstants.engineMoeExpertsSuffix}',
            valueKey: EngineMoeConfigCard.maxKValueKey,
            decrementKey: EngineMoeConfigCard.maxKDecrementButtonKey,
            incrementKey: EngineMoeConfigCard.maxKIncrementButtonKey,
            sliderKey: EngineMoeConfigCard.maxKSliderKey,
            value: clampedMaxK,
            min: EngineMoeConfigCard.minStepperK,
            max: EngineMoeConfigCard.maxStepperK,
            divisions: EngineMoeConfigCard.expertsKDivisions,
            onChanged: _updateMaxK,
          ),
          const Divider(height: LayoutConstants.spacingLarge),
          _buildTopPSection(theme, topP, effectiveTopP),
          const Divider(height: LayoutConstants.spacingLarge),
          _buildColdExpertsRow(clampedColdExperts),
          if (WgpuShaderBoundsSelector
              .isSupportedOnCurrentPlatform) ...<Widget>[
            const Divider(height: LayoutConstants.spacingLarge),
            WgpuShaderBoundsSelector(
              selected: _shaderBounds,
              onSelected: (WgpuShaderBoundsOption next) =>
                  unawaited(_applyShaderBoundsUpdate(next)),
            ),
          ],
        ],
      ),
    );
  }
}

class _ExpertStepperRow extends StatelessWidget {
  const _ExpertStepperRow({
    required this.label,
    required this.caption,
    required this.valueLabel,
    required this.valueKey,
    required this.decrementKey,
    required this.incrementKey,
    required this.sliderKey,
    required this.value,
    required this.min,
    required this.max,
    required this.divisions,
    required this.onChanged,
    this.step = 1,
  });

  final String label;
  final String caption;
  final String valueLabel;
  final Key valueKey;
  final Key decrementKey;
  final Key incrementKey;
  final Key sliderKey;
  final int value;
  final int min;
  final int max;
  final int divisions;
  final int step;
  final ValueChanged<int> onChanged;

  @override
  Widget build(BuildContext context) {
    return FlmSettingSlider(
      label: label,
      caption: caption,
      valueLabel: valueLabel,
      valueKey: valueKey,
      sliderKey: sliderKey,
      value: value.clamp(min, max).toDouble(),
      min: min.toDouble(),
      max: max.toDouble(),
      divisions: divisions,
      decrementKey: decrementKey,
      incrementKey: incrementKey,
      decrementTooltip:
          '${EngineSettingsConstants.engineMoeDecreaseTooltipPrefix}$label',
      incrementTooltip:
          '${EngineSettingsConstants.engineMoeIncreaseTooltipPrefix}$label',
      onDecrement: value > min ? () => onChanged(value - step) : null,
      onIncrement: value < max ? () => onChanged(value + step) : null,
      useAccentReadout: false,
      onChanged: (double raw) => onChanged(raw.round()),
    );
  }
}
