import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/utils/safe_async_helpers.dart';
import '../../../../core/widgets/flm_setting_slider.dart';
import '../../../../rust/api/config.dart' as frb_config;
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../data/settings_config_gateway.dart';
import 'settings_card_header.dart';

/// Settings › Models & Hardware card exposing `[sampling]` global generation defaults:
/// temperature (`0.0..2.0`), nucleus Top-$p$ (`0.1..1.0`), Top-$k$ (`1..100`),
/// and maximum output tokens per turn (`L150.F.3`).
class GenerationSamplingCard extends ConsumerStatefulWidget {
  const GenerationSamplingCard({
    super.key,
    this.gateway,
    this.initialConfig,
    this.onChanged,
  });

  final SettingsConfigGateway? gateway;
  final ConfigSamplingSectionDto? initialConfig;
  final ValueChanged<ConfigSamplingSectionDto>? onChanged;

  static const Key cardKey = Key(EngineSettingsConstants.samplingCardKey);
  static const Key presetCodingKey =
      Key(EngineSettingsConstants.samplingPresetCodingKey);
  static const Key presetBalancedKey =
      Key(EngineSettingsConstants.samplingPresetBalancedKey);
  static const Key presetCreativeKey =
      Key(EngineSettingsConstants.samplingPresetCreativeKey);

  static const Key temperatureSliderKey =
      Key(EngineSettingsConstants.samplingTemperatureSliderKey);
  static const Key temperatureValueKey =
      Key(EngineSettingsConstants.samplingTemperatureValueKey);

  static const Key topPSliderKey =
      Key(EngineSettingsConstants.samplingTopPSliderKey);
  static const Key topPValueKey =
      Key(EngineSettingsConstants.samplingTopPValueKey);

  static const Key topKSliderKey =
      Key(EngineSettingsConstants.samplingTopKSliderKey);
  static const Key topKValueKey =
      Key(EngineSettingsConstants.samplingTopKValueKey);

  static const Key maxTokensSelectorKey =
      Key(EngineSettingsConstants.samplingMaxTokensSelectorKey);
  static const Key resetDefaultsButtonKey =
      Key(EngineSettingsConstants.samplingResetDefaultsButtonKey);
  static const Key errorBannerKey =
      Key(EngineSettingsConstants.samplingErrorBannerKey);

  static const String cardTitle = EngineSettingsConstants.samplingCardTitle;
  static const String cardSubtitle =
      EngineSettingsConstants.samplingCardSubtitle;
  static const String presetSectionLabel =
      EngineSettingsConstants.samplingPresetSectionLabel;
  static const String codingPresetLabel =
      EngineSettingsConstants.samplingCodingPresetLabel;
  static const String balancedPresetLabel =
      EngineSettingsConstants.samplingBalancedPresetLabel;
  static const String creativePresetLabel =
      EngineSettingsConstants.samplingCreativePresetLabel;

  static const String temperatureLabel =
      EngineSettingsConstants.samplingTemperatureLabel;
  static const String temperatureCaption =
      EngineSettingsConstants.samplingTemperatureCaption;

  static const String topPLabel = EngineSettingsConstants.samplingTopPLabel;
  static const String topPCaption = EngineSettingsConstants.samplingTopPCaption;

  static const String topKLabel = EngineSettingsConstants.samplingTopKLabel;
  static const String topKCaption = EngineSettingsConstants.samplingTopKCaption;

  static const String maxTokensLabel =
      EngineSettingsConstants.samplingMaxTokensLabel;
  static const String maxTokensCaption =
      EngineSettingsConstants.samplingMaxTokensCaption;

  static const String resetDefaultsLabel =
      EngineSettingsConstants.samplingResetDefaultsLabel;
  static const String resetCompactLabel =
      EngineSettingsConstants.samplingResetCompactLabel;

  static const double minTemperature = ConfigSamplingSectionDto.minTemperature;
  static const double maxTemperature = ConfigSamplingSectionDto.maxTemperature;
  static const int temperatureDivisions =
      ConfigSamplingSectionDto.temperatureDivisions;

  static const double minTopP = ConfigSamplingSectionDto.minSliderTopP;
  static const double maxTopP = ConfigSamplingSectionDto.maxTopP;
  static const int topPDivisions = ConfigSamplingSectionDto.topPDivisions;

  static const int minTopK = ConfigSamplingSectionDto.minTopK;
  static const int maxTopK = ConfigSamplingSectionDto.maxSliderTopK;
  static const int topKDivisions = ConfigSamplingSectionDto.topKDivisions;

  static const double _compactWidthBreakpoint =
      LayoutConstants.samplingCompactWidthBreakpoint;
  static const double _snapGridMultiplier =
      LayoutConstants.samplingSnapGridMultiplier;
  static const double _resetIconSize = LayoutConstants.samplingResetIconSize;

  @override
  ConsumerState<GenerationSamplingCard> createState() =>
      _GenerationSamplingCardState();
}

class _GenerationSamplingCardState
    extends ConsumerState<GenerationSamplingCard> {
  late ConfigSamplingSectionDto _config;
  String? _errorMessage;
  StreamSubscription<frb_config.ConfigOverviewDto>? _updatesSub;

  SettingsConfigGateway get _effectiveGateway =>
      widget.gateway ?? ref.read(settingsConfigGatewayProvider);

  @override
  void initState() {
    super.initState();
    _config = widget.initialConfig ?? const ConfigSamplingSectionDto();
    _hydrateFromGateway();
  }

  @override
  void didUpdateWidget(covariant GenerationSamplingCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.gateway != oldWidget.gateway) {
      unawaited(
        cancelSubscriptionSafely(_updatesSub, tag: 'GenerationSamplingCard'),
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
      cancelSubscriptionSafely(_updatesSub, tag: 'GenerationSamplingCard'),
    );
    super.dispose();
  }

  void _hydrateFromGateway() {
    final SettingsConfigGateway gateway = _effectiveGateway;
    runFutureSafely<frb_config.ConfigOverviewDto>(
      gateway.snapshot,
      tag: 'GenerationSamplingCard',
      onValue: (frb_config.ConfigOverviewDto dto) {
        if (!mounted) {
          return;
        }
        setState(() {
          _config = dto.samplingDefaults;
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
            _config = dto.samplingDefaults;
          });
        },
        onError: (Object err, StackTrace st) {
          debugPrint('[GenerationSamplingCard] stream update error: $err\n$st');
        },
      );
    } on Object catch (err) {
      debugPrint(
        '[GenerationSamplingCard] updates subscription skipped: $err',
      );
    }
  }

  Future<void> _applySamplingUpdate(ConfigSamplingSectionDto next) async {
    setState(() {
      _errorMessage = null;
      _config = next;
    });
    widget.onChanged?.call(next);
    try {
      final frb_config.ConfigOverviewDto saved =
          await _effectiveGateway.applyPatch(
        SettingsSamplingDefaultsPatch.fromDto(next),
      );
      if (!mounted) {
        return;
      }
      setState(() {
        _config = saved.samplingDefaults;
      });
    } on Object catch (err, st) {
      debugPrint('[GenerationSamplingCard] applyPatch failed: $err\n$st');
      if (!mounted) {
        return;
      }
      setState(() {
        _errorMessage = err.toString();
      });
    }
  }

  void _applyPreset(SamplingPreset preset) {
    switch (preset) {
      case SamplingPreset.coding:
        _applySamplingUpdate(
          _config.copyWith(
            temperature: ConfigSamplingSectionDto.presetCodingTemperature,
          ),
        );
      case SamplingPreset.balanced:
        _applySamplingUpdate(
          _config.copyWith(
            temperature: ConfigSamplingSectionDto.presetBalancedTemperature,
            topP: ConfigSamplingSectionDto.defaultTopP,
            topK: ConfigSamplingSectionDto.defaultTopK,
          ),
        );
      case SamplingPreset.creative:
        _applySamplingUpdate(
          _config.copyWith(
            temperature: ConfigSamplingSectionDto.presetCreativeTemperature,
          ),
        );
      case SamplingPreset.custom:
        break;
    }
  }

  static double _snapTemperature(double rawValue) {
    final double stepped =
        ((rawValue * GenerationSamplingCard._snapGridMultiplier).round() /
                GenerationSamplingCard._snapGridMultiplier)
            .clamp(
      GenerationSamplingCard.minTemperature,
      GenerationSamplingCard.maxTemperature,
    );
    return double.parse(stepped.toStringAsFixed(2));
  }

  static double _snapTopP(double rawValue) {
    final double stepped =
        ((rawValue * GenerationSamplingCard._snapGridMultiplier).round() /
                GenerationSamplingCard._snapGridMultiplier)
            .clamp(
      GenerationSamplingCard.minTopP,
      GenerationSamplingCard.maxTopP,
    );
    return double.parse(stepped.toStringAsFixed(2));
  }

  Widget _buildHeaderRow() {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool compact = constraints.maxWidth <
            GenerationSamplingCard._compactWidthBreakpoint;
        return Row(
          children: <Widget>[
            const Expanded(
              child: SettingsCardHeader(
                icon: Icons.auto_awesome_outlined,
                svgGlyph: OnboardingSvgGlyph.slidersTune,
                title: GenerationSamplingCard.cardTitle,
              ),
            ),
            TextButton.icon(
              key: GenerationSamplingCard.resetDefaultsButtonKey,
              style: TextButton.styleFrom(
                foregroundColor: Theme.of(context).colorScheme.onSurface,
                disabledForegroundColor: Theme.of(context)
                    .colorScheme
                    .onSurfaceVariant
                    .withValues(alpha: 0.65),
              ),
              icon: const Icon(
                Icons.restart_alt_rounded,
                size: GenerationSamplingCard._resetIconSize,
              ),
              label: Text(
                compact
                    ? GenerationSamplingCard.resetCompactLabel
                    : GenerationSamplingCard.resetDefaultsLabel,
              ),
              onPressed: _config.isDefault
                  ? null
                  : () => _applySamplingUpdate(
                        const ConfigSamplingSectionDto(),
                      ),
            ),
          ],
        );
      },
    );
  }

  Widget _buildErrorBanner(ThemeData theme) {
    return Container(
      key: GenerationSamplingCard.errorBannerKey,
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

  ChoiceChip _buildPresetChip(
    ThemeData theme, {
    required Key key,
    required String label,
    required SamplingPreset preset,
    required SamplingPreset activePreset,
  }) {
    final bool selected = activePreset == preset;
    return ChoiceChip(
      key: key,
      label: Text(label),
      selected: selected,
      side: BorderSide.none,
      selectedColor: theme.colorScheme.primaryContainer.withValues(
        alpha: LayoutConstants.selectedChipFillAlpha,
      ),
      onSelected: (_) => _applyPreset(preset),
    );
  }

  Widget _buildPresetWrap(ThemeData theme, SamplingPreset activePreset) {
    return Wrap(
      spacing: LayoutConstants.spacingSmall,
      runSpacing: LayoutConstants.spacingSmall,
      children: <Widget>[
        _buildPresetChip(
          theme,
          key: GenerationSamplingCard.presetCodingKey,
          label: GenerationSamplingCard.codingPresetLabel,
          preset: SamplingPreset.coding,
          activePreset: activePreset,
        ),
        _buildPresetChip(
          theme,
          key: GenerationSamplingCard.presetBalancedKey,
          label: GenerationSamplingCard.balancedPresetLabel,
          preset: SamplingPreset.balanced,
          activePreset: activePreset,
        ),
        _buildPresetChip(
          theme,
          key: GenerationSamplingCard.presetCreativeKey,
          label: GenerationSamplingCard.creativePresetLabel,
          preset: SamplingPreset.creative,
          activePreset: activePreset,
        ),
      ],
    );
  }

  Widget _buildSlidersSection(
    double clampedTemperature,
    double clampedTopP,
    int clampedTopK,
  ) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        _SamplingSliderRow(
          label: GenerationSamplingCard.temperatureLabel,
          valueLabel: clampedTemperature.toStringAsFixed(2),
          valueKey: GenerationSamplingCard.temperatureValueKey,
          caption: GenerationSamplingCard.temperatureCaption,
          sliderKey: GenerationSamplingCard.temperatureSliderKey,
          value: clampedTemperature,
          min: GenerationSamplingCard.minTemperature,
          max: GenerationSamplingCard.maxTemperature,
          divisions: GenerationSamplingCard.temperatureDivisions,
          onChanged: (double value) {
            final double nextTemp = _snapTemperature(value);
            if (nextTemp != _config.temperature) {
              _applySamplingUpdate(
                _config.copyWith(temperature: nextTemp),
              );
            }
          },
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        _SamplingSliderRow(
          label: GenerationSamplingCard.topPLabel,
          valueLabel: clampedTopP.toStringAsFixed(2),
          valueKey: GenerationSamplingCard.topPValueKey,
          caption: GenerationSamplingCard.topPCaption,
          sliderKey: GenerationSamplingCard.topPSliderKey,
          value: clampedTopP,
          min: GenerationSamplingCard.minTopP,
          max: GenerationSamplingCard.maxTopP,
          divisions: GenerationSamplingCard.topPDivisions,
          onChanged: (double value) {
            final double nextTopP = _snapTopP(value);
            if (nextTopP != _config.topP) {
              _applySamplingUpdate(_config.copyWith(topP: nextTopP));
            }
          },
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        _SamplingSliderRow(
          label: GenerationSamplingCard.topKLabel,
          valueLabel: '$clampedTopK',
          valueKey: GenerationSamplingCard.topKValueKey,
          caption: GenerationSamplingCard.topKCaption,
          sliderKey: GenerationSamplingCard.topKSliderKey,
          value: clampedTopK.toDouble(),
          min: GenerationSamplingCard.minTopK.toDouble(),
          max: GenerationSamplingCard.maxTopK.toDouble(),
          divisions: GenerationSamplingCard.topKDivisions,
          onChanged: (double value) {
            final int nextTopK = value.round().clamp(
                  GenerationSamplingCard.minTopK,
                  GenerationSamplingCard.maxTopK,
                );
            if (nextTopK != _config.topK) {
              _applySamplingUpdate(_config.copyWith(topK: nextTopK));
            }
          },
        ),
      ],
    );
  }

  Widget _buildMaxTokensSelector(ThemeData theme, int selectedMaxTokens) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool compact = constraints.maxWidth <
            GenerationSamplingCard._compactWidthBreakpoint;
        return SizedBox(
          width: double.infinity,
          child: SegmentedButton<int>(
            key: GenerationSamplingCard.maxTokensSelectorKey,
            showSelectedIcon: !compact,
            style: ButtonStyle(
              visualDensity:
                  compact ? VisualDensity.compact : VisualDensity.standard,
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
            ),
            segments: <ButtonSegment<int>>[
              for (final int tokens
                  in ConfigSamplingSectionDto.maxTokensPresets)
                ButtonSegment<int>(
                  value: tokens,
                  label: Text(
                    '$tokens',
                    maxLines: 1,
                    softWrap: false,
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
            ],
            selected: <int>{selectedMaxTokens},
            onSelectionChanged: (Set<int> selection) {
              if (selection.isEmpty) {
                return;
              }
              final int chosen = selection.first;
              if (chosen != _config.maxTokens) {
                _applySamplingUpdate(
                  _config.copyWith(maxTokens: chosen),
                );
              }
            },
          ),
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final double clampedTemperature = _config.temperature.clamp(
      GenerationSamplingCard.minTemperature,
      GenerationSamplingCard.maxTemperature,
    );
    final double clampedTopP = _config.topP.clamp(
      GenerationSamplingCard.minTopP,
      GenerationSamplingCard.maxTopP,
    );
    final int clampedTopK = _config.topK.clamp(
      GenerationSamplingCard.minTopK,
      GenerationSamplingCard.maxTopK,
    );
    final int resolvedMaxTokens =
        _config.maxTokens ?? ConfigSamplingSectionDto.defaultOutputCap;
    final int selectedMaxTokens =
        ConfigSamplingSectionDto.maxTokensPresets.contains(resolvedMaxTokens)
            ? resolvedMaxTokens
            : ConfigSamplingSectionDto.defaultOutputCap;
    final SamplingPreset activePreset = _config.preset;

    return Card(
      key: GenerationSamplingCard.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _buildHeaderRow(),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              GenerationSamplingCard.cardSubtitle,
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
              GenerationSamplingCard.presetSectionLabel,
              style: theme.textTheme.bodyMedium?.copyWith(
                fontWeight: FontWeight.w500,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildPresetWrap(theme, activePreset),
            const Divider(height: LayoutConstants.spacingLarge),
            _buildSlidersSection(clampedTemperature, clampedTopP, clampedTopK),
            const Divider(height: LayoutConstants.spacingLarge),
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: <Widget>[
                Expanded(
                  child: Text(
                    GenerationSamplingCard.maxTokensLabel,
                    style: theme.textTheme.bodyMedium?.copyWith(
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                ),
                if (!ConfigSamplingSectionDto.maxTokensPresets
                    .contains(resolvedMaxTokens))
                  Text(
                    '$resolvedMaxTokens tok',
                    style: theme.textTheme.labelMedium?.copyWith(
                      color: theme.colorScheme.primary,
                      fontWeight: FontWeight.w600,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              GenerationSamplingCard.maxTokensCaption,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildMaxTokensSelector(theme, selectedMaxTokens),
          ],
        ),
      ),
    );
  }
}

class _SamplingSliderRow extends StatelessWidget {
  const _SamplingSliderRow({
    required this.label,
    required this.valueLabel,
    required this.valueKey,
    required this.caption,
    required this.sliderKey,
    required this.value,
    required this.min,
    required this.max,
    required this.divisions,
    required this.onChanged,
  });

  final String label;
  final String valueLabel;
  final Key valueKey;
  final String caption;
  final Key sliderKey;
  final double value;
  final double min;
  final double max;
  final int divisions;
  final ValueChanged<double> onChanged;

  @override
  Widget build(BuildContext context) {
    return FlmSettingSlider(
      label: label,
      valueLabel: valueLabel,
      valueKey: valueKey,
      caption: caption,
      sliderKey: sliderKey,
      value: value,
      min: min,
      max: max,
      divisions: divisions,
      onChanged: onChanged,
    );
  }
}
