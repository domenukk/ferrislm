import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/utils/safe_async_helpers.dart';
import '../../../../core/widgets/flm_setting_slider.dart';
import '../../../../rust/api/config.dart' as frb_config;
import '../../data/settings_config_gateway.dart';
import 'collapsible_settings_card.dart';

/// Settings › Models & Hardware card exposing `[scheduling]` deficit round-robin
/// token quotas, priority class weights, and concurrent run admission limits (`L150.B.1`).
class SchedulingConfigCard extends ConsumerStatefulWidget {
  const SchedulingConfigCard({
    super.key,
    this.gateway,
    this.initialConfig,
    this.onChanged,
    this.collapsible = false,
    this.initiallyExpanded = true,
  });

  final SettingsConfigGateway? gateway;
  final ConfigSchedulingSectionDto? initialConfig;
  final ValueChanged<ConfigSchedulingSectionDto>? onChanged;
  final bool collapsible;
  final bool initiallyExpanded;

  static const Key cardKey = Key(ToolActionConstants.schedulingConfigCardKey);
  static const Key quantumTokensSliderKey = Key(
    ToolActionConstants.schedulingQuantumTokensSliderKey,
  );
  static const Key interactiveWeightSliderKey = Key(
    ToolActionConstants.schedulingInteractiveWeightSliderKey,
  );
  static const Key backgroundWeightSliderKey = Key(
    ToolActionConstants.schedulingBackgroundWeightSliderKey,
  );
  static const Key bulkWeightSliderKey = Key(
    ToolActionConstants.schedulingBulkWeightSliderKey,
  );
  static const Key maxConcurrentRunsSelectorKey = Key(
    ToolActionConstants.schedulingMaxConcurrentRunsSelectorKey,
  );
  static Key concurrencySegmentKey(int? value) => Key(
        '${SchedulingConfigCardConstants.concurrencySegmentKeyPrefix}${value?.toString() ?? SchedulingConfigCardConstants.autoSegmentValueSuffix}',
      );
  static const Key errorBannerKey = Key(
    SchedulingConfigCardConstants.errorBannerKeyValue,
  );

  static const int minQuantumSlice = ConfigSchedulingSectionDto.minQuantumSlice;
  static const int maxQuantumSlice = ConfigSchedulingSectionDto.maxQuantumSlice;
  static const int quantumSliceStep =
      ConfigSchedulingSectionDto.quantumSliceStep;
  static const int quantumTokensDivisions =
      (maxQuantumSlice - minQuantumSlice) ~/ quantumSliceStep;

  static const int minPriorityWeight =
      ConfigSchedulingSectionDto.minPriorityWeight;
  static const int maxPriorityWeight =
      ConfigSchedulingSectionDto.maxPriorityWeight;
  static const int priorityWeightDivisions =
      maxPriorityWeight - minPriorityWeight;

  static const double _compactWidthBreakpoint =
      LayoutConstants.schedulingBreakpoint;
  static const double _compactLabelWidthBreakpoint =
      SchedulingConfigCardConstants.compactLabelWidthBreakpoint;

  @override
  ConsumerState<SchedulingConfigCard> createState() =>
      _SchedulingConfigCardState();
}

class _SchedulingConfigCardState extends ConsumerState<SchedulingConfigCard> {
  late ConfigSchedulingSectionDto _config;
  StreamSubscription<frb_config.ConfigOverviewDto>? _updatesSub;
  String? _errorText;

  SettingsConfigGateway get _effectiveGateway =>
      widget.gateway ?? ref.read(settingsConfigGatewayProvider);

  @override
  void initState() {
    super.initState();
    _config = widget.initialConfig ?? const ConfigSchedulingSectionDto();
    _hydrateFromGateway();
  }

  @override
  void didUpdateWidget(covariant SchedulingConfigCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.gateway != oldWidget.gateway) {
      unawaited(
        cancelSubscriptionSafely(_updatesSub, tag: 'SchedulingConfigCard'),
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
      cancelSubscriptionSafely(_updatesSub, tag: 'SchedulingConfigCard'),
    );
    super.dispose();
  }

  void _hydrateFromGateway() {
    final SettingsConfigGateway gateway = _effectiveGateway;
    runFutureSafely<frb_config.ConfigOverviewDto>(
      gateway.snapshot,
      tag: 'SchedulingConfigCard',
      onValue: (frb_config.ConfigOverviewDto dto) {
        if (!mounted) {
          return;
        }
        setState(() {
          _config = ConfigSchedulingSectionDto.fromTomlText(dto.tomlText);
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
            _config = ConfigSchedulingSectionDto.fromTomlText(dto.tomlText);
          });
        },
        onError: (Object err, StackTrace st) {
          debugPrint('[SchedulingConfigCard] stream update error: $err');
        },
      );
    } on Object catch (err) {
      debugPrint(
        '[SchedulingConfigCard] updates subscription skipped: $err',
      );
    }
  }

  Future<void> _applySchedulingUpdate(ConfigSchedulingSectionDto next) async {
    setState(() {
      _config = next;
      _errorText = null;
    });
    widget.onChanged?.call(next);
    try {
      final frb_config.ConfigOverviewDto saved =
          await _effectiveGateway.applyPatch(
        SettingsSchedulingPatch.fromDto(next),
      );
      if (!mounted) {
        return;
      }
      setState(() {
        _config = ConfigSchedulingSectionDto.fromTomlText(saved.tomlText);
      });
    } on Object catch (err, st) {
      debugPrint('[SchedulingConfigCard] applyPatch failed: $err\n$st');
      if (mounted) {
        setState(() {
          _errorText = err.toString();
        });
      }
    }
  }

  static int _snapQuantumTokens(double rawValue) {
    final int stepped =
        ((rawValue / SchedulingConfigCard.quantumSliceStep).round() *
                SchedulingConfigCard.quantumSliceStep)
            .clamp(
      SchedulingConfigCard.minQuantumSlice,
      SchedulingConfigCard.maxQuantumSlice,
    );
    return stepped;
  }

  Widget _buildQuantumSlider(int clampedQuantum) {
    return _SliderMetricRow(
      label: SchedulingConfigCardConstants.quantumLabel,
      valueLabel: '$clampedQuantum tokens',
      caption: SchedulingConfigCardConstants.quantumCaption,
      sliderKey: SchedulingConfigCard.quantumTokensSliderKey,
      value: clampedQuantum.toDouble(),
      min: SchedulingConfigCard.minQuantumSlice.toDouble(),
      max: SchedulingConfigCard.maxQuantumSlice.toDouble(),
      divisions: SchedulingConfigCard.quantumTokensDivisions,
      onChanged: (double value) {
        final int nextQuantum = _snapQuantumTokens(value);
        if (nextQuantum != _config.quantumTokens) {
          _applySchedulingUpdate(
            _config.copyWith(quantumTokens: nextQuantum),
          );
        }
      },
    );
  }

  List<Widget> _buildWeightSliders(
    int clampedQuantum,
    int clampedInteractive,
    int clampedBackground,
    int clampedBulk,
  ) {
    return <Widget>[
      _SliderMetricRow(
        label: SchedulingConfigCardConstants.interactiveLabel,
        valueLabel: '${clampedInteractive}x',
        caption: SchedulingConfigCardConstants.interactiveCaption(
          clampedInteractive * clampedQuantum,
        ),
        sliderKey: SchedulingConfigCard.interactiveWeightSliderKey,
        value: clampedInteractive.toDouble(),
        min: SchedulingConfigCard.minPriorityWeight.toDouble(),
        max: SchedulingConfigCard.maxPriorityWeight.toDouble(),
        divisions: SchedulingConfigCard.priorityWeightDivisions,
        onChanged: (double value) {
          final int nextWeight = value.round().clamp(
                SchedulingConfigCard.minPriorityWeight,
                SchedulingConfigCard.maxPriorityWeight,
              );
          if (nextWeight != _config.interactiveWeight) {
            _applySchedulingUpdate(
              _config.copyWith(interactiveWeight: nextWeight),
            );
          }
        },
      ),
      const SizedBox(height: LayoutConstants.spacingSmall),
      _SliderMetricRow(
        label: SchedulingConfigCardConstants.backgroundLabel,
        valueLabel: '${clampedBackground}x',
        caption: SchedulingConfigCardConstants.backgroundCaption(
          clampedBackground * clampedQuantum,
        ),
        sliderKey: SchedulingConfigCard.backgroundWeightSliderKey,
        value: clampedBackground.toDouble(),
        min: SchedulingConfigCard.minPriorityWeight.toDouble(),
        max: SchedulingConfigCard.maxPriorityWeight.toDouble(),
        divisions: SchedulingConfigCard.priorityWeightDivisions,
        onChanged: (double value) {
          final int nextWeight = value.round().clamp(
                SchedulingConfigCard.minPriorityWeight,
                SchedulingConfigCard.maxPriorityWeight,
              );
          if (nextWeight != _config.backgroundWeight) {
            _applySchedulingUpdate(
              _config.copyWith(backgroundWeight: nextWeight),
            );
          }
        },
      ),
      const SizedBox(height: LayoutConstants.spacingSmall),
      _SliderMetricRow(
        label: SchedulingConfigCardConstants.bulkLabel,
        valueLabel: '${clampedBulk}x',
        caption: SchedulingConfigCardConstants.bulkCaption(
          clampedBulk * clampedQuantum,
        ),
        sliderKey: SchedulingConfigCard.bulkWeightSliderKey,
        value: clampedBulk.toDouble(),
        min: SchedulingConfigCard.minPriorityWeight.toDouble(),
        max: SchedulingConfigCard.maxPriorityWeight.toDouble(),
        divisions: SchedulingConfigCard.priorityWeightDivisions,
        onChanged: (double value) {
          final int nextWeight = value.round().clamp(
                SchedulingConfigCard.minPriorityWeight,
                SchedulingConfigCard.maxPriorityWeight,
              );
          if (nextWeight != _config.bulkWeight) {
            _applySchedulingUpdate(
              _config.copyWith(bulkWeight: nextWeight),
            );
          }
        },
      ),
    ];
  }

  List<ButtonSegment<int?>> _buildConcurrencySegments(bool compact) {
    return <ButtonSegment<int?>>[
      ButtonSegment<int?>(
        value: null,
        label: KeyedSubtree(
          key: SchedulingConfigCard.concurrencySegmentKey(null),
          child: Text(
            compact
                ? SchedulingConfigCardConstants.autoCompactSegmentLabel
                : SchedulingConfigCardConstants.autoSegmentLabel,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
          ),
        ),
      ),
      for (final int runs in <int>[1, 2, 4, 8])
        ButtonSegment<int?>(
          value: runs,
          label: KeyedSubtree(
            key: SchedulingConfigCard.concurrencySegmentKey(runs),
            child: Text('$runs'),
          ),
        ),
    ];
  }

  Widget _buildConcurrencySelector(int? selectedConcurrency) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool compact =
            constraints.maxWidth < SchedulingConfigCard._compactWidthBreakpoint;
        final bool compactLabel = constraints.maxWidth <
            SchedulingConfigCard._compactLabelWidthBreakpoint;
        return SizedBox(
          width: double.infinity,
          child: SegmentedButton<int?>(
            key: SchedulingConfigCard.maxConcurrentRunsSelectorKey,
            showSelectedIcon: !compact,
            style: ButtonStyle(
              visualDensity:
                  compact ? VisualDensity.compact : VisualDensity.standard,
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              padding: WidgetStateProperty.all(
                EdgeInsets.symmetric(
                  horizontal: compact
                      ? LayoutConstants.spacingTiny
                      : LayoutConstants.spacingMedium,
                ),
              ),
            ),
            segments: _buildConcurrencySegments(compactLabel),
            selected: <int?>{selectedConcurrency},
            onSelectionChanged: (Set<int?> selection) {
              final int? chosen = selection.isNotEmpty ? selection.first : null;
              if (chosen != _config.maxConcurrentRuns) {
                _applySchedulingUpdate(
                  _config.copyWith(
                    maxConcurrentRuns: chosen,
                    clearMaxConcurrentRuns: chosen == null,
                  ),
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
    final int clampedQuantum = _config.quantumTokens.clamp(
      SchedulingConfigCard.minQuantumSlice,
      SchedulingConfigCard.maxQuantumSlice,
    );
    final int clampedInteractive = _config.interactiveWeight.clamp(
      SchedulingConfigCard.minPriorityWeight,
      SchedulingConfigCard.maxPriorityWeight,
    );
    final int clampedBackground = _config.backgroundWeight.clamp(
      SchedulingConfigCard.minPriorityWeight,
      SchedulingConfigCard.maxPriorityWeight,
    );
    final int clampedBulk = _config.bulkWeight.clamp(
      SchedulingConfigCard.minPriorityWeight,
      SchedulingConfigCard.maxPriorityWeight,
    );
    final int? selectedConcurrency = ConfigSchedulingSectionDto
            .concurrencyRunOptions
            .contains(_config.maxConcurrentRuns)
        ? _config.maxConcurrentRuns
        : null;

    final String summary =
        '$clampedQuantum tok/slice · ${clampedInteractive}x/${clampedBackground}x/${clampedBulk}x · '
        '${selectedConcurrency == null ? 'Auto' : '$selectedConcurrency max'}';

    return CollapsibleSettingsCard(
      cardKey: SchedulingConfigCard.cardKey,
      icon: Icons.tune_outlined,
      title: SchedulingConfigCardConstants.cardTitle,
      summary: summary,
      collapsible: widget.collapsible,
      initiallyExpanded: widget.initiallyExpanded,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          const SizedBox(height: LayoutConstants.spacingTiny),
          Text(
            SchedulingConfigCardConstants.cardSubtitle,
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingMedium),
          _buildQuantumSlider(clampedQuantum),
          const Divider(height: LayoutConstants.spacingLarge),
          ..._buildWeightSliders(
            clampedQuantum,
            clampedInteractive,
            clampedBackground,
            clampedBulk,
          ),
          const Divider(height: LayoutConstants.spacingLarge),
          Text(
            SchedulingConfigCardConstants.maxConcurrentRunsTitle,
            style: theme.textTheme.bodyMedium?.copyWith(
              fontWeight: FontWeight.w500,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingTiny),
          Text(
            SchedulingConfigCardConstants.maxConcurrentRunsSubtitle,
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          _buildConcurrencySelector(selectedConcurrency),
          if (_errorText != null) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingSmall),
            Text(
              _errorText!,
              key: SchedulingConfigCard.errorBannerKey,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.error,
              ),
            ),
          ],
        ],
      ),
    );
  }
}

class _SliderMetricRow extends StatelessWidget {
  const _SliderMetricRow({
    required this.label,
    required this.valueLabel,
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
      caption: caption,
      sliderKey: sliderKey,
      value: value,
      min: min,
      max: max,
      divisions: divisions,
      useAccentReadout: false,
      onChanged: onChanged,
    );
  }
}

/// Centralized layout strings and constants for [SchedulingConfigCard].
abstract final class SchedulingConfigCardConstants {
  static const String cardTitle = 'Concurrency & Task Priority';
  static const String cardSubtitle =
      'Balance generation speed across active chats, background agents, and maintenance tasks.';
  static const String quantumLabel = 'Tokens per Turn Slice';
  static const String quantumCaption =
      'Tokens generated per step before rotating between active runs (16–256 tokens).';
  static const String interactiveLabel = 'Interactive Priority';
  static String interactiveCaption(int tokens) =>
      'Priority multiplier for active foreground chats ($tokens tokens/step).';
  static const String backgroundLabel = 'Background Priority';
  static String backgroundCaption(int tokens) =>
      'Priority multiplier for subagents and background tasks ($tokens tokens/step).';
  static const String bulkLabel = 'Maintenance Priority';
  static String bulkCaption(int tokens) =>
      'Priority multiplier for indexing, titles, and cleanup ($tokens tokens/step).';
  static const String maxConcurrentRunsTitle = 'Max Concurrent Runs';
  static const String maxConcurrentRunsSubtitle =
      'Maximum inference runs allowed to execute at the same time.';
  static const String autoSegmentLabel = 'Auto (unlimited)';
  static const String autoCompactSegmentLabel = 'Auto';
  static const double compactLabelWidthBreakpoint = 960.0;
  static const String concurrencySegmentKeyPrefix =
      'scheduling_concurrency_segment_';
  static const String autoSegmentValueSuffix = 'auto';
  static const String errorBannerKeyValue = 'scheduling_config_error_banner';
}
