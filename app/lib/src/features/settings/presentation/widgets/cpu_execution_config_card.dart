import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/utils/safe_async_helpers.dart';
import '../../../../rust/api/config.dart' as frb_config;
import '../../data/settings_config_gateway.dart';
import 'collapsible_settings_card.dart';

/// Settings › Models & Hardware card exposing `[cpu]` thread pool sizing,
/// prompt batch prefill concurrency, thread scheduling priority, and load-time
/// 4-row interleaved weight repacking (`L151.B.1`).
class CpuExecutionConfigCard extends ConsumerStatefulWidget {
  const CpuExecutionConfigCard({
    super.key,
    this.gateway,
    this.initialConfig,
    this.onChanged,
    this.collapsible = false,
    this.initiallyExpanded = true,
  });

  final SettingsConfigGateway? gateway;
  final ConfigCpuSectionDto? initialConfig;
  final ValueChanged<ConfigCpuSectionDto>? onChanged;
  final bool collapsible;
  final bool initiallyExpanded;

  static const Key cardKey = Key(EngineSettingsConstants.cpuExecutionCardKey);
  static const Key decodeThreadsDropdownKey =
      Key(EngineSettingsConstants.cpuExecutionDecodeThreadsDropdownKey);
  static const Key batchThreadsDropdownKey =
      Key(EngineSettingsConstants.cpuExecutionBatchThreadsDropdownKey);
  static const Key prioritySegmentedButtonKey =
      Key(EngineSettingsConstants.cpuExecutionPrioritySegmentedButtonKey);
  static const Key repackSwitchKey =
      Key(EngineSettingsConstants.cpuExecutionRepackSwitchKey);
  static const Key decodeThreadsValueKey =
      Key(EngineSettingsConstants.cpuExecutionDecodeThreadsValueKey);
  static const Key batchThreadsValueKey =
      Key(EngineSettingsConstants.cpuExecutionBatchThreadsValueKey);
  static const Key errorBannerKey =
      Key(EngineSettingsConstants.cpuExecutionErrorBannerKey);

  static const String cardTitle = EngineSettingsConstants.cpuExecutionCardTitle;
  static const String cardSubtitle =
      EngineSettingsConstants.cpuExecutionCardSubtitle;

  static const int minThreads = ConfigCpuSectionDto.minThreads;
  static const int maxThreads = ConfigCpuSectionDto.maxThreads;

  @override
  ConsumerState<CpuExecutionConfigCard> createState() =>
      _CpuExecutionConfigCardState();
}

class _CpuExecutionConfigCardState
    extends ConsumerState<CpuExecutionConfigCard> {
  late ConfigCpuSectionDto _config;
  String? _errorMessage;
  StreamSubscription<frb_config.ConfigOverviewDto>? _updatesSub;

  SettingsConfigGateway get _effectiveGateway =>
      widget.gateway ?? ref.read(settingsConfigGatewayProvider);

  @override
  void initState() {
    super.initState();
    _config = widget.initialConfig ?? const ConfigCpuSectionDto();
    _hydrateFromGateway();
  }

  @override
  void didUpdateWidget(covariant CpuExecutionConfigCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.gateway != oldWidget.gateway) {
      unawaited(
        cancelSubscriptionSafely(_updatesSub, tag: 'CpuExecutionConfigCard'),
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
      cancelSubscriptionSafely(_updatesSub, tag: 'CpuExecutionConfigCard'),
    );
    super.dispose();
  }

  void _hydrateFromGateway() {
    final SettingsConfigGateway gateway = _effectiveGateway;
    runFutureSafely<frb_config.ConfigOverviewDto>(
      gateway.snapshot,
      tag: 'CpuExecutionConfigCard',
      onValue: (frb_config.ConfigOverviewDto dto) {
        if (!mounted) {
          return;
        }
        setState(() {
          _config = dto.cpuConfig;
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
            _config = dto.cpuConfig;
          });
        },
        onError: (Object err, StackTrace st) {
          debugPrint(
            '[CpuExecutionConfigCard] stream update error: $err\n$st',
          );
        },
      );
    } on Object catch (err) {
      debugPrint(
        '[CpuExecutionConfigCard] updates subscription skipped: $err',
      );
    }
  }

  Future<void> _applyPatch(CpuExecutionConfigPatch patch) async {
    final ConfigCpuSectionDto next = patch.toDto(base: _config);
    setState(() {
      _errorMessage = null;
      _config = next;
    });
    widget.onChanged?.call(next);

    try {
      final frb_config.ConfigOverviewDto saved =
          await _effectiveGateway.applyPatch(patch);
      if (!mounted) {
        return;
      }
      setState(() {
        _config = saved.cpuConfig;
      });
    } on Object catch (err, st) {
      debugPrint(
        '[CpuExecutionConfigCard] applyPatch failed: $err\n$st',
      );
      if (!mounted) {
        return;
      }
      setState(() {
        _errorMessage = err.toString();
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String threadsSummary = _config.threads == null
        ? EngineSettingsConstants.cpuExecutionThreadsAuto
        : '${_config.threads}${EngineSettingsConstants.cpuExecutionThreadsSuffix}';
    final String prioritySummary = _config.priority == CpuPriorityUi.high
        ? EngineSettingsConstants.cpuExecutionPriorityHigh
        : EngineSettingsConstants.cpuExecutionPriorityNormal;

    return CollapsibleSettingsCard(
      cardKey: CpuExecutionConfigCard.cardKey,
      icon: Icons.developer_board_outlined,
      title: CpuExecutionConfigCard.cardTitle,
      summary: '$threadsSummary · $prioritySummary',
      collapsible: widget.collapsible,
      initiallyExpanded: widget.initiallyExpanded,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          const SizedBox(height: LayoutConstants.spacingTiny),
          Text(
            CpuExecutionConfigCard.cardSubtitle,
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          if (_errorMessage != null) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildErrorBanner(theme),
          ],
          const SizedBox(height: LayoutConstants.spacingMedium),
          _buildThreadSelector(
            context: context,
            label: EngineSettingsConstants.cpuExecutionDecodeThreadsLabel,
            subtitle: EngineSettingsConstants.cpuExecutionDecodeThreadsSubtitle,
            dropdownKey: CpuExecutionConfigCard.decodeThreadsDropdownKey,
            valueKey: CpuExecutionConfigCard.decodeThreadsValueKey,
            currentValue: _config.threads,
            onSelected: (int? threads) {
              _applyPatch(
                CpuExecutionConfigPatch(
                  threads: threads,
                  clearThreads: threads == null,
                ),
              );
            },
          ),
          const SizedBox(height: LayoutConstants.spacingMedium),
          _buildThreadSelector(
            context: context,
            label: EngineSettingsConstants.cpuExecutionBatchThreadsLabel,
            subtitle: EngineSettingsConstants.cpuExecutionBatchThreadsSubtitle,
            dropdownKey: CpuExecutionConfigCard.batchThreadsDropdownKey,
            valueKey: CpuExecutionConfigCard.batchThreadsValueKey,
            currentValue: _config.threadsBatch,
            onSelected: (int? threadsBatch) {
              _applyPatch(
                CpuExecutionConfigPatch(
                  threadsBatch: threadsBatch,
                  clearThreadsBatch: threadsBatch == null,
                ),
              );
            },
          ),
          const SizedBox(height: LayoutConstants.spacingMedium),
          _buildPrioritySection(theme),
          const SizedBox(height: LayoutConstants.spacingMedium),
          _buildRepackSwitch(theme),
        ],
      ),
    );
  }

  Widget _buildErrorBanner(ThemeData theme) {
    return Container(
      key: CpuExecutionConfigCard.errorBannerKey,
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

  Widget _buildPrioritySection(ThemeData theme) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          EngineSettingsConstants.cpuExecutionPriorityLabel,
          style: theme.textTheme.bodyMedium?.copyWith(
            fontWeight: FontWeight.w600,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingTiny),
        Text(
          EngineSettingsConstants.cpuExecutionPrioritySubtitle,
          style: theme.textTheme.bodySmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        LayoutBuilder(
          builder: (BuildContext context, BoxConstraints constraints) {
            final bool compact = constraints.maxWidth <
                LayoutConstants.adaptersSplitModeCompactBreakpoint;
            return SizedBox(
              width: double.infinity,
              child: SegmentedButton<CpuPriorityUi>(
                key: CpuExecutionConfigCard.prioritySegmentedButtonKey,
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
                ),
                selected: <CpuPriorityUi>{_config.priority},
                onSelectionChanged: (Set<CpuPriorityUi> selected) {
                  if (selected.isNotEmpty) {
                    _applyPatch(
                      CpuExecutionConfigPatch(priority: selected.first),
                    );
                  }
                },
                segments: <ButtonSegment<CpuPriorityUi>>[
                  ButtonSegment<CpuPriorityUi>(
                    value: CpuPriorityUi.normal,
                    icon: compact
                        ? null
                        : const Icon(
                            Icons.speed_outlined,
                            size: LayoutConstants.iconSizeSmallMedium,
                          ),
                    label: const Text(
                      EngineSettingsConstants.cpuExecutionPriorityNormal,
                      maxLines: 1,
                      softWrap: false,
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                  ButtonSegment<CpuPriorityUi>(
                    value: CpuPriorityUi.high,
                    icon: compact
                        ? null
                        : const Icon(
                            Icons.bolt_outlined,
                            size: LayoutConstants.iconSizeSmallMedium,
                          ),
                    label: const Text(
                      EngineSettingsConstants.cpuExecutionPriorityHigh,
                      maxLines: 1,
                      softWrap: false,
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                ],
              ),
            );
          },
        ),
      ],
    );
  }

  Widget _buildRepackSwitch(ThemeData theme) {
    return SwitchListTile.adaptive(
      key: CpuExecutionConfigCard.repackSwitchKey,
      contentPadding: EdgeInsets.zero,
      title: Text(
        EngineSettingsConstants.cpuExecutionRepackTitle,
        style: theme.textTheme.bodyMedium?.copyWith(
          fontWeight: FontWeight.w600,
        ),
      ),
      subtitle: Text(
        EngineSettingsConstants.cpuExecutionRepackSubtitle,
        style: theme.textTheme.bodySmall?.copyWith(
          color: theme.colorScheme.onSurfaceVariant,
        ),
      ),
      value: _config.repack,
      onChanged: (bool val) {
        _applyPatch(CpuExecutionConfigPatch(repack: val));
      },
    );
  }

  Widget _buildThreadSelector({
    required BuildContext context,
    required String label,
    required String subtitle,
    required Key dropdownKey,
    required Key valueKey,
    required int? currentValue,
    required ValueChanged<int?> onSelected,
  }) {
    final ThemeData theme = Theme.of(context);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: <Widget>[
            Expanded(
              child: Text(
                label,
                style: theme.textTheme.bodyMedium?.copyWith(
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Text(
              currentValue == null
                  ? EngineSettingsConstants.cpuExecutionThreadsAuto
                  : '$currentValue${EngineSettingsConstants.cpuExecutionThreadsSuffix}',
              key: valueKey,
              style: theme.textTheme.labelMedium?.copyWith(
                color: theme.colorScheme.primary,
                fontWeight: FontWeight.bold,
              ),
            ),
          ],
        ),
        const SizedBox(height: LayoutConstants.spacingTiny),
        Text(
          subtitle,
          style: theme.textTheme.bodySmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        DropdownButtonFormField<int?>(
          key: dropdownKey,
          value: currentValue,
          // Expanded so the "Auto (Recommended)" label ellipsizes within
          // narrow cards instead of overflowing the input decorator.
          isExpanded: true,
          decoration: const InputDecoration(
            isDense: true,
            contentPadding: EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingMedium,
              vertical: LayoutConstants.spacingSmall,
            ),
          ),
          items: <DropdownMenuItem<int?>>[
            const DropdownMenuItem<int?>(
              value: null,
              child: Text(
                EngineSettingsConstants.cpuExecutionThreadsAutoRecommended,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
              ),
            ),
            for (int i = CpuExecutionConfigCard.minThreads;
                i <= CpuExecutionConfigCard.maxThreads;
                i++)
              DropdownMenuItem<int?>(
                value: i,
                child: Text(
                    '$i${EngineSettingsConstants.cpuExecutionThreadsSuffix}'),
              ),
          ],
          onChanged: onSelected,
        ),
      ],
    );
  }
}
