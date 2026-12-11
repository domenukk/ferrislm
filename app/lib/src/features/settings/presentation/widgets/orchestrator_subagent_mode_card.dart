import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/models_backend_constants.dart';
import '../../../../core/utils/safe_async_helpers.dart';
import '../../../../rust/api/config.dart' as frb_config;
import '../../data/settings_config_error.dart';
import '../../data/settings_config_gateway.dart';
import '../../data/settings_patch.dart';
import '../../providers/settings_provider.dart';
import 'collapsible_settings_card.dart';

/// Settings › Models & Hardware card for `[model_tiers].orchestrator_subagent_mode` (`L194.B`).
///
/// Renders a warm, borderless radio selector using plain-English labels and
/// concise descriptions that wrap cleanly down to 320–360 dp phone widths.
class OrchestratorSubagentModeCard extends ConsumerStatefulWidget {
  const OrchestratorSubagentModeCard({
    super.key,
    this.gateway,
    this.initialMode,
    this.onChanged,
    this.collapsible = false,
    this.initiallyExpanded = true,
  });

  final SettingsConfigGateway? gateway;
  final OrchestratorSubagentModeOption? initialMode;
  final ValueChanged<OrchestratorSubagentModeOption>? onChanged;
  final bool collapsible;
  final bool initiallyExpanded;

  static const Key cardKey = Key(ModelsBackendConstants.subagentRoutingCardKey);
  static const Key errorBannerKey = Key(
    ModelsBackendConstants.subagentRoutingErrorBannerKey,
  );

  /// Widget key of the radio tile for [mode].
  static Key tileKey(OrchestratorSubagentModeOption mode) => Key(
        '${ModelsBackendConstants.subagentRoutingTilePrefix}${mode.wireName}',
      );

  @override
  ConsumerState<OrchestratorSubagentModeCard> createState() =>
      _OrchestratorSubagentModeCardState();
}

class _OrchestratorSubagentModeCardState
    extends ConsumerState<OrchestratorSubagentModeCard> {
  late OrchestratorSubagentModeOption _directMode;
  String? _errorMessage;
  StreamSubscription<frb_config.ConfigOverviewDto>? _updatesSub;

  @override
  void initState() {
    super.initState();
    _directMode = widget.initialMode ?? OrchestratorSubagentModeOption.auto;
    if (widget.gateway != null) {
      _hydrateFromDirectGateway(widget.gateway!);
    }
  }

  @override
  void didUpdateWidget(covariant OrchestratorSubagentModeCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.gateway != oldWidget.gateway) {
      unawaited(
        cancelSubscriptionSafely(
          _updatesSub,
          tag: 'OrchestratorSubagentModeCard',
        ),
      );
      _updatesSub = null;
      if (widget.gateway != null) {
        _hydrateFromDirectGateway(widget.gateway!);
      }
    } else if (widget.initialMode != null &&
        widget.initialMode != oldWidget.initialMode) {
      setState(() {
        _directMode = widget.initialMode!;
      });
    }
  }

  @override
  void dispose() {
    unawaited(
      cancelSubscriptionSafely(
        _updatesSub,
        tag: 'OrchestratorSubagentModeCard',
      ),
    );
    super.dispose();
  }

  void _hydrateFromDirectGateway(SettingsConfigGateway gateway) {
    runFutureSafely<frb_config.ConfigOverviewDto>(
      gateway.snapshot,
      tag: 'OrchestratorSubagentModeCard',
      onValue: (frb_config.ConfigOverviewDto dto) {
        if (!mounted) {
          return;
        }
        setState(() {
          _directMode = OrchestratorSubagentModeOption.fromWireOrDefault(
            dto.orchestratorSubagentMode,
          );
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
            _directMode = OrchestratorSubagentModeOption.fromWireOrDefault(
              dto.orchestratorSubagentMode,
            );
          });
        },
        onError: (Object err, StackTrace st) {
          debugPrint(
            '[OrchestratorSubagentModeCard] stream update error: $err\n$st',
          );
        },
      );
    } on Object catch (err) {
      debugPrint(
        '[OrchestratorSubagentModeCard] updates subscription skipped: $err',
      );
    }
  }

  Future<void> _selectMode(OrchestratorSubagentModeOption mode) async {
    setState(() {
      _errorMessage = null;
      _directMode = mode;
    });
    widget.onChanged?.call(mode);

    final SettingsConfigGateway? directGateway = widget.gateway;
    if (directGateway != null) {
      try {
        final frb_config.ConfigOverviewDto saved = await directGateway.apply(
          OrchestratorSubagentModePatch(mode),
        );
        if (!mounted) {
          return;
        }
        setState(() {
          _directMode = OrchestratorSubagentModeOption.fromWireOrDefault(
            saved.orchestratorSubagentMode,
          );
        });
      } on Object catch (err, st) {
        debugPrint('[OrchestratorSubagentModeCard] apply failed: $err\n$st');
        if (!mounted) {
          return;
        }
        setState(() {
          _errorMessage = err.toString();
        });
      }
      return;
    }

    final SettingsConfigError? err = await ref
        .read(settingsProvider.notifier)
        .setOrchestratorSubagentMode(mode);
    if (!mounted) {
      return;
    }
    if (err != null) {
      setState(() {
        _errorMessage = err.toString();
      });
    }
  }

  Widget _buildErrorBanner(ThemeData theme) {
    return Container(
      key: OrchestratorSubagentModeCard.errorBannerKey,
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

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final OrchestratorSubagentModeOption activeMode = widget.gateway != null
        ? _directMode
        : (widget.initialMode != null && widget.onChanged != null
            ? _directMode
            : ref.watch(
                settingsProvider.select((s) => s.orchestratorSubagentMode),
              ));

    return CollapsibleSettingsCard(
      cardKey: OrchestratorSubagentModeCard.cardKey,
      icon: Icons.alt_route_rounded,
      title: ModelsBackendConstants.subagentRoutingTitle,
      summary: activeMode.displayName,
      collapsible: widget.collapsible,
      initiallyExpanded: widget.initiallyExpanded,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          const SizedBox(height: LayoutConstants.spacingTiny),
          Text(
            ModelsBackendConstants.subagentRoutingSubtitle,
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          if (_errorMessage != null) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildErrorBanner(theme),
          ],
          const SizedBox(height: LayoutConstants.spacingSmall),
          for (final OrchestratorSubagentModeOption mode
              in OrchestratorSubagentModeOption.values)
            RadioListTile<OrchestratorSubagentModeOption>(
              key: OrchestratorSubagentModeCard.tileKey(mode),
              dense: true,
              contentPadding: EdgeInsets.zero,
              value: mode,
              groupValue: activeMode,
              title: Text(mode.displayName),
              subtitle: Text(
                mode.description,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
              onChanged: (OrchestratorSubagentModeOption? selected) {
                if (selected != null) {
                  unawaited(_selectMode(selected));
                }
              },
            ),
        ],
      ),
    );
  }
}
