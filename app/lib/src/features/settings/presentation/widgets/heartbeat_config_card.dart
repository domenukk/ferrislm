import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../rust/api/personal_assistant.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import 'settings_card_header.dart';

/// Calm, flat-divider card persisting `[heartbeat]` two-stage check-in settings
/// (`.flm/heartbeat.py` Monty gatekeeper & `.flm/HEARTBEAT.md` Tiny checklist) (`L138.H.2`).
class HeartbeatConfigCard extends StatefulWidget {
  const HeartbeatConfigCard({
    super.key,
    this.initialConfig,
    this.initialReceipt,
    this.onUpdate,
    this.onRunTick,
  });

  final HeartbeatConfigDto? initialConfig;
  final HeartbeatTickReceiptDto? initialReceipt;
  final Future<void> Function(HeartbeatConfigDto)? onUpdate;
  final Future<HeartbeatTickReceiptDto> Function({
    required int hourUtc,
    required int minuteUtc,
  })? onRunTick;

  static const Key cardKey = Key(ToolActionConstants.heartbeatConfigCardKey);
  static const Key enabledSwitchKey =
      Key(ToolActionConstants.heartbeatEnabledSwitchKey);
  static const Key intervalDropdownKey =
      Key(ToolActionConstants.heartbeatIntervalDropdownKey);
  static const Key runNowButtonKey =
      Key(ToolActionConstants.heartbeatRunNowButtonKey);
  static const Key receiptTextKey =
      Key(ToolActionConstants.heartbeatReceiptTextKey);

  @override
  State<HeartbeatConfigCard> createState() => _HeartbeatConfigCardState();
}

/// Centralized layout strings, titles, subtitles, and labels for [HeartbeatConfigCard].
abstract final class HeartbeatConfigCardConstants {
  static const String cardTitle = 'Scheduled Check-Ins';
  static const String cardSubtitle =
      'Periodic background checks and active hours.';
  static const String enabledSwitchTitle = 'Enable Scheduled Check-Ins';
  static const String enabledSwitchSubtitle =
      'Skips model calls when idle and pauses during quiet hours';
  static const String intervalTitle = 'Check-In Interval';
  static const String checklistTitle = 'Checklist & Quiet Hours (UTC)';
  static const String runNowButtonLabel = 'Run Check-In Now';
}

class _HeartbeatConfigCardState extends State<HeartbeatConfigCard> {
  HeartbeatConfigDto _config = const HeartbeatConfigDto();
  HeartbeatTickReceiptDto? _lastReceipt;
  bool _isRunningTick = false;
  String? _errorText;

  @override
  void initState() {
    super.initState();
    if (widget.initialConfig != null) {
      _config = widget.initialConfig!;
    }
    if (widget.initialReceipt != null) {
      _lastReceipt = widget.initialReceipt;
    }
    if (widget.initialConfig == null) {
      _loadConfig();
    }
  }

  @override
  void didUpdateWidget(covariant HeartbeatConfigCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.initialConfig != null &&
        widget.initialConfig != oldWidget.initialConfig) {
      setState(() {
        _config = widget.initialConfig!;
      });
    }
    if (widget.initialReceipt != null &&
        widget.initialReceipt != oldWidget.initialReceipt) {
      setState(() {
        _lastReceipt = widget.initialReceipt;
      });
    }
  }

  Future<void> _loadConfig() async {
    if (!PersonalAssistantFfiBindings.isActiveOrRustInitialized) {
      return;
    }
    try {
      final HeartbeatConfigDto loaded = await getHeartbeatConfigDto();
      if (!mounted) {
        return;
      }
      setState(() {
        _config = loaded;
      });
    } on Object catch (err, st) {
      debugPrint(
        '[HeartbeatConfigCard] getHeartbeatConfigDto failed: $err\n$st',
      );
    }
  }

  Future<void> _updateConfig(HeartbeatConfigDto next) async {
    if (widget.onUpdate != null) {
      setState(() {
        _config = next;
        _errorText = null;
      });
      try {
        await widget.onUpdate!(next);
      } on Object catch (err, st) {
        debugPrint('[HeartbeatConfigCard] onUpdate failed: $err\n$st');
        if (mounted) {
          setState(() {
            _errorText = err.toString();
          });
        }
      }
      return;
    }
    try {
      final HeartbeatConfigDto saved = await setHeartbeatConfigDto(dto: next);
      if (!mounted) {
        return;
      }
      setState(() {
        _config = saved;
        _errorText = null;
      });
    } on Object catch (err, st) {
      debugPrint(
        '[HeartbeatConfigCard] setHeartbeatConfigDto failed: $err\n$st',
      );
      if (mounted) {
        setState(() {
          _errorText = err.toString();
        });
      }
    }
  }

  Future<void> _runCheckInNow() async {
    if (_isRunningTick) {
      return;
    }
    setState(() {
      _isRunningTick = true;
      _errorText = null;
    });
    final DateTime nowUtc = DateTime.now().toUtc();
    try {
      final HeartbeatTickReceiptDto receipt = widget.onRunTick != null
          ? await widget.onRunTick!(
              hourUtc: nowUtc.hour,
              minuteUtc: nowUtc.minute,
            )
          : await runHeartbeatTickNowDto(
              hourUtc: nowUtc.hour,
              minuteUtc: nowUtc.minute,
            );
      if (!mounted) {
        return;
      }
      setState(() {
        _lastReceipt = receipt;
      });
    } on Object catch (err, st) {
      debugPrint('[HeartbeatConfigCard] runCheckInNow failed: $err\n$st');
      if (mounted) {
        setState(() {
          _errorText = err.toString();
        });
      }
    } finally {
      if (mounted) {
        setState(() {
          _isRunningTick = false;
        });
      } else {
        _isRunningTick = false;
      }
    }
  }

  Widget _buildIntervalTile(HeartbeatIntervalPreset currentPreset) {
    return ListTile(
      contentPadding: EdgeInsets.zero,
      title: const Text(HeartbeatConfigCardConstants.intervalTitle),
      subtitle: Text('Every ${currentPreset.label}'),
      trailing: DropdownButton<HeartbeatIntervalPreset>(
        key: HeartbeatConfigCard.intervalDropdownKey,
        value: currentPreset,
        underline: const SizedBox.shrink(),
        items: HeartbeatIntervalPreset.values
            .map(
              (HeartbeatIntervalPreset p) =>
                  DropdownMenuItem<HeartbeatIntervalPreset>(
                value: p,
                child: Text(p.label),
              ),
            )
            .toList(growable: false),
        onChanged: (HeartbeatIntervalPreset? next) {
          if (next != null) {
            _updateConfig(
              _config.copyWith(intervalSecs: next.seconds),
            );
          }
        },
      ),
    );
  }

  Widget _buildChecklistSection(ThemeData theme) {
    final String subtitleText =
        '${_config.checklistPath} • Quiet: ${_config.quietHoursUtc ?? "None"}';
    final Widget runNowButton = OutlinedButton.icon(
      key: HeartbeatConfigCard.runNowButtonKey,
      icon: const Icon(
        Icons.play_arrow_outlined,
        size: LayoutConstants.iconSizeSmall,
      ),
      label: const Text(HeartbeatConfigCardConstants.runNowButtonLabel),
      onPressed: _isRunningTick ? null : _runCheckInNow,
    );

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.heartbeatBreakpoint;
        if (isCompact) {
          return Padding(
            padding: const EdgeInsets.symmetric(
              vertical: LayoutConstants.spacingSmall,
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text(
                  HeartbeatConfigCardConstants.checklistTitle,
                  style: theme.textTheme.bodyMedium?.copyWith(
                    fontWeight: FontWeight.w500,
                  ),
                ),
                const SizedBox(height: LayoutConstants.spacingTiny),
                Text(
                  subtitleText,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
                const SizedBox(height: LayoutConstants.spacingSmall),
                Align(
                  alignment: Alignment.centerLeft,
                  child: runNowButton,
                ),
              ],
            ),
          );
        }
        return ListTile(
          contentPadding: EdgeInsets.zero,
          title: const Text(HeartbeatConfigCardConstants.checklistTitle),
          subtitle: Text(subtitleText),
          trailing: runNowButton,
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final HeartbeatIntervalPreset currentPreset =
        HeartbeatIntervalPreset.fromSeconds(_config.intervalSecs);

    return Card(
      key: HeartbeatConfigCard.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const SettingsCardHeader(
              icon: Icons.monitor_heart_outlined,
              svgGlyph: OnboardingSvgGlyph.clockHistory,
              title: HeartbeatConfigCardConstants.cardTitle,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              HeartbeatConfigCardConstants.cardSubtitle,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            SwitchListTile(
              key: HeartbeatConfigCard.enabledSwitchKey,
              contentPadding: EdgeInsets.zero,
              title:
                  const Text(HeartbeatConfigCardConstants.enabledSwitchTitle),
              subtitle: const Text(
                HeartbeatConfigCardConstants.enabledSwitchSubtitle,
              ),
              value: _config.enabled,
              onChanged: (bool val) {
                _updateConfig(_config.copyWith(enabled: val));
              },
            ),
            const Divider(height: 1),
            _buildIntervalTile(currentPreset),
            const Divider(height: 1),
            _buildChecklistSection(theme),
            if (_lastReceipt != null) ...<Widget>[
              const Divider(height: 1),
              Padding(
                padding:
                    const EdgeInsets.only(top: LayoutConstants.spacingSmall),
                child: Text(
                  'Last check-in: ${_lastReceipt!.stageExecuted} • action=${_lastReceipt!.action}'
                  '${_lastReceipt!.wakeReason != null ? " (${_lastReceipt!.wakeReason})" : ""}',
                  key: HeartbeatConfigCard.receiptTextKey,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ),
            ],
            if (_errorText != null) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              Text(
                _errorText!,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.error,
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
