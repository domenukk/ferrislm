import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/notifications/notification_coordinator.dart';
import '../../../../core/utils/safe_async_helpers.dart';
import '../../../../rust/api/config.dart' as frb_config;
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../data/settings_config_gateway.dart';
import 'settings_card_header.dart';

/// Settings › Appearance card exposing `[notifications]` system alerts, sound
/// chime, and in-app attention banner preferences (`L150.C.1`):
/// - `system_notifications` (`os_notifications_on_decision`, `os_notifications_on_completion`)
/// - `sound` (`cli_terminal_bell_on_decision`)
/// - `attention_banner` (`in_app_decision_banners`, `in_app_completion_banners`)
class NotificationPreferencesCard extends ConsumerStatefulWidget {
  const NotificationPreferencesCard({
    super.key,
    this.gateway,
    this.initialConfig,
    this.onChanged,
  });

  final SettingsConfigGateway? gateway;
  final ConfigNotificationDto? initialConfig;
  final ValueChanged<ConfigNotificationDto>? onChanged;

  static const Key cardKey = Key(
    ToolActionConstants.notificationPreferencesCardKey,
  );
  static const Key resetDefaultsKey = Key(
    ToolActionConstants.notificationPreferencesResetDefaultsKey,
  );
  static const Key systemSwitchKey = Key(
    ToolActionConstants.notificationPreferencesSystemSwitchKey,
  );
  static const Key soundSwitchKey = Key(
    ToolActionConstants.notificationPreferencesSoundSwitchKey,
  );
  static const Key bannerSwitchKey = Key(
    ToolActionConstants.notificationPreferencesBannerSwitchKey,
  );
  static const Key errorBannerKey = Key(
    ToolActionConstants.notificationPreferencesErrorBannerKey,
  );

  @override
  ConsumerState<NotificationPreferencesCard> createState() =>
      _NotificationPreferencesCardState();
}

class _NotificationPreferencesCardState
    extends ConsumerState<NotificationPreferencesCard> {
  static const String _systemNotifProvenanceKey =
      'notifications.os_notifications_on_decision';
  static const String _bannerProvenanceKey =
      'notifications.in_app_decision_banners';

  late ConfigNotificationDto _config;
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
    _config = widget.initialConfig ?? const ConfigNotificationDto();
    _hydrateFromGateway();
  }

  @override
  void didUpdateWidget(covariant NotificationPreferencesCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.gateway != oldWidget.gateway) {
      unawaited(
        cancelSubscriptionSafely(
          _updatesSub,
          tag: 'NotificationPreferencesCard',
        ),
      );
      _updatesSub = null;
      _hydrateFromGateway();
    } else if (widget.initialConfig != null &&
        widget.initialConfig != oldWidget.initialConfig) {
      setState(() {
        _config = widget.initialConfig!;
      });
      _syncCoordinator(widget.initialConfig!);
    }
  }

  @override
  void dispose() {
    unawaited(
      cancelSubscriptionSafely(
        _updatesSub,
        tag: 'NotificationPreferencesCard',
      ),
    );
    super.dispose();
  }

  void _syncCoordinator(ConfigNotificationDto dto) {
    ref.read(notificationCoordinatorProvider.notifier).updatePreferences(
          systemNotifications: dto.systemNotifications,
          sound: dto.sound,
          attentionBanner: dto.attentionBanner,
        );
  }

  void _hydrateFromGateway() {
    final SettingsConfigGateway gateway = _effectiveGateway;
    runFutureSafely<frb_config.ConfigOverviewDto>(
      gateway.snapshot,
      tag: 'NotificationPreferencesCard',
      onValue: (frb_config.ConfigOverviewDto dto) {
        if (!mounted) {
          return;
        }
        final ConfigNotificationDto resolved = dto.notifications;
        setState(() {
          _config = resolved;
          _provenance = dto.provenance;
        });
        _syncCoordinator(resolved);
      },
    );

    try {
      _updatesSub = gateway.updates().listen(
        (frb_config.ConfigOverviewDto dto) {
          if (!mounted) {
            return;
          }
          final ConfigNotificationDto resolved = dto.notifications;
          setState(() {
            _config = resolved;
            _provenance = dto.provenance;
          });
          _syncCoordinator(resolved);
        },
        onError: (Object err, StackTrace st) {
          debugPrint(
            '[NotificationPreferencesCard] stream update error: $err\n$st',
          );
        },
      );
    } on Object catch (err) {
      debugPrint(
        '[NotificationPreferencesCard] updates subscription skipped: $err',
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

  Future<void> _applyPreferences(ConfigNotificationDto next) async {
    _syncCoordinator(next);
    setState(() {
      _config = next;
      _saving = true;
      _errorText = null;
    });
    widget.onChanged?.call(next);
    try {
      final frb_config.ConfigOverviewDto saved =
          await _effectiveGateway.applyPatch(
        SettingsNotificationPatch.fromDto(next),
      );
      if (!mounted) {
        return;
      }
      final ConfigNotificationDto resolved = saved.notifications;
      _syncCoordinator(resolved);
      setState(() {
        _config = resolved;
        _provenance = saved.provenance;
        _saving = false;
      });
    } on Object catch (err, st) {
      debugPrint('[NotificationPreferencesCard] applyPatch failed: $err\n$st');
      if (mounted) {
        setState(() {
          _saving = false;
          _errorText = err.toString();
        });
      }
    }
  }

  Widget _buildHeaderRow(bool isDefault) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            LayoutConstants.notificationPreferencesBreakpoint;
        final String title = isCompact
            ? NotificationPreferencesCardConstants.cardTitleCompact
            : NotificationPreferencesCardConstants.cardTitle;

        return Row(
          children: <Widget>[
            Expanded(
              child: SettingsCardHeader(
                icon: Icons.notifications_active_outlined,
                svgGlyph: OnboardingSvgGlyph.bell,
                title: title,
              ),
            ),
            if (_saving)
              const Padding(
                padding: EdgeInsets.only(
                  right: LayoutConstants.spacingSmall,
                ),
                child: SizedBox(
                  width: LayoutConstants.iconSizeSmall,
                  height: LayoutConstants.iconSizeSmall,
                  child: CircularProgressIndicator(
                    strokeWidth: LayoutConstants.progressIndicatorStrokeWidth,
                  ),
                ),
              ),
            TextButton.icon(
              key: NotificationPreferencesCard.resetDefaultsKey,
              style: TextButton.styleFrom(
                foregroundColor: Theme.of(context).colorScheme.onSurface,
                disabledForegroundColor: Theme.of(context)
                    .colorScheme
                    .onSurfaceVariant
                    .withValues(alpha: 0.65),
              ),
              onPressed: _saving || isDefault
                  ? null
                  : () => _applyPreferences(const ConfigNotificationDto()),
              icon: const Icon(
                Icons.restart_alt,
                size: LayoutConstants.iconSizeSmall,
              ),
              label: Text(
                isCompact
                    ? NotificationPreferencesCardConstants.resetCompactLabel
                    : NotificationPreferencesCardConstants.resetDefaultsLabel,
              ),
            ),
          ],
        );
      },
    );
  }

  Widget _buildPreferenceSwitch({
    required Key switchKey,
    required String title,
    required String subtitle,
    required frb_config.ConfigProvenanceItemDto? provenance,
    required bool value,
    required ValueChanged<bool> onChanged,
  }) {
    return SwitchListTile(
      key: switchKey,
      contentPadding: EdgeInsets.zero,
      title: Wrap(
        spacing: LayoutConstants.spacingSmall,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: <Widget>[
          Text(title),
          if (provenance != null && provenance.layer != 'default')
            _ProvenancePill(item: provenance),
        ],
      ),
      subtitle: Text(subtitle),
      value: value,
      onChanged: _saving ? null : onChanged,
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme scheme = theme.colorScheme;
    final ConfigNotificationDto prefs = _config;

    final bool isDefault = prefs.systemNotifications ==
            ConfigNotificationDto.defaultSystemNotifications &&
        prefs.attentionBanner == ConfigNotificationDto.defaultAttentionBanner;

    final frb_config.ConfigProvenanceItemDto? sysProv = _provenanceFor(
      _systemNotifProvenanceKey,
    );
    final frb_config.ConfigProvenanceItemDto? bannerProv = _provenanceFor(
      _bannerProvenanceKey,
    );

    return Card(
      key: NotificationPreferencesCard.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _buildHeaderRow(isDefault),
            const SizedBox(height: LayoutConstants.spacingTiny),
            _buildPreferenceSwitch(
              switchKey: NotificationPreferencesCard.systemSwitchKey,
              title:
                  NotificationPreferencesCardConstants.systemNotificationsTitle,
              subtitle: NotificationPreferencesCardConstants
                  .systemNotificationsSubtitle,
              provenance: sysProv,
              value: prefs.systemNotifications,
              onChanged: (bool enabled) => _applyPreferences(
                prefs.copyWith(systemNotifications: enabled),
              ),
            ),
            _buildPreferenceSwitch(
              switchKey: NotificationPreferencesCard.bannerSwitchKey,
              title: NotificationPreferencesCardConstants.attentionBannerTitle,
              subtitle:
                  NotificationPreferencesCardConstants.attentionBannerSubtitle,
              provenance: bannerProv,
              value: prefs.attentionBanner,
              onChanged: (bool enabled) => _applyPreferences(
                prefs.copyWith(attentionBanner: enabled),
              ),
            ),
            if (_errorText != null) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              Text(
                _errorText!,
                key: NotificationPreferencesCard.errorBannerKey,
                style: theme.textTheme.bodySmall?.copyWith(color: scheme.error),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

class _ProvenancePill extends StatelessWidget {
  const _ProvenancePill({required this.item});

  final frb_config.ConfigProvenanceItemDto item;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme scheme = theme.colorScheme;
    final String tooltip = item.sourceDetail != null
        ? '${item.key} (${item.layer}: ${item.sourceDetail})'
        : '${item.key} (${item.layer})';
    return Tooltip(
      message: tooltip,
      child: Container(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingSmall,
          vertical: LayoutConstants.spacingMicro,
        ),
        decoration: BoxDecoration(
          color: scheme.surfaceContainerHighest,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        ),
        child: Text(
          item.layer,
          style: theme.textTheme.labelSmall?.copyWith(
            color: scheme.onSurfaceVariant,
          ),
        ),
      ),
    );
  }
}

/// Centralized layout strings and constants for [NotificationPreferencesCard].
abstract final class NotificationPreferencesCardConstants {
  static const String cardTitle = 'Notifications';
  static const String cardTitleCompact = 'Notifications';
  static const String cardSubtitle = 'System alerts and in-app banners.';
  static const String resetDefaultsLabel = 'Reset Defaults';
  static const String resetCompactLabel = 'Reset';
  static const String systemNotificationsTitle = 'System Notifications';
  static const String systemNotificationsSubtitle =
      'Notify when a background turn finishes or needs approval';
  static const String soundChimeTitle = 'Completion Sound';
  static const String soundChimeSubtitle =
      'Play a chime when a background turn completes or pauses';
  static const String attentionBannerTitle = 'In-App Banners';
  static const String attentionBannerSubtitle =
      'Show top banners for unfocused chats awaiting action';
}
