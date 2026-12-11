import 'package:flutter/material.dart';

import '../../../../core/constants/embedded_server_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/widgets/flm_setting_slider.dart';
import '../../../../rust/api/embedded_server.dart';
import '../../models/embedded_server_models.dart';

/// Centralized constants for [MobileServingPolicyPanel].
abstract final class MobileServingPolicyPanelConstants {
  static const String panelKey = EmbeddedServerConstants.mobilePolicyPanelKey;
  static const String admissionBadgeKey =
      EmbeddedServerConstants.admissionBadgeKey;
  static const String foregroundServiceSwitchKey =
      EmbeddedServerConstants.foregroundServiceSwitchKey;
  static const String mdnsSwitchKey = EmbeddedServerConstants.mdnsSwitchKey;
  static const String keepScreenAwakeSwitchKey =
      EmbeddedServerConstants.keepScreenAwakeSwitchKey;
  static const String dimScreenSwitchKey =
      EmbeddedServerConstants.dimScreenSwitchKey;
  static const String gpuPrewakeSwitchKey =
      EmbeddedServerConstants.gpuPrewakeSwitchKey;
  static const String workerLinkStatusRowKey =
      EmbeddedServerConstants.workerLinkStatusRowKey;
  static const String workerLinkAdvisoryKey =
      EmbeddedServerConstants.workerLinkAdvisoryKey;
  static const String minBatterySliderKey =
      EmbeddedServerConstants.minBatterySliderKey;

  static const String panelTitle = 'Mobile Serving Policy';
  static const String panelTitleCompact = 'Mobile Serving Policy';
  static const String pausedStatusPillLabel = 'PAUSED';
  static const String foregroundServiceTitle = 'Background Execution';
  static const String foregroundServiceSubtitle =
      'Keep the server responsive when the screen is off or in the background';
  static const String mdnsTitle = 'Local Network Discovery';
  static const String mdnsSubtitle =
      'Advertise on local Wi-Fi so nearby devices can connect';
  static const String keepScreenAwakeTitle = 'Keep Screen Awake';
  static const String keepScreenAwakeSubtitle =
      'Prevents sleep and dims display during cluster runs';
  static const String dimScreenTitle = 'Dim display';
  static const String gpuPrewakeTitle = EmbeddedServerConstants.gpuPrewakeTitle;
  static const String gpuPrewakeSubtitle =
      EmbeddedServerConstants.gpuPrewakeSubtitle;
  static const String batteryFloorLabel = 'Minimum Battery (Unplugged)';
  static const String batteryFloorCaption =
      'Pause serving below this battery level or when the device gets hot.';
  static const double minBatterySliderMin = 5.0;
  static const double minBatterySliderMax = 50.0;
  static const int minBatterySliderDivisions = 9;
  static const double compactBreakpoint = 440.0;
  static const double batteryReadoutMinWidth = 48.0;
  static const List<FontFeature> tabularFigures = <FontFeature>[
    FontFeature.tabularFigures(),
  ];
}

/// Embedded mobile serving policy subpanel used inside [EmbeddedServerCard].
///
/// Configures background wake locks, LAN mDNS broadcast, optional OLED-dimmed
/// keep-awake, live link status, and battery floor throttling (`L139.A.4`).
class MobileServingPolicyPanel extends StatelessWidget {
  const MobileServingPolicyPanel({
    super.key,
    required this.foregroundServiceLocks,
    required this.enableLanMdnsDiscovery,
    required this.minBatteryPercent,
    required this.admissionDecision,
    required this.onForegroundServiceChanged,
    required this.onMdnsChanged,
    required this.onBatteryFloorChanged,
    this.keepScreenAwake = false,
    this.dimScreenWhileAwake = true,
    this.gpuPrewakeOptIn = false,
    this.hasPairedClusterPeers = false,
    this.onKeepScreenAwakeChanged,
    this.onDimScreenChanged,
    this.onGpuPrewakeChanged,
    this.linkSnapshot,
  });

  static const Key panelKey = Key(MobileServingPolicyPanelConstants.panelKey);
  static const Key admissionBadgeKey =
      Key(MobileServingPolicyPanelConstants.admissionBadgeKey);
  static const Key foregroundServiceSwitchKey =
      Key(MobileServingPolicyPanelConstants.foregroundServiceSwitchKey);
  static const Key mdnsSwitchKey =
      Key(MobileServingPolicyPanelConstants.mdnsSwitchKey);
  static const Key keepScreenAwakeSwitchKey =
      Key(MobileServingPolicyPanelConstants.keepScreenAwakeSwitchKey);
  static const Key dimScreenSwitchKey =
      Key(MobileServingPolicyPanelConstants.dimScreenSwitchKey);
  static const Key gpuPrewakeSwitchKey =
      Key(MobileServingPolicyPanelConstants.gpuPrewakeSwitchKey);
  static const Key workerLinkStatusRowKey =
      Key(MobileServingPolicyPanelConstants.workerLinkStatusRowKey);
  static const Key workerLinkAdvisoryKey =
      Key(MobileServingPolicyPanelConstants.workerLinkAdvisoryKey);
  static const Key minBatterySliderKey =
      Key(MobileServingPolicyPanelConstants.minBatterySliderKey);

  static const String panelTitle = MobileServingPolicyPanelConstants.panelTitle;
  static const String panelTitleCompact =
      MobileServingPolicyPanelConstants.panelTitleCompact;
  static const String foregroundServiceTitle =
      MobileServingPolicyPanelConstants.foregroundServiceTitle;
  static const String foregroundServiceSubtitle =
      MobileServingPolicyPanelConstants.foregroundServiceSubtitle;
  static const String mdnsTitle = MobileServingPolicyPanelConstants.mdnsTitle;
  static const String mdnsSubtitle =
      MobileServingPolicyPanelConstants.mdnsSubtitle;
  static const String keepScreenAwakeTitle =
      MobileServingPolicyPanelConstants.keepScreenAwakeTitle;
  static const String keepScreenAwakeSubtitle =
      MobileServingPolicyPanelConstants.keepScreenAwakeSubtitle;
  static const String dimScreenTitle =
      MobileServingPolicyPanelConstants.dimScreenTitle;
  static const String gpuPrewakeTitle =
      MobileServingPolicyPanelConstants.gpuPrewakeTitle;
  static const String gpuPrewakeSubtitle =
      MobileServingPolicyPanelConstants.gpuPrewakeSubtitle;

  final bool foregroundServiceLocks;
  final bool enableLanMdnsDiscovery;
  final double minBatteryPercent;
  final MobileAdmissionDecision admissionDecision;
  final ValueChanged<bool> onForegroundServiceChanged;
  final ValueChanged<bool> onMdnsChanged;
  final ValueChanged<double> onBatteryFloorChanged;
  final bool keepScreenAwake;
  final bool dimScreenWhileAwake;
  final bool gpuPrewakeOptIn;
  final bool hasPairedClusterPeers;
  final ValueChanged<bool>? onKeepScreenAwakeChanged;
  final ValueChanged<bool>? onDimScreenChanged;
  final ValueChanged<bool>? onGpuPrewakeChanged;
  final ClusterWorkerTelemetrySnapshot? linkSnapshot;

  Widget _buildBatteryFloorControl(ThemeData theme, bool isCompact) {
    return Padding(
      padding: const EdgeInsets.only(top: LayoutConstants.spacingTiny),
      child: FlmSettingSlider(
        label: MobileServingPolicyPanelConstants.batteryFloorLabel,
        caption: MobileServingPolicyPanelConstants.batteryFloorCaption,
        valueLabel: '${minBatteryPercent.round()}%',
        sliderKey: minBatterySliderKey,
        value: minBatteryPercent,
        min: MobileServingPolicyPanelConstants.minBatterySliderMin,
        max: MobileServingPolicyPanelConstants.minBatterySliderMax,
        divisions: MobileServingPolicyPanelConstants.minBatterySliderDivisions,
        compact: true,
        readoutMinWidth:
            MobileServingPolicyPanelConstants.batteryReadoutMinWidth,
        useAccentReadout: false,
        onChanged: onBatteryFloorChanged,
      ),
    );
  }

  Widget _buildAdmissionStatusPill(ThemeData theme) {
    final Color statusColor = admissionDecision.admitted
        ? ThemeConstants.trajectoryBadgeGreen
        : theme.colorScheme.error;
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.metaBadgeHorizontalPadding,
        vertical: LayoutConstants.metaBadgeVerticalPadding,
      ),
      decoration: BoxDecoration(
        color: statusColor.withValues(alpha: 0.14),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: admissionDecision.admitted
          ? Text(
              admissionDecision.label,
              key: admissionBadgeKey,
              style: theme.textTheme.labelSmall?.copyWith(
                fontWeight: FontWeight.bold,
                fontFeatures: MobileServingPolicyPanelConstants.tabularFigures,
                color: ThemeConstants.trajectoryBadgeGreen,
              ),
            )
          : Text(
              MobileServingPolicyPanelConstants.pausedStatusPillLabel,
              style: theme.textTheme.labelSmall?.copyWith(
                fontWeight: FontWeight.bold,
                fontFeatures: MobileServingPolicyPanelConstants.tabularFigures,
                color: theme.colorScheme.error,
              ),
            ),
    );
  }

  Widget _buildPausedNoticeBanner(ThemeData theme) {
    return Padding(
      padding: const EdgeInsets.only(
        top: LayoutConstants.spacingExtraSmall,
      ),
      child: Container(
        width: double.infinity,
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingSmall,
          vertical: LayoutConstants.spacingTiny,
        ),
        decoration: BoxDecoration(
          color: theme.colorScheme.errorContainer.withValues(alpha: 0.28),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusTiny),
        ),
        child: Row(
          children: <Widget>[
            Icon(
              Icons.pause_circle_outline_rounded,
              size: LayoutConstants.iconSizeMini,
              color: theme.colorScheme.error,
            ),
            const SizedBox(width: LayoutConstants.spacingTiny),
            Expanded(
              child: Text(
                admissionDecision.label,
                key: admissionBadgeKey,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                  fontFeatures:
                      MobileServingPolicyPanelConstants.tabularFigures,
                  color: theme.colorScheme.error,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            MobileServingPolicyPanelConstants.compactBreakpoint;
        final String effectiveTitle = isCompact
            ? MobileServingPolicyPanelConstants.panelTitleCompact
            : MobileServingPolicyPanelConstants.panelTitle;

        return Container(
          key: panelKey,
          padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
          decoration: BoxDecoration(
            color: theme.colorScheme.surfaceContainerHighest
                .withValues(alpha: 0.25),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
          ),
          child: Material(
            type: MaterialType.transparency,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Row(
                  children: <Widget>[
                    Icon(
                      Icons.phone_android_rounded,
                      size: LayoutConstants.iconSizeSmall,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                    const SizedBox(width: LayoutConstants.spacingTiny),
                    Expanded(
                      child: Text(
                        effectiveTitle,
                        style: theme.textTheme.labelMedium?.copyWith(
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                    ),
                    const SizedBox(width: LayoutConstants.spacingTiny),
                    _buildAdmissionStatusPill(theme),
                  ],
                ),
                if (!admissionDecision.admitted)
                  _buildPausedNoticeBanner(theme),
                SwitchListTile(
                  key: foregroundServiceSwitchKey,
                  contentPadding: EdgeInsets.zero,
                  dense: true,
                  title: const Text(foregroundServiceTitle),
                  subtitle: const Text(foregroundServiceSubtitle),
                  value: foregroundServiceLocks,
                  onChanged: onForegroundServiceChanged,
                ),
                SwitchListTile(
                  key: mdnsSwitchKey,
                  contentPadding: EdgeInsets.zero,
                  dense: true,
                  title: const Text(mdnsTitle),
                  subtitle: const Text(mdnsSubtitle),
                  value: enableLanMdnsDiscovery,
                  onChanged: onMdnsChanged,
                ),
                if (onKeepScreenAwakeChanged != null)
                  SwitchListTile(
                    key: keepScreenAwakeSwitchKey,
                    contentPadding: EdgeInsets.zero,
                    dense: true,
                    title: const Text(keepScreenAwakeTitle),
                    subtitle: const Text(keepScreenAwakeSubtitle),
                    value: keepScreenAwake,
                    onChanged: onKeepScreenAwakeChanged,
                  ),
                if (keepScreenAwake && onDimScreenChanged != null)
                  Padding(
                    padding: const EdgeInsets.only(
                      left: LayoutConstants.spacingMedium,
                    ),
                    child: SwitchListTile(
                      key: dimScreenSwitchKey,
                      contentPadding: EdgeInsets.zero,
                      dense: true,
                      visualDensity: VisualDensity.compact,
                      title: Text(
                        dimScreenTitle,
                        style: theme.textTheme.bodySmall,
                      ),
                      value: dimScreenWhileAwake,
                      onChanged: onDimScreenChanged,
                    ),
                  ),
                if (hasPairedClusterPeers && onGpuPrewakeChanged != null)
                  SwitchListTile(
                    key: gpuPrewakeSwitchKey,
                    contentPadding: EdgeInsets.zero,
                    dense: true,
                    title: const Text(gpuPrewakeTitle),
                    subtitle: const Text(gpuPrewakeSubtitle),
                    value: gpuPrewakeOptIn,
                    onChanged: onGpuPrewakeChanged,
                  ),
                _buildWorkerLinkSection(theme, isCompact),
                _buildBatteryFloorControl(theme, isCompact),
              ],
            ),
          ),
        );
      },
    );
  }

  Widget _buildWorkerLinkSection(ThemeData theme, bool isCompact) {
    final ClusterWorkerTelemetrySnapshot? snapshot = linkSnapshot;
    if (snapshot == null || !snapshot.transport.isActive) {
      return const SizedBox.shrink();
    }
    final String? advisory = snapshot.transport.advisoryCaption;
    final TextStyle? mutedTabular = theme.textTheme.bodySmall?.copyWith(
      color: theme.colorScheme.onSurfaceVariant,
      fontFeatures: MobileServingPolicyPanelConstants.tabularFigures,
    );
    return Padding(
      padding: const EdgeInsets.only(
        top: LayoutConstants.spacingTiny,
        bottom: LayoutConstants.spacingTiny,
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            key: workerLinkStatusRowKey,
            children: <Widget>[
              Icon(
                snapshot.transport.icon,
                size: LayoutConstants.iconSizeMini,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              const SizedBox(width: LayoutConstants.spacingTiny),
              Expanded(
                child: Text(
                  snapshot.statusLine,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: mutedTabular,
                ),
              ),
              if (!isCompact) ...<Widget>[
                const SizedBox(width: LayoutConstants.spacingSmall),
                ConstrainedBox(
                  constraints: const BoxConstraints(
                    minWidth: MobileServingPolicyPanelConstants
                        .batteryReadoutMinWidth,
                  ),
                  child: Text(
                    snapshot.batteryReadout,
                    textAlign: TextAlign.right,
                    maxLines: 1,
                    style: mutedTabular,
                  ),
                ),
              ],
            ],
          ),
          if (advisory != null)
            Padding(
              padding: const EdgeInsets.only(top: LayoutConstants.spacingMicro),
              child: Text(
                advisory,
                key: workerLinkAdvisoryKey,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ),
        ],
      ),
    );
  }
}
