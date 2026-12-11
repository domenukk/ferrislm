import 'package:flutter/material.dart';

import '../../../../core/constants/agent_settings_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import 'permissions_onboarding_types.dart';

/// Interactive summary banner and segmented posture selector card.
class PermissionsPostureCard extends StatelessWidget {
  const PermissionsPostureCard({
    required this.activePosture,
    required this.activeCapabilities,
    required this.onSelectPosture,
    super.key,
  });

  static const Key summaryBannerKey =
      Key(AgentSettingsConstants.onboardingPostureSummaryBannerKey);
  static const Key capabilitiesCountKey =
      Key(AgentSettingsConstants.onboardingActiveCapabilitiesBadgeKey);
  static const Key postureSelectorKey =
      Key(AgentSettingsConstants.onboardingPostureSelectorKey);

  static Key postureKey(PermissionOnboardingPosture posture) =>
      Key(AgentSettingsConstants.onboardingPostureKey(posture.name));

  final PermissionOnboardingPosture activePosture;
  final int activeCapabilities;
  final ValueChanged<PermissionOnboardingPosture> onSelectPosture;

  Widget _buildCapabilitiesBadge(ThemeData theme) {
    return Container(
      key: capabilitiesCountKey,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.primaryContainer.withValues(alpha: 0.65),
        borderRadius: BorderRadius.circular(
          LayoutConstants.radiusSmall,
        ),
      ),
      child: Text(
        AgentSettingsConstants.activeCapabilitiesCountLabel(
          activeCapabilities,
          PermissionOnboardingPosture.totalCapabilityDomains,
        ),
        style: theme.textTheme.labelSmall?.copyWith(
          fontWeight: FontWeight.w700,
          color: theme.colorScheme.onPrimaryContainer,
        ),
      ),
    );
  }

  Widget _buildPresetWrap(ThemeData theme, {required bool isCompact}) {
    return Wrap(
      key: postureSelectorKey,
      spacing: isCompact
          ? LayoutConstants.spacingTiny
          : LayoutConstants.spacingSmall,
      runSpacing: LayoutConstants.spacingTiny,
      children: PermissionOnboardingPosture.selectablePresets
          .map((PermissionOnboardingPosture preset) {
        final bool isSelected = activePosture == preset;
        return ChoiceChip(
          key: postureKey(preset),
          visualDensity: VisualDensity.compact,
          materialTapTargetSize:
              isCompact ? MaterialTapTargetSize.shrinkWrap : null,
          padding: isCompact
              ? const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.spacingTiny,
                )
              : null,
          labelPadding: isCompact
              ? const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.spacingMicro,
                )
              : null,
          showCheckmark: false,
          avatar: isCompact
              ? null
              : Icon(
                  preset.icon,
                  size: LayoutConstants.iconSizeMini,
                  color: isSelected
                      ? theme.colorScheme.primary
                      : theme.colorScheme.onSurfaceVariant,
                ),
          label: Text(
            preset.shortLabel,
            style: isCompact
                ? theme.textTheme.labelSmall?.copyWith(
                    fontSize: LayoutConstants.fontSizeCaption,
                  )
                : null,
          ),
          selected: isSelected,
          onSelected: (_) => onSelectPosture(preset),
        );
      }).toList(growable: false),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final Widget capabilitiesBadge = _buildCapabilitiesBadge(theme);

    return Container(
      key: summaryBannerKey,
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.55),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints constraints) {
          final bool isCompact =
              constraints.maxWidth < LayoutConstants.heartbeatBreakpoint;
          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              Row(
                children: <Widget>[
                  Icon(
                    activePosture.icon,
                    size: LayoutConstants.iconSizeSmall,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  Expanded(
                    child: Text(
                      AgentSettingsConstants.activePostureTitle(
                        activePosture.badgeLabel,
                      ),
                      style: theme.textTheme.labelLarge?.copyWith(
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  if (!isCompact) capabilitiesBadge,
                ],
              ),
              if (isCompact) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingTiny),
                Align(
                  alignment: Alignment.centerLeft,
                  child: capabilitiesBadge,
                ),
              ],
              const SizedBox(height: LayoutConstants.spacingTiny),
              Text(
                activePosture.description,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              _buildPresetWrap(theme, isCompact: isCompact),
            ],
          );
        },
      ),
    );
  }
}
