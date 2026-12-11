import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/security_settings_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../providers/agent_config_provider.dart';
import '../../providers/settings_provider.dart';
import '../../ssh_keys_settings_sheet.dart';
import '../privacy_statement_dialog.dart';
import '../security_permissions_screen.dart';
import '../widgets/default_session_mode_card.dart';
import '../widgets/permissions_onboarding_panel.dart';
import '../widgets/settings_card_header.dart';
import '../widgets/settings_page_list.dart';

/// Settings › Security & Privacy — default session mode, privacy & secret redaction (`[privacy]`),
/// device & OS permissions (`Microphone` / `Background Service`), sandbox allowlists, and privacy statement.
class SecuritySettingsPage extends ConsumerStatefulWidget {
  const SecuritySettingsPage({super.key});

  @override
  ConsumerState<SecuritySettingsPage> createState() =>
      _SecuritySettingsPageState();
}

class _SecuritySettingsPageState extends ConsumerState<SecuritySettingsPage> {
  static const String _desktopAndMobileOnlySubtitle = 'Desktop & mobile only';

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return SettingsPageList(
      children: <Widget>[
        const DefaultSessionModeCard(),
        _buildPrivacyRedactionCard(theme),
        _buildDevicePermissionsCard(context, theme),
        ..._buildSecurityNavigationCards(context),
      ],
    );
  }

  Widget _buildPrivacyRedactionCard(ThemeData theme) {
    final agentConfig = ref.watch(agentConfigProvider).config;
    final agentNotifier = ref.read(agentConfigProvider.notifier);

    return Card(
      key: const Key(SecuritySettingsConstants.privacyRedactionCardKey),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const SettingsCardHeader(
              icon: Icons.shield_outlined,
              svgGlyph: OnboardingSvgGlyph.shield,
              title: SecuritySettingsConstants.privacyCardTitle,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            SwitchListTile(
              key: const Key(
                SecuritySettingsConstants.networkQuarantineSwitchKey,
              ),
              contentPadding: EdgeInsets.zero,
              title: const Text(
                SecuritySettingsConstants.networkQuarantineTitle,
              ),
              subtitle: const Text(
                SecuritySettingsConstants.networkQuarantineSubtitle,
              ),
              value: !agentConfig.allowLanAccess,
              onChanged: (bool val) => agentNotifier.toggleLanAccess(!val),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildDevicePermissionsCard(BuildContext context, ThemeData theme) {
    final settings = ref.watch(settingsProvider);
    final notifier = ref.read(settingsProvider.notifier);

    return Card(
      key: const Key(SecuritySettingsConstants.devicePermissionsCardKey),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const SettingsCardHeader(
              icon: Icons.perm_device_information_rounded,
              svgGlyph: OnboardingSvgGlyph.gpuSilicon,
              title: SecuritySettingsConstants.devicePermissionsCardTitle,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildDevicePermissionsActions(
              context,
              notifier.grantRecommendedPermissions,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            SwitchListTile(
              key: const Key(
                SecuritySettingsConstants.backgroundServicePermissionSwitchKey,
              ),
              contentPadding: EdgeInsets.zero,
              title: const Text(
                SecuritySettingsConstants.backgroundServicePermissionTitle,
              ),
              subtitle: const Text(
                kIsWeb
                    ? _desktopAndMobileOnlySubtitle
                    : SecuritySettingsConstants
                        .backgroundServicePermissionSubtitle,
              ),
              value:
                  kIsWeb ? false : settings.backgroundServicePermissionGranted,
              onChanged: kIsWeb
                  ? null
                  : notifier.setBackgroundServicePermissionGranted,
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildDevicePermissionsActions(
    BuildContext context,
    VoidCallback onGrantRecommended,
  ) {
    const EdgeInsets compactPadding = EdgeInsets.symmetric(
      horizontal: LayoutConstants.spacingSmall,
      vertical: LayoutConstants.spacingExtraSmall,
    );
    return FittedBox(
      fit: BoxFit.scaleDown,
      alignment: Alignment.centerLeft,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          OutlinedButton.icon(
            key: const Key(
              SecuritySettingsConstants.openPermissionsOnboardingButtonKey,
            ),
            style: OutlinedButton.styleFrom(
              visualDensity: VisualDensity.compact,
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              padding: compactPadding,
            ),
            icon: const Icon(
              Icons.tune_rounded,
              size: SecuritySettingsConstants.wizardIconSize,
            ),
            label: const Text(
              SecuritySettingsConstants.permissionsWizardButtonLabel,
            ),
            onPressed: () => PermissionsOnboardingSheet.show(context),
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          FilledButton.tonalIcon(
            key: const Key(
              SecuritySettingsConstants.grantRecommendedPermissionsButtonKey,
            ),
            style: FilledButton.styleFrom(
              visualDensity: VisualDensity.compact,
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              padding: compactPadding,
            ),
            icon: const Icon(
              Icons.verified_user_outlined,
              size: LayoutConstants.iconSizeSmall,
            ),
            label: const Text(
              SecuritySettingsConstants.grantRecommendedButtonLabel,
            ),
            onPressed: onGrantRecommended,
          ),
        ],
      ),
    );
  }

  List<Widget> _buildSecurityNavigationCards(BuildContext context) {
    final Color mono = Theme.of(context).colorScheme.onSurfaceVariant;
    return <Widget>[
      Card(
        child: Column(
          children: <Widget>[
            ListTile(
              key: const Key(SecuritySettingsConstants.sshKeysEntryKey),
              leading: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.sshKey,
                fallbackIcon: Icons.vpn_key_outlined,
                size: LayoutConstants.iconSizeMedium,
                color: mono,
              ),
              title: const Text(SecuritySettingsConstants.sshKeysTitle),
              subtitle: const Text(SecuritySettingsConstants.sshKeysSubtitle),
              trailing: const Icon(Icons.chevron_right),
              onTap: () => SshKeysSettingsSheet.showModal(context),
            ),
            const Divider(height: 1),
            ListTile(
              key: const Key(
                SecuritySettingsConstants.securityPermissionsEntryKey,
              ),
              leading: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.slidersTune,
                fallbackIcon: Icons.security_outlined,
                size: LayoutConstants.iconSizeMedium,
                color: mono,
              ),
              title: const Text(StringConstants.securityPermissionsTitle),
              subtitle: const Text(StringConstants.securitySubtitle),
              trailing: const Icon(Icons.chevron_right),
              onTap: () => Navigator.of(context).push(
                MaterialPageRoute<void>(
                  builder: (_) => const SecurityPermissionsScreen(),
                ),
              ),
            ),
            const Divider(height: 1),
            ListTile(
              key: const Key(
                SecuritySettingsConstants.privacyStatementEntryKey,
              ),
              leading: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.fileNote,
                fallbackIcon: Icons.privacy_tip_outlined,
                size: LayoutConstants.iconSizeMedium,
                color: mono,
              ),
              title: const Text(StringConstants.privacySectionTitle),
              trailing: const Icon(Icons.chevron_right),
              onTap: () => PrivacyStatementDialog.show(context),
            ),
          ],
        ),
      ),
    ];
  }
}
