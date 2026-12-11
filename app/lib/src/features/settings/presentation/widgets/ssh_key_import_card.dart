import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';

/// Interactive private key import & Ed25519 key generation section for [SshKeysSettingsSheet].
///
/// Provides fields for Key Label, Allowed SSH Hosts, file picker / clipboard shortcuts,
/// private key PEM text field, and actions to seal the key into the write-only vault
/// or generate an in-app `ssh-ed25519` keypair.
class SshKeyImportCard extends StatelessWidget {
  static const double twoColumnFieldsBreakpoint = 420.0;

  final TextEditingController labelController;
  final TextEditingController hostsController;
  final TextEditingController privateKeyController;
  final VoidCallback onPickKeyFile;
  final VoidCallback onPasteKeyFromClipboard;
  final VoidCallback onImportPrivateKey;
  final VoidCallback onGenerateEd25519Key;
  final bool isCompact;

  const SshKeyImportCard({
    super.key,
    required this.labelController,
    required this.hostsController,
    required this.privateKeyController,
    required this.onPickKeyFile,
    required this.onPasteKeyFromClipboard,
    required this.onImportPrivateKey,
    required this.onGenerateEd25519Key,
    this.isCompact = false,
  });

  Widget _buildLabelAndHostsFields(bool effectiveCompact) {
    final Widget labelField = TextField(
      key: const Key(ToolActionConstants.sshKeyLabelFieldKey),
      controller: labelController,
      decoration: const InputDecoration(
        labelText: ToolActionConstants.sshKeyLabelFieldLabel,
        hintText: ToolActionConstants.sshKeyLabelFieldHint,
        isDense: true,
      ),
    );

    final Widget hostsField = TextField(
      key: const Key(ToolActionConstants.sshKeyHostsFieldKey),
      controller: hostsController,
      decoration: const InputDecoration(
        labelText: ToolActionConstants.sshAllowedHostsFieldLabel,
        hintText: ToolActionConstants.sshAllowedHostsFieldHint,
        isDense: true,
      ),
    );

    if (effectiveCompact) {
      return Column(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          labelField,
          const SizedBox(height: LayoutConstants.spacingSmall),
          hostsField,
        ],
      );
    }

    return Row(
      children: <Widget>[
        Expanded(child: labelField),
        const SizedBox(width: LayoutConstants.spacingMedium),
        Expanded(child: hostsField),
      ],
    );
  }

  Widget _buildShortcutButtons() {
    return Row(
      children: <Widget>[
        Expanded(
          flex: 4,
          child: OutlinedButton.icon(
            key: const Key(ToolActionConstants.sshPickKeyFileButtonKey),
            style: OutlinedButton.styleFrom(
              visualDensity: VisualDensity.compact,
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingSmall,
              ),
            ),
            onPressed: onPickKeyFile,
            icon: const Icon(
              Icons.folder_open,
              size: LayoutConstants.iconSizeSmall,
            ),
            label: const Text(
              ToolActionConstants.sshPickKeyFileAction,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          flex: 5,
          child: OutlinedButton.icon(
            key: const Key(
              ToolActionConstants.sshPasteClipboardButtonKey,
            ),
            style: OutlinedButton.styleFrom(
              visualDensity: VisualDensity.compact,
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingSmall,
              ),
            ),
            onPressed: onPasteKeyFromClipboard,
            icon: const Icon(
              Icons.content_paste,
              size: LayoutConstants.iconSizeSmall,
            ),
            label: const Text(
              ToolActionConstants.sshPasteFromClipboardAction,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildActionButtons() {
    return FittedBox(
      fit: BoxFit.scaleDown,
      alignment: Alignment.centerLeft,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          FilledButton.icon(
            key: const Key(
              ToolActionConstants.sshImportPrivateKeyButtonKey,
            ),
            style: FilledButton.styleFrom(
              visualDensity: VisualDensity.compact,
            ),
            onPressed: onImportPrivateKey,
            icon: const Icon(
              Icons.vpn_key_outlined,
              size: LayoutConstants.iconSizeSmall,
            ),
            label: const Text(
              ToolActionConstants.sshImportPrivateKeyAction,
            ),
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          OutlinedButton.icon(
            key: const Key(
              ToolActionConstants.sshGenerateEd25519ButtonKey,
            ),
            style: OutlinedButton.styleFrom(
              visualDensity: VisualDensity.compact,
            ),
            onPressed: onGenerateEd25519Key,
            icon: const Icon(
              Icons.auto_awesome_outlined,
              size: LayoutConstants.iconSizeSmall,
            ),
            label: const Text(
              ToolActionConstants.sshGenerateEd25519KeyAction,
            ),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool effectiveCompact = isCompact ||
            constraints.maxWidth < LayoutConstants.sshCompactCardBreakpoint;
        final bool stackFieldsVertically =
            constraints.maxWidth < twoColumnFieldsBreakpoint;

        return Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            _buildLabelAndHostsFields(stackFieldsVertically),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildShortcutButtons(),
            const SizedBox(height: LayoutConstants.spacingSmall),
            TextField(
              key: const Key(ToolActionConstants.sshPrivateKeyPemFieldKey),
              controller: privateKeyController,
              minLines: effectiveCompact ? 1 : 2,
              maxLines: 3,
              style: const TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontSize: LayoutConstants.sshMonospaceFieldFontSize,
              ),
              decoration: const InputDecoration(
                labelText: ToolActionConstants.sshPrivateKeyPemFieldLabel,
                hintText: ToolActionConstants.sshPrivateKeyPemFieldHint,
                isDense: true,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildActionButtons(),
          ],
        );
      },
    );
  }
}
