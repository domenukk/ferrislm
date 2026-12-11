import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/services/ssh_key_vault_service.dart';

/// Renders the list of saved public SSH keys in the write-only vault.
///
/// Each key entry exposes its label, algorithm, SHA-256 fingerprint, allowed hosts,
/// 1-tap public key clipboard copy action, and key deletion.
class SshSavedKeysCard extends StatelessWidget {
  final List<SshKeyPublicDescriptor> keys;
  final bool isCompact;
  final ValueChanged<SshKeyPublicDescriptor> onCopyPublicKey;
  final ValueChanged<String> onDeleteKey;

  const SshSavedKeysCard({
    super.key,
    required this.keys,
    required this.onCopyPublicKey,
    required this.onDeleteKey,
    this.isCompact = false,
  });

  Widget _buildKeyRow(
    BuildContext context,
    ThemeData theme,
    SshKeyPublicDescriptor item,
    bool effectiveCompact,
  ) {
    final String algoLabel = item.algorithm.displayLabel.split(' (').first;
    final Widget titleText = Text(
      ToolActionConstants.sshSavedKeyRowTitle(item.label, algoLabel),
      style: theme.textTheme.bodyMedium?.copyWith(
        fontWeight: FontWeight.w500,
      ),
    );
    final Widget metaText = Text(
      ToolActionConstants.sshSavedKeyRowMeta(
        item.fingerprintSha256,
        item.allowedHosts,
      ),
      style: theme.textTheme.bodySmall?.copyWith(
        fontFamily: ThemeConstants.monospaceFontFamily,
        fontSize: LayoutConstants.sshFingerprintFontSize,
        color: theme.colorScheme.onSurfaceVariant,
      ),
      maxLines: effectiveCompact ? 2 : 1,
      overflow: TextOverflow.ellipsis,
    );
    final Widget copyButton = TextButton.icon(
      key: Key('${ToolActionConstants.sshCopyPubkeyPrefix}${item.keyId}'),
      style: TextButton.styleFrom(
        visualDensity: VisualDensity.compact,
      ),
      onPressed: () => onCopyPublicKey(item),
      icon: const Icon(
        Icons.copy,
        size: LayoutConstants.iconSizeSmall,
      ),
      label: Text(
        effectiveCompact
            ? ToolActionConstants.sshCopyPublicKeyCompactAction
            : ToolActionConstants.sshCopyPublicKeyAction,
      ),
    );
    final Widget deleteButton = IconButton(
      key: Key('${ToolActionConstants.sshDeleteKeyPrefix}${item.keyId}'),
      visualDensity: VisualDensity.compact,
      tooltip: ToolActionConstants.sshRemoveKeyTooltip,
      onPressed: () => onDeleteKey(item.keyId),
      icon: const Icon(
        Icons.delete_outline,
        size: LayoutConstants.iconSizeSmallMedium,
      ),
    );

    if (effectiveCompact) {
      return Padding(
        padding: const EdgeInsets.symmetric(
          vertical: LayoutConstants.spacingTiny,
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Row(
              children: <Widget>[
                Expanded(child: titleText),
                copyButton,
                deleteButton,
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingMicro),
            metaText,
          ],
        ),
      );
    }

    return Padding(
      padding: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingTiny,
      ),
      child: Row(
        children: <Widget>[
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                titleText,
                metaText,
              ],
            ),
          ),
          copyButton,
          deleteButton,
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool effectiveCompact = isCompact ||
            constraints.maxWidth < LayoutConstants.sshCompactCardBreakpoint;

        return Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Text(
              ToolActionConstants.sshSavedKeysHeader(keys.length),
              style: theme.textTheme.titleSmall,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            if (keys.isEmpty)
              Text(
                ToolActionConstants.sshNoKeysSavedNotice,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              )
            else
              for (final SshKeyPublicDescriptor item in keys)
                _buildKeyRow(context, theme, item, effectiveCompact),
          ],
        );
      },
    );
  }
}
