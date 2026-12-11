import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/services/ssh_key_vault_service.dart';

/// Workspace repository cloning section for [SshKeysSettingsSheet].
///
/// Supports SSH (`git@github.com:owner/repo.git`) and HTTPS (`https://github.com/owner/repo.git`)
/// remote URLs, inspects key authorization for the target host, and executes in-app
/// clone directly into the workspace.
class SshWorkspaceCloneCard extends StatelessWidget {
  final TextEditingController cloneUrlController;
  final SshGitRemoteSpec? parsedCloneSpec;
  final SshKeyPublicDescriptor? matchedKey;
  final GitSshTransportMode effectiveTransportMode;
  final ValueChanged<String> onUrlChanged;
  final VoidCallback onClone;
  final bool isCompact;

  const SshWorkspaceCloneCard({
    super.key,
    required this.cloneUrlController,
    required this.parsedCloneSpec,
    required this.matchedKey,
    required this.effectiveTransportMode,
    required this.onUrlChanged,
    required this.onClone,
    this.isCompact = false,
  });

  String _buildReadinessText() {
    final SshGitRemoteSpec? spec = parsedCloneSpec;
    if (spec == null) {
      return ToolActionConstants.sshCloneEnterValidUrlHint;
    }
    if (spec.isHttpsRemote) {
      return ToolActionConstants.sshCloneReadyHttpsText(
        spec.displayRepoName,
        spec.canonicalHttpsUri,
      );
    }
    if (kIsWeb) {
      return ToolActionConstants.sshCloneWebSshHintText(
        spec.displayRepoName,
        spec.host,
      );
    }
    if (matchedKey != null) {
      return ToolActionConstants.sshCloneReadySshText(
        spec.displayRepoName,
        effectiveTransportMode.displayLabel,
        matchedKey!.label,
        matchedKey!.fingerprintSha256,
      );
    }
    return ToolActionConstants.sshCloneNoMatchingKeyText(spec.host);
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    final Widget urlField = TextField(
      key: const Key(ToolActionConstants.sshCloneUrlPreviewFieldKey),
      controller: cloneUrlController,
      onChanged: onUrlChanged,
      style: const TextStyle(
        fontFamily: ThemeConstants.monospaceFontFamily,
        fontSize: LayoutConstants.sshMonospaceFieldFontSize,
      ),
      decoration: const InputDecoration(
        labelText: ToolActionConstants.sshCloneRemoteUrlFieldLabel,
        hintText: ToolActionConstants.sshCloneRemoteUrlFieldHint,
        isDense: true,
      ),
    );

    final Widget cloneButton = FilledButton.icon(
      key: const Key(ToolActionConstants.sshExecuteCloneButtonKey),
      style: FilledButton.styleFrom(
        visualDensity: VisualDensity.compact,
      ),
      onPressed: onClone,
      icon: const Icon(
        Icons.download_outlined,
        size: LayoutConstants.iconSizeSmall,
      ),
      label: const Text(ToolActionConstants.sshCloneRepositoryAction),
    );

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool effectiveCompact = isCompact ||
            constraints.maxWidth < LayoutConstants.sshCompactCardBreakpoint;

        return Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Text(
              ToolActionConstants.sshCloneSectionTitle,
              style: theme.textTheme.titleSmall,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            if (effectiveCompact) ...<Widget>[
              urlField,
              const SizedBox(height: LayoutConstants.spacingSmall),
              SizedBox(
                width: double.infinity,
                child: cloneButton,
              ),
            ] else
              Row(
                children: <Widget>[
                  Expanded(child: urlField),
                  const SizedBox(width: LayoutConstants.spacingCompact),
                  cloneButton,
                ],
              ),
            const SizedBox(height: LayoutConstants.spacingExtraSmall),
            Text(
              _buildReadinessText(),
              key: const Key(ToolActionConstants.sshCloneReadinessLabelKey),
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ],
        );
      },
    );
  }
}
