import 'dart:async';

import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/agent_settings_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../models/agent_config.dart';
import '../providers/agent_config_provider.dart';
import 'policy_settings_screen.dart';

/// Centralized layout and string constants for [SecurityPermissionsScreen].
abstract final class SecurityPermissionsScreenConstants {
  static const double compactTitleFontSize = 15.0;
  static const double actionIconSize = 15.0;
  static const double listTileHorizontalPadding = 4.0;
  static const String directoryWildcardSuffix = '/*';
}

/// Interactive security, sandbox policy, and agent.toml allowlists configuration screen.
class SecurityPermissionsScreen extends ConsumerStatefulWidget {
  const SecurityPermissionsScreen({super.key});

  static const Key openPolicyButtonKey =
      Key(AgentSettingsConstants.securityOpenPolicyButtonKey);
  static const Key saveConfigButtonKey =
      Key(AgentSettingsConstants.securitySaveConfigButtonKey);
  static const Key filesystemCardKey =
      Key(AgentSettingsConstants.filesystemAllowlistCardKey);
  static const Key shellCardKey =
      Key(AgentSettingsConstants.shellAllowlistCardKey);
  static const Key networkCardKey =
      Key(AgentSettingsConstants.networkSecurityCardKey);
  static const Key denylistCardKey =
      Key(AgentSettingsConstants.hardDenylistCardKey);
  static const Key addDirectoryButtonKey =
      Key(AgentSettingsConstants.addAllowedDirectoryButtonKey);
  static const Key addFileButtonKey =
      Key(AgentSettingsConstants.addAllowedFileButtonKey);
  static const Key addShellPatternButtonKey =
      Key(AgentSettingsConstants.addShellPatternButtonKey);
  static const Key shellToggleSwitchKey =
      Key(AgentSettingsConstants.shellToggleSwitchKey);
  static const Key lanAccessSwitchKey =
      Key(AgentSettingsConstants.lanAccessSwitchKey);

  static Key removeFileKey(String path) =>
      Key(AgentSettingsConstants.removeAllowlistFileButtonKey(path));
  static Key removeDirectoryKey(String dir) =>
      Key(AgentSettingsConstants.removeAllowlistDirectoryButtonKey(dir));
  static Key removeShellPatternKey(String pat) =>
      Key(AgentSettingsConstants.removeShellPatternButtonKey(pat));
  static Key denylistChipKey(String path) =>
      Key(AgentSettingsConstants.denylistChipKey(path));

  @override
  ConsumerState<SecurityPermissionsScreen> createState() =>
      _SecurityPermissionsScreenState();
}

class _SecurityPermissionsScreenState
    extends ConsumerState<SecurityPermissionsScreen> {
  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final agentState = ref.watch(agentConfigProvider);
    final notifier = ref.read(agentConfigProvider.notifier);
    final config = agentState.config;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints viewportConstraints) {
        final double effectiveWidth = viewportConstraints.maxWidth.isFinite
            ? viewportConstraints.maxWidth
            : MediaQuery.sizeOf(context).width;
        final bool isPhone = effectiveWidth < LayoutConstants.phoneBreakpoint;

        return Scaffold(
          appBar: AppBar(
            title: Text(
              isPhone
                  ? AgentSettingsConstants.securityScreenCompactTitle
                  : AgentSettingsConstants.securityScreenTitle,
              style: isPhone
                  ? const TextStyle(
                      fontSize: SecurityPermissionsScreenConstants
                          .compactTitleFontSize,
                      fontWeight: FontWeight.w600,
                    )
                  : null,
            ),
            actions: <Widget>[
              TextButton.icon(
                key: SecurityPermissionsScreen.openPolicyButtonKey,
                style: TextButton.styleFrom(
                  visualDensity: VisualDensity.compact,
                  padding: const EdgeInsets.symmetric(
                    horizontal: LayoutConstants.spacingSmall,
                  ),
                ),
                icon: const Icon(
                  Icons.policy_outlined,
                  size: SecurityPermissionsScreenConstants.actionIconSize,
                ),
                label: Text(
                  isPhone
                      ? AgentSettingsConstants.securityOpenPolicyCompactLabel
                      : AgentSettingsConstants.securityOpenPolicyLabel,
                ),
                onPressed: () => Navigator.of(context).pushReplacement(
                  MaterialPageRoute<void>(
                    builder: (_) => const PolicySettingsScreen(),
                  ),
                ),
              ),
              if (!agentState.isSaved)
                TextButton.icon(
                  key: SecurityPermissionsScreen.saveConfigButtonKey,
                  style: TextButton.styleFrom(
                    visualDensity: VisualDensity.compact,
                    padding: const EdgeInsets.symmetric(
                      horizontal: LayoutConstants.spacingSmall,
                    ),
                  ),
                  icon: const Icon(
                    Icons.save_outlined,
                    size: SecurityPermissionsScreenConstants.actionIconSize,
                  ),
                  label: const Text(StringConstants.save),
                  onPressed: () {
                    notifier.saveConfig();
                    NotificationCoordinator.notifyFromSnackBar(
                      context,
                      const SnackBar(
                        content: Text(StringConstants.savedAgentToml),
                      ),
                    );
                  },
                ),
            ],
          ),
          body: ListView(
            padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
            children: <Widget>[
              _buildFilesystemAllowlistCard(theme, config),
              const SizedBox(height: LayoutConstants.spacingMedium),
              _buildShellAllowlistCard(theme, config, isPhone: isPhone),
              const SizedBox(height: LayoutConstants.spacingMedium),
              _buildNetworkSecurityCard(theme, config),
              const SizedBox(height: LayoutConstants.spacingMedium),
              _buildHardDenylistCard(theme, config),
            ],
          ),
        );
      },
    );
  }

  Widget _buildAllowlistItemTile({
    required IconData leadingIcon,
    required String titleText,
    required Key removeButtonKey,
    required VoidCallback onRemove,
  }) {
    return ListTile(
      dense: true,
      visualDensity: VisualDensity.compact,
      contentPadding: const EdgeInsets.symmetric(
        horizontal:
            SecurityPermissionsScreenConstants.listTileHorizontalPadding,
      ),
      horizontalTitleGap: LayoutConstants.spacingSmall,
      minLeadingWidth: LayoutConstants.iconSizeSmallMedium,
      leading: Icon(leadingIcon, size: LayoutConstants.iconSizeSmallMedium),
      title: Text(
        titleText,
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        style: const TextStyle(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontSize: LayoutConstants.fontSizeBodySmall,
        ),
      ),
      trailing: IconButton(
        key: removeButtonKey,
        style: IconButton.styleFrom(
          minimumSize: const Size.square(
            LayoutConstants.iconButtonCompactDimension,
          ),
          tapTargetSize: MaterialTapTargetSize.shrinkWrap,
          padding: const EdgeInsets.all(LayoutConstants.spacingTiny),
        ),
        icon: const Icon(
          Icons.delete_outline,
          size: LayoutConstants.iconSizeSmallMedium,
        ),
        onPressed: onRemove,
      ),
    );
  }

  Widget _buildFilesystemAllowlistCard(ThemeData theme, AgentConfig config) {
    final notifier = ref.read(agentConfigProvider.notifier);

    return Card(
      key: SecurityPermissionsScreen.filesystemCardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: <Widget>[
                Expanded(
                  child: Text(
                    AgentSettingsConstants.filesystemAllowlistTitle,
                    style: theme.textTheme.titleMedium?.copyWith(
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ),
                IconButton(
                  key: SecurityPermissionsScreen.addDirectoryButtonKey,
                  icon: const Icon(
                    Icons.create_new_folder_outlined,
                    size: LayoutConstants.iconSizeMedium,
                  ),
                  tooltip: AgentSettingsConstants.addAllowedDirectoryTooltip,
                  onPressed: () => _showAddPathDialog(isDir: true),
                ),
                IconButton(
                  key: SecurityPermissionsScreen.addFileButtonKey,
                  icon: const Icon(
                    Icons.add_circle_outline,
                    size: LayoutConstants.iconSizeMedium,
                  ),
                  tooltip: AgentSettingsConstants.addAllowedFileTooltip,
                  onPressed: () => _showAddPathDialog(isDir: false),
                ),
              ],
            ),
            if (config.allowlistFiles.isNotEmpty ||
                config.allowlistDirectories.isNotEmpty) ...<Widget>[
              const Text(
                AgentSettingsConstants.filesystemAllowlistSubtitle,
                style: TextStyle(fontSize: LayoutConstants.fontSizeBodySmall),
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
            ],
            if (config.allowlistFiles.isEmpty &&
                config.allowlistDirectories.isEmpty)
              Padding(
                padding: const EdgeInsets.symmetric(
                  vertical: LayoutConstants.spacingTiny,
                ),
                child: Text(
                  AgentSettingsConstants.filesystemAllowlistEmpty,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ),
            ...config.allowlistFiles.map(
              (f) => _buildAllowlistItemTile(
                leadingIcon: Icons.insert_drive_file_outlined,
                titleText: f,
                removeButtonKey: SecurityPermissionsScreen.removeFileKey(f),
                onRemove: () => notifier.removeAllowlistFile(f),
              ),
            ),
            ...config.allowlistDirectories.map(
              (d) => _buildAllowlistItemTile(
                leadingIcon: Icons.folder_outlined,
                titleText:
                    '$d${SecurityPermissionsScreenConstants.directoryWildcardSuffix}',
                removeButtonKey:
                    SecurityPermissionsScreen.removeDirectoryKey(d),
                onRemove: () => notifier.removeAllowlistDirectory(d),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildShellAllowlistCard(
    ThemeData theme,
    AgentConfig config, {
    required bool isPhone,
  }) {
    final notifier = ref.read(agentConfigProvider.notifier);
    final List<Widget> shellBodyChildren = <Widget>[
      SwitchListTile(
        key: SecurityPermissionsScreen.shellToggleSwitchKey,
        dense: true,
        contentPadding: EdgeInsets.zero,
        title: const Text(StringConstants.enableShellTool),
        value: config.shellEnabledOnDesktop,
        onChanged: notifier.toggleShellEnabled,
      ),
      if (config.shellCommandPatterns.isNotEmpty) const Divider(),
      ...config.shellCommandPatterns.map(
        (pat) => _buildAllowlistItemTile(
          leadingIcon: Icons.terminal_outlined,
          titleText: pat,
          removeButtonKey: SecurityPermissionsScreen.removeShellPatternKey(pat),
          onRemove: () => notifier.removeShellCommandPattern(pat),
        ),
      ),
    ];

    if (isPhone) {
      return Card(
        key: SecurityPermissionsScreen.shellCardKey,
        child: Theme(
          data: theme.copyWith(dividerColor: Colors.transparent),
          child: ExpansionTile(
            initiallyExpanded: false,
            tilePadding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingMedium,
            ),
            childrenPadding: const EdgeInsets.fromLTRB(
              LayoutConstants.spacingMedium,
              0.0,
              LayoutConstants.spacingMedium,
              LayoutConstants.spacingSmall,
            ),
            title: Text(
              AgentSettingsConstants.shellAllowlistTitle,
              style: theme.textTheme.titleSmall?.copyWith(
                fontWeight: FontWeight.bold,
              ),
            ),
            trailing: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                IconButton(
                  key: SecurityPermissionsScreen.addShellPatternButtonKey,
                  icon: const Icon(
                    Icons.add_circle_outline,
                    size: LayoutConstants.iconSizeMedium,
                  ),
                  tooltip: StringConstants.addShellPattern,
                  onPressed: _showAddShellPatternDialog,
                ),
                const Icon(Icons.expand_more_rounded),
              ],
            ),
            children: shellBodyChildren,
          ),
        ),
      );
    }

    return Card(
      key: SecurityPermissionsScreen.shellCardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: <Widget>[
                Expanded(
                  child: Text(
                    AgentSettingsConstants.shellAllowlistTitle,
                    style: theme.textTheme.titleMedium?.copyWith(
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ),
                IconButton(
                  key: SecurityPermissionsScreen.addShellPatternButtonKey,
                  icon: const Icon(
                    Icons.add_circle_outline,
                    size: LayoutConstants.iconSizeMedium,
                  ),
                  tooltip: StringConstants.addShellPattern,
                  onPressed: _showAddShellPatternDialog,
                ),
              ],
            ),
            ...shellBodyChildren,
          ],
        ),
      ),
    );
  }

  Widget _buildNetworkSecurityCard(ThemeData theme, AgentConfig config) {
    final notifier = ref.read(agentConfigProvider.notifier);

    return Card(
      key: SecurityPermissionsScreen.networkCardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              AgentSettingsConstants.networkSecurityTitle,
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.bold,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            SwitchListTile(
              key: SecurityPermissionsScreen.lanAccessSwitchKey,
              dense: true,
              contentPadding: EdgeInsets.zero,
              title: const Text(StringConstants.allowPrivateLan),
              subtitle: const Text(
                AgentSettingsConstants.networkSecuritySubtitle,
                style: TextStyle(fontSize: LayoutConstants.fontSizeCaption),
              ),
              value: config.allowLanAccess,
              onChanged: (val) => notifier.toggleLanAccess(val),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildHardDenylistCard(ThemeData theme, AgentConfig config) {
    return Card(
      key: SecurityPermissionsScreen.denylistCardKey,
      color: theme.colorScheme.surfaceContainerLow,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Row(
              children: <Widget>[
                Icon(
                  Icons.block_rounded,
                  size: LayoutConstants.iconSizeSmall,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Text(
                  AgentSettingsConstants.hardDenylistTitle,
                  style: theme.textTheme.titleSmall?.copyWith(
                    fontWeight: FontWeight.bold,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              AgentSettingsConstants.hardDenylistSubtitle,
              style: theme.textTheme.bodySmall?.copyWith(
                fontSize: LayoutConstants.fontSizeCaption,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Wrap(
              spacing: LayoutConstants.spacingFine,
              runSpacing: LayoutConstants.spacingTiny,
              children: config.denylistPaths.map((p) {
                return Chip(
                  key: SecurityPermissionsScreen.denylistChipKey(p),
                  label: Text(
                    p,
                    style: const TextStyle(
                      fontSize: LayoutConstants.fontSizeCaption,
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    ),
                  ),
                  padding: EdgeInsets.zero,
                  visualDensity: VisualDensity.compact,
                );
              }).toList(),
            ),
          ],
        ),
      ),
    );
  }

  void _showAddPathDialog({required bool isDir}) {
    final controller = TextEditingController();
    String? errorText;
    unawaited(
      ModalGate.show<void>(
        context: context,
        builder: (dialogCtx) => StatefulBuilder(
          builder: (context, setDialogState) => AlertDialog(
            title: Text(isDir
                ? AgentSettingsConstants.addDirectoryDialogTitle
                : AgentSettingsConstants.addFileDialogTitle),
            content: TextField(
              key: const Key(AgentSettingsConstants.addPathFieldKey),
              controller: controller,
              autofocus: true,
              decoration: InputDecoration(
                hintText: isDir
                    ? AgentSettingsConstants.addDirectoryHint
                    : AgentSettingsConstants.addFileHint,
                errorText: errorText,
              ),
              onChanged: (_) {
                if (errorText != null) {
                  setDialogState(() => errorText = null);
                }
              },
            ),
            actions: <Widget>[
              TextButton(
                key: const Key(AgentSettingsConstants.addPathCancelKey),
                onPressed: () => Navigator.of(dialogCtx).pop(),
                child: const Text(StringConstants.cancel),
              ),
              FilledButton(
                key: const Key(AgentSettingsConstants.addPathConfirmKey),
                onPressed: () {
                  final path = controller.text.trim();
                  if (path.isEmpty) {
                    setDialogState(
                      () =>
                          errorText = AgentSettingsConstants.pathRequiredError,
                    );
                    return;
                  }
                  if (isDir) {
                    ref
                        .read(agentConfigProvider.notifier)
                        .addAllowlistDirectory(path);
                  } else {
                    ref
                        .read(agentConfigProvider.notifier)
                        .addAllowlistFile(path);
                  }
                  Navigator.of(dialogCtx).pop();
                },
                child: const Text(StringConstants.add),
              ),
            ],
          ),
        ),
      ).whenComplete(controller.dispose),
    );
  }

  void _showAddShellPatternDialog() {
    final controller = TextEditingController();
    String? errorText;
    unawaited(
      ModalGate.show<void>(
        context: context,
        builder: (dialogCtx) => StatefulBuilder(
          builder: (context, setDialogState) => AlertDialog(
            title: const Text(StringConstants.addShellPattern),
            content: TextField(
              key: const Key(AgentSettingsConstants.addShellPatternFieldKey),
              controller: controller,
              autofocus: true,
              decoration: InputDecoration(
                hintText: StringConstants.shellPatternHint,
                errorText: errorText,
              ),
              onChanged: (_) {
                if (errorText != null) {
                  setDialogState(() => errorText = null);
                }
              },
            ),
            actions: <Widget>[
              TextButton(
                key: const Key(AgentSettingsConstants.addShellPatternCancelKey),
                onPressed: () => Navigator.of(dialogCtx).pop(),
                child: const Text(StringConstants.cancel),
              ),
              FilledButton(
                key:
                    const Key(AgentSettingsConstants.addShellPatternConfirmKey),
                onPressed: () {
                  final pat = controller.text.trim();
                  if (pat.isEmpty) {
                    setDialogState(
                      () => errorText =
                          AgentSettingsConstants.patternRequiredError,
                    );
                    return;
                  }
                  ref
                      .read(agentConfigProvider.notifier)
                      .addShellCommandPattern(pat);
                  Navigator.of(dialogCtx).pop();
                },
                child: const Text(StringConstants.addPattern),
              ),
            ],
          ),
        ),
      ).whenComplete(controller.dispose),
    );
  }
}
