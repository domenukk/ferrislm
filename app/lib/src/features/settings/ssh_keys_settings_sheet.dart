import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/constants/layout_constants.dart';
import '../../core/constants/tool_action_constants.dart';
import '../../core/notifications/modal_gate.dart';
import '../../core/services/native_file_dialog_service.dart';
import '../../core/services/ssh_key_vault_service.dart';
import '../project/providers/project_provider.dart';
import 'presentation/widgets/ssh_key_import_card.dart';
import 'presentation/widgets/ssh_saved_keys_card.dart';
import 'presentation/widgets/ssh_sheet_header.dart';
import 'presentation/widgets/ssh_workspace_clone_card.dart';

export 'presentation/widgets/ssh_key_import_card.dart';
export 'presentation/widgets/ssh_saved_keys_card.dart';
export 'presentation/widgets/ssh_sheet_header.dart';
export 'presentation/widgets/ssh_workspace_clone_card.dart';

/// Write-only SSH Key Vault & Jujutsu (`jj git clone`) / Git (`git clone`) settings sheet.
///
/// Users can:
/// 1. Select the SSH / HTTPS transport mode (`InProcessPureRustSsh`, `SystemSshBroker`,
///    or `HttpsSmartGitFallback` / `AutoPlatformDefault`).
/// 2. Import an OpenSSH or PKCS#8 private key (`id_ed25519` / `.pem`) via File Picker,
///    Clipboard Paste, or multiline text box.
/// 3. Generate a new `ssh-ed25519` keypair inside the write-only vault and copy its
///    public key (`ssh-ed25519 AAAAC3...`) to GitHub / GitLab.
/// 4. Clone an SSH (`git@github.com:owner/repo.git`) or HTTPS (`https://github.com/owner/repo.git`)
///    repository directly into the active workspace (`projectProvider`).
class SshKeysSettingsSheet extends ConsumerStatefulWidget {
  const SshKeysSettingsSheet({super.key});

  /// Opens the SSH Keys & Jujutsu Clone modal bottom sheet from any screen.
  static Future<void> showModal(BuildContext context) {
    return ModalGate.show<void>(
      context: context,
      builder: (BuildContext ctx) => DraggableScrollableSheet(
        expand: false,
        initialChildSize: 0.88,
        minChildSize: 0.55,
        maxChildSize: 0.96,
        builder: (BuildContext _, ScrollController controller) =>
            SingleChildScrollView(
          controller: controller,
          child: const SshKeysSettingsSheet(),
        ),
      ),
    );
  }

  @override
  ConsumerState<SshKeysSettingsSheet> createState() =>
      _SshKeysSettingsSheetState();
}

class _SshKeysSettingsSheetState extends ConsumerState<SshKeysSettingsSheet> {
  final TextEditingController _labelController = TextEditingController(
    text: 'GitHub Personal Key',
  );
  final TextEditingController _hostsController = TextEditingController(
    text: SshVaultConstants.defaultGitHubHost,
  );
  final TextEditingController _privateKeyController = TextEditingController();
  final TextEditingController _cloneUrlController = TextEditingController(
    text: 'git@github.com:domenukk/ferrislm.git',
  );

  String? _statusBannerText;
  bool _isErrorBanner = false;

  @override
  void dispose() {
    _labelController.dispose();
    _hostsController.dispose();
    _privateKeyController.clear();
    _privateKeyController.dispose();
    _cloneUrlController.dispose();
    super.dispose();
  }

  List<String> _parsedHosts() {
    return _hostsController.text
        .split(',')
        .map((String s) => s.trim())
        .where((String s) => s.isNotEmpty)
        .toList(growable: false);
  }

  Future<void> _handlePickKeyFile() async {
    try {
      final PickedPlatformFile? picked = await NativeFileDialogService.pickFile(
        dialogTitle: 'Select OpenSSH Private Key (id_ed25519 / .pem)',
      );
      if (picked == null) {
        return;
      }
      final Uint8List bytes = await picked.readAsBytes();
      if (bytes.isEmpty) {
        return;
      }
      final String pemText = utf8.decode(bytes, allowMalformed: true);
      if (!mounted) return;
      setState(() {
        _privateKeyController.text = pemText.trim();
        if (_labelController.text.trim().isEmpty && picked.name.isNotEmpty) {
          _labelController.text = picked.name;
        }
      });
    } on Exception catch (err) {
      if (!mounted) return;
      setState(() {
        _isErrorBanner = true;
        _statusBannerText = 'Failed reading key file: $err';
      });
    }
  }

  Future<void> _handlePasteKeyFromClipboard() async {
    final ClipboardData? data = await Clipboard.getData(Clipboard.kTextPlain);
    final String text = data?.text?.trim() ?? '';
    if (!mounted) return;
    if (text.isEmpty) {
      setState(() {
        _isErrorBanner = true;
        _statusBannerText = 'Clipboard is empty.';
      });
      return;
    }
    setState(() {
      _privateKeyController.text = text;
      _isErrorBanner = false;
      _statusBannerText =
          'Loaded private key PEM from clipboard. Tap "Import Private Key (Write-Only)" to seal it in the vault.';
    });
  }

  Future<void> _handleImportPrivateKey() async {
    final SshKeyVaultService vault = ref.read(sshKeyVaultServiceProvider);
    final SshVaultOperationOutcome outcome = await vault.importPrivateKey(
      label: _labelController.text,
      privateKeyPem: _privateKeyController.text,
      allowedHosts: _parsedHosts(),
    );

    if (!mounted) return;

    switch (outcome) {
      case SshVaultOperationSuccess(:final statusMessage):
        _privateKeyController.clear();
        setState(() {
          _isErrorBanner = false;
          _statusBannerText = statusMessage;
        });
      case SshVaultOperationFailure(:final reason):
        setState(() {
          _isErrorBanner = true;
          _statusBannerText = reason;
        });
    }
  }

  Future<void> _handleGenerateEd25519Key() async {
    final SshKeyVaultService vault = ref.read(sshKeyVaultServiceProvider);
    final SshVaultOperationOutcome outcome = await vault.generateEd25519Keypair(
      label: _labelController.text,
      allowedHosts: _parsedHosts(),
    );

    if (!mounted) return;

    switch (outcome) {
      case SshVaultOperationSuccess(:final statusMessage):
        setState(() {
          _isErrorBanner = false;
          _statusBannerText =
              '$statusMessage Copy the public key below to GitHub -> Settings -> SSH and GPG keys.';
        });
      case SshVaultOperationFailure(:final reason):
        setState(() {
          _isErrorBanner = true;
          _statusBannerText = reason;
        });
    }
  }

  void _handleCloneIntoWorkspace() {
    final SshKeyVaultService vault = ref.read(sshKeyVaultServiceProvider);
    final InAppGitCloneOutcome outcome;
    try {
      outcome = vault.executeInAppGitOrJjClone(
        _cloneUrlController.text,
      );
    } on SshCloneException catch (err) {
      final SshGitRemoteSpec? spec =
          SshGitRemoteSpec.tryParseSshOrHttps(_cloneUrlController.text);
      final bool isBrowserSocketUnsupported = kIsWeb &&
          (err.message.contains('operation not supported on this platform') ||
              err.message.startsWith('VFS error: I/O error'));
      setState(() {
        _isErrorBanner = true;
        _statusBannerText = isBrowserSocketUnsupported
            ? ToolActionConstants.sshCloneWebSocketBlockedText(
                spec?.host ?? 'remote host',
              )
            : err.message;
      });
      return;
    }

    if (outcome.succeeded) {
      final ProjectNotifier projectNotifier =
          ref.read(projectProvider.notifier);
      unawaited(
        projectNotifier.importClonedRepository(
          outcome.repoName,
          outcome.materializedFiles,
        ),
      );
    }

    setState(() {
      _isErrorBanner = !outcome.succeeded;
      _statusBannerText = outcome.statusMessage;
    });
  }

  Future<void> _copyPublicKey(SshKeyPublicDescriptor descriptor) async {
    await Clipboard.setData(ClipboardData(text: descriptor.publicKeyOpenSsh));
    if (!mounted) return;
    setState(() {
      _isErrorBanner = false;
      _statusBannerText =
          'Copied public key for "${descriptor.label}" (${descriptor.fingerprintSha256}) to clipboard.';
    });
  }

  Widget _buildTransportDropdown(SshKeyVaultService vault) {
    return DropdownButtonFormField<GitSshTransportMode>(
      key: const Key(ToolActionConstants.sshTransportModeSelectorKey),
      value: vault.configuredTransportMode,
      isExpanded: true,
      decoration: const InputDecoration(
        labelText: 'Git Transport',
        isDense: true,
      ),
      items: GitSshTransportMode.values.map((GitSshTransportMode mode) {
        final bool supported = mode != GitSshTransportMode.systemSshBroker ||
            GitSshTransportMode.isSystemSshSupportedOnPlatform;
        return DropdownMenuItem<GitSshTransportMode>(
          value: mode,
          enabled: supported,
          child: Text(
            supported
                ? mode.displayLabel
                : '${mode.displayLabel} (Desktop only)',
            overflow: TextOverflow.ellipsis,
          ),
        );
      }).toList(growable: false),
      onChanged: (GitSshTransportMode? selected) {
        if (selected != null) {
          vault.setTransportMode(selected);
        }
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final SshKeyVaultService vault = ref.watch(sshKeyVaultServiceProvider);
    final List<SshKeyPublicDescriptor> keys = vault.keys;
    final SshGitRemoteSpec? parsedCloneSpec =
        SshGitRemoteSpec.tryParseSshOrHttps(_cloneUrlController.text);
    final SshKeyPublicDescriptor? matchedKey =
        parsedCloneSpec != null && !parsedCloneSpec.isHttpsRemote
            ? vault.selectAuthorizedKeyForHost(parsedCloneSpec.host)
            : null;
    final ThemeData theme = Theme.of(context);
    final bool isCompact =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;

    return Material(
      key: const Key(ToolActionConstants.sshKeysSettingsSheetKey),
      color: theme.colorScheme.surfaceContainer,
      borderRadius: const BorderRadius.vertical(
        top: Radius.circular(LayoutConstants.radiusLarge),
      ),
      clipBehavior: Clip.antiAlias,
      child: Padding(
        padding: EdgeInsets.all(
          isCompact
              ? LayoutConstants.spacingLarge
              : LayoutConstants.spacingXLarge,
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            SshSheetHeader(
              statusBannerText: _statusBannerText,
              isErrorBanner: _isErrorBanner,
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            _buildTransportDropdown(vault),
            const Divider(height: LayoutConstants.spacingLarge),
            SshKeyImportCard(
              labelController: _labelController,
              hostsController: _hostsController,
              privateKeyController: _privateKeyController,
              onPickKeyFile: _handlePickKeyFile,
              onPasteKeyFromClipboard: _handlePasteKeyFromClipboard,
              onImportPrivateKey: _handleImportPrivateKey,
              onGenerateEd25519Key: _handleGenerateEd25519Key,
              isCompact: isCompact,
            ),
            const Divider(height: LayoutConstants.spacingLarge),
            SshSavedKeysCard(
              keys: keys,
              isCompact: isCompact,
              onCopyPublicKey: _copyPublicKey,
              onDeleteKey: vault.deleteKey,
            ),
            const Divider(height: LayoutConstants.spacingLarge),
            SshWorkspaceCloneCard(
              cloneUrlController: _cloneUrlController,
              parsedCloneSpec: parsedCloneSpec,
              matchedKey: matchedKey,
              effectiveTransportMode: vault.effectiveTransportMode,
              onUrlChanged: (_) => setState(() {}),
              onClone: _handleCloneIntoWorkspace,
              isCompact: isCompact,
            ),
          ],
        ),
      ),
    );
  }
}
