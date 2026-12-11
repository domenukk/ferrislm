import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../../core/services/backend_service_provider.dart'
    show syncActiveWebGpuHubCredentials;
import '../../../core/services/secure_token_storage.dart';
import '../../settings/data/settings_config_error.dart';
import '../../settings/data/settings_config_gateway.dart';
import '../../settings/presentation/hf_mirror_settings.dart';

/// Stateful dialog that loads and saves Hugging Face mirror URL and bearer token
/// using both canonical `[hub]` configuration and [SecureTokenStorage].
class HfMirrorSettingsDialog extends ConsumerStatefulWidget {
  static const String defaultMirrorUrl = '';
  static const Key saveErrorTextKey = Key('hf_mirror_save_error_text');
  static const String _saveErrorPrefix =
      'Failed to save Hugging Face credentials: ';
  static const String _saveErrorDedupKey = 'hf-mirror-settings-save-error';

  final VoidCallback? onSaved;

  const HfMirrorSettingsDialog({super.key, this.onSaved});

  /// Displays [HfMirrorSettingsDialog] routed through [ModalGate].
  static Future<void> show(
    BuildContext context, {
    VoidCallback? onSaved,
  }) {
    return ModalGate.show<void>(
      context: context,
      builder: (BuildContext ctx) => HfMirrorSettingsDialog(onSaved: onSaved),
    );
  }

  @override
  ConsumerState<HfMirrorSettingsDialog> createState() =>
      _HfMirrorSettingsDialogState();
}

class _HfMirrorSettingsDialogState
    extends ConsumerState<HfMirrorSettingsDialog> {
  bool _isLoaded = false;
  bool _isSaving = false;
  String _mirrorUrl = HfMirrorSettingsDialog.defaultMirrorUrl;
  String _bearerToken = '';
  int _maxParallelFiles = ConfigHubSectionDto.defaultMaxParallelFiles;
  String? _saveError;

  @override
  void initState() {
    super.initState();
    unawaited(_loadSettings());
  }

  Future<void> _loadSettings() async {
    final storage = ref.read(secureTokenStorageProvider);
    final SettingsConfigGateway gateway =
        ref.read(settingsConfigGatewayProvider);
    String? savedUrl;
    String? savedToken;
    String? hubEndpoint;
    int parallelFiles = _maxParallelFiles;
    try {
      savedUrl = await storage.readHfMirrorUrl();
      savedToken = await storage.readHfBearerToken();
    } on Object catch (err, st) {
      debugPrint(
        '[HfMirrorSettingsDialog] failed to read SecureTokenStorage: $err\n$st',
      );
    }
    try {
      final snapshot = await gateway.snapshot();
      parallelFiles = snapshot.hub.maxParallelFiles;
      final String candidate = (snapshot.hub.endpoint ?? '').trim();
      if (candidate.isNotEmpty) {
        hubEndpoint = candidate;
      }
    } on Object catch (err) {
      debugPrint(
        '[HfMirrorSettingsDialog] config snapshot unavailable: $err',
      );
    }
    if (!mounted) return;
    final String? effectiveUrl = (hubEndpoint != null && hubEndpoint.isNotEmpty)
        ? hubEndpoint
        : savedUrl;
    setState(() {
      _maxParallelFiles = parallelFiles;
      _mirrorUrl = (effectiveUrl != null && effectiveUrl.isNotEmpty)
          ? effectiveUrl
          : HfMirrorSettingsDialog.defaultMirrorUrl;
      _bearerToken = savedToken ?? '';
      _isLoaded = true;
    });
  }

  Future<void> _save() async {
    if (_isSaving) {
      return;
    }
    final storage = ref.read(secureTokenStorageProvider);
    final SettingsConfigGateway gateway =
        ref.read(settingsConfigGatewayProvider);
    final trimmedUrl = _mirrorUrl.trim();
    final trimmedToken = _bearerToken.trim();
    final HubSettingsPatch hubPatch = SettingsHubPatch.hubSettings(
      endpoint: trimmedUrl,
      maxParallelFiles: _maxParallelFiles,
      token: trimmedToken,
    );
    try {
      hubPatch.validate();
    } on ArgumentError catch (err) {
      final String message = err.message?.toString() ?? err.toString();
      setState(() {
        _saveError = message;
      });
      return;
    }

    setState(() {
      _isSaving = true;
      _saveError = null;
    });

    try {
      if (trimmedUrl.isEmpty) {
        await storage.deleteHfMirrorUrl();
      } else {
        await storage.writeHfMirrorUrl(trimmedUrl);
      }

      if (trimmedToken.isEmpty) {
        await storage.deleteHfBearerToken();
      } else {
        await storage.writeHfBearerToken(trimmedToken);
      }

      try {
        await gateway.applyPatch(hubPatch);
      } on ConfigStoreUnavailable catch (err) {
        debugPrint(
          '[HfMirrorSettingsDialog] HubSettingsPatch store unavailable: $err',
        );
      }

      if (!mounted) {
        return;
      }

      syncActiveWebGpuHubCredentials(
        ref,
        endpoint: trimmedUrl,
        hfToken: trimmedToken,
      );

      widget.onSaved?.call();

      if (mounted) {
        Navigator.of(context).pop();
      }
    } on Object catch (err, st) {
      debugPrint(
        '[HfMirrorSettingsDialog] failed to write SecureTokenStorage: $err\n$st',
      );
      if (mounted) {
        final String message = '${HfMirrorSettingsDialog._saveErrorPrefix}$err';
        setState(() {
          _saveError = message;
        });
        NotificationCoordinator.notifyFromSnackBar(
          context,
          SnackBar(content: Text(message)),
          dedupKey: HfMirrorSettingsDialog._saveErrorDedupKey,
          severity: NoticeSeverity.error,
        );
      }
    } finally {
      if (mounted) {
        setState(() {
          _isSaving = false;
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    if (!_isLoaded) {
      return const Center(
        key: Key(ToolActionConstants.hfMirrorDialogLoadingKey),
        child: CircularProgressIndicator(),
      );
    }

    return CallbackShortcuts(
      bindings: <ShortcutActivator, VoidCallback>{
        const SingleActivator(LogicalKeyboardKey.escape): () =>
            Navigator.of(context).pop(),
      },
      child: Dialog(
        backgroundColor: Colors.transparent,
        insetPadding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingLarge,
        ),
        child: ConstrainedBox(
          constraints: const BoxConstraints(
            maxWidth: LayoutConstants.hfMirrorDialogMaxWidth,
          ),
          child: HfMirrorSettings(
            mirrorUrl: _mirrorUrl,
            bearerToken: _bearerToken,
            errorMessage: _saveError,
            errorKey: HfMirrorSettingsDialog.saveErrorTextKey,
            onUrlChanged: (url) {
              _mirrorUrl = url;
              if (_saveError != null) {
                setState(() {
                  _saveError = null;
                });
              }
            },
            onTokenChanged: (tok) {
              _bearerToken = tok;
              if (_saveError != null) {
                setState(() {
                  _saveError = null;
                });
              }
            },
            onClose: () => Navigator.of(context).pop(),
            onSave: () => unawaited(_save()),
          ),
        ),
      ),
    );
  }
}
