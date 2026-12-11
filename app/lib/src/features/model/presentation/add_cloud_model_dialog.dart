import 'dart:async';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/services/remote_endpoint_probe.dart';
import 'cloud_tier_controls.dart';
import 'widgets/onboarding_svg_icons.dart';

/// Modal dialog to add a Cloud/Remote Catalogue Model (`Google`, `Anthropic`, `OpenAI`, `Mistral`, `OpenRouter`, `flm-serve`, `Custom`) (`L116.D.1`).
class AddCloudModelDialog extends ConsumerStatefulWidget {
  const AddCloudModelDialog({super.key});

  static const String toggleObscureApiKeyButtonKey =
      'add_cloud_model_toggle_obscure_api_key_button';
  static const String _envReferencePrefix = 'env:';

  /// Returns `true` when [rawKey] is a non-secret environment variable reference (`env:VAR_NAME`).
  static bool isEnvVarKeyReference(String rawKey) {
    final String trimmed = rawKey.trimLeft();
    return trimmed.length > _envReferencePrefix.length &&
        trimmed.toLowerCase().startsWith(_envReferencePrefix);
  }

  /// Displays [AddCloudModelDialog] routed through [ModalGate].
  static Future<void> show(BuildContext context) {
    return ModalGate.show<void>(
      context: context,
      builder: (BuildContext ctx) => const AddCloudModelDialog(),
    );
  }

  @override
  ConsumerState<AddCloudModelDialog> createState() =>
      _AddCloudModelDialogState();
}

class _AddCloudModelDialogState extends ConsumerState<AddCloudModelDialog> {
  CloudProviderPresetOption _preset = CloudProviderPresetOption.google;
  late final TextEditingController _modelIdController;
  late final TextEditingController _endpointController;
  late final TextEditingController _apiKeyController;
  late final TextEditingController _displayNameController;
  ModelTierSlotOption _assignTier = ModelTierSlotOption.smallCloud;
  bool _obscureApiKey = true;
  bool _isProbing = false;
  bool _isSubmitting = false;
  String? _submitErrorMessage;

  static const String _modelIdHintText = 'Enter provider model ID';
  static const String _customEndpointHintText =
      'https://your-endpoint.example.com/v1';
  static const String _vaultApiKeyHintText = 'API key (encrypted in vault)';
  static const String _webSessionApiKeyHintText =
      'API key (session memory only — cleared on page reload)';
  static const String _desktopApiKeyHintText = 'API key or env:API_KEY';
  static const String _apiKeyLabelVaultOnly = 'API Key';
  static const String _apiKeyLabelDesktop = 'API Key (vault or env:VAR)';
  static const String _showApiKeyTooltip = 'Show API key';
  static const String _hideApiKeyTooltip = 'Hide API key';
  static const double _inputFillAlpha = 0.45;
  static const double _toggleIconSize = 18.0;
  static const double _dialogMaxWidth = 460.0;

  InputDecoration _tonalInputDecoration(
    ThemeData theme, {
    required String labelText,
    String? hintText,
    String? helperText,
    int? helperMaxLines,
    Widget? suffixIcon,
  }) {
    final OutlineInputBorder borderless = OutlineInputBorder(
      borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      borderSide: BorderSide.none,
    );
    return InputDecoration(
      labelText: labelText,
      hintText: hintText,
      helperText: helperText,
      helperMaxLines: helperMaxLines,
      suffixIcon: suffixIcon,
      filled: true,
      fillColor: theme.colorScheme.surfaceContainerHighest.withValues(
        alpha: _inputFillAlpha,
      ),
      border: borderless,
      enabledBorder: borderless,
      focusedBorder: borderless,
      isDense: true,
    );
  }

  @override
  void initState() {
    super.initState();
    _modelIdController = TextEditingController();
    _endpointController =
        TextEditingController(text: _preset.defaultEndpointUrl);
    _apiKeyController = TextEditingController();
    _displayNameController = TextEditingController();
  }

  @override
  void dispose() {
    _modelIdController.dispose();
    _endpointController.dispose();
    _apiKeyController.dispose();
    _displayNameController.dispose();
    super.dispose();
  }

  String get _effectiveRemoteModelId => _modelIdController.text.trim();

  String get _effectiveEndpointUrl {
    final String typed = _endpointController.text.trim();
    if (_preset == CloudProviderPresetOption.custom) {
      return typed;
    }
    return typed.isNotEmpty ? typed : _preset.defaultEndpointUrl.trim();
  }

  bool get _hasValidEndpoint {
    final String typed = _endpointController.text.trim();
    final String candidate = _preset == CloudProviderPresetOption.custom
        ? typed
        : (typed.isEmpty ? _preset.defaultEndpointUrl : typed);
    return RemoteEndpointProbe.isSafeRemoteEndpointUrl(
      candidate,
      requireTlsUnlessLoopback: true,
    );
  }

  bool get _canSubmitOrProbe =>
      _effectiveRemoteModelId.isNotEmpty && _hasValidEndpoint;

  Widget _buildPresetDropdown(ThemeData theme) {
    return DropdownButtonFormField<CloudProviderPresetOption>(
      key: const Key('add_cloud_model_preset_dropdown'),
      isExpanded: true,
      initialValue: _preset,
      decoration: _tonalInputDecoration(
        theme,
        labelText: 'Provider Preset',
      ),
      items: CloudProviderPresetOption.values
          .map(
            (p) => DropdownMenuItem<CloudProviderPresetOption>(
              value: p,
              child: Text(
                p.label,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
              ),
            ),
          )
          .toList(growable: false),
      onChanged: (next) {
        if (next == null) return;
        setState(() {
          _preset = next;
          _endpointController.text = next.defaultEndpointUrl;
          _submitErrorMessage = null;
        });
      },
    );
  }

  Widget _buildTierDropdown(ThemeData theme) {
    return DropdownButtonFormField<ModelTierSlotOption>(
      key: const Key('add_cloud_model_tier_dropdown'),
      isExpanded: true,
      initialValue: _assignTier,
      decoration: _tonalInputDecoration(
        theme,
        labelText: 'Assign Active Cloud Tier',
        helperText: _assignTier.bestFor,
        helperMaxLines: 2,
      ),
      items: const <ModelTierSlotOption>[
        ModelTierSlotOption.smallCloud,
        ModelTierSlotOption.largeCloud,
      ]
          .map(
            (slot) => DropdownMenuItem<ModelTierSlotOption>(
              value: slot,
              child: Text(
                slot.label,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
              ),
            ),
          )
          .toList(growable: false),
      onChanged: (slot) {
        if (slot != null) {
          setState(() => _assignTier = slot);
        }
      },
    );
  }

  Widget _buildFormFields(BuildContext context, String? probeSummary) {
    final ThemeData theme = Theme.of(context);
    final String fallbackPreview = _preset.fallbackDisplayName(
      _endpointController.text,
      _effectiveRemoteModelId,
    );
    final bool isApiKeyObscured = _obscureApiKey &&
        !AddCloudModelDialog.isEnvVarKeyReference(_apiKeyController.text);
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        _buildPresetDropdown(theme),
        const SizedBox(height: LayoutConstants.spacingMedium),
        TextField(
          key: const Key('add_cloud_model_id_field'),
          controller: _modelIdController,
          decoration: _tonalInputDecoration(
            theme,
            labelText: 'Remote Model ID',
            hintText: _modelIdHintText,
          ),
          onChanged: (_) => setState(() => _submitErrorMessage = null),
        ),
        const SizedBox(height: LayoutConstants.spacingMedium),
        TextField(
          key: const Key('add_cloud_model_endpoint_field'),
          controller: _endpointController,
          decoration: _tonalInputDecoration(
            theme,
            labelText: 'Endpoint URL',
            hintText: _preset == CloudProviderPresetOption.custom
                ? _customEndpointHintText
                : _preset.defaultEndpointUrl,
          ),
          onChanged: (_) => setState(() => _submitErrorMessage = null),
        ),
        const SizedBox(height: LayoutConstants.spacingMedium),
        TextField(
          key: const Key('add_cloud_model_api_key_field'),
          controller: _apiKeyController,
          obscureText: isApiKeyObscured,
          enableSuggestions: false,
          autocorrect: false,
          onChanged: (_) => setState(() => _submitErrorMessage = null),
          decoration: _tonalInputDecoration(
            theme,
            labelText: (kIsWeb ||
                    theme.platform == TargetPlatform.android ||
                    theme.platform == TargetPlatform.iOS)
                ? _apiKeyLabelVaultOnly
                : _apiKeyLabelDesktop,
            hintText: kIsWeb
                ? _webSessionApiKeyHintText
                : (theme.platform == TargetPlatform.android ||
                        theme.platform == TargetPlatform.iOS)
                    ? _vaultApiKeyHintText
                    : _desktopApiKeyHintText,
            suffixIcon: IconButton(
              key: const Key(AddCloudModelDialog.toggleObscureApiKeyButtonKey),
              icon: OnboardingSvgIcon(
                glyph: isApiKeyObscured
                    ? OnboardingSvgGlyph.visionEye
                    : OnboardingSvgGlyph.eyeOff,
                fallbackIcon: isApiKeyObscured
                    ? Icons.visibility_outlined
                    : Icons.visibility_off_outlined,
                size: _toggleIconSize,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              tooltip:
                  isApiKeyObscured ? _showApiKeyTooltip : _hideApiKeyTooltip,
              onPressed: () => setState(() => _obscureApiKey = !_obscureApiKey),
            ),
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingMedium),
        TextField(
          key: const Key('add_cloud_model_display_name_field'),
          controller: _displayNameController,
          decoration: _tonalInputDecoration(
            theme,
            labelText: 'Display Name (optional)',
            hintText: fallbackPreview,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingMedium),
        _buildTierDropdown(theme),
        if (_submitErrorMessage != null) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          Text(
            _submitErrorMessage!,
            key: const Key('add_cloud_model_error_summary'),
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.error,
            ),
          ),
        ] else if (probeSummary != null) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          Text(
            probeSummary,
            key: const Key('add_cloud_model_probe_summary'),
            style: theme.textTheme.bodySmall,
          ),
        ],
      ],
    );
  }

  Future<void> _handleProbe(UnifiedTierCatalogueNotifier notifier) async {
    if (_isProbing || _isSubmitting || !_canSubmitOrProbe) {
      return;
    }
    setState(() {
      _isProbing = true;
      _submitErrorMessage = null;
    });
    try {
      await notifier.probeRemoteModelEndpoint(
        preset: _preset,
        endpointUrl: _effectiveEndpointUrl,
        remoteModelId: _effectiveRemoteModelId,
        apiKey: _apiKeyController.text,
        customDisplayName: _displayNameController.text,
      );
    } on Object catch (err, stackTrace) {
      debugPrint('[AddCloudModelDialog] Probe failed: $err\n$stackTrace');
      if (mounted) {
        setState(() {
          _submitErrorMessage = err.toString();
        });
      }
    } finally {
      if (mounted) {
        setState(() {
          _isProbing = false;
        });
      }
    }
  }

  Future<void> _handleSubmit(
    BuildContext context,
    UnifiedTierCatalogueNotifier notifier,
  ) async {
    if (_isSubmitting || _isProbing || !_canSubmitOrProbe) {
      return;
    }
    setState(() {
      _isSubmitting = true;
      _submitErrorMessage = null;
    });
    try {
      await notifier.addRemoteCatalogueModel(
        preset: _preset,
        remoteModelId: _effectiveRemoteModelId,
        endpointUrl: _effectiveEndpointUrl,
        apiKey: _apiKeyController.text,
        displayName: _displayNameController.text,
        assignActiveTier: _assignTier,
      );
      if (context.mounted) {
        Navigator.of(context).pop();
      }
    } on Object catch (err, stackTrace) {
      debugPrint('[AddCloudModelDialog] Add model failed: $err\n$stackTrace');
      if (mounted) {
        setState(() {
          _submitErrorMessage = err.toString();
        });
      }
    } finally {
      if (mounted) {
        setState(() {
          _isSubmitting = false;
        });
      }
    }
  }

  List<Widget> _buildActions(
    BuildContext context,
    UnifiedTierCatalogueNotifier notifier,
  ) {
    final bool canProceed = _canSubmitOrProbe;
    return <Widget>[
      TextButton(
        key: const Key('add_cloud_model_cancel_button'),
        onPressed: _isSubmitting ? null : () => Navigator.of(context).pop(),
        child: const Text('Cancel'),
      ),
      TextButton(
        key: const Key('add_cloud_model_probe_button'),
        onPressed: (_isProbing || _isSubmitting || !canProceed)
            ? null
            : () => unawaited(_handleProbe(notifier)),
        child: const Text('Probe'),
      ),
      FilledButton(
        key: const Key('add_cloud_model_submit_button'),
        onPressed: (_isSubmitting || _isProbing || !canProceed)
            ? null
            : () => unawaited(_handleSubmit(context, notifier)),
        child: const Text('Add Model'),
      ),
    ];
  }

  @override
  Widget build(BuildContext context) {
    final notifier = ref.read(unifiedTierCatalogueProvider.notifier);
    final probeSummary = ref.watch(
      unifiedTierCatalogueProvider.select((s) => s.lastProbeSummary),
    );

    return AlertDialog(
      key: const Key('add_cloud_model_modal'),
      insetPadding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingLarge,
      ),
      title: Text(
        'Add Cloud Model',
        style: Theme.of(context).textTheme.titleMedium?.copyWith(
              fontWeight: FontWeight.w700,
            ),
      ),
      content: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: _dialogMaxWidth),
        child: SingleChildScrollView(
          child: _buildFormFields(context, probeSummary),
        ),
      ),
      actionsOverflowDirection: VerticalDirection.up,
      actions: _buildActions(context, notifier),
    );
  }
}
