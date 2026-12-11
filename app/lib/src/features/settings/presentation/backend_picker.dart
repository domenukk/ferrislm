import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/platform/web_adapter.dart';
import '../../../core/utils/platform_utils.dart';
import '../../model/presentation/cloud_tier_models.dart'
    show CloudProviderPresetOption;

/// Strongly-typed enhanced enum representing inference execution target modes.
enum InferenceBackendMode {
  localOnDevice(
    wireName: 'local',
    displayName: 'On-Device (Local)',
    compactDisplayName: StringConstants.backendLocalCompact,
    icon: Icons.memory_rounded,
    tooltip: StringConstants.backendLocalTooltip,
  ),
  webGpuBrowser(
    wireName: 'webgpu_browser',
    displayName: 'WebGPU (Browser)',
    compactDisplayName: StringConstants.backendWebGpuCompact,
    icon: Icons.public_rounded,
    tooltip:
        'Execute locally in-browser via WebGPU compute and local browser cache streaming',
  ),
  remoteServer(
    wireName: 'remote',
    displayName: 'Remote API / Cloud (Gemini, OpenAI, ferrisLM Server)',
    compactDisplayName: StringConstants.backendRemoteCompact,
    icon: Icons.cloud_sync_rounded,
    tooltip:
        'Connect to Google Gemini API, OpenAI-compatible API, or remote ferrisLM Server',
  );

  const InferenceBackendMode({
    required this.wireName,
    required this.displayName,
    required this.compactDisplayName,
    required this.icon,
    required this.tooltip,
  });

  final String wireName;
  final String displayName;
  final String compactDisplayName;
  final IconData icon;
  final String tooltip;

  bool get isRemote => this == InferenceBackendMode.remoteServer;

  bool get isWebGpu => this == InferenceBackendMode.webGpuBrowser;

  /// Returns `true` when [routingBackendId] targets any configured `[[backends.remote]]` entry
  /// (`"remote"`, `"gemini"`, `"openai"`, `"anthropic"`, `"corp"`, or custom IDs) rather than
  /// `"local"` or `"webgpu_browser"`.
  static bool isRemoteRoutingTarget(String routingBackendId) {
    final String normalized = routingBackendId.trim().toLowerCase();
    if (normalized.isEmpty) {
      return false;
    }
    return normalized != InferenceBackendMode.localOnDevice.wireName &&
        normalized != InferenceBackendMode.webGpuBrowser.wireName;
  }

  /// Returns the valid backend modes for the active host environment.
  ///
  /// On native platforms (Linux, macOS, Windows, Android, iOS), in-browser WebGPU is physically
  /// unavailable and hidden. On web, native Vulkan/CPU is unavailable and hidden.
  static List<InferenceBackendMode> availableModes({required bool isWeb}) =>
      isWeb
          ? const <InferenceBackendMode>[
              InferenceBackendMode.webGpuBrowser,
              InferenceBackendMode.remoteServer,
            ]
          : const <InferenceBackendMode>[
              InferenceBackendMode.localOnDevice,
              InferenceBackendMode.remoteServer,
            ];

  static InferenceBackendMode fromBool({
    required bool isRemote,
    bool isWeb = false,
  }) {
    if (isRemote) {
      return InferenceBackendMode.remoteServer;
    }
    return isWeb
        ? InferenceBackendMode.webGpuBrowser
        : InferenceBackendMode.localOnDevice;
  }

  String statusBannerText({required bool isWeb}) => switch (this) {
        InferenceBackendMode.remoteServer =>
          'Connected to Remote Cloud / Server API — supports Google Gemini, OpenAI, OpenRouter, and ferrisLM Server.',
        InferenceBackendMode.webGpuBrowser =>
          'Executing locally in-browser via WebGPU.',
        InferenceBackendMode.localOnDevice => isWeb
            ? 'Executing locally in-browser via WebGPU.'
            : 'Executing directly on this device via local Vulkan compute / CPU engine.',
      };
}

/// Centralized keys and constants for [BackendPicker].
abstract final class BackendPickerConstants {
  static const String cardKey = ToolActionConstants.backendPickerCardKey;
  static const String remoteUrlFieldKey = 'backend_remote_url_field';
  static const String remoteModelFieldKey = 'backend_remote_model_field';
  static const String remoteTokenFieldKey = 'backend_remote_token_field';
  static const String toggleObscureTokenButtonKey =
      'backend_toggle_obscure_token_button';
  static const String modeChipPrefix = 'backend_mode_chip_';
  static const String presetChipPrefix = 'remote_provider_preset_';

  static const String apiProviderPresetHeader = 'API Provider Preset';
  static const String modelIdFieldLabel = 'Model ID';
  static const String modelIdFieldHint = 'Enter provider model ID';
  static const String apiKeyTokenFieldLabel = 'API Key / Token';
  static const String showApiKeyTooltip = 'Show API key';
  static const String hideApiKeyTooltip = 'Hide API key';
  static const double selectedPresetBackgroundAlpha = 0.45;
  static const int urlErrorMaxLines = 2;

  static String modeChipKeyString(String wireName) =>
      '$modeChipPrefix$wireName';
  static String presetChipKeyString(String presetId) =>
      '$presetChipPrefix$presetId';
}

/// Backend selector allowing selection between On-Device (Local), WebGPU (Browser), and Remote API (`L67.6.4`).
class BackendPicker extends StatefulWidget {
  static const Key cardKey = Key(BackendPickerConstants.cardKey);
  static const Key remoteUrlFieldKey =
      Key(BackendPickerConstants.remoteUrlFieldKey);
  static const Key remoteModelFieldKey =
      Key(BackendPickerConstants.remoteModelFieldKey);
  static const Key remoteTokenFieldKey =
      Key(BackendPickerConstants.remoteTokenFieldKey);
  static const Key toggleObscureTokenButtonKey =
      Key(BackendPickerConstants.toggleObscureTokenButtonKey);

  static Key modeChipKey(InferenceBackendMode mode) =>
      Key(BackendPickerConstants.modeChipKeyString(mode.wireName));
  static Key presetChipKey(CloudProviderPresetOption preset) => Key(
        BackendPickerConstants.presetChipKeyString(preset.backendPickerId),
      );

  final bool isRemote;
  final InferenceBackendMode? selectedMode;
  final String remoteUrl;
  final String bearerToken;
  final String remoteModel;
  final String? remoteProvider;
  final ValueChanged<bool>? onToggleRemote;
  final ValueChanged<InferenceBackendMode>? onSelectMode;
  final ValueChanged<String> onUrlChanged;
  final ValueChanged<String> onTokenChanged;
  final ValueChanged<String>? onModelChanged;
  final ValueChanged<String?>? onProviderChanged;
  final WebPlatformAdapter webAdapter;

  const BackendPicker({
    super.key,
    required this.isRemote,
    this.selectedMode,
    required this.remoteUrl,
    required this.bearerToken,
    this.remoteModel = '',
    this.remoteProvider,
    this.onToggleRemote,
    this.onSelectMode,
    required this.onUrlChanged,
    required this.onTokenChanged,
    this.onModelChanged,
    this.onProviderChanged,
    this.webAdapter = const WebPlatformAdapter(),
  });

  @override
  State<BackendPicker> createState() => _BackendPickerState();
}

class _BackendPickerState extends State<BackendPicker> {
  late final TextEditingController _urlController;
  late final TextEditingController _tokenController;
  late final TextEditingController _modelController;
  late CloudProviderPresetOption _selectedPreset;
  bool _obscureToken = true;
  String? _urlError;

  @override
  void initState() {
    super.initState();
    _urlController = TextEditingController(text: widget.remoteUrl);
    _tokenController = TextEditingController(text: widget.bearerToken);
    _modelController = TextEditingController(text: widget.remoteModel);
    _selectedPreset = CloudProviderPresetOption.tryFromRemoteProviderWire(
          widget.remoteProvider,
        ) ??
        CloudProviderPresetOption.detectFromUrlAndToken(
          url: widget.remoteUrl,
          token: widget.bearerToken,
        );
    final bool effectiveRemote =
        widget.selectedMode?.isRemote ?? widget.isRemote;
    if (effectiveRemote) {
      final bool valid = PlatformUtils.isValidTlsEndpoint(widget.remoteUrl);
      _urlError = valid ? null : StringConstants.tlsRequiredError;
    } else {
      _urlError = null;
    }

    final bool isWeb = widget.webAdapter.allowsWebGpuEngine;
    final InferenceBackendMode? initialMode = widget.selectedMode;
    if (initialMode != null) {
      if (!isWeb && initialMode == InferenceBackendMode.webGpuBrowser) {
        WidgetsBinding.instance.addPostFrameCallback((_) {
          widget.onSelectMode?.call(InferenceBackendMode.localOnDevice);
        });
      } else if (isWeb && initialMode == InferenceBackendMode.localOnDevice) {
        WidgetsBinding.instance.addPostFrameCallback((_) {
          widget.onSelectMode?.call(InferenceBackendMode.webGpuBrowser);
        });
      }
    }
  }

  @override
  void didUpdateWidget(covariant BackendPicker oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.remoteUrl != widget.remoteUrl) {
      _urlController.text = widget.remoteUrl;
      _validateUrl(widget.remoteUrl);
    }
    if (oldWidget.bearerToken != widget.bearerToken ||
        (oldWidget.remoteProvider != widget.remoteProvider &&
            _tokenController.text != widget.bearerToken)) {
      _tokenController.text = widget.bearerToken;
    }
    if (oldWidget.remoteModel != widget.remoteModel &&
        _modelController.text != widget.remoteModel) {
      _modelController.text = widget.remoteModel;
    }
    if (oldWidget.remoteProvider != widget.remoteProvider) {
      final CloudProviderPresetOption? resolved =
          CloudProviderPresetOption.tryFromRemoteProviderWire(
        widget.remoteProvider,
      );
      if (resolved != null) {
        _selectedPreset = resolved;
      }
    }
    if (oldWidget.isRemote != widget.isRemote ||
        oldWidget.selectedMode != widget.selectedMode) {
      _validateUrl(_urlController.text);
    }
  }

  @override
  void dispose() {
    _urlController.dispose();
    _tokenController.dispose();
    _modelController.dispose();
    super.dispose();
  }

  void _validateUrl(String url) {
    final bool effectiveRemote =
        widget.selectedMode?.isRemote ?? widget.isRemote;
    if (!effectiveRemote) {
      setState(() => _urlError = null);
      return;
    }
    final bool valid = PlatformUtils.isValidTlsEndpoint(url);
    setState(() {
      _urlError = valid ? null : StringConstants.tlsRequiredError;
    });
  }

  void _applyProviderPreset(
    CloudProviderPresetOption preset, {
    bool clearTokenField = true,
  }) {
    final bool presetChanged = preset != _selectedPreset;
    final String nextUrl = preset == CloudProviderPresetOption.custom
        ? _urlController.text
        : preset.backendPickerEndpoint;
    setState(() {
      _selectedPreset = preset;
      if (clearTokenField && presetChanged) {
        _tokenController.text = '';
      }
      if (preset != CloudProviderPresetOption.custom) {
        _urlController.text = nextUrl;
      }
    });
    _validateUrl(nextUrl);
    widget.onProviderChanged?.call(preset.remoteBackendProviderWire);
    if (preset != CloudProviderPresetOption.custom) {
      widget.onUrlChanged(nextUrl);
    }
  }

  void _handleModeSelection(InferenceBackendMode mode) {
    final bool isWeb = widget.webAdapter.allowsWebGpuEngine;
    widget.webAdapter.validateBackendSelection(
      isRemote: mode.isRemote,
      isWebGpu: mode.isWebGpu || (isWeb && !mode.isRemote),
    );
    if (widget.onSelectMode != null) {
      widget.onSelectMode!(mode);
    } else {
      widget.onToggleRemote?.call(mode.isRemote);
    }
    _validateUrl(_urlController.text);
  }

  Widget _buildModeChips(
    ThemeData theme,
    InferenceBackendMode currentMode, {
    required bool isWeb,
  }) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isNarrow =
            constraints.maxWidth < LayoutConstants.phoneBreakpoint;
        return Wrap(
          spacing: LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingSmall,
          children: InferenceBackendMode.availableModes(isWeb: isWeb)
              .map((InferenceBackendMode mode) {
            final bool isSelected = mode == currentMode;
            return ChoiceChip(
              key: BackendPicker.modeChipKey(mode),
              showCheckmark: false,
              avatar: Icon(
                mode.icon,
                size: LayoutConstants.iconSizeSmall,
                color: isSelected
                    ? theme.colorScheme.primary
                    : theme.colorScheme.onSurfaceVariant,
              ),
              label: Text(
                isNarrow ? mode.compactDisplayName : mode.displayName,
              ),
              tooltip: mode.tooltip,
              selected: isSelected,
              onSelected: (bool selected) {
                if (selected) {
                  _handleModeSelection(mode);
                }
              },
            );
          }).toList(),
        );
      },
    );
  }

  Widget _buildRemotePresetChips(ThemeData theme) {
    return Wrap(
      spacing: LayoutConstants.spacingSmall,
      runSpacing: LayoutConstants.spacingSmall,
      children: CloudProviderPresetOption.backendPickerPresets
          .map((CloudProviderPresetOption preset) {
        final bool selected = preset == _selectedPreset;
        return ActionChip(
          key: BackendPicker.presetChipKey(preset),
          avatar: Icon(
            preset.icon,
            size: LayoutConstants.iconSizeSmall,
            color: selected
                ? theme.colorScheme.primary
                : theme.colorScheme.onSurfaceVariant,
          ),
          label: Text(preset.label),
          backgroundColor: selected
              ? theme.colorScheme.primaryContainer.withValues(
                  alpha: BackendPickerConstants.selectedPresetBackgroundAlpha,
                )
              : null,
          onPressed: () => _applyProviderPreset(preset),
        );
      }).toList(),
    );
  }

  List<Widget> _buildRemoteConfigFields(ThemeData theme) {
    return <Widget>[
      const SizedBox(height: LayoutConstants.spacingMedium),
      Text(
        BackendPickerConstants.apiProviderPresetHeader,
        style: theme.textTheme.labelMedium?.copyWith(
          fontWeight: FontWeight.w600,
        ),
      ),
      const SizedBox(height: LayoutConstants.spacingSmall),
      _buildRemotePresetChips(theme),
      const SizedBox(height: LayoutConstants.spacingMedium),
      TextField(
        key: BackendPicker.remoteUrlFieldKey,
        controller: _urlController,
        decoration: InputDecoration(
          labelText: StringConstants.remoteUrlLabel,
          hintText: _selectedPreset.backendPickerEndpoint,
          errorText: _urlError,
          errorMaxLines: BackendPickerConstants.urlErrorMaxLines,
          prefixIcon: const Icon(Icons.link),
        ),
        onChanged: (String val) {
          _validateUrl(val);
          widget.onUrlChanged(val);
        },
      ),
      SizedBox(
        height: _urlError != null
            ? LayoutConstants.spacingMedium
            : LayoutConstants.spacingSmall,
      ),
      TextField(
        key: BackendPicker.remoteModelFieldKey,
        controller: _modelController,
        decoration: const InputDecoration(
          labelText: BackendPickerConstants.modelIdFieldLabel,
          hintText: BackendPickerConstants.modelIdFieldHint,
          prefixIcon: Icon(Icons.psychology_outlined),
        ),
        onChanged: (String val) => widget.onModelChanged?.call(val),
      ),
      const SizedBox(height: LayoutConstants.spacingSmall),
      TextField(
        key: BackendPicker.remoteTokenFieldKey,
        controller: _tokenController,
        obscureText: _obscureToken,
        decoration: InputDecoration(
          labelText: BackendPickerConstants.apiKeyTokenFieldLabel,
          hintText: _selectedPreset.keyHint,
          prefixIcon: const Icon(Icons.vpn_key_outlined),
          suffixIcon: IconButton(
            key: BackendPicker.toggleObscureTokenButtonKey,
            icon: Icon(
              _obscureToken
                  ? Icons.visibility_outlined
                  : Icons.visibility_off_outlined,
            ),
            tooltip: _obscureToken
                ? BackendPickerConstants.showApiKeyTooltip
                : BackendPickerConstants.hideApiKeyTooltip,
            onPressed: () => setState(() => _obscureToken = !_obscureToken),
          ),
        ),
        onChanged: (String val) {
          final CloudProviderPresetOption detected =
              CloudProviderPresetOption.detectFromUrlAndToken(
            url: _urlController.text,
            token: val,
          );
          if (detected == CloudProviderPresetOption.google &&
              _selectedPreset != CloudProviderPresetOption.google &&
              _urlController.text.trim().isEmpty) {
            _applyProviderPreset(
              CloudProviderPresetOption.google,
              clearTokenField: false,
            );
          }
          widget.onTokenChanged(val);
        },
      ),
    ];
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isWeb = widget.webAdapter.allowsWebGpuEngine;
    final InferenceBackendMode rawMode = widget.selectedMode ??
        InferenceBackendMode.fromBool(isRemote: widget.isRemote, isWeb: isWeb);
    final InferenceBackendMode currentMode =
        (isWeb && rawMode == InferenceBackendMode.localOnDevice)
            ? InferenceBackendMode.webGpuBrowser
            : rawMode;

    return Card(
      key: BackendPicker.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              StringConstants.backendSectionTitle,
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.bold,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildModeChips(theme, currentMode, isWeb: isWeb),
            if (currentMode.isRemote) ..._buildRemoteConfigFields(theme),
          ],
        ),
      ),
    );
  }
}
