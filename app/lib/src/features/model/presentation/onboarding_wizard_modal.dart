import 'dart:async' show unawaited;

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../../core/services/frb_chat_event_ffi_io.dart'
    as ffi_bridge;
import '../../../core/services/known_hub_aliases_generated.dart';
import '../../../rust/api/dto.dart';
import '../../settings/presentation/widgets/permissions_onboarding_panel.dart';
import 'cloud_tier_controls.dart';
import 'hub_explorer_panel.dart';
import 'onboarding_download_state_resolver.dart';
import 'widgets/onboarding_hardware_probe_banner.dart';
import 'widgets/onboarding_local_disk_section.dart';
import 'widgets/onboarding_svg_icons.dart';
import 'widgets/onboarding_tier_slot_row.dart';

export 'widgets/onboarding_hardware_probe_banner.dart';
export 'widgets/onboarding_local_disk_section.dart';
export 'widgets/onboarding_official_model_tile.dart';
export 'widgets/onboarding_svg_icons.dart';
export 'widgets/onboarding_tier_slot_row.dart';

/// Callback registering a configured cloud tier slot via `addRemoteCatalogueModel` (`[[model_tiers.remote_models]]`).
typedef OnboardingRegisterCloudSlotCallback = Future<String> Function({
  required ModelTierSlotOption slot,
  required CloudProviderPresetOption preset,
  required String remoteModelId,
  required String endpointUrl,
  String? apiKey,
});

/// Callback registering an explicit Remote Server endpoint + model ID on completion.
typedef OnboardingConfigureRemoteServerCallback = Future<void> Function({
  required String endpointUrl,
  required String remoteModelId,
  required String apiKey,
  required ModelTierSlotOption slot,
});

/// Callback validating & registering a Local Disk model checkpoint before dismissing the modal.
///
/// Returns `null` on success, or an error string to surface inline while keeping the modal open.
typedef OnboardingRegisterLocalDiskCallback = Future<String?> Function(
  String localPath,
);

/// Enhanced enum representing the 4 onboarding pathways in [`OnboardingWizardModal`] (`L47.1`).
enum OnboardingPathway {
  officialModels(
    label: StringConstants.onboardingPathwayOfficial,
    shortLabel: ToolActionConstants.onboardingOfficialModelsShort,
    icon: Icons.verified_outlined,
    svgGlyph: OnboardingSvgGlyph.modelsCube,
  ),
  huggingFace(
    label: StringConstants.onboardingPathwayHuggingFace,
    shortLabel: ToolActionConstants.onboardingHuggingFaceShort,
    icon: Icons.cloud_download_outlined,
    svgGlyph: OnboardingSvgGlyph.huggingFaceHub,
  ),
  localDisk(
    label: StringConstants.onboardingPathwayLocalDisk,
    shortLabel: ToolActionConstants.onboardingLocalDiskShort,
    icon: Icons.folder_open_outlined,
    svgGlyph: OnboardingSvgGlyph.localFolder,
  ),
  remoteServer(
    label: StringConstants.onboardingPathwayRemoteServer,
    shortLabel: ToolActionConstants.onboardingRemoteServerShort,
    icon: Icons.dns_outlined,
    svgGlyph: OnboardingSvgGlyph.remoteServer,
  );

  const OnboardingPathway({
    required this.label,
    required this.shortLabel,
    required this.icon,
    required this.svgGlyph,
  });

  final String label;
  final String shortLabel;
  final IconData icon;
  final OnboardingSvgGlyph svgGlyph;
}

/// Four-pathway onboarding wizard modal (`OnboardingWizardModal`, `L47.1`).
class OnboardingWizardModal extends StatefulWidget {
  /// Default draggable sheet height fraction so multiple Hub rows fit above the fold.
  static const double initialChildSize = 0.86;

  /// Maximum desktop modal height ensuring at least 2–3 complete Hub model rows fit cleanly.
  static const double maxModalHeight = 680.0;

  /// Widget key for the Local Disk checkpoint path field on [`OnboardingPathway.localDisk`].
  static const Key localDiskPathFieldKey =
      OnboardingLocalDiskSection.pathFieldKey;

  /// Widget key for the Remote Server endpoint URL field on [`OnboardingPathway.remoteServer`].
  static const Key remoteServerEndpointFieldKey =
      Key('onboarding_remote_server_endpoint_field');

  /// Widget key for the required Remote Model ID field on [`OnboardingPathway.remoteServer`].
  static const Key remoteServerModelIdFieldKey =
      Key('onboarding_remote_server_model_id_field');

  /// Widget key for inline registration error surfaced on [`OnboardingPathway.remoteServer`].
  static const Key remoteServerErrorTextKey =
      Key('onboarding_remote_server_error_text');

  const OnboardingWizardModal({
    required this.onComplete,
    this.initialPathway = OnboardingPathway.officialModels,
    this.title = StringConstants.onboardingWizardTitle,
    this.submitLabel = StringConstants.onboardingStartChattingButton,
    this.hardwareProbe,
    this.isModelDownloaded,
    this.isModelDownloading,
    this.isModelDownloadPaused,
    this.downloadProgress,
    this.downloadStatusDetail,
    this.onDownloadModel,
    this.onPauseDownload,
    this.onCancelDownload,
    this.onTestConnection,
    this.onSaveApiKey,
    this.onConfiguredTierModels,
    this.onRegisterCloudSlotModel,
    this.onConfigureRemoteServer,
    this.onRegisterLocalDiskModel,
    this.onPickLocalModelFile,
    this.onPickLocalModelFolder,
    this.isWebOverride,
    super.key,
  });

  final OnboardingPathway initialPathway;
  final String title;
  final String submitLabel;
  final ffi_bridge.HardwareProbeResult? hardwareProbe;
  final bool Function(String modelId)? isModelDownloaded;
  final bool Function(String modelId)? isModelDownloading;
  final bool Function(String modelId)? isModelDownloadPaused;
  final double Function(String modelId)? downloadProgress;
  final String? Function(String modelId)? downloadStatusDetail;
  final void Function(String modelId)? onDownloadModel;
  final void Function(String modelId)? onPauseDownload;
  final void Function(String modelId)? onCancelDownload;
  final void Function(OnboardingPathway selectedPathway, String modelOrEndpoint)
      onComplete;
  final Future<bool> Function(String endpoint, String apiKey)? onTestConnection;
  final void Function(String apiKey)? onSaveApiKey;
  final void Function(
    List<String> readyLocalModels,
    Map<String, String> configuredCloudModels,
  )? onConfiguredTierModels;
  final OnboardingRegisterCloudSlotCallback? onRegisterCloudSlotModel;
  final OnboardingConfigureRemoteServerCallback? onConfigureRemoteServer;
  final OnboardingRegisterLocalDiskCallback? onRegisterLocalDiskModel;
  final OnboardingPickLocalPathCallback? onPickLocalModelFile;
  final OnboardingPickLocalPathCallback? onPickLocalModelFolder;
  final bool? isWebOverride;

  @override
  State<OnboardingWizardModal> createState() => _OnboardingWizardModalState();
}

class _OnboardingWizardModalState extends State<OnboardingWizardModal> {
  late OnboardingPathway _activePathway;
  final TextEditingController _huggingFaceController = TextEditingController();
  final TextEditingController _localDiskController = TextEditingController();
  final TextEditingController _remoteEndpointController =
      TextEditingController();
  final TextEditingController _remoteModelIdController =
      TextEditingController();
  final TextEditingController _apiKeyController = TextEditingController();
  final ScrollController _scrollController = ScrollController();
  String? _selectedHubRepoId;
  bool _didHydrateCloudSlots = false;

  bool get _isWebRuntime => widget.isWebOverride ?? kIsWeb;

  List<OnboardingPathway> get _availablePathways => _isWebRuntime
      ? OnboardingPathway.values
          .where((OnboardingPathway p) => p != OnboardingPathway.localDisk)
          .toList(growable: false)
      : OnboardingPathway.values;

  final Set<String> _standaloneDownloadedModels = <String>{};
  final Map<ModelTierSlotOption, CloudProviderPresetOption> _cloudSlotPresets =
      <ModelTierSlotOption, CloudProviderPresetOption>{
    ModelTierSlotOption.smallCloud: CloudProviderPresetOption.google,
    ModelTierSlotOption.largeCloud: CloudProviderPresetOption.anthropic,
  };
  late final Map<ModelTierSlotOption, TextEditingController>
      _cloudModelIdControllers;
  late final Map<ModelTierSlotOption, TextEditingController>
      _cloudEndpointControllers;
  late final Map<ModelTierSlotOption, TextEditingController>
      _cloudApiKeyControllers;
  final Set<ModelTierSlotOption> _savingCloudSlots = <ModelTierSlotOption>{};
  final Map<ModelTierSlotOption, String?> _cloudSlotErrors =
      <ModelTierSlotOption, String?>{};
  final Map<ModelTierSlotOption, String> _configuredCloudSlotModels =
      <ModelTierSlotOption, String>{};
  ModelTierSlotOption? _expandedCloudSlot;
  final List<KnownHubAlias> _customHubAliases = <KnownHubAlias>[];
  ModelSizeBucketDto _hubInitialBucket = ModelSizeBucketDto.all;
  bool _openedHubFromTierSlot = false;

  String? _connectionTestStatus;
  bool? _connectionTestPassed;
  bool _isTestingConnection = false;
  String? _remoteServerValidationError;
  bool _isSubmittingRemoteServer = false;
  ModelTierSlotOption _remoteServerTierSlot = ModelTierSlotOption.smallCloud;
  String? _localDiskValidationError;
  bool _isSubmittingLocalDisk = false;
  ffi_bridge.HardwareProbeResult? _resolvedProbe;

  static const String _checkingStatusLabel = 'Checking…';
  static const String _connectedStatusLabel = 'Connected';
  static const String _unreachableUrlStatusLabel = 'Unreachable URL';

  List<KnownHubAlias> get _effectiveOnboardingAliases => <KnownHubAlias>[
        ...KnownHubAliases.all,
        ..._customHubAliases,
      ];

  /// Official model pre-selected from the generated alias table.
  KnownHubAlias _selectedOfficialModel =
      KnownHubAliases.tryResolve(_defaultOfficialAlias) ??
          KnownHubAliases.all.first;

  /// First-party alias pre-selected in the `Models` pathway.
  static const String _defaultOfficialAlias = 'edge0-8b';
  static const String _remoteModelIdLabel = 'Remote Model ID';
  static const String _remoteModelIdHint = 'Enter provider model ID';

  @override
  void initState() {
    super.initState();
    _activePathway =
        (_isWebRuntime && widget.initialPathway == OnboardingPathway.localDisk)
            ? OnboardingPathway.officialModels
            : widget.initialPathway;
    _resolvedProbe = widget.hardwareProbe;
    if (_resolvedProbe == null) {
      unawaited(_hydrateHardwareProbe());
    }
    _cloudModelIdControllers = <ModelTierSlotOption, TextEditingController>{
      for (final ModelTierSlotOption slot in ModelTierSlotOption.values)
        slot: TextEditingController(),
    };
    _cloudEndpointControllers = <ModelTierSlotOption, TextEditingController>{
      for (final ModelTierSlotOption slot in ModelTierSlotOption.values)
        slot: TextEditingController(),
    };
    _cloudApiKeyControllers = <ModelTierSlotOption, TextEditingController>{
      for (final ModelTierSlotOption slot in ModelTierSlotOption.values)
        slot: TextEditingController(),
    };
    _huggingFaceController.addListener(_onInputChanged);
    _localDiskController.addListener(_onInputChanged);
    _remoteEndpointController.addListener(_onInputChanged);
    _remoteModelIdController.addListener(_onInputChanged);
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (!_didHydrateCloudSlots) {
      _didHydrateCloudSlots = true;
      _hydrateConfiguredCloudSlotsFromCatalogue();
    }
  }

  void _hydrateConfiguredCloudSlotsFromCatalogue() {
    try {
      final UnifiedTierCatalogueState tierState = ProviderScope.containerOf(
        context,
        listen: false,
      ).read(unifiedTierCatalogueProvider);
      hydrateOnboardingCloudSlotMaps(
        tierState: tierState,
        configuredCloudSlotModels: _configuredCloudSlotModels,
        cloudSlotPresets: _cloudSlotPresets,
        cloudModelIdControllers: _cloudModelIdControllers,
        cloudEndpointControllers: _cloudEndpointControllers,
      );
    } on Object {
      return;
    }
  }

  Future<void> _hydrateHardwareProbe() async {
    final ffi_bridge.HardwareProbeResult probed =
        await Future<ffi_bridge.HardwareProbeResult>.microtask(
      ffi_bridge.flmFfiProbeHardware,
    );
    if (mounted && widget.hardwareProbe == null) {
      setState(() {
        _resolvedProbe = probed;
      });
    }
  }

  void _onInputChanged() {
    if (mounted) {
      setState(() {
        _remoteServerValidationError = null;
        _localDiskValidationError = null;
      });
    }
  }

  @override
  void dispose() {
    _huggingFaceController.removeListener(_onInputChanged);
    _localDiskController.removeListener(_onInputChanged);
    _remoteEndpointController.removeListener(_onInputChanged);
    _remoteModelIdController.removeListener(_onInputChanged);
    _huggingFaceController.dispose();
    _localDiskController.dispose();
    _remoteEndpointController.dispose();
    _remoteModelIdController.dispose();
    _apiKeyController.dispose();
    for (final TextEditingController ctrl in _cloudModelIdControllers.values) {
      ctrl.dispose();
    }
    for (final TextEditingController ctrl in _cloudEndpointControllers.values) {
      ctrl.dispose();
    }
    for (final TextEditingController ctrl in _cloudApiKeyControllers.values) {
      ctrl.dispose();
    }
    _scrollController.dispose();
    super.dispose();
  }

  bool _isModelReady(String modelId) {
    final String trimmed = modelId.trim();
    if (trimmed.isEmpty) {
      return false;
    }
    if (widget.isModelDownloaded != null) {
      return widget.isModelDownloaded!(trimmed);
    }
    return _standaloneDownloadedModels.contains(trimmed.toLowerCase());
  }

  bool _isModelDownloading(String modelId) {
    final String trimmed = modelId.trim();
    if (trimmed.isEmpty) {
      return false;
    }
    return widget.isModelDownloading?.call(trimmed) ?? false;
  }

  bool _isModelPaused(String modelId) {
    final String trimmed = modelId.trim();
    if (trimmed.isEmpty) {
      return false;
    }
    return widget.isModelDownloadPaused?.call(trimmed) ?? false;
  }

  bool get _hasActiveOrPausedDownload {
    for (final KnownHubAlias alias in _effectiveOnboardingAliases) {
      if (_isModelDownloading(alias.alias) || _isModelPaused(alias.alias)) {
        return true;
      }
    }
    final String custom = _huggingFaceController.text.trim();
    if (custom.isNotEmpty &&
        (_isModelDownloading(custom) || _isModelPaused(custom))) {
      return true;
    }
    return false;
  }

  List<String> get _readyLocalModelIds => <String>[
        for (final KnownHubAlias alias in _effectiveOnboardingAliases)
          if (_isModelReady(alias.alias) &&
              !_isModelDownloading(alias.alias) &&
              !_isModelPaused(alias.alias))
            alias.alias,
      ];

  Map<String, String> get _configuredCloudEntries {
    return <String, String>{
      for (final MapEntry<ModelTierSlotOption, String> entry
          in _configuredCloudSlotModels.entries)
        if (entry.value.trim().isNotEmpty)
          entry.value: resolveOnboardingCloudModelLabel(entry.value),
    };
  }

  bool get _hasAnyReadyModel =>
      _readyLocalModelIds.isNotEmpty || _configuredCloudEntries.isNotEmpty;

  String get _primaryReadyOfficialOrCloudId {
    if (_isModelReady(_selectedOfficialModel.alias) &&
        !_isModelDownloading(_selectedOfficialModel.alias) &&
        !_isModelPaused(_selectedOfficialModel.alias)) {
      return _selectedOfficialModel.alias;
    }
    final List<String> readyLocals = _readyLocalModelIds;
    if (readyLocals.isNotEmpty) {
      return readyLocals.first;
    }
    final Map<String, String> cloudEntries = _configuredCloudEntries;
    if (cloudEntries.isNotEmpty) {
      return cloudEntries.keys.first;
    }
    return _selectedOfficialModel.alias;
  }

  bool get _canFinishOnboarding {
    return switch (_activePathway) {
      OnboardingPathway.officialModels => _hasAnyReadyModel,
      OnboardingPathway.huggingFace =>
        _huggingFaceController.text.trim().isNotEmpty &&
            _isModelReady(_huggingFaceController.text.trim()) &&
            !_isModelDownloading(_huggingFaceController.text.trim()) &&
            !_isModelPaused(_huggingFaceController.text.trim()),
      OnboardingPathway.localDisk => !_isWebRuntime &&
          _isValidLocalModelPath(_localDiskController.text.trim()),
      OnboardingPathway.remoteServer =>
        _isValidRemoteServerEndpoint(_remoteEndpointController.text.trim()) &&
            _remoteModelIdController.text.trim().isNotEmpty,
    };
  }

  static bool _isValidLocalModelPath(String path) =>
      OnboardingLocalDiskSection.isValidLocalModelPath(path);

  static bool _isValidRemoteServerEndpoint(String endpoint) =>
      isValidRemoteHttpEndpointUrl(endpoint);

  UnifiedTierCatalogueNotifier? _tryReadAmbientTierNotifier() {
    if (!mounted) {
      return null;
    }
    try {
      return ProviderScope.containerOf(
        context,
        listen: false,
      ).read(unifiedTierCatalogueProvider.notifier);
    } on Object {
      return null;
    }
  }

  void _emitConfiguredTierModels() {
    widget.onConfiguredTierModels?.call(
      _readyLocalModelIds,
      _configuredCloudEntries,
    );
  }

  Future<void> _handleSaveCloudSlot(ModelTierSlotOption slot) async {
    if (_savingCloudSlots.contains(slot)) {
      return;
    }
    final CloudProviderPresetOption preset =
        _cloudSlotPresets[slot] ?? CloudProviderPresetOption.google;
    final String effectiveModelId =
        _cloudModelIdControllers[slot]?.text.trim() ?? '';
    final String key = _cloudApiKeyControllers[slot]?.text.trim() ?? '';
    final String effectiveEndpoint = preset == CloudProviderPresetOption.custom
        ? (_cloudEndpointControllers[slot]?.text.trim() ?? '')
        : preset.defaultEndpointUrl.trim();

    if (effectiveModelId.isEmpty) {
      setState(() {
        _cloudSlotErrors[slot] = 'Enter an explicit Model ID before saving.';
      });
      return;
    }
    if (!_isValidRemoteServerEndpoint(effectiveEndpoint)) {
      setState(() {
        _cloudSlotErrors[slot] =
            'Enter a valid http:// or https:// endpoint URL.';
      });
      return;
    }
    if (preset != CloudProviderPresetOption.flmServe &&
        preset != CloudProviderPresetOption.custom &&
        key.isEmpty) {
      setState(() {
        _cloudSlotErrors[slot] =
            'Enter an API key or env:VAR for ${preset.label}.';
      });
      return;
    }

    _savingCloudSlots.add(slot);

    String registeredId = 'cloud:${preset.slug}/$effectiveModelId';
    try {
      final OnboardingRegisterCloudSlotCallback? registerCb =
          widget.onRegisterCloudSlotModel;
      if (registerCb != null) {
        registeredId = await registerCb(
          slot: slot,
          preset: preset,
          remoteModelId: effectiveModelId,
          endpointUrl: effectiveEndpoint,
          apiKey: key.isEmpty ? null : key,
        );
      } else {
        final UnifiedTierCatalogueNotifier? ambientNotifier =
            _tryReadAmbientTierNotifier();
        if (ambientNotifier != null) {
          registeredId = await ambientNotifier.addRemoteCatalogueModel(
            preset: preset,
            remoteModelId: effectiveModelId,
            endpointUrl: effectiveEndpoint,
            apiKey: key.isEmpty ? null : key,
            assignActiveTier: slot,
          );
        }
      }
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[OnboardingWizardModal] Cloud slot registration failed: $err\n$stackTrace',
      );
      if (mounted) {
        setState(() {
          _cloudSlotErrors[slot] = err.toString();
        });
      }
      return;
    } finally {
      _savingCloudSlots.remove(slot);
    }

    if (!mounted) {
      return;
    }
    setState(() {
      _cloudSlotErrors[slot] = null;
      _configuredCloudSlotModels[slot] = registeredId;
      _expandedCloudSlot = null;
    });
    _emitConfiguredTierModels();
  }

  Future<void> _finishOnboarding() async {
    if (!_canFinishOnboarding ||
        _isSubmittingRemoteServer ||
        _isSubmittingLocalDisk) {
      return;
    }
    if (_activePathway == OnboardingPathway.localDisk &&
        widget.onRegisterLocalDiskModel != null) {
      final String localPath = _localDiskController.text.trim();
      setState(() {
        _isSubmittingLocalDisk = true;
        _localDiskValidationError = null;
      });
      String? registrationError;
      try {
        registrationError = await widget.onRegisterLocalDiskModel!(localPath);
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[OnboardingWizardModal] Local disk checkpoint registration failed: $err\n$stackTrace',
        );
        registrationError = err.toString();
      } finally {
        if (mounted) {
          setState(() {
            _isSubmittingLocalDisk = false;
          });
        } else {
          _isSubmittingLocalDisk = false;
        }
      }
      if (!mounted) {
        return;
      }
      if (registrationError != null && registrationError.trim().isNotEmpty) {
        setState(() {
          _localDiskValidationError = registrationError!.trim();
        });
        return;
      }
    }
    if (_activePathway == OnboardingPathway.remoteServer) {
      final String apiKey = _apiKeyController.text.trim();
      final String endpointUrl = _remoteEndpointController.text.trim();
      final String remoteModelId = _remoteModelIdController.text.trim();
      final OnboardingConfigureRemoteServerCallback? remoteCb =
          widget.onConfigureRemoteServer;
      setState(() {
        _isSubmittingRemoteServer = true;
        _remoteServerValidationError = null;
      });
      try {
        if (remoteCb != null) {
          await remoteCb(
            endpointUrl: endpointUrl,
            remoteModelId: remoteModelId,
            apiKey: apiKey,
            slot: _remoteServerTierSlot,
          );
        } else {
          final UnifiedTierCatalogueNotifier? ambientNotifier =
              _tryReadAmbientTierNotifier();
          if (ambientNotifier != null) {
            final CloudProviderPresetOption preset =
                CloudProviderPresetOption.detectFromUrlAndToken(
              url: endpointUrl,
              token: apiKey,
            );
            await ambientNotifier.addRemoteCatalogueModel(
              preset: preset,
              remoteModelId: remoteModelId,
              endpointUrl: endpointUrl,
              apiKey: apiKey.isEmpty ? null : apiKey,
              assignActiveTier: _remoteServerTierSlot,
            );
          }
          if (apiKey.isNotEmpty) {
            widget.onSaveApiKey?.call(apiKey);
          }
        }
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[OnboardingWizardModal] Remote server registration failed: $err\n$stackTrace',
        );
        if (mounted) {
          setState(() {
            _remoteServerValidationError = err.toString();
          });
        }
        return;
      } finally {
        if (mounted) {
          setState(() {
            _isSubmittingRemoteServer = false;
          });
        } else {
          _isSubmittingRemoteServer = false;
        }
      }
      if (!mounted) {
        return;
      }
    }
    _emitConfiguredTierModels();
    final String value = switch (_activePathway) {
      OnboardingPathway.officialModels => _primaryReadyOfficialOrCloudId,
      OnboardingPathway.huggingFace => _huggingFaceController.text.trim(),
      OnboardingPathway.localDisk => _localDiskController.text.trim(),
      OnboardingPathway.remoteServer => _remoteEndpointController.text.trim(),
    };
    widget.onComplete(_activePathway, value);
  }

  Widget _buildPathwaySelector(ThemeData theme, bool isCompact) {
    return Container(
      padding: EdgeInsets.all(isCompact ? 2.0 : 3.0),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.65),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Wrap(
        spacing: isCompact ? 2.0 : LayoutConstants.spacingSmall,
        runSpacing: isCompact ? 2.0 : LayoutConstants.spacingTiny,
        children: _availablePathways.map((OnboardingPathway p) {
          final bool isSelected = _activePathway == p;
          return ChoiceChip(
            visualDensity: isCompact ? VisualDensity.compact : null,
            materialTapTargetSize:
                isCompact ? MaterialTapTargetSize.shrinkWrap : null,
            side: BorderSide.none,
            backgroundColor: Colors.transparent,
            selectedColor:
                ThemeConstants.primarySeedColor.withValues(alpha: 0.20),
            padding: isCompact
                ? const EdgeInsets.symmetric(horizontal: 2.0, vertical: 0.0)
                : const EdgeInsets.symmetric(horizontal: 8.0, vertical: 4.0),
            labelPadding:
                isCompact ? const EdgeInsets.symmetric(horizontal: 2.0) : null,
            avatarBoxConstraints: isCompact
                ? const BoxConstraints.tightFor(width: 14.0, height: 14.0)
                : null,
            labelStyle: (isCompact
                    ? theme.textTheme.labelSmall?.copyWith(fontSize: 10.5)
                    : theme.textTheme.labelMedium)
                ?.copyWith(
              fontWeight: isSelected ? FontWeight.w700 : FontWeight.w500,
              color: isSelected
                  ? theme.colorScheme.onSurface
                  : theme.colorScheme.onSurfaceVariant,
            ),
            showCheckmark: false,
            avatar: OnboardingSvgIcon(
              glyph: p.svgGlyph,
              fallbackIcon: p.icon,
              size: isCompact ? 12.0 : LayoutConstants.iconSizeSmall,
              color: isSelected
                  ? theme.colorScheme.primary
                  : theme.colorScheme.onSurfaceVariant,
              isHighlighted: isSelected,
            ),
            label: Text(isCompact ? p.shortLabel : p.label),
            selected: isSelected,
            onSelected: (_) {
              setState(() {
                if (_openedHubFromTierSlot) {
                  _hubInitialBucket = ModelSizeBucketDto.all;
                }
                _openedHubFromTierSlot = false;
                _activePathway = p;
              });
            },
          );
        }).toList(growable: false),
      ),
    );
  }

  String get _recommendedOfficialAlias =>
      OnboardingDownloadStateResolver.recommendOfficialAlias(
        widget.hardwareProbe ?? _resolvedProbe,
        _effectiveOnboardingAliases,
      );

  static ModelTierSlotOption _slotForAlias(KnownHubAlias alias) =>
      OnboardingDownloadStateResolver.slotForAlias(alias);

  static ModelSizeBucketDto _bucketForSlot(ModelTierSlotOption slot) {
    return switch (slot) {
      ModelTierSlotOption.tiny => ModelSizeBucketDto.sub1B,
      ModelTierSlotOption.small => ModelSizeBucketDto.b3To5,
      ModelTierSlotOption.medium => ModelSizeBucketDto.b7To10,
      ModelTierSlotOption.large => ModelSizeBucketDto.b10To20,
      ModelTierSlotOption.xlarge ||
      ModelTierSlotOption.smallCloud ||
      ModelTierSlotOption.largeCloud =>
        ModelSizeBucketDto.over20B,
    };
  }

  void _openHubExplorerForSlot(ModelTierSlotOption slot) {
    setState(() {
      _hubInitialBucket = _bucketForSlot(slot);
      _openedHubFromTierSlot = true;
      _activePathway = OnboardingPathway.huggingFace;
    });
  }

  Widget _buildOfficialModelsPathway() {
    final String recommendedAlias = _recommendedOfficialAlias;

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        OnboardingHardwareProbeBanner(
          overrideProbe: widget.hardwareProbe ?? _resolvedProbe,
        ),
        const SizedBox(height: 6.0),
        for (final ModelTierSlotOption slot in ModelTierSlotOption.values)
          OnboardingTierSlotRow(
            slot: slot,
            aliases: slot.isCloud
                ? const <KnownHubAlias>[]
                : (_effectiveOnboardingAliases
                    .where((a) => _slotForAlias(a) == slot)
                    .toList(growable: false)
                  ..sort((a, b) => a.weightBytes.compareTo(b.weightBytes))),
            selectedOfficialModel: _selectedOfficialModel,
            recommendedAlias: recommendedAlias,
            selectedCloudPreset:
                _cloudSlotPresets[slot] ?? CloudProviderPresetOption.google,
            configuredCloudModelId: _configuredCloudSlotModels[slot],
            cloudModelIdController: _cloudModelIdControllers[slot]!,
            cloudEndpointController: _cloudEndpointControllers[slot],
            cloudValidationError: _cloudSlotErrors[slot],
            expandedCloudSlot: _expandedCloudSlot,
            apiKeyController: _cloudApiKeyControllers[slot]!,
            isModelReady: _isModelReady,
            isModelDownloading: _isModelDownloading,
            isModelPaused: _isModelPaused,
            downloadProgress: (String id) =>
                widget.downloadProgress?.call(id) ?? 0.0,
            downloadStatusDetail: (String id) =>
                widget.downloadStatusDetail?.call(id),
            onBrowseHub: () => _openHubExplorerForSlot(slot),
            onDownloadAlias: (KnownHubAlias alias) {
              setState(() {
                _selectedOfficialModel = alias;
                if (widget.isModelDownloaded == null) {
                  _standaloneDownloadedModels.add(alias.alias.toLowerCase());
                }
              });
              widget.onDownloadModel?.call(alias.alias);
              _emitConfiguredTierModels();
            },
            onPauseAlias: widget.onPauseDownload != null
                ? (KnownHubAlias alias) => widget.onPauseDownload!(alias.alias)
                : null,
            onCancelAlias: widget.onCancelDownload != null
                ? (KnownHubAlias alias) => widget.onCancelDownload!(alias.alias)
                : null,
            onSelectAlias: (KnownHubAlias? selected) {
              if (selected == null || !_isModelReady(selected.alias)) {
                return;
              }
              setState(() {
                _selectedOfficialModel = selected;
              });
            },
            onToggleCloudExpand: () {
              setState(() {
                _cloudSlotErrors[slot] = null;
                _expandedCloudSlot = _expandedCloudSlot == slot ? null : slot;
              });
            },
            onSelectCloudPreset: (CloudProviderPresetOption next) {
              setState(() {
                _cloudSlotErrors[slot] = null;
                _cloudSlotPresets[slot] = next;
              });
            },
            onCloudModelIdChanged: () => setState(() {
              _cloudSlotErrors[slot] = null;
            }),
            onCloudEndpointChanged: () => setState(() {
              _cloudSlotErrors[slot] = null;
            }),
            onSaveCloudConfig: () => unawaited(_handleSaveCloudSlot(slot)),
            onApiKeyChanged: () => setState(() {
              _cloudSlotErrors[slot] = null;
            }),
          ),
      ],
    );
  }

  Widget _buildHuggingFacePathway() {
    return HubExplorerPanel(
      key: const Key('onboarding_hub_explorer_panel'),
      compact: true,
      initialBucket: _hubInitialBucket,
      selectedRepoId: _selectedHubRepoId,
      onModelSelected: (summary) {
        final String repoId = summary.repoId;
        final int bytes = summary.estimatedDiskBytes?.toInt() ?? 4500000000;
        final KnownHubAlias customAlias = KnownHubAlias(
          alias: repoId,
          repo: repoId,
          weightBytes: bytes,
          sizeTag: KnownHubAliases.suggestedSizeTagFromWeightBytes(bytes),
        );
        setState(() {
          _selectedHubRepoId = repoId;
          _huggingFaceController.text = repoId;
          if (!_customHubAliases.any(
                (a) => a.repo.toLowerCase() == repoId.toLowerCase(),
              ) &&
              !KnownHubAliases.all.any(
                (a) => a.repo.toLowerCase() == repoId.toLowerCase(),
              )) {
            _customHubAliases.add(customAlias);
          }
          _selectedOfficialModel = customAlias;
          if (widget.isModelDownloaded == null) {
            _standaloneDownloadedModels.add(repoId.toLowerCase());
          }
          if (_openedHubFromTierSlot) {
            _openedHubFromTierSlot = false;
            _hubInitialBucket = ModelSizeBucketDto.all;
            _activePathway = OnboardingPathway.officialModels;
          }
        });
        widget.onDownloadModel?.call(repoId);
        _emitConfiguredTierModels();
      },
    );
  }

  Widget _buildRemoteServerPathway() {
    final ThemeData theme = Theme.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        TextField(
          key: OnboardingWizardModal.remoteServerEndpointFieldKey,
          controller: _remoteEndpointController,
          decoration: const InputDecoration(
            labelText: StringConstants.onboardingPathwayRemoteServer,
            hintText: 'http://127.0.0.1:8080/v1',
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        TextField(
          key: OnboardingWizardModal.remoteServerModelIdFieldKey,
          controller: _remoteModelIdController,
          decoration: const InputDecoration(
            labelText: _remoteModelIdLabel,
            hintText: _remoteModelIdHint,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        TextField(
          controller: _apiKeyController,
          obscureText: true,
          decoration: const InputDecoration(
            labelText: ToolActionConstants.onboardingApiKeyOptionalLabel,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        Wrap(
          spacing: LayoutConstants.spacingTiny,
          runSpacing: LayoutConstants.spacingTiny,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: <Widget>[
            Text(
              'Tier slot:',
              style: theme.textTheme.labelSmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            for (final ModelTierSlotOption slot in const <ModelTierSlotOption>[
              ModelTierSlotOption.smallCloud,
              ModelTierSlotOption.largeCloud,
            ])
              ChoiceChip(
                key: Key('onboarding_remote_server_slot_${slot.slug}'),
                visualDensity: VisualDensity.compact,
                materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
                side: BorderSide.none,
                showCheckmark: false,
                selectedColor:
                    ThemeConstants.primarySeedColor.withValues(alpha: 0.20),
                label: Text(
                  slot == ModelTierSlotOption.smallCloud
                      ? 'Cloud S'
                      : 'Cloud L',
                  style: const TextStyle(fontSize: 11.0),
                ),
                selected: _remoteServerTierSlot == slot,
                onSelected: (_) => setState(() => _remoteServerTierSlot = slot),
              ),
          ],
        ),
        if (widget.onTestConnection != null) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          Wrap(
            spacing: LayoutConstants.spacingSmall,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: <Widget>[
              FilledButton.tonal(
                onPressed: _isTestingConnection
                    ? null
                    : () async {
                        setState(() {
                          _isTestingConnection = true;
                          _connectionTestStatus = _checkingStatusLabel;
                          _connectionTestPassed = null;
                        });
                        bool ok = false;
                        String? testError;
                        try {
                          ok = await widget.onTestConnection!(
                            _remoteEndpointController.text.trim(),
                            _apiKeyController.text.trim(),
                          );
                        } on Object catch (err, stackTrace) {
                          debugPrint(
                            '[OnboardingWizardModal] Test connection failed: $err\n$stackTrace',
                          );
                          testError = err.toString();
                        } finally {
                          if (mounted) {
                            setState(() {
                              _isTestingConnection = false;
                              _connectionTestPassed = ok && testError == null;
                              _connectionTestStatus = testError ??
                                  (ok
                                      ? _connectedStatusLabel
                                      : _unreachableUrlStatusLabel);
                            });
                          } else {
                            _isTestingConnection = false;
                          }
                        }
                      },
                child:
                    const Text(StringConstants.onboardingTestConnectionButton),
              ),
              if (_connectionTestStatus != null)
                Text(
                  _connectionTestStatus!,
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: _connectionTestPassed == null
                        ? theme.colorScheme.onSurfaceVariant
                        : (_connectionTestPassed!
                            ? theme.colorScheme.primary
                            : theme.colorScheme.error),
                    fontWeight: FontWeight.w600,
                  ),
                ),
            ],
          ),
        ],
        if (_remoteServerValidationError != null) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingTiny),
          Text(
            _remoteServerValidationError!,
            key: OnboardingWizardModal.remoteServerErrorTextKey,
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.error,
              fontWeight: FontWeight.w600,
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildActivePathwayContent() {
    return switch (_activePathway) {
      OnboardingPathway.officialModels => _buildOfficialModelsPathway(),
      OnboardingPathway.huggingFace => _buildHuggingFacePathway(),
      OnboardingPathway.localDisk => OnboardingLocalDiskSection(
          controller: _localDiskController,
          onPickFile: widget.onPickLocalModelFile,
          onPickFolder: widget.onPickLocalModelFolder,
          validationError: _localDiskValidationError,
        ),
      OnboardingPathway.remoteServer => _buildRemoteServerPathway(),
    };
  }

  Widget _buildBottomActions(BuildContext context) {
    return SizedBox(
      width: double.infinity,
      child: Wrap(
        spacing: LayoutConstants.spacingSmall,
        runSpacing: LayoutConstants.spacingSmall,
        alignment: WrapAlignment.end,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: <Widget>[
          if (_hasActiveOrPausedDownload)
            TextButton.icon(
              key: const Key('onboarding_modal_explore_app_button'),
              icon: const OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.compass,
                fallbackIcon: Icons.explore_outlined,
                size: LayoutConstants.iconSizeSmall,
              ),
              label: const Text('Explore App'),
              onPressed: () => Navigator.of(context).maybePop(),
            ),
          TextButton.icon(
            key: const Key('onboarding_modal_configure_permissions_button'),
            icon: const OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.shield,
              fallbackIcon: Icons.verified_user_outlined,
              size: LayoutConstants.iconSizeSmall,
            ),
            label: const Text(ToolActionConstants.onboardingPermissionsButton),
            onPressed: () {
              final NavigatorState nav = Navigator.of(context);
              final BuildContext hostContext = nav.context;
              if (nav.canPop()) {
                nav.pop();
              }
              unawaited(PermissionsOnboardingSheet.show(hostContext));
            },
          ),
          FilledButton(
            onPressed: (_canFinishOnboarding &&
                    !_isSubmittingRemoteServer &&
                    !_isSubmittingLocalDisk)
                ? () => unawaited(_finishOnboarding())
                : null,
            child: Text(widget.submitLabel),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isCompact =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    if (!_isModelReady(_selectedOfficialModel.alias) &&
        !_isModelDownloading(_selectedOfficialModel.alias) &&
        !_isModelPaused(_selectedOfficialModel.alias)) {
      for (final KnownHubAlias candidate in _effectiveOnboardingAliases) {
        if (_isModelReady(candidate.alias)) {
          _selectedOfficialModel = candidate;
          break;
        }
      }
    }
    return CallbackShortcuts(
      bindings: <ShortcutActivator, VoidCallback>{
        const SingleActivator(LogicalKeyboardKey.escape): () =>
            Navigator.of(context).maybePop(),
      },
      child: ConstrainedBox(
        constraints: const BoxConstraints(
          maxHeight: OnboardingWizardModal.maxModalHeight,
        ),
        child: Card(
          margin: EdgeInsets.symmetric(
            horizontal: isCompact
                ? LayoutConstants.spacingTiny
                : LayoutConstants.spacingMedium,
            vertical: isCompact
                ? LayoutConstants.spacingTiny
                : LayoutConstants.spacingSmall,
          ),
          child: Padding(
            padding: EdgeInsets.symmetric(
              horizontal: isCompact
                  ? LayoutConstants.spacingCompact
                  : LayoutConstants.spacingMedium,
              vertical: isCompact ? LayoutConstants.spacingSmall : 12.0,
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Row(
                  children: <Widget>[
                    Expanded(
                      child: Text(
                        widget.title,
                        style: theme.textTheme.titleMedium?.copyWith(
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                    ),
                    IconButton(
                      icon: const Icon(
                        Icons.close_rounded,
                        size: LayoutConstants.iconSizeMedium,
                      ),
                      tooltip: ToolActionConstants.onboardingCloseTooltip,
                      visualDensity: VisualDensity.compact,
                      padding: EdgeInsets.zero,
                      constraints: const BoxConstraints(
                        minWidth: 32.0,
                        minHeight: 32.0,
                      ),
                      onPressed: () => Navigator.of(context).maybePop(),
                    ),
                  ],
                ),
                const SizedBox(height: 6.0),
                _buildPathwaySelector(theme, isCompact),
                const SizedBox(height: 6.0),
                Flexible(
                  child: Scrollbar(
                    controller: _scrollController,
                    thumbVisibility: true,
                    child: SingleChildScrollView(
                      controller: _scrollController,
                      child: _buildActivePathwayContent(),
                    ),
                  ),
                ),
                const SizedBox(height: 6.0),
                _buildBottomActions(context),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
