import 'dart:async';

import 'package:flutter/foundation.dart' show debugPrint, mapEquals;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/services/remote_endpoint_probe.dart';
import '../../../core/services/secure_token_storage.dart';
import '../../../rust/api/catalogue.dart' as frb_catalogue;
import '../../../rust/api/config.dart' as frb_config;
import '../../../rust/frb_generated.dart' as frb_gen;
import '../../settings/data/settings_config_gateway.dart';
import 'cloud_tier_models.dart';

export 'active_tier_assignment_bar.dart';
export 'add_cloud_model_dialog.dart';
export 'cloud_tier_models.dart';
export 'model_tier_and_context_controls.dart';

part 'cloud_tier_persistence_helpers.dart';

/// Injectable FFI callback signature for `probe_remote_model_endpoint`.
typedef ProbeRemoteEndpointFfiCallback
    = Future<frb_catalogue.ProbedRemoteModelCapabilities> Function({
  required String preset,
  required String endpointUrl,
  required String remoteModelId,
  String? apiKey,
  String? customDisplayName,
});

/// Injectable FFI callback signature for `add_remote_catalogue_model`.
typedef RegisterRemoteModelFfiCallback = Future<String> Function(
  frb_catalogue.RemoteModelRegistrationDto dto,
);

/// Injectable FFI callback signature for `remove_remote_catalogue_model`.
typedef RemoveRemoteModelFfiCallback = Future<bool> Function(String id);

/// Injectable FFI callback signature for `set_active_tier_model`.
typedef SetActiveTierModelFfiCallback = Future<frb_catalogue.ActiveTierRoster>
    Function({
  required String tier,
  String? modelId,
});

/// Injectable FFI callback signature for `set_os_system_model_enabled`.
typedef SetOsSystemModelEnabledFfiCallback = Future<bool> Function({
  required String id,
  required bool enabled,
});

/// Validates whether [raw] is a well-formed `http://` or `https://` endpoint URL matching `url_parse.rs`.
bool isValidRemoteHttpEndpointUrl(String raw) =>
    extractCanonicalRemoteEndpointHost(raw) != null;

/// Riverpod notifier bridging `probe_remote_model_endpoint`, `add_remote_catalogue_model`, `remove_remote_catalogue_model`, and `set_active_tier_model` (`L116.D.1`).
class UnifiedTierCatalogueNotifier
    extends StateNotifier<UnifiedTierCatalogueState> {
  static const String _cloudIdPrefix = 'cloud:';
  static const String _envRefPrefix = 'env:';
  static const String _vaultRefPrefix = 'vault:';
  static const String _keychainRefPrefix = 'keychain:';

  final SettingsConfigGateway? _gateway;
  final SecureTokenStorage? _secureTokenStorage;
  final ProbeRemoteEndpointFfiCallback? _probeFfiOverride;
  final RegisterRemoteModelFfiCallback? _registerFfiOverride;
  final RemoveRemoteModelFfiCallback? _removeFfiOverride;
  final SetActiveTierModelFfiCallback? _setActiveTierFfiOverride;
  final SetOsSystemModelEnabledFfiCallback? _setOsSystemModelFfiOverride;
  final Set<ModelTierSlotOption> _userMutatedTierSlots =
      <ModelTierSlotOption>{};
  final Set<String> _userMutatedSubagentRoles = <String>{};
  final Set<String> _userRemovedCloudIds = <String>{};
  final Map<ModelTierSlotOption, int> _slotMutationSeq =
      <ModelTierSlotOption, int>{};
  final Map<String, int> _tagMutationSeq = <String, int>{};
  final Map<String, int> _osModelMutationSeq = <String, int>{};
  int _mutationSeq = 0;
  StreamSubscription<frb_config.ConfigOverviewDto>? _gatewaySubscription;
  bool _subscribedWithRealRustBridge = false;
  Future<void>? _opQueue;

  UnifiedTierCatalogueNotifier({
    SettingsConfigGateway? gateway,
    SecureTokenStorage? secureTokenStorage,
    ProbeRemoteEndpointFfiCallback? probeRemoteEndpointFfi,
    RegisterRemoteModelFfiCallback? registerRemoteModelFfi,
    RemoveRemoteModelFfiCallback? removeRemoteModelFfi,
    SetActiveTierModelFfiCallback? setActiveTierModelFfi,
    SetOsSystemModelEnabledFfiCallback? setOsSystemModelEnabledFfi,
  })  : _gateway = gateway,
        _secureTokenStorage = secureTokenStorage,
        _probeFfiOverride = probeRemoteEndpointFfi,
        _registerFfiOverride = registerRemoteModelFfi,
        _removeFfiOverride = removeRemoteModelFfi,
        _setActiveTierFfiOverride = setActiveTierModelFfi,
        _setOsSystemModelFfiOverride = setOsSystemModelEnabledFfi,
        super(
          UnifiedTierCatalogueState(
            activeTierRoster: const <ModelTierSlotOption, String?>{
              ModelTierSlotOption.smallCloud: null,
              ModelTierSlotOption.largeCloud: null,
            },
            cloudCatalogueModels: const <String, String>{},
            modelSizeTierTags: const <String, ModelTierSlotOption>{},
            modelContextLengths: const <String, int>{},
            subagentTierMatrix: SubagentRoleOption.defaultTierMatrix,
          ),
        ) {
    if (_gateway != null) {
      unawaited(reload());
    }
  }

  @override
  void dispose() {
    unawaited(_gatewaySubscription?.cancel());
    super.dispose();
  }

  UnifiedTierCatalogueState get _currentState => state;

  void _updateState(UnifiedTierCatalogueState nextState) {
    state = nextState;
  }

  Future<T> _enqueue<T>(Future<T> Function() action) async {
    final Future<void>? previous = _opQueue;
    final Completer<void> gate = Completer<void>();
    final Future<void> currentBarrier = gate.future;
    _opQueue = currentBarrier;
    try {
      if (previous != null) {
        await previous;
      }
      return await action();
    } finally {
      if (identical(_opQueue, currentBarrier)) {
        _opQueue = null;
      }
      gate.complete();
    }
  }

  static String _toUiCloudId(String rawId) {
    final String trimmed = rawId.trim();
    return trimmed.startsWith(_cloudIdPrefix)
        ? trimmed
        : '$_cloudIdPrefix$trimmed';
  }

  static String _stripUiCloudPrefix(String rawId) {
    final String trimmed = rawId.trim();
    return trimmed.startsWith(_cloudIdPrefix)
        ? trimmed.substring(_cloudIdPrefix.length)
        : trimmed;
  }

  static bool _isPointerSecretRef(String candidate) {
    final String lower = candidate.trim().toLowerCase();
    return lower.startsWith(_envRefPrefix) ||
        lower.startsWith(_vaultRefPrefix) ||
        lower.startsWith(_keychainRefPrefix);
  }

  /// Re-hydrates `[[model_tiers.remote_models]]`, `[model_tiers.active]`, and
  /// `[model_tiers.subagent_role_tiers]` from the gateway and attaches the live updates subscription.
  Future<void> reload() => _enqueue(_hydrateRosterFromRustConfigUnlocked);

  /// Toggles whether local models should force CPU execution instead of GPU/NPU acceleration.
  void setForceCpuExecution(bool forceCpu) {
    state = state.copyWith(forceCpuExecution: forceCpu);
    _schedulePersistTierState();
  }

  /// Updates the size/routing tier tag for [modelId] and sets it as the active model for [slot].
  void setModelSizeTierTag(String modelId, ModelTierSlotOption slot) {
    final bool isCloudId = modelId.startsWith(_cloudIdPrefix);
    if (isCloudId != slot.isCloud) {
      return;
    }
    final int seq = ++_mutationSeq;
    _userMutatedTierSlots.add(slot);
    final updatedTags = Map<String, ModelTierSlotOption>.from(
      state.modelSizeTierTags,
    );
    updatedTags[modelId] = slot;
    _tagMutationSeq[modelId] = seq;
    final updatedRoster = Map<ModelTierSlotOption, String?>.from(
      state.activeTierRoster,
    );
    for (final existingSlot in ModelTierSlotOption.values) {
      if (existingSlot != slot && updatedRoster[existingSlot] == modelId) {
        updatedRoster[existingSlot] = null;
        _userMutatedTierSlots.add(existingSlot);
        _slotMutationSeq[existingSlot] = seq;
      }
    }
    updatedRoster[slot] = modelId;
    _slotMutationSeq[slot] = seq;
    state = state.copyWith(
      modelSizeTierTags: updatedTags,
      activeTierRoster: updatedRoster,
    );
    _schedulePersistTierState();
  }

  /// Updates the per-model context window length in tokens for [modelId].
  void setModelContextLength(String modelId, int contextTokens) {
    final updatedLengths = Map<String, int>.from(state.modelContextLengths);
    updatedLengths[modelId] = contextTokens;
    state = state.copyWith(modelContextLengths: updatedLengths);
    _schedulePersistTierState();
  }

  /// Removes a remote catalogue model from `[[model_tiers.remote_models]]` and deletes its vault entry.
  Future<bool> removeRemoteCatalogueModel(String modelId) {
    final String cleanId = _stripUiCloudPrefix(modelId);
    if (cleanId.isEmpty) {
      return Future<bool>.error(
        ArgumentError.value(
          modelId,
          'modelId',
          'Remote catalogue model ID must not be empty.',
        ),
      );
    }
    return _enqueue(
        () => _removeRemoteCatalogueModelUnlocked(modelId, cleanId));
  }

  Future<bool> _removeRemoteCatalogueModelUnlocked(
    String modelId,
    String cleanId,
  ) async {
    bool removedInRust = false;
    final RemoveRemoteModelFfiCallback? removeOverride = _removeFfiOverride;
    if (removeOverride != null) {
      try {
        removedInRust = await removeOverride(cleanId);
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[UnifiedTierCatalogueNotifier] removeRemoteCatalogueModel failed: $err\n$stackTrace',
        );
        rethrow;
      }
    } else if (frb_gen.isRealRustLibBridgeReady) {
      try {
        removedInRust =
            await frb_catalogue.removeRemoteCatalogueModel(id: cleanId);
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[UnifiedTierCatalogueNotifier] removeRemoteCatalogueModel failed: $err\n$stackTrace',
        );
        rethrow;
      }
    }
    final SecureTokenStorage? tokenStore = _secureTokenStorage;
    if (!frb_gen.isRealRustLibBridgeReady && tokenStore != null) {
      await tokenStore.deleteRemoteModelApiKey(cleanId);
    }
    final int seq = ++_mutationSeq;
    final String uiId = _toUiCloudId(cleanId);
    _userRemovedCloudIds.add(uiId);
    final bool removedLocal = state.cloudCatalogueModels.containsKey(modelId) ||
        state.cloudCatalogueModels.containsKey(uiId);
    final updatedCloud = Map<String, String>.from(state.cloudCatalogueModels)
      ..remove(modelId)
      ..remove(uiId);
    final updatedEndpoints = Map<String, String>.from(state.cloudModelEndpoints)
      ..remove(modelId)
      ..remove(uiId);
    final updatedPresets = Map<String, String>.from(state.cloudModelPresets)
      ..remove(modelId)
      ..remove(uiId);
    final updatedTags =
        Map<String, ModelTierSlotOption>.from(state.modelSizeTierTags)
          ..remove(modelId)
          ..remove(uiId);
    _tagMutationSeq[modelId] = seq;
    _tagMutationSeq[uiId] = seq;
    final updatedLengths = Map<String, int>.from(state.modelContextLengths)
      ..remove(modelId)
      ..remove(uiId);
    final updatedRoster = Map<ModelTierSlotOption, String?>.from(
      state.activeTierRoster,
    );
    for (final slot in ModelTierSlotOption.values) {
      if (updatedRoster[slot] == modelId || updatedRoster[slot] == uiId) {
        updatedRoster[slot] = null;
        _slotMutationSeq[slot] = seq;
      }
    }
    if (mounted) {
      state = state.copyWith(
        cloudCatalogueModels: updatedCloud,
        cloudModelEndpoints: updatedEndpoints,
        cloudModelPresets: updatedPresets,
        modelSizeTierTags: updatedTags,
        modelContextLengths: updatedLengths,
        activeTierRoster: updatedRoster,
      );
    }
    final SettingsConfigGateway? gateway = _gateway;
    if (!frb_gen.isRealRustLibBridgeReady && gateway != null) {
      try {
        await gateway.applyPatch(SettingsTierPatch.removeRemoteModel(cleanId));
      } on Object catch (err, st) {
        debugPrint(
          '[UnifiedTierCatalogueNotifier] removeRemoteModel patch ($cleanId) skipped: $err\n$st',
        );
      }
    }
    await _persistTierStateToRustConfigUnlocked();
    return removedInRust || removedLocal;
  }

  void _applyLocalActiveTierState(
    ModelTierSlotOption slot,
    String? modelId, {
    int? mutationSeq,
  }) {
    final int seq = mutationSeq ?? ++_mutationSeq;
    final updated = Map<ModelTierSlotOption, String?>.from(
      state.activeTierRoster,
    );
    if (modelId != null) {
      for (final existingSlot in ModelTierSlotOption.values) {
        if (existingSlot != slot && updated[existingSlot] == modelId) {
          updated[existingSlot] = null;
          _userMutatedTierSlots.add(existingSlot);
          _slotMutationSeq[existingSlot] = seq;
        }
      }
    }
    updated[slot] = modelId;
    _userMutatedTierSlots.add(slot);
    _slotMutationSeq[slot] = seq;
    final updatedTags = Map<String, ModelTierSlotOption>.from(
      state.modelSizeTierTags,
    );
    if (modelId != null) {
      updatedTags[modelId] = slot;
      _tagMutationSeq[modelId] = seq;
    }
    state = state.copyWith(
      activeTierRoster: updated,
      modelSizeTierTags: updatedTags,
    );
  }

  /// Calls `set_active_tier_model` enforcing at most 1 active model per tier and locality checks (`L116.D.1`).
  Future<void> setActiveTierModel(
    ModelTierSlotOption slot,
    String? modelId,
  ) {
    if (modelId != null && modelId.startsWith(_cloudIdPrefix) != slot.isCloud) {
      return Future<void>.value();
    }
    if (_opQueue == null &&
        _setActiveTierFfiOverride == null &&
        !frb_gen.isRealRustLibBridgeReady &&
        _gateway == null) {
      _applyLocalActiveTierState(slot, modelId);
      return Future<void>.value();
    }
    return _enqueue(() => _setActiveTierModelUnlocked(slot, modelId));
  }

  Future<void> _setActiveTierModelUnlocked(
    ModelTierSlotOption slot,
    String? modelId,
  ) async {
    final bool hadPriorSlotKey = state.activeTierRoster.containsKey(slot);
    final String? priorSlotModel = state.activeTierRoster[slot];
    final bool wasSlotMutated = _userMutatedTierSlots.contains(slot);
    final Map<ModelTierSlotOption, bool> clearedSlotsWasMutated =
        <ModelTierSlotOption, bool>{};
    if (modelId != null) {
      for (final ModelTierSlotOption existingSlot
          in ModelTierSlotOption.values) {
        if (existingSlot != slot &&
            state.activeTierRoster[existingSlot] == modelId) {
          clearedSlotsWasMutated[existingSlot] =
              _userMutatedTierSlots.contains(existingSlot);
        }
      }
    }
    final bool hadPriorTag =
        modelId != null && state.modelSizeTierTags.containsKey(modelId);
    final ModelTierSlotOption? priorTag =
        modelId != null ? state.modelSizeTierTags[modelId] : null;
    final int opSeq = ++_mutationSeq;

    _applyLocalActiveTierState(slot, modelId, mutationSeq: opSeq);
    final SetActiveTierModelFfiCallback? setTierOverride =
        _setActiveTierFfiOverride;
    if (setTierOverride != null || frb_gen.isRealRustLibBridgeReady) {
      try {
        final String? cleanId = (modelId != null && modelId.trim().isNotEmpty)
            ? _stripUiCloudPrefix(modelId)
            : null;
        final SetActiveTierModelFfiCallback fn =
            setTierOverride ?? frb_catalogue.setActiveTierModel;
        await fn(
          tier: slot.slug,
          modelId: cleanId,
        );
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[UnifiedTierCatalogueNotifier] setActiveTierModel failed: $err\n$stackTrace',
        );
        _rollbackActiveTierSlotMutation(
          slot: slot,
          modelId: modelId,
          opSeq: opSeq,
          hadPriorSlotKey: hadPriorSlotKey,
          priorSlotModel: priorSlotModel,
          wasSlotMutated: wasSlotMutated,
          clearedSlotsWasMutated: clearedSlotsWasMutated,
          hadPriorTag: hadPriorTag,
          priorTag: priorTag,
        );
        rethrow;
      }
    }
    await _persistTierStateToRustConfigUnlocked();
  }

  void _rollbackActiveTierSlotMutation({
    required ModelTierSlotOption slot,
    required String? modelId,
    required int opSeq,
    required bool hadPriorSlotKey,
    required String? priorSlotModel,
    required bool wasSlotMutated,
    required Map<ModelTierSlotOption, bool> clearedSlotsWasMutated,
    required bool hadPriorTag,
    required ModelTierSlotOption? priorTag,
  }) {
    if (_slotMutationSeq[slot] == opSeq && !wasSlotMutated) {
      _userMutatedTierSlots.remove(slot);
    }
    for (final MapEntry<ModelTierSlotOption, bool> cleared
        in clearedSlotsWasMutated.entries) {
      if (_slotMutationSeq[cleared.key] == opSeq && !cleared.value) {
        _userMutatedTierSlots.remove(cleared.key);
      }
    }
    if (!mounted) {
      return;
    }
    final Map<ModelTierSlotOption, String?> rolledRoster =
        Map<ModelTierSlotOption, String?>.from(state.activeTierRoster);
    final Map<String, ModelTierSlotOption> rolledTags =
        Map<String, ModelTierSlotOption>.from(state.modelSizeTierTags);
    if (_slotMutationSeq[slot] == opSeq) {
      if (hadPriorSlotKey) {
        rolledRoster[slot] = priorSlotModel;
      } else {
        rolledRoster.remove(slot);
      }
    }
    for (final MapEntry<ModelTierSlotOption, bool> cleared
        in clearedSlotsWasMutated.entries) {
      if (_slotMutationSeq[cleared.key] == opSeq && modelId != null) {
        rolledRoster[cleared.key] = modelId;
      }
    }
    if (modelId != null && _tagMutationSeq[modelId] == opSeq) {
      if (hadPriorTag && priorTag != null) {
        rolledTags[modelId] = priorTag;
      } else {
        rolledTags.remove(modelId);
      }
    }
    state = state.copyWith(
      activeTierRoster: rolledRoster,
      modelSizeTierTags: rolledTags,
    );
  }

  String _resolveAndValidateEndpointUrl(
    CloudProviderPresetOption preset,
    String endpointUrl,
  ) {
    final String effective = endpointUrl.trim().isNotEmpty
        ? endpointUrl.trim()
        : preset.defaultEndpointUrl.trim();
    final String? canonicalHost = extractCanonicalRemoteEndpointHost(effective);
    if (canonicalHost == null) {
      throw ArgumentError(
        'endpointUrl must be a valid http:// or https:// URL for preset "${preset.slug}".',
      );
    }
    if (RemoteEndpointProbe.isBlockedSsrfOrMetadataHost(canonicalHost)) {
      throw ArgumentError(
        'endpointUrl host "$canonicalHost" is a blocked metadata, link-local, or unspecified address.',
      );
    }
    return effective;
  }

  /// Calls `probe_remote_model_endpoint` to auto-discover `context_window`, multimodal flags, and suggested tier (`L116.D.1`).
  Future<String> probeRemoteModelEndpoint({
    required CloudProviderPresetOption preset,
    required String endpointUrl,
    required String remoteModelId,
    String? apiKey,
    String? customDisplayName,
  }) async {
    final String cleanModelId = remoteModelId.trim();
    if (cleanModelId.isEmpty) {
      throw ArgumentError(
        'remoteModelId must not be empty; specify an explicit provider model identifier.',
      );
    }
    final String effectiveEndpoint =
        _resolveAndValidateEndpointUrl(preset, endpointUrl);
    final String display =
        (customDisplayName != null && customDisplayName.trim().isNotEmpty)
            ? customDisplayName.trim()
            : preset.fallbackDisplayName(effectiveEndpoint, cleanModelId);
    final ProbeRemoteEndpointFfiCallback? probeOverride = _probeFfiOverride;
    if (probeOverride != null || frb_gen.isRealRustLibBridgeReady) {
      try {
        final ProbeRemoteEndpointFfiCallback fn =
            probeOverride ?? frb_catalogue.probeRemoteModelEndpoint;
        await fn(
          preset: preset.slug,
          endpointUrl: effectiveEndpoint,
          remoteModelId: cleanModelId,
          apiKey: apiKey,
          customDisplayName: customDisplayName,
        );
        final String summary = 'Probed $display';
        state = state.copyWith(lastProbeSummary: summary);
        return summary;
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[UnifiedTierCatalogueNotifier] probeRemoteModelEndpoint failed: $err\n$stackTrace',
        );
        state = state.copyWith(lastProbeSummary: 'Probe failed: $err');
        rethrow;
      }
    }
    final bool reachable = await RemoteEndpointProbe.probeRemoteModelEndpoint(
      effectiveEndpoint,
      apiKey ?? '',
    );
    if (!reachable) {
      final String failure = 'Probe failed: unreachable endpoint $display';
      state = state.copyWith(lastProbeSummary: failure);
      throw StateError(failure);
    }
    final String summary = 'Probed $display';
    state = state.copyWith(lastProbeSummary: summary);
    return summary;
  }

  /// Calls `add_remote_catalogue_model` to register a cloud endpoint in the unified model list (`L116.D.1`).
  Future<String> addRemoteCatalogueModel({
    required CloudProviderPresetOption preset,
    required String remoteModelId,
    required String endpointUrl,
    String? apiKey,
    String? displayName,
    ModelTierSlotOption? assignActiveTier,
    int? contextWindowTokens,
    Set<ModelUseCaseTagOption> useCaseTags = const <ModelUseCaseTagOption>{},
  }) =>
      _enqueue(
        () => _addRemoteCatalogueModelUnlocked(
          preset: preset,
          remoteModelId: remoteModelId,
          endpointUrl: endpointUrl,
          apiKey: apiKey,
          displayName: displayName,
          assignActiveTier: assignActiveTier,
          contextWindowTokens: contextWindowTokens,
          useCaseTags: useCaseTags,
        ),
      );

  Future<String> _addRemoteCatalogueModelUnlocked({
    required CloudProviderPresetOption preset,
    required String remoteModelId,
    required String endpointUrl,
    String? apiKey,
    String? displayName,
    ModelTierSlotOption? assignActiveTier,
    int? contextWindowTokens,
    required Set<ModelUseCaseTagOption> useCaseTags,
  }) async {
    final String cleanModelId = remoteModelId.trim();
    if (cleanModelId.isEmpty) {
      throw ArgumentError(
        'remoteModelId must not be empty; specify an explicit provider model identifier.',
      );
    }
    final String effectiveEndpoint =
        _resolveAndValidateEndpointUrl(preset, endpointUrl);
    final List<String> tagSlugs =
        useCaseTags.map((t) => t.slug).toList(growable: false);
    final frb_catalogue.RemoteModelRegistrationDto dto =
        frb_catalogue.RemoteModelRegistrationDto(
      preset: preset.slug,
      endpointUrl: effectiveEndpoint,
      remoteModelId: cleanModelId,
      displayName: displayName,
      apiKey: apiKey,
      contextWindow: contextWindowTokens,
      assignActiveTier: assignActiveTier?.slug,
      useCaseTags: tagSlugs,
    );
    String? canonicalRegisteredId;
    final RegisterRemoteModelFfiCallback? registerOverride =
        _registerFfiOverride;
    if (registerOverride != null) {
      try {
        canonicalRegisteredId = await registerOverride(dto);
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[UnifiedTierCatalogueNotifier] addRemoteCatalogueModel failed: $err\n$stackTrace',
        );
        rethrow;
      }
    } else if (frb_gen.isRealRustLibBridgeReady) {
      try {
        canonicalRegisteredId =
            await frb_catalogue.addRemoteCatalogueModel(dto: dto);
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[UnifiedTierCatalogueNotifier] addRemoteCatalogueModel failed: $err\n$stackTrace',
        );
        rethrow;
      }
    }
    final String id = (canonicalRegisteredId != null &&
            canonicalRegisteredId.trim().isNotEmpty)
        ? _toUiCloudId(canonicalRegisteredId)
        : _toUiCloudId('${preset.slug}/$cleanModelId');
    final String cleanRegisteredId = _stripUiCloudPrefix(id);
    final String cleanApiKey = (apiKey ?? '').trim();
    final SecureTokenStorage? tokenStore = _secureTokenStorage;
    if (!frb_gen.isRealRustLibBridgeReady &&
        tokenStore != null &&
        cleanApiKey.isNotEmpty &&
        !_isPointerSecretRef(cleanApiKey)) {
      await tokenStore.writeRemoteModelApiKey(cleanRegisteredId, cleanApiKey);
    }
    _userRemovedCloudIds.remove(id);
    final String resolvedName =
        (displayName != null && displayName.trim().isNotEmpty)
            ? displayName.trim()
            : preset.fallbackDisplayName(effectiveEndpoint, cleanModelId);
    final updatedCloud = Map<String, String>.from(state.cloudCatalogueModels)
      ..[id] = resolvedName;
    final updatedEndpoints = Map<String, String>.from(state.cloudModelEndpoints)
      ..[id] = effectiveEndpoint;
    final updatedPresets = Map<String, String>.from(state.cloudModelPresets)
      ..[id] = preset.slug;
    final updatedRoster = Map<ModelTierSlotOption, String?>.from(
      state.activeTierRoster,
    );
    final updatedTags = Map<String, ModelTierSlotOption>.from(
      state.modelSizeTierTags,
    );
    if (assignActiveTier != null) {
      final int seq = ++_mutationSeq;
      updatedRoster[assignActiveTier] = id;
      updatedTags[id] = assignActiveTier;
      _userMutatedTierSlots.add(assignActiveTier);
      _slotMutationSeq[assignActiveTier] = seq;
      _tagMutationSeq[id] = seq;
    }
    final updatedLengths = Map<String, int>.from(state.modelContextLengths);
    if (contextWindowTokens != null && contextWindowTokens > 0) {
      updatedLengths[id] = contextWindowTokens;
    }
    if (mounted) {
      state = state.copyWith(
        cloudCatalogueModels: updatedCloud,
        cloudModelEndpoints: updatedEndpoints,
        cloudModelPresets: updatedPresets,
        activeTierRoster: updatedRoster,
        modelSizeTierTags: updatedTags,
        modelContextLengths: updatedLengths,
      );
    }
    final SettingsConfigGateway? gateway = _gateway;
    if (!frb_gen.isRealRustLibBridgeReady && gateway != null) {
      try {
        await gateway.applyPatch(
          SettingsTierPatch.upsertRemoteModel(
            frb_config.ConfigRemoteModelEntryDto(
              id: cleanRegisteredId,
              displayName: resolvedName,
              preset: preset.slug,
              endpointUrl: effectiveEndpoint,
              remoteModelId: cleanModelId,
              hasApiKey: cleanApiKey.isNotEmpty,
              contextWindow:
                  (contextWindowTokens != null && contextWindowTokens > 0)
                      ? contextWindowTokens
                      : null,
              candidateTiers: assignActiveTier != null
                  ? <String>[assignActiveTier.slug]
                  : const <String>[],
              useCaseTags: tagSlugs,
            ),
          ),
        );
      } on Object catch (err, st) {
        debugPrint(
          '[UnifiedTierCatalogueNotifier] upsertRemoteModel patch ($cleanRegisteredId) skipped: $err\n$st',
        );
      }
    }
    await _persistTierStateToRustConfigUnlocked();
    return id;
  }

  Future<void> setSubagentRoleTier(String role, ModelTierSlotOption slot) {
    final String? canonicalRole = canonicalizeSubagentRole(role);
    if (canonicalRole == null) {
      debugPrint(
        '[UnifiedTierCatalogueNotifier] ignoring unknown subagent role: $role',
      );
      return Future<void>.value();
    }
    _userMutatedSubagentRoles.add(canonicalRole);
    final next = Map<String, ModelTierSlotOption>.from(
      state.subagentTierMatrix,
    );
    next[canonicalRole] = slot;
    state = state.copyWith(subagentTierMatrix: next);
    if (_gateway == null &&
        !frb_gen.isRealRustLibBridgeReady &&
        _opQueue == null) {
      return Future<void>.value();
    }
    return _enqueue(_persistTierStateToRustConfigUnlocked);
  }

  void _applyLocalOsModelToggle(
    String modelId,
    bool enabled, {
    int? mutationSeq,
  }) {
    final int seq = mutationSeq ?? ++_mutationSeq;
    final next = Map<String, bool>.from(state.osSystemModelsEnabled);
    next[modelId] = enabled;
    _osModelMutationSeq[modelId] = seq;
    final nextRoster = Map<ModelTierSlotOption, String?>.from(
      state.activeTierRoster,
    );
    if (!enabled) {
      for (final slot in ModelTierSlotOption.values) {
        if (nextRoster[slot] == modelId) {
          nextRoster[slot] = null;
          _userMutatedTierSlots.add(slot);
          _slotMutationSeq[slot] = seq;
        }
      }
    }
    state = state.copyWith(
      osSystemModelsEnabled: next,
      activeTierRoster: nextRoster,
    );
  }

  /// Enables or disables an on-device OS NPU foundation model (`os/apple-foundation-models`, `os/android-gemini-nano`).
  Future<void> toggleOsSystemModelEnabled(String modelId, bool enabled) {
    if (_opQueue == null &&
        _setOsSystemModelFfiOverride == null &&
        !frb_gen.isRealRustLibBridgeReady &&
        _gateway == null) {
      _applyLocalOsModelToggle(modelId, enabled);
      return Future<void>.value();
    }
    return _enqueue(
      () => _toggleOsSystemModelEnabledUnlocked(modelId, enabled),
    );
  }

  Future<void> _toggleOsSystemModelEnabledUnlocked(
    String modelId,
    bool enabled,
  ) async {
    final bool hadPriorOsKey = state.osSystemModelsEnabled.containsKey(modelId);
    final bool? priorOsEnabled = state.osSystemModelsEnabled[modelId];
    final Map<ModelTierSlotOption, bool> clearedSlotsWasMutated =
        <ModelTierSlotOption, bool>{};
    if (!enabled) {
      for (final ModelTierSlotOption slot in ModelTierSlotOption.values) {
        if (state.activeTierRoster[slot] == modelId) {
          clearedSlotsWasMutated[slot] = _userMutatedTierSlots.contains(slot);
        }
      }
    }
    final int opSeq = ++_mutationSeq;

    _applyLocalOsModelToggle(modelId, enabled, mutationSeq: opSeq);
    final SetOsSystemModelEnabledFfiCallback? osToggleOverride =
        _setOsSystemModelFfiOverride;
    if (osToggleOverride != null || frb_gen.isRealRustLibBridgeReady) {
      final SetOsSystemModelEnabledFfiCallback fn =
          osToggleOverride ?? frb_catalogue.setOsSystemModelEnabled;
      try {
        await fn(
          id: modelId,
          enabled: enabled,
        );
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[UnifiedTierCatalogueNotifier] setOsSystemModelEnabled failed: $err\n$stackTrace',
        );
        for (final MapEntry<ModelTierSlotOption, bool> cleared
            in clearedSlotsWasMutated.entries) {
          if (_slotMutationSeq[cleared.key] == opSeq && !cleared.value) {
            _userMutatedTierSlots.remove(cleared.key);
          }
        }
        if (mounted) {
          final Map<String, bool> rolledOs =
              Map<String, bool>.from(state.osSystemModelsEnabled);
          if (_osModelMutationSeq[modelId] == opSeq) {
            if (hadPriorOsKey && priorOsEnabled != null) {
              rolledOs[modelId] = priorOsEnabled;
            } else {
              rolledOs.remove(modelId);
            }
          }
          final Map<ModelTierSlotOption, String?> rolledRoster =
              Map<ModelTierSlotOption, String?>.from(state.activeTierRoster);
          for (final MapEntry<ModelTierSlotOption, bool> cleared
              in clearedSlotsWasMutated.entries) {
            if (_slotMutationSeq[cleared.key] == opSeq) {
              rolledRoster[cleared.key] = modelId;
            }
          }
          state = state.copyWith(
            osSystemModelsEnabled: rolledOs,
            activeTierRoster: rolledRoster,
          );
        }
        return;
      }
    }
    await _persistTierStateToRustConfigUnlocked();
  }

  /// Synchronizes ready local models and configured cloud presets from onboarding
  /// directly into their corresponding [ModelTierSlotOption] slots in [activeTierRoster].
  void syncOnboardingTierSelections({
    required Iterable<String> readyLocalModelIds,
    Map<String, String> configuredCloudModels = const <String, String>{},
  }) {
    final int seq = ++_mutationSeq;
    final updatedRoster = Map<ModelTierSlotOption, String?>.from(
      state.activeTierRoster,
    );
    final updatedTags = Map<String, ModelTierSlotOption>.from(
      state.modelSizeTierTags,
    );
    final updatedCloud = Map<String, String>.from(state.cloudCatalogueModels);

    for (final rawId in readyLocalModelIds) {
      final String id = rawId.trim();
      if (id.isEmpty || id.startsWith(_cloudIdPrefix)) {
        continue;
      }
      final ModelTierSlotOption slot = state.tierTagFor(id, isCloud: false);
      if (!slot.isCloud) {
        updatedRoster[slot] = id;
        updatedTags[id] = slot;
        _userMutatedTierSlots.add(slot);
        _slotMutationSeq[slot] = seq;
        _tagMutationSeq[id] = seq;
      }
    }

    for (final MapEntry<String, String> entry
        in configuredCloudModels.entries) {
      final String rawKey = entry.key.trim();
      if (rawKey.isEmpty) {
        continue;
      }
      final String id = _toUiCloudId(rawKey);
      _userRemovedCloudIds.remove(id);
      final String label =
          entry.value.trim().isNotEmpty ? entry.value.trim() : id;
      updatedCloud[id] = label;
      final ModelTierSlotOption slot = state.tierTagFor(id, isCloud: true);
      if (slot.isCloud) {
        updatedRoster[slot] = id;
        updatedTags[id] = slot;
        _userMutatedTierSlots.add(slot);
        _slotMutationSeq[slot] = seq;
        _tagMutationSeq[id] = seq;
      }
    }

    state = state.copyWith(
      activeTierRoster: updatedRoster,
      modelSizeTierTags: updatedTags,
      cloudCatalogueModels: updatedCloud,
    );
    _schedulePersistTierState();
  }
}

final unifiedTierCatalogueProvider = StateNotifierProvider<
    UnifiedTierCatalogueNotifier, UnifiedTierCatalogueState>(
  (ref) => UnifiedTierCatalogueNotifier(
    gateway: ref.watch(settingsConfigGatewayProvider),
    secureTokenStorage: ref.watch(secureTokenStorageProvider),
  ),
);
