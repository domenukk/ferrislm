import 'dart:async';
import 'package:flutter/foundation.dart' show kIsWeb, kReleaseMode;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/services/known_hub_aliases_generated.dart';
import '../../../core/services/remote_endpoint_probe.dart';
import '../../../core/services/webgpu_worker_providers.dart'
    show hfBrowserDownloadProvider;
import '../../composer/chat_composer.dart' show ComposerRoutingOverrideState;
import '../../composer/presentation/widgets/attachment_dialog_helpers.dart';
import '../../composer/providers/composer_provider.dart';
import '../../model/models/model_item.dart';
import '../../model/presentation/cloud_tier_controls.dart';
import '../../model/presentation/onboarding_download_state_resolver.dart';
import '../../model/presentation/onboarding_wizard_modal.dart';
import '../../model/providers/hf_browser_download_notifier.dart'
    show HfBrowserDownloadNotifier, HfBrowserDownloadState;
import '../../model/providers/model_manager_provider.dart';
import '../../settings/models/settings_state.dart';
import '../../settings/presentation/backend_picker.dart';
import '../../settings/providers/settings_provider.dart';
import '../providers/chat_provider.dart';
import 'empty_chat_hardware_advisor.dart' show hardwareProbeProvider;

/// Actionable setup prompt surfaced when attempting to submit a turn with no ready model.
const String kZeroModelGuardPrompt =
    'Download or connect a model to start chatting';

/// Concise zero-model composer hint used on narrow phone viewports so the
/// placeholder never truncates mid-word.
const String kZeroModelGuardPromptCompact = 'Add a model to chat';

/// Returns true when at least one local, remote, or cloud inference model is ready for turns.
bool hasReadyInferenceModel({
  required ModelManagerState modelState,
  required SettingsState settings,
  required UnifiedTierCatalogueState tierState,
  ComposerState? composer,
  String? selectedModelOverride,
  required ComposerRoutingOverrideState routingState,
  HfBrowserDownloadState? hfDownloadState,
  bool isWeb = kIsWeb,
  bool isReleaseMode = kReleaseMode,
}) {
  if (modelState.hasActiveModel || (!isReleaseMode && settings.demoMode)) {
    return true;
  }
  if (isWeb && (hfDownloadState?.isVerifiedInOpfs ?? false)) {
    final bool catalogueExplicitlyEmpty =
        modelState.catalogueState == ModelCatalogueLoadState.loaded &&
            !modelState.models.any(
              (ModelItem m) => m.isLocalWeightsModel && m.isReady,
            );
    if (!catalogueExplicitlyEmpty) {
      return true;
    }
  }
  if (settings.isRemoteBackend ||
      settings.backendMode == InferenceBackendMode.remoteServer) {
    return true;
  }
  final String? explicitOverride =
      (selectedModelOverride ?? composer?.selectedModelOverride)?.trim();
  if (explicitOverride != null && explicitOverride.isNotEmpty) {
    if (explicitOverride.startsWith('cloud:')) {
      if (tierState.cloudCatalogueModels.containsKey(explicitOverride) ||
          modelState.models.any(
            (ModelItem m) => m.id == explicitOverride && m.isReady,
          )) {
        return true;
      }
    } else if (tierState.cloudCatalogueModels.containsKey(explicitOverride) ||
        modelState.models.any(
          (ModelItem m) =>
              ModelManagerNotifier.matchesModelId(m, explicitOverride) &&
              m.isReady,
        )) {
      return true;
    }
  }
  final String? pinnedTier = routingState.pinnedTier;
  if (pinnedTier == ModelTierSlotOption.smallCloud.slug ||
      pinnedTier == ModelTierSlotOption.largeCloud.slug) {
    final ModelTierSlotOption slot =
        pinnedTier == ModelTierSlotOption.smallCloud.slug
            ? ModelTierSlotOption.smallCloud
            : ModelTierSlotOption.largeCloud;
    final String? assigned = tierState.activeTierRoster[slot]?.trim();
    if (assigned != null &&
        assigned.isNotEmpty &&
        tierState.cloudCatalogueModels.containsKey(assigned)) {
      return true;
    }
  }
  if (tierState.cloudCatalogueModels.isNotEmpty) {
    return true;
  }
  final bool hasConfiguredReadyOsModel = modelState.models.any(
    (ModelItem m) =>
        m.isOsSystemModel &&
        m.isReady &&
        (tierState.osSystemModelsEnabled[m.id] == true) &&
        (settings.hasCompletedOnboarding ||
            tierState.activeTierRoster.values.any(
              (String? assigned) =>
                  assigned != null &&
                  ModelManagerNotifier.matchesModelId(m, assigned),
            )),
  );
  if (hasConfiguredReadyOsModel) {
    return true;
  }
  return false;
}

/// Opens the [OnboardingWizardModal] dialog and persists onboarding completion
/// when the user selects a model to download or connects a remote server.
Future<void> showOnboardingWizardDialog(
  BuildContext context,
  WidgetRef ref, {
  String title = StringConstants.onboardingWizardTitle,
  String submitLabel = StringConstants.onboardingStartChattingButton,
  bool completeOnboardingOnFinish = true,
  void Function(OnboardingPathway pathway, String value)? onCompletedToast,
}) {
  final ModelManagerNotifier modelNotifier =
      ref.read(modelManagerProvider.notifier);
  final HfBrowserDownloadNotifier? hfDownloadNotifier =
      kIsWeb ? ref.read(hfBrowserDownloadProvider.notifier) : null;
  final ConfigProjectionNotifier settingsNotifier =
      ref.read(settingsProvider.notifier);
  final UnifiedTierCatalogueNotifier tierNotifier =
      ref.read(unifiedTierCatalogueProvider.notifier);
  final ComposerNotifier composerNotifier = ref.read(composerProvider.notifier);
  final ChatNotifier chatNotifier = ref.read(chatProvider.notifier);
  bool completed = false;
  return ModalGate.show<void>(
    context: context,
    builder: (BuildContext dialogContext) => ModalGateDisposeGuard(
      isCompleted: () => completed,
      child: Dialog(
        backgroundColor: Colors.transparent,
        insetPadding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingLarge,
        ),
        child: ConstrainedBox(
          constraints: const BoxConstraints(
            maxWidth: 580.0,
            maxHeight: OnboardingWizardModal.maxModalHeight,
          ),
          child: Consumer(
            builder: (BuildContext consumerContext, WidgetRef dialogRef, _) =>
                buildConnectedOnboardingWizardModal(
              dialogContext,
              dialogRef,
              title: title,
              submitLabel: submitLabel,
              completeOnboardingOnFinish: completeOnboardingOnFinish,
              onCompletedToast: onCompletedToast,
              modelNotifier: modelNotifier,
              hfDownloadNotifier: hfDownloadNotifier,
              settingsNotifier: settingsNotifier,
              tierNotifier: tierNotifier,
              composerNotifier: composerNotifier,
              chatNotifier: chatNotifier,
            ),
          ),
        ),
      ),
    ),
  ).whenComplete(() {
    completed = true;
  });
}

/// Shared connected [OnboardingWizardModal] builder reused by both first-run onboarding
/// (`showOnboardingWizardDialog`) and `ModelManagerScreen` import dialog (SSOT).
Widget buildConnectedOnboardingWizardModal(
  BuildContext dialogContext,
  WidgetRef dialogRef, {
  required ModelManagerNotifier modelNotifier,
  required HfBrowserDownloadNotifier? hfDownloadNotifier,
  required ConfigProjectionNotifier settingsNotifier,
  required UnifiedTierCatalogueNotifier tierNotifier,
  required ComposerNotifier composerNotifier,
  required ChatNotifier chatNotifier,
  String title = StringConstants.onboardingWizardTitle,
  String submitLabel = StringConstants.onboardingStartChattingButton,
  bool completeOnboardingOnFinish = true,
  void Function(OnboardingPathway pathway, String value)? onCompletedToast,
}) {
  final modelState = dialogRef.watch(modelManagerProvider);
  final probe = dialogRef.watch(hardwareProbeProvider);
  final hfDownloadState =
      kIsWeb ? dialogRef.watch(hfBrowserDownloadProvider) : null;
  return OnboardingWizardModal(
    title: title,
    submitLabel: submitLabel,
    hardwareProbe: probe,
    isModelDownloaded: (String modelId) =>
        (kIsWeb && (hfDownloadState?.isModelVerified(modelId) ?? false)) ||
        OnboardingDownloadStateResolver.isModelDownloaded(
          modelId,
          modelState: modelState,
          hfDownloadState: hfDownloadState,
          isWeb: kIsWeb,
        ),
    isModelDownloading: (String modelId) =>
        (kIsWeb && (hfDownloadState?.isModelDownloading(modelId) ?? false)) ||
        OnboardingDownloadStateResolver.isModelDownloading(
          modelId,
          modelState: modelState,
          hfDownloadState: hfDownloadState,
          isWeb: kIsWeb,
        ),
    isModelDownloadPaused: (String modelId) =>
        (kIsWeb && (hfDownloadState?.isModelPaused(modelId) ?? false)) ||
        OnboardingDownloadStateResolver.isModelDownloadPaused(
          modelId,
          modelState: modelState,
          hfDownloadState: hfDownloadState,
          isWeb: kIsWeb,
        ),
    downloadProgress: (String modelId) {
      if (kIsWeb && hfDownloadState != null) {
        final entry = hfDownloadState.entryForModel(modelId);
        if (entry != null) {
          return entry.progressFraction;
        }
      }
      return OnboardingDownloadStateResolver.resolveProgress(
        modelId,
        modelState: modelState,
        hfDownloadState: hfDownloadState,
        isWeb: kIsWeb,
      );
    },
    downloadStatusDetail: (String modelId) =>
        OnboardingDownloadStateResolver.formatStatusDetail(
      modelId,
      modelState: modelState,
      hfDownloadState: hfDownloadState,
      isWeb: kIsWeb,
    ),
    onDownloadModel: (String modelId) {
      if (kIsWeb && hfDownloadNotifier != null) {
        final repoId = KnownHubAliases.tryResolve(modelId)?.repo ?? modelId;
        unawaited(hfDownloadNotifier.startDownload(repoId: repoId));
      } else {
        modelNotifier.downloadModel(modelId);
      }
    },
    onPauseDownload: (String modelId) => unawaited(
      OnboardingDownloadStateResolver.pauseDownload(
        modelId,
        modelNotifier: modelNotifier,
        hfDownloadNotifier: hfDownloadNotifier,
        isWeb: kIsWeb,
      ),
    ),
    onCancelDownload: (String modelId) => unawaited(
      OnboardingDownloadStateResolver.cancelDownload(
        modelId,
        modelNotifier: modelNotifier,
        hfDownloadNotifier: hfDownloadNotifier,
        isWeb: kIsWeb,
      ),
    ),
    onTestConnection: RemoteEndpointProbe.probeRemoteModelEndpoint,
    onSaveApiKey: (String apiKey) {
      if (apiKey.trim().isNotEmpty) {
        settingsNotifier.setBearerToken(apiKey.trim());
      }
    },
    onConfiguredTierModels: (
      List<String> readyLocals,
      Map<String, String> cloudEntries,
    ) {
      tierNotifier.syncOnboardingTierSelections(
        readyLocalModelIds: readyLocals,
        configuredCloudModels: cloudEntries,
      );
    },
    onRegisterCloudSlotModel: ({
      required ModelTierSlotOption slot,
      required CloudProviderPresetOption preset,
      required String remoteModelId,
      required String endpointUrl,
      String? apiKey,
    }) =>
        tierNotifier.addRemoteCatalogueModel(
      preset: preset,
      remoteModelId: remoteModelId,
      endpointUrl: endpointUrl,
      apiKey: apiKey,
      assignActiveTier: slot,
    ),
    onConfigureRemoteServer: ({
      required String endpointUrl,
      required String remoteModelId,
      required String apiKey,
      required ModelTierSlotOption slot,
    }) async {
      final CloudProviderPresetOption preset =
          CloudProviderPresetOption.detectFromUrlAndToken(
        url: endpointUrl,
        token: apiKey,
      );
      final String registeredId = await tierNotifier.addRemoteCatalogueModel(
        preset: preset,
        remoteModelId: remoteModelId,
        endpointUrl: endpointUrl,
        apiKey: apiKey.isEmpty ? null : apiKey,
        assignActiveTier: slot,
      );
      await settingsNotifier
          .setRemoteProvider(preset.remoteBackendProviderWire);
      await settingsNotifier.setRemoteUrl(endpointUrl);
      await settingsNotifier.setRemoteDefaultModel(remoteModelId);
      if (apiKey.trim().isNotEmpty) {
        await settingsNotifier.setBearerToken(apiKey.trim());
      }
      composerNotifier.setModelOverride(registeredId);
    },
    onRegisterLocalDiskModel: (String localPath) =>
        OnboardingDownloadStateResolver.registerLocalDiskPathWithError(
      localPath,
      modelNotifier: modelNotifier,
      tierNotifier: tierNotifier,
      composerNotifier: composerNotifier,
    ),
    onComplete: (OnboardingPathway pathway, String modelOrEndpoint) =>
        _completeOnboardingPathway(
      dialogContext: dialogContext,
      modelNotifier: modelNotifier,
      settingsNotifier: settingsNotifier,
      tierNotifier: tierNotifier,
      composerNotifier: composerNotifier,
      chatNotifier: chatNotifier,
      pathway: pathway,
      modelOrEndpoint: modelOrEndpoint,
      completeOnboardingOnFinish: completeOnboardingOnFinish,
      onCompletedToast: onCompletedToast,
    ),
  );
}

void _completeOnboardingPathway({
  required BuildContext dialogContext,
  required ModelManagerNotifier modelNotifier,
  required ConfigProjectionNotifier settingsNotifier,
  required UnifiedTierCatalogueNotifier tierNotifier,
  required ComposerNotifier composerNotifier,
  required ChatNotifier chatNotifier,
  required OnboardingPathway pathway,
  required String modelOrEndpoint,
  required bool completeOnboardingOnFinish,
  void Function(OnboardingPathway pathway, String value)? onCompletedToast,
}) {
  final String trimmed = modelOrEndpoint.trim();
  if (trimmed.isNotEmpty) {
    if (pathway == OnboardingPathway.remoteServer) {
      settingsNotifier.setRemoteUrl(trimmed);
      settingsNotifier.setBackendMode(InferenceBackendMode.remoteServer);
    } else if (pathway == OnboardingPathway.localDisk) {
      // Registration and validation already succeeded via onRegisterLocalDiskModel.
      unawaited(settingsNotifier.setLocalModelPath(trimmed));
    } else if (trimmed.startsWith('cloud:')) {
      tierNotifier.syncOnboardingTierSelections(
        readyLocalModelIds: const <String>[],
        configuredCloudModels: <String, String>{
          trimmed: resolveOnboardingCloudModelLabel(trimmed),
        },
      );
      composerNotifier.setModelOverride(trimmed);
    } else {
      modelNotifier.selectActiveModel(trimmed);
      tierNotifier.syncOnboardingTierSelections(
        readyLocalModelIds: <String>[trimmed],
      );
    }
    if (completeOnboardingOnFinish) {
      settingsNotifier.completeOnboarding();
    }
    onCompletedToast?.call(pathway, trimmed);
    unawaited(chatNotifier.drainQueuedTurnsIfModelReady());
  }
  if (dialogContext.mounted) {
    Navigator.of(dialogContext).pop();
  }
}
