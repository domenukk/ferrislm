import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/notifications/notification_coordinator.dart';
import '../../../../core/services/backend_service_provider.dart';
import '../../../../core/services/script_runner_service.dart';
import '../../../../rust/api/mirror/models.dart';
import '../../../chat/models/chat_message.dart';
import '../../../chat/models/chat_state.dart';
import '../../../chat/providers/chat_provider.dart';
import '../../../chat/providers/runs_provider.dart';
import '../../../composer/providers/composer_provider.dart';
import '../../../composer/providers/composer_routing_override_provider.dart';
import '../../../conversation/models/conversation_item.dart';
import '../../../conversation/providers/conversation_list_provider.dart';
import '../../../tasks/providers/scheduled_tasks_provider.dart';
import '../../models/model_item.dart';
import '../../providers/model_manager_provider.dart';
import '../cloud_tier_controls.dart';

/// Widget keys for the shared model delete and mid-stream switch dialogs.
const Key modelDeleteConfirmDialogKey = Key('model_delete_confirm_dialog');
const Key modelDeleteConfirmButtonKey = Key('model_delete_confirm_button');
const Key modelDeleteCancelButtonKey = Key('model_delete_cancel_button');
const Key modelDeleteRunningAgentWarningKey =
    Key('model_delete_running_agent_warning');
const Key modelDeleteActiveModelWarningKey =
    Key('model_delete_active_model_warning');
const Key modelDeleteLastModelWarningKey =
    Key('model_delete_last_model_warning');
const Key modelDeleteAutomationWarningKey =
    Key('model_delete_automation_warning');
const Key modelDeleteTierPinsWarningKey = Key('model_delete_tier_pins_warning');
const Key modelDeleteActiveDownloadWarningKey =
    Key('model_delete_active_download_warning');
const Key modelDeleteExternalNoticeKey = Key('model_delete_external_notice');
const Key modelDeleteStreamingSwitchDialogKey =
    Key('model_delete_streaming_switch_dialog');
const Key modelDeleteStreamingSwitchConfirmButtonKey =
    Key('model_delete_streaming_switch_confirm_button');
const Key modelDeleteStreamingSwitchCancelButtonKey =
    Key('model_delete_streaming_switch_cancel_button');

abstract final class _DeleteDialogCopy {
  static const String cloudPrefix = 'cloud:';
  static const String defaultTargetName = 'this model';
  static const String cancelAction = 'Cancel';
  static const String deleteAction = 'Delete';
  static const String removeAction = 'Remove';
  static const String stopAndDeleteAction = 'Stop & Delete';
  static const String stopAndSwitchAction = 'Stop & Switch';

  static const String removeSingleRemoteBody =
      'This remote endpoint will be removed from your model list.';
  static const String removeMultiRemoteBody =
      'These remote endpoints will be removed from your model list.';
  static const String removeExternalBody =
      'This linked local model will be removed from your model list.';
  static const String deleteSingleLocalBody =
      'Model files will be permanently removed from this device.';
  static const String deleteMultiLocalBody =
      'Selected model files will be permanently removed from this device.';

  static const String activeModelWarning =
      'Currently active for chat. You will need to select another model.';
  static const String lastLocalModelOfflineOnly =
      'This is your last local model. Chat will stay unavailable offline until you download another model.';
  static const String lastLocalModelWithCloud =
      'This is your last local model. Chat will stay unavailable offline until you download another model. Your configured cloud model will remain available online.';
  static const String activeDownloadWarning =
      'Cancels the in-progress download and removes partial files.';
  static const String externalPathNotice =
      'Removes this linked local path from your list without deleting unmanaged external folders.';
  static const String switchWhileStreamingBody =
      'An active response is still running. Switching models will stop it.';

  static const String deleteErrorDedupPrefix = 'model-delete-failed:';
  static const String remoteRemoveErrorPrefix =
      'Failed to remove remote model: ';
  static const String localDeleteErrorPrefix = 'Failed to delete model: ';
  static const String deleteMultipleErrorPrefix =
      'Some models could not be removed: ';

  static String singleDeleteTitle(String name) => 'Delete $name?';
  static String singleRemoveTitle(String name) => 'Remove $name?';
  static String multiDeleteTitle(int count) => 'Delete $count models?';
  static String switchWhileStreamingTitle(String targetLabel) =>
      'Switch to $targetLabel?';

  static String runningAgentWarning(int activeRunCount) {
    if (activeRunCount > 0) {
      return 'Active response in progress ($activeRunCount running). Deleting will stop it first.';
    }
    return 'Active response in progress. Deleting will stop it first.';
  }

  static String automationWarning(int count) {
    final String noun = count == 1 ? 'automation' : 'automations';
    final String verb = count == 1 ? 'relies' : 'rely';
    return '$count enabled $noun $verb on a local model and will fail until another model is installed.';
  }

  static String pinnedTiersWarning(List<String> tierLabels) =>
      'Clears pinned tier assignment: ${tierLabels.join(', ')}.';
}

abstract final class _DeleteDialogMetrics {
  static const double dialogMaxWidth = 420.0;
  static const double dangerContainerAlpha = 0.42;
  static const double cautionContainerAlpha = 0.50;
  static const double neutralContainerAlpha = 0.65;
  static const double noticeVerticalPadding = 10.0;
  static const double noticeHorizontalPadding = 12.0;
  static const double noticeIconTopOffset = 1.0;
}

enum _DeleteNoticeTone {
  danger,
  caution,
  neutral,
}

/// Immutable impact summary used to warn users before deleting one or more models.
@immutable
class ModelDeleteImpact {
  final List<String> targetNames;
  final bool hasRunningAgentOrStream;
  final int activeRunCount;
  final bool includesActiveModel;
  final bool removesLastLocalModel;
  final bool hasCloudFallback;
  final List<String> affectedTierLabels;
  final int enabledAutomationCount;
  final bool includesActiveOrPausedDownload;
  final bool includesExternalPath;
  final bool isRemoteEndpointOnly;

  const ModelDeleteImpact({
    required this.targetNames,
    this.hasRunningAgentOrStream = false,
    this.activeRunCount = 0,
    this.includesActiveModel = false,
    this.removesLastLocalModel = false,
    this.hasCloudFallback = false,
    this.affectedTierLabels = const <String>[],
    this.enabledAutomationCount = 0,
    this.includesActiveOrPausedDownload = false,
    this.includesExternalPath = false,
    this.isRemoteEndpointOnly = false,
  });

  bool get isMultiTarget => targetNames.length > 1;

  String get singleTargetName => targetNames.isNotEmpty
      ? targetNames.first
      : _DeleteDialogCopy.defaultTargetName;

  /// True when deleting these targets impacts active work, offline readiness, tiers, downloads, or automations.
  bool get hasAnyElevatedWarning =>
      hasRunningAgentOrStream ||
      includesActiveModel ||
      removesLastLocalModel ||
      affectedTierLabels.isNotEmpty ||
      enabledAutomationCount > 0 ||
      includesActiveOrPausedDownload;

  /// True when any tonal warning or informational notice row will be rendered.
  bool get hasAnyNotice => hasAnyElevatedWarning || includesExternalPath;

  String get dialogTitle {
    if (isMultiTarget) {
      return _DeleteDialogCopy.multiDeleteTitle(targetNames.length);
    }
    if (isRemoteEndpointOnly || includesExternalPath) {
      return _DeleteDialogCopy.singleRemoveTitle(singleTargetName);
    }
    return _DeleteDialogCopy.singleDeleteTitle(singleTargetName);
  }

  String get primaryBodyCopy {
    if (isRemoteEndpointOnly) {
      return isMultiTarget
          ? _DeleteDialogCopy.removeMultiRemoteBody
          : _DeleteDialogCopy.removeSingleRemoteBody;
    }
    if (includesExternalPath && !isMultiTarget) {
      return _DeleteDialogCopy.removeExternalBody;
    }
    return isMultiTarget
        ? _DeleteDialogCopy.deleteMultiLocalBody
        : _DeleteDialogCopy.deleteSingleLocalBody;
  }

  String get confirmActionLabel {
    if (hasRunningAgentOrStream) {
      return _DeleteDialogCopy.stopAndDeleteAction;
    }
    if (isRemoteEndpointOnly) {
      return _DeleteDialogCopy.removeAction;
    }
    return _DeleteDialogCopy.deleteAction;
  }
}

final RegExp _windowsDrivePathRegex = RegExp(r'^[A-Za-z]:[\\/]');

bool _isCloudModelItem(ModelItem model) =>
    model.isCloudApiModel || model.id.startsWith(_DeleteDialogCopy.cloudPrefix);

String _stripCloudPrefix(String rawId) {
  final String trimmed = rawId.trim();
  if (trimmed.startsWith(_DeleteDialogCopy.cloudPrefix)) {
    return trimmed.substring(_DeleteDialogCopy.cloudPrefix.length);
  }
  return trimmed;
}

bool _matchesModelItemId(ModelItem model, String candidateId) {
  final String trimmed = candidateId.trim();
  if (trimmed.isEmpty) return false;
  if (ModelManagerNotifier.matchesModelId(model, trimmed)) return true;
  if (_isCloudModelItem(model) ||
      trimmed.startsWith(_DeleteDialogCopy.cloudPrefix)) {
    final String normalizedTarget = _stripCloudPrefix(model.id).toLowerCase();
    final String normalizedCandidate = _stripCloudPrefix(trimmed).toLowerCase();
    return normalizedTarget.isNotEmpty &&
        normalizedTarget == normalizedCandidate;
  }
  return false;
}

bool _matchesAnyTarget(List<ModelItem> targets, String? candidateId) {
  final String trimmed = (candidateId ?? '').trim();
  if (trimmed.isEmpty) return false;
  for (final ModelItem target in targets) {
    if (_matchesModelItemId(target, trimmed)) return true;
  }
  return false;
}

bool _isExternalRegisteredPath(ModelItem model) {
  if (_isCloudModelItem(model) || model.isOsSystemModel) return false;
  if (model.isPinnedOfficial) return false;
  final String repo = (model.hubRepo ?? '').trim();
  if (repo.isNotEmpty) return false;
  final String trimmedId = model.id.trim();
  final String trimmedLocalPath = (model.localPath ?? '').trim();
  final bool idLooksLikeAbsolutePath = trimmedId.startsWith('/') ||
      trimmedId.startsWith(r'\') ||
      _windowsDrivePathRegex.hasMatch(trimmedId);
  return idLooksLikeAbsolutePath ||
      (trimmedLocalPath.isNotEmpty && trimmedLocalPath == trimmedId);
}

bool _isRunStatusInFlight(RunStatus status) => status.map(
      queued: (_) => true,
      running: (_) => true,
      yielded: (_) => true,
      completed: (_) => false,
      stopped: (_) => false,
      failed: (_) => false,
    );

/// Pure impact computation helper accepting raw state inputs for deterministic unit testing.
ModelDeleteImpact computeModelDeleteImpactFromState({
  required List<ModelItem> targets,
  required List<ModelItem> allModels,
  String? activeModelId,
  Map<ModelTierSlotOption, String?> activeTierRoster =
      const <ModelTierSlotOption, String?>{},
  Map<String, String> cloudCatalogueModels = const <String, String>{},
  bool isChatStreaming = false,
  String? activeStreamModelId,
  bool isComposerPinned = false,
  String? composerPinnedModelId,
  int activeConversationRunCount = 0,
  int activeAgentRunCount = 0,
  int armedAutomationCount = 0,
}) {
  final List<String> targetNames = List<String>.unmodifiable(
    <String>[
      for (final ModelItem t in targets)
        t.name.trim().isNotEmpty ? t.name.trim() : t.id,
    ],
  );
  if (targets.isEmpty) {
    return const ModelDeleteImpact(targetNames: <String>[]);
  }

  final bool isRemoteEndpointOnly = targets.every(_isCloudModelItem);
  final bool includesExternalPath = targets.any(_isExternalRegisteredPath);
  final bool includesActiveOrPausedDownload = targets.any(
    (ModelItem t) => t.isDownloading || t.isDownloadPaused || t.isRepacking,
  );

  final bool includesActiveModel = _matchesAnyTarget(targets, activeModelId) ||
      _matchesAnyTarget(targets, composerPinnedModelId);

  bool isReadyLocalModel(ModelItem m) =>
      m.isLocalWeightsModel &&
      !_isCloudModelItem(m) &&
      (m.isReady || m.isInstalled);

  final bool deletesAnyReadyLocal = targets.any(isReadyLocalModel);
  final List<ModelItem> readyLocalModels =
      allModels.where(isReadyLocalModel).toList(growable: false);
  final bool remainingReadyLocal = readyLocalModels.any(
    (ModelItem m) => !_matchesAnyTarget(targets, m.id),
  );
  final bool removesLastLocalModel =
      deletesAnyReadyLocal && !remainingReadyLocal;

  final bool hasRemainingCloudInModels = allModels.any(
    (ModelItem m) => _isCloudModelItem(m) && !_matchesAnyTarget(targets, m.id),
  );
  final bool hasRemainingCloudInCatalogue = cloudCatalogueModels.keys.any(
    (String cloudId) => !_matchesAnyTarget(targets, cloudId),
  );
  final bool hasCloudFallback =
      hasRemainingCloudInModels || hasRemainingCloudInCatalogue;

  final List<String> affectedTierLabels = <String>[];
  for (final ModelTierSlotOption slot in ModelTierSlotOption.values) {
    final String? assignedId = activeTierRoster[slot];
    if (_matchesAnyTarget(targets, assignedId) &&
        !affectedTierLabels.contains(slot.label)) {
      affectedTierLabels.add(slot.label);
    }
  }

  final int chatStreamCount = isChatStreaming ? 1 : 0;
  final int rawActiveRunCount = math.max(
    math.max(chatStreamCount, activeConversationRunCount),
    activeAgentRunCount,
  );
  final String trimmedStreamModelId = (activeStreamModelId ?? '').trim();
  final bool streamMatchesTarget = trimmedStreamModelId.isNotEmpty &&
      _matchesAnyTarget(targets, trimmedStreamModelId);
  final bool streamBoundToDifferentModel =
      trimmedStreamModelId.isNotEmpty && !streamMatchesTarget;
  final bool hasMultiRunActivity =
      activeAgentRunCount > 1 || activeConversationRunCount > 1;
  final bool usesAutoRouting = !isComposerPinned;

  final bool targetAffectedByActiveRun = rawActiveRunCount > 0 &&
      (streamMatchesTarget ||
          includesActiveModel ||
          removesLastLocalModel ||
          (affectedTierLabels.isNotEmpty &&
              (!streamBoundToDifferentModel || hasMultiRunActivity)) ||
          (usesAutoRouting &&
              !streamBoundToDifferentModel &&
              !isRemoteEndpointOnly));

  final int effectiveEnabledAutomationCount =
      (removesLastLocalModel || includesActiveModel) && armedAutomationCount > 0
          ? armedAutomationCount
          : 0;

  return ModelDeleteImpact(
    targetNames: targetNames,
    hasRunningAgentOrStream: targetAffectedByActiveRun,
    activeRunCount: targetAffectedByActiveRun ? rawActiveRunCount : 0,
    includesActiveModel: includesActiveModel,
    removesLastLocalModel: removesLastLocalModel,
    hasCloudFallback: hasCloudFallback,
    affectedTierLabels: List<String>.unmodifiable(affectedTierLabels),
    enabledAutomationCount: effectiveEnabledAutomationCount,
    includesActiveOrPausedDownload: includesActiveOrPausedDownload,
    includesExternalPath: includesExternalPath,
    isRemoteEndpointOnly: isRemoteEndpointOnly,
  );
}

String? _extractStreamingModelId(ChatState chatState) {
  for (int i = chatState.messages.length - 1; i >= 0; i--) {
    final ChatMessage msg = chatState.messages[i];
    if (msg.isStreaming) {
      final String? bound = msg.effectiveModelBinding?.modelId.trim();
      if (bound != null && bound.isNotEmpty) return bound;
    }
  }
  return null;
}

/// Computes [ModelDeleteImpact] from live Riverpod state for [targets].
ModelDeleteImpact computeModelDeleteImpact(
  WidgetRef ref,
  List<ModelItem> targets,
) {
  final ModelManagerState modelState = ref.read(modelManagerProvider);
  final UnifiedTierCatalogueState tierState =
      ref.read(unifiedTierCatalogueProvider);

  bool isChatStreaming = false;
  String? activeStreamModelId;
  try {
    final ChatState chatState = ref.read(chatProvider);
    isChatStreaming = chatState.isStreaming ||
        chatState.messages.any((ChatMessage m) => m.isStreaming);
    if (isChatStreaming) {
      activeStreamModelId = _extractStreamingModelId(chatState);
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[ModelDeleteConfirmation] chatProvider read skipped: $err\n$stackTrace',
    );
  }

  int activeConversationRunCount = 0;
  try {
    final List<ConversationItem> conversations =
        ref.read(conversationListProvider).conversations;
    activeConversationRunCount =
        conversations.where((ConversationItem c) => c.isRunning).length;
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[ModelDeleteConfirmation] conversationListProvider read skipped: $err\n$stackTrace',
    );
  }

  int activeAgentRunCount = 0;
  try {
    activeAgentRunCount = ref.read(runsProvider).activeRunsCount;
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[ModelDeleteConfirmation] runsProvider read skipped: $err\n$stackTrace',
    );
  }

  String? composerOverride;
  try {
    composerOverride = ref.read(composerProvider).selectedModelOverride?.trim();
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[ModelDeleteConfirmation] composerProvider read skipped: $err\n$stackTrace',
    );
  }

  String? routingPinnedModelId;
  bool isRoutingPinned = false;
  try {
    final ComposerRoutingOverrideState routingState =
        ref.read(composerRoutingOverrideProvider);
    isRoutingPinned = routingState.policy == ComposerRoutingPolicy.pin;
    if (isRoutingPinned) {
      routingPinnedModelId = routingState.pinnedModelId?.trim();
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[ModelDeleteConfirmation] composerRoutingOverrideProvider read skipped: $err\n$stackTrace',
    );
  }

  final String? effectivePinnedModelId =
      (composerOverride != null && composerOverride.isNotEmpty)
          ? composerOverride
          : (routingPinnedModelId != null && routingPinnedModelId.isNotEmpty
              ? routingPinnedModelId
              : null);
  final bool isComposerPinned =
      effectivePinnedModelId != null || isRoutingPinned;

  int armedAutomationCount = 0;
  if (ref.exists(scheduledTasksProvider)) {
    try {
      final List<ScheduledScriptTask>? tasks =
          ref.read(scheduledTasksProvider).valueOrNull;
      if (tasks != null) {
        armedAutomationCount = tasks
            .where(
                (ScheduledScriptTask t) => t.state is ScheduledTaskState_Armed)
            .length;
      }
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[ModelDeleteConfirmation] scheduledTasksProvider read skipped: $err\n$stackTrace',
      );
    }
  }

  return computeModelDeleteImpactFromState(
    targets: targets,
    allModels: modelState.models,
    activeModelId: modelState.activeModelId,
    activeTierRoster: tierState.activeTierRoster,
    cloudCatalogueModels: tierState.cloudCatalogueModels,
    isChatStreaming: isChatStreaming,
    activeStreamModelId: activeStreamModelId,
    isComposerPinned: isComposerPinned,
    composerPinnedModelId: effectivePinnedModelId,
    activeConversationRunCount: activeConversationRunCount,
    activeAgentRunCount: activeAgentRunCount,
    armedAutomationCount: armedAutomationCount,
  );
}

/// Shows the shared borderless tonal confirmation dialog for deleting models or remote endpoints.
Future<bool> showModelDeleteConfirmationDialog(
  BuildContext context, {
  required ModelDeleteImpact impact,
}) async {
  final bool? result = await showDialog<bool>(
    context: context,
    builder: (BuildContext ctx) => _ModelDeleteConfirmationDialog(
      impact: impact,
    ),
  );
  return result ?? false;
}

/// Shows the confirmation dialog when switching local models during an active streaming turn.
Future<bool> showSwitchModelWhileStreamingDialog(
  BuildContext context, {
  required String targetLabel,
}) async {
  final bool? result = await showDialog<bool>(
    context: context,
    builder: (BuildContext ctx) {
      final ThemeData theme = Theme.of(ctx);
      final ColorScheme colors = theme.colorScheme;
      return AlertDialog(
        key: modelDeleteStreamingSwitchDialogKey,
        title: Text(_DeleteDialogCopy.switchWhileStreamingTitle(targetLabel)),
        content: ConstrainedBox(
          constraints: const BoxConstraints(
            maxWidth: _DeleteDialogMetrics.dialogMaxWidth,
          ),
          child: const _DeleteNoticeBanner(
            tone: _DeleteNoticeTone.danger,
            icon: Icons.warning_amber_rounded,
            message: _DeleteDialogCopy.switchWhileStreamingBody,
          ),
        ),
        actions: <Widget>[
          TextButton(
            key: modelDeleteStreamingSwitchCancelButtonKey,
            onPressed: () => Navigator.of(ctx).pop(false),
            child: const Text(_DeleteDialogCopy.cancelAction),
          ),
          FilledButton(
            key: modelDeleteStreamingSwitchConfirmButtonKey,
            style: FilledButton.styleFrom(
              backgroundColor: colors.error,
              foregroundColor: colors.onError,
            ),
            onPressed: () => Navigator.of(ctx).pop(true),
            child: const Text(_DeleteDialogCopy.stopAndSwitchAction),
          ),
        ],
      );
    },
  );
  return result ?? false;
}

/// Stops any active streaming turns and in-flight agent runs before model deletion proceeds.
Future<void> stopActiveGenerationForModelDeletion(WidgetRef ref) async {
  String? focusedConvId;
  try {
    final ChatState chatState = ref.read(chatProvider);
    focusedConvId = chatState.conversationId;
    if (chatState.isStreaming ||
        chatState.messages.any((ChatMessage m) => m.isStreaming)) {
      await ref.read(chatProvider.notifier).stopTurn();
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[ModelDeleteConfirmation] stopTurn (focused) failed: $err\n$stackTrace',
    );
  }

  try {
    final List<ConversationItem> runningConversations = ref
        .read(conversationListProvider)
        .conversations
        .where((ConversationItem c) => c.isRunning && c.id != focusedConvId)
        .toList(growable: false);
    for (final ConversationItem conv in runningConversations) {
      await ref.read(chatProvider.notifier).stopTurn(targetConvId: conv.id);
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[ModelDeleteConfirmation] stopTurn (background) failed: $err\n$stackTrace',
    );
  }

  try {
    final RunsState runsState = ref.read(runsProvider);
    final List<RunSnapshot> inFlightRuns = runsState.runs
        .where((RunSnapshot r) => _isRunStatusInFlight(r.status))
        .toList(growable: false);
    for (final RunSnapshot run in inFlightRuns) {
      await ref.read(runsProvider.notifier).cancelRun(run.id.field0);
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[ModelDeleteConfirmation] cancelRun failed: $err\n$stackTrace',
    );
  }
}

/// Clears composer model overrides, pinned routing overrides, and tier assignments referencing [deletedTargets].
Future<void> clearDeletedModelSelections(
  WidgetRef ref,
  List<ModelItem> deletedTargets,
) async {
  if (deletedTargets.isEmpty) return;

  try {
    final String? overrideId = ref.read(composerProvider).selectedModelOverride;
    if (_matchesAnyTarget(deletedTargets, overrideId)) {
      ref.read(composerProvider.notifier).setModelOverride(null);
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[ModelDeleteConfirmation] clear composer override failed: $err\n$stackTrace',
    );
  }

  try {
    final ComposerRoutingOverrideState routingState =
        ref.read(composerRoutingOverrideProvider);
    if (routingState.policy == ComposerRoutingPolicy.pin &&
        _matchesAnyTarget(deletedTargets, routingState.pinnedModelId)) {
      ref
          .read(composerRoutingOverrideProvider.notifier)
          .setPolicy(ComposerRoutingPolicy.auto);
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[ModelDeleteConfirmation] reset composer routing override failed: $err\n$stackTrace',
    );
  }

  try {
    final UnifiedTierCatalogueState tierState =
        ref.read(unifiedTierCatalogueProvider);
    final UnifiedTierCatalogueNotifier tierNotifier =
        ref.read(unifiedTierCatalogueProvider.notifier);
    for (final ModelTierSlotOption slot in ModelTierSlotOption.values) {
      final String? assignedId = tierState.activeTierRoster[slot];
      if (_matchesAnyTarget(deletedTargets, assignedId)) {
        await tierNotifier.setActiveTierModel(slot, null);
      }
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[ModelDeleteConfirmation] clear tier roster slot failed: $err\n$stackTrace',
    );
  }
}

/// Confirms, stops active runs if needed, deletes [targets], cleans stale overrides, and surfaces errors.
Future<bool> confirmAndDeleteModels(
  BuildContext context,
  WidgetRef ref,
  List<ModelItem> targets, {
  ModelManagerNotifier? modelManagerNotifier,
}) async {
  if (targets.isEmpty) return false;
  final ModelDeleteImpact impact = computeModelDeleteImpact(ref, targets);
  final bool confirmed = await showModelDeleteConfirmationDialog(
    context,
    impact: impact,
  );
  if (!confirmed || !context.mounted) return false;

  if (impact.hasRunningAgentOrStream) {
    await stopActiveGenerationForModelDeletion(ref);
    if (!context.mounted) return false;
  }

  final ModelManagerNotifier notifier =
      modelManagerNotifier ?? ref.read(modelManagerProvider.notifier);
  final UnifiedTierCatalogueNotifier tierNotifier =
      ref.read(unifiedTierCatalogueProvider.notifier);
  final bool isWebGpuBackend =
      ref.read(backendServiceProvider) is WebGpuWorkerBackendService;
  final HfBrowserDownloadNotifier? browserNotifier =
      isWebGpuBackend ? ref.read(hfBrowserDownloadProvider.notifier) : null;

  final List<ModelItem> deletedTargets = <ModelItem>[];
  final List<String> failureMessages = <String>[];
  bool removedAnyRemote = false;

  for (final ModelItem target in targets) {
    if (!context.mounted) return false;
    final bool isCloud = _isCloudModelItem(target);
    if (isCloud) {
      try {
        await tierNotifier.removeRemoteCatalogueModel(target.id);
        deletedTargets.add(target);
        removedAnyRemote = true;
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[ModelDeleteConfirmation] removeRemoteCatalogueModel(${target.id}) failed: $err\n$stackTrace',
        );
        failureMessages.add(
          '${_DeleteDialogCopy.remoteRemoveErrorPrefix}$err',
        );
      }
      continue;
    }

    if (target.isDownloading || target.isDownloadPaused || target.isRepacking) {
      try {
        await notifier.cancelDownload(target.id);
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[ModelDeleteConfirmation] cancelDownload(${target.id}) failed: $err\n$stackTrace',
        );
      }
      if (!context.mounted) return false;
    }

    notifier.clearError();
    try {
      await notifier.deleteModel(target.id);
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[ModelDeleteConfirmation] deleteModel(${target.id}) failed: $err\n$stackTrace',
      );
      failureMessages.add('${_DeleteDialogCopy.localDeleteErrorPrefix}$err');
      continue;
    }
    if (!context.mounted) return false;

    final String? providerError = notifier.lastErrorMessage ??
        (modelManagerNotifier == null
            ? ref.read(modelManagerProvider).errorMessage
            : null);
    if (providerError != null && providerError.trim().isNotEmpty) {
      debugPrint(
        '[ModelDeleteConfirmation] deleteModel(${target.id}) reported error: $providerError',
      );
      failureMessages.add(
        '${_DeleteDialogCopy.localDeleteErrorPrefix}$providerError',
      );
      continue;
    }

    if (browserNotifier != null) {
      browserNotifier.clearPoisonedRepo(target.id);
      final String? repo = target.hubRepo?.trim();
      if (repo != null && repo.isNotEmpty && repo != target.id) {
        browserNotifier.clearPoisonedRepo(repo);
      }
    }
    deletedTargets.add(target);
  }

  if (!context.mounted) return false;

  if (removedAnyRemote) {
    try {
      await notifier.refreshCatalogue();
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[ModelDeleteConfirmation] refreshCatalogue after remote removal failed: $err\n$stackTrace',
      );
    }
    if (!context.mounted) return false;
  }

  if (deletedTargets.isNotEmpty) {
    await clearDeletedModelSelections(ref, deletedTargets);
    if (!context.mounted) return false;
  }

  if (failureMessages.isNotEmpty) {
    final String summary = failureMessages.length == 1
        ? failureMessages.first
        : '${_DeleteDialogCopy.deleteMultipleErrorPrefix}${failureMessages.join('; ')}';
    NotificationCoordinator.notifyFromSnackBar(
      context,
      SnackBar(content: Text(summary)),
      dedupKey:
          '${_DeleteDialogCopy.deleteErrorDedupPrefix}${targets.map((ModelItem m) => m.id).join(',')}',
      severity: NoticeSeverity.error,
    );
    return false;
  }

  return deletedTargets.length == targets.length;
}

/// If a chat response is currently streaming, confirms before stopping it and switching to [targetLabel].
Future<bool> confirmSwitchModelIfStreaming(
  BuildContext context,
  WidgetRef ref, {
  required String targetLabel,
}) async {
  bool isStreaming = false;
  try {
    final ChatState chatState = ref.read(chatProvider);
    isStreaming = chatState.isStreaming ||
        chatState.messages.any((ChatMessage m) => m.isStreaming);
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[ModelDeleteConfirmation] confirmSwitchModelIfStreaming read skipped: $err\n$stackTrace',
    );
  }
  if (!isStreaming) return true;

  final bool confirmed = await showSwitchModelWhileStreamingDialog(
    context,
    targetLabel: targetLabel,
  );
  if (!confirmed || !context.mounted) return false;

  try {
    await ref.read(chatProvider.notifier).stopTurn();
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[ModelDeleteConfirmation] stopTurn before switch failed: $err\n$stackTrace',
    );
  }
  return context.mounted;
}

class _ModelDeleteConfirmationDialog extends StatelessWidget {
  final ModelDeleteImpact impact;

  const _ModelDeleteConfirmationDialog({
    required this.impact,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    final List<Widget> warnings = _buildWarningBanners();

    return AlertDialog(
      key: modelDeleteConfirmDialogKey,
      title: Text(impact.dialogTitle),
      content: ConstrainedBox(
        constraints: const BoxConstraints(
          maxWidth: _DeleteDialogMetrics.dialogMaxWidth,
        ),
        child: SingleChildScrollView(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              Text(
                impact.primaryBodyCopy,
                style: theme.textTheme.bodyMedium?.copyWith(
                  color: colors.onSurfaceVariant,
                ),
              ),
              if (warnings.isNotEmpty) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingMedium),
                for (int i = 0; i < warnings.length; i++) ...<Widget>[
                  if (i > 0)
                    const SizedBox(height: LayoutConstants.spacingSmall),
                  warnings[i],
                ],
              ],
            ],
          ),
        ),
      ),
      actions: <Widget>[
        TextButton(
          key: modelDeleteCancelButtonKey,
          onPressed: () => Navigator.of(context).pop(false),
          child: const Text(_DeleteDialogCopy.cancelAction),
        ),
        FilledButton(
          key: modelDeleteConfirmButtonKey,
          style: FilledButton.styleFrom(
            backgroundColor: colors.error,
            foregroundColor: colors.onError,
          ),
          onPressed: () => Navigator.of(context).pop(true),
          child: Text(impact.confirmActionLabel),
        ),
      ],
    );
  }

  List<Widget> _buildWarningBanners() {
    return <Widget>[
      if (impact.hasRunningAgentOrStream)
        _DeleteNoticeBanner(
          key: modelDeleteRunningAgentWarningKey,
          tone: _DeleteNoticeTone.danger,
          icon: Icons.warning_amber_rounded,
          message: _DeleteDialogCopy.runningAgentWarning(impact.activeRunCount),
        ),
      if (impact.removesLastLocalModel)
        _DeleteNoticeBanner(
          key: modelDeleteLastModelWarningKey,
          tone: impact.hasCloudFallback
              ? _DeleteNoticeTone.caution
              : _DeleteNoticeTone.danger,
          icon: impact.hasCloudFallback
              ? Icons.cloud_done_outlined
              : Icons.cloud_off_rounded,
          message: impact.hasCloudFallback
              ? _DeleteDialogCopy.lastLocalModelWithCloud
              : _DeleteDialogCopy.lastLocalModelOfflineOnly,
        ),
      if (impact.includesActiveModel && !impact.removesLastLocalModel)
        const _DeleteNoticeBanner(
          key: modelDeleteActiveModelWarningKey,
          tone: _DeleteNoticeTone.neutral,
          icon: Icons.swap_horiz_rounded,
          message: _DeleteDialogCopy.activeModelWarning,
        ),
      if (impact.enabledAutomationCount > 0)
        _DeleteNoticeBanner(
          key: modelDeleteAutomationWarningKey,
          tone: _DeleteNoticeTone.caution,
          icon: Icons.schedule_rounded,
          message: _DeleteDialogCopy.automationWarning(
              impact.enabledAutomationCount),
        ),
      if (impact.affectedTierLabels.isNotEmpty)
        _DeleteNoticeBanner(
          key: modelDeleteTierPinsWarningKey,
          tone: _DeleteNoticeTone.neutral,
          icon: Icons.layers_clear_outlined,
          message:
              _DeleteDialogCopy.pinnedTiersWarning(impact.affectedTierLabels),
        ),
      if (impact.includesActiveOrPausedDownload)
        const _DeleteNoticeBanner(
          key: modelDeleteActiveDownloadWarningKey,
          tone: _DeleteNoticeTone.neutral,
          icon: Icons.downloading_rounded,
          message: _DeleteDialogCopy.activeDownloadWarning,
        ),
      if (impact.includesExternalPath)
        const _DeleteNoticeBanner(
          key: modelDeleteExternalNoticeKey,
          tone: _DeleteNoticeTone.neutral,
          icon: Icons.folder_outlined,
          message: _DeleteDialogCopy.externalPathNotice,
        ),
    ];
  }
}

class _DeleteNoticeBanner extends StatelessWidget {
  final _DeleteNoticeTone tone;
  final IconData icon;
  final String message;

  const _DeleteNoticeBanner({
    super.key,
    required this.tone,
    required this.icon,
    required this.message,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    final (Color bg, Color fg) = switch (tone) {
      _DeleteNoticeTone.danger => (
          colors.errorContainer.withValues(
            alpha: _DeleteDialogMetrics.dangerContainerAlpha,
          ),
          colors.onErrorContainer,
        ),
      _DeleteNoticeTone.caution => (
          colors.secondaryContainer.withValues(
            alpha: _DeleteDialogMetrics.cautionContainerAlpha,
          ),
          colors.onSecondaryContainer,
        ),
      _DeleteNoticeTone.neutral => (
          colors.surfaceContainerHighest.withValues(
            alpha: _DeleteDialogMetrics.neutralContainerAlpha,
          ),
          colors.onSurfaceVariant,
        ),
    };

    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: _DeleteDialogMetrics.noticeHorizontalPadding,
        vertical: _DeleteDialogMetrics.noticeVerticalPadding,
      ),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Padding(
            padding: const EdgeInsets.only(
              top: _DeleteDialogMetrics.noticeIconTopOffset,
            ),
            child: Icon(
              icon,
              size: LayoutConstants.iconSizeSmall,
              color: fg,
            ),
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              message,
              style: theme.textTheme.bodySmall?.copyWith(color: fg),
            ),
          ),
        ],
      ),
    );
  }
}
