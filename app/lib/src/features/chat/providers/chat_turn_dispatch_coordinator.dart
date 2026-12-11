import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/models/user_input.dart';
import '../../../core/services/attachment_store_service.dart';
import '../../../core/services/turn_control_and_handoff_ffi_bridge.dart';
import '../../../rust/api/mirror/models.dart';
import '../../composer/chat_composer.dart';
import '../../composer/models/attachment_item.dart';
import '../../composer/models/line_review_comment.dart';
import '../../composer/models/thinking_mode.dart';
import '../../composer/providers/composer_provider.dart';
import '../../model/models/model_item.dart';
import '../../model/presentation/cloud_tier_controls.dart';
import '../../model/providers/model_manager_provider.dart';
import '../../settings/providers/settings_provider.dart';
import '../models/chat_message.dart';
import '../models/chat_state.dart';
import '../models/message_model_binding.dart';
import '../models/message_role.dart';
import '../presentation/empty_chat_view.dart' show hasReadyInferenceModel;
import 'turn_queue_provider.dart';

/// Coordinates user prompt validation, routing policy resolution, input provenance,
/// and message model binding for turn dispatch (`L151.A.1`, `L158.A.1`).
abstract final class ChatTurnDispatchCoordinator {
  /// Evaluates whether an inference model is ready to serve the next turn.
  static bool hasReadyModel({required Ref? ref}) {
    if (ref == null) return false;
    final modelState = ref.read(modelManagerProvider);
    final composer = ref.read(composerProvider);
    final bool ready = hasReadyInferenceModel(
      modelState: modelState,
      settings: ref.read(settingsProvider),
      tierState: ref.read(unifiedTierCatalogueProvider),
      composer: composer,
      routingState: ref.read(composerRoutingOverrideProvider),
    );
    // Only downloaded local weights count here: default OS (`os/*`) and cloud
    // (`cloud:*`) catalogue entries report `ready` even when unconfigured, and
    // configured remote/cloud models are already covered by
    // [hasReadyInferenceModel] above.
    final bool hasReadyLocalWeights = modelState.models.any(
      (m) => m.isReady && m.isLocalWeightsModel && !m.id.startsWith('os/'),
    );
    if (ready || hasReadyLocalWeights) {
      return true;
    }
    final String? explicitOverride = composer.selectedModelOverride?.trim();
    if (explicitOverride != null && explicitOverride.isNotEmpty) {
      return modelState.models.any(
        (m) =>
            m.isReady &&
            ModelManagerNotifier.matchesModelId(m, explicitOverride),
      );
    }
    return false;
  }

  /// Ensures the model catalogue has completed loading or reconciled any newly installed models before checking [hasReadyModel].
  static Future<bool> ensureReadyModel({required Ref? ref}) async {
    if (ref == null) return false;
    if (hasReadyModel(ref: ref)) return true;
    await ref.read(modelManagerProvider.notifier).refreshCatalogue();
    return hasReadyModel(ref: ref);
  }

  /// Resolves the model ID and selection rationale for a prompt.
  static ({String modelId, String reason}) resolveModelBinding({
    required Ref? ref,
    required String prompt,
    required List<AttachmentItem> attachments,
  }) {
    final composerState = ref?.read(composerProvider);
    final String? rawExplicitOverride = composerState?.selectedModelOverride;
    final String? explicitOverride =
        (rawExplicitOverride != null && rawExplicitOverride.trim().isNotEmpty)
            ? rawExplicitOverride.trim()
            : null;
    final settings = ref?.read(settingsProvider);
    final bool isExplicitRemoteBackend = settings != null &&
        (settings.isRemoteBackend || settings.backendMode.isRemote);
    final tierState = ref?.read(unifiedTierCatalogueProvider);

    if (isExplicitRemoteBackend) {
      if (explicitOverride != null) {
        return (modelId: explicitOverride, reason: 'Pinned');
      }
      final String remoteDefaultModelId = settings.remoteDefaultModel.trim();
      final Map<String, String?> cloudRoster = <String, String?>{
        if (tierState != null)
          for (final entry in tierState.activeTierRoster.entries)
            if (entry.value != null && entry.value!.startsWith('cloud:'))
              entry.key.slug: entry.value,
      };
      if (ref != null) {
        final routingOverride = ref.read(composerRoutingOverrideProvider);
        final bool hasExplicitCloudRouting =
            (routingOverride.pinnedModelId != null &&
                    routingOverride.pinnedModelId!.trim().isNotEmpty) ||
                routingOverride.pinnedTier != null ||
                routingOverride.policy == ComposerRoutingPolicy.pin ||
                routingOverride.policy ==
                    ComposerRoutingPolicy.forceCloudWithPreAgent;
        if (hasExplicitCloudRouting) {
          return ref
              .read(composerRoutingOverrideProvider.notifier)
              .resolveTurnBinding(
                prompt: prompt,
                hasAttachments: attachments.isNotEmpty,
                explicitOverride: null,
                defaultModelId: remoteDefaultModelId,
                tierRoster: cloudRoster,
              );
        }
      }
      return (modelId: remoteDefaultModelId, reason: 'Remote');
    }

    final modelMgr = ref?.read(modelManagerProvider);
    final activeModel = modelMgr?.activeModelOrNull;
    final bool needsAudio = attachments.any((a) => a.isAudio);
    final bool needsVision = attachments.any((a) => a.isImage || a.isVideo);
    final allReadyModels = (modelMgr?.models ?? const [])
        .where((m) => m.isReady && m.id.trim().isNotEmpty)
        .where(
          (m) => m.id == activeModel?.id || !_exceedsDeviceMemory(modelMgr!, m),
        )
        .toList()
      ..sort((a, b) => a.sizeBytes.compareTo(b.sizeBytes));
    final modalityFilteredReady = allReadyModels
        .where(
          (m) =>
              (!needsAudio || m.supportsAudio) &&
              (!needsVision || m.supportsVision),
        )
        .toList();
    final readyModels = modalityFilteredReady.isNotEmpty
        ? modalityFilteredReady
        : allReadyModels;
    final String? selectedModelId = activeModel?.id ?? modelMgr?.activeModelId;
    final String defaultModelId =
        (selectedModelId != null && selectedModelId.trim().isNotEmpty)
            ? selectedModelId
            : (readyModels.firstOrNull?.id ?? '');
    final tierRoster = <String, String?>{
      if (tierState != null)
        for (final entry in tierState.activeTierRoster.entries)
          if (entry.value != null &&
              (entry.value!.startsWith('cloud:') ||
                  readyModels.any(
                    (m) => ModelManagerNotifier.matchesModelId(m, entry.value!),
                  )))
            entry.key.slug: entry.value,
    };
    if (readyModels.isNotEmpty) {
      final smallestReady = readyModels.first;
      final largestReady = readyModels.last;
      final bool largerModelAlreadyRunning = activeModel != null &&
          activeModel.isReady &&
          readyModels.length > 1 &&
          activeModel.sizeBytes > smallestReady.sizeBytes;
      if (largerModelAlreadyRunning) {
        tierRoster['tiny'] ??= activeModel.id;
        tierRoster['small'] ??= activeModel.id;
        tierRoster['large'] ??= activeModel.sizeBytes >= largestReady.sizeBytes
            ? activeModel.id
            : largestReady.id;
      } else {
        tierRoster['tiny'] ??= smallestReady.id;
        tierRoster['small'] ??=
            defaultModelId.isNotEmpty ? defaultModelId : smallestReady.id;
        tierRoster['large'] ??= largestReady.id;
      }
    }
    if (ref != null) {
      return ref
          .read(composerRoutingOverrideProvider.notifier)
          .resolveTurnBinding(
            prompt: prompt,
            hasAttachments: attachments.isNotEmpty,
            explicitOverride: explicitOverride,
            defaultModelId: defaultModelId,
            tierRoster: tierRoster,
          );
    }
    return (
      modelId: explicitOverride ?? defaultModelId,
      reason: explicitOverride != null ? 'Pinned' : 'Auto',
    );
  }

  /// Makes sure the on-device model chosen by [resolveModelBinding] is the one
  /// the backend has loaded before the turn is sent.
  ///
  /// The Rust backend runs a turn on whichever local model is mounted, so
  /// without this an `Auto` escalation to a larger model would only change the
  /// label. Cloud and OS-provided models need no mount. If another turn is
  /// streaming (swapping would kill it) or the load fails, the turn stays on
  /// the currently loaded model and the returned binding says so.
  static Future<({String modelId, String reason})> ensureRoutedModelLoaded({
    required Ref? ref,
    required ({String modelId, String reason}) binding,
    required bool anotherTurnStreaming,
  }) async {
    if (ref == null) return binding;
    final String target = binding.modelId.trim();
    if (target.isEmpty ||
        target.startsWith('cloud:') ||
        target.startsWith('os/') ||
        target.startsWith('os:') ||
        target.startsWith('remote:')) {
      return binding;
    }
    final ModelManagerNotifier manager =
        ref.read(modelManagerProvider.notifier);
    final ModelManagerState state = ref.read(modelManagerProvider);
    final ModelItem? targetItem = state.models
        .where((m) => ModelManagerNotifier.matchesModelId(m, target))
        .firstOrNull;
    if (targetItem == null || !targetItem.isReady) return binding;
    final String? mounted = manager.mountedModelId;
    if (mounted != null &&
        ModelManagerNotifier.matchesModelKey(mounted, targetItem.id)) {
      return binding;
    }
    final String fallbackId =
        mounted ?? state.activeModelOrNull?.id ?? targetItem.id;
    if (anotherTurnStreaming && mounted != null) {
      return (modelId: fallbackId, reason: '${binding.reason} · kept loaded');
    }
    final bool ok = await manager.ensureModelMounted(targetItem.id);
    if (ok) return (modelId: targetItem.id, reason: binding.reason);
    if (fallbackId != targetItem.id) {
      final bool restored = await manager.ensureModelMounted(fallbackId);
      if (restored) {
        return (modelId: fallbackId, reason: '${binding.reason} · load failed');
      }
    }
    return binding;
  }

  /// Returns `true` when the Rust fitness check says [model] would not fit in
  /// device memory, so `Auto` must never escalate to it.
  static bool _exceedsDeviceMemory(ModelManagerState state, ModelItem model) {
    try {
      return state.fitnessForModel(model).verdict == ModelFitVerdict.oom;
    } on Object {
      return false;
    }
  }

  /// Determines the audio/stt/typed provenance of the user prompt input.
  static InputProvenance resolveProvenance({
    required Ref? ref,
    required String text,
    required List<AttachmentItem> attachments,
    required String modelId,
    required bool usedMicrophone,
    required bool hasSttSystemTag,
  }) {
    final modelMgr = ref?.read(modelManagerProvider);
    final resolvedModelEntry = modelMgr?.models
        .where((m) => ModelManagerNotifier.matchesModelId(m, modelId))
        .firstOrNull;
    final bool modelSupportsAudio = resolvedModelEntry?.supportsAudio ??
        (modelMgr?.activeModelOrNull?.supportsAudio ?? false);
    final bool hasAudioAttachment = attachments.any((a) => a.isAudio);
    if (hasAudioAttachment && modelSupportsAudio && !hasSttSystemTag) {
      return InputProvenance.nativeMultimodalAudio;
    } else if (usedMicrophone || hasSttSystemTag) {
      return InputProvenance.speechToText;
    } else {
      return InputProvenance.typed;
    }
  }

  /// Constructs the Rust-wire [`UserInput`] struct for the backend.
  static UserInput createUserInput({
    required String text,
    required List<AttachmentItem> attachments,
    required ThinkingMode thinkingMode,
    required String modelId,
    required InputProvenance provenance,
    String? explicitOverride,
    String? clientMessageId,
    List<LineReviewComment> lineComments = const <LineReviewComment>[],
    List<LineCommentAnchor>? wireLineComments,
  }) {
    for (final att in attachments) {
      AttachmentStoreService.instance.tryGetBytesFor(att);
    }
    final List<LineCommentAnchor> resolvedLineComments;
    if (wireLineComments != null) {
      resolvedLineComments = wireLineComments;
    } else if (lineComments.isNotEmpty) {
      resolvedLineComments = lineComments
          .map((LineReviewComment c) => c.toWireAnchor())
          .toList(growable: false);
    } else {
      final List<LineReviewComment> parsed =
          LineReviewComment.parseFromPromptBlock(text);
      resolvedLineComments = parsed
          .map((LineReviewComment c) => c.toWireAnchor())
          .toList(growable: false);
    }
    final String? effectiveModelOverride =
        (explicitOverride != null && explicitOverride.trim().isNotEmpty)
            ? explicitOverride.trim()
            : (modelId.trim().isNotEmpty ? modelId.trim() : null);
    return UserInput(
      text: text,
      attachments: attachments.map((a) => a.toRef()).toList(),
      lineComments: resolvedLineComments,
      modelOverride: effectiveModelOverride,
      enableThinking: thinkingMode.enableThinking,
      inputProvenance: provenance,
    ).withClientMessageId(clientMessageId);
  }

  /// Creates a paired user prompt message and streaming assistant placeholder.
  static ({ChatMessage userMsg, ChatMessage assistantMsg}) createTurnMessages({
    required String text,
    required List<AttachmentItem> attachments,
    required String assistantMsgId,
    required ({String modelId, String reason}) resolvedBinding,
    required bool isAwaitingCompute,
    required int seq,
    required int nowMicros,
    bool isRemoteBackend = false,
  }) {
    final userMsg = ChatMessage(
      id: 'msg_${nowMicros}_${seq}_u',
      role: MessageRole.user,
      content: text,
      attachments: attachments,
      createdAt: DateTime.now(),
    );
    final String backendKind = resolvedBinding.modelId.startsWith('cloud:')
        ? 'cloud'
        : (resolvedBinding.modelId.startsWith('os/')
            ? 'os_system'
            : (isRemoteBackend ? 'remote' : 'local'));
    final assistantMsg = ChatMessage(
      id: assistantMsgId,
      role: MessageRole.assistant,
      content: '',
      isStreaming: true,
      isAwaitingCompute: isAwaitingCompute,
      createdAt: DateTime.now(),
      modelBinding: MessageModelBinding(
        modelId: resolvedBinding.modelId,
        backend: backendKind,
        reason: resolvedBinding.reason,
        resolvedAtMs: DateTime.now().millisecondsSinceEpoch,
      ),
    );
    return (userMsg: userMsg, assistantMsg: assistantMsg);
  }

  /// Synchronizes any resumed in-flight or completed turn snapshot from the Rust FFI bridge.
  static Future<ChatState> synchronizeResumedTurnSnapshot({
    required String convId,
    required ChatState loadedState,
    required bool hasActiveSubscription,
  }) async {
    if (loadedState.isStreaming && hasActiveSubscription) {
      return loadedState;
    }
    try {
      final Map<String, dynamic>? snap = await TurnControlAndHandoffFfiBridge
          .instance
          .getResumedTurnSnapshot(convId);
      if (snap == null) {
        return loadedState;
      }
      final String? turnId = snap['turn_id'] as String?;
      final bool completed = snap['completed'] == true;
      final String accumulated = (snap['accumulated_content'] as String?) ?? '';
      if (accumulated.isEmpty && completed) {
        return loadedState;
      }
      final List<ChatMessage> updatedMessages =
          List<ChatMessage>.from(loadedState.messages);
      if (updatedMessages.isNotEmpty &&
          updatedMessages.last.role == MessageRole.assistant) {
        final ChatMessage last = updatedMessages.last;
        updatedMessages[updatedMessages.length - 1] = last.copyWith(
          content: accumulated.length > last.content.length
              ? accumulated
              : last.content,
          isStreaming: !completed,
          executionStatus: completed
              ? TurnExecutionStatus.completed
              : TurnExecutionStatus.streaming,
        );
      }
      return loadedState.copyWith(
        messages: updatedMessages,
        isStreaming: !completed,
        activeTurnId: !completed ? turnId : null,
        clearActiveTurn: completed,
      );
    } on Object catch (err, st) {
      debugPrint(
        '[ChatNotifier] synchronizeResumedTurnSnapshot($convId) skipped: $err\n$st',
      );
      return loadedState;
    }
  }

  /// Drains and dispatches the next active queued prompt when the conversation is idle and a model is ready.
  static Future<void> drainNextQueuedTurnIfReady({
    required Ref? ref,
    required String? targetConvId,
    required String? activeConversationId,
    required ChatState convState,
    required Map<
            String,
            List<
                ({
                  String text,
                  List<AttachmentItem> attachments,
                  ThinkingMode thinkingMode,
                  bool? inputWasMicrophone,
                })>>
        localQueuedTurnsByConv,
    required bool Function() isMounted,
    required Future<void> Function(
      String text,
      List<AttachmentItem> attachments, {
      ThinkingMode thinkingMode,
      bool? inputWasMicrophone,
      String? targetConvId,
    }) sendMessageToConversation,
    required Future<void> Function(
      String text,
      List<AttachmentItem> attachments,
    ) sendMessage,
  }) async {
    final String? convId = targetConvId ?? activeConversationId;
    if (convState.isStreaming) return;
    if (ref == null) {
      if (convId == null) return;
      final localQueue = localQueuedTurnsByConv[convId];
      if (localQueue == null || localQueue.isEmpty || !isMounted()) return;
      final nextLocal = localQueue.removeAt(0);
      await sendMessageToConversation(
        nextLocal.text,
        nextLocal.attachments,
        thinkingMode: nextLocal.thinkingMode,
        inputWasMicrophone: nextLocal.inputWasMicrophone,
        targetConvId: convId,
      );
      return;
    }
    if (!hasReadyModel(ref: ref) && !await ensureReadyModel(ref: ref)) {
      return;
    }
    final TurnQueueNotifier queueNotifier =
        ref.read(turnQueueProvider.notifier);
    final nextItem =
        await queueNotifier.dequeueNextActiveItem(targetConvId: convId);
    if (nextItem != null && isMounted()) {
      final List<AttachmentItem> attachments =
          queueNotifier.takeAttachmentsFor(nextItem.queueId);
      if (convId == null || convId == activeConversationId) {
        await sendMessage(nextItem.promptText, attachments);
      } else {
        await sendMessageToConversation(
          nextItem.promptText,
          attachments,
          targetConvId: convId,
        );
      }
    }
  }
}
