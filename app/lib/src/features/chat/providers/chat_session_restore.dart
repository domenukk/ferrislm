import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter/semantics.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart' show Ref;

import '../../../core/providers/ferris_mood_provider.dart';
import '../../../core/router/app_router.dart';
import '../../../core/router/route_paths.dart';
import '../../../core/services/backend_service.dart';
import '../../../core/services/tts_service.dart';
import '../../../core/services/turn_event.dart';
import '../../../rust/api/mirror/ids.dart';
import '../../../rust/api/mirror/models.dart';
import '../../composer/models/thinking_mode.dart';
import '../../composer/providers/composer_provider.dart';
import '../../composer/providers/composer_routing_override_provider.dart';
import '../../composer/providers/context_budget_provider.dart';
import '../../conversation/providers/conversation_list_provider.dart';
import '../../layout/providers/desktop_layout_provider.dart';
import '../../model/models/model_item.dart';
import '../../model/presentation/cloud_tier_controls.dart'
    show UnifiedTierCatalogueState, unifiedTierCatalogueProvider;
import '../../model/providers/model_manager_provider.dart';
import '../../nerd_stats/state/nerd_stats_providers.dart';
import '../../settings/data/autoresume_policy.dart';
import '../../settings/models/agent_config.dart' as agent_cfg;
import '../../settings/providers/agent_config_provider.dart';
import '../../studio/providers/studio_provider.dart';
import '../data/trajectory_mapper.dart';
import '../models/chat_message.dart';
import '../models/chat_state.dart';
import '../models/message_role.dart';
import '../presentation/chat_screen_panels.dart';

/// Lifecycle and session persistence helpers for chat and composer state (`L107.C.1`).
abstract final class ChatSessionLifecycleHelpers {
  static const String kThinkingModeOn = 'on';
  static const String kThinkingModeDeep = 'deep';
  static const String kThinkingModeCompact = 'compact';
  static const String kThinkingModeOff = 'off';
  static const String kThinkingModeNone = 'none';
  static const String kThinkingModeFast = 'fast';

  static const List<String> kTrajectoryMutatingSlashPrefixes = <String>[
    '/clear',
    '/undo',
    '/redo',
    '/rewind',
    '/compact',
    '/branch',
  ];

  static const List<String> kRuntimeCatalogReloadSlashPrefixes = <String>[
    '/reload-skills',
    '/mcp reload',
    '/skills reload',
  ];

  /// Converts string thinking mode to strongly typed [`ThinkingMode`].
  static ThinkingMode parseThinkingMode(String mode) {
    return switch (mode.toLowerCase()) {
      kThinkingModeOn || kThinkingModeDeep => ThinkingMode.on,
      kThinkingModeCompact => ThinkingMode.compact,
      kThinkingModeOff ||
      kThinkingModeNone ||
      kThinkingModeFast =>
        ThinkingMode.off,
      _ => ThinkingMode.auto,
    };
  }

  /// Extracts the prompt user message and produces an updated state without the target turn.
  static (ChatMessage promptMsg, ChatState nextState)? extractAndRemoveTurn(
    ChatState state,
    String msgId, {
    bool allowNonPromptFallback = false,
  }) {
    final idx = state.messages.indexWhere((m) => m.id == msgId);
    if (idx < 0) return null;
    int userIdx = state.messages[idx].role.isUser ? idx : -1;
    if (userIdx < 0) {
      for (int i = idx - 1; i >= 0; i--) {
        if (state.messages[i].role.isUser) {
          userIdx = i;
          break;
        }
      }
    }
    if (userIdx < 0 && !allowNonPromptFallback) return null;
    final promptMsg =
        userIdx >= 0 ? state.messages[userIdx] : state.messages[idx];
    final updated = List<ChatMessage>.from(state.messages);
    if (userIdx >= 0) {
      if (idx > userIdx) updated.removeAt(idx);
      updated.removeAt(userIdx);
    } else {
      updated.removeAt(idx);
    }
    return (promptMsg, state.copyWith(messages: updated, clearError: true));
  }

  /// Maximum elapsed time since a conversation's last activity before a cold boot
  /// opens a fresh new chat instead of reopening an old conversation.
  static const Duration kRecentChatResumeMaxAge = Duration(hours: 4);

  /// Maximum number of recent conversations inspected during session restore.
  static const int kSessionRestoreRecentConversationLimit = 20;

  /// Minimum Unix epoch timestamp in seconds (`2001-09-09T01:46:40Z`) used to distinguish
  /// real wall-clock timestamps from synthetic small test counters (`0`, `100`, `1001`).
  static const int kMinRealUnixEpochSeconds = 1000000000;

  /// Serialized queue per [BackendService] instance preventing concurrent read-modify-write
  /// races when multiple providers (`ChatNotifier`, `ComposerNotifier`, `DesktopLayoutNotifier`)
  /// patch `SessionState` in the same microtask turn.
  static final Expando<Future<void>> _sessionPatchQueues =
      Expando<Future<void>>('SessionStatePersistenceQueue');

  /// Atomically reads, transforms, and writes [SessionState] for [backend] in strict issue order.
  static Future<void> patchSessionState(
    BackendService backend,
    SessionState Function(SessionState? existing) updater,
  ) {
    final Future<void>? previous = _sessionPatchQueues[backend];
    Future<void> runStep() async {
      final SessionState? existing = await backend.getSessionState();
      final SessionState updated = updater(existing);
      await backend.putSessionState(updated);
    }

    late final Future<void> next;
    next = (previous == null
            ? runStep()
            : previous.then<void>(
                (_) => runStep(),
                onError: (Object err, StackTrace st) {
                  debugPrint(
                    '[ChatSessionLifecycleHelpers] prior session patch failed: $err\n$st',
                  );
                  return runStep();
                },
              ))
        .whenComplete(() {
      if (identical(_sessionPatchQueues[backend], next)) {
        _sessionPatchQueues[backend] = null;
      }
    });
    _sessionPatchQueues[backend] = next;
    return next;
  }

  /// Persists active conversation metadata (and optional live [sessionModeOverride])
  /// into the backend session state.
  static Future<void> persistActiveConversation(
    BackendService backend,
    String? convId, {
    SessionExecutionMode? sessionModeOverride,
    bool updateSessionMode = false,
  }) {
    return patchSessionState(
      backend,
      (SessionState? existing) => SessionState(
        activeConversationId:
            convId != null ? ConversationId(field0: convId) : null,
        scrollAnchor: existing?.scrollAnchor,
        composerDraft: existing?.composerDraft ?? '',
        backlog: existing?.backlog ?? const <String>[],
        modelOverride: existing?.modelOverride,
        sessionModeOverride: updateSessionMode
            ? sessionModeOverride
            : existing?.sessionModeOverride,
        workbenchLayout: existing?.workbenchLayout,
        inFlight: existing?.inFlight,
      ),
    );
  }

  /// Synchronizes a live [SessionExecutionMode] override to the backend immediately.
  static Future<void> persistSessionModeOverride(
    BackendService backend,
    SessionExecutionMode? modeOverride,
  ) {
    return patchSessionState(
      backend,
      (SessionState? existing) => SessionState(
        activeConversationId: existing?.activeConversationId,
        scrollAnchor: existing?.scrollAnchor,
        composerDraft: existing?.composerDraft ?? '',
        backlog: existing?.backlog ?? const <String>[],
        modelOverride: existing?.modelOverride,
        sessionModeOverride: modeOverride,
        workbenchLayout: existing?.workbenchLayout,
        inFlight: existing?.inFlight,
      ),
    );
  }

  static ConversationSummary? _findMostRecentActiveSummary(
    List<ConversationSummary> summaries,
  ) {
    ConversationSummary? best;
    for (final summary in summaries) {
      if (summary.messageCount <= BigInt.zero) continue;
      if (best == null || summary.updatedAt > best.updatedAt) {
        best = summary;
      }
    }
    return best;
  }

  static Future<String?> _resolveConversationToRestore({
    required BackendService backend,
    required SessionState saved,
    required DateTime Function() clock,
  }) async {
    final String? inFlightConvId = saved.inFlight?.convId.field0;
    if (inFlightConvId != null && inFlightConvId.isNotEmpty) {
      return inFlightConvId;
    }
    final summaries = await backend.listConversations(
      Page(
        offset: BigInt.zero,
        limit: BigInt.from(kSessionRestoreRecentConversationLimit),
      ),
    );
    final String? savedConvId = saved.activeConversationId?.field0;
    final ConversationSummary? savedSummary = savedConvId == null
        ? null
        : summaries.where((s) => s.id.field0 == savedConvId).firstOrNull;
    final ConversationSummary? recentSummary =
        _findMostRecentActiveSummary(summaries);
    ConversationSummary? targetSummary = savedSummary;
    String? targetConvId = savedConvId;
    if (recentSummary != null &&
        (targetConvId == null ||
            savedSummary == null ||
            savedSummary.messageCount <= BigInt.zero ||
            recentSummary.updatedAt > savedSummary.updatedAt)) {
      targetSummary = recentSummary;
      targetConvId = recentSummary.id.field0;
    }
    if (targetConvId == null) return null;
    final int updatedSecs = targetSummary?.updatedAt.toInt() ?? 0;
    if (updatedSecs >= kMinRealUnixEpochSeconds) {
      final lastUpdated = DateTime.fromMillisecondsSinceEpoch(
        updatedSecs * Duration.millisecondsPerSecond,
      );
      if (clock().difference(lastUpdated) > kRecentChatResumeMaxAge) {
        await persistActiveConversation(backend, null);
        return null;
      }
    }
    return targetConvId;
  }

  static const String _kCloudModelPrefix = 'cloud:';
  static const String _kRemoteModelPrefix = 'remote:';
  static const String _kOsSlashPrefix = 'os/';
  static const String _kOsColonPrefix = 'os:';
  static const String _kRoutingKeyPinnedModelId = 'pinnedModelId';
  static const String _kRoutingKeyPinnedTier = 'pinnedTier';
  static const String _kRoutingKeyPolicy = 'policy';

  /// Returns `false` when the model catalogue has finished loading and [rawId]
  /// no longer matches any ready local model or registered cloud entry.
  static bool _isModelOverrideValidForLoadedCatalogue(Ref ref, String rawId) {
    final String trimmed = rawId.trim();
    if (trimmed.isEmpty) return false;
    final ModelManagerState modelState = ref.read(modelManagerProvider);
    if (modelState.catalogueState != ModelCatalogueLoadState.loaded) {
      return true;
    }
    if (trimmed.startsWith(_kCloudModelPrefix)) {
      final UnifiedTierCatalogueState tierState =
          ref.read(unifiedTierCatalogueProvider);
      return tierState.cloudCatalogueModels.containsKey(trimmed) ||
          modelState.models.any(
            (ModelItem m) =>
                m.isReady && ModelManagerNotifier.matchesModelId(m, trimmed),
          );
    }
    if (trimmed.startsWith(_kRemoteModelPrefix) ||
        trimmed.startsWith(_kOsSlashPrefix) ||
        trimmed.startsWith(_kOsColonPrefix)) {
      return true;
    }
    return modelState.models.any(
      (ModelItem m) =>
          m.isReady && ModelManagerNotifier.matchesModelId(m, trimmed),
    );
  }

  static void _restoreExtendedWorkbenchState(Ref? ref, String rawLayoutJson) {
    if (ref == null) return;
    try {
      final Object? decoded = jsonDecode(rawLayoutJson.trim());
      if (decoded is! Map<String, dynamic>) return;
      final Object? routingRaw = decoded['routingOverride'];
      if (routingRaw is Map) {
        final Map<String, Object?> routingMap =
            Map<String, Object?>.from(routingRaw.cast<String, Object?>());
        final String? pinnedId =
            (routingMap[_kRoutingKeyPinnedModelId] as String?)?.trim();
        if (pinnedId != null &&
            pinnedId.isNotEmpty &&
            !_isModelOverrideValidForLoadedCatalogue(ref, pinnedId)) {
          debugPrint(
            '[ChatSessionLifecycleHelpers] Cleared stale routingOverride.pinnedModelId '
            '"$pinnedId" not present in loaded ready catalogue.',
          );
          routingMap[_kRoutingKeyPinnedModelId] = null;
          final String pinnedTier =
              (routingMap[_kRoutingKeyPinnedTier] as String? ?? '').trim();
          if (routingMap[_kRoutingKeyPolicy] ==
                  ComposerRoutingPolicy.pin.wireSlug &&
              pinnedTier.isEmpty) {
            routingMap[_kRoutingKeyPolicy] =
                ComposerRoutingPolicy.auto.wireSlug;
          }
        }
        ref
            .read(composerRoutingOverrideProvider.notifier)
            .restoreFromJsonMap(routingMap);
      }
      final Object? compactionRaw = decoded['compactionConfig'];
      if (compactionRaw is Map) {
        ref
            .read(contextCompactionConfigProvider.notifier)
            .restoreFromJsonMap(compactionRaw.cast<String, Object?>());
      }
      final Object? panelsRaw = decoded['panelsState'];
      if (panelsRaw is Map) {
        ref
            .read(chatScreenPanelsProvider.notifier)
            .restoreFromJsonMap(panelsRaw.cast<String, Object?>());
      }
    } on Object catch (err) {
      debugPrint(
        '[ChatSessionLifecycleHelpers] _restoreExtendedWorkbenchState skipped: $err',
      );
    }
  }

  static agent_cfg.SessionExecutionMode fromBackendSessionExecutionMode(
    SessionExecutionMode mode,
  ) =>
      switch (mode) {
        SessionExecutionMode.standard =>
          agent_cfg.SessionExecutionMode.standard,
        SessionExecutionMode.anonymous =>
          agent_cfg.SessionExecutionMode.anonymous,
        SessionExecutionMode.yolo => agent_cfg.SessionExecutionMode.yolo,
        SessionExecutionMode.planReadOnly =>
          agent_cfg.SessionExecutionMode.planReadOnly,
      };

  /// Restores session state from backend according to the active [`AutoresumePolicy`].
  static Future<void> restoreLastSession({
    required BackendService backend,
    required Ref? ref,
    required AutoresumePolicy policy,
    required ChatState Function() readState,
    required Future<void> Function(String convId) loadConversation,
    required void Function(String convId, ChatState Function(ChatState) fn)
        updateConversationState,
    DateTime Function()? clock,
  }) async {
    if (readState().conversationId != null || readState().messages.isNotEmpty) {
      return;
    }
    final bool restoresView = switch (policy) {
      AutoresumePolicy.off => false,
      AutoresumePolicy.restoreView ||
      AutoresumePolicy.resumePrompt ||
      AutoresumePolicy.continueOutput =>
        true,
    };
    final saved = await backend.getSessionState();
    if (saved == null) return;
    final composerNotifier = ref?.read(composerProvider.notifier);
    if (saved.sessionModeOverride != null) {
      final agent_cfg.SessionExecutionMode restoredMode =
          fromBackendSessionExecutionMode(saved.sessionModeOverride!);
      ref?.read(agentConfigProvider.notifier).setExecutionMode(restoredMode);
      composerNotifier?.setPlanModeEnabled(
        restoredMode == agent_cfg.SessionExecutionMode.planReadOnly,
      );
    }
    if (!restoresView) {
      return;
    }
    if (composerNotifier != null) {
      if (saved.composerDraft.isNotEmpty || saved.backlog.isNotEmpty) {
        composerNotifier.applyBackendDraft(
          composerDraft: saved.composerDraft,
          promptHistory: saved.backlog,
        );
      }
      if (saved.modelOverride != null &&
          saved.modelOverride!.trim().isNotEmpty) {
        final String savedOverride = saved.modelOverride!.trim();
        if (ref != null &&
            !_isModelOverrideValidForLoadedCatalogue(ref, savedOverride)) {
          debugPrint(
            '[ChatSessionLifecycleHelpers] Cleared stale modelOverride '
            '"$savedOverride" not present in loaded ready catalogue.',
          );
          composerNotifier.setModelOverride(null, persist: false);
          unawaited(
            patchSessionState(
              backend,
              (SessionState? existing) => SessionState(
                activeConversationId: existing?.activeConversationId,
                scrollAnchor: existing?.scrollAnchor,
                composerDraft: existing?.composerDraft ?? '',
                backlog: existing?.backlog ?? const <String>[],
                modelOverride: null,
                sessionModeOverride: existing?.sessionModeOverride,
                workbenchLayout: existing?.workbenchLayout,
                inFlight: existing?.inFlight,
              ),
            ),
          );
        } else {
          composerNotifier.setModelOverride(saved.modelOverride,
              persist: false);
        }
      }
      final String? savedThinkingMode =
          DesktopLayoutState.extractThinkingModeFromJson(saved.workbenchLayout);
      if (savedThinkingMode != null) {
        composerNotifier.setThinkingMode(
          parseThinkingMode(savedThinkingMode),
          persist: false,
        );
      }
    }
    if (saved.workbenchLayout != null &&
        saved.workbenchLayout!.trim().isNotEmpty) {
      ref
          ?.read(desktopLayoutProvider.notifier)
          .restoreFromJsonString(saved.workbenchLayout!);
      _restoreExtendedWorkbenchState(ref, saved.workbenchLayout!);
    }
    final lastConv = await _resolveConversationToRestore(
      backend: backend,
      saved: saved,
      clock: clock ?? DateTime.now,
    );
    if (lastConv == null ||
        readState().conversationId != null ||
        readState().messages.isNotEmpty) {
      return;
    }
    composerNotifier?.setActiveConversationId(lastConv);
    if (ref?.read(routerProvider).currentRoute == AppRoute.chat) {
      ref?.read(routerProvider.notifier).openConversation(lastConv);
    }
    await loadConversation(lastConv);
    final current = readState();
    registerMessageEnvelopes(ref, current.messages);
    final bool hasInterruptedTail = current.messages.isNotEmpty &&
        (current.messages.last.role == MessageRole.user ||
            (current.messages.last.role == MessageRole.assistant &&
                (current.messages.last.executionStatus ==
                        TurnExecutionStatus.interrupted ||
                    current.messages.last.executionStatus ==
                        TurnExecutionStatus.stoppedByUser)));
    if (policy == AutoresumePolicy.continueOutput &&
        (saved.inFlight != null || hasInterruptedTail)) {
      updateConversationState(
        lastConv,
        (s) => s.copyWith(canContinue: true),
      );
    } else if (policy == AutoresumePolicy.resumePrompt &&
        (saved.inFlight != null || hasInterruptedTail) &&
        saved.composerDraft.isEmpty) {
      final lastUserMessage =
          current.messages.where((m) => m.role == MessageRole.user).lastOrNull;
      final inFlightPrompt = lastUserMessage?.content ?? '';
      if (inFlightPrompt.isNotEmpty) {
        composerNotifier?.applyBackendDraft(composerDraft: inFlightPrompt);
      }
    }
  }

  /// Evaluates whether the tail of [messages] represents an interrupted or unanswered turn that can be continued.
  static bool canContinueMessages(List<ChatMessage> messages) {
    if (messages.isEmpty) return false;
    final last = messages.last;
    if (last.role == MessageRole.user) {
      return true;
    }
    return last.role == MessageRole.assistant &&
        (last.executionStatus == TurnExecutionStatus.interrupted ||
            last.executionStatus == TurnExecutionStatus.stoppedByUser);
  }

  /// Scans assistant messages for `<flm-artifact>` / `<flm:artifact>` envelopes
  /// and registers them into [studio].
  static void registerMessageEnvelopesInto(
    StudioNotifier studio,
    Iterable<ChatMessage> messages,
  ) {
    for (final ChatMessage msg in messages) {
      if (msg.role != MessageRole.assistant) continue;
      final String content = msg.content;
      if (content.contains('<flm-artifact') ||
          content.contains('<flm:artifact')) {
        studio.parseAndRegisterEnvelopes(content);
      }
    }
  }

  /// Registers all `<flm-artifact>` envelopes from assistant messages using [ref].
  static void registerMessageEnvelopes(
    Ref? ref,
    Iterable<ChatMessage> messages,
  ) {
    if (ref == null) return;
    registerMessageEnvelopesInto(ref.read(studioProvider.notifier), messages);
  }

  /// Loads trajectory messages page and produces updated [`ChatState`].
  static Future<ChatState> resolveLoadedConversationState({
    required BackendService backend,
    required String convId,
    required int activePageSize,
    required ChatState? cachedState,
    Ref? ref,
  }) async {
    final summary = await backend.getConversation(convId);
    final bool summaryTitleIsDefault = summary.title.trim().isEmpty ||
        summary.title == 'New Conversation' ||
        summary.title == 'New Chat' ||
        summary.title.startsWith('Conversation ');
    final String resolvedTitle = (cachedState != null &&
            cachedState.conversationTitle.trim().isNotEmpty &&
            cachedState.conversationTitle != 'New Conversation' &&
            cachedState.conversationTitle != 'New Chat' &&
            !cachedState.conversationTitle.startsWith('Conversation ') &&
            summaryTitleIsDefault)
        ? cachedState.conversationTitle
        : summary.title;
    final bool cachedIsLive = cachedState != null &&
        (cachedState.isStreaming ||
            cachedState.messages.any((m) => m.isStreaming));
    if (cachedIsLive) {
      registerMessageEnvelopes(ref, cachedState.messages);
      return cachedState.copyWith(
        conversationId: convId,
        conversationTitle: resolvedTitle,
        activeBranch: summary.activeBranch.field0,
        clearError: true,
      );
    }
    try {
      final page = await backend.loadMessagesPage(
        convId,
        limit: activePageSize,
      );
      final mappedMessages = TrajectoryMapper.toChatMessages(page);
      registerMessageEnvelopes(ref, mappedMessages);
      final canContinue = canContinueMessages(mappedMessages);
      return (cachedState ?? const ChatState()).copyWith(
        conversationId: convId,
        conversationTitle: resolvedTitle,
        activeBranch: summary.activeBranch.field0,
        messages: mappedMessages,
        totalTokens: page.totalTokens,
        hasMoreOlderMessages: page.hasOlder,
        isLoadingOlderMessages: false,
        oldestLoadedMessageIndex: page.startIndex.toInt(),
        totalTrajectoryMessageCount: page.totalMessages.toInt(),
        isStreaming: false,
        canContinue: canContinue,
        clearActiveTurn: true,
        clearApproval: true,
        clearError: true,
      );
    } on UnsupportedBackendOperation catch (err, st) {
      debugPrint(
        '[ChatSessionLifecycleHelpers] loadMessagesPage unsupported: $err\n$st',
      );
      return (cachedState ?? const ChatState()).copyWith(
        conversationId: convId,
        conversationTitle: resolvedTitle,
        activeBranch: summary.activeBranch.field0,
        isLoadingOlderMessages: false,
        isStreaming: false,
        clearActiveTurn: true,
        clearApproval: true,
        clearError: true,
      );
    }
  }

  /// Records side effects following turn/stream completion (mood, TTS, stats, telemetry, read receipts).
  static void recordStreamCompletionSideEffects({
    required Ref? ref,
    required String msgId,
    required String? targetConvId,
    required ChatState updatedConvState,
    required TurnCompleted? usage,
    required bool lastTurnUsedSpeechOrVoice,
    required int activePageSize,
    required Future<void> Function(String convId, {int pageSize})
        loadConversation,
    required Future<void> Function() refreshRuntimeCatalog,
    void Function(String convId, ChatState nextState)?
        onBackgroundConversationReloaded,
    BackendService? backend,
    bool isFocused = true,
  }) {
    if (isFocused) {
      ref?.read(ferrisMoodProvider.notifier).onResponseArrived();
    }
    if (updatedConvState.messages.isEmpty) return;
    final lastMsg = updatedConvState.messages.firstWhere(
      (m) => m.id == msgId,
      orElse: () => updatedConvState.messages.last,
    );
    ref
        ?.read(studioProvider.notifier)
        .parseAndRegisterEnvelopes(lastMsg.content);
    if (isFocused) {
      _recordFocusedCompletionSideEffects(
        ref: ref,
        msgId: msgId,
        lastMsg: lastMsg,
        updatedConvState: updatedConvState,
        usage: usage,
        lastTurnUsedSpeechOrVoice: lastTurnUsedSpeechOrVoice,
      );
    }
    if (targetConvId != null && targetConvId.isNotEmpty) {
      _recordConversationCompletionSideEffects(
        ref: ref,
        targetConvId: targetConvId,
        lastMsg: lastMsg,
        updatedConvState: updatedConvState,
        usage: usage,
        activePageSize: activePageSize,
        loadConversation: loadConversation,
        refreshRuntimeCatalog: refreshRuntimeCatalog,
        onBackgroundConversationReloaded: onBackgroundConversationReloaded,
        backend: backend,
        isFocused: isFocused,
      );
    }
  }

  static void _recordFocusedCompletionSideEffects({
    required Ref? ref,
    required String msgId,
    required ChatMessage lastMsg,
    required ChatState updatedConvState,
    required TurnCompleted? usage,
    required bool lastTurnUsedSpeechOrVoice,
  }) {
    SemanticsService.announce(
      'Response ready: ${lastMsg.content}',
      TextDirection.ltr,
    );
    final ttsState = ref?.read(ttsProvider);
    if (ttsState?.shouldSpeakTurn(inputWasStt: lastTurnUsedSpeechOrVoice) ??
        false) {
      unawaited(
        ref?.read(ttsProvider.notifier).finalizeStreamingMessage(
              msgId,
              lastMsg.content,
              inputWasStt: lastTurnUsedSpeechOrVoice,
            ),
      );
    }
    final stats = lastMsg.stats;
    final tokPerSec = (usage?.tokensPerSecond ?? stats?.tokensPerSecond ?? 0.0);
    final ttftMs = (usage?.ttftMs ?? stats?.ttftMs ?? 0.0);
    ref?.read(nerdStatsNotifierProvider.notifier).recordTurnCompleted(
          promptTokens: usage?.promptTokens ?? stats?.promptTokens ?? 0,
          completionTokens:
              usage?.completionTokens ?? stats?.completionTokens ?? 0,
          tokensPerSecond: tokPerSec > 0 ? tokPerSec : 0.0,
          ttftMs: ttftMs > 0 ? ttftMs : 0.0,
          peakRssBytes: usage?.peakRssBytes,
          contextUsed: updatedConvState.totalTokens,
        );
    ref
        ?.read(nerdStatsNotifierProvider.notifier)
        .recordHostMetrics(contextUsed: updatedConvState.totalTokens);
  }

  static void _recordConversationCompletionSideEffects({
    required Ref? ref,
    required String targetConvId,
    required ChatMessage lastMsg,
    required ChatState updatedConvState,
    required TurnCompleted? usage,
    required int activePageSize,
    required Future<void> Function(String convId, {int pageSize})
        loadConversation,
    required Future<void> Function() refreshRuntimeCatalog,
    required void Function(String convId, ChatState nextState)?
        onBackgroundConversationReloaded,
    required BackendService? backend,
    required bool isFocused,
  }) {
    final int msgLen = updatedConvState.messages.length;
    final convNotifier = ref?.read(conversationListProvider.notifier);
    final stats = lastMsg.stats;
    final tokPerSec = (usage?.tokensPerSecond ?? stats?.tokensPerSecond ?? 0.0);
    final ttftMs = (usage?.ttftMs ?? stats?.ttftMs ?? 0.0);
    convNotifier?.updateMessageCount(targetConvId, msgLen);
    convNotifier?.recordTurnCompleted(
      targetConvId,
      isFocused: isFocused,
      preview: lastMsg.content,
      promptTokens: usage?.promptTokens ?? stats?.promptTokens,
      completionTokens: usage?.completionTokens ?? stats?.completionTokens,
      tokensPerSecond:
          tokPerSec.isFinite && tokPerSec > 0 ? tokPerSec.round() : null,
      ttftMs: ttftMs.isFinite && ttftMs > 0 ? ttftMs.round() : null,
    );
    if (isFocused) {
      final String? lastMsgId = updatedConvState.messages.isNotEmpty
          ? updatedConvState.messages.last.id
          : null;
      convNotifier?.markConversationReadAt(
        targetConvId,
        messageId: lastMsgId,
      );
    }
    final String prompt = msgLen >= 2
        ? updatedConvState.messages[msgLen - 2].content.trim().toLowerCase()
        : '';
    if (kTrajectoryMutatingSlashPrefixes.any(prompt.startsWith)) {
      if (isFocused) {
        unawaited(loadConversation(targetConvId, pageSize: activePageSize));
      } else if (backend != null && onBackgroundConversationReloaded != null) {
        unawaited(
          resolveLoadedConversationState(
            backend: backend,
            convId: targetConvId,
            activePageSize: activePageSize,
            cachedState: updatedConvState,
            ref: ref,
          ).then(
            (reloaded) =>
                onBackgroundConversationReloaded(targetConvId, reloaded),
          ),
        );
      }
    }
    if (kRuntimeCatalogReloadSlashPrefixes.any(prompt.startsWith)) {
      unawaited(refreshRuntimeCatalog());
    }
  }
}
