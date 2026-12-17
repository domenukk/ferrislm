import 'dart:async';
import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import '../../../core/markdown/rust_markdown_bridge.dart';
import '../../../core/platform/android_service.dart';
import '../../../core/platform/platform_detector.dart';
import '../../../core/providers/ferris_mood_provider.dart';
import '../../../core/router/app_router.dart';
import '../../../core/services/backend_service.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../core/services/frb_backend_service.dart';
import '../../../core/services/remote_backend_service.dart';
import '../../../core/services/tts_service.dart';
import '../../../core/services/turn_control_and_handoff_ffi_bridge.dart';
import '../../../core/services/turn_event.dart';
import '../../../core/services/web_screen_wake_lock.dart';
import '../../../core/services/webgpu_worker_backend_service.dart'
    show WebGpuWorkerBackendService, WebTrajectoryWakeupTurn;
import '../../../rust/api/mirror/models.dart';
import '../../composer/domain/composer_inline_tokenizer.dart';
import '../../composer/models/attachment_item.dart';
import '../../composer/models/line_review_comment.dart';
import '../../composer/models/slash_command.dart';
import '../../composer/models/thinking_mode.dart';
import '../../composer/presentation/widgets/session_mode_chip.dart'
    show toBackendSessionExecutionMode;
import '../../composer/providers/composer_provider.dart';
import '../../conversation/models/conversation_item.dart';
import '../../conversation/providers/conversation_list_provider.dart';
import 'chat_turn_helpers.dart';
import '../../model/providers/model_manager_provider.dart';
import '../../nerd_stats/state/nerd_stats_providers.dart'
    hide platformDetectorProvider;
import '../../settings/data/autoresume_policy.dart';
import '../../settings/models/settings_state.dart';
import '../../settings/providers/agent_config_provider.dart';
import '../../settings/providers/settings_provider.dart';
import '../../terminal/terminal_agent_tool_dispatcher.dart';
import '../../tool/models/tool_execution.dart';
import '../data/trajectory_mapper.dart';
import '../models/chat_message.dart';
import '../models/chat_state.dart';
import '../models/message_model_binding.dart';
import '../models/message_stats.dart';
import '../models/message_role.dart';
import '../presentation/empty_chat_view.dart' show kZeroModelGuardPrompt;
import 'chat_decision_queue.dart';
import 'chat_delta_coalescer.dart';
import 'chat_session_restore_coordinator.dart';
import 'chat_state_reducer.dart';
import 'chat_turn_dispatch_coordinator.dart';
import 'turn_queue_provider.dart';

export 'chat_decision_queue.dart';
export 'chat_session_restore_coordinator.dart';
export 'chat_turn_dispatch_coordinator.dart';

part 'chat_provider_slash_extension.dart';
part 'chat_provider_branch_extension.dart';

const String kDefaultConversationPresetId = 'default';
const String kDefaultTitleNewConversation = 'New Conversation';
const String kDefaultTitleNewChat = 'New Chat';
const String kDefaultTitleConversationPrefix = 'Conversation ';
const String kSlashCommandPrefix = '/';

class ChatNotifier extends StateNotifier<ChatState> {
  final BackendService _backend;
  final Ref? _ref;
  bool _lastTurnUsedSpeechOrVoice = false;
  final Map<String, bool> _turnUsedMicrophoneByMsgId = <String, bool>{};
  SlashCommandOutcome? _lastSlashOutcome;
  SlashOutcomeSideOpened? _activeSideChat;
  SlashOutcomeBtwAnswered? _activeBtwAnswer;
  SlashCommandOutcome? get lastSlashOutcome => _lastSlashOutcome;
  SlashOutcomeSideOpened? get activeSideChat => _activeSideChat;
  SlashOutcomeBtwAnswered? get activeBtwAnswer => _activeBtwAnswer;
  int _activePageSize = ChatState.kTrajectoryPageSize;
  final Map<String, ChatState> _conversationStates = <String, ChatState>{};
  final Map<String, Future<void>> _inFlightLoads = <String, Future<void>>{};
  final Map<String, StreamSubscription<TurnEvent>> _turnSubscriptions =
      <String, StreamSubscription<TurnEvent>>{};
  final Map<String, DateTime> _turnStartTimes = <String, DateTime>{};
  final Map<String, TurnCompleted> _completedUsages = <String, TurnCompleted>{};
  final Map<String, bool> _insideThinkTags = <String, bool>{};
  final Map<String, String> _backendMessageIdsByLocalId = <String, String>{};
  final Map<String, String> _pendingSyntheticTurnIds = <String, String>{};
  final Map<
      String,
      List<
          ({
            String text,
            List<AttachmentItem> attachments,
            ThinkingMode thinkingMode,
            bool? inputWasMicrophone,
          })>> _localQueuedTurnsByConv = <String,
      List<
          ({
            String text,
            List<AttachmentItem> attachments,
            ThinkingMode thinkingMode,
            bool? inputWasMicrophone,
          })>>{};
  final Set<String> _pausedLocalQueueConvs = <String>{};
  ProviderSubscription<SettingsState>? _autoresumeSubscription;
  StreamSubscription<WebTrajectoryWakeupTurn>? _webWakeupSubscription;
  late final bool _isAndroidPlatform;
  late final AndroidForegroundServiceManager? _androidForegroundService;
  bool _androidTurnServiceRunning = false;
  final WebScreenWakeLockController _webWakeLock;
  final Map<String, ScreenWakeLockLease> _webWakeLockLeases =
      <String, ScreenWakeLockLease>{};
  final Map<String, int> _webWakeLockEpochs = <String, int>{};

  static const int maxIdleCachedConversations = 16;
  late final ChatDeltaCoalescer _deltaCoalescer;
  bool _isDisposing = false;

  ChatState get _currentState => state;
  set _currentState(ChatState next) => state = next;
  ChatNotifier(
    this._backend, [
    this._ref,
    WebScreenWakeLockController? webWakeLock,
  ])  : _webWakeLock = webWakeLock ?? WebScreenWakeLockController.shared,
        super(const ChatState()) {
    _deltaCoalescer = ChatDeltaCoalescer(
      onFlushText: (String? convId, String msgId, String text) {
        if (_isDisposing || !mounted) return;
        appendStreamingDelta(msgId, text, convId: convId);
      },
      onFlushReasoning: (String? convId, String msgId, String reasoning) {
        if (_isDisposing || !mounted) return;
        appendReasoningDelta(msgId, reasoning, convId: convId);
      },
    );
    final ref = _ref;
    if (ref != null) {
      _isAndroidPlatform = ref.read(platformDetectorProvider).currentPlatform ==
          TargetPlatformType.android;
      _androidForegroundService = _isAndroidPlatform
          ? ref.read(androidForegroundServiceProvider)
          : null;
      _scheduleRestoreLastSession(ref);
      unawaited(refreshRuntimeCatalog());
    } else {
      _isAndroidPlatform =
          !kIsWeb && defaultTargetPlatform == TargetPlatform.android;
      _androidForegroundService =
          _isAndroidPlatform ? AndroidForegroundServiceManager() : null;
    }
    final BackendService backend = _backend;
    if (backend is WebGpuWorkerBackendService) {
      _webWakeupSubscription =
          backend.trajectoryWakeups.listen(_handleWebTrajectoryWakeup);
    }
  }

  void _handleWebTrajectoryWakeup(WebTrajectoryWakeupTurn wakeup) {
    if (_isDisposing || !mounted) return;
    final Ref? ref = _ref;
    if (ref == null) return;
    unawaited(
      ref
          .read(turnQueueProvider.notifier)
          .loadQueue(wakeup.conversationId, forceActive: false)
          .then((_) {
        if (_isDisposing || !mounted || !wakeup.isLeader) return;
        if (!isConversationActivelyStreaming(wakeup.conversationId)) {
          unawaited(
            drainQueuedTurnsIfModelReady(targetConvId: wakeup.conversationId),
          );
        }
      }),
    );
  }

  @override
  void dispose() {
    _isDisposing = true;
    _deltaCoalescer.dispose();
    _releaseAllWebTurnWakeLocks();
    if (_androidTurnServiceRunning) {
      _androidTurnServiceRunning = false;
      final AndroidForegroundServiceManager? mgr = _androidForegroundService;
      if (mgr != null) {
        unawaited(mgr.stopTurnService());
      }
    }
    _autoresumeSubscription?.close();
    _autoresumeSubscription = null;
    _webWakeupSubscription?.cancel();
    _webWakeupSubscription = null;
    for (final sub in _turnSubscriptions.values) {
      sub.cancel();
    }
    _turnSubscriptions.clear();
    super.dispose();
  }

  @visibleForTesting
  int get debugActiveTurnSubscriptionCount => _turnSubscriptions.length;

  @visibleForTesting
  int get debugCachedConversationCount => _conversationStates.length;

  @visibleForTesting
  int get debugTurnMicTrackingCount => _turnUsedMicrophoneByMsgId.length;

  @visibleForTesting
  bool get debugHasPendingCoalescedDeltas => _deltaCoalescer.hasPending;

  @visibleForTesting
  void debugFlushCoalescedDeltas() => _deltaCoalescer.flushAll();

  void _scheduleRestoreLastSession(Ref ref) {
    _autoresumeSubscription =
        ChatSessionRestoreCoordinator.scheduleRestoreLastSession(
      ref: ref,
      onRestore: restoreLastSession,
    );
  }

  SessionExecutionMode? _resolveBackendSessionModeOverride() {
    final AgentConfigState? cfgState = _ref?.read(agentConfigProvider);
    if (cfgState == null ||
        cfgState.activeExecutionMode == cfgState.config.defaultMode) {
      return null;
    }
    return toBackendSessionExecutionMode(cfgState.activeExecutionMode);
  }

  Future<void> _persistActiveConversation(
    String? convId, {
    bool syncSessionMode = false,
  }) =>
      ChatSessionRestoreCoordinator.persistActiveConversation(
        backend: _backend,
        convId: convId,
        sessionModeOverride:
            syncSessionMode ? _resolveBackendSessionModeOverride() : null,
        updateSessionMode: syncSessionMode && _ref != null,
        onError: (err) {
          if (convId != null) {
            _updateConversationState(
              convId,
              (s) => s.copyWith(errorMessage: err),
            );
          }
        },
      );

  static const int maxInMemoryUiMessages = 200;
  int _messageSeq = 0;

  String _resolveNewConversationPreset() {
    final String? configured = _ref?.read(settingsProvider).activePreset.trim();
    return (configured != null && configured.isNotEmpty)
        ? configured
        : kDefaultConversationPresetId;
  }

  void _pruneIdleConversations() {
    final List<String> evicted = pruneIdleConversationCache(
      conversationStates: _conversationStates,
      activeConvId: state.conversationId,
      activeSubscriptionConvIds: _turnSubscriptions.keys.toSet(),
      maxIdleConversations: maxIdleCachedConversations,
    );
    for (final String cid in evicted) {
      _turnStartTimes.remove(cid);
      _completedUsages.remove(cid);
      _insideThinkTags.remove(cid);
      _pendingSyntheticTurnIds.remove(cid);
    }
  }

  /// Saves and publishes an updated [ChatState] for [convId], capping the in-memory UI
  void _setConversationState(String convId, ChatState nextState) {
    ChatState bounded = nextState;
    if (bounded.messages.length > maxInMemoryUiMessages) {
      final evicted = bounded.messages.length - maxInMemoryUiMessages;
      bounded = bounded.copyWith(
        messages: bounded.messages.sublist(evicted),
        oldestLoadedMessageIndex: bounded.oldestLoadedMessageIndex + evicted,
        hasMoreOlderMessages: true,
      );
    }
    _conversationStates.remove(convId);
    _conversationStates[convId] = bounded;
    if (state.conversationId == convId) {
      state = bounded;
    }
    _pruneIdleConversations();
  }

  /// Mutates the stored [ChatState] for [convId] and updates active [state] if [convId] is visible.
  ChatState _updateConversationState(
    String convId,
    ChatState Function(ChatState current) updater,
  ) {
    final current = _conversationStates[convId] ??
        (state.conversationId == convId
            ? state
            : ChatState(conversationId: convId));
    final nextState = updater(current);
    _setConversationState(convId, nextState);
    return _conversationStates[convId] ?? nextState;
  }

  /// Loads or switches to a conversation by ID while preserving any in-flight conversation state.
  Future<void> loadConversation(
    String convId, {
    int pageSize = ChatState.kTrajectoryPageSize,
  }) {
    final Future<void>? existing = _inFlightLoads[convId];
    if (existing != null) {
      return existing;
    }
    final Future<void> future = _loadConversationImpl(
      convId,
      pageSize: pageSize,
    );
    _inFlightLoads[convId] = future;
    return future.whenComplete(() {
      if (identical(_inFlightLoads[convId], future)) {
        _inFlightLoads.remove(convId);
      }
    });
  }

  Future<void> _loadConversationImpl(
    String convId, {
    required int pageSize,
  }) async {
    final previousConvId = state.conversationId;
    _deltaCoalescer.flushForConversation(previousConvId);
    _deltaCoalescer.flushForConversation(convId);
    _ref?.read(composerProvider.notifier).setActiveConversationId(convId);
    if (previousConvId != null && previousConvId != convId) {
      _conversationStates.remove(previousConvId);
      _conversationStates[previousConvId] = state;
      _ref?.read(composerProvider.notifier).clear();
      if (_ref?.read(ttsProvider).hasActiveSession ?? false) {
        unawaited(_ref?.read(ttsProvider.notifier).stop());
      }
    }
    try {
      _activePageSize = pageSize > 0 ? pageSize : ChatState.kTrajectoryPageSize;
      final resolvedState =
          await ChatProviderHelpers.resolveLoadedConversationState(
        backend: _backend,
        convId: convId,
        activePageSize: _activePageSize,
        cachedState: _conversationStates[convId],
      );
      final nextState =
          await ChatTurnDispatchCoordinator.synchronizeResumedTurnSnapshot(
        convId: convId,
        loadedState: resolvedState,
        hasActiveSubscription: _turnSubscriptions.containsKey(convId),
      );
      _conversationStates.remove(convId);
      _conversationStates[convId] = nextState;
      state = nextState;
      _pruneIdleConversations();
      unawaited(_backend.setForeground(convId));
      _ref
          ?.read(nerdStatsNotifierProvider.notifier)
          .recordHostMetrics(contextUsed: nextState.totalTokens);
      _ref?.read(turnQueueProvider.notifier).loadQueue(convId);
      await _persistActiveConversation(convId);
      final ref = _ref;
      if (ref != null) {
        final String? lastMsgId =
            nextState.messages.isNotEmpty ? nextState.messages.last.id : null;
        unawaited(
          ref
              .read(conversationListProvider.notifier)
              .markConversationReadAt(convId, messageId: lastMsgId),
        );
      }
    } catch (e, st) {
      debugPrint('[ChatNotifier] loadConversation($convId) failed: $e\n$st');
      state = state.copyWith(errorMessage: e.toString());
    }
  }

  /// Refreshes tool skills and MCP runtime catalog from backend.
  Future<void> refreshRuntimeCatalog() async {
    final ref = _ref;
    if (ref == null) return;
    try {
      await ref
          .read(composerProvider.notifier)
          .refreshRuntimeCatalogFromBackend(_backend);
    } catch (err, stackTrace) {
      debugPrint(
          '[ChatNotifier] refreshRuntimeCatalog failed: $err\n$stackTrace');
    }
  }

  /// Fetches the next older page of messages on demand when scrolling near the top of the trajectory.
  Future<void> loadOlderMessagesPage() async {
    if (!state.hasMoreOlderMessages || state.isLoadingOlderMessages) {
      return;
    }
    final convId = state.conversationId;
    if (convId == null) return;
    final beforeIndex = state.oldestLoadedMessageIndex;
    state = state.copyWith(isLoadingOlderMessages: true);
    try {
      final page = await _backend.loadMessagesPage(
        convId,
        beforeIndex: beforeIndex,
        limit: _activePageSize,
      );
      final olderSlice = TrajectoryMapper.toChatMessages(page);
      _updateConversationState(convId, (s) {
        return s.copyWith(
          messages: <ChatMessage>[...olderSlice, ...s.messages],
          totalTokens: page.totalTokens > 0 ? page.totalTokens : s.totalTokens,
          oldestLoadedMessageIndex: page.startIndex.toInt(),
          hasMoreOlderMessages: page.hasOlder,
          isLoadingOlderMessages: false,
          totalTrajectoryMessageCount: page.totalMessages.toInt(),
        );
      });
    } catch (e, st) {
      debugPrint('[ChatNotifier] loadOlderMessagesPage failed: $e\n$st');
      _updateConversationState(
        convId,
        (s) => s.copyWith(
            isLoadingOlderMessages: false, errorMessage: e.toString()),
      );
    }
  }

  /// Sends a new user prompt turn and starts streaming assistant tokens.
  Future<void> sendMessage(
    String text,
    List<AttachmentItem> attachments, {
    ThinkingMode thinkingMode = ThinkingMode.auto,
    bool? inputWasMicrophone,
    List<LineReviewComment> lineComments = const <LineReviewComment>[],
  }) =>
      sendMessageToConversation(text, attachments,
          thinkingMode: thinkingMode,
          inputWasMicrophone: inputWasMicrophone,
          lineComments: lineComments);

  /// Sends a new user prompt turn to [targetConvId] (or the active conversation) and starts streaming assistant tokens.
  Future<void> sendMessageToConversation(
    String text,
    List<AttachmentItem> attachments, {
    ThinkingMode thinkingMode = ThinkingMode.auto,
    bool? inputWasMicrophone,
    String? targetConvId,
    List<LineReviewComment> lineComments = const <LineReviewComment>[],
  }) async {
    final List<LineReviewComment> capturedLineComments = lineComments.isNotEmpty
        ? List<LineReviewComment>.unmodifiable(lineComments)
        : List<LineReviewComment>.unmodifiable(
            _ref?.read(composerProvider).lineComments ??
                const <LineReviewComment>[],
          );
    if (text.trim().isEmpty &&
        attachments.isEmpty &&
        capturedLineComments.isEmpty) {
      return;
    }
    final List<SlashCommand> availableCommands =
        _ref?.read(composerProvider.notifier).availableCommands ??
            SlashCommand.defaultCommands;
    final List<SlashCommand> effectiveCatalog = availableCommands.isNotEmpty
        ? availableCommands
        : SlashCommand.defaultCommands;
    final InlineSlashInvocation? inlineSlash = extractInlineSlashCommand(
      prompt: text,
      catalog: effectiveCatalog,
    );
    final bool isRawLeadingSlash =
        attachments.isEmpty && text.trim().startsWith(kSlashCommandPrefix);
    final bool isSlashCmd = inlineSlash != null || isRawLeadingSlash;
    if (_ref != null &&
        !isSlashCmd &&
        !ChatTurnDispatchCoordinator.hasReadyModel(ref: _ref) &&
        !await ChatTurnDispatchCoordinator.ensureReadyModel(ref: _ref)) {
      _applyStateUpdate(
        targetConvId ?? state.conversationId,
        (s) =>
            s.copyWith(isStreaming: false, errorMessage: kZeroModelGuardPrompt),
      );
      return;
    }
    final String? convId =
        await _ensureTargetConversationForSend(targetConvId, text);
    if (convId == null) return;
    if (isSlashCmd) {
      final SlashCommandOutcome? outcome = await _dispatchInlineSlashTurn(
        convId,
        text.trim(),
        commandLine: inlineSlash?.commandLine ?? text.trim(),
        attachments: attachments,
      );
      final String remainingPrompt = inlineSlash?.remainingPrompt.trim() ?? '';
      final bool didClearOrFork =
          outcome is SlashOutcomeClear || outcome is SlashOutcomeForked;
      if (remainingPrompt.isNotEmpty &&
          !didClearOrFork &&
          (_ref == null ||
              ChatTurnDispatchCoordinator.hasReadyModel(ref: _ref))) {
        await _dispatchStreamingModelTurn(
          convId: convId,
          text: remainingPrompt,
          attachments: attachments,
          thinkingMode: thinkingMode,
          inputWasMicrophone: inputWasMicrophone,
          lineComments: capturedLineComments,
          appendUserMessage: false,
        );
      }
      return;
    }
    await _dispatchStreamingModelTurn(
      convId: convId,
      text: text,
      attachments: attachments,
      thinkingMode: thinkingMode,
      inputWasMicrophone: inputWasMicrophone,
      lineComments: capturedLineComments,
    );
  }

  Future<String?> _ensureTargetConversationForSend(
    String? targetConvId,
    String text,
  ) async {
    var convId = targetConvId ?? state.conversationId;
    if (convId == null) {
      try {
        convId = await _backend.createConversation(
          _resolveNewConversationPreset(),
        );
        state = state.copyWith(conversationId: convId, isStreaming: false);
        _conversationStates.remove(convId);
        _conversationStates[convId] = state;
        _pruneIdleConversations();
        _ref?.read(composerProvider.notifier).setActiveConversationId(convId);
        _ref?.read(routerProvider.notifier).openConversation(convId);
        unawaited(_backend.setForeground(convId));
        await _persistActiveConversation(convId, syncSessionMode: true);
        await _ref?.read(conversationListProvider.notifier).loadConversations();
      } catch (e, st) {
        debugPrint('[ChatNotifier] createConversation failed: $e\n$st');
        state = state.copyWith(errorMessage: e.toString());
        return null;
      }
    } else if (targetConvId == null || targetConvId == state.conversationId) {
      _ref?.read(composerProvider.notifier).setActiveConversationId(convId);
      if (_resolveBackendSessionModeOverride() != null) {
        await _persistActiveConversation(convId, syncSessionMode: true);
      } else {
        unawaited(_persistActiveConversation(convId, syncSessionMode: true));
      }
    }
    final activeBaseState = _conversationStates[convId] ??
        (state.conversationId == convId
            ? state
            : ChatState(conversationId: convId));
    final isDefaultTitle =
        activeBaseState.conversationTitle == kDefaultTitleNewConversation ||
            activeBaseState.conversationTitle == kDefaultTitleNewChat ||
            activeBaseState.conversationTitle
                .startsWith(kDefaultTitleConversationPrefix) ||
            activeBaseState.conversationTitle.trim().isEmpty;
    final promptTitle = LineReviewComment.stripPromptEnvelopesForTitle(text);
    if (isDefaultTitle && promptTitle.isNotEmpty) {
      renameActiveConversation(convId, promptTitle);
    }
    return convId;
  }

  /// Executes [cmd] via [executeSlashCommand], catching any failure and recording it into
  /// [ChatState.errorMessage] so UI and keyboard-shortcut callers never crash uncaught.
  Future<SlashCommandOutcome?> executeSlashCommandGuarded(
    String cmd, {
    String? targetConvId,
  }) async {
    final String? initialConvId = targetConvId ?? state.conversationId;
    try {
      return await executeSlashCommand(cmd, targetConvId: targetConvId);
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[ChatNotifier] executeSlashCommand($cmd) failed: $err\n$stackTrace',
      );
      final String? resolvedConvId = initialConvId ?? state.conversationId;
      _applyStateUpdate(
        resolvedConvId,
        (s) => s.copyWith(
          isStreaming: false,
          errorMessage: err.toString(),
        ),
      );
      if (state.conversationId == null && resolvedConvId != null) {
        state = state.copyWith(
          conversationId: resolvedConvId,
          isStreaming: false,
          errorMessage: err.toString(),
        );
      }
      return null;
    }
  }

  Future<SlashCommandOutcome?> _dispatchInlineSlashTurn(
    String convId,
    String trimmed, {
    String? commandLine,
    List<AttachmentItem> attachments = const <AttachmentItem>[],
  }) async {
    final userMsg = ChatMessage(
      id: 'msg_${DateTime.now().microsecondsSinceEpoch}_u',
      role: MessageRole.user,
      content: trimmed,
      attachments: attachments,
      createdAt: DateTime.now(),
    );
    _updateConversationState(
      convId,
      (s) => s.copyWith(
        conversationId: convId,
        messages: <ChatMessage>[...s.messages, userMsg],
        clearError: true,
      ),
    );
    final SlashCommandOutcome? outcome = await executeSlashCommandGuarded(
      commandLine ?? trimmed,
      targetConvId: convId,
    );
    final latestCount = (_conversationStates[convId] ?? state).messages.length;
    _ref
        ?.read(conversationListProvider.notifier)
        .updateMessageCount(convId, latestCount);
    return outcome;
  }

  Future<void> _dispatchStreamingModelTurn({
    required String convId,
    required String text,
    required List<AttachmentItem> attachments,
    required ThinkingMode thinkingMode,
    required bool? inputWasMicrophone,
    required List<LineReviewComment> lineComments,
    bool appendUserMessage = true,
  }) async {
    final composerState = _ref?.read(composerProvider);
    final bool hasSttSystemTag =
        text.contains('<SYSTEM> The following text is from speech to text');
    final bool usedMicrophone = inputWasMicrophone ??
        (hasSttSystemTag ||
            (composerState?.isFromMicrophone ?? false) ||
            (composerState?.isFromSpeechToText ?? false));
    _lastTurnUsedSpeechOrVoice = usedMicrophone;
    final currentConvState = _conversationStates[convId] ??
        (state.conversationId == convId
            ? state
            : ChatState(conversationId: convId));
    if (currentConvState.isStreaming ||
        currentConvState.messages.any((m) => m.isStreaming)) {
      final ref = _ref;
      if (ref != null) {
        await ref.read(turnQueueProvider.notifier).enqueuePrompt(text,
            attachmentIds: attachments.map((a) => a.id).toList(growable: false),
            attachments: attachments,
            targetConvId: convId);
      } else {
        _localQueuedTurnsByConv
            .putIfAbsent(
          convId,
          () => <({
            String text,
            List<AttachmentItem> attachments,
            ThinkingMode thinkingMode,
            bool? inputWasMicrophone,
          })>[],
        )
            .add((
          text: text,
          attachments: attachments,
          thinkingMode: thinkingMode,
          inputWasMicrophone: inputWasMicrophone,
        ));
      }
      return;
    }
    _pausedLocalQueueConvs.remove(convId);
    final bool anyOtherConversationStreaming = _conversationStates.entries.any(
      (entry) => entry.key != convId && entry.value.isStreaming,
    );
    final nowMs = DateTime.now().microsecondsSinceEpoch;
    final seq = ++_messageSeq;
    final resolvedBinding = ChatTurnDispatchCoordinator.resolveModelBinding(
      ref: _ref,
      prompt: text,
      attachments: attachments,
    );
    final settingsSnap = _ref?.read(settingsProvider);
    final bool isRemoteBackend = (settingsSnap != null &&
            (settingsSnap.isRemoteBackend ||
                settingsSnap.backendMode.isRemote)) ||
        _backend is RemoteBackendService;
    final assistantMsgId = 'msg_${nowMs}_${seq}_a';
    _turnUsedMicrophoneByMsgId[assistantMsgId] = usedMicrophone;
    final turnMessages = ChatTurnDispatchCoordinator.createTurnMessages(
      text: text,
      attachments: attachments,
      assistantMsgId: assistantMsgId,
      resolvedBinding: resolvedBinding,
      isAwaitingCompute: anyOtherConversationStreaming,
      seq: seq,
      nowMicros: nowMs,
      isRemoteBackend: isRemoteBackend,
    );
    final baseState = _conversationStates[convId] ??
        (state.conversationId == convId
            ? state
            : ChatState(conversationId: convId));
    final updatedMessages = <ChatMessage>[
      ...baseState.messages,
      if (appendUserMessage) turnMessages.userMsg,
      turnMessages.assistantMsg,
    ];
    _turnStartTimes[convId] = DateTime.now();
    _completedUsages.remove(convId);
    ChatTurnHelpers.resetThinkTagState(_insideThinkTags, convId);
    final turnId = 'turn_${nowMs}_$seq';
    _pendingSyntheticTurnIds[convId] = turnId;
    final int promptTokenEstimate =
        text.trim().isEmpty ? 0 : ((text.trim().length + 3) ~/ 4);
    _setConversationState(
      convId,
      baseState.copyWith(
        conversationId: convId,
        messages: updatedMessages,
        totalTokens: baseState.totalTokens + promptTokenEstimate,
        isStreaming: true,
        isTurnPaused: false,
        canContinue: false,
        activeTurnId: turnId,
        clearError: true,
      ),
    );
    _ref
        ?.read(conversationListProvider.notifier)
        .updateMessageCount(convId, updatedMessages.length);
    _ref?.read(conversationListProvider.notifier).updateConversationLiveState(
          convId,
          anyOtherConversationStreaming
              ? const ConversationQueuedState(position: 1)
              : const ConversationGeneratingState(
                  phase: ConversationOverviewConstants.subtitleRunning,
                ),
          lastMessagePreview: text.trim(),
          isFocused: convId == state.conversationId,
        );
    _maybeStartAndroidForegroundTurnService(turnId);
    _acquireWebTurnWakeLock(convId);
    bool streamAttached = false;
    try {
      final ({String modelId, String reason}) effectiveBinding;
      try {
        effectiveBinding =
            await ChatTurnDispatchCoordinator.ensureRoutedModelLoaded(
          ref: _ref,
          binding: resolvedBinding,
          anotherTurnStreaming: anyOtherConversationStreaming,
        );
      } on Object catch (err, st) {
        debugPrint(
          '[ChatNotifier] ensureRoutedModelLoaded($turnId) failed: $err\n$st',
        );
        _handleStreamError(err, convId: convId);
        _maybeStopAndroidForegroundTurnService();
        return;
      }
      if (!mounted) {
        _maybeStopAndroidForegroundTurnService(force: true);
        return;
      }
      if (_conversationStates[convId]?.activeTurnId != turnId) {
        _maybeStopAndroidForegroundTurnService();
        return;
      }
      if (effectiveBinding != resolvedBinding) {
        final ChatState? currentConv = _conversationStates[convId];
        if (currentConv != null) {
          _setConversationState(
            convId,
            currentConv.copyWith(
              messages: <ChatMessage>[
                for (final ChatMessage m in currentConv.messages)
                  if (m.id == assistantMsgId)
                    m.copyWith(
                      modelBinding: MessageModelBinding(
                        modelId: effectiveBinding.modelId,
                        backend: effectiveBinding.modelId.startsWith('cloud:')
                            ? 'cloud'
                            : (isRemoteBackend ? 'remote' : 'local'),
                        reason: effectiveBinding.reason,
                        resolvedAtMs: DateTime.now().millisecondsSinceEpoch,
                      ),
                    )
                  else
                    m,
              ],
            ),
          );
        }
      }
      final provenance = ChatTurnDispatchCoordinator.resolveProvenance(
        ref: _ref,
        text: text,
        attachments: attachments,
        modelId: effectiveBinding.modelId,
        usedMicrophone: usedMicrophone,
        hasSttSystemTag: hasSttSystemTag,
      );
      final input = ChatTurnDispatchCoordinator.createUserInput(
        text: text,
        attachments: attachments,
        thinkingMode: thinkingMode,
        modelId: effectiveBinding.modelId,
        provenance: provenance,
        explicitOverride: composerState?.selectedModelOverride,
        clientMessageId: turnMessages.userMsg.id,
        lineComments: lineComments,
      );
      for (final LineReviewComment c in lineComments) {
        _ref?.read(composerProvider.notifier).removeLineComment(c.id);
      }
      unawaited(_turnSubscriptions.remove(convId)?.cancel());
      _turnSubscriptions[convId] = _backend.send(convId, input).listen(
            (event) =>
                _handleIncomingEvent(assistantMsgId, event, convId: convId),
            onError: (Object err, StackTrace st) {
              debugPrint('[ChatNotifier] send stream error: $err\n$st');
              _handleStreamError(err,
                  convId: convId, expectedMsgId: assistantMsgId);
            },
            onDone: () => _handleStreamDone(assistantMsgId, convId: convId),
          );
      streamAttached = true;
    } finally {
      if (!streamAttached) _releaseWebTurnWakeLock(convId);
    }
  }

  void _enqueueTtsDelta(String msgId, String chunk,
      {required bool inputWasStt}) {
    if (_isDisposing || !mounted) return;
    _ref?.read(ttsProvider.notifier).enqueueStreamingDelta(
          msgId,
          chunk,
          inputWasStt: inputWasStt,
        );
  }

  void appendStreamingDelta(String msgId, String deltaText, {String? convId}) {
    final targetConvId = convId ?? state.conversationId;
    final bool turnUsedMic =
        (_turnUsedMicrophoneByMsgId[msgId] ?? _lastTurnUsedSpeechOrVoice) &&
            (targetConvId == null || targetConvId == state.conversationId);
    ChatTurnHelpers.appendStreamingDelta(
      msgId: msgId,
      deltaText: deltaText,
      convId: convId,
      activeConversationId: state.conversationId,
      turnUsedMic: turnUsedMic,
      insideThinkTags: _insideThinkTags,
      onAppendReasoning: appendReasoningDelta,
      applyStateUpdate: _applyStateUpdate,
      onEnqueueTts: _enqueueTtsDelta,
    );
  }

  void appendReasoningDelta(
    String msgId,
    String reasoningChunk, {
    String? convId,
  }) {
    final targetConvId = convId ?? state.conversationId;
    final startTime =
        targetConvId != null ? _turnStartTimes[targetConvId] : null;
    final elapsed = startTime != null
        ? DateTime.now().difference(startTime)
        : Duration.zero;
    _applyStateUpdate(
      targetConvId,
      (s) => s.appendReasoning(msgId, reasoningChunk, elapsed),
    );
  }

  void appendToolCall(String msgId, ToolExecution tool, {String? convId}) {
    _applyStateUpdate(
      convId ?? state.conversationId,
      (s) => s.appendTool(msgId, tool),
    );
    TerminalAgentToolDispatcher.syncToolExecution(
      tool,
      ref: _ref,
      convId: convId ?? state.conversationId,
    );
  }

  void updateToolResult(
    String msgId,
    String toolId,
    String preview,
    Duration duration, {
    String? convId,
  }) {
    _applyStateUpdate(
      convId ?? state.conversationId,
      (s) => s.updateTool(msgId, toolId, preview, duration),
    );
    TerminalAgentToolDispatcher.completeToolExecution(
      callId: toolId,
      succeeded: true,
      resultPreview: preview,
      duration: duration,
      ref: _ref,
    );
  }

  void _applyStateUpdate(
    String? targetConvId,
    ChatState Function(ChatState) fn,
  ) {
    if (targetConvId != null) {
      _updateConversationState(targetConvId, fn);
    } else {
      state = fn(state);
    }
  }

  void _flushPendingThinkTag(String msgId, {String? convId}) {
    final String? targetConvId = convId ?? state.conversationId;
    final bool turnUsedMic =
        (_turnUsedMicrophoneByMsgId[msgId] ?? _lastTurnUsedSpeechOrVoice) &&
            (targetConvId == null || targetConvId == state.conversationId);
    ChatTurnHelpers.flushPendingThinkTagBuffer(
      msgId: msgId,
      convId: convId,
      activeConversationId: state.conversationId,
      turnUsedMic: turnUsedMic,
      insideThinkTags: _insideThinkTags,
      onAppendReasoning: appendReasoningDelta,
      applyStateUpdate: _applyStateUpdate,
      onEnqueueTts: _enqueueTtsDelta,
    );
  }

  void _handleIncomingEvent(String msgId, TurnEvent event, {String? convId}) {
    final String? targetConvId = convId ?? state.conversationId;
    final ChatState currentConv = _conversationStates[targetConvId] ?? state;
    final bool allowAfterFinalize = event is TitleGenerated ||
        event is ConversationSummaryUpdated ||
        event is AsyncToolCompleted;
    final List<ChatMessage> msgs = currentConv.messages;
    final bool matchesStreaming =
        (msgs.isNotEmpty && msgs.last.id == msgId && msgs.last.isStreaming) ||
            msgs.any((ChatMessage m) => m.id == msgId && m.isStreaming);
    if (!allowAfterFinalize && !matchesStreaming) {
      return;
    }
    final bool isFocused =
        targetConvId == null || targetConvId == state.conversationId;
    if (event is TextDelta) {
      if (isFocused) {
        _ref?.read(ferrisMoodProvider.notifier).onStreamingStarted();
      }
      _deltaCoalescer.enqueueText(targetConvId, msgId, event.text);
      return;
    }
    if (event is BtwStreamDelta) {
      if (isFocused) {
        _ref?.read(ferrisMoodProvider.notifier).onStreamingStarted();
      }
      _deltaCoalescer.enqueueText(targetConvId, msgId, event.text);
      return;
    }
    if (event is ReasoningDelta) {
      if (isFocused) {
        _ref?.read(ferrisMoodProvider.notifier).onThinkingStarted();
      }
      _deltaCoalescer.enqueueReasoning(targetConvId, msgId, event.text);
      return;
    }
    if (event is! TurnStatsSampled && event is! InferenceTelemetry) {
      _deltaCoalescer.flushForConversation(targetConvId);
    }
    ChatTurnHelpers.handleIncomingEvent(
        msgId: msgId,
        event: event,
        convId: convId,
        activeConversationId: state.conversationId,
        ref: _ref,
        completedUsages: _completedUsages,
        backendMessageIdsByLocalId: _backendMessageIdsByLocalId,
        applyStateUpdate: _applyStateUpdate,
        onAppendStreamingDelta: appendStreamingDelta,
        onAppendReasoningDelta: appendReasoningDelta,
        onAppendToolCall: appendToolCall,
        onStreamDone: _handleStreamDone,
        onStreamError: (Object err, {String? convId}) =>
            _handleStreamError(err, convId: convId, expectedMsgId: msgId),
        onFlushPendingThinkTag: _flushPendingThinkTag);
  }

  void _handleStreamError(Object error,
      {String? convId, String? expectedMsgId}) {
    final String? targetConvId = convId ?? state.conversationId;
    _deltaCoalescer.flushForConversation(targetConvId);
    if (expectedMsgId != null) {
      final ChatState currentConv = _conversationStates[targetConvId] ?? state;
      if (!currentConv.messages
          .any((m) => m.id == expectedMsgId && m.isStreaming)) {
        _turnUsedMicrophoneByMsgId.remove(expectedMsgId);
        return;
      }
    }
    if (targetConvId != null) {
      _pendingSyntheticTurnIds.remove(targetConvId);
      unawaited(_turnSubscriptions.remove(targetConvId)?.cancel());
    }
    _releaseWebTurnWakeLock(targetConvId);
    ChatTurnHelpers.handleStreamError(
        error: error,
        convId: convId,
        activeConversationId: state.conversationId,
        ref: _ref,
        onBeforeFinalizeFailedTurn: (String? cid) {
          if (_ref == null) {
            cid != null
                ? _pausedLocalQueueConvs.add(cid)
                : _pausedLocalQueueConvs.addAll(_localQueuedTurnsByConv.keys);
          }
        },
        onFinalizeActiveAssistant: _finalizeActiveAssistant,
        applyStateUpdate: _applyStateUpdate);
    if (expectedMsgId != null) {
      _turnUsedMicrophoneByMsgId.remove(expectedMsgId);
    }
    _maybeStopAndroidForegroundTurnService();
  }

  void _handleStreamDone(String msgId, {String? convId}) {
    final targetConvId = convId ?? state.conversationId;
    _deltaCoalescer.flushForConversation(targetConvId);
    if (targetConvId != null) {
      _pendingSyntheticTurnIds.remove(targetConvId);
      _turnSubscriptions.remove(targetConvId);
    }
    _releaseWebTurnWakeLock(targetConvId);
    final currentConvState = _conversationStates[targetConvId] ?? state;
    final targetMsg =
        currentConvState.messages.where((m) => m.id == msgId).firstOrNull;
    if (targetMsg == null || !targetMsg.isStreaming) {
      _turnUsedMicrophoneByMsgId.remove(msgId);
      return;
    }
    final bool isFocusedConversation =
        targetConvId == null || targetConvId == state.conversationId;
    final bool turnUsedMic =
        (_turnUsedMicrophoneByMsgId[msgId] ?? _lastTurnUsedSpeechOrVoice) &&
            isFocusedConversation;
    _finalizeActiveAssistant(canContinue: false, convId: targetConvId);
    _turnUsedMicrophoneByMsgId.remove(msgId);
    final String? backendMsgId = _backendMessageIdsByLocalId.remove(msgId);
    if (backendMsgId != null && backendMsgId.isNotEmpty) {
      _applyStateUpdate(
        targetConvId,
        (s) => s.copyWith(
          messages: s.messages
              .map((m) => m.id == msgId ? m.copyWith(id: backendMsgId) : m)
              .toList(growable: false),
        ),
      );
    }
    final String effectiveMsgId =
        (backendMsgId != null && backendMsgId.isNotEmpty)
            ? backendMsgId
            : msgId;
    final updatedConvState = _conversationStates[targetConvId] ?? state;
    ChatProviderHelpers.recordStreamCompletionSideEffects(
      ref: _ref,
      msgId: effectiveMsgId,
      targetConvId: targetConvId,
      updatedConvState: updatedConvState,
      usage: _completedUsages[targetConvId],
      lastTurnUsedSpeechOrVoice: turnUsedMic,
      activePageSize: _activePageSize,
      loadConversation: loadConversation,
      refreshRuntimeCatalog: refreshRuntimeCatalog,
      onBackgroundConversationReloaded: _setConversationState,
      backend: _backend,
      isFocused: isFocusedConversation,
    );
    unawaited(
      drainQueuedTurnsIfModelReady(targetConvId: targetConvId).whenComplete(
        _maybeStopAndroidForegroundTurnService,
      ),
    );
  }

  void _finalizeActiveAssistant({
    required bool canContinue,
    TurnExecutionStatus executionStatus = TurnExecutionStatus.completed,
    String? failureReason,
    String? convId,
  }) {
    final String? targetConvId = convId ?? state.conversationId;
    final bool isFocused =
        targetConvId == null || targetConvId == state.conversationId;
    ChatTurnHelpers.finalizeActiveAssistant(
      targetConvId: targetConvId,
      canContinue: canContinue,
      executionStatus: executionStatus,
      failureReason: failureReason,
      turnStartTimes: _turnStartTimes,
      reportedStats: _reportedStats,
      insideThinkTags: _insideThinkTags,
      onFlushVisibleTts: (String mId, String chunk) => _enqueueTtsDelta(
        mId,
        chunk,
        inputWasStt:
            (_turnUsedMicrophoneByMsgId[mId] ?? _lastTurnUsedSpeechOrVoice) &&
                isFocused,
      ),
      applyStateUpdate: _applyStateUpdate,
    );
    _releaseWebTurnWakeLock(targetConvId);
    _maybeStopAndroidForegroundTurnService();
  }

  MessageStats? _reportedStats({String? convId}) => buildReportedMessageStats(
      _completedUsages[convId ?? state.conversationId]);
}

final chatProvider = StateNotifierProvider<ChatNotifier, ChatState>(
    (ref) => ChatNotifier(ref.watch(backendServiceProvider), ref));
