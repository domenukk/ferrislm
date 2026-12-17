part of 'chat_provider.dart';

const String _kSlashScheduleCommand = '/schedule';
const String _kSlashSchedulePrefix = '/schedule ';

/// Slash command execution, interactive approval/question responses, queued turn draining,
/// and session lifecycle extension for [ChatNotifier].
extension ChatProviderSlashAndSessionExtension on ChatNotifier {
  /// Restores the last active conversation session according to [policy].
  Future<void> restoreLastSession(
    AutoresumePolicy policy, {
    DateTime Function()? clock,
  }) =>
      ChatSessionRestoreCoordinator.restoreLastSession(
        backend: _backend,
        ref: _ref,
        policy: policy,
        readState: () => _currentState,
        loadConversation: loadConversation,
        updateConversationState: _updateConversationState,
        onError: (err) =>
            _currentState = _currentState.copyWith(errorMessage: err),
        clock: clock,
      );

  /// Executes a slash command (e.g. `/status`, `/stats`, `/model`, `/clear`, `/reload-skills`)
  /// in the active or newly created conversation.
  Future<SlashCommandOutcome> executeSlashCommand(
    String cmd, {
    String? targetConvId,
  }) async {
    var convId = targetConvId ?? _currentState.conversationId;
    if (convId == null) {
      convId = await _backend.createConversation(
        _resolveNewConversationPreset(),
      );
      _currentState =
          _currentState.copyWith(conversationId: convId, isStreaming: false);
      _conversationStates.remove(convId);
      _conversationStates[convId] = _currentState;
      _pruneIdleConversations();
    }
    if (kIsWeb && !ComposerTokenCounter.isBridgeReady) {
      await RustMarkdownBridge.ensureWebBridgeLoaded();
    }
    final normalized = cmd.trim().toLowerCase();
    SlashCommandOutcome outcome =
        await _backend.executeSlashCommand(convId, cmd);
    if ((normalized == '/status' || normalized == '/stats') &&
        outcome is SlashOutcomeMessage &&
        (outcome.text.startsWith('Executed ') ||
            outcome.text.startsWith('### Session Status'))) {
      final composer = _ref?.read(composerProvider);
      final activeModel = composer?.selectedModelOverride ??
          _ref?.read(modelManagerProvider).activeModelOrNull?.id ??
          'auto';
      final nerdStats = _ref?.read(nerdStatsNotifierProvider);
      final tokSec = (nerdStats?.tokensPerSecond ?? 0.0) > 0
          ? '${nerdStats!.tokensPerSecond.toStringAsFixed(1)} tok/s'
          : 'Idle';
      final sessionMode =
          (composer?.planModeEnabled ?? false) ? 'Plan' : 'Build';
      final int estimatedMsgTokens = _currentState.messages.fold<int>(
        0,
        (int sum, ChatMessage msg) =>
            sum +
            ((msg.stats?.totalTokens ?? 0) > 0
                ? msg.stats!.totalTokens
                : ComposerTokenCounter.countTokens(msg.content)
                    .clamp(1, 1000000)),
      );
      final int effectiveTrajectoryTokens = _currentState.totalTokens > 0
          ? _currentState.totalTokens
          : estimatedMsgTokens + 2;
      outcome = SlashCommandOutcome.message(
        text: '### Session Status\n'
            '- **Model:** `$activeModel`\n'
            '- **Mode:** $sessionMode · **Throughput:** $tokSec\n'
            '- **Conversation:** ${_currentState.messages.length + 1} messages · $effectiveTrajectoryTokens tokens',
      );
    }
    await applySlashCommandOutcome(outcome, convId: convId);
    if (normalized.startsWith('/reload-skills') ||
        normalized.startsWith('/mcp reload') ||
        normalized.startsWith('/skills reload')) {
      await refreshRuntimeCatalog();
    }
    if (normalized == _kSlashScheduleCommand ||
        normalized.startsWith(_kSlashSchedulePrefix)) {
      ChatTurnHelpers.syncScheduledTasksAndWakeups(_ref);
    }
    return outcome;
  }

  /// Applies the side-effects of an executed slash command (modal dialog, side chat,
  /// inline message, or session fork).
  Future<void> applySlashCommandOutcome(
    SlashCommandOutcome outcome, {
    String? convId,
  }) async {
    _lastSlashOutcome = outcome;
    await ChatProviderHelpers.applySlashOutcome(
      outcome: outcome,
      targetConvId: convId ?? _currentState.conversationId,
      ref: _ref,
      readState: () => _currentState,
      setStateAndCache: (forked) {
        if (forked.conversationId != null) {
          _conversationStates[forked.conversationId!] = forked;
        }
        _currentState = forked;
      },
      applyStateUpdate: _applyStateUpdate,
      onSideOpened: (o) => _activeSideChat = o,
      onBtwAnswered: (o) => _activeBtwAnswer = o,
      loadConversation: (c) => loadConversation(c, pageSize: _activePageSize),
    );
  }

  Future<void> respondToApproval(
    ApprovalDecision decision, {
    String? approvalId,
    String? targetConvId,
  }) =>
      ChatProviderHelpers.respondToApproval(
        backend: _backend,
        readState: () => _currentState,
        readConversationState: (cid) =>
            (cid != null ? _conversationStates[cid] : null) ?? _currentState,
        applyStateUpdate: _applyStateUpdate,
        decision: decision,
        approvalId: approvalId,
        targetConvId: targetConvId,
        ref: _ref,
      );

  Future<void> approveAllSimilar(
    String toolName, {
    ApprovalDecision decision = ApprovalDecision.allowConversation,
    String? targetConvId,
  }) =>
      ChatProviderHelpers.approveAllSimilar(
        backend: _backend,
        readState: () => _currentState,
        readConversationState: (cid) =>
            (cid != null ? _conversationStates[cid] : null) ?? _currentState,
        applyStateUpdate: _applyStateUpdate,
        toolName: toolName,
        decision: decision,
        targetConvId: targetConvId,
        ref: _ref,
      );

  Future<void> respondToQuestionStructured(
    UserQuestionAnswerPayload answer, {
    String? targetConvId,
  }) =>
      ChatProviderHelpers.respondToQuestionStructured(
        backend: _backend,
        readState: () => _currentState,
        readConversationState: (cid) =>
            (cid != null ? _conversationStates[cid] : null) ?? _currentState,
        applyStateUpdate: _applyStateUpdate,
        answer: answer,
        targetConvId: targetConvId,
      );

  Future<void> respondToQuestion(
    String answer, {
    String? questionId,
    UserQuestionAnswerPayload? structuredAnswer,
    String? targetConvId,
  }) =>
      ChatProviderHelpers.respondToQuestion(
        backend: _backend,
        readState: () => _currentState,
        readConversationState: (cid) =>
            (cid != null ? _conversationStates[cid] : null) ?? _currentState,
        applyStateUpdate: _applyStateUpdate,
        answer: answer,
        questionId: questionId,
        structuredAnswer: structuredAnswer,
        targetConvId: targetConvId,
      );

  /// Stops the active streaming turn for [targetConvId] (or the focused conversation).
  Future<void> stopTurn({String? targetConvId}) async {
    final convId = targetConvId ?? _currentState.conversationId;
    _deltaCoalescer.flushForConversation(convId);
    final targetState =
        (convId != null ? _conversationStates[convId] : null) ?? _currentState;
    final turnId = targetState.activeTurnId;
    if (convId != null) {
      unawaited(_turnSubscriptions.remove(convId)?.cancel());
    }
    if ((convId == null || convId == _currentState.conversationId) &&
        (_ref?.read(ttsProvider).isSpeaking ?? false)) {
      unawaited(_ref?.read(ttsProvider.notifier).stop());
    }
    _finalizeActiveAssistant(
      canContinue: true,
      executionStatus: TurnExecutionStatus.stoppedByUser,
      convId: convId,
    );
    if (convId != null) {
      _ref?.read(conversationListProvider.notifier).updateConversationLiveState(
            convId,
            const ConversationIdleState(),
            isFocused: convId == _currentState.conversationId,
          );
    }
    _applyStateUpdate(
      convId,
      (s) => s.copyWith(isTurnPaused: false, clearError: true),
    );
    final bool anyRemainingActive = _conversationStates.values.any(
      (ChatState s) => s.isStreaming,
    );
    _maybeStopAndroidForegroundTurnService(force: !anyRemainingActive);
    final String? syntheticId =
        convId != null ? _pendingSyntheticTurnIds.remove(convId) : null;
    final bool hasBackendTurnId =
        turnId != null && turnId.isNotEmpty && turnId != syntheticId;
    final stopTargetId = hasBackendTurnId
        ? turnId
        : (convId != null && convId.isNotEmpty ? convId : turnId);
    if (stopTargetId == null || stopTargetId.isEmpty) return;
    try {
      await _backend.stop(stopTargetId);
    } catch (e, st) {
      debugPrint('[ChatNotifier] stopTurn($stopTargetId) failed: $e\n$st');
      if (!isTurnCancellationError(e)) {
        _applyStateUpdate(
          convId,
          (s) => s.copyWith(errorMessage: e.toString()),
        );
      }
    }
  }

  /// Returns whether [targetConvId] (or the focused conversation) currently has an active streaming turn.
  bool isConversationActivelyStreaming([String? targetConvId]) {
    final String? convId = targetConvId ?? _currentState.conversationId;
    final ChatState convState =
        (convId != null ? _conversationStates[convId] : null) ??
            (_currentState.conversationId == convId
                ? _currentState
                : const ChatState());
    return convState.isStreaming ||
        convState.messages.any((ChatMessage m) => m.isStreaming);
  }

  /// Drains the next active queued prompt if the conversation is idle and an inference model is ready.
  Future<void> drainQueuedTurnsIfModelReady({String? targetConvId}) {
    final String? convId = targetConvId ?? _currentState.conversationId;
    final ChatState convState =
        (convId != null ? _conversationStates[convId] : null) ?? _currentState;
    return ChatTurnDispatchCoordinator.drainNextQueuedTurnIfReady(
      ref: _ref,
      targetConvId: targetConvId,
      activeConversationId: _currentState.conversationId,
      convState: convState,
      localQueuedTurnsByConv: _localQueuedTurnsByConv,
      isMounted: () => mounted,
      sendMessageToConversation: sendMessageToConversation,
      sendMessage: sendMessage,
    );
  }

  void renameActiveConversation(String convId, String newTitle) {
    final trimmed = newTitle.trim();
    if (trimmed.isEmpty) return;
    _updateConversationState(
      convId,
      (s) => s.copyWith(conversationTitle: trimmed),
    );
    unawaited(_backend.renameConversation(convId, trimmed));
    _ref
        ?.read(conversationListProvider.notifier)
        .renameConversation(convId, trimmed);
  }

  void resetActiveConversation([String? deletedConvId]) {
    _deltaCoalescer.discardForConversation(deletedConvId);
    if (deletedConvId != null) {
      _conversationStates.remove(deletedConvId);
    } else {
      _conversationStates.clear();
    }
    if (deletedConvId == null ||
        _currentState.conversationId == deletedConvId) {
      if (_ref?.read(ttsProvider).hasActiveSession ?? false) {
        unawaited(_ref?.read(ttsProvider.notifier).stop());
      }
      _currentState = const ChatState();
      _ref?.read(composerProvider.notifier).setActiveConversationId(null);
      _ref?.read(composerProvider.notifier).clear();
      unawaited(_persistActiveConversation(null));
    }
  }

  void clearError({String? convId}) => _applyStateUpdate(
        convId ?? _currentState.conversationId,
        (s) => s.copyWith(clearError: true),
      );

  bool _shouldRunAndroidForegroundTurnService() {
    if (!_isAndroidPlatform) return false;
    final Ref? ref = _ref;
    if (ref != null &&
        !ref.read(settingsProvider).backgroundServicePermissionGranted) {
      return false;
    }
    return true;
  }

  bool _hasPendingQueuedTurns([String? convId]) {
    if (convId != null) {
      final localQueue = _localQueuedTurnsByConv[convId];
      if (!_pausedLocalQueueConvs.contains(convId) &&
          localQueue != null &&
          localQueue.isNotEmpty) {
        return true;
      }
    } else if (_localQueuedTurnsByConv.entries.any(
      (entry) =>
          !_pausedLocalQueueConvs.contains(entry.key) && entry.value.isNotEmpty,
    )) {
      return true;
    }
    final Ref? ref = _ref;
    if (ref == null) return false;
    final TurnQueueNotifier queueNotifier =
        ref.read(turnQueueProvider.notifier);
    if (convId != null) {
      final TurnQueueState q = queueNotifier.queueStateFor(convId);
      if (!q.isPaused && q.isNotEmpty) {
        return true;
      }
    }
    final TurnQueueState activeQueue = ref.read(turnQueueProvider);
    if (!activeQueue.isPaused && activeQueue.isNotEmpty) {
      return true;
    }
    for (final String cid in _conversationStates.keys) {
      final TurnQueueState q = queueNotifier.queueStateFor(cid);
      if (!q.isPaused && q.isNotEmpty) {
        return true;
      }
    }
    return false;
  }

  void _acquireWebTurnWakeLock(String convId) {
    final int epoch = (_webWakeLockEpochs[convId] ?? 0) + 1;
    _webWakeLockEpochs[convId] = epoch;
    final ScreenWakeLockLease? prior = _webWakeLockLeases.remove(convId);
    if (prior != null) unawaited(prior.release());
    unawaited(_webWakeLock.acquire().then((ScreenWakeLockLease lease) {
      if (!mounted || _webWakeLockEpochs[convId] != epoch) {
        unawaited(lease.release());
      } else {
        _webWakeLockLeases[convId] = lease;
      }
    }));
  }

  void _releaseWebTurnWakeLock(String? convId) {
    if (convId == null) return;
    _webWakeLockEpochs[convId] = (_webWakeLockEpochs[convId] ?? 0) + 1;
    final ScreenWakeLockLease? lease = _webWakeLockLeases.remove(convId);
    if (lease != null) unawaited(lease.release());
  }

  void _releaseAllWebTurnWakeLocks() {
    for (final String id in <String>{
      ..._webWakeLockEpochs.keys,
      ..._webWakeLockLeases.keys,
    }) {
      _releaseWebTurnWakeLock(id);
    }
  }

  void _maybeStartAndroidForegroundTurnService(String turnId) {
    if (!_shouldRunAndroidForegroundTurnService()) return;
    final AndroidForegroundServiceManager? mgr = _androidForegroundService;
    if (mgr != null) {
      _androidTurnServiceRunning = true;
      unawaited(mgr.startTurnService(turnId));
    }
  }

  void _maybeStopAndroidForegroundTurnService({bool force = false}) {
    if (!_isAndroidPlatform || !_androidTurnServiceRunning) return;
    if (!force) {
      final bool anyStillStreaming = _conversationStates.values.any(
        (ChatState s) => s.isStreaming,
      );
      if (anyStillStreaming ||
          _currentState.isStreaming ||
          _hasPendingQueuedTurns()) {
        return;
      }
    }
    _androidTurnServiceRunning = false;
    final AndroidForegroundServiceManager? mgr = _androidForegroundService;
    if (mgr != null) {
      unawaited(mgr.stopTurnService());
    }
  }

  /// Synchronizes any backgrounded turn snapshot and pending tool approval on `AppLifecycleState.resumed`.
  Future<void> syncResumedConversationOnForeground() async {
    final String? convId = _currentState.conversationId;
    if (convId == null || convId.isEmpty) return;
    final ChatState current = _conversationStates[convId] ?? _currentState;
    final ChatState synced =
        await ChatTurnDispatchCoordinator.synchronizeResumedTurnSnapshot(
      convId: convId,
      loadedState: current,
      hasActiveSubscription: _turnSubscriptions.containsKey(convId),
    );
    _setConversationState(convId, synced);

    final String? activeTurnId = synced.activeTurnId;
    if (activeTurnId != null && activeTurnId.isNotEmpty) {
      try {
        final PausedToolCallView? pausedTool =
            await TurnControlAndHandoffFfiBridge.instance
                .inspectPausedTool(activeTurnId);
        if (pausedTool != null &&
            pausedTool.callId.isNotEmpty &&
            pausedTool.toolName.isNotEmpty &&
            mounted) {
          final String lastAssistantId = synced.messages.isNotEmpty
              ? synced.messages.last.id
              : 'msg_resumed';
          ChatTurnHelpers.handleIncomingEvent(
            msgId: lastAssistantId,
            event: ToolApprovalRequested(
              approvalId: pausedTool.callId,
              toolName: pausedTool.toolName,
              formattedArguments: pausedTool.arguments.toString(),
            ),
            convId: convId,
            activeConversationId: _currentState.conversationId,
            ref: _ref,
            completedUsages: _completedUsages,
            applyStateUpdate: _applyStateUpdate,
            onAppendStreamingDelta: appendStreamingDelta,
            onAppendReasoningDelta: appendReasoningDelta,
            onAppendToolCall: appendToolCall,
            onStreamDone: _handleStreamDone,
            onStreamError: _handleStreamError,
          );
        }
      } on Object catch (err, st) {
        debugPrint(
          '[ChatNotifier] inspectPausedTool($activeTurnId) on resume skipped: $err\n$st',
        );
      }
    }
  }
}
