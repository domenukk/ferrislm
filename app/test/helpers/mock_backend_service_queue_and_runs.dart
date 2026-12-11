part of 'mock_backend_service.dart';

/// Extension on [MockBackendService] housing Queue operations, Swarm run lifecycle,
/// and Hugging Face Hub search capabilities.
extension MockBackendServiceQueueAndRunsExt on MockBackendService {
  Future<int> _queueMessageImpl(String conv, QueuedMessageItem item) async {
    final TurnQueueController controller = _queues.putIfAbsent(
      conv,
      () => TurnQueueController(
        conversationId: ConversationId(field0: conv),
        items: <QueuedMessageItem>[],
        state: QueueState.active,
      ),
    );
    final List<QueuedMessageItem> updatedItems =
        List<QueuedMessageItem>.from(controller.items)..add(item);
    _queues[conv] = TurnQueueController(
      conversationId: controller.conversationId,
      items: updatedItems,
      state: controller.state,
    );
    return updatedItems.length;
  }

  Future<TurnQueueController> _getQueueImpl(String conv) async {
    return _queues.putIfAbsent(
      conv,
      () => TurnQueueController(
        conversationId: ConversationId(field0: conv),
        items: <QueuedMessageItem>[],
        state: QueueState.active,
      ),
    );
  }

  Future<QueuedMessageItem?> _removeQueuedMessageImpl(
    String conv,
    String queueId,
  ) async {
    final TurnQueueController? controller = _queues[conv];
    if (controller == null) return null;
    final int idx = controller.items.indexWhere((it) => it.queueId == queueId);
    if (idx < 0) return null;
    final QueuedMessageItem removed = controller.items[idx];
    final List<QueuedMessageItem> updated =
        List<QueuedMessageItem>.from(controller.items)..removeAt(idx);
    _queues[conv] = TurnQueueController(
      conversationId: controller.conversationId,
      items: updated,
      state: controller.state,
    );
    return removed;
  }

  Future<bool> _reorderQueueImpl(
    String conv,
    int fromIndex,
    int toIndex,
  ) async {
    final TurnQueueController? controller = _queues[conv];
    if (controller == null) return false;
    if (fromIndex < 0 || fromIndex >= controller.items.length) return false;
    final List<QueuedMessageItem> updated =
        List<QueuedMessageItem>.from(controller.items);
    final QueuedMessageItem item = updated.removeAt(fromIndex);
    final int target = toIndex > fromIndex ? toIndex - 1 : toIndex;
    final int clamped = target.clamp(0, updated.length);
    updated.insert(clamped, item);
    _queues[conv] = TurnQueueController(
      conversationId: controller.conversationId,
      items: updated,
      state: controller.state,
    );
    return true;
  }

  Future<bool> _editQueuedMessageImpl(
    String conv,
    String queueId,
    String newText,
    List<String> newAttachments,
  ) async {
    final TurnQueueController? controller = _queues[conv];
    if (controller == null) return false;
    final int idx = controller.items.indexWhere((it) => it.queueId == queueId);
    if (idx < 0) return false;
    final QueuedMessageItem old = controller.items[idx];
    final QueuedMessageItem edited = QueuedMessageItem(
      queueId: old.queueId,
      kind: old.kind,
      promptText: newText,
      attachmentIds: newAttachments,
      createdAtMs: old.createdAtMs,
    );
    final List<QueuedMessageItem> updated =
        List<QueuedMessageItem>.from(controller.items)..[idx] = edited;
    _queues[conv] = TurnQueueController(
      conversationId: controller.conversationId,
      items: updated,
      state: controller.state,
    );
    return true;
  }

  Future<void> _pauseQueueImpl(String conv, {bool onError = false}) async {
    final TurnQueueController controller = await getQueue(conv);
    _queues[conv] = TurnQueueController(
      conversationId: controller.conversationId,
      items: controller.items,
      state: onError ? QueueState.pausedOnError : QueueState.pausedForApproval,
    );
  }

  Future<void> _resumeQueueImpl(String conv) async {
    final TurnQueueController controller = await getQueue(conv);
    _queues[conv] = TurnQueueController(
      conversationId: controller.conversationId,
      items: controller.items,
      state: QueueState.active,
    );
  }

  Future<void> _clearQueueImpl(String conv) async {
    final TurnQueueController controller = await getQueue(conv);
    _queues[conv] = TurnQueueController(
      conversationId: controller.conversationId,
      items: <QueuedMessageItem>[],
      state: controller.state,
    );
  }

  Stream<TurnEvent> _interruptAndSendNowImpl(
    String conv,
    String queueId, {
    String? currentTurn,
  }) async* {
    if (currentTurn != null) {
      await stop(currentTurn);
    }
    final QueuedMessageItem? removed = await removeQueuedMessage(conv, queueId);
    if (removed == null) {
      yield const TurnFailed(TurnFailureMessages.queuedMessageMissing);
      return;
    }
    yield* send(
      conv,
      UserInput(
        text: removed.promptText,
        attachments: const <AttachmentRef>[],
        lineComments: const <LineCommentAnchor>[],
        inputProvenance: InputProvenance.typed,
      ),
    );
  }

  void _seedRunsImpl(List<RunSnapshot> runs) {
    _runs
      ..clear()
      ..addAll(runs);
  }

  Stream<TurnEvent> _startRunImpl(RunSpec spec, UserInput input) async* {
    yield* send(spec.conversation.field0, input);
  }

  Future<void> _stopRunImpl(String runId) async {}

  Future<List<RunSnapshot>> _getRunsImpl() async =>
      List<RunSnapshot>.from(_runs);

  Future<SwarmActivitySummary> _getSwarmActivitySummaryImpl() async =>
      MockBackendFixtures.computeSwarmActivitySummary(_runs);

  Future<RunSnapshot?> _getRunImpl(String runId) async {
    for (final RunSnapshot r in _runs) {
      if (r.id.field0 == runId) {
        return r;
      }
    }
    return null;
  }

  Future<List<RunSnapshot>> _getChildRunsImpl(String parentId) async {
    return _runs.where((r) => r.spec.parent?.field0 == parentId).toList();
  }

  Future<void> _setForegroundImpl(String? conversationId) async {}

  Future<List<McpRpcLogEntry>> _getMcpTrafficLogsImpl({
    String? serverId,
    int? limit,
  }) async =>
      const <McpRpcLogEntry>[];

  Future<List<ModelSizeBucketDescriptorDto>>
      _listModelSizeBucketsImpl() async =>
          ModelSizeBucketDescriptorDto.canonicalList;

  Future<List<HubModelSummaryDto>> _searchHubModelsImpl(
    HubSearchRequestDto request,
  ) async {
    recordedHubSearchRequests.add(request);
    return MockBackendService.filterCuratedHubCatalog(request);
  }

  Future<void> _respondToQuestionImpl(
    String convId,
    String answer, {
    String? questionId,
  }) =>
      executeSlashCommand(convId, '/answer ${answer.trim()}');
}
