part of 'webgpu_worker_conversation_store.dart';

/// Trajectory rewind/edit slicing, export serialization, and full-text search
/// helpers for [WebGpuWorkerConversationStore].
extension WebGpuWorkerConversationStoreQueriesExt
    on WebGpuWorkerConversationStore {
  static String _extractPlainUserText(MessageNodeDto node) {
    final buf = StringBuffer();
    for (final part in node.content) {
      if (part case ContentPart_Text(:final field0)) buf.write(field0);
    }
    return buf.toString();
  }

  static ({int userIdx, String? assistantModel}) _findPrecedingUserAnchor(
      List<MessageNodeDto> traj, int anchorIdx) {
    var assistantModel =
        traj[anchorIdx].role == Role.assistant ? traj[anchorIdx].model : null;
    for (var i = anchorIdx; i >= 0; i--) {
      if (traj[i].role == Role.assistant && assistantModel == null) {
        assistantModel = traj[i].model;
      }
      if (traj[i].role == Role.user) {
        return (userIdx: i, assistantModel: assistantModel);
      }
    }
    return (userIdx: -1, assistantModel: assistantModel);
  }

  /// Pops the trailing or anchored turn for regeneration, preserving prompt text,
  /// model override, and attachments.
  RegeneratedOrEditedTurnContext popForRegenerateContext(String conv,
      [String msg = '']) {
    final traj = _trajectoryByConversation[conv] ?? <MessageNodeDto>[];
    var lastPrompt = 'Regenerate response';
    String? userMsgId;
    String? preservedModel;
    var preservedAttachments = const <AttachmentRef>[];
    if (traj.isNotEmpty) {
      var anchorIdx = traj.length - 1;
      if (msg.trim().isNotEmpty) {
        final found = traj.indexWhere((m) => m.id.field0 == msg.trim());
        if (found >= 0) anchorIdx = found;
      }
      final found = _findPrecedingUserAnchor(traj, anchorIdx);
      if (found.userIdx >= 0) {
        final userNode = traj[found.userIdx];
        final extracted = _extractPlainUserText(userNode);
        if (extracted.isNotEmpty) lastPrompt = extracted;
        userMsgId = userNode.id.field0;
        preservedModel = userNode.model ?? found.assistantModel;
        preservedAttachments = List<AttachmentRef>.of(userNode.attachments);
        traj.removeRange(found.userIdx, traj.length);
      } else {
        traj.removeRange(anchorIdx, traj.length);
      }
      _populateTrajectoryAndHistory(conv, List<MessageNodeDto>.of(traj));
    } else {
      final hist = _history[conv] ?? <Map<String, String>>[];
      if (hist.isNotEmpty) {
        if (hist.last[WebGpuWorkerConversationStore._keyRole] ==
            WebGpuWorkerConversationStore._roleAssistant) {
          hist.removeLast();
        }
        if (hist.isNotEmpty &&
            hist.last[WebGpuWorkerConversationStore._keyRole] ==
                WebGpuWorkerConversationStore._roleUser) {
          final popped = hist.removeLast();
          lastPrompt =
              popped[WebGpuWorkerConversationStore._keyContent] ?? lastPrompt;
          userMsgId = popped[WebGpuWorkerConversationStore._keyId];
        }
      }
    }
    syncSummaryCount(conv, traj.length);
    _persistBg(conv, includeSession: false);
    return RegeneratedOrEditedTurnContext(
        promptText: lastPrompt,
        userMsgId: userMsgId,
        modelOverride: preservedModel,
        attachments: preservedAttachments);
  }

  String popForRegenerate(String conv) =>
      popForRegenerateContext(conv).promptText;

  /// Truncates trajectory nodes starting from [msg] (or its preceding user anchor)
  /// so an edited or retried prompt replaces the tail cleanly.
  RegeneratedOrEditedTurnContext? truncateForEditContext(
      String conv, String msg) {
    final traj = _trajectoryByConversation[conv] ?? <MessageNodeDto>[];
    final trimmedMsg = msg.trim();
    if (trimmedMsg.isEmpty || traj.isEmpty) return null;
    final idx = traj.indexWhere((m) => m.id.field0 == trimmedMsg);
    if (idx == -1) return null;
    final found = _findPrecedingUserAnchor(traj, idx);
    final cutIdx = found.userIdx >= 0 ? found.userIdx : idx;
    final userNode = found.userIdx >= 0 ? traj[cutIdx] : null;
    var assistantModel = found.assistantModel;
    if (cutIdx + 1 < traj.length &&
        assistantModel == null &&
        traj[cutIdx + 1].role == Role.assistant) {
      assistantModel = traj[cutIdx + 1].model;
    }
    final context = RegeneratedOrEditedTurnContext(
        promptText: userNode != null ? _extractPlainUserText(userNode) : '',
        userMsgId: userNode?.id.field0,
        modelOverride: userNode?.model ?? assistantModel,
        attachments: userNode != null
            ? List<AttachmentRef>.of(userNode.attachments)
            : const <AttachmentRef>[]);
    traj.removeRange(cutIdx, traj.length);
    _populateTrajectoryAndHistory(conv, List<MessageNodeDto>.of(traj));
    syncSummaryCount(conv, traj.length);
    _persistBg(conv, includeSession: false);
    return context;
  }

  void truncateForEdit(String conv, String msg) =>
      truncateForEditContext(conv, msg);

  /// Exports conversation [conv] in [fmt] after ensuring OPFS trajectory hydration.
  Future<Uint8List> exportConversation(String conv, ExportFormat fmt) async {
    final summary = await get(conv);
    await _ensureConversationTrajectoryLoaded(conv);
    return TrajectoryNodeBuilder.exportConversationBytes(summary,
        _trajectoryByConversation[conv] ?? const <MessageNodeDto>[], fmt);
  }

  /// Searches cached conversations and trajectories matching [query].
  Future<List<ConversationSearchResult>> searchConversations(String query,
      {int limit = WebGpuWorkerConversationStore._defaultSearchLimit}) async {
    await ensureHydrated();
    await flushPendingWrites();
    return TrajectoryNodeBuilder.search(_conversations, query, limit,
        trajectories: _trajectoryByConversation);
  }
}
