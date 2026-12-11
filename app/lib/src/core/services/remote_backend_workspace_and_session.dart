part of 'remote_backend_service.dart';

/// Extension isolating workspace filesystem operations, session state, and trajectory page requests.
extension _RemoteBackendWorkspaceAndSessionExt on RemoteBackendService {
  Uri _messagesUri(String conv, {Map<String, String>? query}) =>
      RemoteBackendProtocol.buildMessagesUri(
        _normalizedBaseUrl,
        conv,
        query: query,
      );

  void _syncHistoryFromTrajectoryNodesImpl(
    String convId,
    List<MessageNodeDto> nodes, {
    String title = 'New Chat',
  }) {
    ensureConversationExists(convId, title: title);
    final List<RemoteHistoryMessage> built = <RemoteHistoryMessage>[];
    for (final MessageNodeDto node in nodes) {
      if (node.role == Role.user) {
        final StringBuffer userText = StringBuffer();
        for (final ContentPart part in node.content) {
          if (part case ContentPart_Text(:final String field0)) {
            userText.write(field0);
          }
        }
        built.add(
          RemoteHistoryMessage(
            id: node.id.field0,
            role: RemoteHistoryRole.user,
            content: userText.toString(),
            attachments: List<AttachmentRef>.of(node.attachments),
            modelOverride: node.model,
          ),
        );
        continue;
      }
      if (node.role == Role.assistant) {
        final StringBuffer assistantText = StringBuffer();
        final List<RemoteRecordedToolCall> recordedCalls =
            <RemoteRecordedToolCall>[];
        final Map<String, String> toolNameById = <String, String>{};
        final List<({String id, String output})> recordedResults =
            <({String id, String output})>[];
        for (final ContentPart part in node.content) {
          switch (part) {
            case ContentPart_Text(:final String field0):
              assistantText.write(field0);
            case ContentPart_ToolCall(
                :final ToolCallId id,
                :final String name,
                :final String arguments,
              ):
              toolNameById[id.field0] = name;
              recordedCalls.add(
                RemoteRecordedToolCall(
                  id: id.field0,
                  name: name,
                  argumentsJson: arguments,
                ),
              );
            case ContentPart_ToolResult(
                :final ToolCallId id,
                :final String output,
              ):
              recordedResults.add((id: id.field0, output: output));
            case ContentPart_Reasoning():
              break;
          }
        }
        built.add(
          RemoteHistoryMessage(
            id: node.id.field0,
            role: RemoteHistoryRole.assistant,
            content: assistantText.toString(),
            toolCalls: recordedCalls,
            modelOverride: node.model,
          ),
        );
        for (int i = 0; i < recordedResults.length; i++) {
          final ({String id, String output}) tr = recordedResults[i];
          built.add(
            RemoteHistoryMessage(
              id: '${tr.id}_result_$i',
              role: RemoteHistoryRole.tool,
              content: tr.output,
              toolCallId: tr.id,
              toolName: toolNameById[tr.id],
              modelOverride: node.model,
            ),
          );
        }
        continue;
      }
      if (node.role == Role.tool) {
        built.add(
          RemoteHistoryMessage(
            id: node.id.field0,
            role: RemoteHistoryRole.tool,
            content: TrajectoryNodeBuilder.extractNodeText(node),
            modelOverride: node.model,
          ),
        );
      }
    }
    _history[convId] = built;
    _syncConversationMessageCount(convId, built);
  }

  List<MessageNodeDto> _buildLocalTrajectoryNodes(String conv) {
    final List<RemoteHistoryMessage> entries =
        _history[conv] ?? const <RemoteHistoryMessage>[];
    final List<MessageNodeDto> nodes = <MessageNodeDto>[];
    for (int i = 0; i < entries.length; i++) {
      final RemoteHistoryMessage entry = entries[i];
      if (entry.role == RemoteHistoryRole.tool) {
        continue;
      }
      nodes.add(
        TrajectoryNodeBuilder.buildNode(
          id: entry.id ?? 'msg_${conv}_$i',
          role:
              entry.role == RemoteHistoryRole.user ? Role.user : Role.assistant,
          text: entry.content,
          model: entry.modelOverride,
          attachments: entry.attachments,
        ),
      );
    }
    return nodes;
  }

  Future<TrajectoryPage> _loadMessagesPageImpl(
    String conv, {
    int? beforeIndex,
    required int limit,
  }) async {
    final uri = _messagesUri(
      conv,
      query: <String, String>{
        if (beforeIndex != null)
          RemoteBackendProtocol.queryBeforeIndex: '$beforeIndex',
        RemoteBackendProtocol.queryLimit: '$limit',
      },
    );
    final res = await _transport.get(uri, headers: _buildHeaders());
    if (!res.isSuccess) {
      if ((res.statusCode == RemoteBackendProtocol.statusNotImplemented ||
              res.statusCode == RemoteBackendProtocol.statusNotFound) &&
          _history.containsKey(conv)) {
        return TrajectoryNodeBuilder.paginate(
          _buildLocalTrajectoryNodes(conv),
          beforeIndex: beforeIndex,
          limit: limit,
        );
      }
      throw RemoteBackendHttpException(
        uri: uri,
        statusCode: res.statusCode,
        body: res.body,
      );
    }
    return RemoteBackendProtocol.decodeTyped(
      uri,
      res.body,
      TrajectoryJsonCodec.decodePage,
    );
  }

  Future<TrajectoryMessage?> _loadMessageFullPayloadImpl(
    String conv,
    String messageId,
  ) async {
    final uri = RemoteBackendProtocol.buildMessagePayloadUri(
      _normalizedBaseUrl,
      conv,
      messageId,
    );
    final res = await _transport.get(uri, headers: _buildHeaders());
    if (res.statusCode == RemoteBackendProtocol.statusNotFound ||
        res.statusCode == RemoteBackendProtocol.statusNotImplemented) {
      if (_history.containsKey(conv)) {
        for (final MessageNodeDto node in _buildLocalTrajectoryNodes(conv)) {
          if (node.id.field0 == messageId) return node;
        }
      }
      if (res.statusCode == RemoteBackendProtocol.statusNotFound) return null;
    }
    if (!res.isSuccess) {
      throw RemoteBackendHttpException(
        uri: uri,
        statusCode: res.statusCode,
        body: res.body,
      );
    }
    return RemoteBackendProtocol.decodeTyped(
      uri,
      res.body,
      TrajectoryJsonCodec.decodeMessage,
    );
  }

  Future<SessionState?> _getSessionStateImpl() async {
    final uri = Uri.parse(
      '$_normalizedBaseUrl${RemoteBackendProtocol.sessionRoute}',
    );
    final res = await _transport.get(uri, headers: _buildHeaders());
    if (res.statusCode == RemoteBackendProtocol.statusNoContent) return null;
    if (!res.isSuccess) {
      throw RemoteBackendHttpException(
        uri: uri,
        statusCode: res.statusCode,
        body: res.body,
      );
    }
    return RemoteBackendProtocol.decodeTyped(
      uri,
      res.body,
      TrajectoryJsonCodec.decodeSessionState,
    );
  }

  Future<void> _putSessionStateImpl(SessionState state) async {
    final uri = Uri.parse(
      '$_normalizedBaseUrl${RemoteBackendProtocol.sessionRoute}',
    );
    final res = await _transport.put(
      uri,
      headers: _buildHeaders(),
      body: jsonEncode(TrajectoryJsonCodec.encodeSessionState(state)),
    );
    if (!res.isSuccess) {
      throw RemoteBackendHttpException(
        uri: uri,
        statusCode: res.statusCode,
        body: res.body,
      );
    }
  }

  Future<List<String>> _workspaceRootsImpl() async {
    final uri = Uri.parse(
      '$_normalizedBaseUrl${RemoteBackendProtocol.workspaceRootsRoute}',
    );
    final res = await _transport.get(uri, headers: _buildHeaders());
    if (!res.isSuccess) {
      throw RemoteBackendHttpException(
        uri: uri,
        statusCode: res.statusCode,
        body: res.body,
      );
    }
    final decoded = jsonDecode(res.body) as Map<String, Object?>;
    final roots = decoded['roots'] as List<Object?>? ?? const <Object?>[];
    return roots.map((e) => '$e').toList();
  }

  Future<List<Map<String, Object?>>> _workspaceListDirImpl(String path) async {
    final uri = Uri.parse(
      '$_normalizedBaseUrl${RemoteBackendProtocol.workspaceListDirRoute}',
    );
    final res = await _transport.post(
      uri,
      headers: _buildHeaders(),
      body: jsonEncode(<String, Object?>{'path': path}),
    );
    if (!res.isSuccess) {
      throw RemoteBackendHttpException(
        uri: uri,
        statusCode: res.statusCode,
        body: res.body,
      );
    }
    final decoded = jsonDecode(res.body) as Map<String, Object?>;
    final entries = decoded['entries'] as List<Object?>? ?? const <Object?>[];
    return entries.whereType<Map<String, Object?>>().toList();
  }

  Future<String> _workspaceReadFileImpl(String path) async {
    final uri = Uri.parse(
      '$_normalizedBaseUrl${RemoteBackendProtocol.workspaceReadFileRoute}',
    );
    final res = await _transport.post(
      uri,
      headers: _buildHeaders(),
      body: jsonEncode(<String, Object?>{'path': path}),
    );
    if (!res.isSuccess) {
      throw RemoteBackendHttpException(
        uri: uri,
        statusCode: res.statusCode,
        body: res.body,
      );
    }
    final decoded = jsonDecode(res.body) as Map<String, Object?>;
    return '${decoded['content'] ?? ''}';
  }

  Future<int> _workspaceWriteFileImpl(String path, String content) async {
    final uri = Uri.parse(
      '$_normalizedBaseUrl${RemoteBackendProtocol.workspaceWriteFileRoute}',
    );
    final res = await _transport.post(
      uri,
      headers: _buildHeaders(),
      body: jsonEncode(<String, Object?>{'path': path, 'content': content}),
    );
    if (!res.isSuccess) {
      throw RemoteBackendHttpException(
        uri: uri,
        statusCode: res.statusCode,
        body: res.body,
      );
    }
    final decoded = jsonDecode(res.body) as Map<String, Object?>;
    return (decoded['bytes_written'] as num?)?.toInt() ?? 0;
  }

  Future<Map<String, Object?>> _runScriptImpl(String code) async {
    final uri = Uri.parse(
      '$_normalizedBaseUrl${RemoteBackendProtocol.scriptsRunRoute}',
    );
    final res = await _transport.post(
      uri,
      headers: _buildHeaders(),
      body: jsonEncode(<String, Object?>{'code': code}),
    );
    if (!res.isSuccess) {
      throw RemoteBackendHttpException(
        uri: uri,
        statusCode: res.statusCode,
        body: res.body,
      );
    }
    return jsonDecode(res.body) as Map<String, Object?>;
  }
}
