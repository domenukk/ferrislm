// ignore_for_file: invalid_use_of_internal_member, unused_import, unnecessary_import

import 'dart:convert';

import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart';

import '../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../core/services/frb_chat_event_ffi_io.dart';
import '../frb_generated.dart';
import 'mirror/errors.dart';
import 'mirror/ids.dart';
import 'mirror/models.dart';

/// Retrieves a paged list of conversation summaries from the store.
///
/// # Errors
/// Returns [`ChatError`] if storage index reading encounters an error.
Future<List<ConversationSummary>> listConversations({required Page page}) =>
    RustLib.instance.api.crateApiConversationListConversations(page: page);

/// Creates a new conversation initialized with the given preset identifier string.
///
/// # Errors
/// Returns [`ChatError`] if preset is invalid or creation fails.
Future<String> createConversation({required String preset}) =>
    RustLib.instance.api.crateApiConversationCreateConversation(preset: preset);

/// Retrieves metadata summary for a specific conversation by ID.
///
/// # Errors
/// Returns [`ChatError`] if conversation is not found or fails to load.
Future<ConversationSummary> getConversation({required String id}) =>
    RustLib.instance.api.crateApiConversationGetConversation(id: id);

/// Deletes a conversation by ID, releasing associated stored data.
///
/// # Errors
/// Returns [`ChatError`] if conversation deletion fails.
Future<void> deleteConversation({required String id}) =>
    RustLib.instance.api.crateApiConversationDeleteConversation(id: id);

/// Switches active branch for a conversation.
///
/// # Errors
/// Returns [`ChatError`] if IDs are malformed or conversation does not exist.
Future<void> setBranch({required String conv, required String branch}) =>
    RustLib.instance.api.crateApiConversationSetBranch(
      conv: conv,
      branch: branch,
    );

/// Searches all conversations and message nodes using full-text index.
///
/// # Errors
/// Returns [`ChatError`] if search execution fails.
Future<List<ConversationSearchResult>> searchConversations({
  required String query,
  required BigInt limit,
}) =>
    RustLib.instance.api.crateApiConversationSearchConversations(
      query: query,
      limit: limit,
    );

/// Loads a paginated slice of the persisted active-branch trajectory for `conv`.
///
/// # Errors
/// Returns [`ChatError`] if the ID is malformed, the conversation is missing, or a
/// persisted node cannot be decoded.
Future<TrajectoryPage> loadMessagesPage({
  required String conv,
  BigInt? beforeIndex,
  required BigInt limit,
}) =>
    RustLib.instance.api.crateApiConversationLoadMessagesPage(
      conv: conv,
      beforeIndex: beforeIndex,
      limit: limit,
    );

/// Loads the full untruncated payload of message `msg` on the active branch of `conv`.
///
/// # Errors
/// Returns [`ChatError`] if the IDs are malformed or the conversation cannot be loaded.
Future<TrajectoryMessage?> loadMessageFullPayload({
  required String conv,
  required String msg,
}) =>
    RustLib.instance.api.crateApiConversationLoadMessageFullPayload(
      conv: conv,
      msg: msg,
    );

String _dispatchConversationRpc(Map<String, Object?> request) {
  final String payload = jsonEncode(request);
  return DynamicLibraryChatRuntimeService.instance
      .dispatchConversationRpc(payload);
}

/// Pins or unpins a conversation in the sidebar overview (`L95.A.3`, `L139.A.5`, `L168.A.2`).
Future<void> setConversationPinned({
  required String id,
  required bool pinned,
}) async {
  _dispatchConversationRpc(<String, Object?>{
    'op': 'set_pinned',
    'id': id,
    'pinned': pinned,
  });
}

/// Renames a conversation in the sidebar overview (`L95.A.3`, `L139.A.5`, `L168.A.2`).
Future<void> renameConversation({
  required String id,
  required String title,
}) async {
  _dispatchConversationRpc(<String, Object?>{
    'op': 'rename_conversation',
    'id': id,
    'title': title,
  });
}

/// Archives or unarchives a conversation in the sidebar overview (`L95.A.3`, `L139.A.5`, `L168.A.2`).
Future<void> setConversationArchived({
  required String id,
  required bool archived,
}) async {
  _dispatchConversationRpc(<String, Object?>{
    'op': 'set_conversation_archived',
    'id': id,
    'archived': archived,
  });
}

/// Marks a conversation as read at an optional [messageId] (`L95.C.1`, `L168.A.2`).
Future<void> markConversationReadAt({
  required String id,
  String? messageId,
}) async {
  _dispatchConversationRpc(<String, Object?>{
    'op': 'mark_conversation_read_at',
    'conv': id,
    if (messageId != null) 'message_id': messageId,
  });
}

/// Marks a conversation as unread (`L95.C.1`, `L168.A.2`).
Future<void> markConversationUnread({required String id}) async {
  _dispatchConversationRpc(<String, Object?>{
    'op': 'mark_conversation_unread',
    'conv': id,
  });
}

/// Retrieves extended trajectory details for [id] (`L168.A.2`).
Future<Map<String, dynamic>> getConversationDetails({
  required String id,
}) async {
  final String rawJson = _dispatchConversationRpc(<String, Object?>{
    'op': 'get_conversation_details',
    'conv': id,
  });
  return jsonDecode(rawJson) as Map<String, dynamic>;
}

/// Lists all conversations from the Rust OverviewIndex as full JSON maps (`L168.A.2`).
Future<List<Map<String, dynamic>>> listOverviewConversations({
  bool includeArchived = false,
}) async {
  final String rawJson = _dispatchConversationRpc(<String, Object?>{
    'op': 'list_overview_conversations',
    'include_archived': includeArchived,
  });
  final Object? decoded = jsonDecode(rawJson);
  if (decoded is List<dynamic>) {
    return decoded.whereType<Map<String, dynamic>>().toList(growable: false);
  }
  return const <Map<String, dynamic>>[];
}

/// Exports a portable `ConversationHandoffCapsule` JSON string for `id` (`L95.F.2`, `L139.A.5`, `L168.A.2`).
Future<String> exportConversationHandoff({required String id}) async {
  final String responseJson = _dispatchConversationRpc(<String, Object?>{
    'op': 'export_handoff',
    'id': id,
  });
  final Map<String, dynamic> decoded =
      jsonDecode(responseJson) as Map<String, dynamic>;
  return decoded['capsule_json'] as String? ?? responseJson;
}

/// Imports and CRDT-merges a `ConversationHandoffCapsule` JSON string, returning the merged conversation ID (`L95.F.2`, `L139.A.5`, `L168.A.2`).
Future<String> importConversationHandoff({required String capsuleJson}) async {
  final String responseJson = _dispatchConversationRpc(<String, Object?>{
    'op': 'import_handoff',
    'capsule_json': capsuleJson,
  });
  final Map<String, dynamic> decoded =
      jsonDecode(responseJson) as Map<String, dynamic>;
  return decoded['conversation_id'] as String? ?? '';
}

/// Forks a conversation from a specific message ID with optional title (`L158.B.1`, `L168.A.2`).
Future<String> forkConversation({
  required String id,
  String? fromMessageId,
  String? title,
}) async {
  try {
    if (RustLib.instance.initialized) {
      final ConversationSummary summary =
          await RustLib.instance.api.crateApiConversationForkConversation(
        convId: id,
        fromMessageId: fromMessageId,
        title: title,
      );
      return summary.id.field0;
    }
  } on Object {
    // Fall through to native C-FFI conversation dispatch.
  }
  final String responseJson = _dispatchConversationRpc(<String, Object?>{
    'op': 'fork_conversation',
    'id': id,
    if (fromMessageId != null) 'from_message_id': fromMessageId,
    if (title != null) 'title': title,
  });
  final Map<String, dynamic> decoded =
      jsonDecode(responseJson) as Map<String, dynamic>;
  final dynamic idVal = decoded['id'];
  if (idVal is Map) {
    return (idVal['field0'] as String?) ?? id;
  }
  return (idVal as String?) ?? id;
}
