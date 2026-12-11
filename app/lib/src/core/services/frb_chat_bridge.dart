import 'dart:async';
import 'dart:convert';

import '../../rust/api/chat.dart' as frb_chat_ffi;
import '../../rust/api/mirror/models.dart' hide McpRpcDirection, McpRpcLogEntry;
import '../../rust/api/scripts.dart' as frb_scripts;
import '../../rust/frb_generated.dart';
import 'frb_backend_service.dart';
import 'frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'frb_chat_event_ffi_io.dart';

export 'slash_command_evaluator.dart' show SlashCommandOutcome;

/// Native FFI bridge for chat interaction, turn queues, swarms, and slash commands.
class FrbChatBridge {
  const FrbChatBridge();

  Stream<String> send({required String conv, required UserInput input}) =>
      frb_chat_ffi.send(conv: conv, input: input);

  Stream<String> regenerate({required String conv, required String msg}) =>
      frb_chat_ffi.regenerate(conv: conv, msg: msg);

  Stream<String> editAndBranch({
    required String conv,
    required String msg,
    required String text,
  }) =>
      frb_chat_ffi.editAndBranch(conv: conv, msg: msg, text: text);

  Future<void> stop({required String turn}) => frb_chat_ffi.stop(turn: turn);

  Future<void> respondToApproval({
    required String id,
    required ApprovalDecision decision,
  }) =>
      frb_chat_ffi.respondToApproval(id: id, decision: decision);

  Future<BigInt> queueMessage({
    required String conv,
    required QueuedMessageItem item,
  }) =>
      frb_chat_ffi.queueMessage(conv: conv, item: item);

  Future<TurnQueueController> getQueue({required String conv}) =>
      frb_chat_ffi.getQueue(conv: conv);

  Future<QueuedMessageItem?> removeQueuedMessage({
    required String conv,
    required String queueId,
  }) =>
      frb_chat_ffi.removeQueuedMessage(conv: conv, queueId: queueId);

  Future<bool> reorderQueue({
    required String conv,
    required BigInt fromIndex,
    required BigInt toIndex,
  }) =>
      frb_chat_ffi.reorderQueue(
        conv: conv,
        fromIndex: fromIndex,
        toIndex: toIndex,
      );

  Future<bool> editQueuedMessage({
    required String conv,
    required String queueId,
    required String newText,
    required List<String> newAttachments,
  }) =>
      frb_chat_ffi.editQueuedMessage(
        conv: conv,
        queueId: queueId,
        newText: newText,
        newAttachments: newAttachments,
      );

  Future<void> pauseQueue({required String conv, required bool onError}) =>
      frb_chat_ffi.pauseQueue(conv: conv, onError: onError);

  Future<void> resumeQueue({required String conv}) =>
      frb_chat_ffi.resumeQueue(conv: conv);

  Future<void> clearQueue({required String conv}) =>
      frb_chat_ffi.clearQueue(conv: conv);

  Stream<String> interruptAndSendNow({
    required String conv,
    required String queueId,
    String? currentTurn,
  }) =>
      frb_chat_ffi.interruptAndSendNow(
        conv: conv,
        queueId: queueId,
        currentTurn: currentTurn,
      );

  Stream<String> startRun({
    required RunSpec spec,
    required UserInput input,
  }) =>
      frb_chat_ffi.startRun(spec: spec, input: input);

  Future<void> stopRun({required String run}) => frb_chat_ffi.stopRun(run: run);

  Future<List<RunSnapshot>> getRuns() => frb_chat_ffi.getRuns();

  Future<SwarmActivitySummary> getSwarmActivitySummary() =>
      frb_chat_ffi.getSwarmActivitySummary();

  Future<RunSnapshot?> getRun({required String run}) =>
      frb_chat_ffi.getRun(run: run);

  Future<List<RunSnapshot>> getChildRuns({required String parent}) =>
      frb_chat_ffi.getChildRuns(parent: parent);

  Future<void> setForeground({String? conv}) =>
      frb_chat_ffi.setForeground(conv: conv);

  /// Executes `commandLine` via Rust FFI `execute_slash_command_json` (`crates/flm-ffi/src/api/chat.rs:682`)
  /// and deserializes the returned tagged-union JSON into [`SlashCommandOutcome`] (`L139.A.1`, `L168.A.2`).
  Future<SlashCommandOutcome> executeSlashCommand({
    required String convId,
    required String commandLine,
    FrbBackendFfiBindings? bindings,
  }) async {
    final String trimmed = commandLine.trim();
    if (trimmed.isEmpty) {
      return const SlashCommandOutcome.message(text: 'Empty slash command.');
    }
    final FrbBackendFfiBindings resolved = bindings ??
        FrbBackendFfiBindings.active ??
        createDefaultFrbBackendFfiBindings();
    if (!(resolved.isInitialized?.call() ?? true)) {
      throw StateError(
        'RustLib FFI is not initialized; cannot execute slash command "$trimmed".',
      );
    }
    final String rawJson = await resolved.executeSlashCommandJson(
      convId: convId,
      command: trimmed,
    );
    final Object? decoded = jsonDecode(rawJson);
    if (decoded is! Map<String, dynamic>) {
      throw FormatException(
        'Expected JSON object from execute_slash_command_json, got: $rawJson',
      );
    }
    return SlashCommandOutcome.fromJson(decoded);
  }
}

/// Default implementation of [executeSlashCommandJson] dispatching through `frb_chat_ffi.executeSlashCommandJson` (`L168.A.2`).
Future<String> defaultExecuteSlashCommandJson({
  required String convId,
  required String command,
}) async {
  if (!RustLib.instance.initialized) {
    throw StateError('RustLib is not initialized.');
  }
  String? rpcOut;
  try {
    rpcOut = await frb_chat_ffi.executeSlashCommandJson(
      convId: convId,
      cmd: command,
    );
  } on Object {
    rpcOut = null;
  }
  if (rpcOut == null || rpcOut.trim().isEmpty) {
    final String payload = jsonEncode(<String, Object?>{
      'conv_id': convId,
      'command': command,
    });
    rpcOut =
        DynamicLibraryChatRuntimeService.instance.dispatchSlashRpc(payload);
  }
  if (rpcOut.trim().isEmpty) {
    throw StateError(
      'Empty response from execute_slash_command_json for command "$command".',
    );
  }
  return rpcOut;
}

/// Default implementation of [cancelScriptRun] dispatching to native script API.
Future<bool> defaultCancelScriptRun() {
  if (!RustLib.instance.initialized) {
    throw StateError('RustLib is not initialized for cancelScriptRun');
  }
  return frb_scripts.cancelScriptRun();
}
