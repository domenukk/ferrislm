import 'dart:convert';

import '../../rust/api/chat.dart' as rust_chat;
import '../../rust/api/chat_turn_control.dart' as rust_turn_control;
import '../../rust/api/conversation.dart' as rust_conv;
import '../../rust/api/diagnostics.dart' as rust_diagnostics;
import '../../rust/api/dto.dart';
import '../../rust/api/keybindings.dart' as rust_keys;
import '../../rust/api/model.dart' as rust_model;
import '../../rust/api/scripts.dart' as rust_scripts;
import '../../rust/api/workspace_inspect.dart' as rust_workspace_inspect;
import '../../rust/frb_generated.dart';
import 'frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'frb_chat_event_ffi_io.dart';

/// Parsed snapshot of a paused tool call returned by [TurnControlAndHandoffFfiBridge.inspectPausedTool] (`L81.L`, `L139.A.5`).
class PausedToolCallView {
  /// Active turn identifier.
  final String turnId;

  /// Tool call identifier.
  final String callId;

  /// Canonical tool name.
  final String toolName;

  /// Pending JSON arguments object.
  final Map<String, Object?> arguments;

  const PausedToolCallView({
    required this.turnId,
    required this.callId,
    required this.toolName,
    required this.arguments,
  });

  factory PausedToolCallView.fromJson(Map<String, dynamic> json) {
    final Object? rawArgs = json['arguments'];
    final Map<String, Object?> argsMap = rawArgs is Map<String, dynamic>
        ? Map<String, Object?>.from(rawArgs)
        : const <String, Object?>{};
    return PausedToolCallView(
      turnId: json['turn_id']?.toString() ?? '',
      callId: json['call_id']?.toString() ?? '',
      toolName: json['tool_name']?.toString() ?? '',
      arguments: argsMap,
    );
  }
}

Stream<DownloadProgress> _defaultBridgeDownloadModelWithOptions({
  required String id,
  String? hubTokenEnv,
  String? hubEndpoint,
}) =>
    rust_model.downloadModelWithOptions(
      id: id,
      hubTokenEnv: hubTokenEnv,
      hubEndpoint: hubEndpoint,
    );

Future<bool> _defaultBridgeCancelDownload({required String id}) =>
    rust_model.cancelDownload(id: id);

Future<bool> _defaultBridgeCancelScriptRun() {
  if (!RustLib.instance.initialized) {
    throw StateError('RustLib is not initialized for cancelScriptRun');
  }
  return rust_scripts.cancelScriptRun();
}

Future<String> _defaultBridgeGetKeybindingsSnapshot({
  required String platformName,
  String? agentTomlOverride,
}) {
  if (!RustLib.instance.initialized) {
    throw StateError(
      'RustLib is not initialized for getKeybindingsSnapshot($platformName)',
    );
  }
  return rust_keys.getKeybindingsSnapshot(
    platformName: platformName,
    agentTomlOverride: agentTomlOverride,
  );
}

Future<void> _defaultBridgeSetModalKeyContext({
  required String contextName,
  required bool active,
}) {
  if (!RustLib.instance.initialized) {
    throw StateError(
      'RustLib is not initialized for setModalKeyContext($contextName)',
    );
  }
  return rust_keys.setModalKeyContext(
    contextName: contextName,
    active: active,
  );
}

Future<String> _defaultBridgeImportClaudeCodeKeybindingsJson({
  required String rawJson,
}) {
  if (!RustLib.instance.initialized) {
    throw StateError(
      'RustLib is not initialized for importClaudeCodeKeybindingsJson',
    );
  }
  return rust_keys.importClaudeCodeKeybindingsJson(rawJson: rawJson);
}

Future<void> _defaultBridgeMarkConversationReadAt(
  String id, {
  String? messageId,
}) =>
    rust_conv.markConversationReadAt(id: id, messageId: messageId);

Future<void> _defaultBridgeMarkConversationUnread(String id) =>
    rust_conv.markConversationUnread(id: id);

Future<Map<String, dynamic>> _defaultBridgeGetConversationDetails(
  String id,
) =>
    rust_conv.getConversationDetails(id: id);

Future<List<Map<String, dynamic>>> _defaultBridgeListOverviewConversations({
  bool includeArchived = false,
}) =>
    rust_conv.listOverviewConversations(includeArchived: includeArchived);

Future<Map<String, dynamic>?> _defaultBridgeGetResumedTurnSnapshot(
  String conv,
) async {
  if (!RustLib.instance.initialized) {
    return null;
  }
  try {
    final rust_turn_control.ResumedTurnSnapshotDto? dto =
        await rust_turn_control.getResumedTurnSnapshot(conversationId: conv);
    if (dto != null) {
      return <String, dynamic>{
        'conversation_id': dto.conversationId,
        'turn_id': dto.turnId,
        'completed': dto.completed,
        'event_count': dto.eventCount.toInt(),
        'accumulated_content': dto.accumulatedContent,
        'accumulated_reasoning': dto.accumulatedReasoning,
      };
    }
  } on Object {
    // Fall through to native C-FFI turn control dispatch.
  }
  final String payload = jsonEncode(<String, dynamic>{
    'op': 'get_resumed_turn_snapshot',
    'conv': conv,
  });
  final String rawJson =
      DynamicLibraryChatRuntimeService.instance.dispatchTurnControlRpc(payload);
  final Object? decoded = jsonDecode(rawJson);
  if (decoded is Map<String, dynamic>) {
    final Object? snap = decoded['snapshot'];
    if (snap is Map<String, dynamic>) {
      return snap;
    }
  }
  return null;
}

/// Injectable bindings seam for turn-stepping, conversation pinning/handoff,
/// model/script cancellation, context HUD & prompt/sampling diagnostics,
/// keybinding snapshot/import, and Studio workspace snapshot FFI (`L139.A.5`, `L139.F.1`, `L168.A.2`).
class TurnControlAndHandoffBindings {
  final Future<void> Function(String turn) pauseTurn;
  final Future<void> Function(String turn)? resumeTurn;
  final Future<Map<String, dynamic>?> Function(String conv)
      getResumedTurnSnapshot;
  final Future<String?> Function(String turn) inspectPausedTool;
  final Future<void> Function(String turn, String? mutatedArgsJson) stepTurn;
  final Future<void> Function(String turn, String? reason) rejectPausedTool;
  final Future<void> Function(
    String conv,
    String text,
    rust_chat.SteerMode? mode,
  ) steerTurn;
  final Future<void> Function(String conv, String callId) cancelToolCall;
  final Future<void> Function(String run, String note) steerRun;
  final Future<void> Function(String run, BigInt additionalTokens)
      grantRunBudget;
  final Future<void> Function(String id, bool pinned) setConversationPinned;
  final Future<void> Function(String id, String title) renameConversation;
  final Future<void> Function(String id, bool archived) setConversationArchived;
  final Future<void> Function(String id, {String? messageId})
      markConversationReadAt;
  final Future<void> Function(String id) markConversationUnread;
  final Future<Map<String, dynamic>> Function(String id) getConversationDetails;
  final Future<List<Map<String, dynamic>>> Function({bool includeArchived})
      listOverviewConversations;
  final Future<String> Function(String id) exportConversationHandoff;
  final Future<String> Function(String capsuleJson) importConversationHandoff;
  final Future<String> Function(String keystrokeStr, String? activeTaint)
      handleComposerKeyEvent;
  final Future<String> Function(String actionId) dispatchKeyAction;
  final Stream<DownloadProgress> Function({
    required String id,
    String? hubTokenEnv,
    String? hubEndpoint,
  }) downloadModelWithOptions;
  final Future<bool> Function({required String id}) cancelDownload;
  final Future<bool> Function() cancelScriptRun;
  final Future<int> Function({required String text}) countTokens;
  final Future<rust_diagnostics.ContextLedgerDto> Function({
    required rust_diagnostics.ContextCapacityDto capacity,
    String systemPrompt,
    String toolSchemas,
    String skillCatalog,
    String workspaceAndMemories,
    String conversationText,
    List<int> attachmentSpans,
  }) measureConversationContextLedger;
  final Future<String> Function({
    required rust_diagnostics.ContextLedgerDto ledger,
  }) renderContextHudLabel;
  final Future<rust_diagnostics.RenderedPromptDiagnosticDto?> Function()
      captureLastRenderedPromptDiagnostic;
  final Future<rust_diagnostics.SubmittedSamplingDiagnosticDto?> Function()
      captureLastSubmittedSamplingDiagnostic;
  final Future<String> Function({
    required String platformName,
    String? agentTomlOverride,
  }) getKeybindingsSnapshot;
  final Future<void> Function({
    required String contextName,
    required bool active,
  }) setModalKeyContext;
  final Future<String> Function({required String rawJson})
      importClaudeCodeKeybindingsJson;
  final Future<rust_workspace_inspect.StudioSnapshot> Function()
      inspectStudioSnapshot;
  final Future<String> Function({
    rust_workspace_inspect.TerminalSessionHub? hub,
  }) inspectStudioSnapshotJson;

  const TurnControlAndHandoffBindings({
    required this.pauseTurn,
    this.resumeTurn,
    this.getResumedTurnSnapshot = _defaultBridgeGetResumedTurnSnapshot,
    required this.inspectPausedTool,
    required this.stepTurn,
    required this.rejectPausedTool,
    required this.steerTurn,
    required this.cancelToolCall,
    required this.steerRun,
    required this.grantRunBudget,
    required this.setConversationPinned,
    this.renameConversation = _defaultBridgeRenameConversation,
    this.setConversationArchived = _defaultBridgeSetConversationArchived,
    this.markConversationReadAt = _defaultBridgeMarkConversationReadAt,
    this.markConversationUnread = _defaultBridgeMarkConversationUnread,
    this.getConversationDetails = _defaultBridgeGetConversationDetails,
    this.listOverviewConversations = _defaultBridgeListOverviewConversations,
    required this.exportConversationHandoff,
    required this.importConversationHandoff,
    required this.handleComposerKeyEvent,
    required this.dispatchKeyAction,
    this.downloadModelWithOptions = _defaultBridgeDownloadModelWithOptions,
    this.cancelDownload = _defaultBridgeCancelDownload,
    this.cancelScriptRun = _defaultBridgeCancelScriptRun,
    this.countTokens = rust_diagnostics.countTokens,
    this.measureConversationContextLedger =
        rust_diagnostics.measureConversationContextLedger,
    this.renderContextHudLabel = rust_diagnostics.renderContextHudLabel,
    this.captureLastRenderedPromptDiagnostic =
        rust_diagnostics.captureLastRenderedPromptDiagnostic,
    this.captureLastSubmittedSamplingDiagnostic =
        rust_diagnostics.captureLastSubmittedSamplingDiagnostic,
    this.getKeybindingsSnapshot = _defaultBridgeGetKeybindingsSnapshot,
    this.setModalKeyContext = _defaultBridgeSetModalKeyContext,
    this.importClaudeCodeKeybindingsJson =
        _defaultBridgeImportClaudeCodeKeybindingsJson,
    this.inspectStudioSnapshot = rust_workspace_inspect.inspectStudioSnapshot,
    this.inspectStudioSnapshotJson =
        rust_workspace_inspect.inspectStudioSnapshotJson,
  });

  static Future<void> _defaultBridgeRenameConversation(
    String id,
    String title,
  ) =>
      rust_conv.renameConversation(id: id, title: title);

  static Future<void> _defaultBridgeSetConversationArchived(
    String id,
    bool archived,
  ) =>
      rust_conv.setConversationArchived(id: id, archived: archived);

  static Future<void> _defaultPauseTurn(String turn) async {
    if (!RustLib.instance.initialized) {
      throw StateError('RustLib is not initialized for pauseTurn($turn)');
    }
    await rust_chat.pauseTurn(turn: turn);
  }

  static Future<void> _defaultResumeTurn(String turn) async {
    if (!RustLib.instance.initialized) {
      throw StateError('RustLib is not initialized for resumeTurn($turn)');
    }
    try {
      await rust_turn_control.resumeTurnExecution(turn: turn);
      return;
    } on Object {
      // Fall through to C-FFI turn control dispatch.
    }
    final String payload = jsonEncode(<String, dynamic>{
      'op': 'resume_turn',
      'turn': turn,
    });
    DynamicLibraryChatRuntimeService.instance.dispatchTurnControlRpc(payload);
  }

  static Future<String?> _defaultInspectPausedTool(String turn) async {
    if (!RustLib.instance.initialized) {
      throw StateError(
        'RustLib is not initialized for inspectPausedTool($turn)',
      );
    }
    return rust_chat.inspectPausedTool(turn: turn);
  }

  static Future<void> _defaultStepTurn(
    String turn,
    String? mutatedArgsJson,
  ) async {
    if (!RustLib.instance.initialized) {
      throw StateError('RustLib is not initialized for stepTurn($turn)');
    }
    await rust_chat.stepTurn(
      turn: turn,
      mutatedArgsJson: mutatedArgsJson,
    );
  }

  static Future<void> _defaultRejectPausedTool(
    String turn,
    String? reason,
  ) async {
    if (!RustLib.instance.initialized) {
      throw StateError(
        'RustLib is not initialized for rejectPausedTool($turn)',
      );
    }
    await rust_chat.rejectPausedTool(turn: turn, reason: reason);
  }

  static Future<void> _defaultSteerTurn(
    String conv,
    String text,
    rust_chat.SteerMode? mode,
  ) async {
    if (!RustLib.instance.initialized) {
      throw StateError('RustLib is not initialized for steerTurn($conv)');
    }
    if (mode != null) {
      await rust_chat.steerTurn(conv: conv, text: text, mode: mode);
    }
  }

  static Future<void> _defaultCancelToolCall(String conv, String callId) async {
    if (!RustLib.instance.initialized) {
      throw StateError(
        'RustLib is not initialized for cancelToolCall($conv, $callId)',
      );
    }
    await rust_chat.cancelToolCall(conv: conv, callId: callId);
  }

  static Future<void> _defaultSteerRun(String run, String note) async {
    if (!RustLib.instance.initialized) {
      throw StateError('RustLib is not initialized for steerRun($run)');
    }
    await rust_chat.steerRun(run: run, note: note);
  }

  static Future<void> _defaultGrantRunBudget(
    String run,
    BigInt additionalTokens,
  ) async {
    if (!RustLib.instance.initialized) {
      throw StateError(
        'RustLib is not initialized for grantRunBudget($run)',
      );
    }
    await rust_chat.grantRunBudget(
      run: run,
      additionalTokens: additionalTokens,
    );
  }

  /// Default production bindings delegating to `flutter_rust_bridge` generated APIs.
  factory TurnControlAndHandoffBindings.rustFfi() {
    return TurnControlAndHandoffBindings(
      pauseTurn: _defaultPauseTurn,
      resumeTurn: _defaultResumeTurn,
      getResumedTurnSnapshot: _defaultBridgeGetResumedTurnSnapshot,
      inspectPausedTool: _defaultInspectPausedTool,
      stepTurn: _defaultStepTurn,
      rejectPausedTool: _defaultRejectPausedTool,
      steerTurn: _defaultSteerTurn,
      cancelToolCall: _defaultCancelToolCall,
      steerRun: _defaultSteerRun,
      grantRunBudget: _defaultGrantRunBudget,
      setConversationPinned: (String id, bool pinned) =>
          rust_conv.setConversationPinned(id: id, pinned: pinned),
      renameConversation: (String id, String title) =>
          rust_conv.renameConversation(id: id, title: title),
      setConversationArchived: (String id, bool archived) =>
          rust_conv.setConversationArchived(id: id, archived: archived),
      exportConversationHandoff: (String id) =>
          rust_conv.exportConversationHandoff(id: id),
      importConversationHandoff: (String capsuleJson) =>
          rust_conv.importConversationHandoff(capsuleJson: capsuleJson),
      handleComposerKeyEvent: (String keystrokeStr, String? activeTaint) =>
          rust_keys.handleComposerKeyEvent(
        keystrokeStr: keystrokeStr,
        activeTaint: activeTaint,
      ),
      dispatchKeyAction: (String actionId) =>
          rust_keys.dispatchKeyAction(actionId: actionId),
      downloadModelWithOptions: _defaultBridgeDownloadModelWithOptions,
      cancelDownload: _defaultBridgeCancelDownload,
      cancelScriptRun: _defaultBridgeCancelScriptRun,
      countTokens: rust_diagnostics.countTokens,
      measureConversationContextLedger:
          rust_diagnostics.measureConversationContextLedger,
      renderContextHudLabel: rust_diagnostics.renderContextHudLabel,
      captureLastRenderedPromptDiagnostic:
          rust_diagnostics.captureLastRenderedPromptDiagnostic,
      captureLastSubmittedSamplingDiagnostic:
          rust_diagnostics.captureLastSubmittedSamplingDiagnostic,
      getKeybindingsSnapshot: _defaultBridgeGetKeybindingsSnapshot,
      setModalKeyContext: _defaultBridgeSetModalKeyContext,
      importClaudeCodeKeybindingsJson:
          _defaultBridgeImportClaudeCodeKeybindingsJson,
      inspectStudioSnapshot: rust_workspace_inspect.inspectStudioSnapshot,
      inspectStudioSnapshotJson:
          rust_workspace_inspect.inspectStudioSnapshotJson,
    );
  }
}

/// High-level Flutter service bridging interactive turn-stepping (`L81.L`),
/// conversation pinning & CRDT handoff (`L95`), keyboard chord/snapshot/modal/import (`L84.J.4`),
/// model download options & script cancellation (`L80.H.7`, `L80.J.2`, `L84.D.2`),
/// context HUD & prompt/sampling diagnostics (`L114.B.1`, `L114.D.1`),
/// and Studio workspace snapshot hydration (`L92.B.2`) to Rust FFI (`L139.A.5`, `L139.F.1`, `L168.A.2`).
class TurnControlAndHandoffFfiBridge {
  TurnControlAndHandoffBindings _bindings;

  /// Process-wide active bridge instance wired by [FrbBackendService.initializeDefaultFrbBindings].
  static TurnControlAndHandoffFfiBridge instance =
      TurnControlAndHandoffFfiBridge();

  /// Creates a [TurnControlAndHandoffFfiBridge] with optional custom [bindings].
  TurnControlAndHandoffFfiBridge({TurnControlAndHandoffBindings? bindings})
      : _bindings = bindings ?? TurnControlAndHandoffBindings.rustFfi();

  /// Binds this bridge (and [instance]) to the specified [bindings] or default Rust FFI bindings.
  void bindRustFfi([TurnControlAndHandoffBindings? customBindings]) {
    _bindings = customBindings ?? TurnControlAndHandoffBindings.rustFfi();
    if (!identical(this, instance)) {
      instance._bindings = _bindings;
    }
  }

  /// Freezes an active generation turn at the boundary between tool emission and execution.
  Future<void> pauseTurn(String turn) => _bindings.pauseTurn(turn);

  /// Resumes a paused turn without re-pausing on the next step (`crates/flm-ffi/src/api/chat_turn_control.rs`).
  Future<void> resumeTurn(String turn) {
    final Future<void> Function(String turn)? resumeFn = _bindings.resumeTurn;
    if (resumeFn != null) {
      return resumeFn(turn);
    }
    return _bindings.stepTurn(turn, null);
  }

  /// Queries the buffered crash-resumed turn snapshot for [conv], if any (`Bug 4A`, `L168.A.2`).
  Future<Map<String, dynamic>?> getResumedTurnSnapshot(String conv) =>
      _bindings.getResumedTurnSnapshot(conv);

  /// Inspects the currently frozen tool call on [turn], returning `null` if not paused at a tool boundary.
  Future<PausedToolCallView?> inspectPausedTool(String turn) async {
    final String? rawJson = await _bindings.inspectPausedTool(turn);
    if (rawJson == null || rawJson.trim().isEmpty) {
      return null;
    }
    final Map<String, dynamic> decoded =
        jsonDecode(rawJson) as Map<String, dynamic>;
    return PausedToolCallView.fromJson(decoded);
  }

  /// Resumes a paused turn for one tool step, optionally mutating the pending JSON arguments.
  Future<void> stepTurn(
    String turn, {
    Map<String, Object?>? mutatedArguments,
  }) {
    final String? encodedArgs =
        mutatedArguments != null ? jsonEncode(mutatedArguments) : null;
    return _bindings.stepTurn(turn, encodedArgs);
  }

  /// Rejects the pending tool call on a paused turn without executing it and resumes the turn.
  Future<void> rejectPausedTool(String turn, {String? reason}) =>
      _bindings.rejectPausedTool(turn, reason);

  /// Injects real-time user steering guidance into an active generation turn.
  Future<void> steerTurn(
    String conv,
    String text, {
    rust_chat.SteerMode? mode,
  }) =>
      _bindings.steerTurn(conv, text, mode);

  /// Cancels a specific in-flight tool call within an active generation turn.
  Future<void> cancelToolCall(String conv, String callId) =>
      _bindings.cancelToolCall(conv, callId);

  /// Steers an in-progress agent run with a user guidance note.
  Future<void> steerRun(String run, String note) =>
      _bindings.steerRun(run, note);

  /// Grants additional token budget to an in-progress agent run.
  Future<void> grantRunBudget(String run, int additionalTokens) =>
      _bindings.grantRunBudget(run, BigInt.from(additionalTokens));

  /// Pins or unpins a conversation in the sidebar overview.
  Future<void> setConversationPinned(String id, {required bool pinned}) =>
      _bindings.setConversationPinned(id, pinned);

  /// Renames a conversation in the sidebar overview.
  Future<void> renameConversation(String id, String title) =>
      _bindings.renameConversation(id, title);

  /// Archives or unarchives a conversation in the sidebar overview.
  Future<void> setConversationArchived(String id, {required bool archived}) =>
      _bindings.setConversationArchived(id, archived);

  /// Marks [id] read at [messageId] in the Rust OverviewIndex and persists it on state.
  Future<void> markConversationReadAt(String id, {String? messageId}) =>
      _bindings.markConversationReadAt(id, messageId: messageId);

  /// Marks [id] unread in the Rust OverviewIndex and persists it on state.
  Future<void> markConversationUnread(String id) =>
      _bindings.markConversationUnread(id);

  /// Retrieves extended trajectory details (token usage, perf, subagents, last read message) from Rust.
  Future<Map<String, dynamic>> getConversationDetails(String id) =>
      _bindings.getConversationDetails(id);

  /// Lists all conversations directly from the Rust OverviewIndex as full JSON maps.
  Future<List<Map<String, dynamic>>> listOverviewConversations({
    bool includeArchived = false,
  }) =>
      _bindings.listOverviewConversations(includeArchived: includeArchived);

  /// Exports a portable `ConversationHandoffCapsule` JSON string for [id].
  Future<String> exportConversationHandoff(String id) =>
      _bindings.exportConversationHandoff(id);

  /// Imports and CRDT-merges a `ConversationHandoffCapsule` JSON string, returning the merged conversation ID.
  Future<String> importConversationHandoff(String capsuleJson) =>
      _bindings.importConversationHandoff(capsuleJson);

  /// Feeds a normalized keystroke string into the shared Rust `InteractionEngine`.
  Future<Map<String, dynamic>> handleComposerKeyEvent(
    String keystrokeStr, {
    String? activeTaint,
  }) async {
    final String rawJson = await _bindings.handleComposerKeyEvent(
      keystrokeStr,
      activeTaint,
    );
    return jsonDecode(rawJson) as Map<String, dynamic>;
  }

  /// Dispatches a canonical `KeyAction` identifier through the shared Rust `InteractionEngine`.
  Future<Map<String, dynamic>> dispatchKeyAction(String actionId) async {
    final String rawJson = await _bindings.dispatchKeyAction(actionId);
    return jsonDecode(rawJson) as Map<String, dynamic>;
  }

  /// Downloads, verifies, and repacks a model checkpoint with custom hub credentials (`crates/flm-ffi/src/api/model.rs:108`, `L139.F.1`).
  Stream<DownloadProgress> downloadModelWithOptions(
    String id, {
    String? hubTokenEnv,
    String? hubEndpoint,
  }) =>
      _bindings.downloadModelWithOptions(
        id: id,
        hubTokenEnv: hubTokenEnv,
        hubEndpoint: hubEndpoint,
      );

  /// Cancels an in-flight model download matching [id] (`crates/flm-ffi/src/api/model.rs:283`, `L139.F.1`).
  Future<bool> cancelDownload(String id) => _bindings.cancelDownload(id: id);

  /// Cancels any active workspace script execution (`crates/flm-ffi/src/api/scripts.rs:388`, `L139.F.1`).
  Future<bool> cancelScriptRun() => _bindings.cancelScriptRun();

  /// Counts tokens for [text] using deterministic tokenizer encoding (`crates/flm-ffi/src/api/diagnostics.rs:100`, `L139.F.1`).
  Future<int> countTokens(String text) => _bindings.countTokens(text: text);

  /// Assembles a tokenizer-measured [rust_diagnostics.ContextLedgerDto] (`crates/flm-ffi/src/api/diagnostics.rs:114`, `L139.F.1`).
  Future<rust_diagnostics.ContextLedgerDto> measureConversationContextLedger({
    required rust_diagnostics.ContextCapacityDto capacity,
    String systemPrompt = '',
    String toolSchemas = '',
    String skillCatalog = '',
    String workspaceAndMemories = '',
    String conversationText = '',
    List<int> attachmentSpans = const <int>[],
  }) =>
      _bindings.measureConversationContextLedger(
        capacity: capacity,
        systemPrompt: systemPrompt,
        toolSchemas: toolSchemas,
        skillCatalog: skillCatalog,
        workspaceAndMemories: workspaceAndMemories,
        conversationText: conversationText,
        attachmentSpans: attachmentSpans,
      );

  /// Renders the context HUD summary string from a [rust_diagnostics.ContextLedgerDto] (`crates/flm-ffi/src/api/diagnostics.rs:145`, `L139.F.1`).
  Future<String> renderContextHudLabel(
    rust_diagnostics.ContextLedgerDto ledger,
  ) =>
      _bindings.renderContextHudLabel(ledger: ledger);

  /// Returns the most recently captured [rust_diagnostics.RenderedPromptDiagnosticDto] (`crates/flm-ffi/src/api/diagnostics.rs:204`, `L139.F.1`).
  Future<rust_diagnostics.RenderedPromptDiagnosticDto?>
      captureLastRenderedPromptDiagnostic() =>
          _bindings.captureLastRenderedPromptDiagnostic();

  /// Returns the most recently captured [rust_diagnostics.SubmittedSamplingDiagnosticDto] (`crates/flm-ffi/src/api/diagnostics.rs:211`, `L139.F.1`).
  Future<rust_diagnostics.SubmittedSamplingDiagnosticDto?>
      captureLastSubmittedSamplingDiagnostic() =>
          _bindings.captureLastSubmittedSamplingDiagnostic();

  /// Returns a decoded `KeybindingsSnapshot` map for [platformName] (`crates/flm-ffi/src/api/keybindings.rs:49`, `L139.F.1`).
  Future<Map<String, dynamic>> getKeybindingsSnapshot(
    String platformName, {
    String? agentTomlOverride,
  }) async {
    final String rawJson = await _bindings.getKeybindingsSnapshot(
      platformName: platformName,
      agentTomlOverride: agentTomlOverride,
    );
    return jsonDecode(rawJson) as Map<String, dynamic>;
  }

  /// Activates or deactivates a modal `KeyContext` on the shared `InteractionEngine` (`crates/flm-ffi/src/api/keybindings.rs:139`, `L139.F.1`).
  Future<void> setModalKeyContext(
    String contextName, {
    required bool active,
  }) =>
      _bindings.setModalKeyContext(contextName: contextName, active: active);

  /// Imports a Claude Code `keybindings.json` document into the shared `InteractionEngine` (`crates/flm-ffi/src/api/keybindings.rs:158`, `L139.F.1`).
  Future<Map<String, dynamic>> importClaudeCodeKeybindingsJson(
    String rawJson,
  ) async {
    final String updatedJson = await _bindings.importClaudeCodeKeybindingsJson(
      rawJson: rawJson,
    );
    return jsonDecode(updatedJson) as Map<String, dynamic>;
  }

  /// Captures the current [rust_workspace_inspect.StudioSnapshot] from the mounted `ChatApp` (`crates/flm-ffi/src/api/workspace_inspect.rs:146`, `L139.F.1`).
  Future<rust_workspace_inspect.StudioSnapshot> inspectStudioSnapshot() =>
      _bindings.inspectStudioSnapshot();

  /// Serializes a [rust_workspace_inspect.StudioSnapshot] into a wire JSON string (`crates/flm-ffi/src/api/workspace_inspect.rs:155`, `L139.F.1`).
  Future<String> inspectStudioSnapshotJson({
    rust_workspace_inspect.TerminalSessionHub? hub,
  }) =>
      _bindings.inspectStudioSnapshotJson(hub: hub);

  /// Focuses the composer and triggers background speculative prefill (`crates/flm-ffi/src/api/chat.rs:716`, `L153.H.4`).
  Future<void> onComposerFocused({String? conversationId}) =>
      rust_chat.setForeground(conv: conversationId);

  /// Updates the composer draft and triggers background speculative prefill while typing (`crates/flm-ffi/src/api/chat.rs:775`, `L153.H.4`).
  Future<void> updateComposerDraftWithPrefill({
    String? conversationId,
    required String draftText,
  }) =>
      rust_chat.composerSetDraft(
        conversationId: conversationId,
        draftText: draftText,
      );
}
