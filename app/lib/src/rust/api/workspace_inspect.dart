// ignore_for_file: invalid_use_of_internal_member, unused_import, unnecessary_import, non_constant_identifier_names

import 'dart:convert';

import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart';

import '../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../core/services/frb_chat_event_ffi_io.dart';
import '../frb_generated.dart';

/// Opaque domain handle for `TerminalCommandBlock` (`crates/flm-ffi/src/api/workspace_inspect.rs`).
abstract class TerminalCommandBlock implements RustOpaqueInterface {}

/// Opaque domain handle for `TerminalSessionHub` (`crates/flm-ffi/src/api/workspace_inspect.rs`).
abstract class TerminalSessionHub implements RustOpaqueInterface {}

/// Wire-serializable snapshot of a single `TerminalCommandBlock` (`crates/flm-ffi/src/api/workspace_inspect.rs:13`, `L92.B.2`, `L139.F.1`).
abstract class WireTerminalCommandBlock implements RustOpaqueInterface {
  const factory WireTerminalCommandBlock({
    Object? id,
    Object? blockId,
    Object? engine,
    Object? origin,
    required String command,
    required String stdout,
    required String stderr,
    Object? status,
    int? exitCode,
    Object? startedAtMs,
    Object? durationMs,
    List<DiagnosticSlice> diagnosticSlices,
  }) = DartWireTerminalCommandBlock;

  static WireTerminalCommandBlock fromJson(Map<String, dynamic> json) =>
      DartWireTerminalCommandBlock.fromJson(json);
}

class DartWireTerminalCommandBlock implements WireTerminalCommandBlock {
  final Object? id;
  final Object? blockId;
  final Object? engine;
  final Object? origin;
  final String command;
  final String stdout;
  final String stderr;
  final Object? status;
  final int? exitCode;
  final Object? startedAtMs;
  final Object? durationMs;
  final List<DiagnosticSlice> diagnosticSlices;

  @override
  void dispose() {}

  @override
  bool get isDisposed => false;

  const DartWireTerminalCommandBlock({
    this.id,
    this.blockId,
    this.engine,
    this.origin,
    required this.command,
    required this.stdout,
    required this.stderr,
    this.status,
    this.exitCode,
    this.startedAtMs,
    this.durationMs,
    this.diagnosticSlices = const <DiagnosticSlice>[],
  });

  Map<String, Object?> toJson() => <String, Object?>{
        'id': id,
        'block_id': blockId,
        'engine': engine,
        'origin': origin,
        'command': command,
        'stdout': stdout,
        'stderr': stderr,
        'status': status,
        'exit_code': exitCode,
        'started_at_ms': startedAtMs,
        'duration_ms': durationMs,
      };

  factory DartWireTerminalCommandBlock.fromJson(Map<String, dynamic> json) {
    return DartWireTerminalCommandBlock(
      id: json['id'],
      blockId: json['block_id'],
      engine: json['engine'],
      origin: json['origin'],
      command: (json['command'] ?? '').toString(),
      stdout: (json['stdout'] ?? '').toString(),
      stderr: (json['stderr'] ?? '').toString(),
      status: json['status'],
      exitCode: (json['exit_code'] as num?)?.toInt(),
      startedAtMs: json['started_at_ms'],
      durationMs: json['duration_ms'],
      diagnosticSlices: const <DiagnosticSlice>[],
    );
  }
}

extension WireTerminalCommandBlockFields on WireTerminalCommandBlock {
  Map<String, Object?> toJson() {
    final WireTerminalCommandBlock self = this;
    if (self is DartWireTerminalCommandBlock) {
      return self.toJson();
    }
    return <String, Object?>{
      'id': id,
      'block_id': blockId,
      'engine': engine,
      'origin': origin,
      'command': command,
      'stdout': stdout,
      'stderr': stderr,
      'status': status,
      'exit_code': exitCode,
      'started_at_ms': startedAtMs,
      'duration_ms': durationMs,
    };
  }

  Object? get id {
    final WireTerminalCommandBlock self = this;
    if (self is DartWireTerminalCommandBlock) return self.id;
    if (self is WireTerminalCommandBlockImpl) return self.id;
    return null;
  }

  Object? get blockId {
    final WireTerminalCommandBlock self = this;
    if (self is DartWireTerminalCommandBlock) return self.blockId;
    if (self is WireTerminalCommandBlockImpl) return self.blockId;
    return null;
  }

  Object? get engine {
    final WireTerminalCommandBlock self = this;
    if (self is DartWireTerminalCommandBlock) return self.engine;
    if (self is WireTerminalCommandBlockImpl) return self.engine;
    return null;
  }

  Object? get origin {
    final WireTerminalCommandBlock self = this;
    if (self is DartWireTerminalCommandBlock) return self.origin;
    if (self is WireTerminalCommandBlockImpl) return self.origin;
    return null;
  }

  String get command {
    final WireTerminalCommandBlock self = this;
    if (self is DartWireTerminalCommandBlock) return self.command;
    if (self is WireTerminalCommandBlockImpl) return self.command;
    return '';
  }

  String get stdout {
    final WireTerminalCommandBlock self = this;
    if (self is DartWireTerminalCommandBlock) return self.stdout;
    if (self is WireTerminalCommandBlockImpl) return self.stdout;
    return '';
  }

  String get stderr {
    final WireTerminalCommandBlock self = this;
    if (self is DartWireTerminalCommandBlock) return self.stderr;
    if (self is WireTerminalCommandBlockImpl) return self.stderr;
    return '';
  }

  Object? get status {
    final WireTerminalCommandBlock self = this;
    if (self is DartWireTerminalCommandBlock) return self.status;
    if (self is WireTerminalCommandBlockImpl) return self.status;
    return null;
  }

  int? get exitCode {
    final WireTerminalCommandBlock self = this;
    if (self is DartWireTerminalCommandBlock) return self.exitCode;
    if (self is WireTerminalCommandBlockImpl) return self.exitCode;
    return null;
  }

  Object? get startedAtMs {
    final WireTerminalCommandBlock self = this;
    if (self is DartWireTerminalCommandBlock) return self.startedAtMs;
    if (self is WireTerminalCommandBlockImpl) return self.startedAtMs;
    return null;
  }

  Object? get durationMs {
    final WireTerminalCommandBlock self = this;
    if (self is DartWireTerminalCommandBlock) return self.durationMs;
    if (self is WireTerminalCommandBlockImpl) return self.durationMs;
    return null;
  }

  List<DiagnosticSlice> get diagnosticSlices {
    final WireTerminalCommandBlock self = this;
    if (self is DartWireTerminalCommandBlock) return self.diagnosticSlices;
    if (self is WireTerminalCommandBlockImpl) return self.diagnosticSlices;
    return const <DiagnosticSlice>[];
  }
}

class StudioSnapshot {
  /// Canonical workspace root path.
  final String workspaceRoot;

  /// Current shared working directory (`WorkspaceContext.cwd`).
  final String activeCwd;

  /// Ordered list of terminal command blocks (`UserInteractive`, `AgentShell`, `AgentPython`, `Subagent`).
  final List<WireTerminalCommandBlock> terminalBlocks;

  /// Combined terminal scrollback ring buffer text.
  final String scrollback;

  const StudioSnapshot({
    required this.workspaceRoot,
    required this.activeCwd,
    required this.terminalBlocks,
    required this.scrollback,
  });

  Map<String, Object?> toJson() => <String, Object?>{
        'workspace_root': workspaceRoot,
        'active_cwd': activeCwd,
        'terminal_blocks': terminalBlocks
            .map((WireTerminalCommandBlock b) => b.toJson())
            .toList(growable: false),
        'scrollback': scrollback,
      };

  factory StudioSnapshot.fromJson(Map<String, dynamic> json) {
    final List<WireTerminalCommandBlock> blocks =
        (json['terminal_blocks'] as List<dynamic>? ?? const <dynamic>[])
            .whereType<Map<String, dynamic>>()
            .map(WireTerminalCommandBlock.fromJson)
            .toList(growable: false);
    return StudioSnapshot(
      workspaceRoot: (json['workspace_root'] ?? '').toString(),
      activeCwd: (json['active_cwd'] ?? '').toString(),
      terminalBlocks: blocks,
      scrollback: (json['scrollback'] ?? '').toString(),
    );
  }

  /// Captures a [StudioSnapshot] directly from a [TerminalSessionHub] (`L92.B.2`).
  static Future<StudioSnapshot> fromTerminalHub({
    required TerminalSessionHub hub,
  }) async {
    final String rawJson = await inspectStudioSnapshotJson(hub: hub);
    return StudioSnapshot.fromJson(jsonDecode(rawJson) as Map<String, dynamic>);
  }
}

/// Captures the current [StudioSnapshot] from the mounted `flm_chat::ChatApp` (`crates/flm-ffi/src/api/workspace_inspect.rs:146`, `L92.B.2`, `L139.F.1`, `L168.A.2`).
Future<StudioSnapshot> inspectStudioSnapshot() async {
  if (!RustLib.instance.initialized) {
    throw StateError('RustLib is not initialized for inspectStudioSnapshot');
  }
  try {
    return await RustLib.instance.api
        .crateApiWorkspaceInspectInspectStudioSnapshot();
  } on Object {
    // Fall through to C-FFI workspace inspect dispatch.
  }
  final String rawJson = await inspectStudioSnapshotJson();
  final Object? decoded = jsonDecode(rawJson);
  if (decoded is! Map<String, dynamic>) {
    throw FormatException(
      'Expected StudioSnapshot JSON object from inspect_studio_snapshot, got: $rawJson',
    );
  }
  return StudioSnapshot.fromJson(decoded);
}

/// Snake-case FFI alias for [inspectStudioSnapshot] (`crates/flm-ffi/src/api/workspace_inspect.rs:146`).
Future<StudioSnapshot> inspect_studio_snapshot() => inspectStudioSnapshot();

/// Serializes a [StudioSnapshot] into a wire JSON string (`crates/flm-ffi/src/api/workspace_inspect.rs:155`, `L92.B.2`, `L139.F.1`, `L168.A.2`).
Future<String> inspectStudioSnapshotJson({TerminalSessionHub? hub}) async {
  if (!RustLib.instance.initialized) {
    throw StateError(
      'RustLib is not initialized for inspectStudioSnapshotJson',
    );
  }
  if (hub != null) {
    try {
      final String directJson = await RustLib.instance.api
          .crateApiWorkspaceInspectInspectStudioSnapshotJson(hub: hub);
      if (directJson.trim().isNotEmpty) {
        return directJson;
      }
    } on Object {
      // Fall through to C-FFI workspace inspect dispatch.
    }
  }
  try {
    final StudioSnapshot directSnap = await RustLib.instance.api
        .crateApiWorkspaceInspectInspectStudioSnapshot();
    return jsonEncode(directSnap.toJson());
  } on Object {
    // Fall through to C-FFI workspace inspect dispatch.
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'inspect_studio_snapshot_json',
  });
  final String rawJson = DynamicLibraryChatRuntimeService.instance
      .dispatchWorkspaceInspectRpc(payload);
  if (rawJson.trim().isEmpty) {
    throw StateError(
      'Native FFI inspect_studio_snapshot_json returned empty payload',
    );
  }
  return rawJson;
}

/// Snake-case FFI alias for [inspectStudioSnapshotJson] (`crates/flm-ffi/src/api/workspace_inspect.rs:155`).
Future<String> inspect_studio_snapshot_json({TerminalSessionHub? hub}) =>
    inspectStudioSnapshotJson(hub: hub);

enum DiagnosticSeverity {
  error,
  warning,
  note,
}

class DiagnosticSlice {
  final String? filePath;
  final BigInt? line;
  final BigInt? column;
  final DiagnosticSeverity severity;
  final String? errorCode;
  final String message;
  final String rawBlock;

  const DiagnosticSlice({
    this.filePath,
    this.line,
    this.column,
    required this.severity,
    this.errorCode,
    required this.message,
    required this.rawBlock,
  });

  @override
  int get hashCode =>
      filePath.hashCode ^
      line.hashCode ^
      column.hashCode ^
      severity.hashCode ^
      errorCode.hashCode ^
      message.hashCode ^
      rawBlock.hashCode;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is DiagnosticSlice &&
          runtimeType == other.runtimeType &&
          filePath == other.filePath &&
          line == other.line &&
          column == other.column &&
          severity == other.severity &&
          errorCode == other.errorCode &&
          message == other.message &&
          rawBlock == other.rawBlock;
}
