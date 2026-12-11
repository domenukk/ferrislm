import 'dart:convert';

import 'package:flutter/foundation.dart';

import 'models/vt100_models.dart';
import 'terminal_workspace_command_runner.dart';

/// Thin FRB client driving a live Rust `InteractivePtySession` + `Vt100Emulator`.
abstract final class TerminalVt100Client {
  static TerminalFrbBindings _bindings() =>
      TerminalFrbBindings.active ?? createDefaultTerminalFrbBindings();

  static bool get isSupported =>
      TerminalWorkspaceCommandRunner.isRustPtyInitialized;

  /// Opens a live full-duplex `VT100` OS PTY session in Rust.
  static Future<String?> openSession({
    required String cwd,
    required bool shareWithAgent,
    required int cols,
    required int rows,
    String? program,
    List<String> args = const <String>[],
  }) async {
    if (!isSupported) {
      return null;
    }
    try {
      final Map<String, Object?> payload = <String, Object?>{
        'engine': Vt100WireProtocol.enginePtyHost,
        'mode': Vt100WireProtocol.modeVt100,
        'cwd': cwd,
        'share_with_agent': shareWithAgent,
        'cols': cols.clamp(2, 500),
        'rows': rows.clamp(1, 500),
        if (program != null && program.isNotEmpty) 'program': program,
        if (args.isNotEmpty) 'args': args,
      };
      return await _bindings().terminalOpen(kind: jsonEncode(payload));
    } on Object catch (err) {
      debugPrint('[TerminalVt100Client] openSession failed: $err');
      return null;
    }
  }

  /// Sends raw UTF-8 text / control bytes directly to the PTY master.
  static Future<void> writeRaw(String sessionId, String raw) async {
    if (raw.isEmpty || !isSupported) {
      return;
    }
    try {
      await _bindings().terminalWrite(id: sessionId, input: raw);
    } on Object catch (err) {
      debugPrint('[TerminalVt100Client] writeRaw failed: $err');
    }
  }

  /// Sends a structured [Vt100InputPacket] (`Key`, `Paste`, `Mouse`, `Scroll`, `Raw`, `SetShare`)
  /// encoded in Rust against live DEC private modes.
  static Future<void> sendEvent(
    String sessionId,
    Vt100InputPacket packet,
  ) async {
    if (!isSupported) {
      return;
    }
    try {
      await _bindings().terminalWrite(
        id: sessionId,
        input: packet.toFfiControlPayload(),
      );
    } on Object catch (err) {
      debugPrint('[TerminalVt100Client] sendEvent failed: $err');
    }
  }

  /// Synchronizes the `share_with_agent` privacy gate on any open Rust terminal session (`Blocks` or `LiveVt100`).
  static Future<void> setSharedWithAgent(
    String sessionId, {
    required bool shared,
  }) =>
      sendEvent(sessionId, Vt100SetShareInput(shared: shared));

  /// Polls the latest [Vt100FrameSnapshot] when `seq > sinceSeq`.
  static Future<Vt100FrameSnapshot?> pollFrame(
    String sessionId, {
    required int sinceSeq,
  }) async {
    if (!isSupported) {
      return null;
    }
    try {
      final List<String> frames = await _bindings().terminalStream(
        id: sessionId,
        sinceSeq: BigInt.from(sinceSeq),
      );
      if (frames.isEmpty) {
        return null;
      }
      return Vt100FrameSnapshot.tryParseJson(frames.last);
    } on Object catch (err) {
      debugPrint('[TerminalVt100Client] pollFrame failed: $err');
      return null;
    }
  }

  /// Resizes the kernel PTY (`TIOCSWINSZ` + `SIGWINCH`) and `Vt100Emulator` grid.
  static Future<void> resize(
    String sessionId, {
    required int cols,
    required int rows,
  }) async {
    if (!isSupported) {
      return;
    }
    try {
      await _bindings().terminalResize(
        id: sessionId,
        cols: cols.clamp(2, 500),
        rows: rows.clamp(1, 500),
      );
    } on Object catch (err) {
      debugPrint('[TerminalVt100Client] resize failed: $err');
    }
  }

  /// Closes the live PTY session and reaps its entire process group.
  static Future<void> closeSession(String sessionId) async {
    if (!isSupported) {
      return;
    }
    try {
      await _bindings().terminalClose(id: sessionId);
    } on Object catch (err) {
      debugPrint('[TerminalVt100Client] closeSession note: $err');
    }
  }
}
