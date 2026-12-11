import 'package:flutter/material.dart';

import '../../../core/constants/tool_action_constants.dart';
import 'terminal_execution_card.dart';

/// Semantic category of an auto-linked resource reference (`L94.C.1`).
enum ResourceLinkKind {
  file,
  symbol,
  terminalBlock,
  pythonExecution,
  toolCall,
  web,
  artifact,
}

/// Context menu actions available on secondary tap or long press of a [ResourcePill].
enum ResourcePillMenuAction {
  copyPath(ToolActionConstants.copyPathAction),
  attachFileToComposer(ToolActionConstants.attachFileToComposerAction),
  openInExternalEditor(ToolActionConstants.openInExternalEditorAction);

  final String label;
  const ResourcePillMenuAction(this.label);
}

/// Mirror of Rust `flm_ffi::api::markdown::WireResourceLink` (`L94.C.1`).
class WireResourceLink {
  final ResourceLinkKind kind;
  final String rawPath;
  final String? resolvedPath;
  final int? line;
  final int? column;
  final int? endLine;
  final String? symbol;
  final TerminalBlockId? terminalBlockId;
  final String? pythonExecId;
  final String? toolName;
  final String? callId;
  final String? url;
  final String? artifactId;

  const WireResourceLink({
    required this.kind,
    required this.rawPath,
    this.resolvedPath,
    this.line,
    this.column,
    this.endLine,
    this.symbol,
    this.terminalBlockId,
    this.pythonExecId,
    this.toolName,
    this.callId,
    this.url,
    this.artifactId,
  });

  /// Constructs a file resource reference (`crates/flm-agent/src/lib.rs:18`).
  const WireResourceLink.file({
    required String rawPath,
    String? resolvedPath,
    int? line,
    int? column,
    int? endLine,
  }) : this(
          kind: ResourceLinkKind.file,
          rawPath: rawPath,
          resolvedPath: resolvedPath ?? rawPath,
          line: line,
          column: column,
          endLine: endLine,
        );

  /// Constructs a codebase symbol reference (`ChatApp::send_message`).
  const WireResourceLink.symbol({
    required String symbol,
    required String resolvedPath,
    int? line,
    int? endLine,
  }) : this(
          kind: ResourceLinkKind.symbol,
          rawPath: resolvedPath,
          resolvedPath: resolvedPath,
          symbol: symbol,
          line: line,
          endLine: endLine,
        );

  /// Constructs a terminal command block reference (`#b_42`).
  const WireResourceLink.terminalBlock({
    required TerminalBlockId blockId,
    int? line,
    int? endLine,
  }) : this(
          kind: ResourceLinkKind.terminalBlock,
          rawPath: 'terminal',
          terminalBlockId: blockId,
          line: line,
          endLine: endLine,
        );

  /// Constructs a Python execution reference (`python://exec_001`).
  const WireResourceLink.pythonExecution({
    required String execId,
    TerminalBlockId? blockId,
  }) : this(
          kind: ResourceLinkKind.pythonExecution,
          rawPath: 'python',
          pythonExecId: execId,
          terminalBlockId: blockId,
        );

  /// Constructs a tool invocation reference (`#call_01`).
  const WireResourceLink.toolCall({
    required String toolName,
    required String callId,
  }) : this(
          kind: ResourceLinkKind.toolCall,
          rawPath: toolName,
          toolName: toolName,
          callId: callId,
        );

  /// Condenses relative paths longer than 3 segments to `.../segment2/segment3/file.ext`.
  String get condensedPath {
    if (kind == ResourceLinkKind.symbol &&
        symbol != null &&
        symbol!.isNotEmpty) {
      return symbol!;
    }
    if (kind == ResourceLinkKind.toolCall && toolName != null) {
      return toolName!;
    }
    if (kind == ResourceLinkKind.terminalBlock) {
      return ToolActionConstants.resourcePillTerminalCondensed;
    }
    if (kind == ResourceLinkKind.pythonExecution) {
      return ToolActionConstants.resourcePillPythonCondensed;
    }
    final String normalized = rawPath.replaceAll('\\', '/');
    final List<String> parts = normalized
        .split('/')
        .where((String s) => s.isNotEmpty)
        .toList(growable: false);
    if (parts.length > 3) {
      final List<String> tail = parts.sublist(parts.length - 3);
      return '.../${tail.join('/')}';
    }
    return normalized;
  }

  /// Formats the line/range or target ID accent badge (`:18`, `#L10–20`, `#b_42`, `#call_01`).
  String? get accentBadge {
    if (line != null && endLine != null && endLine! > line!) {
      return '#L$line–$endLine';
    }
    if (line != null) {
      return ':$line';
    }
    if (terminalBlockId != null) {
      return terminalBlockId!.tag;
    }
    if (pythonExecId != null && pythonExecId!.isNotEmpty) {
      return '#$pythonExecId';
    }
    if (callId != null && callId!.isNotEmpty) {
      return '#$callId';
    }
    return null;
  }

  /// Resolves the canonical path for clipboard copy, `@file` attachment, or external editor open.
  String get effectivePath => resolvedPath ?? rawPath;

  /// Chooses the appropriate leading icon for this resource kind and file extension.
  IconData get iconData {
    switch (kind) {
      case ResourceLinkKind.file:
        final String lower = rawPath.toLowerCase();
        if (lower.endsWith('.rs') ||
            lower.endsWith('.dart') ||
            lower.endsWith('.py') ||
            lower.endsWith('.ts') ||
            lower.endsWith('.js')) {
          return Icons.code_rounded;
        }
        if (lower.endsWith('.md') || lower.endsWith('.txt')) {
          return Icons.description_outlined;
        }
        return Icons.insert_drive_file_outlined;
      case ResourceLinkKind.symbol:
        return Icons.functions_rounded;
      case ResourceLinkKind.terminalBlock:
        return Icons.terminal_rounded;
      case ResourceLinkKind.pythonExecution:
        return Icons.memory_rounded;
      case ResourceLinkKind.toolCall:
        return Icons.build_circle_outlined;
      case ResourceLinkKind.web:
        return Icons.language_rounded;
      case ResourceLinkKind.artifact:
        return Icons.auto_awesome_outlined;
    }
  }
}
