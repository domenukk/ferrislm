import 'dart:convert';

import 'package:flutter/material.dart';

import '../../models/tool_execution.dart';
import '../../models/tool_lifecycle.dart';
import '../../models/tool_visualization.dart';

/// Pure utility methods for resolving shell commands, collapsed inline summaries,
/// visualization fallbacks, and contextual icons for tool execution cards.
abstract final class ToolCardResolvers {
  static const int _maxInlineSummaryChars = 96;
  static const String _untrustedOpenTag = '<untrusted_tool_output>';
  static const String _untrustedCloseTag = '</untrusted_tool_output>';
  static const String _quarantineOpenPrefix = '<tool_output_quarantine';
  static const String _quarantineCloseTag = '</tool_output_quarantine>';

  /// Strips outer `<untrusted_tool_output>` or `<tool_output_quarantine>` tags
  /// for display while flagging whether the payload came from an untrusted source.
  static ({String body, bool isExternalUntrusted}) unwrapQuarantinedOutput(
    String raw,
  ) {
    String current = raw.trim();
    bool isExternal = false;
    while (true) {
      if (current.startsWith(_untrustedOpenTag) &&
          current.endsWith(_untrustedCloseTag) &&
          current.length >=
              _untrustedOpenTag.length + _untrustedCloseTag.length) {
        current = current
            .substring(
              _untrustedOpenTag.length,
              current.length - _untrustedCloseTag.length,
            )
            .trim();
        isExternal = true;
        continue;
      }
      if (current.startsWith(_quarantineOpenPrefix) &&
          current.endsWith(_quarantineCloseTag)) {
        final int openEnd = current.indexOf('>');
        if (openEnd > 0 &&
            openEnd < current.length - _quarantineCloseTag.length) {
          current = current
              .substring(
                openEnd + 1,
                current.length - _quarantineCloseTag.length,
              )
              .trim();
          isExternal = true;
          continue;
        }
      }
      break;
    }
    return (body: current, isExternalUntrusted: isExternal);
  }

  /// Returns whether [toolName] corresponds to a command-line or shell execution tool.
  static bool isShellToolName(String toolName) {
    final String lower = toolName.toLowerCase();
    return lower == 'shell' ||
        lower == 'shell_exec' ||
        lower == 'bash' ||
        lower == 'run_command' ||
        lower == 'terminal_exec';
  }

  /// Returns whether [toolName] executes in or can be inspected in the interactive console.
  static bool isConsoleToolName(String toolName) {
    if (isShellToolName(toolName)) {
      return true;
    }
    final String lower = toolName.toLowerCase();
    return lower == 'python' ||
        lower == 'run_script' ||
        lower == 'monty_repl' ||
        lower == 'code_eval' ||
        lower == 'eval_python';
  }

  /// Parses the command and working directory from raw JSON arguments.
  static (String?, String?) parseCommandFromRawArgs(String rawArgs) {
    final Map<String, Object?>? decoded = _tryDecodeObject(rawArgs);
    if (decoded != null) {
      final String? cmd = _firstNonEmptyString(decoded, const <String>[
        'command',
        'cmd',
        'CommandLine',
      ]);
      final String? cwd = _firstNonEmptyString(decoded, const <String>[
        'cwd',
        'Cwd',
        'working_directory',
      ]);
      if (cmd != null || cwd != null) {
        return (cmd, cwd);
      }
    }
    final RegExp cmdRegex = RegExp(
      r'"(?:command|cmd|CommandLine)"\s*:\s*"((?:\\.|[^"\\])*)"',
    );
    final RegExp cwdRegex = RegExp(
      r'"(?:cwd|Cwd)"\s*:\s*"((?:\\.|[^"\\])*)"',
    );
    final RegExpMatch? cmdMatch = cmdRegex.firstMatch(rawArgs);
    final RegExpMatch? cwdMatch = cwdRegex.firstMatch(rawArgs);
    final String? cmd = cmdMatch?.group(1)?.replaceAll(r'\"', '"');
    final String? cwd = cwdMatch?.group(1)?.replaceAll(r'\"', '"');
    return (cmd, cwd);
  }

  /// Extracts an inline shell command preview for collapsed tool card headers.
  static String? extractShellCommandPreview(ToolExecution tool) {
    final ToolVisualization? viz = tool.visualization;
    if (viz is ShellCommandVisualization && viz.command.trim().isNotEmpty) {
      return viz.command.trim();
    }
    if (!isShellToolName(tool.name) || tool.rawArgs.trim().isEmpty) {
      return null;
    }
    return parseCommandFromRawArgs(tool.rawArgs).$1;
  }

  /// Extracts a concise single-line input + outcome preview for non-shell tools
  /// when collapsed so the user can see what ran and what came back at a glance.
  static String? extractCollapsedSummary(ToolExecution tool) {
    if (isShellToolName(tool.name)) {
      return null;
    }
    final String lower = tool.name.trim().toLowerCase();
    final Map<String, Object?>? args = _tryDecodeObject(tool.rawArgs);
    final String? rawPreview = tool.resultPreview;
    final Map<String, Object?>? result = rawPreview == null
        ? null
        : _tryDecodeObject(unwrapQuarantinedOutput(rawPreview).body);

    String? summary;
    if (lower == 'web_search') {
      final String? query = _firstNonEmptyString(args, const <String>['query']);
      final int? count = _extractSearchResultCount(result);
      if (query != null && count != null) {
        final String unit = count == 1 ? 'result' : 'results';
        summary = '"$query" · $count $unit';
      } else if (query != null) {
        summary = '"$query"';
      }
    } else if (lower == 'wikipedia') {
      final String? action =
          _firstNonEmptyString(args, const <String>['action']);
      final String? query = _firstNonEmptyString(args, const <String>['query']);
      if (query != null) {
        summary = action != null ? '$action: $query' : query;
      }
    } else if (lower == 'http_fetch' ||
        lower == 'web_fetch' ||
        lower == 'wget' ||
        lower == 'http_request') {
      final String? method =
          _firstNonEmptyString(args, const <String>['method']);
      final String? url = _firstNonEmptyString(args, const <String>['url']);
      final Object? statusCode = result?['status_code'];
      if (url != null) {
        final String prefix = method != null ? '${method.toUpperCase()} ' : '';
        summary = statusCode is num
            ? '$prefix$url · HTTP ${statusCode.toInt()}'
            : '$prefix$url';
      }
    } else if (lower == 'grep' ||
        lower == 'search_files' ||
        lower == 'codesearch' ||
        lower == 'find_files' ||
        lower == 'glob') {
      final String? pattern = _firstNonEmptyString(args, const <String>[
        'pattern',
        'query',
        'glob',
      ]);
      final String? path = _firstNonEmptyString(args, const <String>[
        'path',
        'dir_path',
      ]);
      if (pattern != null) {
        summary =
            path != null && path != '.' ? '"$pattern" in $path' : '"$pattern"';
      } else if (path != null) {
        summary = path;
      }
    } else if (lower == 'calculator') {
      final String? expr = _firstNonEmptyString(args, const <String>[
        'expression',
        'expr',
      ]);
      final Object? value = result?['result'];
      if (expr != null && value != null) {
        summary = '$expr = $value';
      } else if (expr != null) {
        summary = expr;
      }
    } else if (isConsoleToolName(lower)) {
      final String? code = _firstNonEmptyString(args, const <String>[
        'code',
        'script',
      ]);
      if (code != null) {
        final String firstLine = code.split('\n').first.trim();
        if (firstLine.isNotEmpty) {
          summary = 'py: $firstLine';
        }
      }
    } else {
      final String? target = _firstNonEmptyString(args, const <String>[
        'path',
        'file_path',
        'target_file',
        'dir_path',
        'url',
        'query',
        'key',
        'name',
        'action',
      ]);
      if (target != null) {
        summary = '$lower: $target';
      }
    }

    if (summary == null || summary.trim().isEmpty) {
      return null;
    }
    final String singleLine = summary.replaceAll(RegExp(r'\s+'), ' ').trim();
    if (singleLine.length <= _maxInlineSummaryChars) {
      return singleLine;
    }
    return '${singleLine.substring(0, _maxInlineSummaryChars)}…';
  }

  static int? _extractSearchResultCount(Map<String, Object?>? result) {
    if (result == null) return null;
    final Object? count = result['count'];
    if (count is num) return count.toInt();
    final Object? list = result['results'] ?? result['search_hits'];
    if (list is List<Object?>) return list.length;
    return null;
  }

  static Map<String, Object?>? _tryDecodeObject(String raw) {
    final String trimmed = raw.trim();
    if (!trimmed.startsWith('{') || !trimmed.endsWith('}')) {
      return null;
    }
    try {
      final Object? decoded = jsonDecode(trimmed);
      if (decoded is Map<String, Object?>) {
        return decoded;
      }
    } on FormatException {
      return null;
    }
    return null;
  }

  static String? _firstNonEmptyString(
    Map<String, Object?>? map,
    List<String> keys,
  ) {
    if (map == null) return null;
    for (final String key in keys) {
      final Object? val = map[key];
      if (val is String && val.trim().isNotEmpty) {
        return val.trim();
      }
    }
    return null;
  }

  /// Extracts the mutated file path if [tool] is a file-mutation tool (`write_file`, `edit_file`, etc.).
  static String? extractMutatedFilePath(ToolExecution tool) {
    final String lower = tool.name.toLowerCase();
    final bool isMutation = lower.contains('write') ||
        lower.contains('edit') ||
        lower.contains('replace') ||
        lower.contains('patch') ||
        lower == 'apply_diff';
    if (!isMutation || tool.rawArgs.trim().isEmpty) {
      return null;
    }
    final RegExp pathRegex = RegExp(
      r'"(?:path|target_file|file_path|filename|TargetFile)"\s*:\s*"((?:\\.|[^"\\])*)"',
    );
    final RegExpMatch? match = pathRegex.firstMatch(tool.rawArgs);
    final String? path = match?.group(1)?.replaceAll(r'\"', '"').trim();
    if (path == null || path.isEmpty) {
      return null;
    }
    return path;
  }

  /// Synthesizes a [ShellCommandVisualization] fallback for shell tool executions.
  static ShellCommandVisualization? resolveShellVisualization(
    ToolExecution tool,
  ) {
    final ToolVisualization? viz = tool.visualization;
    if (viz is ShellCommandVisualization) {
      return viz;
    }
    if (!isShellToolName(tool.name)) {
      return null;
    }
    final String? preview = tool.resultPreview;
    if (preview == null || preview.trim().isEmpty) {
      return null;
    }
    final (String? argCmd, String? argCwd) =
        parseCommandFromRawArgs(tool.rawArgs);
    if (tool.isError || tool.lifecycle == ToolLifecycleState.failed) {
      return ShellCommandVisualization(
        command: argCmd ?? tool.name,
        cwd: argCwd,
        exitCode: -1,
        stdout: '',
        stderr: preview,
        durationMs: tool.duration?.inMilliseconds ?? 0,
        truncated: false,
      );
    }
    if (tool.lifecycle == ToolLifecycleState.done) {
      return ShellCommandVisualization(
        command: argCmd ?? tool.name,
        cwd: argCwd,
        exitCode: 0,
        stdout: preview,
        stderr: '',
        durationMs: tool.duration?.inMilliseconds ?? 0,
        truncated: false,
      );
    }
    return null;
  }

  /// Resolves a contextual [IconData] based on the tool's name and purpose.
  static IconData getToolIcon(String toolName) {
    final lower = toolName.toLowerCase();
    if (isShellToolName(lower)) {
      return Icons.terminal_rounded;
    }
    if (lower.startsWith('vcs_') || lower.contains('git')) {
      return Icons.commit_rounded;
    }
    if (lower.contains('subagent') || lower == 'send_message') {
      return Icons.account_tree_outlined;
    }
    if (lower.contains('memory')) {
      return Icons.psychology_outlined;
    }
    if (lower.contains('todo') || lower.startsWith('task_')) {
      return Icons.checklist_rounded;
    }
    if (lower.contains('schedule')) {
      return Icons.schedule_rounded;
    }
    if (lower.contains('search') ||
        lower.contains('web') ||
        lower.contains('grep')) {
      return Icons.search;
    }
    if (lower == 'wikipedia' || lower.startsWith('http_')) {
      return Icons.public_rounded;
    }
    if (lower.contains('calc') || lower.contains('math')) {
      return Icons.calculate;
    }
    if (lower.contains('edit') ||
        lower.contains('write') ||
        lower.contains('replace') ||
        lower.contains('patch')) {
      return Icons.edit_note_rounded;
    }
    if (lower.contains('file') ||
        lower.contains('fs') ||
        lower.contains('read') ||
        lower.contains('view') ||
        lower.contains('glob') ||
        lower.contains('list')) {
      return Icons.folder_open;
    }
    if (lower.contains('code') || lower.contains('eval')) {
      return Icons.code;
    }
    return Icons.extension;
  }
}
