import 'dart:convert';
import 'package:flutter/material.dart';

import '../models/tool_execution.dart';

enum ToolStepCategory {
  all('All', Icons.layers_outlined),
  explored('Files Read', Icons.folder_open_outlined),
  edited('Files Edited', Icons.edit_note_outlined),
  scripts('Scripts & Cmds', Icons.terminal_outlined),
  other('Other Tools', Icons.build_outlined);

  final String label;
  final IconData icon;
  const ToolStepCategory(this.label, this.icon);
}

class ParsedToolActivity {
  final ToolExecution tool;
  final ToolStepCategory category;
  final String targetSummary;

  const ParsedToolActivity({
    required this.tool,
    required this.category,
    required this.targetSummary,
  });

  static const String _jsonObjectPrefix = '\x7B';

  static Map<String, dynamic>? _parseArgsMap(String rawArgs) {
    if (!rawArgs.trim().startsWith(_jsonObjectPrefix)) {
      return null;
    }
    try {
      final decoded = jsonDecode(rawArgs);
      if (decoded is Map<String, dynamic>) {
        return decoded;
      }
    } on FormatException catch (err, stackTrace) {
      debugPrint('[ParsedToolActivity] JSON parse fallback: $err\n$stackTrace');
    }
    return null;
  }

  static String? _extractFirstKey(
    Map<String, dynamic>? argsMap,
    List<String> keys,
  ) {
    if (argsMap == null) return null;
    for (final key in keys) {
      final val = argsMap[key];
      if (val is String && val.trim().isNotEmpty) {
        return val.trim();
      }
    }
    return null;
  }

  static String? _extractFirstPathFromList(
    Map<String, dynamic>? argsMap,
    String key,
  ) {
    if (argsMap == null) return null;
    final val = argsMap[key];
    if (val is List) {
      final nonEmpty = val
          .whereType<String>()
          .map((s) => s.trim())
          .where((s) => s.isNotEmpty)
          .toList();
      if (nonEmpty.isNotEmpty) {
        return nonEmpty.first;
      }
    }
    return null;
  }

  static String _shortenPath(String raw) {
    final normalized = raw.replaceAll('\\', '/');
    final parts = normalized.split('/').where((p) => p.isNotEmpty).toList();
    if (parts.isEmpty) return normalized;
    if (parts.length <= 2) return parts.join('/');
    return '${parts[parts.length - 2]}/${parts.last}';
  }

  static bool _isScriptTool(String lower) {
    return lower.contains('shell') ||
        lower.contains('command') ||
        lower.contains('cmd') ||
        lower.contains('bash') ||
        lower.contains('exec') ||
        lower.contains('terminal') ||
        lower.contains('python') ||
        lower.contains('script') ||
        lower == 'repl' ||
        lower.endsWith('_repl') ||
        lower.contains('monty');
  }

  static bool _isEditTool(String lower) {
    return lower.contains('write') ||
        lower.contains('edit') ||
        lower.contains('replace') ||
        lower.contains('patch') ||
        lower.contains('create') ||
        lower.contains('notebook');
  }

  static bool _isExploreTool(String lower) {
    return lower.contains('read') ||
        lower.contains('view') ||
        lower.contains('grep') ||
        lower.contains('search') ||
        lower.contains('find') ||
        lower.contains('list') ||
        lower.contains('glob') ||
        lower.contains('cat') ||
        lower.contains('ls');
  }

  static ParsedToolActivity? _tryClassifyVcsTool(
    ToolExecution tool,
    String lower,
    Map<String, dynamic>? argsMap,
  ) {
    if (lower == 'vcs_restore' || lower == 'vcs_clone') {
      final path = _extractFirstKey(argsMap, const <String>[
            'path',
            'destination',
            'url',
            'repo_path',
          ]) ??
          _extractFirstPathFromList(argsMap, 'paths');
      return ParsedToolActivity(
        tool: tool,
        category: ToolStepCategory.edited,
        targetSummary:
            path != null ? '${tool.name}: ${_shortenPath(path)}' : tool.name,
      );
    }
    if (lower == 'vcs_status' ||
        lower == 'vcs_diff' ||
        lower == 'vcs_log' ||
        lower == 'vcs_blame') {
      final path = _extractFirstKey(argsMap, const <String>[
        'path',
        'file_path',
        'commit_id',
        'repo_path',
      ]);
      return ParsedToolActivity(
        tool: tool,
        category: ToolStepCategory.explored,
        targetSummary: path != null && path != '.'
            ? '${tool.name}: ${_shortenPath(path)}'
            : tool.name,
      );
    }
    return null;
  }

  static ParsedToolActivity classifyTool(ToolExecution tool) {
    final lower = tool.name.toLowerCase();
    final argsMap = _parseArgsMap(tool.rawArgs);
    final vcsActivity = _tryClassifyVcsTool(tool, lower, argsMap);
    if (vcsActivity != null) {
      return vcsActivity;
    }

    if (_isScriptTool(lower)) {
      final cmd = _extractFirstKey(argsMap, const <String>[
            'cmd',
            'CommandLine',
            'command',
            'script',
            'code',
            'source',
          ]) ??
          tool.rawArgs.trim();
      final compactCmd = cmd.split('\n').first.trim();
      return ParsedToolActivity(
        tool: tool,
        category: ToolStepCategory.scripts,
        targetSummary: compactCmd.isEmpty ? tool.name : compactCmd,
      );
    }

    if (_isEditTool(lower)) {
      final path = _extractFirstKey(argsMap, const <String>[
        'path',
        'target',
        'TargetFile',
        'AbsolutePath',
        'file_path',
        'NotebookPath',
      ]);
      return ParsedToolActivity(
        tool: tool,
        category: ToolStepCategory.edited,
        targetSummary: path != null ? _shortenPath(path) : tool.name,
      );
    }

    if (lower.contains('webview') || lower.contains('browser')) {
      final action =
          _extractFirstKey(argsMap, const <String>['action', 'url', 'Url']);
      return ParsedToolActivity(
        tool: tool,
        category: ToolStepCategory.other,
        targetSummary: action != null ? '${tool.name} ($action)' : tool.name,
      );
    }

    if (_isExploreTool(lower)) {
      final target = _extractFirstKey(argsMap, const <String>[
        'path',
        'AbsolutePath',
        'file_path',
        'SearchPath',
        'DirectoryPath',
        'SearchDirectory',
        'query',
        'Query',
        'Pattern',
        'Url',
      ]);
      return ParsedToolActivity(
        tool: tool,
        category: ToolStepCategory.explored,
        targetSummary: target != null ? _shortenPath(target) : tool.name,
      );
    }

    return ParsedToolActivity(
      tool: tool,
      category: ToolStepCategory.other,
      targetSummary: tool.name,
    );
  }
}
