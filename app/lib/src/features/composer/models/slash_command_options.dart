import 'package:flutter/foundation.dart';

import 'slash_command_descriptors_generated.dart';

/// Strongly-typed sub-option entry for an enumerated slash command (Stage-2 autocomplete).
@immutable
class SlashCommandOption {
  /// Exact argument token inserted after the slash command (e.g. `auto`, `reasoning`, `read-only`).
  final String value;

  /// Concise plain-English human label (e.g. `Smart Auto-Compress`, `List Bookmarks`).
  final String title;

  /// Concise plain-English description explaining what this option does.
  final String description;

  const SlashCommandOption({
    required this.value,
    required this.title,
    required this.description,
  });

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is SlashCommandOption &&
          other.value == value &&
          other.title == title &&
          other.description == description;

  @override
  int get hashCode => Object.hash(value, title, description);
}

@immutable
class _ScoredSlashOption {
  final SlashCommandOption option;
  final int score;

  const _ScoredSlashOption({
    required this.option,
    required this.score,
  });
}

/// Canonical catalog of interactive Stage-2 sub-options for enumerated slash commands.
///
/// Mode options for `/compact`, `/think`, and `/permissions` are derived directly from
/// the Rust-generated SSOT tables (`GeneratedCompactionModes`, `GeneratedThinkingModes`,
/// `GeneratedSessionModes`) so descriptions never drift from runtime behavior.
abstract final class SlashCommandOptionCatalog {
  static const String _compactPrefix = '/compact ';
  static const String _sessionModeStandardId = 'standard';
  static const String _sessionModeReadOnlyId = 'plan_read_only';
  static const String _sessionModeYoloId = 'yolo';

  static const int _exactMatchScore = 1200;
  static const int _valuePrefixBaseScore = 1000;
  static const int _valueContainsBaseScore = 700;
  static const int _titlePrefixScore = 550;
  static const int _titleContainsScore = 450;
  static const int _descriptionContainsScore = 300;
  static const int _subsequenceScore = 200;

  static const List<SlashCommandOption> _bookmarkOptions = <SlashCommandOption>[
    SlashCommandOption(
      value: 'list',
      title: 'List Bookmarks',
      description: 'Show saved bookmarks',
    ),
    SlashCommandOption(
      value: 'add',
      title: 'Add Bookmark',
      description: 'Save a note that survives compaction',
    ),
    SlashCommandOption(
      value: 'rm',
      title: 'Remove Bookmark',
      description: 'Remove a bookmark',
    ),
    SlashCommandOption(
      value: 'clear',
      title: 'Clear All',
      description: 'Remove all bookmarks',
    ),
  ];

  static const List<SlashCommandOption> _effortOptions = <SlashCommandOption>[
    SlashCommandOption(
      value: 'low',
      title: 'Low Effort',
      description: 'Fastest replies, minimal reasoning',
    ),
    SlashCommandOption(
      value: 'medium',
      title: 'Medium Effort',
      description: 'Balanced speed and depth',
    ),
    SlashCommandOption(
      value: 'high',
      title: 'High Effort',
      description: 'Thorough multi-step reasoning',
    ),
    SlashCommandOption(
      value: 'max',
      title: 'Max Effort',
      description: 'Maximum reasoning depth',
    ),
  ];

  static const List<SlashCommandOption> _planOptions = <SlashCommandOption>[
    SlashCommandOption(
      value: 'on',
      title: 'Enable Plan Mode',
      description: 'Switch to read-only planning',
    ),
    SlashCommandOption(
      value: 'off',
      title: 'Exit Plan Mode',
      description: 'Return to normal editing',
    ),
    SlashCommandOption(
      value: 'approve',
      title: 'Approve Plan',
      description: 'Approve and execute proposed plan',
    ),
  ];

  static const List<SlashCommandOption> _agentOptions = <SlashCommandOption>[
    SlashCommandOption(
      value: 'on',
      title: 'Enable Agent',
      description: 'Enable tool execution',
    ),
    SlashCommandOption(
      value: 'off',
      title: 'Disable Agent',
      description: 'Chat-only without tools',
    ),
  ];

  static const List<SlashCommandOption> _advisorOptions = <SlashCommandOption>[
    SlashCommandOption(
      value: 'status',
      title: 'Advisor Status',
      description: 'Show advisor model status',
    ),
    SlashCommandOption(
      value: 'set',
      title: 'Set Advisor',
      description: 'Choose a higher-tier advisor model',
    ),
    SlashCommandOption(
      value: 'ask',
      title: 'Ask Advisor',
      description: 'Ask the advisor a question',
    ),
    SlashCommandOption(
      value: 'off',
      title: 'Disable Advisor',
      description: 'Disable advisor',
    ),
  ];

  static const List<SlashCommandOption> _exportOptions = <SlashCommandOption>[
    SlashCommandOption(
      value: 'markdown',
      title: 'Markdown',
      description: 'Export chat as Markdown',
    ),
    SlashCommandOption(
      value: 'json',
      title: 'JSON',
      description: 'Export chat as JSON',
    ),
  ];

  static const List<SlashCommandOption> _mcpOptions = <SlashCommandOption>[
    SlashCommandOption(
      value: 'reload',
      title: 'Reload Servers',
      description: 'Reload MCP server configs',
    ),
    SlashCommandOption(
      value: 'tools',
      title: 'List Tools',
      description: 'List available MCP tools',
    ),
  ];

  static const List<SlashCommandOption> _memoryOptions = <SlashCommandOption>[
    SlashCommandOption(
      value: 'list',
      title: 'List Memories',
      description: 'Show saved workspace memory topics',
    ),
    SlashCommandOption(
      value: 'on',
      title: 'Enable Memory',
      description: 'Turn on persistent workspace memory',
    ),
    SlashCommandOption(
      value: 'off',
      title: 'Disable Memory',
      description: 'Pause workspace memory injection',
    ),
    SlashCommandOption(
      value: 'add',
      title: 'Add Memory',
      description: 'Save a new workspace note',
    ),
    SlashCommandOption(
      value: 'remove',
      title: 'Remove Memory',
      description: 'Delete a saved memory entry',
    ),
    SlashCommandOption(
      value: 'search',
      title: 'Search Memory',
      description: 'Find matching workspace memories',
    ),
    SlashCommandOption(
      value: 'condense',
      title: 'Condense Memory',
      description: 'Compact and deduplicate saved memories',
    ),
    SlashCommandOption(
      value: 'clear',
      title: 'Clear Memory',
      description: 'Remove all saved workspace memories',
    ),
  ];

  static const List<SlashCommandOption> _pluginOptions = <SlashCommandOption>[
    SlashCommandOption(
      value: 'list',
      title: 'List Plugins',
      description: 'Show installed plugin bundles',
    ),
    SlashCommandOption(
      value: 'install',
      title: 'Install Plugin',
      description: 'Add a plugin bundle from a path or source',
    ),
    SlashCommandOption(
      value: 'remove',
      title: 'Remove Plugin',
      description: 'Uninstall a loaded plugin bundle',
    ),
    SlashCommandOption(
      value: 'validate',
      title: 'Validate Plugin',
      description: 'Check plugin manifest and permissions',
    ),
  ];

  static const List<SlashCommandOption> _remoteControlOptions =
      <SlashCommandOption>[
    SlashCommandOption(
      value: 'start',
      title: 'Start Pairing',
      description: 'Start mobile or browser remote control pairing',
    ),
    SlashCommandOption(
      value: 'stop',
      title: 'Stop Pairing',
      description: 'Stop the active remote control session',
    ),
    SlashCommandOption(
      value: 'status',
      title: 'Pairing Status',
      description: 'Show current remote control connection status',
    ),
  ];

  static const List<SlashCommandOption> _worktreeOptions = <SlashCommandOption>[
    SlashCommandOption(
      value: 'list',
      title: 'List Worktrees',
      description: 'Show active VCS worktrees',
    ),
    SlashCommandOption(
      value: 'create',
      title: 'Create Worktree',
      description: 'Create an isolated VCS worktree',
    ),
    SlashCommandOption(
      value: 'prune',
      title: 'Prune Worktrees',
      description: 'Clean up stale worktree entries',
    ),
  ];

  static const List<SlashCommandOption> _rewindOptions = <SlashCommandOption>[
    SlashCommandOption(
      value: 'conversation',
      title: 'Conversation Only',
      description: 'Rewind chat messages without touching files',
    ),
    SlashCommandOption(
      value: 'code',
      title: 'Code Only',
      description: 'Restore workspace files without changing chat',
    ),
    SlashCommandOption(
      value: 'both',
      title: 'Conversation & Code',
      description: 'Rewind both chat messages and workspace files',
    ),
    SlashCommandOption(
      value: 'summarize',
      title: 'Summarize Range',
      description: 'Condense rewound turns into a summary',
    ),
  ];

  static List<SlashCommandOption> _buildCompactionOptions() {
    return List<SlashCommandOption>.unmodifiable(
      GeneratedCompactionModes.all
          .map((CanonicalCompactionModeDescriptor desc) {
        final String rawCmd = desc.slashCommand.trim();
        final String argValue = rawCmd.startsWith(_compactPrefix)
            ? rawCmd.substring(_compactPrefix.length).trim()
            : rawCmd.split(' ').last.trim();
        return SlashCommandOption(
          value: argValue,
          title: desc.title,
          description: desc.description,
        );
      }),
    );
  }

  static List<SlashCommandOption> _buildThinkingOptions() {
    return List<SlashCommandOption>.unmodifiable(
      GeneratedThinkingModes.all.map((CanonicalThinkingModeDescriptor desc) {
        return SlashCommandOption(
          value: desc.id,
          title: desc.title,
          description: desc.description,
        );
      }),
    );
  }

  static CanonicalSessionModeDescriptor _requireSessionMode(String id) {
    return GeneratedSessionModes.all.firstWhere(
      (CanonicalSessionModeDescriptor d) => d.id == id,
    );
  }

  static List<SlashCommandOption> _buildPermissionsOptions() {
    final CanonicalSessionModeDescriptor standard =
        _requireSessionMode(_sessionModeStandardId);
    final CanonicalSessionModeDescriptor readOnly =
        _requireSessionMode(_sessionModeReadOnlyId);
    final CanonicalSessionModeDescriptor yolo =
        _requireSessionMode(_sessionModeYoloId);
    return List<SlashCommandOption>.unmodifiable(<SlashCommandOption>[
      SlashCommandOption(
        value: 'standard',
        title: standard.title,
        description: standard.description,
      ),
      SlashCommandOption(
        value: 'read-only',
        title: 'Read-Only',
        description: readOnly.description,
      ),
      SlashCommandOption(
        value: 'auto',
        title: 'Auto-Approve',
        description: yolo.description,
      ),
    ]);
  }

  static final Map<SlashCommandKind, List<SlashCommandOption>> _optionsByKind =
      Map<SlashCommandKind, List<SlashCommandOption>>.unmodifiable(
    <SlashCommandKind, List<SlashCommandOption>>{
      SlashCommandKind.compact: _buildCompactionOptions(),
      SlashCommandKind.think: _buildThinkingOptions(),
      SlashCommandKind.permissions: _buildPermissionsOptions(),
      SlashCommandKind.bookmark: _bookmarkOptions,
      SlashCommandKind.effort: _effortOptions,
      SlashCommandKind.plan: _planOptions,
      SlashCommandKind.agent: _agentOptions,
      SlashCommandKind.advisor: _advisorOptions,
      SlashCommandKind.export: _exportOptions,
      SlashCommandKind.mcp: _mcpOptions,
      SlashCommandKind.memory: _memoryOptions,
      SlashCommandKind.plugin: _pluginOptions,
      SlashCommandKind.remoteControl: _remoteControlOptions,
      SlashCommandKind.worktree: _worktreeOptions,
      SlashCommandKind.rewind: _rewindOptions,
    },
  );

  /// Returns `true` when [command] (e.g. `"/compact"` or `"compact"`) has
  /// interactive Stage-2 sub-options.
  static bool hasOptionsFor(String command) {
    final SlashCommandKind kind = SlashCommandKind.fromCommand(command);
    return _optionsByKind.containsKey(kind);
  }

  /// Returns the canonical Stage-2 sub-options for [command], or an empty list.
  static List<SlashCommandOption> optionsFor(String command) {
    final SlashCommandKind kind = SlashCommandKind.fromCommand(command);
    return _optionsByKind[kind] ?? const <SlashCommandOption>[];
  }

  /// Filters and ranks Stage-2 options for [command] against [query].
  ///
  /// When [query] is empty, returns all options in canonical order.
  static List<SlashCommandOption> filterOptions(
    String command,
    String query,
  ) {
    final List<SlashCommandOption> options = optionsFor(command);
    if (options.isEmpty) return const <SlashCommandOption>[];
    final String q = query.trim().toLowerCase();
    if (q.isEmpty) return options;

    final List<_ScoredSlashOption> scored = <_ScoredSlashOption>[];
    for (final SlashCommandOption option in options) {
      final String valueLower = option.value.toLowerCase();
      final String titleLower = option.title.toLowerCase();
      final String descLower = option.description.toLowerCase();
      int score = 0;
      if (valueLower == q) {
        score = _exactMatchScore;
      } else if (valueLower.startsWith(q)) {
        score = _valuePrefixBaseScore - valueLower.length;
      } else if (valueLower.contains(q)) {
        score = _valueContainsBaseScore - valueLower.length;
      } else if (titleLower.startsWith(q)) {
        score = _titlePrefixScore;
      } else if (titleLower.contains(q)) {
        score = _titleContainsScore;
      } else if (descLower.contains(q)) {
        score = _descriptionContainsScore;
      } else if (_isSubsequence(valueLower, q)) {
        score = _subsequenceScore;
      }
      if (score > 0) {
        scored.add(_ScoredSlashOption(option: option, score: score));
      }
    }
    scored.sort(
      (_ScoredSlashOption a, _ScoredSlashOption b) =>
          b.score.compareTo(a.score),
    );
    return scored
        .map((_ScoredSlashOption entry) => entry.option)
        .toList(growable: false);
  }

  static bool _isSubsequence(String haystack, String needle) {
    int idx = 0;
    for (int i = 0; i < haystack.length && idx < needle.length; i++) {
      if (haystack.codeUnitAt(i) == needle.codeUnitAt(idx)) {
        idx++;
      }
    }
    return idx == needle.length;
  }
}
