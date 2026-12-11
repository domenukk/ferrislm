import 'dart:convert';

import 'package:flutter/material.dart';

import '../../../core/constants/string_constants.dart';
import 'slash_command_descriptors_generated.dart';
import 'slash_command_options.dart';

/// Available interactive slash command definition sourced directly from Rust SSOT
/// (`flm_agent::commands::ALL_SLASH_COMMAND_NAMES`, `ALL_SLASH_COMMAND_DESCRIPTORS`,
/// and `ChatApp::runtime_slash_command_descriptors`).
class SlashCommand {
  static const String _pipeSeparator = '|';
  static const Set<String> _genericArgPlaceholders = <String>{
    '[args]',
    '<args>',
    'args',
    '[subcommand]',
    '<subcommand>',
    'subcommand',
    '[arguments]',
    '<arguments>',
    'arguments',
  };

  final String command;
  final String description;
  final String usage;
  final String category;
  final IconData icon;
  final bool isDestructive;
  final String source;

  /// Precomputed lowercase command string (e.g. `/model`).
  final String commandLower;

  /// Precomputed command name without leading `/` (e.g. `model`).
  final String itemKeyName;

  /// Precomputed argument signature suffix from [usage] (e.g. `<id>`).
  ///
  /// Retained verbatim for `ComposerInlineTokenizer` argument-expectation checks.
  final String argSignature;

  /// Whether selecting this command opens interactive Stage-2 sub-options.
  final bool hasSubOptions;

  /// Clean, user-facing argument hint for command rows, omitting raw pipe-BNF
  /// enumerations (`[a|b|c]`) and generic `[args]`/`[subcommand]` placeholders.
  final String displayArgHint;

  /// Precomputed lowercase concatenation of command, description, usage, and category for zero-allocation filtering.
  final String searchBlob;

  SlashCommand({
    required this.command,
    required this.description,
    required this.icon,
    this.usage = '',
    this.category = 'General',
    this.isDestructive = false,
    this.source = 'builtin',
  })  : commandLower = command.toLowerCase(),
        itemKeyName = command.startsWith('/') ? command.substring(1) : command,
        argSignature = _extractArgSignature(usage, command),
        hasSubOptions = SlashCommandOptionCatalog.hasOptionsFor(command),
        displayArgHint = _resolveDisplayArgHint(
          _extractArgSignature(usage, command),
          SlashCommandOptionCatalog.hasOptionsFor(command),
        ),
        searchBlob =
            '${command.startsWith('/') ? command.substring(1).toLowerCase() : command.toLowerCase()} '
                '${description.toLowerCase()} '
                '${usage.toLowerCase()} '
                '${category.toLowerCase()}';

  static String _extractArgSignature(String usage, String command) {
    if (usage.startsWith(command) && usage.length > command.length) {
      return usage.substring(command.length).trim();
    }
    return '';
  }

  static String _resolveDisplayArgHint(
    String rawArgSignature,
    bool hasSubOptions,
  ) {
    if (hasSubOptions) return '';
    final String trimmed = rawArgSignature.trim();
    if (trimmed.isEmpty) return '';
    if (trimmed.contains(_pipeSeparator)) return '';
    if (_genericArgPlaceholders.contains(trimmed.toLowerCase())) return '';
    return trimmed;
  }

  /// Concise category name suitable for compact badges without truncation.
  String get compactCategory => switch (category) {
        'Agent & Swarm' => 'Agent',
        'Automation' => 'Auto',
        'Development' => 'Dev',
        'Diagnostics' => 'Diag',
        'History & Context' => 'History',
        'Model & Runtime' => 'Model',
        'Nerd Stats' => 'Stats',
        'Security & Permissions' => 'Security',
        _ => category,
      };

  /// Factory creating a [SlashCommand] from the Rust-generated SSOT descriptor.
  factory SlashCommand.fromDescriptor(CanonicalSlashCommandDescriptor desc) {
    return SlashCommand(
      command: desc.name,
      description: desc.description,
      usage: desc.usage,
      category: desc.category,
      icon: resolveIcon(desc.icon),
      isDestructive: desc.isDestructive,
    );
  }

  /// Factory creating a [SlashCommand] from a runtime descriptor JSON map
  /// emitted by `ChatApp::runtime_slash_command_descriptors` (`L78.A.1`, `L79.A.2`).
  factory SlashCommand.fromRuntimeJson(Map<String, dynamic> json) {
    final String rawName =
        (json['name'] as String? ?? json['command'] as String? ?? '').trim();
    final String cmd = rawName.startsWith('/') ? rawName : '/$rawName';
    return SlashCommand(
      command: cmd,
      description: (json['description'] as String? ?? '').trim(),
      usage: (json['usage'] as String? ?? cmd).trim(),
      category: (json['category'] as String? ?? 'Skills').trim(),
      icon: resolveIcon((json['icon'] as String? ?? 'terminal').trim()),
      isDestructive: json['is_destructive'] as bool? ?? false,
      source: (json['source'] as String? ?? 'builtin').trim(),
    );
  }

  /// Merges dynamic runtime descriptors JSON (`getSlashCommandDescriptorsJson`) with
  /// [defaultCommands] while preserving pinned ordering and eliminating duplicates.
  static List<SlashCommand> mergeRuntimeCatalogJson(String jsonStr) {
    if (jsonStr.trim().isEmpty) return defaultCommands;
    try {
      final Object? decoded = jsonDecode(jsonStr);
      if (decoded is! List<dynamic>) return defaultCommands;
      final List<SlashCommand> merged = List<SlashCommand>.of(defaultCommands);
      final Set<String> seen =
          merged.map((SlashCommand c) => c.command.toLowerCase()).toSet();
      for (final Object? item in decoded) {
        if (item is Map<String, dynamic>) {
          final SlashCommand parsed = SlashCommand.fromRuntimeJson(item);
          if (parsed.command.length > 1 &&
              seen.add(parsed.command.toLowerCase())) {
            merged.add(parsed);
          }
        }
      }
      return List<SlashCommand>.unmodifiable(merged);
    } on FormatException catch (err, stackTrace) {
      debugPrint(
        '[SlashCommand] Failed decoding runtime slash commands JSON: $err\n$stackTrace',
      );
      return defaultCommands;
    }
  }

  /// Resolves an icon name from the Rust backend SSOT to Flutter Material [IconData].
  static IconData resolveIcon(String icon) => switch (icon) {
        'memory' => Icons.memory_outlined,
        'tune' => Icons.tune_outlined,
        'delete_sweep' => Icons.delete_sweep_outlined,
        'help' => Icons.help_outline,
        'psychology' => Icons.psychology_outlined,
        'smart_toy' => Icons.smart_toy_outlined,
        'hub' => Icons.hub_outlined,
        'link' => Icons.link_outlined,
        'bookmark' => Icons.bookmark_outline,
        'fork_right' => Icons.fork_right_outlined,
        'chat_bubble_outline' => Icons.chat_bubble_outline,
        'compress' => Icons.compress_outlined,
        'account_tree' => Icons.account_tree_outlined,
        'payments' => Icons.payments_outlined,
        'difference' => Icons.difference_outlined,
        'medical_services' => Icons.medical_services_outlined,
        'healing' => Icons.healing_outlined,
        'exit_to_app' => Icons.exit_to_app_outlined,
        'flag' => Icons.flag_outlined,
        'integration_instructions' => Icons.integration_instructions_outlined,
        'add_comment' => Icons.add_comment_outlined,
        'checklist' => Icons.checklist_outlined,
        'terminal' => Icons.terminal_outlined,
        'cloud_queue' => Icons.cloud_queue_outlined,
        'rate_review' => Icons.rate_review_outlined,
        'schedule' => Icons.schedule_outlined,
        'security' => Icons.security_outlined,
        'view_sidebar' => Icons.view_sidebar_outlined,
        'auto_fix_high' => Icons.auto_fix_high_outlined,
        'analytics' => Icons.analytics_outlined,
        'navigation' => Icons.navigation_outlined,
        'lightbulb' => Icons.lightbulb_outline,
        'build' => Icons.build_outlined,
        'undo' => Icons.undo_outlined,
        'fact_check' => Icons.fact_check_outlined,
        'construction' => Icons.construction_outlined,
        'verified' => Icons.verified_outlined,
        _ => Icons.terminal_outlined,
      };

  static const List<String> _pinnedCommandNames = <String>[
    '/model',
    '/preset',
    '/clear',
    '/help',
  ];

  /// Canonical list of supported slash commands matching the Rust backend SSOT,
  /// with primary session commands presented first for top-level discovery.
  static final List<SlashCommand> defaultCommands = () {
    final all = GeneratedSlashCommands.all
        .map(SlashCommand.fromDescriptor)
        .toList(growable: false);
    final pinned = <SlashCommand>[];
    final rest = <SlashCommand>[];
    for (final p in _pinnedCommandNames) {
      final found = all.where((c) => c.command == p).firstOrNull;
      if (found != null) {
        pinned.add(found);
      }
    }
    for (final c in all) {
      if (!_pinnedCommandNames.contains(c.command)) {
        rest.add(c);
      }
    }
    return List<SlashCommand>.unmodifiable([...pinned, ...rest]);
  }();

  /// Precomputed sorted category list for [defaultCommands].
  static final List<String> defaultCategories =
      _computeCategories(defaultCommands);

  /// Eagerly initializes [defaultCommands] and [defaultCategories] in both debug and release builds.
  static int warmUp() => defaultCommands.length + defaultCategories.length;

  /// Extracts sorted category labels for [commands], returning [defaultCategories] in O(1) when identical.
  static List<String> extractCategories(List<SlashCommand> commands) {
    if (identical(commands, defaultCommands)) {
      return defaultCategories;
    }
    return _computeCategories(commands);
  }

  static List<String> _computeCategories(List<SlashCommand> commands) {
    final Set<String> categories = <String>{};
    for (final cmd in commands) {
      if (cmd.category.isNotEmpty) {
        categories.add(cmd.category);
      }
    }
    final List<String> sorted = categories.toList()..sort();
    return List<String>.unmodifiable(<String>[
      StudioAndAttachmentStrings.categoryAll,
      ...sorted,
    ]);
  }
}
