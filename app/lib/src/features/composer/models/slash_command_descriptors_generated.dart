// GENERATED CODE - DO NOT MODIFY BY HAND.
// Source of truth:
//   - crates/flm-agent/src/parsing/commands/mod.rs (define_slash_commands!, ALL_THINKING_MODE_DESCRIPTORS)
//   - crates/flm-agent/src/context/budget.rs (ALL_COMPACTION_MODE_DESCRIPTORS)
//   - crates/flm-config/src/schema/mod.rs (ALL_SESSION_MODE_DESCRIPTORS)
//   - crates/flm-agent/src/names.rs (ALL_BUILTIN_TOOL_DESCRIPTORS)
// Regenerate with: python3 scripts/gen_slash_commands.py
// Checked in CI by: python3 scripts/check_generated.py
import 'package:flutter/foundation.dart';

export 'builtin_tool_descriptors_generated.dart';

/// Strongly-typed canonical slash command descriptor mirrored from Rust SSOT.
@immutable
class CanonicalSlashCommandDescriptor {
  final String name;
  final String description;
  final String usage;
  final String icon;
  final String category;
  final bool isDestructive;

  const CanonicalSlashCommandDescriptor({
    required this.name,
    required this.description,
    required this.usage,
    required this.icon,
    required this.category,
    required this.isDestructive,
  });

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is CanonicalSlashCommandDescriptor &&
          other.name == name &&
          other.description == description &&
          other.usage == usage &&
          other.icon == icon &&
          other.category == category &&
          other.isDestructive == isDestructive);

  @override
  int get hashCode => Object.hash(
        name,
        description,
        usage,
        icon,
        category,
        isDestructive,
      );
}

/// Canonical enum of all slash command kinds generated from Rust SSOT.
enum SlashCommandKind {
  advisor,
  agent,
  agents,
  approve,
  attach,
  batch,
  bookmark,
  branch,
  btw,
  cancel,
  clear,
  compact,
  context,
  copy,
  cost,
  createSkill,
  diff,
  doctor,
  effort,
  exit,
  export,
  fewerPermissionPrompts,
  files,
  fork,
  goal,
  grant,
  help,
  init,
  insights,
  ledger,
  loop,
  mcp,
  memory,
  model,
  newConv,
  permissions,
  plan,
  plugin,
  preset,
  prompts,
  ps,
  recap,
  recover,
  redo,
  reloadSkills,
  remote,
  remoteControl,
  retro,
  review,
  rewind,
  schedule,
  securityReview,
  side,
  simplify,
  skillDoctor,
  skills,
  stats,
  steer,
  stop,
  think,
  tools,
  undo,
  verify,
  worktree,
  userSkill;

  /// Resolves [cmd] (e.g. `"/advisor"` or `"advisor"`) to its corresponding [SlashCommandKind].
  static SlashCommandKind fromCommand(String cmd) {
    final clean = cmd.trim().toLowerCase().replaceAll(RegExp(r'^/+'), '');
    return switch (clean) {
      'advisor' => SlashCommandKind.advisor,
      'agent' => SlashCommandKind.agent,
      'agents' => SlashCommandKind.agents,
      'approve' => SlashCommandKind.approve,
      'attach' => SlashCommandKind.attach,
      'batch' => SlashCommandKind.batch,
      'bookmark' => SlashCommandKind.bookmark,
      'branch' => SlashCommandKind.branch,
      'btw' => SlashCommandKind.btw,
      'cancel' => SlashCommandKind.cancel,
      'clear' => SlashCommandKind.clear,
      'compact' => SlashCommandKind.compact,
      'context' => SlashCommandKind.context,
      'copy' => SlashCommandKind.copy,
      'cost' => SlashCommandKind.cost,
      'create-skill' => SlashCommandKind.createSkill,
      'diff' => SlashCommandKind.diff,
      'doctor' => SlashCommandKind.doctor,
      'effort' => SlashCommandKind.effort,
      'exit' => SlashCommandKind.exit,
      'export' => SlashCommandKind.export,
      'fewer-permission-prompts' => SlashCommandKind.fewerPermissionPrompts,
      'files' => SlashCommandKind.files,
      'fork' => SlashCommandKind.fork,
      'goal' => SlashCommandKind.goal,
      'grant' => SlashCommandKind.grant,
      'help' => SlashCommandKind.help,
      'init' => SlashCommandKind.init,
      'insights' => SlashCommandKind.insights,
      'ledger' => SlashCommandKind.ledger,
      'loop' => SlashCommandKind.loop,
      'mcp' => SlashCommandKind.mcp,
      'memory' => SlashCommandKind.memory,
      'model' => SlashCommandKind.model,
      'new' => SlashCommandKind.newConv,
      'permissions' => SlashCommandKind.permissions,
      'plan' => SlashCommandKind.plan,
      'plugin' => SlashCommandKind.plugin,
      'preset' => SlashCommandKind.preset,
      'prompts' => SlashCommandKind.prompts,
      'ps' => SlashCommandKind.ps,
      'recap' => SlashCommandKind.recap,
      'recover' => SlashCommandKind.recover,
      'redo' => SlashCommandKind.redo,
      'reload-skills' => SlashCommandKind.reloadSkills,
      'remote' => SlashCommandKind.remote,
      'remote-control' => SlashCommandKind.remoteControl,
      'retro' => SlashCommandKind.retro,
      'review' => SlashCommandKind.review,
      'rewind' => SlashCommandKind.rewind,
      'schedule' => SlashCommandKind.schedule,
      'security-review' => SlashCommandKind.securityReview,
      'side' => SlashCommandKind.side,
      'simplify' => SlashCommandKind.simplify,
      'skill-doctor' => SlashCommandKind.skillDoctor,
      'skills' => SlashCommandKind.skills,
      'stats' => SlashCommandKind.stats,
      'steer' => SlashCommandKind.steer,
      'stop' => SlashCommandKind.stop,
      'think' => SlashCommandKind.think,
      'tools' => SlashCommandKind.tools,
      'undo' => SlashCommandKind.undo,
      'verify' => SlashCommandKind.verify,
      'worktree' => SlashCommandKind.worktree,
      _ => SlashCommandKind.userSkill,
    };
  }
}

/// Canonical table of slash commands generated from Rust backend SSOT.
abstract final class GeneratedSlashCommands {
  static const List<CanonicalSlashCommandDescriptor> all =
      <CanonicalSlashCommandDescriptor>[
    CanonicalSlashCommandDescriptor(
      name: '/advisor',
      description: 'Configure or consult higher-tier advisor model',
      usage: '/advisor [status|set|ask|off]',
      icon: 'psychology',
      category: 'Agent & Swarm',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/agent',
      description: 'Enable or disable agent tool execution mode',
      usage: '/agent [on|off]',
      icon: 'smart_toy',
      category: 'Agent & Swarm',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/agents',
      description: 'List active background runs and worker status',
      usage: '/agents',
      icon: 'hub',
      category: 'Agent & Swarm',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/approve',
      description: 'Approve and retry the most recently denied tool call once',
      usage: '/approve',
      icon: 'check_circle',
      category: 'Security & Permissions',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/attach',
      description: 'Attach to an active background run',
      usage: '/attach <id>',
      icon: 'link',
      category: 'Agent & Swarm',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/batch',
      description:
          'Decompose and execute a parallel worktree batch instruction',
      usage: '/batch <instruction>',
      icon: 'account_tree',
      category: 'Agent & Swarm',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/bookmark',
      description: 'Manage compaction-surviving bookmarks',
      usage: '/bookmark [list|add|rm|clear]',
      icon: 'bookmark',
      category: 'History & Context',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/branch',
      description: 'Create or switch to a named conversation branch',
      usage: '/branch [name]',
      icon: 'fork_right',
      category: 'History & Context',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/btw',
      description: 'Quick side question without affecting chat history',
      usage: '/btw <question>',
      icon: 'help_outline',
      category: 'History & Context',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/cancel',
      description: 'Cancel an active background run',
      usage: '/cancel <run_id>',
      icon: 'cancel',
      category: 'Agent & Swarm',
      isDestructive: true,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/clear',
      description: 'Reset conversation messages while preserving root',
      usage: '/clear',
      icon: 'delete_sweep',
      category: 'History & Context',
      isDestructive: true,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/compact',
      description: 'Compact conversation history to conserve context budget',
      usage: '/compact [auto|reasoning|tools|summarize]',
      icon: 'compress',
      category: 'History & Context',
      isDestructive: true,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/context',
      description: 'Inspect context window usage',
      usage: '/context [subcommand]',
      icon: 'pie_chart',
      category: 'Nerd Stats',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/copy',
      description:
          'Copy the latest or N-th assistant response to clipboard buffer',
      usage: '/copy [index]',
      icon: 'content_copy',
      category: 'History & Context',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/cost',
      description: 'Display itemized worker and advisor token cost breakdown',
      usage: '/cost',
      icon: 'attach_money',
      category: 'Nerd Stats',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/create-skill',
      description: 'Scaffold a new SKILL.md pack in .flm/skills/',
      usage: '/create-skill <name> [description]',
      icon: 'auto_fix_high',
      category: 'Skills',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/diff',
      description: 'Display workspace git diff',
      usage: '/diff [path]',
      icon: 'difference',
      category: 'Development',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/doctor',
      description: 'Run diagnostics on backend, GPU, storage, and workspace',
      usage: '/doctor [--deep]',
      icon: 'medical_services',
      category: 'Diagnostics',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/effort',
      description:
          'Set unified reasoning effort level (low, medium, high, max)',
      usage: '/effort [low|medium|high|max]',
      icon: 'speed',
      category: 'Model & Runtime',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/exit',
      description: 'Exit the interactive session',
      usage: '/exit',
      icon: 'exit_to_app',
      category: 'Session',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/export',
      description: 'Export conversation trajectory as Markdown or JSON',
      usage: '/export [markdown|json] [filename]',
      icon: 'download',
      category: 'History & Context',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/fewer-permission-prompts',
      description: 'Save approved read-only commands to allowlist',
      usage: '/fewer-permission-prompts',
      icon: 'auto_awesome',
      category: 'Security & Permissions',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/files',
      description: 'List workspace files accessed in the active session',
      usage: '/files [filter]',
      icon: 'folder_open',
      category: 'Session',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/fork',
      description: 'Clone conversation into an independent background session',
      usage: '/fork [prompt]',
      icon: 'call_split',
      category: 'History & Context',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/goal',
      description: 'Configure autonomous goal and budget conditions',
      usage: '/goal <description>',
      icon: 'flag',
      category: 'Agent & Swarm',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/grant',
      description:
          'Grant additional token and turn budget to an active background run',
      usage: '/grant <run_id> [extra_tokens]',
      icon: 'generating_tokens',
      category: 'Agent & Swarm',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/help',
      description: 'Display help documentation and slash command list',
      usage: '/help',
      icon: 'help',
      category: 'Session',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/init',
      description: 'Scan workspace and initialize project memory instructions',
      usage: '/init',
      icon: 'folder_special',
      category: 'Development',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/insights',
      description:
          'Analyze session trajectories for workflow patterns and friction hotspots',
      usage: '/insights [--html]',
      icon: 'insights',
      category: 'Nerd Stats',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/ledger',
      description: 'Display workspace file provenance and access ledger',
      usage: '/ledger [filter]',
      icon: 'receipt_long',
      category: 'Session',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/loop',
      description:
          'Run a lightweight recurring prompt at a fixed interval (e.g. /loop 5m run tests)',
      usage: '/loop <interval> <prompt> | list | stop',
      icon: 'repeat',
      category: 'Automation',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/mcp',
      description: 'List configured MCP server bridges and tools',
      usage: '/mcp [reload|tools]',
      icon: 'extension',
      category: 'Agent & Swarm',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/memory',
      description:
          'Inspect, toggle, search, or condense persistent workspace memory topics',
      usage: '/memory [list|on|off|add|remove|search|condense|clear] [args]',
      icon: 'psychology_alt',
      category: 'History & Context',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/model',
      description: 'Switch active inference model or inspect active checkpoint',
      usage: '/model [name]',
      icon: 'memory',
      category: 'Model & Runtime',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/new',
      description: 'Start a fresh conversation session',
      usage: '/new',
      icon: 'add',
      category: 'Session',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/permissions',
      description: 'Inspect or switch active session permission profile',
      usage: '/permissions [read-only|standard|auto]',
      icon: 'admin_panel_settings',
      category: 'Security & Permissions',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/plan',
      description: 'Toggle read-only plan mode or approve proposed plan',
      usage: '/plan [on|off|approve]',
      icon: 'assignment',
      category: 'Agent & Swarm',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/plugin',
      description: 'List, install, validate, or remove plugin bundles',
      usage: '/plugin [list|install|remove|validate] [target]',
      icon: 'extension',
      category: 'Skills',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/preset',
      description: 'Apply a system prompt or configuration preset',
      usage: '/preset [name]',
      icon: 'tune',
      category: 'Model & Runtime',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/prompts',
      description: 'List human prompt anchors with Prompt #N badges',
      usage: '/prompts',
      icon: 'chat',
      category: 'History & Context',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/ps',
      description: 'List active background tasks and 3-line log tails',
      usage: '/ps',
      icon: 'terminal',
      category: 'Diagnostics',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/recap',
      description:
          'Show a concise return-to-session summary of recent objectives and touched files',
      usage: '/recap',
      icon: 'summarize',
      category: 'History & Context',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/recover',
      description:
          'Scan and recover corrupted trajectories, ledgers, configs, and .flmstate files',
      usage: '/recover [path]',
      icon: 'healing',
      category: 'Diagnostics',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/redo',
      description: 'Re-apply the most recently undone turn',
      usage: '/redo',
      icon: 'redo',
      category: 'Session',
      isDestructive: true,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/reload-skills',
      description:
          'Rescan workspace and user skill directories without restarting',
      usage: '/reload-skills',
      icon: 'sync',
      category: 'Skills',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/remote',
      description: 'Configure remote inference server URL',
      usage: '/remote <url>',
      icon: 'cloud',
      category: 'Model & Runtime',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/remote-control',
      description:
          'Start, inspect, or stop mobile/browser Remote Control pairing',
      usage: '/remote-control [start|stop|status]',
      icon: 'phonelink',
      category: 'Session',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/retro',
      description:
          'Distill durable session lessons into persistent rules and memory',
      usage: '/retro',
      icon: 'psychology_alt',
      category: 'History & Context',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/review',
      description: 'Run automated AI code review on workspace diff',
      usage: '/review [scope] [--fix]',
      icon: 'rate_review',
      category: 'Development',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/rewind',
      description:
          'Rewind N turns across conversation, code, both, or summarize range',
      usage: '/rewind [N] [conversation|code|both|summarize]',
      icon: 'history',
      category: 'History & Context',
      isDestructive: true,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/schedule',
      description: 'Schedule a recurring background cron task',
      usage: '/schedule <cron> <prompt>',
      icon: 'schedule',
      category: 'Automation',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/security-review',
      description: 'Audit branch diff for security invariants',
      usage: '/security-review [base_ref]',
      icon: 'security',
      category: 'Development',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/side',
      description: 'Open a linked child side thread',
      usage: '/side [prompt]',
      icon: 'vertical_split',
      category: 'History & Context',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/simplify',
      description: 'Run multi-subagent code simplification review',
      usage: '/simplify [target]',
      icon: 'auto_fix_high',
      category: 'Development',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/skill-doctor',
      description:
          'Audit loaded skills for token footprint, duplicates, and consent',
      usage: '/skill-doctor',
      icon: 'troubleshoot',
      category: 'Skills',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/skills',
      description:
          'List discovered workspace and user skills with token footprints',
      usage: '/skills',
      icon: 'auto_fix_high',
      category: 'Skills',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/stats',
      description:
          'Display conversation tokens, duration, and performance stats',
      usage: '/stats',
      icon: 'insights',
      category: 'Nerd Stats',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/steer',
      description: 'Send a mid-turn steering directive to a running agent',
      usage: '/steer <id> <directive>',
      icon: 'navigation',
      category: 'Agent & Swarm',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/stop',
      description: 'Stop a specific background task or all active tasks',
      usage: '/stop [task_id]',
      icon: 'stop_circle',
      category: 'Agent & Swarm',
      isDestructive: true,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/think',
      description: 'Configure reasoning thinking mode',
      usage: '/think [on|off|auto|compact]',
      icon: 'psychology',
      category: 'Model & Runtime',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/tools',
      description: 'List registered agent tools and approval statuses',
      usage: '/tools',
      icon: 'construction',
      category: 'Agent & Swarm',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/undo',
      description: 'Rewind the conversation cursor by one turn',
      usage: '/undo',
      icon: 'undo',
      category: 'History & Context',
      isDestructive: true,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/verify',
      description: 'Run live recipe verification',
      usage: '/verify [recipe] [--save-skill]',
      icon: 'verified',
      category: 'Development',
      isDestructive: false,
    ),
    CanonicalSlashCommandDescriptor(
      name: '/worktree',
      description: 'Inspect or manage isolated VCS worktrees',
      usage: '/worktree [list|create|prune]',
      icon: 'account_tree',
      category: 'Development',
      isDestructive: false,
    ),
  ];

  /// Resolves [name] (e.g. `"/help"` or `"help"`) to its canonical descriptor.
  static CanonicalSlashCommandDescriptor? tryResolve(String name) {
    final normalized = name.trim().toLowerCase().replaceAll(RegExp(r'^/+'), '');
    for (final cmd in all) {
      final clean = cmd.name.replaceAll(RegExp(r'^/+'), '');
      if (clean == normalized) {
        return cmd;
      }
    }
    return null;
  }
}

/// Strongly-typed canonical compaction mode descriptor mirrored from Rust SSOT.
@immutable
class CanonicalCompactionModeDescriptor {
  final String id;
  final String title;
  final String subtitle;
  final String slashCommand;
  final String description;

  const CanonicalCompactionModeDescriptor({
    required this.id,
    required this.title,
    required this.subtitle,
    required this.slashCommand,
    required this.description,
  });

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is CanonicalCompactionModeDescriptor &&
          other.id == id &&
          other.title == title &&
          other.subtitle == subtitle &&
          other.slashCommand == slashCommand &&
          other.description == description);

  @override
  int get hashCode => Object.hash(
        id,
        title,
        subtitle,
        slashCommand,
        description,
      );
}

/// Canonical table of compaction modes generated from Rust backend SSOT.
abstract final class GeneratedCompactionModes {
  /// Model identifier assigned to synthesized context compaction summary records.
  static const String kCompactionModelName = 'compaction';

  /// Title prefix displayed for compacted summary messages.
  static const String kContextCompactedTitle = '⚡ Context Compacted';

  static const List<CanonicalCompactionModeDescriptor> all =
      <CanonicalCompactionModeDescriptor>[
    CanonicalCompactionModeDescriptor(
      id: 'smart_auto',
      title: 'Smart Auto-Compress',
      subtitle:
          'Strip thinking -> elide unbookmarked tool outputs -> summarize older turns',
      slashCommand: '/compact auto',
      description: 'Runs enabled compaction stages until under target budget',
    ),
    CanonicalCompactionModeDescriptor(
      id: 'strip_reasoning_only',
      title: 'Strip Thinking (<think>) Only',
      subtitle:
          'Reclaim historical reasoning tokens without modifying turns or tool outputs',
      slashCommand: '/compact reasoning',
      description:
          'Stage 1 only: strips historical reasoning traces while keeping turns and tool outputs intact',
    ),
    CanonicalCompactionModeDescriptor(
      id: 'elide_tool_outputs',
      title: 'Elide Large Tool Outputs',
      subtitle:
          'Replace unbookmarked tool outputs above byte threshold with compact stubs',
      slashCommand: '/compact tools',
      description:
          'Stages 1 + 2: strips reasoning and elides unbookmarked tool outputs exceeding threshold',
    ),
    CanonicalCompactionModeDescriptor(
      id: 'summarize_history',
      title: 'Roll Turns into Summary',
      subtitle:
          'Condense older turns into <conversation_summary> while preserving salient prompts',
      slashCommand: '/compact summarize',
      description:
          'Full stages: summarizes older turns into rolling summary while keeping recent turns verbatim',
    ),
  ];

  /// Resolves [idOrCommand] to its canonical compaction mode descriptor.
  static CanonicalCompactionModeDescriptor? tryResolve(String idOrCommand) {
    final normalized = idOrCommand.trim().toLowerCase();
    for (final entry in all) {
      if (entry.id.toLowerCase() == normalized ||
          entry.slashCommand.toLowerCase() == normalized) {
        return entry;
      }
    }
    return null;
  }
}

/// Strongly-typed canonical thinking mode descriptor mirrored from Rust SSOT.
@immutable
class CanonicalThinkingModeDescriptor {
  final String id;
  final String title;
  final String shortLabel;
  final String slashCommand;
  final String description;
  final bool isThinkingEnabled;

  const CanonicalThinkingModeDescriptor({
    required this.id,
    required this.title,
    required this.shortLabel,
    required this.slashCommand,
    required this.description,
    required this.isThinkingEnabled,
  });

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is CanonicalThinkingModeDescriptor &&
          other.id == id &&
          other.title == title &&
          other.shortLabel == shortLabel &&
          other.slashCommand == slashCommand &&
          other.description == description &&
          other.isThinkingEnabled == isThinkingEnabled);

  @override
  int get hashCode => Object.hash(
        id,
        title,
        shortLabel,
        slashCommand,
        description,
        isThinkingEnabled,
      );
}

/// Canonical table of reasoning thinking modes generated from Rust backend SSOT.
abstract final class GeneratedThinkingModes {
  static const List<CanonicalThinkingModeDescriptor> all =
      <CanonicalThinkingModeDescriptor>[
    CanonicalThinkingModeDescriptor(
      id: 'auto',
      title: 'Auto Thinking',
      shortLabel: 'Auto',
      slashCommand: '/think auto',
      description: 'Adaptive thinking budget based on task complexity',
      isThinkingEnabled: true,
    ),
    CanonicalThinkingModeDescriptor(
      id: 'on',
      title: 'Deep Reasoning',
      shortLabel: 'Deep',
      slashCommand: '/think on',
      description: 'Explicit chain-of-thought reasoning enabled',
      isThinkingEnabled: true,
    ),
    CanonicalThinkingModeDescriptor(
      id: 'compact',
      title: 'Compact Reasoning',
      shortLabel: 'Compact',
      slashCommand: '/think compact',
      description: 'Reasoning enabled with compact folded presentation',
      isThinkingEnabled: true,
    ),
    CanonicalThinkingModeDescriptor(
      id: 'off',
      title: 'Fast (No Think)',
      shortLabel: 'Fast',
      slashCommand: '/think off',
      description: 'Direct generation without chain-of-thought tokens',
      isThinkingEnabled: false,
    ),
  ];

  /// Resolves [idOrCommand] to its canonical thinking mode descriptor.
  static CanonicalThinkingModeDescriptor? tryResolve(String idOrCommand) {
    final normalized = idOrCommand.trim().toLowerCase();
    for (final entry in all) {
      if (entry.id.toLowerCase() == normalized ||
          entry.slashCommand.toLowerCase() == normalized) {
        return entry;
      }
    }
    return null;
  }
}

/// Strongly-typed canonical session mode descriptor mirrored from Rust SSOT.
@immutable
class CanonicalSessionModeDescriptor {
  final String id;
  final String title;
  final String chipLabel;
  final String description;
  final bool isElevatedRisk;
  final bool requiresConsent;

  const CanonicalSessionModeDescriptor({
    required this.id,
    required this.title,
    required this.chipLabel,
    required this.description,
    required this.isElevatedRisk,
    required this.requiresConsent,
  });

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is CanonicalSessionModeDescriptor &&
          other.id == id &&
          other.title == title &&
          other.chipLabel == chipLabel &&
          other.description == description &&
          other.isElevatedRisk == isElevatedRisk &&
          other.requiresConsent == requiresConsent);

  @override
  int get hashCode => Object.hash(
        id,
        title,
        chipLabel,
        description,
        isElevatedRisk,
        requiresConsent,
      );
}

/// Canonical table of session execution modes generated from Rust backend SSOT.
abstract final class GeneratedSessionModes {
  static const List<CanonicalSessionModeDescriptor> all =
      <CanonicalSessionModeDescriptor>[
    CanonicalSessionModeDescriptor(
      id: 'standard',
      title: 'Standard Mode',
      chipLabel: 'Standard',
      description:
          'Full conversation history with auto-approved sandbox writes.',
      isElevatedRisk: false,
      requiresConsent: false,
    ),
    CanonicalSessionModeDescriptor(
      id: 'anonymous',
      title: 'Anonymous Mode',
      chipLabel: 'Anonymous',
      description:
          'Zero disk persistence, in-memory volatile session, disk writes blocked.',
      isElevatedRisk: true,
      requiresConsent: false,
    ),
    CanonicalSessionModeDescriptor(
      id: 'yolo',
      title: 'YOLO Mode',
      chipLabel: 'YOLO',
      description:
          'Auto-approves tool calls without popups (hard denylists enforced).',
      isElevatedRisk: true,
      requiresConsent: true,
    ),
    CanonicalSessionModeDescriptor(
      id: 'plan_read_only',
      title: 'Plan Mode (Read-Only)',
      chipLabel: 'Plan',
      description:
          'Hard read-only planning mode: restricts tool dispatch to read-only tools.',
      isElevatedRisk: false,
      requiresConsent: false,
    ),
  ];

  /// Resolves [idOrName] to its canonical session mode descriptor.
  static CanonicalSessionModeDescriptor? tryResolve(String idOrName) {
    final normalized = idOrName.trim().toLowerCase();
    for (final entry in all) {
      if (entry.id.toLowerCase() == normalized ||
          entry.title.toLowerCase() == normalized ||
          entry.chipLabel.toLowerCase() == normalized) {
        return entry;
      }
    }
    return null;
  }
}
