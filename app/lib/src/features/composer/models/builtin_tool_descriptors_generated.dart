// GENERATED CODE - DO NOT MODIFY BY HAND.
// Source of truth:
//   - crates/flm-agent/src/names.rs (ALL_BUILTIN_TOOL_DESCRIPTORS)
// Regenerate with: python3 scripts/gen_slash_commands.py
// Checked in CI by: python3 scripts/check_generated.py
import 'package:flutter/foundation.dart';

/// Strongly-typed canonical built-in tool descriptor mirrored from Rust SSOT.
@immutable
class CanonicalBuiltinToolDescriptor {
  final String wireName;
  final String displayName;
  final String description;
  final bool isRecommended;

  const CanonicalBuiltinToolDescriptor({
    required this.wireName,
    required this.displayName,
    required this.description,
    required this.isRecommended,
  });

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is CanonicalBuiltinToolDescriptor &&
          other.wireName == wireName &&
          other.displayName == displayName &&
          other.description == description &&
          other.isRecommended == isRecommended);

  @override
  int get hashCode => Object.hash(
        wireName,
        displayName,
        description,
        isRecommended,
      );
}

/// Canonical table of built-in agent tools generated from Rust backend SSOT.
abstract final class GeneratedBuiltinTools {
  static const List<CanonicalBuiltinToolDescriptor> all =
      <CanonicalBuiltinToolDescriptor>[
    CanonicalBuiltinToolDescriptor(
      wireName: 'ai_intent_reply',
      displayName: 'AI Intent Reply',
      description:
          'Send a structured reply payload back to a pending Android/iOS AI intent caller',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'android_broadcast_subscribe',
      displayName: 'Android Broadcast Subscribe',
      description:
          'Subscribe to debounced Android system or app broadcast intents',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'android_intent',
      displayName: 'Android Intent',
      description:
          'Launch Android activities, services, or broadcasts with typed extras',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'apply_patch',
      displayName: 'Apply Patch',
      description:
          'Apply multi-hunk unified diff patches atomically across workspace files',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'ask_question',
      displayName: 'Ask Question',
      description:
          'Prompt the user with structured single- or multi-select clarification questions',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'batch',
      displayName: 'Batch Tools',
      description:
          'Execute multiple independent tool calls concurrently or sequentially in one turn',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'battery',
      displayName: 'Battery Status',
      description:
          'Read host device battery percentage, charging state, and thermal status',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'bookmark_add',
      displayName: 'Add Bookmark',
      description:
          'Save a conversation turn or code reference bookmark with tags and notes',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'bookmark_list',
      displayName: 'List Bookmarks',
      description:
          'List saved workspace and conversation bookmarks filtered by tag or query',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'bookmark_remove',
      displayName: 'Remove Bookmark',
      description: 'Delete a saved bookmark by identifier',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'calculator',
      displayName: 'Calculator',
      description: 'Evaluate arithmetic expressions',
      isRecommended: false,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'calendar_create',
      displayName: 'Create Calendar Event',
      description:
          'Create a new event in the device calendar with start/end times and attendees',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'calendar_query',
      displayName: 'Query Calendar',
      description: 'Search upcoming calendar events within a time window',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'clock',
      displayName: 'Clock & Time',
      description: 'Read current UTC and local timestamps',
      isRecommended: false,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'codesearch',
      displayName: 'Code Search',
      description:
          'Search symbol definitions, AST declarations, and call sites across workspace source files',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'config_get',
      displayName: 'Read Config',
      description:
          'Inspect non-sensitive agent.toml configuration keys and active runtime settings',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'config_set',
      displayName: 'Update Config',
      description:
          'Update non-privileged agent.toml settings with live hot-reload validation',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'consult_advisor',
      displayName: 'Consult Advisor',
      description:
          'Consult a frontier advisor model for architecture review or complex debugging',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'contacts_search',
      displayName: 'Search Contacts',
      description:
          'Search device address book contacts by name, email, or phone number',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'conversation_search',
      displayName: 'Conversation Search',
      description:
          'Search historical messages and turns across past conversations',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'device_info',
      displayName: 'Device Info',
      description:
          'Inspect OS platform, CPU core count, RAM budget, and hardware acceleration',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'device_location',
      displayName: 'Device Location',
      description:
          'Query coarse or fine geographic coordinates from the host location provider',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'device_status',
      displayName: 'Device Status',
      description:
          'Read live device connectivity, display, audio, and power telemetry',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'discover_tools',
      displayName: 'Discover Tools',
      description:
          'Browse, search, inspect schemas, and dynamically enable semantic tool groups',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'edit_file',
      displayName: 'Edit File',
      description:
          'Perform exact search-and-replace edits on files inside the workspace sandbox',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'external_intent',
      displayName: 'External Intent',
      description:
          'Dispatch deep links, mailto, tel, or share intents to external host apps',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'file_read',
      displayName: 'Read File',
      description:
          'Read text and source files from the workspace with line-range slicing',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'file_write',
      displayName: 'Write File',
      description:
          'Create or overwrite files atomically inside the sandboxed workspace',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'find_files',
      displayName: 'Find Files',
      description:
          'Discover workspace files by glob pattern, extension, depth, and size',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'fs_copy',
      displayName: 'Copy Files (fs_copy)',
      description: 'Copy files or directories inside the sandbox',
      isRecommended: false,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'fs_delete',
      displayName: 'Delete Files (fs_delete)',
      description: 'Delete files or directories inside the sandbox',
      isRecommended: false,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'fs_move',
      displayName: 'Move Files (fs_move)',
      description: 'Move or rename files inside the sandbox',
      isRecommended: false,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'fs_read',
      displayName: 'Sandbox Read Alias (fs_read)',
      description: 'Read files from the workspace sandbox',
      isRecommended: false,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'fs_stat',
      displayName: 'File Stat (fs_stat)',
      description: 'Inspect file size, SHA-256, and mtime',
      isRecommended: false,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'fs_write',
      displayName: 'Sandbox Write Alias (fs_write)',
      description: 'Write files in the workspace sandbox',
      isRecommended: false,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'glob',
      displayName: 'Glob Alias (glob)',
      description: 'Find files by glob pattern',
      isRecommended: false,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'grep',
      displayName: 'Grep Alias (grep)',
      description: 'Search file contents by regex',
      isRecommended: false,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'grep_trajectories',
      displayName: 'Grep Trajectories',
      description:
          'Regex-search across recorded agent execution trajectories and tool logs',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'health_summary',
      displayName: 'Health Summary',
      description:
          'Aggregate host device health, fitness, and sensor summary metrics',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'http_fetch',
      displayName: 'HTTP Fetch Alias (http_fetch)',
      description: 'Fetch raw HTTP URL response',
      isRecommended: false,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'http_request',
      displayName: 'HTTP Request',
      description:
          'Execute structured REST/HTTP requests (GET, POST, PUT, DELETE, PATCH) with headers and JSON bodies',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'inspect_sibling_branch',
      displayName: 'Inspect Sibling Branch',
      description:
          'Inspect parallel candidate branches during Best-of-N or ensemble evaluation',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'ios_live_activity',
      displayName: 'iOS Live Activity',
      description:
          'Start, update, or end an iOS Lock Screen & Dynamic Island Live Activity',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'ios_shortcut',
      displayName: 'iOS Shortcut',
      description:
          'Invoke a named Apple Shortcuts workflow with structured input',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'list_agents',
      displayName: 'List Agents',
      description:
          'List active and recently completed subagents with role handles, status, and unread inbox counts',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'list_dir',
      displayName: 'List Directory',
      description:
          'List directory entries with file sizes and types inside the workspace',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'list_models',
      displayName: 'List Models',
      description:
          'List downloaded local models, active tier slots, and configured cloud endpoints',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'list_trajectories',
      displayName: 'List Trajectories',
      description:
          'List recorded agent conversation and subagent execution trajectories',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'lsp',
      displayName: 'LSP Code Intelligence',
      description:
          'Query language servers for definitions, references, hover, symbols, call hierarchy, and diagnostics',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'lsp_diagnostics',
      displayName: 'LSP Diagnostics',
      description:
          'Run compiler and language-server syntax and type diagnostics on workspace files',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'manage_tasks',
      displayName: 'Manage Tasks',
      description:
          'Inspect status, read logs, send input, wait for, or cancel background tasks and schedules',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'media_ocr',
      displayName: 'Media OCR',
      description:
          'Extract structured text from images and screenshots via on-device OCR',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'memory_condense',
      displayName: 'Condense Memory',
      description:
          'Deduplicate and merge fragmented workspace memory topics in .flm/memory/',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'memory_get',
      displayName: 'Read Memory',
      description:
          'Retrieve persistent key-value notes and learned user preferences',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'memory_put',
      displayName: 'Write Memory',
      description:
          'Persist durable facts and preferences into the local memory store',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'memory_search',
      displayName: 'Memory Search',
      description:
          'Hybrid BM25 and dense vector RRF search across the persistent Markdown memory vault',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'mobile_events_poll',
      displayName: 'Poll Mobile Events',
      description:
          'Poll queued mobile broadcast, notification, and sensor events from the ring buffer',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'multiedit',
      displayName: 'Multi-Edit File',
      description:
          'Apply multiple sequential search-and-replace edits atomically to a single file',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'notify_user',
      displayName: 'Notify User',
      description:
          'Deliver a non-blocking progress notification or alert card to the user',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'plan_enter',
      displayName: 'Enter Plan Mode',
      description:
          'Transition the session into read-only architectural planning mode',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'plan_exit',
      displayName: 'Exit Plan Mode',
      description:
          'Submit the completed implementation plan and exit read-only planning mode',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'python',
      displayName: 'Python Sandbox (Monty VM)',
      description:
          'Execute sandboxed Python 3 scripts in the embedded Monty VM with access to VFS, requests, and tools.*',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'random',
      displayName: 'Random Generator',
      description: 'Generate random integers, floats, or UUIDs',
      isRecommended: false,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'read_file',
      displayName: 'Read File Alias (read_file)',
      description: 'Read file contents',
      isRecommended: false,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'read_observation',
      displayName: 'Read Observation',
      description:
          'Recall full bytes or regex matches from a truncated or elided tool observation handle',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'read_skill',
      displayName: 'Read Skill',
      description:
          'Load full markdown instructions and activate tool groups for a built-in or workspace skill',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'read_trajectory_slice',
      displayName: 'Read Trajectory Slice',
      description:
          'Read a range of steps from a recorded agent trajectory for post-compaction recall',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'report_to_parent',
      displayName: 'Report to Parent',
      description:
          'Send structured findings or final results from a child subagent back to its parent agent',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'runtime_status',
      displayName: 'Runtime Status',
      description:
          'Inspect live model roster, VRAM/RAM pressure, active subagents, and queue telemetry',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'schedule',
      displayName: 'Schedule Task',
      description:
          'Schedule one-shot timers or recurring periodic cron jobs to execute prompts or scripts',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'search_files',
      displayName: 'Search Files',
      description:
          'Ripgrep-grade regex and literal search across workspace files with context lines',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'send_message',
      displayName: 'Send Message',
      description:
          'Send a steering or peer message to a spawned subagent or parent agent',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'shell',
      displayName: 'Shell (flm-box / Host)',
      description:
          'Execute shell pipelines and scripts via the built-in flm-box sandbox or governed host shell',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'spawn_subagent',
      displayName: 'Spawn Subagent',
      description:
          'Spawn isolated child subagents in parallel waves with scoped tools and model tiers',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'storage_recovery',
      displayName: 'Storage Recovery',
      description:
          'Diagnose, repair, and salvage corrupted redb databases, journals, and TOML configs',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'terminal_exec',
      displayName: 'Terminal Execute',
      description:
          'Execute a command or Python snippet visibly inside the interactive user terminal pane',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'terminal_read',
      displayName: 'Terminal Read',
      description:
          'Read command output blocks, exit codes, and diagnostics from the interactive terminal',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'terminal_send_input',
      displayName: 'Terminal Send Input',
      description:
          'Send stdin text or control signals (SIGINT, SIGTERM, SIGTSTP, EOF) to a running terminal job',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'todoread',
      displayName: 'Read Todo List',
      description:
          'Read the structured session task checklist and current item statuses',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'todowrite',
      displayName: 'Update Todo List',
      description:
          'Create or update the structured session task checklist with progress states',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'trajectory_search',
      displayName: 'Trajectory Search',
      description:
          'Search across current, compacted, or historical agent trajectories with secret redaction',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'vcs_blame',
      displayName: 'VCS Blame',
      description:
          'Inspect line-by-line commit and actor attribution via Jujutsu/Git',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'vcs_clone',
      displayName: 'VCS Clone',
      description:
          'Clone a Git or Jujutsu repository into the sandboxed workspace',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'vcs_diff',
      displayName: 'VCS Diff',
      description:
          'Inspect unified working-copy or revision diffs via Jujutsu/Git',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'vcs_log',
      displayName: 'VCS Log',
      description:
          'Inspect commit history, change IDs, and author attribution via Jujutsu/Git',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'vcs_restore',
      displayName: 'VCS Restore',
      description:
          'Restore workspace paths or revert changes cleanly via Jujutsu/Git',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'vcs_status',
      displayName: 'VCS Status',
      description:
          'Inspect working-copy modified, added, and conflicted files via Jujutsu/Git',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'web_fetch',
      displayName: 'Web Fetch',
      description:
          'Fetch a public web page and convert its HTML content into clean readable Markdown',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'web_search',
      displayName: 'Web Search',
      description: 'Search external web documentation and current references',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'webview_inspect',
      displayName: 'WebView Inspect',
      description:
          'Inspect DOM structure, console logs, and accessibility tree of an active WebView',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'wikipedia',
      displayName: 'Wikipedia Lookup',
      description:
          'Search and retrieve encyclopedic summaries and articles from Wikipedia',
      isRecommended: true,
    ),
    CanonicalBuiltinToolDescriptor(
      wireName: 'write_file',
      displayName: 'Write File',
      description:
          'Create or overwrite files atomically inside the sandboxed workspace with post-edit diagnostics',
      isRecommended: true,
    ),
  ];

  /// Returns only the tools recommended by default for new agents.
  static List<CanonicalBuiltinToolDescriptor> get recommended =>
      all.where((t) => t.isRecommended).toList();

  /// Resolves [wireName] to its canonical built-in tool descriptor.
  static CanonicalBuiltinToolDescriptor? tryResolve(String wireName) {
    final normalized = wireName.trim().toLowerCase();
    for (final entry in all) {
      if (entry.wireName.toLowerCase() == normalized) {
        return entry;
      }
    }
    return null;
  }
}
