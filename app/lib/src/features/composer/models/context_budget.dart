import 'package:flutter/foundation.dart';

import '../../../core/utils/safe_json.dart';
import 'slash_command_descriptors_generated.dart';

/// Formats a UTF-8 byte count into a compact human-readable label (`0 B`, `512 B`, `4.2 KB`, `1.25 MB`).
String formatCompactByteSize(int bytes) {
  if (bytes <= 0) {
    return '0 B';
  }
  if (bytes < 1024) {
    return '$bytes B';
  }
  if (bytes < 1024 * 1024) {
    return '${(bytes / 1024.0).toStringAsFixed(1)} KB';
  }
  return '${(bytes / (1024.0 * 1024.0)).toStringAsFixed(2)} MB';
}

/// Enhanced enum representing each prompt zone / category in the context window.
enum ContextZoneCategory {
  systemPrompt(
    label: 'System Prompt & Rules',
    shortLabel: 'System',
    drilldownTarget: 'system',
    cachedInRadixKv: true,
  ),
  toolSchemas(
    label: 'Tool Schemas',
    shortLabel: 'Tools',
    drilldownTarget: 'tools',
    cachedInRadixKv: true,
  ),
  skills(
    label: 'Skills Catalog',
    shortLabel: 'Skills',
    drilldownTarget: 'skills',
    cachedInRadixKv: true,
  ),
  memoriesAndWorkspace(
    label: 'Memories & Workspace',
    shortLabel: 'Workspace & Memory',
    drilldownTarget: 'memory',
    cachedInRadixKv: false,
  ),
  attachments(
    label: 'Attachments',
    shortLabel: 'Files',
    drilldownTarget: 'attachments',
    cachedInRadixKv: false,
  ),
  rollingSummary(
    label: 'Compaction Summary',
    shortLabel: 'Summary',
    drilldownTarget: 'summary',
    cachedInRadixKv: false,
  ),
  dialogueAndOutputs(
    label: 'Conversation & Tool Outputs',
    shortLabel: 'History',
    drilldownTarget: 'turns',
    cachedInRadixKv: false,
  ),
  composerDraft(
    label: 'Composer Draft',
    shortLabel: 'Draft',
    drilldownTarget: 'draft',
    cachedInRadixKv: false,
  );

  const ContextZoneCategory({
    required this.label,
    required this.shortLabel,
    required this.drilldownTarget,
    required this.cachedInRadixKv,
  });

  final String label;
  final String shortLabel;
  final String drilldownTarget;
  final bool cachedInRadixKv;
}

/// Enhanced enum for on-demand context compaction modes (`/compact`).
enum CompactionOnDemandMode {
  smartAuto('smart_auto'),
  stripReasoningOnly('strip_reasoning_only'),
  elideToolOutputs('elide_tool_outputs'),
  summarizeHistory('summarize_history');

  const CompactionOnDemandMode(this.id);

  /// Machine identifier matching Rust SSOT.
  final String id;

  /// Canonical descriptor mirrored from the Rust backend SSOT.
  CanonicalCompactionModeDescriptor get descriptor =>
      GeneratedCompactionModes.all.firstWhere((d) => d.id == id);

  /// Canonical slash command syntax (e.g. `"/compact auto"`).
  String get slashCommand => descriptor.slashCommand;

  /// Human-readable title displayed in action chips and UI cards.
  String get title => descriptor.title;

  /// Detailed subtitle summarizing the strategy.
  String get subtitle => descriptor.subtitle;

  /// Concise description of the stage mechanics.
  String get description => descriptor.description;

  /// Resolves [idOrCommand] to its matching [CompactionOnDemandMode].
  static CompactionOnDemandMode? tryResolve(String idOrCommand) {
    final desc = GeneratedCompactionModes.tryResolve(idOrCommand);
    if (desc == null) return null;
    for (final mode in values) {
      if (mode.id == desc.id) {
        return mode;
      }
    }
    return null;
  }
}

/// Per-item token and byte usage entry for deep-dive inspection of individual Tools or Skills.
@immutable
final class ContextItemUsageEntry {
  const ContextItemUsageEntry({
    required this.name,
    required this.category,
    required this.tokens,
    required this.cachedInZone0,
    this.bytes = 0,
  });

  final String name;
  final ContextZoneCategory category;
  final int tokens;
  final bool cachedInZone0;
  final int bytes;

  /// Canonical drilldown target identifier resolved by `ContextPlanner::resolve_context_drilldown`.
  String get drilldownTarget => name.split(' ').first.trim();

  /// Formatted compact byte count (e.g. `1.4 KB`).
  String get formattedBytes => formatCompactByteSize(bytes);

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ContextItemUsageEntry &&
          runtimeType == other.runtimeType &&
          name == other.name &&
          category == other.category &&
          tokens == other.tokens &&
          cachedInZone0 == other.cachedInZone0 &&
          bytes == other.bytes;

  @override
  int get hashCode => Object.hash(name, category, tokens, cachedInZone0, bytes);
}

/// Baseline (`t = 0`) token and byte usage breakdown across System Prompt, Tools, Skills, Workspace, and Attachments.
@immutable
final class BaselineContextBreakdown {
  const BaselineContextBreakdown({
    this.systemPromptTokens = 0,
    this.systemPromptBytes = 0,
    this.toolsTokens = 0,
    this.toolsBytes = 0,
    this.skillsTokens = 0,
    this.skillsBytes = 0,
    this.memoriesAndWorkspaceTokens = 0,
    this.memoriesAndWorkspaceBytes = 0,
    this.attachmentsTokens = 0,
    this.attachmentsBytes = 0,
    this.summaryTokens = 0,
    this.summaryBytes = 0,
    this.dialogueBytes = 0,
    this.perToolEntries = const <ContextItemUsageEntry>[],
    this.perSkillEntries = const <ContextItemUsageEntry>[],
  });

  /// Baseline breakdown with 0 tokens in all zones (used before measured ledger values arrive).
  static const BaselineContextBreakdown zero = BaselineContextBreakdown();

  final int systemPromptTokens;
  final int systemPromptBytes;
  final int toolsTokens;
  final int toolsBytes;
  final int skillsTokens;
  final int skillsBytes;
  final int memoriesAndWorkspaceTokens;
  final int memoriesAndWorkspaceBytes;
  final int attachmentsTokens;
  final int attachmentsBytes;
  final int summaryTokens;
  final int summaryBytes;
  final int dialogueBytes;
  final List<ContextItemUsageEntry> perToolEntries;
  final List<ContextItemUsageEntry> perSkillEntries;

  /// Total measured baseline tokens across Zone 0, Zone 1a, and Attachments.
  int get totalBaselineTokens =>
      systemPromptTokens +
      toolsTokens +
      skillsTokens +
      memoriesAndWorkspaceTokens +
      attachmentsTokens;

  /// Total measured baseline UTF-8 bytes across Zone 0, Zone 1a, and Attachments.
  int get totalBaselineBytes =>
      systemPromptBytes +
      toolsBytes +
      skillsBytes +
      memoriesAndWorkspaceBytes +
      attachmentsBytes;

  /// Returns a copy with updated composer attachment token and byte counts.
  BaselineContextBreakdown copyWithAttachments({
    required int attachmentsTokens,
    required int attachmentsBytes,
  }) {
    return BaselineContextBreakdown(
      systemPromptTokens: systemPromptTokens,
      systemPromptBytes: systemPromptBytes,
      toolsTokens: toolsTokens,
      toolsBytes: toolsBytes,
      skillsTokens: skillsTokens,
      skillsBytes: skillsBytes,
      memoriesAndWorkspaceTokens: memoriesAndWorkspaceTokens,
      memoriesAndWorkspaceBytes: memoriesAndWorkspaceBytes,
      attachmentsTokens: attachmentsTokens,
      attachmentsBytes: attachmentsBytes,
      summaryTokens: summaryTokens,
      summaryBytes: summaryBytes,
      dialogueBytes: dialogueBytes,
      perToolEntries: perToolEntries,
      perSkillEntries: perSkillEntries,
    );
  }

  static List<ContextItemUsageEntry> _parseUsageList(
    Object? rawList,
    ContextZoneCategory category,
  ) {
    if (rawList is! List) return const <ContextItemUsageEntry>[];
    final List<ContextItemUsageEntry> entries = <ContextItemUsageEntry>[];
    for (final Object? entry in rawList) {
      if (entry is Map) {
        entries.add(
          ContextItemUsageEntry(
            name: (entry['name'] ?? '').toString(),
            category: category,
            tokens: safeJsonInt(entry['tokens'], 0, min: 0),
            bytes: safeJsonInt(entry['bytes'], 0, min: 0),
            cachedInZone0: safeJsonBool(entry['cached_in_zone0'], true),
          ),
        );
      }
    }
    return List<ContextItemUsageEntry>.unmodifiable(entries);
  }

  /// Parses a lightweight `ContextInspectorReport` JSON map returned by the Rust backend.
  factory BaselineContextBreakdown.fromInspectorReportJson(
    Map<String, dynamic> json, {
    int attachmentsTokens = 0,
    int attachmentsBytes = 0,
  }) {
    final List<ContextItemUsageEntry> parsedTools = _parseUsageList(
      json['per_tool_usage'],
      ContextZoneCategory.toolSchemas,
    );
    final List<ContextItemUsageEntry> parsedSkills = _parseUsageList(
      json['per_skill_usage'],
      ContextZoneCategory.skills,
    );

    return BaselineContextBreakdown(
      systemPromptTokens:
          safeJsonInt(json['system_instructions_tokens'], 0, min: 0),
      systemPromptBytes:
          safeJsonInt(json['system_instructions_bytes'], 0, min: 0),
      toolsTokens: safeJsonInt(json['tools_tokens'], 0, min: 0),
      toolsBytes: safeJsonInt(json['tools_bytes'], 0, min: 0),
      skillsTokens: safeJsonInt(json['skills_tokens'], 0, min: 0),
      skillsBytes: safeJsonInt(json['skills_bytes'], 0, min: 0),
      memoriesAndWorkspaceTokens:
          safeJsonInt(json['memories_and_workspace_tokens'], 0, min: 0),
      memoriesAndWorkspaceBytes:
          safeJsonInt(json['memories_and_workspace_bytes'], 0, min: 0),
      attachmentsTokens: attachmentsTokens,
      attachmentsBytes: attachmentsBytes,
      summaryTokens: safeJsonInt(json['summary_tokens'], 0, min: 0),
      summaryBytes: safeJsonInt(json['summary_bytes'], 0, min: 0),
      dialogueBytes: safeJsonInt(json['dialogue_bytes'], 0, min: 0) +
          safeJsonInt(json['reasoning_bytes'], 0, min: 0) +
          safeJsonInt(json['tool_results_bytes'], 0, min: 0),
      perToolEntries: parsedTools,
      perSkillEntries: parsedSkills,
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is BaselineContextBreakdown &&
          runtimeType == other.runtimeType &&
          systemPromptTokens == other.systemPromptTokens &&
          systemPromptBytes == other.systemPromptBytes &&
          toolsTokens == other.toolsTokens &&
          toolsBytes == other.toolsBytes &&
          skillsTokens == other.skillsTokens &&
          skillsBytes == other.skillsBytes &&
          memoriesAndWorkspaceTokens == other.memoriesAndWorkspaceTokens &&
          memoriesAndWorkspaceBytes == other.memoriesAndWorkspaceBytes &&
          attachmentsTokens == other.attachmentsTokens &&
          attachmentsBytes == other.attachmentsBytes &&
          summaryTokens == other.summaryTokens &&
          summaryBytes == other.summaryBytes &&
          dialogueBytes == other.dialogueBytes &&
          listEquals(perToolEntries, other.perToolEntries) &&
          listEquals(perSkillEntries, other.perSkillEntries);

  @override
  int get hashCode => Object.hash(
        systemPromptTokens,
        systemPromptBytes,
        toolsTokens,
        toolsBytes,
        skillsTokens,
        skillsBytes,
        memoriesAndWorkspaceTokens,
        memoriesAndWorkspaceBytes,
        attachmentsTokens,
        attachmentsBytes,
        summaryTokens,
        summaryBytes,
        dialogueBytes,
        Object.hashAll(perToolEntries),
        Object.hashAll(perSkillEntries),
      );
}

/// User-tunable context compaction policy configuration.
@immutable
final class ContextCompactionConfig {
  const ContextCompactionConfig({
    this.autoCompactTriggerPct = defaultAutoCompactTriggerPct,
    this.preservedRecentTurns = defaultPreservedRecentTurns,
    this.minElidedToolResultBytes = defaultMinElidedToolResultBytes,
    this.stripHistoricalReasoning = true,
    this.elideUnbookmarkedToolResults = true,
    this.preserveSalientUserPrompts = true,
  });

  static const int defaultAutoCompactTriggerPct = 85;
  static const int defaultPreservedRecentTurns = 2;
  static const int defaultMinElidedToolResultBytes = 32;

  final int autoCompactTriggerPct;
  final int preservedRecentTurns;
  final int minElidedToolResultBytes;
  final bool stripHistoricalReasoning;
  final bool elideUnbookmarkedToolResults;
  final bool preserveSalientUserPrompts;

  ContextCompactionConfig copyWith({
    int? autoCompactTriggerPct,
    int? preservedRecentTurns,
    int? minElidedToolResultBytes,
    bool? stripHistoricalReasoning,
    bool? elideUnbookmarkedToolResults,
    bool? preserveSalientUserPrompts,
  }) {
    return ContextCompactionConfig(
      autoCompactTriggerPct:
          autoCompactTriggerPct ?? this.autoCompactTriggerPct,
      preservedRecentTurns: preservedRecentTurns ?? this.preservedRecentTurns,
      minElidedToolResultBytes:
          minElidedToolResultBytes ?? this.minElidedToolResultBytes,
      stripHistoricalReasoning:
          stripHistoricalReasoning ?? this.stripHistoricalReasoning,
      elideUnbookmarkedToolResults:
          elideUnbookmarkedToolResults ?? this.elideUnbookmarkedToolResults,
      preserveSalientUserPrompts:
          preserveSalientUserPrompts ?? this.preserveSalientUserPrompts,
    );
  }

  Map<String, Object?> toJson() => <String, Object?>{
        'autoCompactTriggerPct': autoCompactTriggerPct,
        'preservedRecentTurns': preservedRecentTurns,
        'minElidedToolResultBytes': minElidedToolResultBytes,
        'stripHistoricalReasoning': stripHistoricalReasoning,
        'elideUnbookmarkedToolResults': elideUnbookmarkedToolResults,
        'preserveSalientUserPrompts': preserveSalientUserPrompts,
      };

  factory ContextCompactionConfig.fromJson(Map<String, Object?> json) {
    return ContextCompactionConfig(
      autoCompactTriggerPct: safeJsonInt(
        json['autoCompactTriggerPct'],
        defaultAutoCompactTriggerPct,
        min: 50,
        max: 100,
      ),
      preservedRecentTurns: safeJsonInt(
        json['preservedRecentTurns'],
        defaultPreservedRecentTurns,
        min: 0,
        max: 20,
      ),
      minElidedToolResultBytes: safeJsonInt(
        json['minElidedToolResultBytes'],
        defaultMinElidedToolResultBytes,
        min: 16,
        max: 16384,
      ),
      stripHistoricalReasoning: safeJsonBool(
        json['stripHistoricalReasoning'],
        true,
      ),
      elideUnbookmarkedToolResults: safeJsonBool(
        json['elideUnbookmarkedToolResults'],
        true,
      ),
      preserveSalientUserPrompts: safeJsonBool(
        json['preserveSalientUserPrompts'],
        true,
      ),
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ContextCompactionConfig &&
          runtimeType == other.runtimeType &&
          autoCompactTriggerPct == other.autoCompactTriggerPct &&
          preservedRecentTurns == other.preservedRecentTurns &&
          minElidedToolResultBytes == other.minElidedToolResultBytes &&
          stripHistoricalReasoning == other.stripHistoricalReasoning &&
          elideUnbookmarkedToolResults == other.elideUnbookmarkedToolResults &&
          preserveSalientUserPrompts == other.preserveSalientUserPrompts;

  @override
  int get hashCode => Object.hash(
        autoCompactTriggerPct,
        preservedRecentTurns,
        minElidedToolResultBytes,
        stripHistoricalReasoning,
        elideUnbookmarkedToolResults,
        preserveSalientUserPrompts,
      );
}

/// Maximum context window of the active backend as an explicit tri-state.
///
/// The UI never invents a token limit: until the backend has reported its capabilities the
/// budget is [ContextBudgetLoading], and a capability query failure is surfaced as
/// [ContextBudgetUnavailable] carrying the underlying error text.
sealed class ContextBudget {
  const ContextBudget();

  /// Placeholder rendered in place of a limit while none is known.
  static const String unknownLimitGlyph = '—';

  /// Label shown when the capability query failed.
  static const String unavailableLabel = 'unavailable';

  /// Label shown while the capability query is in flight.
  static const String loadingLabel = unknownLimitGlyph;

  /// Descriptive status word used inside tooltips while capabilities load.
  static const String loadingStatusText = 'loading';

  /// Baseline tokens (`Zone 0` System + Tools + Skills + `Zone 1a` Memories/Workspace) present at `t = 0`.
  int get baselineTokens => switch (this) {
        ContextBudgetKnown(:final baseline) => baseline.totalBaselineTokens,
        ContextBudgetLoading() || ContextBudgetUnavailable() => 0,
      };
}

/// The backend reported a concrete context window of [maxTokens] tokens alongside its `t = 0` [baseline].
final class ContextBudgetKnown extends ContextBudget {
  const ContextBudgetKnown({
    required this.maxTokens,
    this.baseline = const BaselineContextBreakdown(),
  });

  /// Maximum context window in tokens as reported by `BackendCaps.maxContextLength`.
  final int maxTokens;

  /// Baseline (`t = 0`) breakdown across System Prompt, Tools, Skills, and Memories/Workspace.
  final BaselineContextBreakdown baseline;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ContextBudgetKnown &&
          runtimeType == other.runtimeType &&
          maxTokens == other.maxTokens &&
          baseline.systemPromptTokens == other.baseline.systemPromptTokens &&
          baseline.toolsTokens == other.baseline.toolsTokens &&
          baseline.skillsTokens == other.baseline.skillsTokens &&
          baseline.memoriesAndWorkspaceTokens ==
              other.baseline.memoriesAndWorkspaceTokens &&
          baseline.attachmentsTokens == other.baseline.attachmentsTokens &&
          listEquals(baseline.perToolEntries, other.baseline.perToolEntries) &&
          listEquals(baseline.perSkillEntries, other.baseline.perSkillEntries);

  @override
  int get hashCode => Object.hash(
        maxTokens,
        baseline.systemPromptTokens,
        baseline.toolsTokens,
        baseline.skillsTokens,
        baseline.memoriesAndWorkspaceTokens,
        baseline.attachmentsTokens,
        Object.hashAll(baseline.perToolEntries),
        Object.hashAll(baseline.perSkillEntries),
      );
}

/// The backend capability query has not completed yet.
final class ContextBudgetLoading extends ContextBudget {
  const ContextBudgetLoading();
}

/// The backend capability query failed; [reason] is the error text.
final class ContextBudgetUnavailable extends ContextBudget {
  const ContextBudgetUnavailable({required this.reason});

  /// Error text from the failed capability query.
  final String reason;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ContextBudgetUnavailable &&
          runtimeType == other.runtimeType &&
          reason == other.reason;

  @override
  int get hashCode => reason.hashCode;
}
