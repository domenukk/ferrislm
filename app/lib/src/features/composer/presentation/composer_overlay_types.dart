import 'package:flutter/material.dart';

import '../../../core/constants/theme_constants.dart';

/// Agent execution profile cycled via `Shift+Tab` in `ChatComposer` (`L133.C.1`).
enum ComposerAgentProfile {
  build(
    wireId: 'build',
    displayName: 'Build',
    badgeLabel: 'BUILD',
    description: 'Full read/write codebase editing and tool execution',
    icon: Icons.handyman_rounded,
  ),
  plan(
    wireId: 'plan',
    displayName: 'Plan',
    badgeLabel: 'PLAN',
    description: 'Read-only architecture exploration and step-by-step planning',
    icon: Icons.architecture_rounded,
  ),
  verify(
    wireId: 'verify',
    displayName: 'Verify',
    badgeLabel: 'VERIFY',
    description:
        'Deterministic test execution, lint verification, and diff audit',
    icon: Icons.verified_rounded,
  );

  final String wireId;
  final String displayName;
  final String badgeLabel;
  final String description;
  final IconData icon;

  const ComposerAgentProfile({
    required this.wireId,
    required this.displayName,
    required this.badgeLabel,
    required this.description,
    required this.icon,
  });

  /// Cycles deterministically `build -> plan -> verify -> build` (`Shift+Tab`).
  ComposerAgentProfile get nextProfile => switch (this) {
        ComposerAgentProfile.build => ComposerAgentProfile.plan,
        ComposerAgentProfile.plan => ComposerAgentProfile.verify,
        ComposerAgentProfile.verify => ComposerAgentProfile.build,
      };

  /// Accent color for the profile badge pill.
  Color accentColor(ColorScheme scheme) => switch (this) {
        ComposerAgentProfile.build => ThemeConstants.primarySeedColor,
        ComposerAgentProfile.plan => ThemeConstants.ferrisCyanGlow,
        ComposerAgentProfile.verify => scheme.tertiary,
      };
}

/// Kind of floating autocomplete popup anchored above `ChatComposer` (`L133.C.1`).
enum ComposerPopupKind {
  slashCommand(
    triggerChar: '/',
    headerTitle: 'Slash Commands',
    icon: Icons.terminal_rounded,
  ),
  slashOption(
    triggerChar: ' ',
    headerTitle: 'Options',
    icon: Icons.tune_rounded,
  ),
  atMention(
    triggerChar: '@',
    headerTitle: 'Mention',
    icon: Icons.alternate_email_rounded,
  );

  final String triggerChar;
  final String headerTitle;
  final IconData icon;

  const ComposerPopupKind({
    required this.triggerChar,
    required this.headerTitle,
    required this.icon,
  });
}

/// Strongly-typed category for `@` mention candidates (`L133.C.1`).
enum ComposerMentionCategory {
  file(
    wireKind: 'file',
    label: 'File',
    icon: Icons.description_outlined,
  ),
  symbol(
    wireKind: 'symbol',
    label: 'Symbol',
    icon: Icons.code_rounded,
  ),
  subagent(
    wireKind: 'subagent',
    label: 'Subagent',
    icon: Icons.smart_toy_outlined,
  ),
  mcpResource(
    wireKind: 'mcp_resource',
    label: 'MCP Resource',
    icon: Icons.hub_outlined,
  );

  final String wireKind;
  final String label;
  final IconData icon;

  const ComposerMentionCategory({
    required this.wireKind,
    required this.label,
    required this.icon,
  });

  Color badgeColor(ColorScheme scheme) => switch (this) {
        ComposerMentionCategory.file => scheme.primary,
        ComposerMentionCategory.symbol => scheme.tertiary,
        ComposerMentionCategory.subagent => ThemeConstants.ferrisCyanGlow,
        ComposerMentionCategory.mcpResource => scheme.secondary,
      };
}

/// Immutable `@` mention candidate for workspace files, symbols, subagents, and MCP resources (`L133.C.1`).
@immutable
class ComposerMentionCandidate {
  final String handle;
  final String title;
  final String subtitle;
  final ComposerMentionCategory category;

  const ComposerMentionCandidate({
    required this.handle,
    required this.title,
    required this.subtitle,
    required this.category,
  });

  /// Empty fallback catalog when no dynamic workspace files or subagents exist.
  static const List<ComposerMentionCandidate> defaultCatalog =
      <ComposerMentionCandidate>[];

  /// Computes a deterministic fuzzy match score (`> 0` if matched, `0` if not matched).
  int fuzzyScore(String rawQuery) {
    final String query = rawQuery.trim().toLowerCase();
    if (query.isEmpty) return 100;
    final String normalizedHandle = handle.startsWith('@')
        ? handle.substring(1).toLowerCase()
        : handle.toLowerCase();
    final String lowerTitle = title.toLowerCase();
    final String lowerSubtitle = subtitle.toLowerCase();

    if (normalizedHandle.startsWith(query) || lowerTitle.startsWith(query)) {
      return 1000 - normalizedHandle.length;
    }
    if (normalizedHandle.contains(query) || lowerTitle.contains(query)) {
      return 700 - normalizedHandle.length;
    }
    if (lowerSubtitle.contains(query)) {
      return 400;
    }
    if (_isSubsequence(normalizedHandle, query) ||
        _isSubsequence(lowerTitle, query)) {
      return 250;
    }
    return 0;
  }

  /// Filters and ranks `catalog` against `query` using fuzzy subsequence matching.
  static List<ComposerMentionCandidate> filterCandidates(
    List<ComposerMentionCandidate> catalog,
    String query,
  ) {
    final List<({ComposerMentionCandidate item, int score})> scored =
        <({ComposerMentionCandidate item, int score})>[];
    for (final candidate in catalog) {
      final int score = candidate.fuzzyScore(query);
      if (score > 0) {
        scored.add((item: candidate, score: score));
      }
    }
    scored.sort((a, b) => b.score.compareTo(a.score));
    return scored.map((entry) => entry.item).toList(growable: false);
  }

  static bool _isSubsequence(String haystack, String needle) {
    if (needle.isEmpty) return true;
    int needleIdx = 0;
    for (int i = 0; i < haystack.length && needleIdx < needle.length; i++) {
      if (haystack.codeUnitAt(i) == needle.codeUnitAt(needleIdx)) {
        needleIdx++;
      }
    }
    return needleIdx == needle.length;
  }
}
