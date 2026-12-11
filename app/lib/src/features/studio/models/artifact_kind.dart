import 'package:ferrislm_app/src/core/constants/studio_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:flutter/material.dart';

/// Exhaustive taxonomy of general-purpose and technical artifact kinds.
enum ArtifactKind {
  /// Long-form formatted text documents, essays, study guides, reports, recipes, and itineraries.
  document(
    wireName: 'document',
    displayName: 'Document',
    icon: Icons.description_outlined,
    selectedIcon: Icons.description,
    defaultExtension: 'md',
    mimeType: 'text/markdown',
    badgeColor: ThemeConstants.trajectoryBadgeGreen,
    darkBadgeColor: Color(StudioConstants.darkBadgeGreenValue),
  ),

  /// Interactive sortable/filterable spreadsheets, tabular data, and chart visualizations.
  dataSheet(
    wireName: 'data_sheet',
    displayName: 'Data Sheet',
    icon: Icons.table_chart_outlined,
    selectedIcon: Icons.table_chart,
    defaultExtension: 'csv',
    mimeType: 'text/csv',
    badgeColor: ThemeConstants.trajectoryBadgeBlue,
    darkBadgeColor: Color(StudioConstants.darkBadgeBlueValue),
  ),

  /// Mindmaps, flowcharts, timelines, architecture diagrams rendered via Mermaid or SVG.
  visualDiagram(
    wireName: 'visual_diagram',
    displayName: 'Visual Diagram',
    icon: Icons.schema_outlined,
    selectedIcon: Icons.schema,
    defaultExtension: 'svg',
    mimeType: 'image/svg+xml',
    badgeColor: ThemeConstants.trajectoryBadgePurple,
    darkBadgeColor: Color(StudioConstants.darkBadgePurpleValue),
  ),

  /// Interactive study flashcard decks and self-test quizzes with score tracking.
  studyDeck(
    wireName: 'study_deck',
    displayName: 'Study Deck',
    icon: Icons.quiz_outlined,
    selectedIcon: Icons.quiz,
    defaultExtension: 'json',
    mimeType: 'application/json',
    badgeColor: ThemeConstants.trajectoryBadgeOrange,
    darkBadgeColor: Color(StudioConstants.darkBadgeOrangeValue),
  ),

  /// Sandboxed interactive single-file HTML/CSS/JavaScript web applications and mini-apps.
  interactiveWebApp(
    wireName: 'interactive_web_app',
    displayName: 'Web App',
    icon: Icons.widgets_outlined,
    selectedIcon: Icons.widgets,
    defaultExtension: 'html',
    mimeType: 'text/html',
    badgeColor: ThemeConstants.trajectoryBadgePink,
    darkBadgeColor: Color(StudioConstants.darkBadgePinkValue),
  ),

  /// Syntax-highlighted code snippets, scripts, configurations, and multi-file modules.
  codeSnippet(
    wireName: 'code_snippet',
    displayName: 'Code Snippet',
    icon: Icons.code_outlined,
    selectedIcon: Icons.code,
    defaultExtension: 'txt',
    mimeType: 'text/plain',
    badgeColor: ThemeConstants.trajectoryBadgeGray,
    darkBadgeColor: Color(StudioConstants.darkBadgeGrayValue),
  );

  final String wireName;
  final String displayName;
  final IconData icon;
  final IconData selectedIcon;
  final String defaultExtension;
  final String mimeType;
  final Color badgeColor;
  final Color darkBadgeColor;

  const ArtifactKind({
    required this.wireName,
    required this.displayName,
    required this.icon,
    required this.selectedIcon,
    required this.defaultExtension,
    required this.mimeType,
    required this.badgeColor,
    required this.darkBadgeColor,
  });

  String get fileExtension => defaultExtension.startsWith('.')
      ? defaultExtension
      : '.$defaultExtension';
  int get badgeColorValue => badgeColor.toARGB32();
  int get iconCodePoint => icon.codePoint;

  /// Resolves high-contrast foreground color for light and dark surfaces (`L173.B.2`).
  Color foregroundBadgeColor({required bool isDark}) =>
      isDark ? darkBadgeColor : badgeColor;

  /// Flexible parser supporting string identifiers.
  static ArtifactKind? fromString(String raw) => fromWireName(raw);

  /// Parses an artifact kind from MIME type, file extension, or wire name.
  static ArtifactKind fromMimeOrExtension(String input) {
    final String clean = input.trim().toLowerCase();
    for (final ArtifactKind kind in ArtifactKind.values) {
      if (kind.mimeType.toLowerCase() == clean ||
          kind.defaultExtension.toLowerCase() == clean.replaceAll('.', '') ||
          '.$clean' == kind.defaultExtension.toLowerCase()) {
        return kind;
      }
    }
    if (clean == 'markdown' || clean == 'md' || clean == '.md') {
      return ArtifactKind.document;
    }
    if (clean == 'csv' || clean == '.csv') {
      return ArtifactKind.dataSheet;
    }
    if (clean == 'mermaid' ||
        clean == '.mermaid' ||
        clean == 'svg' ||
        clean == '.svg') {
      return ArtifactKind.visualDiagram;
    }
    if (clean == 'rust' ||
        clean == 'python' ||
        clean == 'dart' ||
        clean == 'rs' ||
        clean == 'py' ||
        clean == 'js' ||
        clean == 'ts' ||
        clean == 'code' ||
        clean == 'snippet' ||
        clean.contains('unknown')) {
      return ArtifactKind.codeSnippet;
    }
    return fromWireName(clean);
  }

  /// Flexible parser supporting snake_case, kebab-case, PascalCase, and common aliases.
  static ArtifactKind fromWireName(String name) {
    final String normalized = name.trim().toLowerCase().replaceAll(
          RegExp(r'[-_ ]'),
          '',
        );
    for (final ArtifactKind kind in ArtifactKind.values) {
      if (kind.wireName.replaceAll('_', '') == normalized) {
        return kind;
      }
    }
    if (normalized.contains('sheet') ||
        normalized.contains('table') ||
        normalized.contains('csv') ||
        normalized.contains('grid') ||
        normalized.contains('datasheet')) {
      return ArtifactKind.dataSheet;
    }
    if (normalized.contains('diagram') ||
        normalized.contains('mermaid') ||
        normalized.contains('svg') ||
        normalized.contains('chart') ||
        normalized.contains('flowchart') ||
        normalized.contains('mindmap')) {
      return ArtifactKind.visualDiagram;
    }
    if (normalized.contains('deck') ||
        normalized.contains('flashcard') ||
        normalized.contains('quiz') ||
        normalized.contains('cards') ||
        normalized.contains('study')) {
      return ArtifactKind.studyDeck;
    }
    if (normalized.contains('webapp') ||
        normalized.contains('interactive') ||
        normalized.contains('html') ||
        normalized.contains('miniapp')) {
      return ArtifactKind.interactiveWebApp;
    }
    if (normalized.contains('code') ||
        normalized.contains('snippet') ||
        normalized.contains('script')) {
      return ArtifactKind.codeSnippet;
    }
    return ArtifactKind.document;
  }
}
