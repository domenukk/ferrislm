import 'dart:convert';

import 'package:flutter/foundation.dart';

/// A single flashcard or quiz question item in an `ArtifactKind.studyDeck`.
class FlashcardItem {
  /// Unique identifier.
  final String id;

  /// Prompt, question, or term on the front of the card.
  final String front;

  /// Answer, explanation, or definition on the back of the card.
  final String back;

  /// Optional topic or category tag.
  final String? category;

  /// Optional hint for the front of the card.
  final String? hint;

  /// Optional multiple-choice options for quiz mode.
  final List<String> options;

  /// Optional 0-based index of the correct multiple-choice option.
  final int? correctOptionIndex;

  const FlashcardItem({
    required this.id,
    required this.front,
    required this.back,
    this.category,
    this.hint,
    this.options = const <String>[],
    this.correctOptionIndex,
  });

  /// Whether this card is a multiple-choice quiz question.
  bool get isMultipleChoice =>
      options.length >= 2 && correctOptionIndex != null;

  /// Parses study deck items from raw artifact content (JSON array or Markdown format).
  static List<FlashcardItem> parse(String content) => parseContent(content);

  /// Alias for [parseContent] used by tests and deck loaders.
  static List<FlashcardItem> parseDeck(String content) => parseContent(content);

  static const String _jsonObjectPrefix = '\x7B';

  static List<FlashcardItem> parseContent(String rawContent) {
    final trimmed = rawContent.trim();
    if (trimmed.isEmpty) return const <FlashcardItem>[];

    // Attempt JSON array parsing first
    if (trimmed.startsWith('[') || trimmed.startsWith(_jsonObjectPrefix)) {
      try {
        final dynamic decoded = jsonDecode(trimmed);
        final List<dynamic>? list = decoded is List
            ? decoded
            : (decoded is Map && decoded['cards'] is List
                ? decoded['cards'] as List
                : null);

        if (list != null && list.isNotEmpty) {
          final items = <FlashcardItem>[];
          for (var i = 0; i < list.length; i++) {
            final dynamic elem = list[i];
            if (elem is Map) {
              final FlashcardItem? card = _fromJsonMap(elem);
              if (card != null) {
                items.add(card);
              }
            }
          }
          if (items.isNotEmpty) return items;
        }
      } catch (err, stackTrace) {
        debugPrint(
          'FlashcardItem JSON decode failed, falling back to Markdown: $err\n$stackTrace',
        );
      }
    }

    // Parse Markdown text formatted cards
    return _parseMarkdownCards(trimmed);
  }

  static FlashcardItem? _fromJsonMap(Map<dynamic, dynamic> elem) {
    final dynamic front =
        elem['front'] ?? elem['question'] ?? elem['q'] ?? elem['term'];
    final dynamic back =
        elem['back'] ?? elem['answer'] ?? elem['a'] ?? elem['definition'];
    if (front == null || back == null) return null;
    final String? cat = elem['category']?.toString();
    final String? hint = elem['hint']?.toString();
    final List<String> optionsList = elem['options'] is List
        ? (elem['options'] as List).map((e) => e.toString()).toList()
        : const <String>[];
    final int? correctIdx = elem['correct_index'] is int
        ? elem['correct_index'] as int
        : (elem['correctOptionIndex'] is int
            ? elem['correctOptionIndex'] as int
            : null);

    final fStr = front.toString();
    return FlashcardItem(
      id: 'card_${fStr.hashCode}',
      front: fStr,
      back: back.toString(),
      category: cat,
      hint: hint,
      options: optionsList,
      correctOptionIndex: correctIdx,
    );
  }

  static List<FlashcardItem> _parseMarkdownCards(String text) {
    final items = <FlashcardItem>[];
    final sections = text.split(
      RegExp(
        r'\n\s*[-=]{3,}\s*\n|\n(?=\s*#+\s+)|\n\s*\n+(?=\s*(?:\*{0,2}(?:q|front|term|question|card)\b|\d+[\.\)]\s*))',
        caseSensitive: false,
      ),
    );

    for (final section in sections) {
      final s = section.trim();
      if (s.isEmpty) continue;

      var front = '';
      var back = '';
      final lines = s.split('\n');

      for (var idx = 0; idx < lines.length; idx++) {
        final line = lines[idx].trim();
        final clean = line.replaceAll('*', '').replaceAll('_', '').trim();
        final lower = clean.toLowerCase();
        if (lower.startsWith('q:') ||
            lower.startsWith('front:') ||
            lower.startsWith('term:') ||
            lower.startsWith('question:')) {
          final colonIdx = clean.indexOf(':');
          front = clean.substring(colonIdx + 1).trim();
        } else if (lower.startsWith('a:') ||
            lower.startsWith('back:') ||
            lower.startsWith('definition:') ||
            lower.startsWith('answer:')) {
          final colonIdx = clean.indexOf(':');
          back = clean.substring(colonIdx + 1).trim();
          if (idx + 1 < lines.length) {
            final remaining = lines.sublist(idx + 1).join('\n').trim();
            if (remaining.isNotEmpty) {
              back = '$back\n$remaining';
            }
          }
          break;
        }
      }

      if (front.isEmpty && back.isEmpty) {
        final parts = s.split(RegExp(r'\n\n+'));
        if (parts.length >= 2) {
          final first = parts[0].replaceAll(RegExp(r'^#+\s*'), '').trim();
          final rest = parts.sublist(1).join('\n\n').trim();
          if (first.isNotEmpty && rest.isNotEmpty) {
            front = first;
            back = rest;
          }
        }
      }

      if (front.isNotEmpty && back.isNotEmpty) {
        items.add(
          FlashcardItem(id: 'card_${front.hashCode}', front: front, back: back),
        );
      }
    }

    return items;
  }
}
