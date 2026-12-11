import 'package:flutter/foundation.dart';

/// Alias for [ReasoningState] representing a `<think>` reasoning trace.
typedef ReasoningTrace = ReasoningState;

/// Holds isolated reasoning block state for `<think>` generation chunks.
///
/// Traces start expanded ([isCollapsed] is `false`) so the full reasoning streams
/// into the transcript; the user can still fold an individual card.
@immutable
class ReasoningState {
  /// Markdown paragraph break inserted between reasoning segments produced by distinct
  /// agent steps (for example reasoning before and after a tool-call round).
  static const String segmentSeparator = '\n\n';

  static final RegExp _whitespacePattern = RegExp(r'\s+');

  final String text;
  final int tokenCount;
  final Duration elapsedDuration;
  final bool isGenerating;
  final bool isCollapsed;
  final DateTime? timestamp;

  /// `true` once non-reasoning output (visible text, a tool call or a tool result)
  /// followed the current reasoning text, so the next reasoning chunk starts a new
  /// segment rendered as its own paragraph.
  final bool isSegmentClosed;

  const ReasoningState({
    this.text = '',
    this.tokenCount = 0,
    this.elapsedDuration = Duration.zero,
    this.isGenerating = false,
    this.isCollapsed = false,
    this.timestamp,
    this.isSegmentClosed = false,
  });

  bool get isEmpty => text.isEmpty;

  /// `true` when live generation metrics (duration and token count) were recorded.
  ///
  /// Traces restored from history only carry the text, so the card labels them by
  /// length instead of showing a misleading zero duration.
  bool get hasLiveMetrics => tokenCount > 0 || elapsedDuration > Duration.zero;

  /// Whitespace-separated word count of [text].
  int get wordCount {
    final String trimmed = text.trim();
    return trimmed.isEmpty ? 0 : trimmed.split(_whitespacePattern).length;
  }

  /// Joins [segment] onto [existing] as a separate paragraph.
  ///
  /// Trailing whitespace of [existing] and leading whitespace of [segment] are folded
  /// into a single [segmentSeparator]; an empty [existing] is returned concatenated
  /// unchanged so the first segment keeps its original text.
  static String appendSegment(String existing, String segment) {
    if (existing.trim().isEmpty) {
      return '$existing$segment';
    }
    return '${existing.trimRight()}$segmentSeparator${segment.trimLeft()}';
  }

  /// Joins persisted per-step reasoning [segments] into one paragraph-separated text.
  static String joinSegments(Iterable<String> segments) =>
      segments.fold('', appendSegment);

  /// Returns [text] extended by the streamed [chunk], opening a new paragraph when
  /// [isSegmentClosed] is set.
  String textWithChunk(String chunk) =>
      isSegmentClosed ? appendSegment(text, chunk) : '$text$chunk';

  /// Marks the current reasoning segment as finished because other output followed it.
  ///
  /// Has no effect while [text] is empty, since there is nothing to separate from.
  ReasoningState closeSegment() =>
      text.isEmpty || isSegmentClosed ? this : copyWith(isSegmentClosed: true);

  ReasoningState copyWith({
    String? text,
    int? tokenCount,
    Duration? elapsedDuration,
    bool? isGenerating,
    bool? isCollapsed,
    DateTime? timestamp,
    bool? isSegmentClosed,
  }) {
    return ReasoningState(
      text: text ?? this.text,
      tokenCount: tokenCount ?? this.tokenCount,
      elapsedDuration: elapsedDuration ?? this.elapsedDuration,
      isGenerating: isGenerating ?? this.isGenerating,
      isCollapsed: isCollapsed ?? this.isCollapsed,
      timestamp: timestamp ?? this.timestamp,
      isSegmentClosed: isSegmentClosed ?? this.isSegmentClosed,
    );
  }

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) return true;
    return other is ReasoningState &&
        other.text == text &&
        other.tokenCount == tokenCount &&
        other.elapsedDuration == elapsedDuration &&
        other.isGenerating == isGenerating &&
        other.isCollapsed == isCollapsed &&
        other.timestamp == timestamp &&
        other.isSegmentClosed == isSegmentClosed;
  }

  @override
  int get hashCode => Object.hash(
        text,
        tokenCount,
        elapsedDuration,
        isGenerating,
        isCollapsed,
        timestamp,
        isSegmentClosed,
      );
}
