import 'tool_lifecycle.dart';
import 'tool_visualization.dart';
import 'tool_visualization_parser.dart';

/// Parsed [ToolVisualization] memoized per [ToolExecution] instance.
///
/// Wrapping the nullable result distinguishes "parsed, no visualization"
/// (`value == null`) from "not parsed yet" (no memo entry).
class _ParsedVisualization {
  const _ParsedVisualization(this.value);

  final ToolVisualization? value;
}

/// Identity-keyed memo so each `resultPreview` is decoded at most once per
/// instance; an [Expando] is used because `const` instances cannot hold
/// lazily computed fields.
final Expando<_ParsedVisualization> _visualizationMemo =
    Expando<_ParsedVisualization>('ToolExecution.visualization');

/// Maximum number of live tail lines displayed in a collapsed tool card (`L75.C.2`).
const int kToolCardTailLines = 6;

/// Single streamed output line (`stdout` or `stderr`) in a tool invocation's ring buffer (`L75.C.2`).
class ToolStreamLine {
  final String text;
  final bool isStderr;

  const ToolStreamLine({required this.text, this.isStderr = false});

  const ToolStreamLine.stdout(this.text) : isStderr = false;

  const ToolStreamLine.stderr(this.text) : isStderr = true;
}

/// Represents an active or recorded tool call within a message turn.
///
/// Cards start expanded ([isCollapsed] is `false`) so arguments, live output, and
/// the result are visible without a tap; the user can still fold an individual card.
class ToolExecution {
  final String id;
  final String name;
  final String rawArgs;
  final ToolLifecycleState lifecycle;
  final String? resultPreview;
  final Duration? duration;
  final bool isCollapsed;
  final bool _isError;
  final bool isBookmarked;
  final List<ToolStreamLine> streamLines;
  final String? asyncTaskId;
  final DateTime? timestamp;

  const ToolExecution({
    required this.id,
    required this.name,
    required this.rawArgs,
    this.lifecycle = ToolLifecycleState.queued,
    this.resultPreview,
    this.duration,
    this.isCollapsed = false,
    bool isError = false,
    this.isBookmarked = false,
    this.streamLines = const <ToolStreamLine>[],
    this.asyncTaskId,
    this.timestamp,
  }) : _isError = isError;

  /// True if the tool execution encountered an error or failed lifecycle state.
  bool get isError => _isError || lifecycle == ToolLifecycleState.failed;

  /// True if the tool execution is running asynchronously in the background (`PendingAsync`, `L81.G`).
  bool get isPendingAsync => lifecycle == ToolLifecycleState.pendingAsync;

  /// Bounded tail (`TOOL_CARD_TAIL_LINES` = 6) of [streamLines] for collapsed live rendering (`L75.C.2`).
  List<ToolStreamLine> get liveTail {
    if (streamLines.length <= kToolCardTailLines) {
      return streamLines;
    }
    return streamLines.sublist(streamLines.length - kToolCardTailLines);
  }

  /// Typed visualization embedded in [resultPreview] by the Rust tool, parsed
  /// once per instance via [ToolVisualizationParser.fromResultPreview].
  ///
  /// `null` when the result carries no visualization; a
  /// [MalformedToolVisualization] when one is present but undecodable.
  ToolVisualization? get visualization {
    final _ParsedVisualization? memo = _visualizationMemo[this];
    if (memo != null) {
      return memo.value;
    }
    final _ParsedVisualization parsed = _ParsedVisualization(
      ToolVisualizationParser.fromResultPreview(resultPreview),
    );
    _visualizationMemo[this] = parsed;
    return parsed.value;
  }

  ToolExecution copyWith({
    String? id,
    String? name,
    String? rawArgs,
    ToolLifecycleState? lifecycle,
    String? resultPreview,
    Duration? duration,
    bool? isCollapsed,
    bool? isError,
    bool? isBookmarked,
    List<ToolStreamLine>? streamLines,
    String? asyncTaskId,
    DateTime? timestamp,
  }) {
    final ToolExecution next = ToolExecution(
      id: id ?? this.id,
      name: name ?? this.name,
      rawArgs: rawArgs ?? this.rawArgs,
      lifecycle: lifecycle ?? this.lifecycle,
      resultPreview: resultPreview ?? this.resultPreview,
      duration: duration ?? this.duration,
      isCollapsed: isCollapsed ?? this.isCollapsed,
      isError: isError ?? _isError,
      isBookmarked: isBookmarked ?? this.isBookmarked,
      streamLines: streamLines ?? this.streamLines,
      asyncTaskId: asyncTaskId ?? this.asyncTaskId,
      timestamp: timestamp ?? this.timestamp,
    );
    if (next.resultPreview == this.resultPreview) {
      final _ParsedVisualization? memo = _visualizationMemo[this];
      if (memo != null) {
        _visualizationMemo[next] = memo;
      }
    }
    return next;
  }
}
