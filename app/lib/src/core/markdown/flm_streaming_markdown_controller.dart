import 'package:flutter/foundation.dart' show debugPrint;

import 'flm_markdown_ast.dart';
import 'rust_markdown_bridge.dart';

/// Result of applying an [FlmStreamingMarkdownDelta] to an
/// [FlmStreamingMarkdownAccumulator].
enum FlmStreamingDeltaApplyStatus {
  /// Applied incrementally in O(delta); existing committed blocks were preserved.
  incremental,

  /// Existing committed blocks were cleared and replaced from a `reset: true` delta.
  reset,

  /// Local committed length diverged from `delta.committedTotal`; caller must re-sync.
  desynchronized,
}

/// Result of synchronizing [FlmStreamingMarkdownController] with a Markdown update.
enum FlmMarkdownSyncOutcome {
  /// Native/WASM Markdown parser is unavailable; caller should degrade to plain text.
  unavailable,

  /// Applied an incremental block delta; existing committed widget cache entries stay valid.
  incrementalAppended,

  /// Stream was initialized, reset, rewound, or resynchronized; committed widget cache must clear.
  resetRequired,

  /// Document was replaced via full snapshot parsing (non-streaming or legacy fallback).
  fullReplaced,
}

/// Strongly-typed per-stream block accumulator maintaining committed blocks in
/// O(1) amortized append time while replacing only uncommitted tail blocks.
class FlmStreamingMarkdownAccumulator {
  final List<FlmMdBlock> _committedBlocks = <FlmMdBlock>[];
  List<FlmMdBlock> _tailBlocks = const <FlmMdBlock>[];

  /// Committed blocks accumulated so far (`0..committedLength`).
  List<FlmMdBlock> get committedBlocks => _committedBlocks;

  /// Number of committed blocks currently retained.
  int get committedLength => _committedBlocks.length;

  /// Current uncommitted tail blocks still being streamed.
  List<FlmMdBlock> get tailBlocks => _tailBlocks;

  /// Total block count (`committedLength + tailBlocks.length`).
  int get totalBlockCount => _committedBlocks.length + _tailBlocks.length;

  /// Whether both committed and tail block lists are empty.
  bool get isEmpty => _committedBlocks.isEmpty && _tailBlocks.isEmpty;

  /// O(1) indexed block access across committed blocks followed by tail blocks
  /// without allocating a concatenated block list on every streaming frame.
  FlmMdBlock blockAt(int index) {
    final int committedLen = _committedBlocks.length;
    if (index < committedLen) {
      return _committedBlocks[index];
    }
    return _tailBlocks[index - committedLen];
  }

  /// Applies [delta] to this accumulator.
  FlmStreamingDeltaApplyStatus applyDelta(FlmStreamingMarkdownDelta delta) {
    if (delta.reset) {
      if (delta.newCommittedBlocks.length != delta.committedTotal) {
        return FlmStreamingDeltaApplyStatus.desynchronized;
      }
      _committedBlocks
        ..clear()
        ..addAll(delta.newCommittedBlocks);
      _tailBlocks = delta.tailBlocks;
      return FlmStreamingDeltaApplyStatus.reset;
    }
    if (_committedBlocks.length + delta.newCommittedBlocks.length !=
        delta.committedTotal) {
      return FlmStreamingDeltaApplyStatus.desynchronized;
    }
    if (delta.newCommittedBlocks.isNotEmpty) {
      _committedBlocks.addAll(delta.newCommittedBlocks);
    }
    _tailBlocks = delta.tailBlocks;
    return FlmStreamingDeltaApplyStatus.incremental;
  }

  /// Replaces the accumulator state from a full [FlmMdDocument] snapshot.
  void replaceWithFullDocument(FlmMdDocument doc) {
    _committedBlocks
      ..clear()
      ..addAll(doc.blocks);
    _tailBlocks = const <FlmMdBlock>[];
  }

  /// Clears all committed and tail blocks.
  void clear() {
    _committedBlocks.clear();
    _tailBlocks = const <FlmMdBlock>[];
  }

  /// Materializes a flat [FlmMdDocument] containing committed followed by tail blocks.
  FlmMdDocument toDocument() {
    return FlmMdDocument(
      blocks: <FlmMdBlock>[..._committedBlocks, ..._tailBlocks],
    );
  }
}

/// Manages a single `FlmMarkdownDocumentView`'s Rust streaming handle lifecycle
/// and incremental block accumulation.
class FlmStreamingMarkdownController {
  final FlmStreamingMarkdownAccumulator _accumulator =
      FlmStreamingMarkdownAccumulator();
  int? _streamId;
  bool _hasDocument = false;
  bool _usedIncrementalDelta = false;
  int _deltaApplyCount = 0;
  int _deltaResetCount = 0;
  int _incrementalCommittedAppends = 0;

  /// Whether a valid parsed document (empty or non-empty) is currently held.
  bool get hasDocument => _hasDocument;

  /// Total blocks currently held (`committedCount + tailBlocks.length`).
  int get totalBlockCount => _accumulator.totalBlockCount;

  /// Number of committed blocks retained in the accumulator.
  int get committedCount => _accumulator.committedLength;

  /// Uncommitted tail blocks currently being streamed.
  List<FlmMdBlock> get tailBlocks => _accumulator.tailBlocks;

  /// Whether the current document has zero blocks.
  bool get isEmpty => _accumulator.isEmpty;

  /// Currently active Rust stream handle, or `null` when non-streaming or disposed.
  int? get activeStreamId => _streamId;

  /// Whether the most recent streaming sync used the incremental delta protocol.
  bool get usedIncrementalDelta => _usedIncrementalDelta;

  /// Number of incremental delta payloads applied during this controller's lifetime.
  int get deltaApplyCount => _deltaApplyCount;

  /// Number of delta resets applied during this controller's lifetime.
  int get deltaResetCount => _deltaResetCount;

  /// Total committed blocks appended incrementally without reset.
  int get incrementalCommittedAppends => _incrementalCommittedAppends;

  /// O(1) indexed block lookup across committed and tail blocks.
  FlmMdBlock blockAt(int index) => _accumulator.blockAt(index);

  /// Last block in the current document (`totalBlockCount > 0` required).
  FlmMdBlock get lastBlock =>
      _accumulator.blockAt(_accumulator.totalBlockCount - 1);

  /// Materializes a flat [FlmMdDocument] snapshot if a document has been parsed.
  FlmMdDocument? materializeDocument() =>
      _hasDocument ? _accumulator.toDocument() : null;

  /// Synchronizes this controller with [markdown] and [isStreaming].
  ///
  /// When [isStreaming] is `true`, uses the per-stream incremental block-delta
  /// protocol whenever supported by the active native/WASM bridge, falling back
  /// cleanly to [RustMarkdownBridge.parseMarkdownStreaming] for legacy artifacts.
  /// When [isStreaming] is `false`, disposes any active stream handle and parses
  /// the finalized document via [RustMarkdownBridge.parseMarkdown].
  FlmMarkdownSyncOutcome sync({
    required String markdown,
    required bool isStreaming,
    void Function(StateError err)? onUnavailable,
  }) {
    try {
      if (isStreaming) {
        return _syncStreaming(markdown);
      }
      disposeStreamHandle();
      _usedIncrementalDelta = false;
      final FlmMdDocument doc = RustMarkdownBridge.parseMarkdown(markdown);
      _accumulator.replaceWithFullDocument(doc);
      _hasDocument = true;
      return FlmMarkdownSyncOutcome.fullReplaced;
    } on StateError catch (err) {
      _hasDocument = false;
      _usedIncrementalDelta = false;
      _accumulator.clear();
      onUnavailable?.call(err);
      return FlmMarkdownSyncOutcome.unavailable;
    }
  }

  FlmMarkdownSyncOutcome _syncStreaming(String markdown) {
    final int handleId =
        _streamId ??= RustMarkdownBridge.allocateStreamingHandle();
    final FlmStreamingMarkdownDelta? delta =
        RustMarkdownBridge.tryParseMarkdownStreamingDelta(handleId, markdown);
    if (delta == null) {
      _usedIncrementalDelta = false;
      disposeStreamHandle();
      final FlmMdDocument doc =
          RustMarkdownBridge.parseMarkdownStreaming(markdown);
      _accumulator.replaceWithFullDocument(doc);
      _hasDocument = true;
      return FlmMarkdownSyncOutcome.fullReplaced;
    }

    _usedIncrementalDelta = true;
    _deltaApplyCount++;
    final FlmStreamingDeltaApplyStatus status = _accumulator.applyDelta(delta);
    switch (status) {
      case FlmStreamingDeltaApplyStatus.incremental:
        _incrementalCommittedAppends += delta.newCommittedBlocks.length;
        _hasDocument = true;
        return FlmMarkdownSyncOutcome.incrementalAppended;
      case FlmStreamingDeltaApplyStatus.reset:
        _deltaResetCount++;
        _hasDocument = true;
        return FlmMarkdownSyncOutcome.resetRequired;
      case FlmStreamingDeltaApplyStatus.desynchronized:
        debugPrint(
          '[FlmStreamingMarkdownController] Stream $handleId desynchronized '
          '(local=${_accumulator.committedLength}, delta=${delta.committedTotal}); '
          'rebuilding fresh stream handle.',
        );
        return _resyncFreshStreamHandle(markdown);
    }
  }

  FlmMarkdownSyncOutcome _resyncFreshStreamHandle(String markdown) {
    disposeStreamHandle();
    final int freshHandle = RustMarkdownBridge.allocateStreamingHandle();
    _streamId = freshHandle;
    final FlmStreamingMarkdownDelta? resyncDelta =
        RustMarkdownBridge.tryParseMarkdownStreamingDelta(
      freshHandle,
      markdown,
    );
    if (resyncDelta != null) {
      final FlmStreamingDeltaApplyStatus resyncStatus =
          _accumulator.applyDelta(resyncDelta);
      if (resyncStatus != FlmStreamingDeltaApplyStatus.desynchronized) {
        _usedIncrementalDelta = true;
        _deltaApplyCount++;
        _deltaResetCount++;
        _hasDocument = true;
        return FlmMarkdownSyncOutcome.resetRequired;
      }
    }
    disposeStreamHandle();
    _usedIncrementalDelta = false;
    final FlmMdDocument doc =
        RustMarkdownBridge.parseMarkdownStreaming(markdown);
    _accumulator.replaceWithFullDocument(doc);
    _hasDocument = true;
    return FlmMarkdownSyncOutcome.fullReplaced;
  }

  /// Disposes the currently active Rust stream handle, if any.
  void disposeStreamHandle() {
    final int? handleId = _streamId;
    if (handleId != null) {
      _streamId = null;
      RustMarkdownBridge.disposeMarkdownStream(handleId);
    }
  }

  /// Releases the Rust stream handle and clears retained block references.
  void dispose() {
    disposeStreamHandle();
    _accumulator.clear();
    _hasDocument = false;
    _usedIncrementalDelta = false;
  }
}
