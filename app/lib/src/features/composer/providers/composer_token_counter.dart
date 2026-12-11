import 'dart:convert';

import 'package:flutter/foundation.dart';

import '../../../core/markdown/rust_markdown_bridge.dart';
import '../../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../../core/services/frb_chat_event_ffi_io.dart';
import '../models/attachment_item.dart';
import '../models/line_review_comment.dart';
import '../models/trajectory_ref.dart';
import 'composer_token_counter_ffi_stub.dart'
    if (dart.library.io) 'composer_token_counter_ffi_io.dart';

/// Unified composer BPE token counter backed by `flm-tokenizer` via `flm_ffi_count_tokens` (`L150.D.1`, `L168.A.1`).
abstract final class ComposerTokenCounter {
  /// Optional override hook for testing FFI delegation (`L150.D.1`).
  static int Function(String text)? ffiCountTokensOverride;

  /// Simulates deferred Web WASM bridge unavailability in unit tests before hydration completes.
  @visibleForTesting
  static bool debugForceBridgeUnreadyForTest = false;

  /// Returns `true` when synchronous Rust BPE tokenization (`flm_ffi_count_tokens`
  /// on native IO or `flm_web_bg.wasm` `count_tokens` on Web) is currently loaded.
  static bool get isBridgeReady {
    if (debugForceBridgeUnreadyForTest) {
      return false;
    }
    return ffiCountTokensOverride != null ||
        isNativeTokenCounterReady ||
        DynamicLibraryChatRuntimeService.instance.hasBoundKeyActionSymbols ||
        RustMarkdownBridge.hasTerminalRpcBridge;
  }

  static final Expando<int> _trajectoryRefTokensMemo =
      Expando<int>('ComposerTokenCounter.trajectoryRefTokens');
  static final Expando<int> _lineCommentTokensMemo =
      Expando<int>('ComposerTokenCounter.lineCommentTokens');

  static int _countReferenceTokens(TrajectoryRef ref) {
    if (ffiCountTokensOverride == null) {
      final int? cached = _trajectoryRefTokensMemo[ref];
      if (cached != null) {
        return cached;
      }
      final int computed =
          countTokens(ref.snippet.isNotEmpty ? ref.snippet : ref.handle);
      _trajectoryRefTokensMemo[ref] = computed;
      return computed;
    }
    return countTokens(ref.snippet.isNotEmpty ? ref.snippet : ref.handle);
  }

  static int _countLineCommentTokens(LineReviewComment comment) {
    if (ffiCountTokensOverride == null) {
      final int? cached = _lineCommentTokensMemo[comment];
      if (cached != null) {
        return cached;
      }
      final int computed = countTokens(comment.formatPromptEntry());
      _lineCommentTokensMemo[comment] = computed;
      return computed;
    }
    return countTokens(comment.formatPromptEntry());
  }

  static int? _tryCountTokensViaFfi(String text) {
    if (debugForceBridgeUnreadyForTest) {
      return null;
    }
    final int? cffiResult = tryCountTokensViaNativeFfi(text);
    if (cffiResult != null) {
      return cffiResult;
    }
    if (DynamicLibraryChatRuntimeService.instance.hasBoundKeyActionSymbols) {
      final String payload = jsonEncode(<String, Object?>{
        'op': 'count_tokens',
        'text': text,
      });
      final String rawJson = DynamicLibraryChatRuntimeService.instance
          .dispatchKeyAction('__diagnostics__:$payload');
      final Object? decoded = jsonDecode(rawJson);
      if (decoded is int) {
        return decoded;
      }
      if (decoded is Map<String, dynamic> && decoded['tokens'] is num) {
        return (decoded['tokens'] as num).toInt();
      }
    }
    final Map<String, dynamic>? workerResp =
        RustMarkdownBridge.tryDispatchTerminalRpc(<String, Object?>{
      'type': 'count_tokens',
      'text': text,
    });
    if (workerResp != null && workerResp['tokens'] is num) {
      return (workerResp['tokens'] as num).toInt();
    }
    return null;
  }

  /// Counts BPE tokens for [text] via the Rust `flm-tokenizer` bridge (`crates/flm-ffi/src/api/diagnostics.rs::count_tokens`, `L150.D.1`, `L168.A.1`).
  static int countTokensBpe(String text) {
    final int Function(String text)? override = ffiCountTokensOverride;
    if (override != null) {
      return override(text);
    }
    if (text.trim().isEmpty) {
      return 0;
    }
    final int? ffiResult = _tryCountTokensViaFfi(text);
    if (ffiResult != null) {
      return ffiResult;
    }
    throw StateError(
      'Rust BPE tokenizer bridge (flm_ffi_count_tokens) is not loaded.',
    );
  }

  /// Counts BPE tokens for [text], delegating to [countTokensBpe] (`L150.D.1`, `L168.A.1`).
  static int countTokens(String text) => countTokensBpe(text);

  /// Computes total estimated BPE tokens across composer draft [text],
  /// multimodal [attachments], structured trajectory [references], and
  /// inline [lineComments] (`L150.D.1`).
  static int estimateComposerTokens({
    required String text,
    required List<AttachmentItem> attachments,
    required List<TrajectoryRef> references,
    required List<LineReviewComment> lineComments,
  }) {
    final int textTokens = countTokens(text);
    final int attachmentTokens = attachments.fold<int>(
      0,
      (int acc, AttachmentItem item) =>
          acc + item.toWireAttachment().estimatedTokens,
    );
    final int referenceTokens = references.fold<int>(
      0,
      (int acc, TrajectoryRef ref) => acc + _countReferenceTokens(ref),
    );
    final int commentTokens = lineComments.isEmpty
        ? 0
        : lineComments.fold<int>(
            countTokens('<code_review_comments>\n</code_review_comments>'),
            (int acc, LineReviewComment comment) =>
                acc + _countLineCommentTokens(comment),
          );
    return textTokens + attachmentTokens + referenceTokens + commentTokens;
  }
}
