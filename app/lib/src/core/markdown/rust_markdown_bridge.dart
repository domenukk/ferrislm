import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint, visibleForTesting;

import '../math/latex_ast.dart';
import 'flm_ascii_art_helper.dart';
import 'flm_markdown_ast.dart';
import 'rust_markdown_bridge_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge_io.dart'
    if (dart.library.js_interop) 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge_web.dart';
export 'rust_markdown_bridge_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge_io.dart'
    if (dart.library.js_interop) 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge_web.dart'
    show RustMarkdownFrbBindings, createDefaultRustMarkdownFrbBindings;

/// Typed exception thrown when [RustMarkdownBridge] is invoked while its native/WASM FFI bridge is uninitialized (`L181.D`).
final class RustMarkdownBridgeUnavailableException extends StateError {
  RustMarkdownBridgeUnavailableException(super.message);
}

/// Shared bridge to the Rust `flm-markdown` crate (`flm_ffi_parse_markdown_ast`,
/// `flm_ffi_parse_markdown_streaming_ast`, `flm_ffi_parse_markdown_streaming_delta`,
/// `flm_ffi_dispose_markdown_stream`, `flm_ffi_highlight_source_file`,
/// `flm_ffi_extract_reader_markdown`, `flm_ffi_parse_latex_ast`,
/// `flm_ffi_expand_inline_math`, `flm_ffi_classify_ascii_art`).
///
/// On native platforms (`dart.library.io`), routes through `rust_markdown_bridge_io.dart`
/// (`libflm_markdown` / `libflm_ffi` C-FFI or `RustMarkdownFrbBindings.active`).
/// In the browser (`dart.library.js_interop`), calls the compiled `flm-web`
/// WebAssembly module directly.
abstract final class RustMarkdownBridge {
  static const int _maxMarkdownCacheEntries = 256;
  static const int _maxHighlightCacheEntries = 256;
  static const int _maxLatexCacheEntries = 256;
  static const int _maxInlineMathCacheEntries = 256;
  static const int _maxSourceSizeForCache = 128 * 1024;
  static const int _minStreamHandleId = 1;
  static const int _maxStreamHandleId = 0x7FFFFFFF;
  static int _nextStreamHandleId = _minStreamHandleId;

  static final Map<String, FlmMdDocument> _markdownCache =
      <String, FlmMdDocument>{};
  static (String, FlmMdDocument)? _lastStreamingMarkdown;
  static final Map<String, List<FlmHighlightedLine>> _highlightCache =
      <String, List<FlmHighlightedLine>>{};
  static final Map<String, MathNode> _latexCache = <String, MathNode>{};
  static final Map<String, List<FlmMdInline>> _inlineMathCache =
      <String, List<FlmMdInline>>{};

  static const String _errParserUnavailable =
      'Rust flm-markdown parser unavailable: ensure libflm_markdown/libflm_ffi or flm_web_bg.wasm is loaded.';
  static const String _errStreamingParserUnavailable =
      'Rust flm-markdown streaming parser unavailable: ensure libflm_markdown/libflm_ffi or flm_web_bg.wasm is loaded.';
  static const String _errHighlighterUnavailable =
      'Rust flm-markdown highlighter unavailable: ensure libflm_markdown/libflm_ffi or flm_web_bg.wasm is loaded.';
  static const String _errLatexUnavailable =
      'Rust flm-markdown LaTeX parser unavailable: ensure libflm_markdown/libflm_ffi or flm_web_bg.wasm is loaded.';
  static const String _errInlineMathUnavailable =
      'Rust flm-markdown inline math expander unavailable: ensure libflm_markdown/libflm_ffi or flm_web_bg.wasm is loaded.';
  static const String _errAsciiArtUnavailable =
      'Rust flm-markdown ASCII art classifier unavailable: ensure libflm_markdown/libflm_ffi or flm_web_bg.wasm is loaded.';
  static const String _errReaderExtractorUnavailable =
      'Rust flm-markdown reader extractor unavailable: ensure libflm_markdown/libflm_ffi or flm_web_bg.wasm is loaded.';

  /// Test-only switch that makes Markdown parsing behave as if the native/WASM
  /// library were missing, to exercise UI degradation paths deterministically.
  static bool debugSimulateParserUnavailable = false;

  /// Clears in-memory Markdown AST, LaTeX AST, inline math, and syntax highlight caches (`L139.A.3`).
  static void clearCaches() {
    _markdownCache.clear();
    _lastStreamingMarkdown = null;
    _highlightCache.clear();
    _latexCache.clear();
    _inlineMathCache.clear();
  }

  /// Alias for [parseMarkdown] returning the parsed `FlmMdDocument` AST (`L125.A.1`).
  static FlmMdDocument parse(String source) => parseMarkdown(source);

  /// Parses streaming Markdown source with unclosed fence healing (`L139.A.3`).
  static FlmMdDocument parseStreaming(String source) =>
      parseMarkdownStreaming(source);

  /// Parses streaming Markdown source into a `FlmMdDocument` AST (`L139.A.3`).
  static FlmMdDocument parseMarkdownStreaming(String source) {
    if (debugSimulateParserUnavailable) {
      throw RustMarkdownBridgeUnavailableException(
        _errStreamingParserUnavailable,
      );
    }
    final (String, FlmMdDocument)? last = _lastStreamingMarkdown;
    if (last != null && last.$1 == source) {
      return last.$2;
    }
    final String? nativeOrWasmJson =
        tryCallRustWasmParseMarkdownStreamingJson(source);
    if (nativeOrWasmJson == null || nativeOrWasmJson.isEmpty) {
      throw RustMarkdownBridgeUnavailableException(
        _errStreamingParserUnavailable,
      );
    }
    final Object? decoded = jsonDecode(nativeOrWasmJson);
    if (decoded is Map<String, dynamic>) {
      final FlmMdDocument doc = FlmMdDocument.fromJson(
        decoded,
        alreadyEnriched: true,
      );
      if (source.length <= _maxSourceSizeForCache) {
        _lastStreamingMarkdown = (source, doc);
      }
      return doc;
    }
    throw FormatException(
      'Invalid streaming MdDocument JSON AST from Rust flm-markdown: $nativeOrWasmJson',
    );
  }

  /// Allocates a unique non-zero 32-bit handle for a stateful incremental
  /// streaming Markdown block-delta session.
  static int allocateStreamingHandle() {
    final int handleId = _nextStreamHandleId;
    _nextStreamHandleId =
        handleId >= _maxStreamHandleId ? _minStreamHandleId : handleId + 1;
    return handleId;
  }

  /// Returns `true` when the active native/WASM bridge exposes incremental
  /// per-stream Markdown block-delta parsing.
  static bool get supportsStreamingDelta =>
      !debugSimulateParserUnavailable && hasRustStreamingDeltaBridge();

  /// Advances the per-stream incremental Markdown session [streamId] with
  /// [source] and returns ONLY newly committed blocks plus the uncommitted
  /// tail, or `null` if the active runtime artifact only exposes the legacy
  /// full-snapshot streaming entrypoint.
  static FlmStreamingMarkdownDelta? tryParseMarkdownStreamingDelta(
    int streamId,
    String source,
  ) {
    if (debugSimulateParserUnavailable) {
      throw RustMarkdownBridgeUnavailableException(
        _errStreamingParserUnavailable,
      );
    }
    final String? nativeOrWasmJson =
        tryCallRustWasmParseMarkdownStreamingDeltaJson(streamId, source);
    if (nativeOrWasmJson == null || nativeOrWasmJson.isEmpty) {
      return null;
    }
    final Object? decoded = jsonDecode(nativeOrWasmJson);
    if (decoded is Map<String, dynamic>) {
      if (decoded[_rpcKeyType] == _rpcStatusError &&
          decoded.containsKey(_rpcKeyError)) {
        throw FormatException(
          'Rust flm-markdown streaming delta error: ${decoded[_rpcKeyError]}',
        );
      }
      return FlmStreamingMarkdownDelta.fromJson(
        decoded,
        alreadyEnriched: true,
      );
    }
    throw FormatException(
      'Invalid StreamingMarkdownDelta JSON AST from Rust flm-markdown: $nativeOrWasmJson',
    );
  }

  /// Advances the per-stream incremental Markdown session [streamId] and throws
  /// [RustMarkdownBridgeUnavailableException] if the delta bridge is unavailable.
  static FlmStreamingMarkdownDelta parseMarkdownStreamingDelta(
    int streamId,
    String source,
  ) {
    final FlmStreamingMarkdownDelta? delta =
        tryParseMarkdownStreamingDelta(streamId, source);
    if (delta == null) {
      throw RustMarkdownBridgeUnavailableException(
        _errStreamingParserUnavailable,
      );
    }
    return delta;
  }

  /// Disposes the Rust-side per-stream incremental Markdown session identified
  /// by [streamId], releasing its retained parser buffers.
  static bool disposeMarkdownStream(int streamId) {
    if (streamId < _minStreamHandleId) {
      return false;
    }
    final bool? disposed = tryCallRustWasmDisposeMarkdownStream(streamId);
    return disposed ?? false;
  }

  /// Parses Markdown source into a strongly-typed `FlmMdDocument` AST with
  /// pre-highlighted fenced code blocks and pre-parsed math via Rust `flm-markdown`.
  static FlmMdDocument parseMarkdown(String source) {
    if (debugSimulateParserUnavailable) {
      throw RustMarkdownBridgeUnavailableException(_errParserUnavailable);
    }
    final FlmMdDocument? cached = _markdownCache.remove(source);
    if (cached != null) {
      _markdownCache[source] = cached;
      return cached;
    }

    final String? nativeOrWasmJson = tryCallRustWasmParseMarkdownJson(source);
    if (nativeOrWasmJson == null || nativeOrWasmJson.isEmpty) {
      throw RustMarkdownBridgeUnavailableException(_errParserUnavailable);
    }
    final Object? decoded = jsonDecode(nativeOrWasmJson);
    if (decoded is! Map<String, dynamic>) {
      throw FormatException(
        'Invalid MdDocument JSON AST from Rust flm-markdown: $nativeOrWasmJson',
      );
    }
    final FlmMdDocument parsed = FlmMdDocument.fromJson(
      decoded,
      alreadyEnriched: true,
    );

    if (source.length <= _maxSourceSizeForCache) {
      if (_markdownCache.length >= _maxMarkdownCacheEntries) {
        _markdownCache.remove(_markdownCache.keys.first);
      }
      _markdownCache[source] = parsed;
    }
    return parsed;
  }

  /// Highlights source code for [filenameOrLang] into token spans via Rust
  /// `flm-markdown` (`HighlightSpan` / `TokenKind`).
  static List<FlmHighlightedLine> highlightFile(
    String filenameOrLang,
    String code,
  ) {
    if (debugSimulateParserUnavailable) {
      throw RustMarkdownBridgeUnavailableException(_errHighlighterUnavailable);
    }
    final String cacheKey = '$filenameOrLang\u0000$code';
    final List<FlmHighlightedLine>? cached = _highlightCache.remove(cacheKey);
    if (cached != null) {
      _highlightCache[cacheKey] = cached;
      return cached;
    }

    final String? nativeOrWasmJson = tryCallRustWasmHighlightFileJson(
      filenameOrLang,
      code,
    );
    if (nativeOrWasmJson == null || nativeOrWasmJson.isEmpty) {
      throw RustMarkdownBridgeUnavailableException(_errHighlighterUnavailable);
    }
    final List<FlmHighlightedLine> lines =
        FlmHighlightedLine.listFromJsonString(nativeOrWasmJson);

    if (code.length <= _maxSourceSizeForCache) {
      if (_highlightCache.length >= _maxHighlightCacheEntries) {
        _highlightCache.remove(_highlightCache.keys.first);
      }
      _highlightCache[cacheKey] = lines;
    }
    return lines;
  }

  /// Parses a LaTeX mathematical expression into a strongly-typed [`MathNode`] AST
  /// via Rust `flm-markdown::parse_latex`.
  static MathNode parseLatex(String latex) {
    if (debugSimulateParserUnavailable) {
      throw RustMarkdownBridgeUnavailableException(_errLatexUnavailable);
    }
    final MathNode? cached = _latexCache.remove(latex);
    if (cached != null) {
      _latexCache[latex] = cached;
      return cached;
    }

    final String? nativeOrWasmJson = tryCallRustWasmParseLatexJson(latex);
    if (nativeOrWasmJson == null || nativeOrWasmJson.isEmpty) {
      throw RustMarkdownBridgeUnavailableException(_errLatexUnavailable);
    }
    final Object? decoded = jsonDecode(nativeOrWasmJson);
    if (decoded is! Map<String, dynamic>) {
      throw FormatException(
        'Invalid MathNode JSON AST from Rust flm-markdown: $nativeOrWasmJson',
      );
    }
    final MathNode node = MathNode.fromJson(decoded);
    if (latex.length <= _maxSourceSizeForCache) {
      if (_latexCache.length >= _maxLatexCacheEntries) {
        _latexCache.remove(_latexCache.keys.first);
      }
      _latexCache[latex] = node;
    }
    return node;
  }

  /// Expands inline math inside a single text string into [`FlmMdInline`] nodes
  /// via Rust `flm-markdown::expand_inline_math_nodes`.
  static List<FlmMdInline> expandInlineMath(String text) {
    if (debugSimulateParserUnavailable) {
      throw RustMarkdownBridgeUnavailableException(_errInlineMathUnavailable);
    }
    final List<FlmMdInline>? cached = _inlineMathCache.remove(text);
    if (cached != null) {
      _inlineMathCache[text] = cached;
      return cached;
    }
    final String? nativeOrWasmJson = tryCallRustWasmExpandInlineMathJson(text);
    if (nativeOrWasmJson == null || nativeOrWasmJson.isEmpty) {
      throw RustMarkdownBridgeUnavailableException(_errInlineMathUnavailable);
    }
    final Object? decoded = jsonDecode(nativeOrWasmJson);
    if (decoded is List<dynamic>) {
      final List<FlmMdInline> expanded = decoded
          .map(
            (Object? item) => FlmMdInline.fromJson(item, alreadyEnriched: true),
          )
          .toList(growable: false);
      if (text.length <= _maxSourceSizeForCache) {
        if (_inlineMathCache.length >= _maxInlineMathCacheEntries) {
          _inlineMathCache.remove(_inlineMathCache.keys.first);
        }
        _inlineMathCache[text] = expanded;
      }
      return expanded;
    }
    throw FormatException(
      'Invalid EnrichedInline JSON array from Rust flm-markdown: $nativeOrWasmJson',
    );
  }

  /// Evaluates an [`FlmAsciiArtQuery`] in Rust `flm-markdown::AsciiArtQuery`.
  static bool classifyAsciiArt(FlmAsciiArtQuery query, String input) {
    if (debugSimulateParserUnavailable) {
      throw RustMarkdownBridgeUnavailableException(_errAsciiArtUnavailable);
    }
    final bool? result = tryCallRustWasmClassifyAsciiArt(query.mode, input);
    if (result == null) {
      throw RustMarkdownBridgeUnavailableException(_errAsciiArtUnavailable);
    }
    return result;
  }

  /// Extracts reader-mode Markdown and a `.md` filename from raw HTML or plain
  /// text via Rust `flm-markdown::reader::extract_reader_mode_markdown`.
  static FlmExtractedWebDocument extractReaderMarkdown(
    String url,
    String rawBody,
  ) {
    if (debugSimulateParserUnavailable) {
      throw RustMarkdownBridgeUnavailableException(
        _errReaderExtractorUnavailable,
      );
    }
    final String? nativeOrWasmJson = tryCallRustWasmExtractReaderMarkdownJson(
      url,
      rawBody,
    );
    if (nativeOrWasmJson == null || nativeOrWasmJson.isEmpty) {
      throw RustMarkdownBridgeUnavailableException(
        _errReaderExtractorUnavailable,
      );
    }
    final Object? decoded = jsonDecode(nativeOrWasmJson);
    if (decoded is Map<String, dynamic>) {
      return FlmExtractedWebDocument.fromJson(decoded);
    }
    throw FormatException(
      'Invalid ExtractedWebDocument JSON from Rust flm-markdown: $nativeOrWasmJson',
    );
  }

  static const String _rpcKeyType = 'type';
  static const String _rpcKeyOp = 'op';
  static const String _rpcKeyStatus = 'status';
  static const String _rpcKeyError = 'error';
  static const String _rpcKeyStdout = 'stdout';
  static const String _rpcKeyExitCode = 'exit_code';
  static const String _rpcTypeTerminalRpcError = 'terminal_rpc_error';
  static const String _rpcTypeRunScript = 'run_script';
  static const String _rpcTypeTerminalExec = 'terminal_exec';
  static const String _rpcStatusError = 'error';

  /// Optional test hook overriding WASM `terminalDispatchJson` payloads (`L168.A.1`).
  @visibleForTesting
  static String? Function(String requestJson)?
      debugOverrideTerminalDispatchJson;

  /// Returns `true` when the browser WASM `terminalDispatchJson` bridge or test override is ready.
  static bool get hasTerminalRpcBridge =>
      debugOverrideTerminalDispatchJson != null ||
      hasRustWasmTerminalDispatch();

  /// Awaits deferred hydration of the browser WASM bridge when running on Web.
  static Future<void> ensureWebBridgeLoaded() => ensureRustWasmMarkdownLoaded();

  /// Dispatches a terminal, tool-call, Python script (`MontyRepl`), or workspace VFS RPC
  /// to the Rust `flm-web` `WebTerminalSession` when running in the browser (`flm_web_bg.wasm`).
  ///
  /// Rejects `terminal_rpc_error` and non-interactive `status == "error"` payloads cleanly
  /// so domain callers never misinterpret RPC errors as valid default responses.
  static Map<String, dynamic>? tryDispatchTerminalRpc(
    Map<String, Object?> request,
  ) {
    final String encodedRequest = jsonEncode(request);
    final String? Function(String)? overrideFn =
        debugOverrideTerminalDispatchJson;
    final String? respJson = overrideFn != null
        ? overrideFn(encodedRequest)
        : tryCallRustWasmTerminalDispatchJson(encodedRequest);
    if (respJson == null || respJson.isEmpty) {
      return null;
    }
    final Object? decoded;
    try {
      decoded = jsonDecode(respJson);
    } on FormatException catch (err, stackTrace) {
      debugPrint(
        '[RustMarkdownBridge] Malformed JSON from terminalDispatchJson: $err\n$stackTrace',
      );
      return null;
    }
    if (decoded is! Map<String, dynamic>) {
      return null;
    }
    final Object? respType = decoded[_rpcKeyType];
    final Object? respStatus = decoded[_rpcKeyStatus];
    final bool isInteractiveShellResult =
        (request[_rpcKeyType] == _rpcTypeRunScript ||
                request[_rpcKeyType] == _rpcTypeTerminalExec) &&
            respType != _rpcTypeTerminalRpcError &&
            (decoded.containsKey(_rpcKeyExitCode) ||
                decoded.containsKey(_rpcKeyStdout));
    if (respType == _rpcTypeTerminalRpcError ||
        (respStatus == _rpcStatusError && !isInteractiveShellResult)) {
      debugPrint(
        '[RustMarkdownBridge] Rejected terminal RPC error payload for '
        '${request[_rpcKeyType] ?? request[_rpcKeyOp]}: '
        '${decoded[_rpcKeyError] ?? respJson}',
      );
      return null;
    }
    return decoded;
  }
}
