import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'package:flutter/foundation.dart';

/// Registered FRB synchronous bindings (`crates/flm-ffi/src/api/markdown.rs`, `L125.B.1`, `L139.A.3`).
class RustMarkdownFrbBindings {
  const RustMarkdownFrbBindings({
    required this.parseMarkdownAstJson,
    required this.parseMarkdownStreamingAstJson,
    required this.highlightSourceFileJson,
    required this.extractReaderMarkdownJson,
    this.parseMarkdownStreamingDeltaJson,
    this.disposeMarkdownStream,
    this.supportsStreamingDelta,
    this.isInitialized,
  });

  final String Function({required String markdown}) parseMarkdownAstJson;
  final String Function({required String markdown})
      parseMarkdownStreamingAstJson;
  final String Function({required String filenameOrLang, required String code})
      highlightSourceFileJson;
  final String Function({required String url, required String rawBody})
      extractReaderMarkdownJson;
  final String? Function({required int streamId, required String markdown})?
      parseMarkdownStreamingDeltaJson;
  final bool Function({required int streamId})? disposeMarkdownStream;
  final bool Function()? supportsStreamingDelta;
  final bool Function()? isInitialized;

  String renderMarkdown(String text) => parseMarkdownAstJson(markdown: text);

  String renderMarkdownStreaming(String text) =>
      parseMarkdownStreamingAstJson(markdown: text);

  String highlightFile(String filenameOrLang, String code) =>
      highlightSourceFileJson(filenameOrLang: filenameOrLang, code: code);

  String extractReaderModeMarkdown(String url, String rawBody) =>
      extractReaderMarkdownJson(url: url, rawBody: rawBody);

  static RustMarkdownFrbBindings? active;
}

const String _errWasmMarkdownUninitialized =
    'Rust flm_web_bg.wasm markdown bridge is not initialized.';
const String _jsMethodParseMarkdownStreamingDeltaJson =
    'parseMarkdownStreamingDeltaJson';
const String _jsMethodDisposeMarkdownStream = 'disposeMarkdownStream';

/// Web implementation of `createDefaultRustMarkdownFrbBindings` routing to `flm_web_bg.wasm`.
RustMarkdownFrbBindings createDefaultRustMarkdownFrbBindings({
  String Function(String url, String rawBody)? readerModeExtractor,
}) {
  return RustMarkdownFrbBindings(
    isInitialized: () => _rustBridgeObject() != null,
    parseMarkdownAstJson: ({required String markdown}) {
      final String? json = tryCallRustWasmParseMarkdownJson(markdown);
      if (json == null || json.isEmpty) {
        throw StateError(_errWasmMarkdownUninitialized);
      }
      return json;
    },
    parseMarkdownStreamingAstJson: ({required String markdown}) {
      final String? json = tryCallRustWasmParseMarkdownStreamingJson(markdown);
      if (json == null || json.isEmpty) {
        throw StateError(_errWasmMarkdownUninitialized);
      }
      return json;
    },
    parseMarkdownStreamingDeltaJson: ({
      required int streamId,
      required String markdown,
    }) =>
        tryCallRustWasmParseMarkdownStreamingDeltaJson(streamId, markdown),
    disposeMarkdownStream: ({required int streamId}) =>
        tryCallRustWasmDisposeMarkdownStream(streamId) ?? false,
    supportsStreamingDelta: hasRustStreamingDeltaBridge,
    highlightSourceFileJson: ({
      required String filenameOrLang,
      required String code,
    }) {
      final String? json =
          tryCallRustWasmHighlightFileJson(filenameOrLang, code);
      if (json == null || json.isEmpty) {
        throw StateError(_errWasmMarkdownUninitialized);
      }
      return json;
    },
    extractReaderMarkdownJson: ({
      required String url,
      required String rawBody,
    }) {
      if (readerModeExtractor != null) {
        return readerModeExtractor(url, rawBody);
      }
      final String? json =
          tryCallRustWasmExtractReaderMarkdownJson(url, rawBody);
      if (json == null || json.isEmpty) {
        throw StateError(_errWasmMarkdownUninitialized);
      }
      return json;
    },
  );
}

JSObject? _rustBridgeObject() {
  final raw = globalContext.getProperty<JSAny?>('__flm_rust_markdown'.toJS);
  if (raw != null && raw.isA<JSObject>()) {
    return raw as JSObject;
  }
  return null;
}

/// Returns `true` when the browser Rust WASM bridge (`globalThis.__flm_rust_markdown`) is initialized.
bool hasRustWasmTerminalDispatch() => _rustBridgeObject() != null;

/// Awaits deferred hydration of `globalThis.__flm_rust_markdown` via `__flm_ensure_rust_markdown()`.
Future<void> ensureRustWasmMarkdownLoaded() async {
  if (_rustBridgeObject() != null) {
    return;
  }
  final JSAny? ensureFn =
      globalContext.getProperty<JSAny?>('__flm_ensure_rust_markdown'.toJS);
  if (ensureFn == null || !ensureFn.isA<JSFunction>()) {
    return;
  }
  try {
    final JSAny? promise = globalContext.callMethodVarArgs<JSAny?>(
      '__flm_ensure_rust_markdown'.toJS,
      const <JSAny?>[],
    );
    if (promise != null && promise.isA<JSPromise<JSAny?>>()) {
      await (promise as JSPromise<JSAny?>).toDart;
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[RustMarkdownBridgeWeb] ensureRustWasmMarkdownLoaded failed: $err\n$stackTrace',
    );
  }
}

/// Calls `flm_parse_markdown_json` compiled from Rust `crates/flm-markdown` in `flm_web_bg.wasm`.
String? tryCallRustWasmParseMarkdownJson(String markdown) {
  final bridge = _rustBridgeObject();
  if (bridge == null) return null;
  try {
    final result = bridge.callMethodVarArgs<JSAny?>(
      'parseMarkdownJson'.toJS,
      <JSAny?>[markdown.toJS],
    );
    if (result != null && result.isA<JSString>()) {
      return (result as JSString).toDart;
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[RustMarkdownBridgeWeb] parseMarkdownJson failed: $err\n$stackTrace',
    );
    return null;
  }
  return null;
}

/// Calls `flm_parse_markdown_streaming_json` in `flm_web_bg.wasm`.
String? tryCallRustWasmParseMarkdownStreamingJson(String markdown) {
  final bridge = _rustBridgeObject();
  if (bridge == null) return null;
  try {
    final result = bridge.callMethodVarArgs<JSAny?>(
      'parseMarkdownStreamingJson'.toJS,
      <JSAny?>[markdown.toJS],
    );
    if (result != null && result.isA<JSString>()) {
      return (result as JSString).toDart;
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[RustMarkdownBridgeWeb] parseMarkdownStreamingJson failed: $err\n$stackTrace',
    );
    return null;
  }
  return null;
}

/// Returns `true` when the browser WASM bridge exposes incremental streaming delta entrypoints.
bool hasRustStreamingDeltaBridge() {
  final JSObject? bridge = _rustBridgeObject();
  if (bridge == null) {
    return false;
  }
  final JSAny? fn = bridge.getProperty<JSAny?>(
    _jsMethodParseMarkdownStreamingDeltaJson.toJS,
  );
  return fn != null && fn.isA<JSFunction>();
}

/// Calls `flm_parse_markdown_streaming_delta_json` in `flm_web_bg.wasm`.
String? tryCallRustWasmParseMarkdownStreamingDeltaJson(
  int streamId,
  String markdown,
) {
  final JSObject? bridge = _rustBridgeObject();
  if (bridge == null) return null;
  final JSAny? fn = bridge.getProperty<JSAny?>(
    _jsMethodParseMarkdownStreamingDeltaJson.toJS,
  );
  if (fn == null || !fn.isA<JSFunction>()) {
    return null;
  }
  try {
    final JSAny? result = bridge.callMethodVarArgs<JSAny?>(
      _jsMethodParseMarkdownStreamingDeltaJson.toJS,
      <JSAny?>[streamId.toJS, markdown.toJS],
    );
    if (result != null && result.isA<JSString>()) {
      return (result as JSString).toDart;
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[RustMarkdownBridgeWeb] parseMarkdownStreamingDeltaJson($streamId) failed: $err\n$stackTrace',
    );
    return null;
  }
  return null;
}

/// Calls `flm_dispose_markdown_stream` in `flm_web_bg.wasm`.
bool? tryCallRustWasmDisposeMarkdownStream(int streamId) {
  final JSObject? bridge = _rustBridgeObject();
  if (bridge == null) return null;
  final JSAny? fn = bridge.getProperty<JSAny?>(
    _jsMethodDisposeMarkdownStream.toJS,
  );
  if (fn == null || !fn.isA<JSFunction>()) {
    return null;
  }
  try {
    final JSAny? result = bridge.callMethodVarArgs<JSAny?>(
      _jsMethodDisposeMarkdownStream.toJS,
      <JSAny?>[streamId.toJS],
    );
    if (result != null && result.isA<JSBoolean>()) {
      return (result as JSBoolean).toDart;
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[RustMarkdownBridgeWeb] disposeMarkdownStream($streamId) failed: $err\n$stackTrace',
    );
    return null;
  }
  return null;
}

/// Calls `flm_highlight_file_json` compiled from Rust `crates/flm-markdown` in `flm_web_bg.wasm`.
String? tryCallRustWasmHighlightFileJson(String filenameOrLang, String code) {
  final bridge = _rustBridgeObject();
  if (bridge == null) return null;
  try {
    final result = bridge.callMethodVarArgs<JSAny?>(
      'highlightFileJson'.toJS,
      <JSAny?>[filenameOrLang.toJS, code.toJS],
    );
    if (result != null && result.isA<JSString>()) {
      return (result as JSString).toDart;
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[RustMarkdownBridgeWeb] highlightFileJson($filenameOrLang) failed: $err\n$stackTrace',
    );
    return null;
  }
  return null;
}

/// Calls `flm_extract_reader_markdown_json` compiled from Rust `crates/flm-markdown` in `flm_web_bg.wasm`.
String? tryCallRustWasmExtractReaderMarkdownJson(String url, String rawBody) {
  final bridge = _rustBridgeObject();
  if (bridge == null) return null;
  try {
    final result = bridge.callMethodVarArgs<JSAny?>(
      'extractReaderMarkdownJson'.toJS,
      <JSAny?>[url.toJS, rawBody.toJS],
    );
    if (result != null && result.isA<JSString>()) {
      return (result as JSString).toDart;
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[RustMarkdownBridgeWeb] extractReaderMarkdownJson($url) failed: $err\n$stackTrace',
    );
    return null;
  }
  return null;
}

/// Calls `flm_parse_latex_json` compiled from Rust `crates/flm-markdown` in `flm_web_bg.wasm`.
String? tryCallRustWasmParseLatexJson(String latex) {
  final bridge = _rustBridgeObject();
  if (bridge == null) return null;
  try {
    final result = bridge.callMethodVarArgs<JSAny?>(
      'parseLatexJson'.toJS,
      <JSAny?>[latex.toJS],
    );
    if (result != null && result.isA<JSString>()) {
      return (result as JSString).toDart;
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[RustMarkdownBridgeWeb] parseLatexJson failed: $err\n$stackTrace',
    );
    return null;
  }
  return null;
}

/// Calls `flm_expand_inline_math_json` compiled from Rust `crates/flm-markdown` in `flm_web_bg.wasm`.
String? tryCallRustWasmExpandInlineMathJson(String text) {
  final bridge = _rustBridgeObject();
  if (bridge == null) return null;
  try {
    final result = bridge.callMethodVarArgs<JSAny?>(
      'expandInlineMathJson'.toJS,
      <JSAny?>[text.toJS],
    );
    if (result != null && result.isA<JSString>()) {
      return (result as JSString).toDart;
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[RustMarkdownBridgeWeb] expandInlineMathJson failed: $err\n$stackTrace',
    );
    return null;
  }
  return null;
}

/// Calls `flm_classify_ascii_art` compiled from Rust `crates/flm-markdown` in `flm_web_bg.wasm`.
bool? tryCallRustWasmClassifyAsciiArt(int mode, String input) {
  final bridge = _rustBridgeObject();
  if (bridge == null) return null;
  try {
    final result = bridge.callMethodVarArgs<JSAny?>(
      'classifyAsciiArt'.toJS,
      <JSAny?>[mode.toJS, input.toJS],
    );
    if (result != null && result.isA<JSBoolean>()) {
      return (result as JSBoolean).toDart;
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[RustMarkdownBridgeWeb] classifyAsciiArt failed: $err\n$stackTrace',
    );
    return null;
  }
  return null;
}

/// Calls `flm_terminal_dispatch_json` compiled from Rust `crates/flm-web` (`WebTerminalSession`) in `flm_web_bg.wasm`.
String? tryCallRustWasmTerminalDispatchJson(String requestJson) {
  final bridge = _rustBridgeObject();
  if (bridge == null) return null;
  try {
    final result = bridge.callMethodVarArgs<JSAny?>(
      'terminalDispatchJson'.toJS,
      <JSAny?>[requestJson.toJS],
    );
    if (result != null && result.isA<JSString>()) {
      return (result as JSString).toDart;
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[RustMarkdownBridgeWeb] terminalDispatchJson failed: $err\n$stackTrace',
    );
    return null;
  }
  return null;
}
