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

const String _errStubMarkdownUninitialized =
    'Rust flm-markdown bridge is unavailable on stub platform.';

/// Stub for `createDefaultRustMarkdownFrbBindings` when `dart:io` is unavailable.
RustMarkdownFrbBindings createDefaultRustMarkdownFrbBindings({
  String Function(String url, String rawBody)? readerModeExtractor,
}) {
  return RustMarkdownFrbBindings(
    isInitialized: () => false,
    parseMarkdownAstJson: ({required String markdown}) =>
        throw StateError(_errStubMarkdownUninitialized),
    parseMarkdownStreamingAstJson: ({required String markdown}) =>
        throw StateError(_errStubMarkdownUninitialized),
    highlightSourceFileJson: ({
      required String filenameOrLang,
      required String code,
    }) =>
        throw StateError(_errStubMarkdownUninitialized),
    extractReaderMarkdownJson: ({
      required String url,
      required String rawBody,
    }) =>
        readerModeExtractor != null
            ? readerModeExtractor(url, rawBody)
            : throw StateError(_errStubMarkdownUninitialized),
  );
}

/// Native / Dart-VM stub when neither `dart:io` nor `dart:js_interop` is active (`L125.A.1`).
String? tryCallRustWasmParseMarkdownJson(String markdown) => null;

String? tryCallRustWasmParseMarkdownStreamingJson(String markdown) => null;

String? tryCallRustWasmParseMarkdownStreamingDeltaJson(
  int streamId,
  String markdown,
) =>
    null;

bool? tryCallRustWasmDisposeMarkdownStream(int streamId) => null;

bool hasRustStreamingDeltaBridge() => false;

String? tryCallRustWasmHighlightFileJson(String filenameOrLang, String code) =>
    null;

String? tryCallRustWasmExtractReaderMarkdownJson(String url, String rawBody) =>
    null;

String? tryCallRustWasmParseLatexJson(String latex) => null;

String? tryCallRustWasmExpandInlineMathJson(String text) => null;

bool? tryCallRustWasmClassifyAsciiArt(int mode, String input) => null;

String? tryCallRustWasmTerminalDispatchJson(String requestJson) => null;

bool hasRustWasmTerminalDispatch() => false;

Future<void> ensureRustWasmMarkdownLoaded() async {}
