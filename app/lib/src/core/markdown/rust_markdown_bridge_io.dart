import 'dart:convert';
import 'dart:ffi' as ffi;
import 'dart:io';

import 'package:ferrislm_app/src/core/services/flm_native_library_io.dart';
import 'package:ferrislm_app/src/rust/api/markdown.dart' as frb_markdown;
import 'package:ferrislm_app/src/rust/api/workspace/ssh_vault.dart'
    as frb_ssh_vault;
import 'package:ferrislm_app/src/rust/frb_generated.dart';
import 'package:flutter/foundation.dart';

typedef _LastJsonPtrNative = ffi.Pointer<ffi.Uint8> Function();
typedef _LastJsonPtrDart = ffi.Pointer<ffi.Uint8> Function();

typedef _UnarySliceNative = ffi.Size Function(
  ffi.Pointer<ffi.Uint8> ptr,
  ffi.Size len,
);
typedef _UnarySliceDart = int Function(
  ffi.Pointer<ffi.Uint8> ptr,
  int len,
);

typedef _BinarySliceNative = ffi.Size Function(
  ffi.Pointer<ffi.Uint8> ptr1,
  ffi.Size len1,
  ffi.Pointer<ffi.Uint8> ptr2,
  ffi.Size len2,
);
typedef _BinarySliceDart = int Function(
  ffi.Pointer<ffi.Uint8> ptr1,
  int len1,
  ffi.Pointer<ffi.Uint8> ptr2,
  int len2,
);

typedef _ClassifyAsciiArtNative = ffi.Uint8 Function(
  ffi.Uint8 mode,
  ffi.Pointer<ffi.Uint8> ptr,
  ffi.Size len,
);
typedef _ClassifyAsciiArtDart = int Function(
  int mode,
  ffi.Pointer<ffi.Uint8> ptr,
  int len,
);

typedef _StreamDeltaSliceNative = ffi.Size Function(
  ffi.Uint32 streamId,
  ffi.Pointer<ffi.Uint8> ptr,
  ffi.Size len,
);
typedef _StreamDeltaSliceDart = int Function(
  int streamId,
  ffi.Pointer<ffi.Uint8> ptr,
  int len,
);

typedef _DisposeStreamNative = ffi.Uint8 Function(ffi.Uint32 streamId);
typedef _DisposeStreamDart = int Function(int streamId);

class _NativeMarkdownCffiBindings {
  const _NativeMarkdownCffiBindings({
    required this.lastJsonPtr,
    required this.parseMarkdownAst,
    required this.parseMarkdownStreamingAst,
    required this.highlightSourceFile,
    required this.extractReaderMarkdown,
    required this.parseLatexAst,
    required this.expandInlineMath,
    required this.classifyAsciiArt,
    this.parseMarkdownStreamingDelta,
    this.disposeMarkdownStream,
  });

  final _LastJsonPtrDart lastJsonPtr;
  final _UnarySliceDart parseMarkdownAst;
  final _UnarySliceDart parseMarkdownStreamingAst;
  final _BinarySliceDart highlightSourceFile;
  final _BinarySliceDart extractReaderMarkdown;
  final _UnarySliceDart parseLatexAst;
  final _UnarySliceDart expandInlineMath;
  final _ClassifyAsciiArtDart classifyAsciiArt;
  final _StreamDeltaSliceDart? parseMarkdownStreamingDelta;
  final _DisposeStreamDart? disposeMarkdownStream;
}

_NativeMarkdownCffiBindings? _cachedCffi;
bool _cffiLookupAttempted = false;
bool _missingDeltaSymbolLogged = false;

String _canonicalMarkdownLibraryName() {
  if (Platform.isMacOS || Platform.isIOS) {
    return NativeFfiConstants.libFlmMarkdownDylib;
  }
  if (Platform.isWindows) {
    return NativeFfiConstants.flmMarkdownDll;
  }
  return NativeFfiConstants.libFlmMarkdownSo;
}

_NativeMarkdownCffiBindings? _resolveCffiBindings() {
  if (_cffiLookupAttempted) {
    return _cachedCffi;
  }
  _cffiLookupAttempted = true;

  if (!RustLib.instance.initialized || FlmNativeLibrary.instance.isLoaded) {
    try {
      final _NativeMarkdownCffiBindings bound = _bindFromDylib(
        FlmNativeLibrary.instance.dynamicLibrary,
      );
      _cachedCffi = bound;
      return bound;
    } on Object catch (err) {
      debugPrint(
        '[RustMarkdownBridgeIo] FlmNativeLibrary missing markdown C-FFI symbols, probing candidate paths: $err',
      );
    }
  }

  final List<String> candidates = <String>[
    ...FlmNativeLibrary.instance.buildCandidatePaths(
      _canonicalMarkdownLibraryName(),
      cargoTargetDir:
          Platform.environment[NativeFfiConstants.envCargoTargetDir],
    ),
    ...FlmNativeLibrary.instance.buildCandidatePaths(
      FlmNativeLibrary.canonicalLibraryName(),
      cargoTargetDir:
          Platform.environment[NativeFfiConstants.envCargoTargetDir],
      explicitLibraryPath:
          Platform.environment[NativeFfiConstants.envLibFlmFfiPath],
    ),
  ];

  for (final String candidate in candidates) {
    final File f = File(candidate);
    if (!f.existsSync()) {
      continue;
    }
    try {
      final ffi.DynamicLibrary dylib = ffi.DynamicLibrary.open(f.absolute.path);
      final _NativeMarkdownCffiBindings bound = _bindFromDylib(dylib);
      _cachedCffi = bound;
      return bound;
    } on Object catch (err) {
      debugPrint(
        '[RustMarkdownBridgeIo] Candidate ${f.path} skipped: $err',
      );
    }
  }

  return null;
}

_NativeMarkdownCffiBindings _bindFromDylib(ffi.DynamicLibrary dylib) {
  return _NativeMarkdownCffiBindings(
    lastJsonPtr: dylib.lookupFunction<_LastJsonPtrNative, _LastJsonPtrDart>(
      NativeFfiConstants.symbolLastMarkdownJsonPtr,
    ),
    parseMarkdownAst: dylib.lookupFunction<_UnarySliceNative, _UnarySliceDart>(
      NativeFfiConstants.symbolParseMarkdownAst,
    ),
    parseMarkdownStreamingAst:
        dylib.lookupFunction<_UnarySliceNative, _UnarySliceDart>(
      NativeFfiConstants.symbolParseMarkdownStreamingAst,
    ),
    highlightSourceFile:
        dylib.lookupFunction<_BinarySliceNative, _BinarySliceDart>(
      NativeFfiConstants.symbolHighlightSourceFile,
    ),
    extractReaderMarkdown:
        dylib.lookupFunction<_BinarySliceNative, _BinarySliceDart>(
      NativeFfiConstants.symbolExtractReaderMarkdown,
    ),
    parseLatexAst: dylib.lookupFunction<_UnarySliceNative, _UnarySliceDart>(
      NativeFfiConstants.symbolParseLatexAst,
    ),
    expandInlineMath: dylib.lookupFunction<_UnarySliceNative, _UnarySliceDart>(
      NativeFfiConstants.symbolExpandInlineMath,
    ),
    classifyAsciiArt:
        dylib.lookupFunction<_ClassifyAsciiArtNative, _ClassifyAsciiArtDart>(
      NativeFfiConstants.symbolClassifyAsciiArt,
    ),
    parseMarkdownStreamingDelta: dylib.providesSymbol(
      NativeFfiConstants.symbolParseMarkdownStreamingDelta,
    )
        ? dylib.lookupFunction<_StreamDeltaSliceNative, _StreamDeltaSliceDart>(
            NativeFfiConstants.symbolParseMarkdownStreamingDelta,
          )
        : null,
    disposeMarkdownStream: dylib.providesSymbol(
      NativeFfiConstants.symbolDisposeMarkdownStream,
    )
        ? dylib.lookupFunction<_DisposeStreamNative, _DisposeStreamDart>(
            NativeFfiConstants.symbolDisposeMarkdownStream,
          )
        : null,
  );
}

String? _invokeStreamDeltaCffi(
  _StreamDeltaSliceDart fn,
  _LastJsonPtrDart ptrFn,
  int streamId,
  String s,
) {
  final Uint8List bytes = utf8.encode(s);
  final ffi.Pointer<ffi.Uint8> buf =
      FlmNativeLibrary.instance.malloc(bytes.length + 1);
  try {
    if (bytes.isNotEmpty) {
      buf.asTypedList(bytes.length).setAll(0, bytes);
    }
    buf[bytes.length] = 0;
    final int respLen = fn(streamId, buf, bytes.length);
    if (respLen <= 0) {
      return '';
    }
    final ffi.Pointer<ffi.Uint8> respPtr = ptrFn();
    return utf8.decode(respPtr.asTypedList(respLen), allowMalformed: true);
  } finally {
    FlmNativeLibrary.instance.free(buf);
  }
}

String? _invokeUnaryCffi(_UnarySliceDart fn, _LastJsonPtrDart ptrFn, String s) {
  final Uint8List bytes = utf8.encode(s);
  final ffi.Pointer<ffi.Uint8> buf =
      FlmNativeLibrary.instance.malloc(bytes.length + 1);
  try {
    if (bytes.isNotEmpty) {
      buf.asTypedList(bytes.length).setAll(0, bytes);
    }
    buf[bytes.length] = 0;
    final int respLen = fn(buf, bytes.length);
    if (respLen <= 0) {
      return '';
    }
    final ffi.Pointer<ffi.Uint8> respPtr = ptrFn();
    return utf8.decode(respPtr.asTypedList(respLen), allowMalformed: true);
  } finally {
    FlmNativeLibrary.instance.free(buf);
  }
}

String? _invokeBinaryCffi(
  _BinarySliceDart fn,
  _LastJsonPtrDart ptrFn,
  String s1,
  String s2,
) {
  final Uint8List b1 = utf8.encode(s1);
  final Uint8List b2 = utf8.encode(s2);
  final ffi.Pointer<ffi.Uint8> buf1 =
      FlmNativeLibrary.instance.malloc(b1.length + 1);
  final ffi.Pointer<ffi.Uint8> buf2 =
      FlmNativeLibrary.instance.malloc(b2.length + 1);
  try {
    if (b1.isNotEmpty) {
      buf1.asTypedList(b1.length).setAll(0, b1);
    }
    buf1[b1.length] = 0;
    if (b2.isNotEmpty) {
      buf2.asTypedList(b2.length).setAll(0, b2);
    }
    buf2[b2.length] = 0;
    final int respLen = fn(buf1, b1.length, buf2, b2.length);
    if (respLen <= 0) {
      return '';
    }
    final ffi.Pointer<ffi.Uint8> respPtr = ptrFn();
    return utf8.decode(respPtr.asTypedList(respLen), allowMalformed: true);
  } finally {
    FlmNativeLibrary.instance.free(buf1);
    FlmNativeLibrary.instance.free(buf2);
  }
}

/// Optional test/runtime override for synchronous Markdown AST JSON parsing on native (`dart.library.io`).
String Function(String markdown)? debugOverrideParseMarkdownAstJson;

/// Optional test/runtime override for synchronous streaming Markdown AST JSON parsing on native (`dart.library.io`).
String Function(String markdown)? debugOverrideParseMarkdownStreamingAstJson;

/// Optional test/runtime override for synchronous incremental streaming Markdown delta JSON on native (`dart.library.io`).
String Function(int streamId, String markdown)?
    debugOverrideParseMarkdownStreamingDeltaJson;

/// Optional test/runtime override for disposing an incremental streaming Markdown handle on native (`dart.library.io`).
bool Function(int streamId)? debugOverrideDisposeMarkdownStream;

/// Optional test/runtime override for synchronous syntax highlighting JSON on native (`dart.library.io`).
String Function(String filenameOrLang, String code)?
    debugOverrideHighlightSourceFileJson;

/// Optional test/runtime override for synchronous reader-mode HTML extraction JSON on native (`dart.library.io`).
String Function(String url, String rawBody)?
    debugOverrideExtractReaderMarkdownJson;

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

const String _errIoBridgeUninitialized =
    'Rust flm-markdown native FFI is not initialized.';
const String _backtickFence = '```';
const String _tildeFence = '~~~';
const String _displayDollarDelim = r'$$';
const String _displayBracketOpen = r'\[';
const String _displayBracketClose = r'\]';
const int _minFenceRun = 3;
const int _spaceCodeUnit = 0x20;
const int _tabCodeUnit = 0x09;
const int _gtCodeUnit = 0x3E;
const int _backtickCodeUnit = 0x60;
const int _tildeCodeUnit = 0x7E;

bool? _cachedIsFrbMockActive;

/// Resets cached native C-FFI and FRB mock-detection state for hermetic tests.
@visibleForTesting
void resetForTesting() {
  _cachedIsFrbMockActive = null;
  _cffiLookupAttempted = false;
  _missingDeltaSymbolLogged = false;
  _cachedCffi = null;
  debugOverrideParseMarkdownAstJson = null;
  debugOverrideParseMarkdownStreamingAstJson = null;
  debugOverrideParseMarkdownStreamingDeltaJson = null;
  debugOverrideDisposeMarkdownStream = null;
  debugOverrideHighlightSourceFileJson = null;
  debugOverrideExtractReaderMarkdownJson = null;
  RustMarkdownFrbBindings.active = null;
}

bool _isFrbMockActive() {
  if (!RustLib.instance.initialized) {
    _cachedIsFrbMockActive = null;
    return false;
  }
  final bool? cached = _cachedIsFrbMockActive;
  if (cached != null) {
    return cached;
  }
  bool isMock;
  try {
    final String digest = frb_ssh_vault.computeSha256Hex(bytes: const <int>[]);
    isMock = digest.isEmpty;
  } on Object catch (err) {
    debugPrint('[RustMarkdownBridgeIo] FRB mock API active: $err');
    isMock = true;
  }
  _cachedIsFrbMockActive = isMock;
  return isMock;
}

String? _renderMarkdownJsonWithMockFallback(
  String markdown, {
  required bool streaming,
}) {
  final bool initialized = RustLib.instance.initialized;
  if (initialized && _isFrbMockActive()) {
    try {
      final String input =
          streaming ? _stabilizeStreamingMarkdownFallback(markdown) : markdown;
      final frb_markdown.MdDocumentDto dto = frb_markdown.renderMarkdown(
        text: input,
      );
      return _mdDocumentDtoToJsonString(dto);
    } on Object catch (err) {
      final _NativeMarkdownCffiBindings? fallbackCffi = _resolveCffiBindings();
      if (fallbackCffi != null) {
        final String? json = _invokeUnaryCffi(
          streaming
              ? fallbackCffi.parseMarkdownStreamingAst
              : fallbackCffi.parseMarkdownAst,
          fallbackCffi.lastJsonPtr,
          markdown,
        );
        if (json != null && json.isNotEmpty) {
          return json;
        }
      }
      debugPrint(
        '[RustMarkdownBridgeIo] Mock renderMarkdown failed without C-FFI fallback: $err',
      );
      rethrow;
    }
  }
  final _NativeMarkdownCffiBindings? cffi = _resolveCffiBindings();
  if (cffi != null) {
    final String? json = _invokeUnaryCffi(
      streaming ? cffi.parseMarkdownStreamingAst : cffi.parseMarkdownAst,
      cffi.lastJsonPtr,
      markdown,
    );
    if (json != null && json.isNotEmpty) {
      return json;
    }
  }
  if (initialized) {
    final String input =
        streaming ? _stabilizeStreamingMarkdownFallback(markdown) : markdown;
    final frb_markdown.MdDocumentDto dto = frb_markdown.renderMarkdown(
      text: input,
    );
    return _mdDocumentDtoToJsonString(dto);
  }
  return null;
}

String? _highlightCodeJsonWithMockFallback(
  String filenameOrLang,
  String code,
) {
  final bool initialized = RustLib.instance.initialized;
  if (initialized && _isFrbMockActive()) {
    try {
      final List<frb_markdown.HighlightedLineDto> lines =
          frb_markdown.renderHighlightedCode(
        language: filenameOrLang,
        code: code,
      );
      return _highlightedLinesDtoToJsonString(lines);
    } on Object catch (err) {
      final _NativeMarkdownCffiBindings? fallbackCffi = _resolveCffiBindings();
      if (fallbackCffi != null) {
        final String? json = _invokeBinaryCffi(
          fallbackCffi.highlightSourceFile,
          fallbackCffi.lastJsonPtr,
          filenameOrLang,
          code,
        );
        if (json != null && json.isNotEmpty) {
          return json;
        }
      }
      debugPrint(
        '[RustMarkdownBridgeIo] Mock renderHighlightedCode failed without C-FFI fallback: $err',
      );
      rethrow;
    }
  }
  final _NativeMarkdownCffiBindings? cffi = _resolveCffiBindings();
  if (cffi != null) {
    final String? json = _invokeBinaryCffi(
      cffi.highlightSourceFile,
      cffi.lastJsonPtr,
      filenameOrLang,
      code,
    );
    if (json != null && json.isNotEmpty) {
      return json;
    }
  }
  if (initialized) {
    final List<frb_markdown.HighlightedLineDto> lines =
        frb_markdown.renderHighlightedCode(
      language: filenameOrLang,
      code: code,
    );
    return _highlightedLinesDtoToJsonString(lines);
  }
  return null;
}

String _stripContainerPrefix(String line) {
  int idx = 0;
  while (idx < line.length) {
    final int cu = line.codeUnitAt(idx);
    if (cu == _spaceCodeUnit || cu == _tabCodeUnit || cu == _gtCodeUnit) {
      idx++;
    } else {
      break;
    }
  }
  return idx == 0 ? line : line.substring(idx);
}

int _countLeadingChar(String text, int targetCodeUnit) {
  int count = 0;
  while (count < text.length && text.codeUnitAt(count) == targetCodeUnit) {
    count++;
  }
  return count;
}

String _stabilizeStreamingMarkdownFallback(String source) {
  if (!source.contains(_backtickFence) &&
      !source.contains(_tildeFence) &&
      !source.contains(_displayDollarDelim) &&
      !source.contains(_displayBracketOpen)) {
    return source;
  }
  (String, int)? inFence;
  String? openDisplayMath;

  for (final String rawLine in source.split('\n')) {
    final String line = rawLine.endsWith('\r')
        ? rawLine.substring(0, rawLine.length - 1)
        : rawLine;
    final String trimmedStart = _stripContainerPrefix(line);
    if (inFence != null) {
      final (String fenceCh, int fenceLen) = inFence;
      final int run = _countLeadingChar(trimmedStart, fenceCh.codeUnitAt(0));
      if (run >= fenceLen && trimmedStart.substring(run).trim().isEmpty) {
        inFence = null;
      }
      continue;
    }
    if (trimmedStart.isNotEmpty) {
      final int firstCu = trimmedStart.codeUnitAt(0);
      if (firstCu == _backtickCodeUnit || firstCu == _tildeCodeUnit) {
        final int run = _countLeadingChar(trimmedStart, firstCu);
        if (run >= _minFenceRun) {
          final String rest = trimmedStart.substring(run);
          if (!(firstCu == _backtickCodeUnit && rest.contains('`'))) {
            inFence = (String.fromCharCode(firstCu), run);
            openDisplayMath = null;
            continue;
          }
        }
      }
    }
    final String trimmed = trimmedStart.trim();
    if (trimmed.isEmpty) {
      openDisplayMath = null;
      continue;
    }
    if (openDisplayMath != null) {
      if (trimmed.endsWith(openDisplayMath)) {
        openDisplayMath = null;
      }
      continue;
    }
    if (trimmed.startsWith(_displayDollarDelim)) {
      if (!trimmed
          .substring(_displayDollarDelim.length)
          .contains(_displayDollarDelim)) {
        openDisplayMath = _displayDollarDelim;
      }
    } else if (trimmed.startsWith(_displayBracketOpen) &&
        !trimmed
            .substring(_displayBracketOpen.length)
            .contains(_displayBracketClose)) {
      openDisplayMath = _displayBracketClose;
    }
  }

  if (inFence != null) {
    final (String fenceCh, int fenceLen) = inFence;
    return '$source\n${fenceCh * fenceLen}';
  }
  if (openDisplayMath != null) {
    return '$source\n$openDisplayMath';
  }
  return source;
}

/// Creates the default [`RustMarkdownFrbBindings`] wired directly to native C-FFI
/// (`flm_ffi_parse_markdown_ast`, `flm_ffi_parse_markdown_streaming_ast`,
/// `flm_ffi_highlight_source_file`) whenever `libflm_ffi` / `libflm_markdown` is available,
/// falling back to FRB DTO conversion only in pure mock tests (`L139.A.3`, `L177.C.1`).
RustMarkdownFrbBindings createDefaultRustMarkdownFrbBindings({
  String Function(String url, String rawBody)? readerModeExtractor,
}) {
  return RustMarkdownFrbBindings(
    isInitialized: () =>
        _resolveCffiBindings() != null || RustLib.instance.initialized,
    parseMarkdownAstJson: ({required String markdown}) {
      final String? json = _renderMarkdownJsonWithMockFallback(
        markdown,
        streaming: false,
      );
      if (json != null) {
        return json;
      }
      throw StateError(_errIoBridgeUninitialized);
    },
    parseMarkdownStreamingAstJson: ({required String markdown}) {
      final String? json = _renderMarkdownJsonWithMockFallback(
        markdown,
        streaming: true,
      );
      if (json != null) {
        return json;
      }
      throw StateError(_errIoBridgeUninitialized);
    },
    parseMarkdownStreamingDeltaJson: ({
      required int streamId,
      required String markdown,
    }) =>
        _invokeCffiStreamingDelta(streamId, markdown),
    disposeMarkdownStream: ({required int streamId}) =>
        _invokeCffiDisposeStream(streamId) ?? false,
    supportsStreamingDelta: () =>
        !(RustLib.instance.initialized && _isFrbMockActive()) &&
        _resolveCffiBindings()?.parseMarkdownStreamingDelta != null,
    highlightSourceFileJson: ({
      required String filenameOrLang,
      required String code,
    }) {
      final String? json = _highlightCodeJsonWithMockFallback(
        filenameOrLang,
        code,
      );
      if (json != null) {
        return json;
      }
      throw StateError(_errIoBridgeUninitialized);
    },
    extractReaderMarkdownJson: ({
      required String url,
      required String rawBody,
    }) {
      if (readerModeExtractor != null) {
        return readerModeExtractor(url, rawBody);
      }
      final _NativeMarkdownCffiBindings? cffi = _resolveCffiBindings();
      if (cffi != null) {
        final String? extracted = _invokeBinaryCffi(
          cffi.extractReaderMarkdown,
          cffi.lastJsonPtr,
          url,
          rawBody,
        );
        if (extracted != null && extracted.isNotEmpty) {
          return extracted;
        }
      }
      throw StateError(
        'Native C-FFI bindings for flm_ffi_extract_reader_markdown are unavailable.',
      );
    },
  );
}

/// Synchronous native FFI binding for `parse_markdown_ast_json` (`crates/flm-ffi/src/api/markdown.rs`, `L125.B.1`, `L177.C.1`).
String? parseMarkdownAstJson(String markdown) {
  final String Function(String)? overrideFn = debugOverrideParseMarkdownAstJson;
  if (overrideFn != null) {
    return overrideFn(markdown);
  }
  final RustMarkdownFrbBindings? bindings = RustMarkdownFrbBindings.active;
  if (bindings != null) {
    if (!(bindings.isInitialized?.call() ?? true)) {
      return null;
    }
    return bindings.parseMarkdownAstJson(markdown: markdown);
  }
  return _renderMarkdownJsonWithMockFallback(markdown, streaming: false);
}

/// Synchronous native FFI binding for `parse_markdown_streaming_ast_json` (`crates/flm-ffi/src/api/markdown.rs`, `L125.B.1`, `L177.C.1`).
String? parseMarkdownStreamingAstJson(String markdown) {
  final String Function(String)? overrideFn =
      debugOverrideParseMarkdownStreamingAstJson;
  if (overrideFn != null) {
    return overrideFn(markdown);
  }
  final RustMarkdownFrbBindings? bindings = RustMarkdownFrbBindings.active;
  if (bindings != null) {
    if (!(bindings.isInitialized?.call() ?? true)) {
      return null;
    }
    return bindings.parseMarkdownStreamingAstJson(markdown: markdown);
  }
  return _renderMarkdownJsonWithMockFallback(markdown, streaming: true);
}

/// Synchronous native FFI binding for `highlight_source_file_json` (`crates/flm-ffi/src/api/markdown.rs`, `L125.B.1`, `L177.C.1`).
String? highlightSourceFileJson(String filenameOrLang, String code) {
  final String Function(String, String)? overrideFn =
      debugOverrideHighlightSourceFileJson;
  if (overrideFn != null) {
    return overrideFn(filenameOrLang, code);
  }
  final RustMarkdownFrbBindings? bindings = RustMarkdownFrbBindings.active;
  if (bindings != null) {
    if (!(bindings.isInitialized?.call() ?? true)) {
      return null;
    }
    return bindings.highlightSourceFileJson(
      filenameOrLang: filenameOrLang,
      code: code,
    );
  }
  return _highlightCodeJsonWithMockFallback(filenameOrLang, code);
}

/// Synchronous native FFI binding for `extract_reader_markdown_json` (`crates/flm-ffi/src/api/markdown.rs`, `L125.B.1`).
String? extractReaderMarkdownJson(String url, String rawBody) {
  final String Function(String, String)? overrideFn =
      debugOverrideExtractReaderMarkdownJson;
  if (overrideFn != null) {
    return overrideFn(url, rawBody);
  }
  final RustMarkdownFrbBindings? bindings = RustMarkdownFrbBindings.active;
  if (bindings != null) {
    if (!(bindings.isInitialized?.call() ?? true)) {
      return null;
    }
    return bindings.extractReaderMarkdownJson(url: url, rawBody: rawBody);
  }
  final _NativeMarkdownCffiBindings? cffi = _resolveCffiBindings();
  if (cffi != null) {
    return _invokeBinaryCffi(
      cffi.extractReaderMarkdown,
      cffi.lastJsonPtr,
      url,
      rawBody,
    );
  }
  return null;
}

/// Synchronous native FFI binding for `flm_ffi_parse_latex_ast`.
String? parseLatexAstJson(String latex) {
  final _NativeMarkdownCffiBindings? cffi = _resolveCffiBindings();
  if (cffi != null) {
    return _invokeUnaryCffi(cffi.parseLatexAst, cffi.lastJsonPtr, latex);
  }
  return null;
}

/// Synchronous native FFI binding for `flm_ffi_expand_inline_math`.
String? expandInlineMathJson(String text) {
  final _NativeMarkdownCffiBindings? cffi = _resolveCffiBindings();
  if (cffi != null) {
    return _invokeUnaryCffi(cffi.expandInlineMath, cffi.lastJsonPtr, text);
  }
  return null;
}

/// Synchronous native FFI binding for `flm_ffi_classify_ascii_art`.
bool? classifyAsciiArtFfi(int mode, String input) {
  final _NativeMarkdownCffiBindings? cffi = _resolveCffiBindings();
  if (cffi == null) {
    return null;
  }
  final Uint8List bytes = utf8.encode(input);
  final ffi.Pointer<ffi.Uint8> buf =
      FlmNativeLibrary.instance.malloc(bytes.length + 1);
  try {
    if (bytes.isNotEmpty) {
      buf.asTypedList(bytes.length).setAll(0, bytes);
    }
    buf[bytes.length] = 0;
    final int res = cffi.classifyAsciiArt(mode, buf, bytes.length);
    return res != 0;
  } finally {
    FlmNativeLibrary.instance.free(buf);
  }
}

/// Entrypoint consumed by `RustMarkdownBridge.parseMarkdown` when imported on `dart.library.io` (`L125.B.1`).
String? tryCallRustWasmParseMarkdownJson(String markdown) =>
    parseMarkdownAstJson(markdown);

/// Entrypoint consumed by `RustMarkdownBridge.parseStreaming` when imported on `dart.library.io` (`L139.A.3`).
String? tryCallRustWasmParseMarkdownStreamingJson(String markdown) =>
    parseMarkdownStreamingAstJson(markdown);

String? _invokeCffiStreamingDelta(int streamId, String markdown) {
  if (RustLib.instance.initialized && _isFrbMockActive()) {
    return null;
  }
  final _NativeMarkdownCffiBindings? cffi = _resolveCffiBindings();
  if (cffi == null) {
    return null;
  }
  final _StreamDeltaSliceDart? deltaFn = cffi.parseMarkdownStreamingDelta;
  if (deltaFn == null) {
    if (!_missingDeltaSymbolLogged) {
      _missingDeltaSymbolLogged = true;
      debugPrint(
        '[RustMarkdownBridgeIo] Prebuilt native library lacks '
        '${NativeFfiConstants.symbolParseMarkdownStreamingDelta}; '
        'using full-snapshot streaming path until rebuilt.',
      );
    }
    return null;
  }
  final String? json = _invokeStreamDeltaCffi(
    deltaFn,
    cffi.lastJsonPtr,
    streamId,
    markdown,
  );
  if (json != null && json.isNotEmpty) {
    return json;
  }
  return null;
}

bool? _invokeCffiDisposeStream(int streamId) {
  final _NativeMarkdownCffiBindings? cffi = _resolveCffiBindings();
  final _DisposeStreamDart? disposeFn = cffi?.disposeMarkdownStream;
  if (disposeFn == null) {
    return null;
  }
  return disposeFn(streamId) != 0;
}

/// Synchronous native FFI binding for `flm_ffi_parse_markdown_streaming_delta`.
String? parseMarkdownStreamingDeltaJson(int streamId, String markdown) {
  final String Function(int, String)? overrideFn =
      debugOverrideParseMarkdownStreamingDeltaJson;
  if (overrideFn != null) {
    return overrideFn(streamId, markdown);
  }
  if (debugOverrideParseMarkdownStreamingAstJson != null) {
    return null;
  }
  final RustMarkdownFrbBindings? bindings = RustMarkdownFrbBindings.active;
  if (bindings != null) {
    if (!(bindings.isInitialized?.call() ?? true)) {
      return null;
    }
    final String? Function({required int streamId, required String markdown})?
        deltaBinding = bindings.parseMarkdownStreamingDeltaJson;
    if (deltaBinding != null) {
      return deltaBinding(streamId: streamId, markdown: markdown);
    }
    return null;
  }
  return _invokeCffiStreamingDelta(streamId, markdown);
}

/// Synchronous native FFI binding for `flm_ffi_dispose_markdown_stream`.
bool? disposeMarkdownStreamFfi(int streamId) {
  final bool Function(int)? overrideFn = debugOverrideDisposeMarkdownStream;
  if (overrideFn != null) {
    return overrideFn(streamId);
  }
  final RustMarkdownFrbBindings? bindings = RustMarkdownFrbBindings.active;
  if (bindings != null) {
    final bool Function({required int streamId})? disposeBinding =
        bindings.disposeMarkdownStream;
    if (disposeBinding != null) {
      return disposeBinding(streamId: streamId);
    }
    return null;
  }
  return _invokeCffiDisposeStream(streamId);
}

/// Entrypoint consumed by `RustMarkdownBridge.tryParseMarkdownStreamingDelta` on `dart.library.io`.
String? tryCallRustWasmParseMarkdownStreamingDeltaJson(
  int streamId,
  String markdown,
) =>
    parseMarkdownStreamingDeltaJson(streamId, markdown);

/// Entrypoint consumed by `RustMarkdownBridge.disposeMarkdownStream` on `dart.library.io`.
bool? tryCallRustWasmDisposeMarkdownStream(int streamId) =>
    disposeMarkdownStreamFfi(streamId);

/// Returns `true` when incremental streaming Markdown delta bindings are active on `dart.library.io`.
bool hasRustStreamingDeltaBridge() {
  if (debugOverrideParseMarkdownStreamingDeltaJson != null) {
    return true;
  }
  if (debugOverrideParseMarkdownStreamingAstJson != null) {
    return false;
  }
  final RustMarkdownFrbBindings? bindings = RustMarkdownFrbBindings.active;
  if (bindings != null) {
    if (!(bindings.isInitialized?.call() ?? true)) {
      return false;
    }
    final bool Function()? customCheck = bindings.supportsStreamingDelta;
    if (customCheck != null) {
      return customCheck();
    }
    return bindings.parseMarkdownStreamingDeltaJson != null;
  }
  if (RustLib.instance.initialized && _isFrbMockActive()) {
    return false;
  }
  return _resolveCffiBindings()?.parseMarkdownStreamingDelta != null;
}

/// Entrypoint consumed by `RustMarkdownBridge.highlightFile` when imported on `dart.library.io` (`L125.B.1`).
String? tryCallRustWasmHighlightFileJson(String filenameOrLang, String code) =>
    highlightSourceFileJson(filenameOrLang, code);

/// Entrypoint consumed by `RustMarkdownBridge.extractReaderMarkdown` when imported on `dart.library.io` (`L125.B.1`).
String? tryCallRustWasmExtractReaderMarkdownJson(String url, String rawBody) =>
    extractReaderMarkdownJson(url, rawBody);

/// Entrypoint consumed by `RustMarkdownBridge.parseLatex` when imported on `dart.library.io`.
String? tryCallRustWasmParseLatexJson(String latex) => parseLatexAstJson(latex);

/// Entrypoint consumed by `RustMarkdownBridge.expandInlineMath` when imported on `dart.library.io`.
String? tryCallRustWasmExpandInlineMathJson(String text) =>
    expandInlineMathJson(text);

/// Entrypoint consumed by `RustMarkdownBridge.classifyAsciiArt` when imported on `dart.library.io`.
bool? tryCallRustWasmClassifyAsciiArt(int mode, String input) =>
    classifyAsciiArtFfi(mode, input);

/// Serializes a structured Markdown AST block list into the canonical `flm_markdown::MdDocument` JSON format.
String encodeMdDocumentBlocksJson(List<Map<String, Object?>> blocks) =>
    jsonEncode(<String, Object?>{'blocks': blocks});

String _mdDocumentDtoToJsonString(frb_markdown.MdDocumentDto dto) =>
    jsonEncode(<String, Object?>{
      'blocks': dto.blocks.map(_mdBlockDtoToJson).toList(growable: false),
    });

Object _mdBlockDtoToJson(frb_markdown.MdBlockDto block) => block.when(
      paragraph: (List<frb_markdown.MdInlineDto> inlines) => <String, Object?>{
        'Paragraph': <String, Object?>{'inlines': _inlinesJson(inlines)},
      },
      heading: (
        frb_markdown.MdHeadingLevelDto level,
        List<frb_markdown.MdInlineDto> inlines,
      ) =>
          <String, Object?>{
        'Heading': <String, Object?>{
          'level': level.name.toUpperCase(),
          'inlines': _inlinesJson(inlines),
        },
      },
      codeBlock: (
        String? language,
        List<frb_markdown.HighlightedLineDto> lines,
      ) =>
          <String, Object?>{
        'CodeBlock': <String, Object?>{
          'language': (language == null || language.trim().isEmpty)
              ? 'Plain'
              : <String, Object?>{'Named': language.trim()},
          'lines': lines.map(_highlightedLineDtoToJson).toList(growable: false),
        },
      },
      blockQuote: (frb_markdown.MdNestedBlocksDto content) => <String, Object?>{
        'BlockQuote': <String, Object?>{
          'blocks':
              content.blocks.map(_mdBlockDtoToJson).toList(growable: false),
        },
      },
      list: (
        frb_markdown.MdListKindDto kind,
        List<frb_markdown.MdListItemDto> items,
      ) =>
          <String, Object?>{
        'List': <String, Object?>{
          'kind': kind.when(
            bulleted: () => 'Bullet',
            numbered: (BigInt start) => <String, Object?>{
              'Numbered': <String, Object?>{'start': start.toInt()},
            },
          ),
          'items': items
              .map(
                (frb_markdown.MdListItemDto item) => <String, Object?>{
                  'task': switch (item.task) {
                    null => null,
                    frb_markdown.MdTaskStateDto.done => 'Done',
                    frb_markdown.MdTaskStateDto.todo => 'Todo',
                  },
                  'blocks': item.blocks
                      .map(_mdBlockDtoToJson)
                      .toList(growable: false),
                },
              )
              .toList(growable: false),
        },
      },
      table: (
        List<frb_markdown.MdColumnAlignmentDto> alignments,
        List<frb_markdown.MdTableCellDto> header,
        List<frb_markdown.MdTableRowDto> rows,
      ) =>
          <String, Object?>{
        'Table': <String, Object?>{
          'alignments': alignments.map(_normalizeTableAlignment).toList(),
          'header': header
              .map((frb_markdown.MdTableCellDto c) => _inlinesJson(c.inlines))
              .toList(growable: false),
          'rows': rows
              .map(
                (frb_markdown.MdTableRowDto r) => r.cells
                    .map(
                      (frb_markdown.MdTableCellDto c) =>
                          _inlinesJson(c.inlines),
                    )
                    .toList(growable: false),
              )
              .toList(growable: false),
        },
      },
      thematicBreak: () => 'ThematicBreak',
      html: (String raw) => <String, Object?>{
        'Html': <String, Object?>{'raw': raw},
      },
    );

List<Object> _inlinesJson(List<frb_markdown.MdInlineDto> inlines) =>
    inlines.map(_mdInlineDtoToJson).toList(growable: false);

String _normalizeTableAlignment(frb_markdown.MdColumnAlignmentDto alignment) =>
    switch (alignment) {
      frb_markdown.MdColumnAlignmentDto.center => 'Center',
      frb_markdown.MdColumnAlignmentDto.right => 'Right',
      frb_markdown.MdColumnAlignmentDto.left ||
      frb_markdown.MdColumnAlignmentDto.unspecified =>
        'Left',
    };

Object _mdInlineDtoToJson(frb_markdown.MdInlineDto inline) => inline.when(
      text: (String text) => <String, Object?>{'Text': text},
      code: (String code) => <String, Object?>{'Code': code},
      emphasis: (frb_markdown.MdInlineChildrenDto c) =>
          <String, Object?>{'Emphasis': _inlinesJson(c.inlines)},
      strong: (frb_markdown.MdInlineChildrenDto c) =>
          <String, Object?>{'Strong': _inlinesJson(c.inlines)},
      strikethrough: (frb_markdown.MdInlineChildrenDto c) =>
          <String, Object?>{'Strikethrough': _inlinesJson(c.inlines)},
      link: (
        String url,
        String? title,
        frb_markdown.MdInlineChildrenDto c,
      ) =>
          <String, Object?>{
        'Link': <String, Object?>{
          'url': url,
          'title': title,
          'children': _inlinesJson(c.inlines),
        },
      },
      image: (String url, String alt) => <String, Object?>{
        'Image': <String, Object?>{'url': url, 'alt': alt},
      },
      softBreak: () => 'SoftBreak',
      hardBreak: () => 'HardBreak',
      taskMarker: (frb_markdown.MdTaskStateDto state) => <String, Object?>{
        'TaskMarker':
            state == frb_markdown.MdTaskStateDto.done ? 'Done' : 'Todo',
      },
    );

String _highlightedLinesDtoToJsonString(
  List<frb_markdown.HighlightedLineDto> lines,
) =>
    jsonEncode(lines.map(_highlightedLineDtoToJson).toList(growable: false));

Map<String, Object?> _highlightedLineDtoToJson(
  frb_markdown.HighlightedLineDto line,
) =>
    <String, Object?>{
      'spans': line.spans
          .map(
            (frb_markdown.HighlightSpanDto span) => <String, Object?>{
              'kind': _normalizeTokenKindWire(span.kind),
              'text': span.text,
            },
          )
          .toList(growable: false),
    };

const Map<frb_markdown.TokenKindDto, String> _tokenKindWireNames =
    <frb_markdown.TokenKindDto, String>{
  frb_markdown.TokenKindDto.plain: 'Plain',
  frb_markdown.TokenKindDto.keyword: 'Keyword',
  frb_markdown.TokenKindDto.type: 'Type',
  frb_markdown.TokenKindDto.function: 'Function',
  frb_markdown.TokenKindDto.variable: 'Variable',
  frb_markdown.TokenKindDto.string: 'String',
  frb_markdown.TokenKindDto.number: 'Number',
  frb_markdown.TokenKindDto.comment: 'Comment',
  frb_markdown.TokenKindDto.operator_: 'Operator',
  frb_markdown.TokenKindDto.punctuation: 'Punctuation',
  frb_markdown.TokenKindDto.attribute: 'Attribute',
  frb_markdown.TokenKindDto.constant: 'Constant',
  frb_markdown.TokenKindDto.tag: 'Tag',
  frb_markdown.TokenKindDto.property: 'Property',
  frb_markdown.TokenKindDto.regex: 'Regex',
  frb_markdown.TokenKindDto.escape: 'Escape',
  frb_markdown.TokenKindDto.markup: 'Markup',
  frb_markdown.TokenKindDto.error: 'Error',
};

String _normalizeTokenKindWire(frb_markdown.TokenKindDto kind) =>
    _tokenKindWireNames[kind] ?? 'Plain';

/// Native / Dart-VM stub when WASM `terminalDispatchJson` is not active (`L92.E.1`).
String? tryCallRustWasmTerminalDispatchJson(String requestJson) => null;

/// Native / Dart-VM stub for WASM terminal dispatch readiness.
bool hasRustWasmTerminalDispatch() => false;

/// Native / Dart-VM no-op for deferred browser WASM bridge loading.
Future<void> ensureRustWasmMarkdownLoaded() async {}
