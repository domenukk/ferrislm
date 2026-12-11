import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/foundation.dart' show debugPrint;

import '../../rust/api/dto.dart' show BackendCaps;

/// One incremental synthesized audio chunk received over an SSE chat-completion stream.
final class RemoteStreamedAudioChunk {
  final String? conversationId;
  final String? messageId;
  final String? audioId;
  final String dataBase64;
  final String? transcript;

  const RemoteStreamedAudioChunk({
    this.conversationId,
    this.messageId,
    this.audioId,
    required this.dataBase64,
    this.transcript,
  });

  /// Decodes [dataBase64] into raw audio bytes.
  Uint8List decodeBytes() => base64Decode(dataBase64);
}

/// Strongly-typed capability flags parsed from a `/v1/models` catalog entry.
final class RemoteModelCapabilityFlags {
  final bool supportsVision;
  final bool supportsAudio;
  final bool supportsThinking;
  final bool supportsTools;

  const RemoteModelCapabilityFlags({
    required this.supportsVision,
    required this.supportsAudio,
    required this.supportsThinking,
    required this.supportsTools,
  });
}

/// Encoded RFC 7578 `multipart/form-data` audio transcription upload payload.
final class MultipartAudioTranscriptionRequest {
  final String contentTypeHeader;
  final String boundary;
  final Uint8List bodyBytes;

  const MultipartAudioTranscriptionRequest({
    required this.contentTypeHeader,
    required this.boundary,
    required this.bodyBytes,
  });
}

/// Multimodal SSE parsing, safe Markdown image formatting, model capability extraction,
/// and RFC 7578 multipart WAV encoding helpers for `RemoteBackendProtocol` (`L209.C`).
abstract final class RemoteBackendMultimodalProtocol {
  static const String chunkDelta = 'delta';
  static const String chunkAudio = 'audio';
  static const String chunkAudioId = 'id';
  static const String chunkAudioData = 'data';
  static const String chunkAudioTranscript = 'transcript';
  static const String chunkImage = 'image';
  static const String chunkImages = 'images';
  static const String chunkImageUrl = 'url';
  static const String chunkImageUrlNested = 'image_url';
  static const String chunkImageData = 'data';
  static const String chunkImageB64Json = 'b64_json';

  static const String _kDefaultAudioFilename = 'speech.wav';
  static const String _kAudioWavMimeType = 'audio/wav';
  static const String _kBoundaryPrefix = '----flmAudioBoundary';
  static const String _kCrLf = '\r\n';

  static final RegExp _kControlCharsRegex = RegExp(r'[\x00-\x1F\x7F]');
  static final RegExp _kWhitespaceRegex = RegExp(r'\s+');
  static final RegExp _kDataImageBase64Regex = RegExp(
    r'^data:image/([a-z0-9.+-]+);base64,([A-Za-z0-9+/]+={0,2})$',
    caseSensitive: false,
  );
  static final RegExp _kStrictBase64Regex = RegExp(r'^[A-Za-z0-9+/]+={0,2}$');
  static final RegExp _kUriSchemePrefixRegex =
      RegExp(r'^[a-zA-Z][a-zA-Z0-9+.-]*:');

  /// Safely formats a streamed image URL, `data:image/*;base64,...` URI, or raw base64 payload
  /// into an inline Markdown image block.
  ///
  /// Rejects non-`http(s)` / non-`data:image/` schemes (such as `javascript:`), prevents
  /// case-sensitive `DATA:image/` double-prefixing, strips control characters, and escapes
  /// Markdown link destination delimiters so untrusted URLs cannot inject arbitrary links.
  /// Returns an empty string when [imageDataOrUrl] is rejected as unsafe or malformed.
  static String formatStreamedImageMarkdown(String imageDataOrUrl) {
    final String cleaned =
        imageDataOrUrl.replaceAll(_kControlCharsRegex, '').trim();
    if (cleaned.isEmpty) {
      return '';
    }
    final String lower = cleaned.toLowerCase();

    if (lower.startsWith('http://') || lower.startsWith('https://')) {
      final Uri? parsed = Uri.tryParse(cleaned);
      if (parsed == null ||
          (parsed.scheme != 'http' && parsed.scheme != 'https') ||
          parsed.host.isEmpty) {
        debugPrint(
          '[RemoteBackendMultimodalProtocol] Rejected malformed HTTP(S) streamed image URL.',
        );
        return '';
      }
      final String safeDest = _escapeMarkdownDestination(cleaned);
      return '\n![Generated image]($safeDest)\n';
    }

    if (lower.startsWith('data:image/')) {
      final String compactDataUri = cleaned.replaceAll(_kWhitespaceRegex, '');
      final RegExpMatch? match =
          _kDataImageBase64Regex.firstMatch(compactDataUri);
      if (match == null) {
        debugPrint(
          '[RemoteBackendMultimodalProtocol] Rejected malformed or non-base64 data:image URI.',
        );
        return '';
      }
      final String subtype = match.group(1)!.toLowerCase();
      if (subtype == 'svg+xml') {
        debugPrint(
          '[RemoteBackendMultimodalProtocol] Rejected active SVG data:image/svg+xml URI.',
        );
        return '';
      }
      final String payload = match.group(2)!;
      return '\n![Generated image](data:image/$subtype;base64,$payload)\n';
    }

    if (_kUriSchemePrefixRegex.hasMatch(cleaned)) {
      debugPrint(
        '[RemoteBackendMultimodalProtocol] Rejected disallowed streamed image URI scheme.',
      );
      return '';
    }

    final String compactB64 = cleaned.replaceAll(_kWhitespaceRegex, '');
    if (compactB64.isEmpty || !_kStrictBase64Regex.hasMatch(compactB64)) {
      debugPrint(
        '[RemoteBackendMultimodalProtocol] Rejected non-base64 streamed image payload.',
      );
      return '';
    }
    return '\n![Generated image](data:image/png;base64,$compactB64)\n';
  }

  static String _escapeMarkdownDestination(String rawUrl) {
    final StringBuffer out = StringBuffer();
    for (int i = 0; i < rawUrl.length; i++) {
      final String ch = rawUrl[i];
      switch (ch) {
        case ' ':
          out.write('%20');
        case '(':
          out.write('%28');
        case ')':
          out.write('%29');
        case '<':
          out.write('%3C');
        case '>':
          out.write('%3E');
        case '[':
          out.write('%5B');
        case ']':
          out.write('%5D');
        case '"':
          out.write('%22');
        case "'":
          out.write('%27');
        case r'\':
          out.write('%5C');
        default:
          out.write(ch);
      }
    }
    return out.toString();
  }

  /// Extracts OpenAI `delta.audio` fields (`id`, `data`, `transcript`).
  static ({String? id, String? data, String? transcript})
      extractOpenAiAudioDelta(Object? rawAudio, String source) {
    if (rawAudio == null) {
      return (id: null, data: null, transcript: null);
    }
    if (rawAudio is! Map<String, Object?>) {
      throw FormatException(
        '"$chunkDelta.$chunkAudio" is not a JSON object',
        source,
      );
    }
    const String prefix = '$chunkDelta.$chunkAudio';
    return (
      id: _optionalString(rawAudio, chunkAudioId, source, pathPrefix: prefix),
      data: _optionalString(
        rawAudio,
        chunkAudioData,
        source,
        pathPrefix: prefix,
      ),
      transcript: _optionalString(
        rawAudio,
        chunkAudioTranscript,
        source,
        pathPrefix: prefix,
      ),
    );
  }

  /// Extracts ALL image payloads from both singular `delta.image` and plural `delta.images[]`.
  static List<String> extractOpenAiImageDeltas(
    Object? rawImage,
    Object? rawImages,
    String source,
  ) {
    final List<String> results = <String>[];
    final String? direct = _extractSingleImageDataOrUrl(
      rawImage,
      '$chunkDelta.$chunkImage',
      source,
    );
    if (direct != null) {
      results.add(direct);
    }
    if (rawImages == null) {
      return results.isEmpty
          ? const <String>[]
          : List<String>.unmodifiable(results);
    }
    if (rawImages is! List<Object?>) {
      throw FormatException(
        '"$chunkDelta.$chunkImages" is not a JSON list',
        source,
      );
    }
    for (int i = 0; i < rawImages.length; i++) {
      final String? entry = _extractSingleImageDataOrUrl(
        rawImages[i],
        '$chunkDelta.$chunkImages[$i]',
        source,
      );
      if (entry != null) {
        results.add(entry);
      }
    }
    return results.isEmpty
        ? const <String>[]
        : List<String>.unmodifiable(results);
  }

  static String? _extractSingleImageDataOrUrl(
    Object? rawImage,
    String fieldPath,
    String source,
  ) {
    if (rawImage == null) return null;
    if (rawImage is String) {
      final String trimmed = rawImage.trim();
      return trimmed.isEmpty ? null : trimmed;
    }
    if (rawImage is! Map<String, Object?>) {
      throw FormatException(
        '"$fieldPath" is neither a JSON object nor a string',
        source,
      );
    }
    final Object? nestedImageUrl = rawImage[chunkImageUrlNested];
    if (nestedImageUrl is Map<String, Object?>) {
      final String? nestedUrl = _optionalString(
        nestedImageUrl,
        chunkImageUrl,
        source,
        pathPrefix: '$fieldPath.$chunkImageUrlNested',
      );
      if (nestedUrl != null && nestedUrl.trim().isNotEmpty) {
        return nestedUrl.trim();
      }
    }
    for (final String key in const <String>[
      chunkImageUrl,
      chunkImageData,
      chunkImageB64Json,
    ]) {
      final String? value = _optionalString(
        rawImage,
        key,
        source,
        pathPrefix: fieldPath,
      );
      if (value != null && value.trim().isNotEmpty) {
        return value.trim();
      }
    }
    return null;
  }

  static String? _optionalString(
    Map<String, Object?> map,
    String key,
    String source, {
    required String pathPrefix,
  }) {
    final Object? value = map[key];
    if (value == null) return null;
    if (value is! String) {
      throw FormatException('"$pathPrefix.$key" is not a string', source);
    }
    return value;
  }

  /// Extracts `vision`, `audio`, `thinking`, and `tools` capability flags from a `/v1/models`
  /// entry (`capabilities.*`, `modalities.*`, modality string arrays, or top-level booleans).
  static RemoteModelCapabilityFlags parseModelEntryCapabilities(
    Map<Object?, Object?> raw,
    BackendCaps fallbackCaps,
  ) {
    final Object? rawCaps = raw['capabilities'];
    final Map<Object?, Object?>? capsMap =
        rawCaps is Map<Object?, Object?> ? rawCaps : null;
    final Object? rawModalities = raw['modalities'];
    final Map<Object?, Object?>? modalitiesMap =
        rawModalities is Map<Object?, Object?> ? rawModalities : null;
    final Set<String> modalityTokens = _extractModalityTokens(rawModalities);

    final bool supportsVision = _readOptionalBool(capsMap, 'vision') ??
        _readOptionalBool(capsMap, 'supports_vision') ??
        _readOptionalBool(modalitiesMap, 'supports_vision') ??
        _readOptionalBool(modalitiesMap, 'vision') ??
        _readOptionalBool(raw, 'supports_vision') ??
        (modalityTokens.contains('image') || modalityTokens.contains('vision'));

    final bool supportsAudio = _readOptionalBool(capsMap, 'audio') ??
        _readOptionalBool(capsMap, 'supports_audio') ??
        _readOptionalBool(modalitiesMap, 'supports_audio') ??
        _readOptionalBool(modalitiesMap, 'audio') ??
        _readOptionalBool(raw, 'supports_audio') ??
        modalityTokens.contains('audio');

    final bool supportsThinking = _readOptionalBool(capsMap, 'thinking') ??
        _readOptionalBool(capsMap, 'supports_thinking') ??
        _readOptionalBool(capsMap, 'reasoning') ??
        _readOptionalBool(modalitiesMap, 'supports_thinking') ??
        _readOptionalBool(raw, 'supports_thinking') ??
        fallbackCaps.supportsReasoning;

    final bool supportsTools = _readOptionalBool(capsMap, 'tools') ??
        _readOptionalBool(capsMap, 'supports_tools') ??
        _readOptionalBool(modalitiesMap, 'supports_tools') ??
        _readOptionalBool(raw, 'supports_tools') ??
        fallbackCaps.supportsTools;

    return RemoteModelCapabilityFlags(
      supportsVision: supportsVision,
      supportsAudio: supportsAudio,
      supportsThinking: supportsThinking,
      supportsTools: supportsTools,
    );
  }

  static bool? _readOptionalBool(Map<Object?, Object?>? map, String key) {
    if (map == null) return null;
    final Object? val = map[key];
    return val is bool ? val : null;
  }

  static Set<String> _extractModalityTokens(Object? rawModalities) {
    if (rawModalities is List) {
      return <String>{
        for (final Object? entry in rawModalities)
          if (entry is String && entry.trim().isNotEmpty)
            entry.trim().toLowerCase(),
      };
    }
    if (rawModalities is Map && rawModalities['input'] is List) {
      return <String>{
        for (final Object? entry in rawModalities['input'] as List)
          if (entry is String && entry.trim().isNotEmpty)
            entry.trim().toLowerCase(),
      };
    }
    return const <String>{};
  }

  /// Builds a standard OpenAI-compatible RFC 7578 `multipart/form-data` binary payload
  /// (`file=@speech.wav`, optional `model`, optional `prompt`) compatible with `flm-serve`,
  /// OpenAI Whisper, vLLM, and llama.cpp servers.
  static MultipartAudioTranscriptionRequest
      buildMultipartAudioTranscriptionRequest({
    required Uint8List wavBytes,
    String? model,
    String? promptHint,
    String filename = _kDefaultAudioFilename,
  }) {
    final String safeFilename = _sanitizeMultipartFilename(filename);
    final String boundary = _pickNonCollidingBoundary(wavBytes);
    final BytesBuilder builder = BytesBuilder(copy: false);

    void writeAscii(String text) => builder.add(utf8.encode(text));

    writeAscii('--$boundary$_kCrLf');
    writeAscii(
      'Content-Disposition: form-data; name="file"; filename="$safeFilename"$_kCrLf',
    );
    writeAscii('Content-Type: $_kAudioWavMimeType$_kCrLf$_kCrLf');
    builder.add(wavBytes);
    writeAscii(_kCrLf);

    final String? cleanModel = model?.trim();
    if (cleanModel != null && cleanModel.isNotEmpty) {
      writeAscii('--$boundary$_kCrLf');
      writeAscii('Content-Disposition: form-data; name="model"$_kCrLf$_kCrLf');
      writeAscii(cleanModel);
      writeAscii(_kCrLf);
    }

    final String? cleanPrompt = promptHint?.trim();
    if (cleanPrompt != null && cleanPrompt.isNotEmpty) {
      writeAscii('--$boundary$_kCrLf');
      writeAscii('Content-Disposition: form-data; name="prompt"$_kCrLf$_kCrLf');
      writeAscii(cleanPrompt);
      writeAscii(_kCrLf);
    }

    writeAscii('--$boundary--$_kCrLf');

    return MultipartAudioTranscriptionRequest(
      contentTypeHeader: 'multipart/form-data; boundary=$boundary',
      boundary: boundary,
      bodyBytes: builder.takeBytes(),
    );
  }

  static String _sanitizeMultipartFilename(String rawFilename) {
    final String cleaned = rawFilename
        .replaceAll(_kControlCharsRegex, '')
        .replaceAll('"', '')
        .replaceAll('/', '_')
        .replaceAll(r'\', '_')
        .trim();
    return cleaned.isEmpty ? _kDefaultAudioFilename : cleaned;
  }

  static String _pickNonCollidingBoundary(Uint8List payload) {
    final int stamp = DateTime.now().microsecondsSinceEpoch;
    for (int attempt = 0; attempt < 32; attempt++) {
      final String candidate = '$_kBoundaryPrefix${stamp}_$attempt';
      final List<int> needle = utf8.encode(candidate);
      if (!_containsSubsequence(payload, needle)) {
        return candidate;
      }
    }
    return '$_kBoundaryPrefix${stamp}_fallback';
  }

  static bool _containsSubsequence(Uint8List haystack, List<int> needle) {
    if (needle.isEmpty || haystack.length < needle.length) {
      return false;
    }
    final int limit = haystack.length - needle.length;
    for (int i = 0; i <= limit; i++) {
      bool matched = true;
      for (int j = 0; j < needle.length; j++) {
        if (haystack[i + j] != needle[j]) {
          matched = false;
          break;
        }
      }
      if (matched) return true;
    }
    return false;
  }
}
