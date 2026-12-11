import 'tts_service_stub.dart' if (dart.library.io) 'tts_service_io.dart'
    show platformCleanTextForSpeechFfi;

/// Speech text sanitization and sentence segmentation routines for Text-to-Speech synthesis.
///
/// Strips markdown formatting, `<think>` blocks, `<SYSTEM>` tags, and `<flm-artifact>` envelopes
/// to yield natural-sounding spoken audio. Delegates to the Rust `flm_tokenizer::vad::clean_text_for_speech`
/// C-ABI FFI endpoint when available, or executes the pure-Dart scanner fallback.
abstract final class TtsSpeechSanitizer {
  /// Optional override for the Rust FFI speech sanitizer (`flm_ffi_clean_text_for_speech`),
  /// allowing tests and embedders to configure speech cleaning (`L150.E.3`).
  static String Function(String raw)? ffiSpeechCleanerOverride;

  static String _stripTagBlock(String input, String openTag, String closeTag) {
    final StringBuffer out = StringBuffer();
    String rest = input;
    while (true) {
      final int start = rest.indexOf(openTag);
      if (start < 0) {
        break;
      }
      out.write(rest.substring(0, start));
      final String afterOpen = rest.substring(start + openTag.length);
      final int end = afterOpen.indexOf(closeTag);
      if (end >= 0) {
        rest = afterOpen.substring(end + closeTag.length);
      } else {
        // Unclosed tag extends to end of string
        return out.toString();
      }
    }
    out.write(rest);
    return out.toString();
  }

  static String _replaceFencedCodeBlocks(String input) {
    const String fence = '```';
    const String replacement = ' code block ';
    final StringBuffer out = StringBuffer();
    String rest = input;
    while (true) {
      final int start = rest.indexOf(fence);
      if (start < 0) {
        break;
      }
      out.write(rest.substring(0, start));
      out.write(replacement);
      final String afterOpen = rest.substring(start + fence.length);
      final int end = afterOpen.indexOf(fence);
      if (end >= 0) {
        rest = afterOpen.substring(end + fence.length);
      } else {
        return out.toString();
      }
    }
    out.write(rest);
    return out.toString();
  }

  static bool _isMarkdownSyntaxRune(int rune) {
    // '#', '*', '_', '`', '~', '>'
    return rune == 0x23 ||
        rune == 0x2A ||
        rune == 0x5F ||
        rune == 0x60 ||
        rune == 0x7E ||
        rune == 0x3E;
  }

  static bool _isWhitespaceRune(int rune) {
    return rune == 0x20 ||
        rune == 0x09 ||
        rune == 0x0A ||
        rune == 0x0D ||
        rune == 0x0B ||
        rune == 0x0C ||
        rune == 0x85 ||
        rune == 0xA0;
  }

  /// Cleans markdown, `<think>` blocks, `<SYSTEM>` tags, and `<flm-artifact>` envelopes for natural speech.
  ///
  /// Delegates to the Rust `flm_tokenizer::vad::clean_text_for_speech` C-ABI FFI endpoint
  /// (`flm_ffi_clean_text_for_speech`) when bound or overridden via [ffiSpeechCleanerOverride],
  /// falling back to the identical character-scanner algorithm in pure-Dart/Web environments (`L150.E.3`).
  static String cleanTextForSpeech(String raw) {
    final String Function(String raw)? override = ffiSpeechCleanerOverride;
    if (override != null) {
      return override(raw);
    }
    final String? ffiCleaned = platformCleanTextForSpeechFfi(raw);
    if (ffiCleaned != null) {
      return ffiCleaned;
    }
    final String withoutThink = _stripTagBlock(raw, '<think>', '</think>');
    final String withoutSystem =
        _stripTagBlock(withoutThink, '<SYSTEM>', '</SYSTEM>');
    final String withoutArtifact =
        _stripTagBlock(withoutSystem, '<flm-artifact', '</flm-artifact>');
    final String withoutCode = _replaceFencedCodeBlocks(withoutArtifact);

    final StringBuffer cleaned = StringBuffer();
    bool prevSpace = true;
    for (final int rune in withoutCode.runes) {
      if (_isMarkdownSyntaxRune(rune)) {
        continue;
      }
      if (_isWhitespaceRune(rune)) {
        if (!prevSpace) {
          cleaned.writeCharCode(0x20);
          prevSpace = true;
        }
      } else {
        cleaned.writeCharCode(rune);
        prevSpace = false;
      }
    }
    return cleaned.toString().trim();
  }

  /// Splits raw or cleaned text into individual speakable sentences (`flm_tokenizer::vad::split_speech_sentences`).
  static List<String> splitSpeechSentences(String raw) {
    final String cleaned = cleanTextForSpeech(raw);
    if (cleaned.isEmpty) {
      return const <String>[];
    }
    final List<String> sentences = <String>[];
    final StringBuffer current = StringBuffer();
    for (int i = 0; i < cleaned.length; i++) {
      final String ch = cleaned[i];
      current.write(ch);
      final bool isTerminal = ch == '.' || ch == '!' || ch == '?' || ch == ';';
      final bool nextIsBoundary =
          (i + 1 >= cleaned.length) || cleaned[i + 1].trim().isEmpty;
      if (isTerminal && nextIsBoundary) {
        final String trimmed = current.toString().trim();
        if (trimmed.isNotEmpty) {
          sentences.add(trimmed);
        }
        current.clear();
      }
    }
    final String remainder = current.toString().trim();
    if (remainder.isNotEmpty) {
      sentences.add(remainder);
    }
    return sentences;
  }
}
