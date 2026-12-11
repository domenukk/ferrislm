import 'package:flutter/material.dart';

import '../constants/theme_constants.dart';
import 'rust_markdown_bridge.dart';

/// Strongly-typed query mode matching `flm_markdown::AsciiArtQuery` in Rust.
enum FlmAsciiArtQuery {
  language(0),
  contains(1),
  unfencedBlock(2),
  hasBoxUnicode(3),
  diagramLine(4);

  final int mode;
  const FlmAsciiArtQuery(this.mode);
}

/// Helper utilities for rendering ASCII art and text-based diagrams.
///
/// All pattern detection and box-drawing classification runs in Rust
/// (`crates/flm-markdown/src/ascii_art.rs`) via [`RustMarkdownBridge.classifyAsciiArt`].
abstract final class FlmAsciiArtHelper {
  /// Whether the code block language identifier indicates ASCII art or plain diagram.
  static bool isAsciiArtLanguage(String language) =>
      RustMarkdownBridge.classifyAsciiArt(FlmAsciiArtQuery.language, language);

  /// Whether the given text content contains box-drawing or ASCII art patterns.
  static bool containsAsciiArt(String text) =>
      RustMarkdownBridge.classifyAsciiArt(FlmAsciiArtQuery.contains, text);

  /// Whether a block of plain text (multiple lines) is an unfenced ASCII art diagram.
  static bool isUnfencedAsciiArtBlock(String text) =>
      RustMarkdownBridge.classifyAsciiArt(FlmAsciiArtQuery.unfencedBlock, text);

  /// Whether the string contains box-drawing Unicode characters.
  static bool hasBoxDrawingUnicode(String line) =>
      RustMarkdownBridge.classifyAsciiArt(FlmAsciiArtQuery.hasBoxUnicode, line);

  /// Whether a trimmed line has ASCII diagrammatic patterns (+---+, arrows, etc.).
  static bool looksLikeDiagramLine(String trimmed) =>
      RustMarkdownBridge.classifyAsciiArt(
        FlmAsciiArtQuery.diagramLine,
        trimmed,
      );

  /// True monospaced text style for pixel-perfect ASCII art rendering.
  static TextStyle asciiArtTextStyle(ThemeData theme, {Color? color}) {
    return TextStyle(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      fontSize: 12.0,
      height: 1.15,
      letterSpacing: 0.0,
      wordSpacing: 0.0,
      color: color ?? theme.colorScheme.onSurface,
    );
  }
}
