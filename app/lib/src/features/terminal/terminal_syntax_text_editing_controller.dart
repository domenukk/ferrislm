import 'package:flutter/material.dart';

import '../../core/constants/terminal_constants.dart';
import 'models/terminal_models.dart';
import 'terminal_frb_bindings.dart';
import 'terminal_local_syntax_highlighter.dart';

/// Syntax-highlighting [TextEditingController] driven by Rust SSOT `highlight_terminal_input` (`L181.B`).
///
/// Preserves exact UTF-8 byte-to-string span boundaries across multi-line and Unicode inputs
/// and styles `Out[N]:` IPython result lines without maintaining any duplicate Dart regex lexer.
class TerminalSyntaxTextEditingController extends TextEditingController {
  TerminalEngineKind engineKind;

  TerminalSyntaxTextEditingController({
    super.text,
    this.engineKind = TerminalEngineKind.sandboxedShell,
  });

  static final RegExp _outPrefixRegex = RegExp(r'^(Out\[\d+\]:\s*)(.*)$');
  static const String _pythonContinuationDots = '...: ';
  static const String _agentPythonPrefix = '>>>';
  static const String _agentPythonContinuation = '... ';
  static const String _ipythonPrefix = 'In [';
  static const String _shellContinuation = '> ';
  static final RegExp _ansiEscapeRegex = RegExp(r'\x1B\[([0-9;]*)([A-Za-z])');

  static const List<Color> _ansiStandardPalette = <Color>[
    Color(0xFF484F58), // 30 black
    Color(0xFFFF7B72), // 31 red
    Color(0xFF3FB950), // 32 green
    Color(0xFFD29922), // 33 yellow
    Color(0xFF58A6FF), // 34 blue
    Color(0xFFBC8CFF), // 35 magenta
    Color(0xFF39C5CF), // 36 cyan
    Color(0xFFC9D1D9), // 37 white
  ];

  static const List<Color> _ansiBrightPalette = <Color>[
    Color(0xFF6E7681), // 90 bright black
    Color(0xFFFFA198), // 91 bright red
    Color(0xFF56D364), // 92 bright green
    Color(0xFFE3B341), // 93 bright yellow
    Color(0xFF79C0FF), // 94 bright blue
    Color(0xFFD2A8FF), // 95 bright magenta
    Color(0xFF56D4DD), // 96 bright cyan
    Color(0xFFF0F6FC), // 97 bright white
  ];

  static Color _ansi256ToColor(int code) {
    final int idx = code.clamp(0, 255);
    if (idx < 8) return _ansiStandardPalette[idx];
    if (idx < 16) return _ansiBrightPalette[idx - 8];
    if (idx < 232) {
      final int cube = idx - 16;
      final int r = cube ~/ 36;
      final int g = (cube % 36) ~/ 6;
      final int b = cube % 6;
      int chan(int v) => v == 0 ? 0 : 55 + v * 40;
      return Color.fromARGB(255, chan(r), chan(g), chan(b));
    }
    final int gray = 8 + (idx - 232) * 10;
    return Color.fromARGB(255, gray, gray, gray);
  }

  static List<InlineSpan> _parseAnsiSgrSpans(String text, TextStyle baseStyle) {
    final List<InlineSpan> spans = <InlineSpan>[];
    TextStyle current = baseStyle;
    int cursor = 0;
    for (final RegExpMatch m in _ansiEscapeRegex.allMatches(text)) {
      if (m.start > cursor) {
        spans.add(
            TextSpan(text: text.substring(cursor, m.start), style: current));
      }
      cursor = m.end;
      if (m.group(2) != 'm') {
        continue;
      }
      final String rawParams = m.group(1) ?? '';
      final List<int> codes = rawParams.isEmpty
          ? const <int>[0]
          : rawParams
              .split(';')
              .map((String s) => int.tryParse(s) ?? 0)
              .toList(growable: false);
      int i = 0;
      while (i < codes.length) {
        final int c = codes[i];
        if (c == 0) {
          current = baseStyle;
        } else if (c == 1) {
          current = current.copyWith(fontWeight: FontWeight.w700);
        } else if (c == 2) {
          current = current.copyWith(
            color: (current.color ?? TerminalConstants.textPrimary)
                .withValues(alpha: 0.68),
          );
        } else if (c == 3) {
          current = current.copyWith(fontStyle: FontStyle.italic);
        } else if (c == 4) {
          current = current.copyWith(decoration: TextDecoration.underline);
        } else if (c == 22) {
          current = current.copyWith(fontWeight: baseStyle.fontWeight);
        } else if (c == 23) {
          current = current.copyWith(fontStyle: FontStyle.normal);
        } else if (c == 24) {
          current = current.copyWith(decoration: TextDecoration.none);
        } else if (c == 39) {
          current = current.copyWith(color: baseStyle.color);
        } else if (c >= 30 && c <= 37) {
          current = current.copyWith(color: _ansiStandardPalette[c - 30]);
        } else if (c >= 90 && c <= 97) {
          current = current.copyWith(color: _ansiBrightPalette[c - 90]);
        } else if (c == 38 && i + 2 < codes.length && codes[i + 1] == 5) {
          current = current.copyWith(color: _ansi256ToColor(codes[i + 2]));
          i += 2;
        } else if (c == 38 && i + 4 < codes.length && codes[i + 1] == 2) {
          current = current.copyWith(
            color: Color.fromARGB(
              255,
              codes[i + 2].clamp(0, 255),
              codes[i + 3].clamp(0, 255),
              codes[i + 4].clamp(0, 255),
            ),
          );
          i += 4;
        }
        i++;
      }
    }
    if (cursor < text.length) {
      spans.add(TextSpan(text: text.substring(cursor), style: current));
    }
    return spans;
  }

  /// Maps a strongly-typed [TerminalSyntaxTokenKind] from Rust SSOT to its visual [TextStyle].
  static TextStyle styleForTokenKind(
    TerminalSyntaxTokenKind kind,
    TextStyle baseStyle,
  ) =>
      switch (kind) {
        TerminalSyntaxTokenKind.commandOrBuiltin => baseStyle.copyWith(
            color: TerminalConstants.syntaxBuiltin,
            fontWeight: FontWeight.w700,
          ),
        TerminalSyntaxTokenKind.keyword => baseStyle.copyWith(
            color: TerminalConstants.syntaxKeyword,
            fontWeight: FontWeight.w700,
          ),
        TerminalSyntaxTokenKind.flagOrMagic => baseStyle.copyWith(
            color: TerminalConstants.syntaxMagic,
            fontWeight: FontWeight.w600,
          ),
        TerminalSyntaxTokenKind.stringLiteral => baseStyle.copyWith(
            color: TerminalConstants.syntaxString,
          ),
        TerminalSyntaxTokenKind.variableOrNamespace => baseStyle.copyWith(
            color: TerminalConstants.syntaxNamespace,
            fontWeight: FontWeight.w600,
          ),
        TerminalSyntaxTokenKind.operatorToken => baseStyle.copyWith(
            color: TerminalConstants.syntaxKeyword,
            fontWeight: FontWeight.w700,
          ),
        TerminalSyntaxTokenKind.comment => baseStyle.copyWith(
            color: TerminalConstants.syntaxComment,
            fontStyle: FontStyle.italic,
          ),
        TerminalSyntaxTokenKind.number => baseStyle.copyWith(
            color: TerminalConstants.syntaxBuiltin,
            fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
          ),
        TerminalSyntaxTokenKind.identifier => baseStyle,
      };

  static List<TerminalHighlightSpan> _queryRustHighlightSpans(
    TerminalEngineKind engineKind,
    String code,
  ) {
    final TerminalFrbBindings? bindings = TerminalFrbBindings.active;
    if (bindings == null) {
      return const <TerminalHighlightSpan>[];
    }
    final bool ready;
    try {
      ready = bindings.isInitialized?.call() ?? true;
    } on Object {
      return const <TerminalHighlightSpan>[];
    }
    if (!ready) {
      return const <TerminalHighlightSpan>[];
    }
    final TerminalHighlightInputFn? fn = bindings.highlightInput;
    if (fn == null) {
      return const <TerminalHighlightSpan>[];
    }
    try {
      final String safeCode = TerminalUtf8Bounds.stripLoneSurrogates(code);
      if (safeCode.isEmpty) {
        return const <TerminalHighlightSpan>[];
      }
      return fn(engineId: engineKind.wireName, line: safeCode);
    } on Object {
      return const <TerminalHighlightSpan>[];
    }
  }

  /// Renders semantic [InlineSpan]s for [code] from [rustSpans] using scalar-safe UTF-8 byte bounds.
  static List<InlineSpan> renderSpansFromUtf8Bounds({
    required String code,
    required List<TerminalHighlightSpan> rustSpans,
    required TextStyle baseStyle,
  }) {
    final String safeCode = TerminalUtf8Bounds.stripLoneSurrogates(code);
    if (safeCode.isEmpty) {
      return const <InlineSpan>[];
    }
    if (rustSpans.isEmpty) {
      return <InlineSpan>[TextSpan(text: safeCode, style: baseStyle)];
    }
    final int totalBytes = TerminalUtf8Bounds.utf8ByteLength(safeCode);
    final List<InlineSpan> out = <InlineSpan>[];
    int cursorUnit = 0;

    for (final TerminalHighlightSpan span in rustSpans) {
      final int clampedStartByte = span.startByte.clamp(0, totalBytes);
      final int clampedEndByte =
          span.endByte.clamp(clampedStartByte, totalBytes);
      final int rawStartUnit = TerminalUtf8Bounds.utf8ByteToUtf16Offset(
        safeCode,
        clampedStartByte,
      );
      final int startUnit =
          rawStartUnit < cursorUnit ? cursorUnit : rawStartUnit;
      final int rawEndUnit = TerminalUtf8Bounds.utf8ByteToUtf16Offset(
        safeCode,
        clampedEndByte,
      );
      final int endUnit = rawEndUnit < startUnit ? startUnit : rawEndUnit;
      if (startUnit > cursorUnit) {
        out.add(
          TextSpan(
            text: safeCode.substring(cursorUnit, startUnit),
            style: baseStyle,
          ),
        );
        cursorUnit = startUnit;
      }
      if (endUnit > startUnit) {
        out.add(
          TextSpan(
            text: safeCode.substring(startUnit, endUnit),
            style: styleForTokenKind(span.kind, baseStyle),
          ),
        );
        cursorUnit = endUnit;
      }
    }

    if (cursorUnit < safeCode.length) {
      out.add(
        TextSpan(
          text: safeCode.substring(cursorUnit),
          style: baseStyle,
        ),
      );
    }

    return out;
  }

  /// Builds syntax-highlighted [InlineSpan] children for [code] via Rust `highlight_terminal_input`.
  static List<InlineSpan> buildHighlightedSpans({
    required String code,
    required TerminalEngineKind engineKind,
    TextStyle? baseStyle,
  }) {
    if (code.isEmpty) {
      return const <InlineSpan>[];
    }
    final TextStyle resolvedBase = (baseStyle ?? const TextStyle()).copyWith(
      color: TerminalConstants.textPrimary,
    );
    final List<TerminalHighlightSpan> rustSpans = _queryRustHighlightSpans(
      engineKind,
      code,
    );
    final List<TerminalHighlightSpan> effectiveSpans = rustSpans.isNotEmpty
        ? rustSpans
        : TerminalLocalSyntaxHighlighter.tokenize(
            engineKind: engineKind,
            code: code,
          );
    return renderSpansFromUtf8Bounds(
      code: code,
      rustSpans: effectiveSpans,
      baseStyle: resolvedBase,
    );
  }

  /// Builds a prompt + command [TextSpan] (`In [N]: ` / `$ `) with authentic continuation prompts.
  static TextSpan buildPromptAndCommandSpan({
    required String promptPrefix,
    required Color promptColor,
    required String command,
    required TerminalEngineKind engineKind,
    required TextStyle baseStyle,
  }) {
    final List<String> lines = command.split('\n');
    final String continuation = continuationPromptFor(
      promptPrefix: promptPrefix,
      engineKind: engineKind,
    );
    final TextStyle promptStyle = baseStyle.copyWith(
      color: promptColor,
      fontWeight: FontWeight.w700,
      fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
    );
    return TextSpan(
      style: baseStyle.copyWith(color: TerminalConstants.textPrimary),
      children: <InlineSpan>[
        TextSpan(text: promptPrefix, style: promptStyle),
        for (int i = 0; i < lines.length; i++) ...<InlineSpan>[
          if (i > 0) ...<InlineSpan>[
            const TextSpan(text: '\n'),
            TextSpan(
              text: continuation,
              style: promptStyle.copyWith(
                color: promptColor.withValues(alpha: 0.6),
              ),
            ),
          ],
          ...buildHighlightedSpans(
            code: lines[i],
            engineKind: engineKind,
            baseStyle: baseStyle,
          ),
        ],
      ],
    );
  }

  /// Continuation prompt matching the visual width of [promptPrefix].
  static String continuationPromptFor({
    required String promptPrefix,
    required TerminalEngineKind engineKind,
  }) {
    if (promptPrefix.startsWith(_agentPythonPrefix)) {
      return _agentPythonContinuation;
    }
    if (engineKind == TerminalEngineKind.montyRepl ||
        promptPrefix.startsWith(_ipythonPrefix)) {
      final int pad = promptPrefix.length - _pythonContinuationDots.length;
      return '${' ' * (pad > 0 ? pad : 0)}$_pythonContinuationDots';
    }
    return _shellContinuation.padRight(promptPrefix.length);
  }

  /// Builds a [TextSpan] for stdout highlighting `IPython` `Out[N]:` prefixes.
  static TextSpan buildStdoutSpan({
    required String stdout,
    required TextStyle baseStyle,
  }) {
    final TextStyle resolvedBase = baseStyle.copyWith(
      color: TerminalConstants.textPrimary,
    );
    if (stdout.contains('\x1B[')) {
      return TextSpan(
        style: resolvedBase,
        children: _parseAnsiSgrSpans(stdout, resolvedBase),
      );
    }
    if (!stdout.contains('Out[')) {
      return TextSpan(text: stdout, style: resolvedBase);
    }
    final List<String> lines = stdout.split('\n');
    final List<InlineSpan> spans = <InlineSpan>[];
    for (int i = 0; i < lines.length; i++) {
      final String line = lines[i];
      final String suffix = i < lines.length - 1 ? '\n' : '';
      final RegExpMatch? match = _outPrefixRegex.firstMatch(line);
      if (match != null) {
        spans.add(
          TextSpan(
            text: match.group(1),
            style: resolvedBase.copyWith(
              color: TerminalConstants.ipythonOutPrompt,
              fontWeight: FontWeight.w700,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        );
        spans.add(
          TextSpan(
            text: '${match.group(2)}$suffix',
            style: resolvedBase.copyWith(
              color: TerminalConstants.syntaxBuiltin,
            ),
          ),
        );
      } else {
        spans.add(TextSpan(text: '$line$suffix', style: resolvedBase));
      }
    }
    return TextSpan(style: resolvedBase, children: spans);
  }

  static List<InlineSpan> _applyStyleOverlay({
    required List<InlineSpan> spans,
    required int startUnit,
    required int endUnit,
    required TextStyle fallbackStyle,
    required TextStyle Function(TextStyle style) transform,
  }) {
    if (endUnit <= startUnit || spans.isEmpty) {
      return spans;
    }
    final List<InlineSpan> out = <InlineSpan>[];
    int offset = 0;
    for (final InlineSpan rawSpan in spans) {
      if (rawSpan is! TextSpan) {
        out.add(rawSpan);
        continue;
      }
      final String chunk = rawSpan.text ?? '';
      final int chunkEnd = offset + chunk.length;
      if (chunk.isEmpty || chunkEnd <= startUnit || offset >= endUnit) {
        out.add(rawSpan);
        offset = chunkEnd;
        continue;
      }
      final TextStyle base = rawSpan.style ?? fallbackStyle;
      final int overlapStart = startUnit > offset ? startUnit - offset : 0;
      final int overlapEnd =
          endUnit < chunkEnd ? endUnit - offset : chunk.length;
      if (overlapStart > 0) {
        out.add(TextSpan(text: chunk.substring(0, overlapStart), style: base));
      }
      if (overlapEnd > overlapStart) {
        out.add(
          TextSpan(
            text: chunk.substring(overlapStart, overlapEnd),
            style: transform(base),
          ),
        );
      }
      if (overlapEnd < chunk.length) {
        out.add(TextSpan(text: chunk.substring(overlapEnd), style: base));
      }
      offset = chunkEnd;
    }
    return out;
  }

  static TextStyle _withUnderline(TextStyle style) {
    final TextDecoration? existing = style.decoration;
    final TextDecoration merged =
        existing == null || existing == TextDecoration.none
            ? TextDecoration.underline
            : TextDecoration.combine(
                <TextDecoration>[existing, TextDecoration.underline],
              );
    return style.copyWith(decoration: merged);
  }

  @override
  TextSpan buildTextSpan({
    required BuildContext context,
    TextStyle? style,
    required bool withComposing,
  }) {
    final TextStyle resolvedStyle = (style ?? const TextStyle()).copyWith(
      color: TerminalConstants.textPrimary,
    );
    if (text.isEmpty) {
      return TextSpan(style: resolvedStyle, text: '');
    }
    final String safeText = TerminalUtf8Bounds.stripLoneSurrogates(text);
    List<InlineSpan> spans = buildHighlightedSpans(
      code: text,
      engineKind: engineKind,
      baseStyle: resolvedStyle,
    );
    if (selection.isValid && selection.isCollapsed) {
      final int caret = TerminalUtf8Bounds.clampUtf16Offset(
        safeText,
        selection.baseOffset,
      );
      final (int, int)? bracketPair =
          TerminalLocalSyntaxHighlighter.findMatchingBracketPair(
        safeText,
        caret,
        isPython: engineKind == TerminalEngineKind.montyRepl,
      );
      if (bracketPair != null) {
        spans = _applyStyleOverlay(
          spans: spans,
          startUnit: bracketPair.$1,
          endUnit: bracketPair.$1 + 1,
          fallbackStyle: resolvedStyle,
          transform: (TextStyle s) => s.copyWith(
            backgroundColor: TerminalConstants.bracketMatchBackground,
          ),
        );
        spans = _applyStyleOverlay(
          spans: spans,
          startUnit: bracketPair.$2,
          endUnit: bracketPair.$2 + 1,
          fallbackStyle: resolvedStyle,
          transform: (TextStyle s) => s.copyWith(
            backgroundColor: TerminalConstants.bracketMatchBackground,
          ),
        );
      }
    }
    if (withComposing && value.isComposingRangeValid) {
      final int compStart = value.composing.start.clamp(0, safeText.length);
      final int compEnd = value.composing.end.clamp(compStart, safeText.length);
      if (compEnd > compStart) {
        spans = _applyStyleOverlay(
          spans: spans,
          startUnit: compStart,
          endUnit: compEnd,
          fallbackStyle: resolvedStyle,
          transform: _withUnderline,
        );
      }
    }
    return TextSpan(
      style: resolvedStyle,
      children: spans,
    );
  }
}
