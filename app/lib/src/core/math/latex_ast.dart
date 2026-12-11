/// Mathematical expression abstract syntax tree (AST) node definitions.
///
/// Deserialized from the pure-Rust `flm_markdown::MathNode` parser (`crates/flm-markdown/src/math/mod.rs`),
/// carrying semantic [`FlmTokenKind`] classifications on leaf nodes so mathematical expressions and
/// syntax-highlighted code blocks share a single token palette.
library;

import '../markdown/flm_markdown_ast.dart';

/// Abstract node in a parsed LaTeX mathematical expression AST.
sealed class MathNode {
  const MathNode();

  /// Deserializes a [`MathNode`] from the JSON AST produced by `flm_markdown::parse_latex`.
  factory MathNode.fromJson(Map<String, dynamic> json) {
    final String type = json['type'] as String? ?? 'Text';
    return switch (type) {
      'Row' => RowMathNode(
          (json['children'] as List<dynamic>? ?? const <dynamic>[])
              .whereType<Map<String, dynamic>>()
              .map(MathNode.fromJson)
              .toList(growable: false),
        ),
      'Text' => TextMathNode(
          json['text'] as String? ?? '',
          isItalic: json['is_italic'] as bool? ?? false,
          isBold: json['is_bold'] as bool? ?? false,
          isMonospace: json['is_monospace'] as bool? ?? false,
          tokenKind: FlmTokenKind.fromWire(
            json['token_kind'] as String? ?? 'Plain',
          ),
        ),
      'Symbol' => SymbolMathNode(
          latex: json['latex'] as String? ?? '',
          unicode: json['unicode'] as String? ?? '',
          isLargeOperator: json['is_large_operator'] as bool? ?? false,
          isBinaryOrRelation: json['is_binary_or_relation'] as bool? ?? false,
          tokenKind: FlmTokenKind.fromWire(
            json['token_kind'] as String? ?? 'Operator',
          ),
        ),
      'Fraction' => FractionMathNode(
          numerator: _childOrEmpty(json['numerator']),
          denominator: _childOrEmpty(json['denominator']),
        ),
      'Sqrt' => SqrtMathNode(
          radicand: _childOrEmpty(json['radicand']),
          index: _optionalChild(json['index']),
        ),
      'Script' => ScriptMathNode(
          base: _childOrEmpty(json['base']),
          subscript: _optionalChild(json['subscript']),
          superscript: _optionalChild(json['superscript']),
        ),
      'Delimited' => DelimitedMathNode(
          left: json['left'] as String? ?? '',
          content: _childOrEmpty(json['content']),
          right: json['right'] as String? ?? '',
        ),
      'Function' => FunctionMathNode(
          name: json['name'] as String? ?? '',
          subscript: _optionalChild(json['subscript']),
        ),
      'Matrix' => MatrixMathNode(
          rows: (json['rows'] as List<dynamic>? ?? const <dynamic>[])
              .whereType<List<dynamic>>()
              .map(
                (List<dynamic> row) => row
                    .whereType<Map<String, dynamic>>()
                    .map(MathNode.fromJson)
                    .toList(growable: false),
              )
              .toList(growable: false),
          leftDelimiter: json['left_delimiter'] as String? ?? '',
          rightDelimiter: json['right_delimiter'] as String? ?? '',
        ),
      'Space' => SpaceMathNode((json['width'] as num?)?.toDouble() ?? 0.0),
      'Accent' => AccentMathNode(
          accent: json['accent'] as String? ?? '',
          base: _childOrEmpty(json['base']),
        ),
      _ => const TextMathNode(''),
    };
  }

  static MathNode _childOrEmpty(Object? raw) {
    if (raw is Map<String, dynamic>) {
      return MathNode.fromJson(raw);
    }
    return const TextMathNode('');
  }

  static MathNode? _optionalChild(Object? raw) {
    if (raw is Map<String, dynamic>) {
      return MathNode.fromJson(raw);
    }
    return null;
  }
}

/// Node wrapping a custom widget inside a mathematical expression tree.
class MatrixWrapperNode extends MathNode {
  final Object widget;
  const MatrixWrapperNode(this.widget);
}

/// A sequence of adjacent math nodes rendered in a row.
class RowMathNode extends MathNode {
  final List<MathNode> children;
  const RowMathNode(this.children);
}

/// Plain text, numeric literal, or math variable.
class TextMathNode extends MathNode {
  final String text;
  final bool isItalic;
  final bool isBold;
  final bool isMonospace;
  final FlmTokenKind tokenKind;

  const TextMathNode(
    this.text, {
    this.isItalic = false,
    this.isBold = false,
    this.isMonospace = false,
    this.tokenKind = FlmTokenKind.plain,
  });
}

/// A mathematical symbol (Greek letters, relation operators, arrows, etc.).
class SymbolMathNode extends MathNode {
  final String latex;
  final String unicode;
  final bool isLargeOperator;
  final bool isBinaryOrRelation;
  final FlmTokenKind tokenKind;

  const SymbolMathNode({
    required this.latex,
    required this.unicode,
    this.isLargeOperator = false,
    this.isBinaryOrRelation = false,
    this.tokenKind = FlmTokenKind.operator_,
  });
}

/// A fraction with a numerator, fraction bar, and denominator.
class FractionMathNode extends MathNode {
  final MathNode numerator;
  final MathNode denominator;

  const FractionMathNode({
    required this.numerator,
    required this.denominator,
  });
}

/// A square root or n-th root expression.
class SqrtMathNode extends MathNode {
  final MathNode radicand;
  final MathNode? index;

  const SqrtMathNode({required this.radicand, this.index});
}

/// Base with optional subscript and/or superscript.
class ScriptMathNode extends MathNode {
  final MathNode base;
  final MathNode? subscript;
  final MathNode? superscript;

  const ScriptMathNode({
    required this.base,
    this.subscript,
    this.superscript,
  });
}

/// Delimited expression with opening and closing brackets/parentheses.
class DelimitedMathNode extends MathNode {
  final String left;
  final MathNode content;
  final String right;

  const DelimitedMathNode({
    required this.left,
    required this.content,
    required this.right,
  });
}

/// Named mathematical function (e.g. sin, cos, lim, log).
class FunctionMathNode extends MathNode {
  final String name;
  final MathNode? subscript;

  const FunctionMathNode({required this.name, this.subscript});
}

/// Matrix or piecewise cases environment.
class MatrixMathNode extends MathNode {
  final List<List<MathNode>> rows;
  final String leftDelimiter;
  final String rightDelimiter;

  const MatrixMathNode({
    required this.rows,
    this.leftDelimiter = '',
    this.rightDelimiter = '',
  });
}

/// Explicit horizontal spacing (e.g. \quad, \,).
class SpaceMathNode extends MathNode {
  final double width;
  const SpaceMathNode(this.width);
}

/// Accent above a base symbol (e.g. \hat, \bar, \vec).
class AccentMathNode extends MathNode {
  final String accent;
  final MathNode base;

  const AccentMathNode({required this.accent, required this.base});
}
