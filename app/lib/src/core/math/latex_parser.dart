export 'latex_ast.dart';

import '../markdown/rust_markdown_bridge.dart';
import 'latex_ast.dart';

/// LaTeX mathematical expression parser backed by the pure-Rust `flm-markdown` engine.
///
/// All lexical and structural analysis of LaTeX formulas occurs in Rust
/// (`crates/flm-markdown/src/math/parser.rs`); Flutter receives and displays
/// the strongly-typed [`MathNode`] AST.
abstract final class LatexParser {
  /// Parses [latex] into a [`MathNode`] AST via `RustMarkdownBridge.parseLatex`.
  static MathNode parse(String latex) {
    return RustMarkdownBridge.parseLatex(latex);
  }
}
