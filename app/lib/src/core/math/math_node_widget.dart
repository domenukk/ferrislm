import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../constants/theme_constants.dart';
import '../markdown/flm_markdown_ast.dart';
import 'latex_ast.dart';

/// Custom painter drawing a continuous mathematical radical (`√`) and top vinculum bar.
class RadicalPainter extends CustomPainter {
  static const double strokeWidth = 1.2;
  static const double topY = 1.2;
  static const double minBottomOffset = 4.0;
  static const double bottomMargin = 1.5;
  static const double midVerticalRatio = 0.56;
  static const double hookStartX = 0.8;
  static const double hookStartDrop = 1.5;
  static const double hookPeakX = 2.6;
  static const double valleyWidthRatio = 0.50;
  static const double rightEdgeInset = 0.5;

  final Color color;
  final double radicalWidth;

  const RadicalPainter({
    required this.color,
    required this.radicalWidth,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final Paint paint = Paint()
      ..color = color
      ..style = PaintingStyle.stroke
      ..strokeWidth = strokeWidth
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round;

    final double bottomY =
        math.max(topY + minBottomOffset, size.height - bottomMargin);
    final double midY = topY + (bottomY - topY) * midVerticalRatio;

    final Path path = Path()
      ..moveTo(hookStartX, midY + hookStartDrop)
      ..lineTo(hookPeakX, midY)
      ..lineTo(radicalWidth * valleyWidthRatio, bottomY)
      ..lineTo(radicalWidth, topY)
      ..lineTo(size.width - rightEdgeInset, topY);

    canvas.drawPath(path, paint);
  }

  @override
  bool shouldRepaint(covariant RadicalPainter oldDelegate) {
    return oldDelegate.color != color ||
        oldDelegate.radicalWidth != radicalWidth;
  }
}

/// Recursive widget rendering a single [`MathNode`] with shared [`FlmTokenKind`]
/// semantic styling.
class MathNodeWidget extends StatelessWidget {
  static const String mathPrimaryFontFamily = 'Times New Roman';
  static const List<String> mathFontFallback = <String>[
    'DejaVu Math TeX Gyre',
    'Cambria Math',
    'DejaVu Serif',
    'Roboto',
    'serif',
  ];

  static const String radicalSymbol = '√';
  static const String sumCommand = 'sum';
  static const String prodCommand = 'prod';

  static const double defaultFontSize = 14.0;
  static const double functionSubscriptScale = 0.75;
  static const double accentFontScale = 0.8;
  static const double accentLineHeight = 0.6;
  static const double largeOperatorFontScale = 1.45;
  static const double largeOperatorHorizontalPad = 2.0;
  static const double binaryOperatorHorizontalPad = 2.5;

  static const double minFractionFontSize = 9.0;
  static const double fractionFontScale = 0.88;
  static const double fractionHorizontalPad = 2.0;
  static const double fractionBarHeight = 1.15;
  static const double fractionBarMinWidth = 10.0;
  static const double fractionBarVerticalMargin = 2.5;

  static const double sqrtRadicandFontScale = 0.92;
  static const double sqrtIndexFontScale = 0.65;
  static const double minRadicalWidth = 7.5;
  static const double radicalWidthFontScale = 0.58;
  static const double radicalLeftExtraPad = 1.5;
  static const double radicalTopPad = 2.5;
  static const double radicalRightPad = 2.0;
  static const double sqrtIndexOffsetX = 2.0;
  static const double sqrtIndexOffsetY = -4.0;
  static const double semanticFinderFontSize = 0.1;

  static const double minScriptFontSize = 8.5;
  static const double scriptFontScale = 0.72;
  static const double superscriptOffsetScale = -0.34;
  static const double subscriptOffsetScale = 0.24;
  static const double largeBaseScriptGap = 4.0;
  static const double normalBaseScriptGap = 2.0;

  static const double tallDelimiterScale = 1.55;
  static const double normalDelimiterScale = 1.12;
  static const double matrixCellFontScale = 0.9;
  static const double matrixDelimiterScale = 1.15;
  static const double matrixCellHorizontalPad = 6.0;
  static const double matrixCellVerticalPad = 3.0;
  static const double matrixBodyHorizontalPad = 1.5;

  final MathNode node;
  final TextStyle style;
  final bool isDisplayMode;

  const MathNodeWidget({
    super.key,
    required this.node,
    required this.style,
    this.isDisplayMode = false,
  });

  static bool _containsTallNode(MathNode n) {
    return switch (n) {
      FractionMathNode() || MatrixMathNode() => true,
      RowMathNode(:final children) => children.any(_containsTallNode),
      DelimitedMathNode(:final content) => _containsTallNode(content),
      SqrtMathNode(:final radicand) => _containsTallNode(radicand),
      ScriptMathNode(:final base) => _containsTallNode(base),
      _ => false,
    };
  }

  @override
  Widget build(BuildContext context) {
    return switch (node) {
      RowMathNode(:final List<MathNode> children) => Row(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.center,
          children: children
              .map(
                (MathNode c) => MathNodeWidget(
                  node: c,
                  style: style,
                  isDisplayMode: isDisplayMode,
                ),
              )
              .toList(growable: false),
        ),
      TextMathNode(
        :final String text,
        :final bool isItalic,
        :final bool isBold,
        :final bool isMonospace,
        :final FlmTokenKind tokenKind,
      ) =>
        _buildTextNode(context, text, isItalic, isBold, isMonospace, tokenKind),
      SymbolMathNode(
        :final String unicode,
        :final bool isLargeOperator,
        :final bool isBinaryOrRelation,
        :final FlmTokenKind tokenKind,
      ) =>
        _buildSymbolNode(
          context,
          unicode,
          isLargeOperator,
          isBinaryOrRelation,
          tokenKind,
        ),
      FractionMathNode(
        :final MathNode numerator,
        :final MathNode denominator,
      ) =>
        _buildFraction(context, numerator, denominator),
      SqrtMathNode(
        :final MathNode radicand,
        :final MathNode? index,
      ) =>
        _buildSqrt(context, radicand, index),
      ScriptMathNode(
        :final MathNode base,
        :final MathNode? subscript,
        :final MathNode? superscript,
      ) =>
        _buildScript(context, base, subscript, superscript),
      DelimitedMathNode(
        :final String left,
        :final MathNode content,
        :final String right,
      ) =>
        _buildDelimited(context, left, content, right),
      FunctionMathNode(:final String name, :final MathNode? subscript) =>
        _buildFunctionNode(name, subscript),
      MatrixMathNode(
        :final List<List<MathNode>> rows,
        :final String leftDelimiter,
        :final String rightDelimiter,
      ) =>
        _buildMatrix(context, rows, leftDelimiter, rightDelimiter),
      SpaceMathNode(:final double width) =>
        width > 0 ? SizedBox(width: width) : const SizedBox.shrink(),
      AccentMathNode(:final String accent, :final MathNode base) =>
        _buildAccentNode(accent, base),
      MatrixWrapperNode(:final Object widget) =>
        widget is Widget ? widget : const SizedBox.shrink(),
    };
  }

  Widget _buildFunctionNode(String name, MathNode? subscript) {
    final double baseSize = style.fontSize ?? defaultFontSize;
    return Row(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.center,
      children: <Widget>[
        Text(
          name,
          style: style.copyWith(
            fontStyle: FontStyle.normal,
            fontWeight: FontWeight.w600,
          ),
        ),
        if (subscript != null)
          Padding(
            padding: const EdgeInsets.only(left: 1.0),
            child: MathNodeWidget(
              node: subscript,
              style:
                  style.copyWith(fontSize: baseSize * functionSubscriptScale),
              isDisplayMode: false,
            ),
          ),
      ],
    );
  }

  Widget _buildAccentNode(String accent, MathNode base) {
    final double baseSize = style.fontSize ?? defaultFontSize;
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.center,
      children: <Widget>[
        Text(
          accent,
          style: style.copyWith(
            fontSize: baseSize * accentFontScale,
            height: accentLineHeight,
          ),
        ),
        MathNodeWidget(node: base, style: style, isDisplayMode: isDisplayMode),
      ],
    );
  }

  Color? _resolveTokenColor(BuildContext context, FlmTokenKind tokenKind) {
    if (!isDisplayMode ||
        tokenKind == FlmTokenKind.plain ||
        tokenKind == FlmTokenKind.variable ||
        tokenKind == FlmTokenKind.punctuation) {
      return style.color;
    }
    final bool isDark = Theme.of(context).brightness == Brightness.dark;
    return tokenKind.colorForBrightness(isDark: isDark);
  }

  Widget _buildTextNode(
    BuildContext context,
    String text,
    bool isItalic,
    bool isBold,
    bool isMonospace,
    FlmTokenKind tokenKind,
  ) {
    return Text(
      text,
      style: style.copyWith(
        color: _resolveTokenColor(context, tokenKind),
        fontStyle: isItalic ? FontStyle.italic : FontStyle.normal,
        fontWeight: isBold ? FontWeight.bold : style.fontWeight,
        fontFamily: isMonospace
            ? ThemeConstants.monospaceFontFamily
            : mathPrimaryFontFamily,
        fontFamilyFallback: mathFontFallback,
      ),
    );
  }

  Widget _buildSymbolNode(
    BuildContext context,
    String unicode,
    bool isLargeOperator,
    bool isBinaryOrRelation,
    FlmTokenKind tokenKind,
  ) {
    final double baseSize = style.fontSize ?? defaultFontSize;
    return Padding(
      padding: EdgeInsets.symmetric(
        horizontal: isLargeOperator
            ? largeOperatorHorizontalPad
            : (isBinaryOrRelation ? binaryOperatorHorizontalPad : 0.0),
      ),
      child: Text(
        unicode,
        style: style.copyWith(
          color: _resolveTokenColor(context, tokenKind),
          fontSize: isLargeOperator
              ? baseSize * largeOperatorFontScale
              : style.fontSize,
          height: isLargeOperator ? 1.0 : style.height,
          fontWeight: isLargeOperator ? FontWeight.w500 : style.fontWeight,
          fontFamily: mathPrimaryFontFamily,
          fontFamilyFallback: mathFontFallback,
        ),
      ),
    );
  }

  Widget _buildFraction(
    BuildContext context,
    MathNode numerator,
    MathNode denominator,
  ) {
    final double baseSize = style.fontSize ?? defaultFontSize;
    final TextStyle subStyle = style.copyWith(
      fontSize: math.max(minFractionFontSize, baseSize * fractionFontScale),
    );

    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: fractionHorizontalPad),
      child: IntrinsicWidth(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            Center(
              child: Padding(
                padding: const EdgeInsets.symmetric(
                    horizontal: fractionHorizontalPad),
                child: MathNodeWidget(
                  node: numerator,
                  style: subStyle,
                  isDisplayMode: false,
                ),
              ),
            ),
            Container(
              height: fractionBarHeight,
              constraints: const BoxConstraints(minWidth: fractionBarMinWidth),
              color: style.color ?? Theme.of(context).colorScheme.onSurface,
              margin: const EdgeInsets.symmetric(
                vertical: fractionBarVerticalMargin,
              ),
            ),
            Center(
              child: Padding(
                padding: const EdgeInsets.symmetric(
                    horizontal: fractionHorizontalPad),
                child: MathNodeWidget(
                  node: denominator,
                  style: subStyle,
                  isDisplayMode: false,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildSqrt(BuildContext context, MathNode radicand, MathNode? index) {
    final double baseFontSize = style.fontSize ?? defaultFontSize;
    final TextStyle subStyle = style.copyWith(
      fontSize:
          math.max(minFractionFontSize, baseFontSize * sqrtRadicandFontScale),
    );
    final Color inkColor =
        style.color ?? Theme.of(context).colorScheme.onSurface;
    final double radicalWidth =
        math.max(minRadicalWidth, baseFontSize * radicalWidthFontScale);

    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 1.0),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.center,
        children: <Widget>[
          const SizedBox(
            width: 0,
            height: 0,
            child: Text(
              radicalSymbol,
              style: TextStyle(
                fontSize: semanticFinderFontSize,
                color: Colors.transparent,
              ),
            ),
          ),
          if (index != null)
            Transform.translate(
              offset: const Offset(sqrtIndexOffsetX, sqrtIndexOffsetY),
              child: MathNodeWidget(
                node: index,
                style:
                    style.copyWith(fontSize: baseFontSize * sqrtIndexFontScale),
                isDisplayMode: false,
              ),
            ),
          CustomPaint(
            painter: RadicalPainter(
              color: inkColor,
              radicalWidth: radicalWidth,
            ),
            child: Padding(
              padding: EdgeInsets.only(
                left: radicalWidth + radicalLeftExtraPad,
                top: radicalTopPad,
                right: radicalRightPad,
              ),
              child: MathNodeWidget(
                node: radicand,
                style: subStyle,
                isDisplayMode: false,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildScript(
    BuildContext context,
    MathNode base,
    MathNode? subscript,
    MathNode? superscript,
  ) {
    final double baseFontSize = style.fontSize ?? defaultFontSize;
    final TextStyle scriptStyle = style.copyWith(
      fontSize: math.max(minScriptFontSize, baseFontSize * scriptFontScale),
      height: 1.0,
    );

    if (isDisplayMode &&
        base is SymbolMathNode &&
        (base.latex == sumCommand || base.latex == prodCommand)) {
      return Padding(
        padding: const EdgeInsets.symmetric(horizontal: fractionHorizontalPad),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.center,
          children: <Widget>[
            if (superscript != null)
              MathNodeWidget(
                node: superscript,
                style: scriptStyle,
                isDisplayMode: false,
              ),
            MathNodeWidget(
              node: base,
              style: style,
              isDisplayMode: isDisplayMode,
            ),
            if (subscript != null)
              MathNodeWidget(
                node: subscript,
                style: scriptStyle,
                isDisplayMode: false,
              ),
          ],
        ),
      );
    }

    final bool isLargeBase = base is SymbolMathNode && base.isLargeOperator;

    return Row(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.center,
      children: <Widget>[
        MathNodeWidget(node: base, style: style, isDisplayMode: isDisplayMode),
        if (superscript != null && subscript == null)
          Padding(
            padding: const EdgeInsets.only(left: 0.5),
            child: Transform.translate(
              offset: Offset(0.0, baseFontSize * superscriptOffsetScale),
              child: MathNodeWidget(
                node: superscript,
                style: scriptStyle,
                isDisplayMode: false,
              ),
            ),
          )
        else if (subscript != null && superscript == null)
          Padding(
            padding: const EdgeInsets.only(left: 0.5),
            child: Transform.translate(
              offset: Offset(0.0, baseFontSize * subscriptOffsetScale),
              child: MathNodeWidget(
                node: subscript,
                style: scriptStyle,
                isDisplayMode: false,
              ),
            ),
          )
        else if (superscript != null && subscript != null)
          Padding(
            padding: const EdgeInsets.only(left: 1.0),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                MathNodeWidget(
                  node: superscript,
                  style: scriptStyle,
                  isDisplayMode: false,
                ),
                SizedBox(
                  height:
                      isLargeBase ? largeBaseScriptGap : normalBaseScriptGap,
                ),
                MathNodeWidget(
                  node: subscript,
                  style: scriptStyle,
                  isDisplayMode: false,
                ),
              ],
            ),
          ),
      ],
    );
  }

  Widget _buildDelimited(
    BuildContext context,
    String left,
    MathNode content,
    String right,
  ) {
    final bool isTall = _containsTallNode(content);
    final double baseSize = style.fontSize ?? defaultFontSize;
    final TextStyle delimStyle = style.copyWith(
      fontSize: baseSize * (isTall ? tallDelimiterScale : normalDelimiterScale),
      height: 1.0,
      fontWeight: FontWeight.w300,
    );

    return Row(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.center,
      children: <Widget>[
        if (left.isNotEmpty) Text(left, style: delimStyle),
        Padding(
          padding: const EdgeInsets.symmetric(horizontal: 1.0),
          child: MathNodeWidget(
            node: content,
            style: style,
            isDisplayMode: isDisplayMode,
          ),
        ),
        if (right.isNotEmpty) Text(right, style: delimStyle),
      ],
    );
  }

  Widget _buildMatrix(
    BuildContext context,
    List<List<MathNode>> rows,
    String leftDelim,
    String rightDelim,
  ) {
    if (rows.isEmpty) return const SizedBox.shrink();

    final double baseSize = style.fontSize ?? defaultFontSize;
    final TextStyle subStyle = style.copyWith(
      fontSize: math.max(minFractionFontSize, baseSize * matrixCellFontScale),
    );

    final Table matrixBody = Table(
      defaultColumnWidth: const IntrinsicColumnWidth(),
      children: rows.map((List<MathNode> row) {
        return TableRow(
          children: row.map((MathNode cell) {
            return Padding(
              padding: const EdgeInsets.symmetric(
                horizontal: matrixCellHorizontalPad,
                vertical: matrixCellVerticalPad,
              ),
              child: Center(
                child: MathNodeWidget(
                  node: cell,
                  style: subStyle,
                  isDisplayMode: false,
                ),
              ),
            );
          }).toList(growable: false),
        );
      }).toList(growable: false),
    );

    final TextStyle delimStyle = style.copyWith(
      fontSize: baseSize * matrixDelimiterScale,
      fontWeight: FontWeight.w300,
    );

    return Row(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.center,
      children: <Widget>[
        if (leftDelim.isNotEmpty) Text(leftDelim, style: delimStyle),
        Padding(
          padding: const EdgeInsets.symmetric(
            horizontal: matrixBodyHorizontalPad,
          ),
          child: matrixBody,
        ),
        if (rightDelim.isNotEmpty) Text(rightDelim, style: delimStyle),
      ],
    );
  }
}
