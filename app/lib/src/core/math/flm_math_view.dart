export 'latex_ast.dart';
export 'math_node_widget.dart';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../constants/layout_constants.dart';
import '../constants/theme_constants.dart';
import '../markdown/flm_markdown_block_builders.dart';
import '../notifications/notification_coordinator.dart';
import 'latex_parser.dart';
import 'math_node_widget.dart';

/// Renders an inline LaTeX mathematical expression within rich text.
///
/// Consumes a pre-parsed [`MathNode`] AST from Rust `flm-markdown` when available,
/// or resolves it via [`LatexParser.parse`] (`RustMarkdownBridge.parseLatex`).
class FlmInlineMathView extends StatelessWidget {
  final String latex;
  final MathNode? ast;
  final TextStyle? style;

  const FlmInlineMathView({
    super.key,
    required this.latex,
    this.ast,
    this.style,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final effectiveStyle =
        style ?? theme.textTheme.bodyMedium ?? const TextStyle();
    final MathNode node = ast ?? LatexParser.parse(latex);

    return Padding(
      padding:
          const EdgeInsets.symmetric(horizontal: LayoutConstants.spacingMicro),
      child: FittedBox(
        fit: BoxFit.scaleDown,
        alignment: Alignment.centerLeft,
        child: MathNodeWidget(
          node: node,
          style: effectiveStyle,
          isDisplayMode: false,
        ),
      ),
    );
  }
}

/// Renders a block / display LaTeX mathematical formula with horizontal scrolling,
/// Rendered vs. syntax-highlighted Source toggle (via `FlmHighlightedCodeView`),
/// and one-click "Copy LaTeX" action.
class FlmDisplayMathView extends StatefulWidget {
  static const String latexLangId = 'latex';
  static const String labelRendered = 'Rendered';
  static const String labelSource = 'Source';
  static const String labelCopyLatex = 'Copy LaTeX';
  static const String snackbarCopiedLatex = 'Copied LaTeX formula to clipboard';

  static const double displayFontSize = 16.0;
  static const double surfaceBackgroundAlpha = 0.55;
  static const double mutedActionAlpha = 0.55;
  static const double actionIconSize = 10.5;
  static const double actionLabelFontSize = 9.5;
  static const double actionIconSpacing = 3.0;
  static const double actionButtonHorizontalPad = 5.0;
  static const double actionButtonVerticalPad = 2.0;
  static const double actionButtonRadius = 4.0;
  static const int snackbarDurationMs = 1200;

  final String latex;
  final MathNode? ast;
  final TextStyle? style;
  final bool showHeader;

  const FlmDisplayMathView({
    super.key,
    required this.latex,
    this.ast,
    this.style,
    this.showHeader = true,
  });

  @override
  State<FlmDisplayMathView> createState() => _FlmDisplayMathViewState();
}

class _FlmDisplayMathViewState extends State<FlmDisplayMathView> {
  bool _showSource = false;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final MathNode node = widget.ast ?? LatexParser.parse(widget.latex);

    final borderSide = BorderSide(
      color: theme.colorScheme.outlineVariant.withValues(
        alpha: ThemeConstants.borderOpacitySubtle,
      ),
    );

    final effectiveStyle =
        (widget.style ?? theme.textTheme.bodyLarge ?? const TextStyle())
            .copyWith(
      fontSize: FlmDisplayMathView.displayFontSize,
      color: theme.colorScheme.onSurface,
    );

    return Container(
      width: double.infinity,
      margin: const EdgeInsets.symmetric(vertical: LayoutConstants.spacingTiny),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow.withValues(
          alpha: FlmDisplayMathView.surfaceBackgroundAlpha,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        border: Border.fromBorderSide(borderSide),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          if (_showSource)
            FlmHighlightedCodeView(
              filenameOrLang: FlmDisplayMathView.latexLangId,
              code: widget.latex,
              showHeader: false,
            )
          else
            Padding(
              padding: EdgeInsets.fromLTRB(
                LayoutConstants.spacingMedium,
                LayoutConstants.spacingCompact,
                LayoutConstants.spacingMedium,
                widget.showHeader
                    ? LayoutConstants.spacingMicro
                    : LayoutConstants.spacingCompact,
              ),
              child: SingleChildScrollView(
                scrollDirection: Axis.horizontal,
                child: MathNodeWidget(
                  node: node,
                  style: effectiveStyle,
                  isDisplayMode: true,
                ),
              ),
            ),
          if (widget.showHeader) _buildActionBar(context, theme),
        ],
      ),
    );
  }

  Widget _buildActionBar(BuildContext context, ThemeData theme) {
    final Color mutedColor = theme.colorScheme.onSurfaceVariant.withValues(
      alpha: FlmDisplayMathView.mutedActionAlpha,
    );
    return Align(
      alignment: Alignment.centerRight,
      child: Padding(
        padding: const EdgeInsets.only(
          right: LayoutConstants.spacingExtraSmall,
          bottom: LayoutConstants.spacingTiny,
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            _buildActionButton(
              theme: theme,
              mutedColor: mutedColor,
              icon: _showSource ? Icons.functions_rounded : Icons.code_rounded,
              label: _showSource
                  ? FlmDisplayMathView.labelRendered
                  : FlmDisplayMathView.labelSource,
              onTap: () => setState(() => _showSource = !_showSource),
            ),
            const SizedBox(width: LayoutConstants.spacingTiny),
            _buildActionButton(
              theme: theme,
              mutedColor: mutedColor,
              icon: Icons.copy_rounded,
              label: FlmDisplayMathView.labelCopyLatex,
              onTap: () async {
                await Clipboard.setData(ClipboardData(text: widget.latex));
                if (context.mounted) {
                  NotificationCoordinator.notifyFromSnackBar(
                    context,
                    const SnackBar(
                      content: Text(FlmDisplayMathView.snackbarCopiedLatex),
                      duration: Duration(
                        milliseconds: FlmDisplayMathView.snackbarDurationMs,
                      ),
                    ),
                  );
                }
              },
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildActionButton({
    required ThemeData theme,
    required Color mutedColor,
    required IconData icon,
    required String label,
    required VoidCallback onTap,
  }) {
    return InkWell(
      borderRadius:
          BorderRadius.circular(FlmDisplayMathView.actionButtonRadius),
      onTap: onTap,
      child: Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: FlmDisplayMathView.actionButtonHorizontalPad,
          vertical: FlmDisplayMathView.actionButtonVerticalPad,
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              icon,
              size: FlmDisplayMathView.actionIconSize,
              color: mutedColor,
            ),
            const SizedBox(width: FlmDisplayMathView.actionIconSpacing),
            Text(
              label,
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: FlmDisplayMathView.actionLabelFontSize,
                color: mutedColor,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
