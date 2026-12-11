import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../constants/layout_constants.dart';
import '../constants/theme_constants.dart';
import '../notifications/notification_coordinator.dart';

/// Top header bar for [FlmHighlightedCodeView] featuring file/language title,
/// line count telemetry, and actionable tool buttons (Run, Save, Preview, Expand, Wrap, Copy).
class FlmCodeBlockHeader extends StatelessWidget {
  static const Key _previewHtmlButtonKey = Key('code_preview_html_button');
  static const String _previewHtmlTooltip = 'Preview HTML';
  static const double _previewHtmlIconSize = 13.0;
  static const double _previewHtmlBorderRadius = 4.0;
  static const double _previewHtmlHorizontalPadding = 4.0;
  static const double _previewHtmlVerticalPadding = 2.0;

  const FlmCodeBlockHeader({
    super.key,
    required this.lineCount,
    required this.filenameOrLang,
    required this.code,
    required this.embeddedInWorkbench,
    required this.canRun,
    required this.canSaveToWorkspace,
    required this.wrapEnabled,
    required this.onRun,
    required this.onSaveToWorkspace,
    required this.onExpand,
    required this.onToggleWordWrap,
    this.onPreviewHtml,
  });

  final int lineCount;
  final String filenameOrLang;
  final String code;
  final bool embeddedInWorkbench;
  final bool canRun;
  final bool canSaveToWorkspace;
  final bool wrapEnabled;
  final VoidCallback? onRun;
  final VoidCallback? onSaveToWorkspace;
  final VoidCallback? onExpand;
  final VoidCallback? onToggleWordWrap;
  final VoidCallback? onPreviewHtml;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: 5,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: 0.45,
        ),
      ),
      child: Wrap(
        spacing: 6,
        runSpacing: 4,
        alignment: WrapAlignment.spaceBetween,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: <Widget>[
          Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Icon(
                Icons.code_rounded,
                size: 14,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              const SizedBox(width: 5),
              ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 180),
                child: Text(
                  embeddedInWorkbench
                      ? '$lineCount ${lineCount == 1 ? "line" : "lines"}'
                      : (filenameOrLang.isEmpty
                          ? 'text'
                          : '$filenameOrLang · $lineCount ${lineCount == 1 ? "line" : "lines"}'),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: 10.5,
                    color: theme.colorScheme.onSurfaceVariant,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
            ],
          ),
          _buildActionToolbar(context, theme),
        ],
      ),
    );
  }

  Widget _buildActionToolbar(BuildContext context, ThemeData theme) {
    return Wrap(
      spacing: 5,
      runSpacing: 4,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: <Widget>[
        if (canRun) ..._buildRunAndSaveButtons(theme),
        if (onPreviewHtml != null) _buildPreviewHtmlButton(theme),
        InkWell(
          key: const Key('code_expand_button'),
          borderRadius: BorderRadius.circular(5),
          onTap: onExpand,
          child: Container(
            padding: const EdgeInsets.symmetric(
              horizontal: 5.5,
              vertical: 2.5,
            ),
            decoration: BoxDecoration(
              color: theme.colorScheme.surfaceContainerHighest
                  .withValues(alpha: 0.55),
              borderRadius: BorderRadius.circular(5),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Icon(
                  Icons.open_in_full_rounded,
                  size: 11,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
                const SizedBox(width: 3),
                Text(
                  'Expand',
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontSize: 10,
                    fontWeight: FontWeight.w600,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ],
            ),
          ),
        ),
        InkWell(
          key: const Key('code_word_wrap_toggle'),
          borderRadius: BorderRadius.circular(5),
          onTap: onToggleWordWrap,
          child: Container(
            padding: const EdgeInsets.symmetric(
              horizontal: 5.5,
              vertical: 2.5,
            ),
            decoration: BoxDecoration(
              color: wrapEnabled
                  ? theme.colorScheme.primaryContainer.withValues(alpha: 0.55)
                  : theme.colorScheme.surfaceContainerHighest
                      .withValues(alpha: 0.55),
              borderRadius: BorderRadius.circular(5),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Icon(
                  wrapEnabled
                      ? Icons.wrap_text_rounded
                      : Icons.swap_horiz_rounded,
                  size: 11.5,
                  color: wrapEnabled
                      ? theme.colorScheme.primary
                      : theme.colorScheme.onSurfaceVariant,
                ),
                const SizedBox(width: 3),
                Text(
                  'Wrap',
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontSize: 10,
                    fontWeight: FontWeight.w700,
                    color: wrapEnabled
                        ? theme.colorScheme.primary
                        : theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ],
            ),
          ),
        ),
        _buildCopyButton(context, theme),
      ],
    );
  }

  List<Widget> _buildRunAndSaveButtons(ThemeData theme) {
    return <Widget>[
      InkWell(
        key: const Key('code_run_button'),
        borderRadius: BorderRadius.circular(5),
        onTap: onRun,
        child: Container(
          padding: const EdgeInsets.symmetric(
            horizontal: 6.0,
            vertical: 2.5,
          ),
          decoration: BoxDecoration(
            color: ThemeConstants.primarySeedColor.withValues(
              alpha: 0.16,
            ),
            borderRadius: BorderRadius.circular(5),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              const Icon(
                Icons.play_arrow_rounded,
                size: 12,
                color: ThemeConstants.rustAccentGlow,
              ),
              const SizedBox(width: 2.5),
              Text(
                'Run',
                style: theme.textTheme.labelSmall?.copyWith(
                  fontSize: 10,
                  fontWeight: FontWeight.w700,
                  color: ThemeConstants.rustAccentGlow,
                ),
              ),
            ],
          ),
        ),
      ),
      if (canSaveToWorkspace)
        InkWell(
          key: const Key('code_save_to_workspace_button'),
          borderRadius: BorderRadius.circular(5),
          onTap: onSaveToWorkspace,
          child: Container(
            padding: const EdgeInsets.symmetric(
              horizontal: 5.5,
              vertical: 2.5,
            ),
            decoration: BoxDecoration(
              color: theme.colorScheme.surfaceContainerHighest
                  .withValues(alpha: 0.55),
              borderRadius: BorderRadius.circular(5),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Icon(
                  Icons.save_alt_rounded,
                  size: 11,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
                const SizedBox(width: 3),
                Text(
                  'Save',
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontSize: 10,
                    fontWeight: FontWeight.w600,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ],
            ),
          ),
        ),
    ];
  }

  Widget _buildPreviewHtmlButton(ThemeData theme) {
    return Tooltip(
      message: _previewHtmlTooltip,
      child: InkWell(
        key: _previewHtmlButtonKey,
        borderRadius: BorderRadius.circular(_previewHtmlBorderRadius),
        onTap: onPreviewHtml,
        child: Padding(
          padding: const EdgeInsets.symmetric(
            horizontal: _previewHtmlHorizontalPadding,
            vertical: _previewHtmlVerticalPadding,
          ),
          child: Icon(
            Icons.visibility_outlined,
            size: _previewHtmlIconSize,
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      ),
    );
  }

  Widget _buildCopyButton(BuildContext context, ThemeData theme) {
    return InkWell(
      key: const Key('code_copy_button'),
      borderRadius: BorderRadius.circular(4),
      onTap: () async {
        await Clipboard.setData(
          ClipboardData(text: code),
        );
        if (context.mounted) {
          NotificationCoordinator.notifyFromSnackBar(
            context,
            const SnackBar(
              content: Text('Copied code block to clipboard'),
              duration: Duration(milliseconds: 1200),
            ),
          );
        }
      },
      child: Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: 5,
          vertical: 2,
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              Icons.copy_outlined,
              size: 11.5,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(width: 3),
            Text(
              'Copy',
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: 10,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
