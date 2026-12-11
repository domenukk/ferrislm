import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../models/tool_execution.dart';

/// Renders streaming stdout and stderr lines for a running or completed tool execution.
class ToolStreamLinesSection extends StatelessWidget {
  final Key? sectionKey;
  final List<ToolStreamLine> lines;
  final bool dimStdout;

  const ToolStreamLinesSection({
    super.key,
    this.sectionKey,
    required this.lines,
    this.dimStdout = false,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final Color stdoutColor = dimStdout
        ? theme.colorScheme.onSurfaceVariant
        : theme.colorScheme.onSurface;
    final Color stderrColor = theme.colorScheme.error;

    final String baseKeyStr = sectionKey is ValueKey<String>
        ? (sectionKey as ValueKey<String>).value
        : (sectionKey?.toString() ?? 'stream_line');

    return Container(
      key: sectionKey,
      width: double.infinity,
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: ThemeConstants.codeBlockBgOpacity * 2,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          for (int i = 0; i < lines.length; i++)
            Text(
              lines[i].text,
              key: Key('${baseKeyStr}_line_$i'),
              style: theme.textTheme.bodySmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                color: lines[i].isStderr ? stderrColor : stdoutColor,
              ),
            ),
        ],
      ),
    );
  }
}
