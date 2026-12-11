import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../models/trace_export_bundle.dart';

/// Modal dialog previewing and exporting JSON telemetry trace bundle.
class TraceExportDialog extends StatelessWidget {
  /// Creates a trace export dialog.
  const TraceExportDialog({required this.bundle, super.key});

  /// Trace export bundle data.
  final TraceExportBundle bundle;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    final String jsonContent = bundle.toJsonString(pretty: true);
    final bool isNarrow =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;

    return AlertDialog(
      key: const Key(ToolActionConstants.traceExportDialogKey),
      insetPadding: EdgeInsets.symmetric(
        horizontal: isNarrow
            ? LayoutConstants.spacingLarge
            : LayoutConstants.spacingXXLarge,
        vertical: LayoutConstants.spacingLarge,
      ),
      title: _buildTitle(context, theme, colors),
      content: SizedBox(
        width: LayoutConstants.traceExportDialogWidth,
        height: isNarrow
            ? LayoutConstants.traceExportDialogCompactHeight
            : LayoutConstants.traceExportDialogHeight,
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _buildPrivacyBanner(theme, colors),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildJsonPreview(theme, colors, jsonContent),
          ],
        ),
      ),
      actions: _buildActions(context, jsonContent),
    );
  }

  Widget _buildTitle(
    BuildContext context,
    ThemeData theme,
    ColorScheme colors,
  ) {
    return Row(
      children: <Widget>[
        Icon(
          Icons.data_object,
          size: LayoutConstants.iconSizeMedium,
          color: colors.onSurfaceVariant,
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: Text(
            kExportTraceDialogTitle,
            style: theme.textTheme.titleMedium?.copyWith(
              fontWeight: FontWeight.bold,
            ),
          ),
        ),
        IconButton(
          icon: const Icon(Icons.close, size: 18.0),
          tooltip: kCloseLabel,
          visualDensity: VisualDensity.compact,
          onPressed: () => Navigator.of(context).pop(),
        ),
      ],
    );
  }

  Widget _buildPrivacyBanner(ThemeData theme, ColorScheme colors) {
    return Container(
      padding: const EdgeInsetsDirectional.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: colors.surfaceContainerHighest,
        borderRadius: const BorderRadius.all(
          Radius.circular(LayoutConstants.radiusSmall),
        ),
      ),
      child: Row(
        children: <Widget>[
          Icon(
            Icons.shield_outlined,
            size: LayoutConstants.iconSizeSmall,
            color: colors.onSurfaceVariant,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              kTracePrivacyBannerText,
              style: theme.textTheme.bodySmall?.copyWith(
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
          Text(
            '${bundle.frames.length} frames',
            style: theme.textTheme.labelSmall?.copyWith(
              color: colors.onSurfaceVariant,
              fontFeatures: const <FontFeature>[
                FontFeature.tabularFigures(),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildJsonPreview(
    ThemeData theme,
    ColorScheme colors,
    String jsonContent,
  ) {
    return Expanded(
      child: Container(
        padding: const EdgeInsetsDirectional.all(LayoutConstants.spacingMedium),
        decoration: BoxDecoration(
          color: colors.surfaceContainerLow,
          borderRadius: const BorderRadius.all(
            Radius.circular(LayoutConstants.radiusSmall),
          ),
        ),
        child: SingleChildScrollView(
          child: SelectableText(
            jsonContent,
            key: const Key(ToolActionConstants.traceExportJsonPreviewKey),
            style: theme.textTheme.bodySmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            ),
          ),
        ),
      ),
    );
  }

  List<Widget> _buildActions(BuildContext context, String jsonContent) {
    return <Widget>[
      TextButton(
        key: const Key(ToolActionConstants.traceExportCloseButtonKey),
        onPressed: () => Navigator.of(context).pop(),
        child: const Text(kCloseLabel),
      ),
      FilledButton.icon(
        key: const Key(ToolActionConstants.traceExportCopyButtonKey),
        onPressed: () async {
          await Clipboard.setData(ClipboardData(text: jsonContent));
          if (context.mounted) {
            NotificationCoordinator.notifyFromSnackBar(
              context,
              const SnackBar(
                content: Text(kExportTraceSuccess),
                duration: Duration(seconds: 2),
              ),
            );
            Navigator.of(context).pop();
          }
        },
        icon: const Icon(Icons.copy, size: LayoutConstants.iconSizeSmallMedium),
        label: const Text(kClipboardCopyLabel),
      ),
    ];
  }
}
