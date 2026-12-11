import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/storage_analyzer_workbench_constants.dart';
import '../../../core/constants/theme_constants.dart';

/// Dismissible status notification banner for [StorageAnalyzerWorkbench] operations (`L139.A.4`).
class StorageAnalyzerStatusBanner extends StatelessWidget {
  final String message;
  final VoidCallback onClose;

  static const String _failedKeyword = 'failed';
  static const String _errorKeyword = 'error';

  const StorageAnalyzerStatusBanner({
    super.key,
    required this.message,
    required this.onClose,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String lowerMessage = message.toLowerCase();
    final bool isError = lowerMessage.contains(_failedKeyword) ||
        lowerMessage.contains(_errorKeyword);
    final Color accentColor =
        isError ? theme.colorScheme.error : ThemeConstants.rustAccentGlow;

    return Container(
      key: const Key(StorageAnalyzerWorkbenchConstants.statusBannerKey),
      margin: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingMicro,
      ),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingFine,
      ),
      decoration: BoxDecoration(
        color: accentColor.withValues(
          alpha: StorageAnalyzerWorkbenchConstants.statusBannerAlpha,
        ),
        borderRadius: BorderRadius.circular(
          StorageAnalyzerWorkbenchConstants.bannerRadius,
        ),
        border: Border.all(
          color: accentColor.withValues(
            alpha: StorageAnalyzerWorkbenchConstants.statusBannerBorderAlpha,
          ),
        ),
      ),
      child: Row(
        children: <Widget>[
          Icon(
            isError
                ? Icons.error_outline_rounded
                : Icons.check_circle_outline_rounded,
            size: StorageAnalyzerWorkbenchConstants.statusIconSize,
            color: accentColor,
          ),
          const SizedBox(width: 8.0),
          Expanded(
            child: Text(
              message,
              style: theme.textTheme.bodySmall?.copyWith(
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
          IconButton(
            icon: const Icon(
              Icons.close,
              size: StorageAnalyzerWorkbenchConstants.statusCloseIconSize,
            ),
            visualDensity: VisualDensity.compact,
            onPressed: onClose,
          ),
        ],
      ),
    );
  }
}
