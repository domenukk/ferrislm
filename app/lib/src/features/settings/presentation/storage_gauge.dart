import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/utils/formatting_utils.dart';
import '../../project/presentation/storage_analyzer_workbench.dart';

/// Centralized constants and keys for [StorageGauge].
abstract final class StorageGaugeConstants {
  static const String cardKey = ToolActionConstants.storageGaugeCardKey;
  static const String openAnalyzerButtonKey =
      ToolActionConstants.storageGaugeOpenAnalyzerButtonKey;
  static const String clearCacheButtonKey = 'storage_gauge_clear_cache_button';
}

/// Card widget presenting local model and conversation disk usage with cache clear & Space Analyzer actions.
class StorageGauge extends StatelessWidget {
  static const Key cardKey = Key(StorageGaugeConstants.cardKey);
  static const Key openAnalyzerButtonKey =
      Key(StorageGaugeConstants.openAnalyzerButtonKey);
  static const Key clearCacheButtonKey =
      Key(StorageGaugeConstants.clearCacheButtonKey);

  final int usedBytes;
  final VoidCallback onClearCache;
  final VoidCallback? onOpenStorageAnalyzer;

  const StorageGauge({
    super.key,
    required this.usedBytes,
    required this.onClearCache,
    this.onOpenStorageAnalyzer,
  });

  static const double _maxDesktopAnalyzerWidth = 680.0;

  void _openAnalyzerSheet(BuildContext context) {
    if (onOpenStorageAnalyzer != null) {
      onOpenStorageAnalyzer!();
      return;
    }
    ModalGate.show<void>(
      context: context,
      barrierColor: Colors.black54,
      builder: (BuildContext sheetContext) {
        final ThemeData theme = Theme.of(sheetContext);
        return Align(
          alignment: Alignment.bottomCenter,
          child: ConstrainedBox(
            constraints: BoxConstraints(
              maxWidth: _maxDesktopAnalyzerWidth,
              maxHeight: MediaQuery.sizeOf(sheetContext).height *
                  LayoutConstants.modalSheetMaxHeightFraction,
            ),
            child: Material(
              color: theme.colorScheme.surface,
              borderRadius: const BorderRadius.vertical(
                top: Radius.circular(LayoutConstants.radiusLarge),
              ),
              clipBehavior: Clip.antiAlias,
              child: Scaffold(
                backgroundColor: theme.colorScheme.surface,
                appBar: AppBar(
                  toolbarHeight: LayoutConstants.appBarCompactHeight,
                  title: const Text(StorageAnalyzerConstants.workbenchTitle),
                  leading: IconButton(
                    icon: const Icon(Icons.close_rounded),
                    onPressed: () => Navigator.of(sheetContext).pop(),
                  ),
                ),
                body: const StorageAnalyzerWorkbench(),
              ),
            ),
          ),
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final formattedSize = FormattingUtils.formatBytes(usedBytes);

    return Card(
      key: StorageGauge.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              StringConstants.storageSectionTitle,
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.bold,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: <Widget>[
                Flexible(
                  child: Text(
                    StringConstants.storageUsageLabel,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodyMedium,
                  ),
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Flexible(
                  child: Text(
                    formattedSize,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodyMedium?.copyWith(
                      fontWeight: FontWeight.bold,
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            Wrap(
              spacing: LayoutConstants.spacingSmall,
              runSpacing: LayoutConstants.spacingSmall,
              children: <Widget>[
                FilledButton.tonalIcon(
                  key: StorageGauge.openAnalyzerButtonKey,
                  icon: const Icon(
                    Icons.pie_chart_outline_rounded,
                    size: LayoutConstants.iconSizeSmallMedium,
                  ),
                  label: const Text(
                    ToolActionConstants.inspectAndCleanSpaceAction,
                  ),
                  onPressed: () => _openAnalyzerSheet(context),
                ),
                OutlinedButton.icon(
                  key: StorageGauge.clearCacheButtonKey,
                  icon: const Icon(Icons.delete_outline),
                  label: const Text(StringConstants.clearCacheButton),
                  onPressed: onClearCache,
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }
}
