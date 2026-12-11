import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/trace_export_bundle.dart';
import 'package:ferrislm_app/src/features/nerd_stats/state/nerd_stats_providers.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'trace_export_dialog.dart';

/// Card containing telemetry trace bundle export trigger.
class NerdStatsTraceExportCard extends ConsumerWidget {
  /// Creates the trace export card.
  const NerdStatsTraceExportCard({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;

    return Card(
      key: const Key(NerdStatsConstants.traceExportSectionKey),
      elevation: 0,
      color: colors.surfaceContainerLow,
      shape: RoundedRectangleBorder(
        borderRadius: const BorderRadius.all(
          Radius.circular(LayoutConstants.radiusMedium),
        ),
        side: BorderSide(
          color: colors.outlineVariant.withValues(
            alpha: ThemeConstants.borderOpacitySubtle,
          ),
        ),
      ),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              NerdStatsConstants.traceExportDescription,
              style: theme.textTheme.bodySmall?.copyWith(
                color: colors.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            FilledButton.icon(
              key: const Key(NerdStatsConstants.traceExportButtonKey),
              onPressed: () {
                final TraceExportBundle bundle = ref.read(traceExportProvider);
                ModalGate.show<void>(
                  context: context,
                  builder: (BuildContext ctx) =>
                      TraceExportDialog(bundle: bundle),
                );
              },
              icon: const Icon(
                Icons.file_download_outlined,
                size: LayoutConstants.iconSizeSmall,
              ),
              label: const Text(kExportTraceButtonLabel),
            ),
          ],
        ),
      ),
    );
  }
}
