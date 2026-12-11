import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/file_history_and_diff_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/utils/file_ingestion_helper.dart';
import '../../models/project_workspace.dart';
import 'metadata_summary_card.dart';
import 'revision_history_card.dart';

export 'metadata_summary_card.dart';
export 'revision_history_card.dart';

/// Rich File Metadata Inspector & Revision History Timeline inside [FilePreviewWorkbench].
class FileHistoryAndInfoPanel extends ConsumerWidget {
  final ProjectFileItem item;
  final VoidCallback? onSwitchToPreview;
  final Future<void> Function(String path, FileRevisionEntry revision)?
      onRestoreRevision;
  final void Function(
    BuildContext context,
    ProjectFileItem item,
    FileRevisionEntry revision,
  )? onShowDiff;

  const FileHistoryAndInfoPanel({
    super.key,
    required this.item,
    this.onSwitchToPreview,
    this.onRestoreRevision,
    this.onShowDiff,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final List<FileRevisionEntry> revisions = item.effectiveHistory;
    final String sha256Full = item.content != null
        ? ContentAddressing.computeSha256Hex(utf8.encode(item.content!))
        : '—';
    final String sha256Short = sha256Full != '—' && sha256Full.length > 16
        ? '${sha256Full.substring(0, 16)}…'
        : sha256Full;
    final int lineCount = item.lineCount;

    return ListView(
      key: FileHistoryAndDiffConstants.historyPanelKey,
      padding: const EdgeInsets.symmetric(vertical: 4.0),
      children: <Widget>[
        MetadataSummaryCard(
          item: item,
          revisions: revisions,
          sha256Short: sha256Short,
          lineCount: lineCount,
        ),
        const SizedBox(height: LayoutConstants.spacingMedium),
        RevisionHistoryHeader(
          revisionsCount: revisions.length,
          latestVersion: item.latestVersion,
        ),
        const SizedBox(height: 8.0),
        Column(
          key: FileHistoryAndDiffConstants.revisionHistoryListKey,
          children: <Widget>[
            for (int idx = 0; idx < revisions.length; idx++)
              RevisionHistoryCard(
                item: item,
                revision: revisions[idx],
                isLatest: idx == 0,
                onShowDiff: onShowDiff,
                onRestoreRevision: onRestoreRevision,
                onSwitchToPreview: onSwitchToPreview,
              ),
          ],
        ),
      ],
    );
  }
}
