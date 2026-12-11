import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/notifications/modal_gate.dart';
import '../../../../core/notifications/notification_coordinator.dart';
import '../../../../core/services/backend_service_provider.dart';
import '../../../../core/utils/formatting_utils.dart';
import '../../../../core/widgets/dismissible_bottom_sheet_shell.dart';
import '../../models/model_item.dart';
import '../../providers/model_manager_provider.dart';
import 'model_delete_confirmation.dart';
import 'onboarding_svg_icons.dart';

/// Widget keys for [FreeSpaceSheet].
abstract final class FreeSpaceSheetKeys {
  static const Key sheet = Key('free_space_sheet');
  static const Key dragHandle = Key('free_space_drag_handle');
  static const Key subtitle = Key('free_space_subtitle');
  static const Key progressBar = Key('free_space_progress_bar');
  static const Key emptyState = Key('free_space_empty_state');
  static const Key confirmButton = Key('free_space_confirm_button');
  static const Key closeButton = Key('free_space_close_button');
  static const Key diskBudgetAction = Key('disk_budget_free_space_button');
  static const String rowPrefix = 'free_space_row_';
  static const String checkboxPrefix = 'free_space_checkbox_';
}

/// Clean, borderless modal sheet listing installed local models largest-first for pruning.
class FreeSpaceSheet extends ConsumerStatefulWidget {
  final String? targetModelName;
  final int targetShortfallBytes;
  final Set<String> initialSelectedIds;
  final VoidCallback? onSpaceFreedAndDownload;

  const FreeSpaceSheet({
    super.key,
    this.targetModelName,
    this.targetShortfallBytes = 0,
    this.initialSelectedIds = const <String>{},
    this.onSpaceFreedAndDownload,
  });

  /// Convenience wrapper opening [FreeSpaceSheet] pre-populated from a [ModelStorageFit].
  static Future<void> showForFit(
    BuildContext context, {
    required String modelName,
    required ModelStorageFit fit,
    VoidCallback? onSpaceFreedAndDownload,
  }) =>
      show(
        context,
        targetModelName: modelName,
        targetShortfallBytes: fit.shortfallBytes,
        initialSelectedIds: fit.suggestedPruneIds,
        onSpaceFreedAndDownload: onSpaceFreedAndDownload,
      );

  static const double _desktopSheetMaxWidth = 560.0;
  static const double _sheetMaxHeightFraction = 0.72;

  /// Opens [FreeSpaceSheet] via [ModalGate].
  static Future<void> show(
    BuildContext context, {
    String? targetModelName,
    int targetShortfallBytes = 0,
    Set<String> initialSelectedIds = const <String>{},
    VoidCallback? onSpaceFreedAndDownload,
  }) {
    return ModalGate.show<void>(
      context: context,
      builder: (BuildContext _) => DismissibleBottomSheetShell(
        maxWidth: _desktopSheetMaxWidth,
        maxHeightFraction: _sheetMaxHeightFraction,
        dragHandleKey: FreeSpaceSheetKeys.dragHandle,
        child: FreeSpaceSheet(
          targetModelName: targetModelName,
          targetShortfallBytes: targetShortfallBytes,
          initialSelectedIds: initialSelectedIds,
          onSpaceFreedAndDownload: onSpaceFreedAndDownload,
        ),
      ),
    );
  }

  @override
  ConsumerState<FreeSpaceSheet> createState() => _FreeSpaceSheetState();
}

class _FreeSpaceSheetState extends ConsumerState<FreeSpaceSheet> {
  static const String _title = 'Free space';
  static const String _activeTag = 'Active';
  static const String _emptyCopy = 'No local models to remove.';
  static const String _removeAndDownloadLabel = 'Remove & Download';
  static const String _closeTooltip = 'Close';
  static const String _deleteFailedPrefix = 'Could not remove ';
  static const String _deleteErrorDedupKey = 'free-space-delete-error';
  static const double _progressHeight = 4.0;
  static const double _sizeColumnWidth = 78.0;

  late final Set<String> _selectedIds;
  bool _isDeleting = false;

  @override
  void initState() {
    super.initState();
    _selectedIds = Set<String>.of(widget.initialSelectedIds);
  }

  bool _isActiveModel(ModelItem model, String? activeModelId) {
    final String normalizedActive = (activeModelId ?? '').trim().toLowerCase();
    if (normalizedActive.isEmpty) return false;
    return model.id.trim().toLowerCase() == normalizedActive ||
        (model.hubRepo ?? '').trim().toLowerCase() == normalizedActive;
  }

  String _buildSubtitle({
    required int selectedBytes,
    required int reclaimableBytes,
    required int candidateCount,
    required bool meetsShortfall,
  }) {
    final int shortfall = widget.targetShortfallBytes;
    final String? targetName = widget.targetModelName?.trim();
    if (shortfall > 0) {
      final String targetSuffix = (targetName != null && targetName.isNotEmpty)
          ? ' for $targetName'
          : '';
      if (meetsShortfall) {
        return '${FormattingUtils.formatBytes(selectedBytes)} selected · Ready$targetSuffix';
      }
      if (selectedBytes > 0) {
        return '${FormattingUtils.formatBytes(selectedBytes)} / '
            '${FormattingUtils.formatBytes(shortfall)} selected$targetSuffix';
      }
      return 'Need ${FormattingUtils.formatBytes(shortfall)} more$targetSuffix';
    }
    if (selectedBytes > 0) {
      return '${FormattingUtils.formatBytes(selectedBytes)} selected to remove';
    }
    final String unit = candidateCount == 1 ? 'model' : 'models';
    return '${FormattingUtils.formatBytes(reclaimableBytes)} in $candidateCount $unit';
  }

  Future<void> _removeSelected(
    List<ModelItem> candidates, {
    required bool shouldDownloadAfter,
  }) async {
    if (_isDeleting || _selectedIds.isEmpty) return;
    final List<ModelItem> toDelete = candidates
        .where((ModelItem m) => _selectedIds.contains(m.id))
        .toList(growable: false);
    if (toDelete.isEmpty) return;

    final ModelDeleteImpact impact = computeModelDeleteImpact(ref, toDelete);
    if (impact.hasAnyElevatedWarning) {
      final bool confirmed = await showModelDeleteConfirmationDialog(
        context,
        impact: impact,
      );
      if (!confirmed || !mounted) return;
    }

    setState(() => _isDeleting = true);
    final ModelManagerNotifier notifier =
        ref.read(modelManagerProvider.notifier);
    final bool isWebGpuBackend =
        ref.read(backendServiceProvider) is WebGpuWorkerBackendService;
    final HfBrowserDownloadNotifier? browserNotifier =
        isWebGpuBackend ? ref.read(hfBrowserDownloadProvider.notifier) : null;

    int freedBytes = 0;
    final List<ModelItem> deletedTargets = <ModelItem>[];
    final List<String> failureMessages = <String>[];
    try {
      if (impact.hasRunningAgentOrStream) {
        await stopActiveGenerationForModelDeletion(ref);
        if (!mounted) return;
      }
      for (final ModelItem model in toDelete) {
        notifier.clearError();
        try {
          await notifier.deleteModel(model.id);
        } on Object catch (err, stackTrace) {
          debugPrint(
            '[FreeSpaceSheet] deleteModel(${model.id}) failed: $err\n$stackTrace',
          );
          failureMessages.add('$_deleteFailedPrefix${model.name}: $err');
          continue;
        }
        if (!mounted) return;
        final String? deleteErr = notifier.lastErrorMessage ??
            ref.read(modelManagerProvider).errorMessage;
        final bool stillPresent = ref.read(modelManagerProvider).models.any(
            (ModelItem m) => m.id == model.id && (m.isReady || m.isInstalled));
        if ((deleteErr != null && deleteErr.trim().isNotEmpty) ||
            stillPresent) {
          failureMessages.add(
            deleteErr != null && deleteErr.trim().isNotEmpty
                ? '$_deleteFailedPrefix${model.name}: $deleteErr'
                : '$_deleteFailedPrefix${model.name}.',
          );
          continue;
        }
        final String? repo = model.hubRepo;
        if (browserNotifier != null) {
          browserNotifier.clearPoisonedRepo(model.id);
          if (repo != null && repo.isNotEmpty && repo != model.id) {
            browserNotifier.clearPoisonedRepo(repo);
          }
        }
        freedBytes += model.sizeBytes;
        _selectedIds.remove(model.id);
        deletedTargets.add(model);
      }
      if (deletedTargets.isNotEmpty) {
        await clearDeletedModelSelections(ref, deletedTargets);
        if (!mounted) return;
      }
      await notifier.refreshStorageStats();
    } finally {
      if (mounted) {
        setState(() => _isDeleting = false);
      }
    }
    if (!mounted) return;
    if (failureMessages.isNotEmpty) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(content: Text(failureMessages.join(' '))),
        dedupKey: _deleteErrorDedupKey,
        severity: NoticeSeverity.error,
      );
      return;
    }
    Navigator.of(context).pop();
    final VoidCallback? downloadCallback = widget.onSpaceFreedAndDownload;
    if (shouldDownloadAfter &&
        downloadCallback != null &&
        freedBytes >= widget.targetShortfallBytes) {
      downloadCallback();
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ModelManagerState state = ref.watch(modelManagerProvider);
    final List<ModelItem> candidates =
        ModelStorageFit.collectPruneCandidates(state.models);
    final Set<String> liveIds = <String>{
      for (final ModelItem m in candidates) m.id,
    };
    _selectedIds.removeWhere((String id) => !liveIds.contains(id));

    int reclaimableBytes = 0;
    int selectedBytes = 0;
    for (final ModelItem m in candidates) {
      reclaimableBytes += m.sizeBytes;
      if (_selectedIds.contains(m.id)) {
        selectedBytes += m.sizeBytes;
      }
    }

    final int shortfall = widget.targetShortfallBytes;
    final bool hasTarget = shortfall > 0;
    final bool meetsShortfall = hasTarget && selectedBytes >= shortfall;
    final double progress =
        hasTarget ? (selectedBytes / shortfall).clamp(0.0, 1.0) : 0.0;
    final bool shouldDownloadAfter =
        meetsShortfall && widget.onSpaceFreedAndDownload != null;
    final String buttonLabel = shouldDownloadAfter
        ? _removeAndDownloadLabel
        : (_selectedIds.isEmpty
            ? 'Remove'
            : 'Remove (${FormattingUtils.formatCompactBytes(selectedBytes)})');

    return Padding(
      key: FreeSpaceSheetKeys.sheet,
      padding: const EdgeInsets.fromLTRB(
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingSmall,
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingMedium,
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Row(
            children: <Widget>[
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    Text(
                      _title,
                      style: theme.textTheme.titleMedium?.copyWith(
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                    const SizedBox(height: 2.0),
                    Text(
                      _buildSubtitle(
                        selectedBytes: selectedBytes,
                        reclaimableBytes: reclaimableBytes,
                        candidateCount: candidates.length,
                        meetsShortfall: meetsShortfall,
                      ),
                      key: FreeSpaceSheetKeys.subtitle,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: meetsShortfall
                            ? theme.colorScheme.primary
                            : theme.colorScheme.onSurfaceVariant,
                        fontWeight:
                            meetsShortfall ? FontWeight.w600 : FontWeight.w400,
                        fontFeatures: const <FontFeature>[
                          FontFeature.tabularFigures(),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
              IconButton(
                key: FreeSpaceSheetKeys.closeButton,
                tooltip: _closeTooltip,
                onPressed:
                    _isDeleting ? null : () => Navigator.of(context).pop(),
                icon: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.closeX,
                  fallbackIcon: Icons.close_rounded,
                  size: 18.0,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ],
          ),
          if (hasTarget) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingSmall),
            ClipRRect(
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
              child: LinearProgressIndicator(
                key: FreeSpaceSheetKeys.progressBar,
                value: progress,
                minHeight: _progressHeight,
                backgroundColor: theme.colorScheme.surfaceContainerHighest,
                valueColor: AlwaysStoppedAnimation<Color>(
                  meetsShortfall
                      ? theme.colorScheme.primary
                      : ThemeConstants.primarySeedColor,
                ),
              ),
            ),
          ],
          const SizedBox(height: LayoutConstants.spacingSmall),
          if (candidates.isEmpty)
            Padding(
              key: FreeSpaceSheetKeys.emptyState,
              padding: const EdgeInsets.symmetric(
                vertical: LayoutConstants.spacingLarge,
              ),
              child: Text(
                _emptyCopy,
                textAlign: TextAlign.center,
                style: theme.textTheme.bodyMedium?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            )
          else
            Flexible(
              child: ListView.separated(
                shrinkWrap: true,
                itemCount: candidates.length,
                separatorBuilder: (_, __) => const SizedBox(height: 4.0),
                itemBuilder: (BuildContext _, int index) {
                  final ModelItem model = candidates[index];
                  final bool selected = _selectedIds.contains(model.id);
                  final bool isActive =
                      _isActiveModel(model, state.activeModelId);
                  return Material(
                    key: Key('${FreeSpaceSheetKeys.rowPrefix}${model.id}'),
                    color: selected
                        ? theme.colorScheme.errorContainer
                            .withValues(alpha: 0.24)
                        : theme.colorScheme.surfaceContainerLow
                            .withValues(alpha: 0.50),
                    borderRadius:
                        BorderRadius.circular(LayoutConstants.radiusSmall),
                    clipBehavior: Clip.antiAlias,
                    child: InkWell(
                      onTap: _isDeleting
                          ? null
                          : () {
                              setState(() {
                                if (selected) {
                                  _selectedIds.remove(model.id);
                                } else {
                                  _selectedIds.add(model.id);
                                }
                              });
                            },
                      child: Padding(
                        padding: const EdgeInsets.symmetric(
                          horizontal: LayoutConstants.spacingSmall,
                          vertical: 6.0,
                        ),
                        child: Row(
                          children: <Widget>[
                            Checkbox(
                              key: Key(
                                '${FreeSpaceSheetKeys.checkboxPrefix}${model.id}',
                              ),
                              value: selected,
                              visualDensity: VisualDensity.compact,
                              materialTapTargetSize:
                                  MaterialTapTargetSize.shrinkWrap,
                              onChanged: _isDeleting
                                  ? null
                                  : (bool? checked) {
                                      setState(() {
                                        if (checked ?? false) {
                                          _selectedIds.add(model.id);
                                        } else {
                                          _selectedIds.remove(model.id);
                                        }
                                      });
                                    },
                            ),
                            const SizedBox(width: 6.0),
                            Expanded(
                              child: Row(
                                children: <Widget>[
                                  Flexible(
                                    child: Text(
                                      model.name,
                                      maxLines: 1,
                                      overflow: TextOverflow.ellipsis,
                                      style:
                                          theme.textTheme.bodyMedium?.copyWith(
                                        fontWeight: FontWeight.w500,
                                      ),
                                    ),
                                  ),
                                  if (isActive) ...<Widget>[
                                    const SizedBox(width: 6.0),
                                    Text(
                                      _activeTag,
                                      style:
                                          theme.textTheme.labelSmall?.copyWith(
                                        color:
                                            theme.colorScheme.onSurfaceVariant,
                                      ),
                                    ),
                                  ],
                                ],
                              ),
                            ),
                            const SizedBox(width: LayoutConstants.spacingSmall),
                            SizedBox(
                              width: _sizeColumnWidth,
                              child: Text(
                                FormattingUtils.formatBytes(model.sizeBytes),
                                textAlign: TextAlign.right,
                                maxLines: 1,
                                style: theme.textTheme.bodySmall?.copyWith(
                                  fontFamily:
                                      ThemeConstants.monospaceFontFamily,
                                  fontFamilyFallback:
                                      ThemeConstants.monospaceFontFallback,
                                  fontFeatures: const <FontFeature>[
                                    FontFeature.tabularFigures(),
                                  ],
                                  fontWeight: FontWeight.w600,
                                  color: theme.colorScheme.onSurfaceVariant,
                                ),
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                  );
                },
              ),
            ),
          const SizedBox(height: LayoutConstants.spacingMedium),
          FilledButton(
            key: FreeSpaceSheetKeys.confirmButton,
            style: shouldDownloadAfter
                ? null
                : FilledButton.styleFrom(
                    backgroundColor: theme.colorScheme.error,
                    foregroundColor: theme.colorScheme.onError,
                  ),
            onPressed: (_isDeleting || _selectedIds.isEmpty)
                ? null
                : () => unawaited(
                      _removeSelected(
                        candidates,
                        shouldDownloadAfter: shouldDownloadAfter,
                      ),
                    ),
            child: _isDeleting
                ? const SizedBox.square(
                    dimension: 16.0,
                    child: CircularProgressIndicator(strokeWidth: 2.0),
                  )
                : Text(
                    buttonLabel,
                    style: const TextStyle(
                      fontFeatures: <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
          ),
        ],
      ),
    );
  }
}
