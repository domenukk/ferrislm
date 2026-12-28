import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../../core/services/worker_protocol_generated/verdict.dart';
import '../../../core/utils/formatting_utils.dart';
import '../../../rust/api/dto.dart';
import '../../../rust/api/mirror/models.dart';
import '../../benchmark/presentation/model_benchmark_sheet.dart';
import '../../models/providers/model_provider.dart';
import '../models/model_item.dart';
import '../providers/model_card_summary_provider.dart';
import 'cloud_tier_controls.dart';
import 'download_progress_card.dart';
import 'hf_browser_download_card.dart' show HfBrowserDownloadCard;
import 'model_info_sheet.dart';
import 'repack_progress_card.dart';
import 'widgets/free_space_sheet.dart';
import 'widgets/model_delete_confirmation.dart';
import 'widgets/model_family_logo_svg.dart';
import 'widgets/onboarding_svg_icons.dart';

/// Compact card for one model: name, a one-line description from its Hugging Face model card,
/// a status line (`Downloaded · 4.36 GB · Medium tier`), one primary action and an overflow
/// menu. Everything else (architecture, quantization, capabilities, files) lives in the
/// [ModelInfoSheet] overview opened by tapping the card.
class ModelCard extends ConsumerWidget {
  final ModelItem model;
  final ModelManagerNotifier notifier;
  final BrowserModelVerdict verdict;
  final bool allowBestEffortStorage;
  final bool isActiveModel;
  final VoidCallback? onShowInfo;

  const ModelCard({
    super.key,
    required this.model,
    required this.notifier,
    required this.verdict,
    this.allowBestEffortStorage = true,
    this.isActiveModel = false,
    this.onShowInfo,
  });

  bool get _isCloud => model.isCloudApiModel || model.id.startsWith('cloud:');

  /// True when the local/built-in model has runnable weights installed on device.
  bool get _isRunnableInstalled =>
      model.isReady || model.isInstalled || model.status == ModelStatus.ready;

  bool get _canDownload =>
      verdict.isRunnable ||
      (allowBestEffortStorage &&
          verdict.status == BrowserModelVerdictStatus.persistenceRefused);

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final (
      ModelTierSlotOption? assignedTier,
      ModelTierSlotOption effectiveTier
    ) = ref.watch(
      unifiedTierCatalogueProvider.select((UnifiedTierCatalogueState s) {
        final ModelTierSlotOption? assigned = s.activeTierRoster.entries
            .where((MapEntry<ModelTierSlotOption, String?> e) =>
                e.value == model.id)
            .map((MapEntry<ModelTierSlotOption, String?> e) => e.key)
            .firstOrNull;
        return (
          assigned,
          assigned ?? s.tierTagFor(model.id, isCloud: _isCloud)
        );
      }),
    );
    final (ModelFitnessDto? fitness, _, _, _, _) = ref.watch(
      modelManagerProvider.select(
        (ModelManagerState s) => (
          s.modelFitnessById[model.id],
          s.effectiveFreeDiskBytes,
          s.totalBudgetBytes,
          s.activeModelId,
          s.models
              .where((ModelItem item) => item.isReady)
              .map((ModelItem item) => item.id)
              .join(','),
        ),
      ),
    );
    final ModelManagerState modelState = ref.read(modelManagerProvider);
    final ModelStorageFit storageFit =
        (!_isRunnableInstalled && model.isDownloadable)
            ? modelState.storageFitForBytes(model.sizeBytes)
            : modelState.storageFitForBytes(0);
    final String? repo = model.hubRepo?.trim();
    final String? rawHubSummary = (repo == null || repo.isEmpty)
        ? null
        : ref.watch(modelCardSummaryProvider(repo)).valueOrNull;
    final String? description =
        _sanitizeHubSummary(rawHubSummary) ?? _fallbackDescription();

    void openFreeSpace() {
      unawaited(
        FreeSpaceSheet.showForFit(
          context,
          modelName: model.name,
          fit: storageFit,
          onSpaceFreedAndDownload: () => notifier.downloadModel(model.id),
        ),
      );
    }

    void showDetails() {
      final VoidCallback? custom = onShowInfo;
      if (custom != null) return custom();
      unawaited(
        ModelInfoSheet.showForCatalogueModel(
          context,
          model: model,
          verdict: verdict,
          fitness: fitness,
          description: description,
          storageFit: storageFit,
          onFreeSpace: storageFit.canFreeEnoughSpace ? openFreeSpace : null,
          onDownloadOrActivate: _isRunnableInstalled
              ? (isActiveModel ? null : () => unawaited(_use(context, ref)))
              : (_canDownload && !storageFit.isInsufficient
                  ? () => notifier.downloadModel(model.id)
                  : null),
        ),
      );
    }

    return Card(
      key: Key(
          '${ComposerAndCardActionConstants.modelCardKeyPrefix}${model.id}'),
      margin: const EdgeInsets.only(bottom: LayoutConstants.spacingSmall),
      elevation: 0,
      clipBehavior: Clip.antiAlias,
      color: isActiveModel
          ? theme.colorScheme.primaryContainer.withValues(alpha: 0.16)
          : theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.55),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: InkWell(
        key: Key('${_Keys.cardTapPrefix}${model.id}'),
        onTap: showDetails,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(
            LayoutConstants.spacingMedium,
            LayoutConstants.spacingMedium,
            LayoutConstants.spacingTiny,
            LayoutConstants.spacingMedium,
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Row(
                children: <Widget>[
                  _ModelGlyph(
                    model: model,
                    tier: effectiveTier,
                    highlighted: isActiveModel,
                  ),
                  const SizedBox(width: LayoutConstants.spacingMedium),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: <Widget>[
                        Text(
                          model.name,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: theme.textTheme.titleSmall
                              ?.copyWith(fontWeight: FontWeight.w700),
                        ),
                        const SizedBox(height: 2.0),
                        Text(
                          _statusLine(assignedTier, fitness: fitness),
                          key: Key('${_Keys.statusPrefix}${model.id}'),
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: theme.textTheme.bodySmall?.copyWith(
                            color: theme.colorScheme.onSurfaceVariant,
                            fontFeatures: const <FontFeature>[
                              FontFeature.tabularFigures(),
                            ],
                          ),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  _primaryAction(
                    context,
                    theme,
                    ref,
                    storageFit: storageFit,
                    onFreeSpace: openFreeSpace,
                  ),
                  _OverflowMenu(
                    model: model,
                    isCloud: _isCloud,
                    assignedTier: assignedTier,
                    onDetails: showDetails,
                    onDelete: () => _confirmDelete(context, ref),
                  ),
                ],
              ),
              if (description != null) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingSmall),
                Padding(
                  padding: const EdgeInsets.only(
                    right: LayoutConstants.spacingSmall,
                  ),
                  child: Text(
                    description,
                    key: Key('${_Keys.descriptionPrefix}${model.id}'),
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall,
                  ),
                ),
              ],
              if (!model.isReady &&
                  verdict.showsDiagnostic &&
                  verdict.status != BrowserModelVerdictStatus.probePending &&
                  !(allowBestEffortStorage &&
                      verdict.status ==
                          BrowserModelVerdictStatus
                              .persistenceRefused)) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingSmall),
                _VerdictBanner(
                    model: model, verdict: verdict, runnable: _canDownload),
              ],
              ..._transferProgress(theme),
            ],
          ),
        ),
      ),
    );
  }

  static String? _sanitizeHubSummary(String? summary) {
    if (summary == null) return null;
    final String trimmed = summary.trim();
    if (trimmed.isEmpty) return null;
    final String lower = trimmed.toLowerCase();
    if (lower.contains('mlx version of ') ||
        lower.contains('for apple silicon') ||
        lower.contains('converted to mlx format')) {
      return null;
    }
    return trimmed;
  }

  /// Catalogue description for OS / cloud models without a Hugging Face card. Local weights
  /// descriptions are technical metadata (`llama · 30 layers · bf16`) shown in Details instead.
  String? _fallbackDescription() {
    if (model.isLocalWeightsModel) return null;
    final String text = model.description.trim();
    final bool isIdentifier = text.isEmpty ||
        text == model.name ||
        text == model.id ||
        text == model.hubRepo ||
        !text.contains(' ');
    return isIdentifier ? null : text;
  }

  String _statusLine(
    ModelTierSlotOption? assignedTier, {
    ModelFitnessDto? fitness,
  }) {
    final String size =
        model.sizeBytes > 0 ? FormattingUtils.formatBytes(model.sizeBytes) : '';
    final String state;
    if (_isCloud) {
      state = model.providerLabel.isNotEmpty
          ? '${_Strings.cloud} · ${model.providerLabel}'
          : _Strings.cloud;
    } else if (model.isOsSystemModel) {
      state = _Strings.builtIn;
    } else if (_isRunnableInstalled) {
      state = size.isEmpty ? _Strings.ready : size;
    } else if (model.isDownloading || model.isRepacking) {
      state = _Strings.downloading;
    } else if (model.progress is DownloadProgress_Failed) {
      state = _Strings.downloadFailed;
    } else if (model.installState == ModelInstallState.failed) {
      state = size.isEmpty
          ? _Strings.incompleteFiles
          : '$size · ${_Strings.incompleteFiles}';
    } else {
      final String? fitNote = switch (fitness?.verdict) {
        ModelFitVerdict.tight => 'Streams from disk',
        ModelFitVerdict.oom =>
          fitness != null && fitness.badgeLabel.trim().isNotEmpty
              ? fitness.badgeLabel
              : 'Exceeds RAM',
        ModelFitVerdict.fit || null => null,
      };
      state = switch ((size.isNotEmpty, fitNote)) {
        (true, final String note) => '$size · $note',
        (true, null) => size,
        (false, final String note) => note,
        (false, null) => _Strings.available,
      };
    }
    return assignedTier == null
        ? state
        : '$state · ${assignedTier.shortTag}${ComposerAndCardActionConstants.tierSuffix}';
  }

  Widget _primaryAction(
    BuildContext context,
    ThemeData theme,
    WidgetRef ref, {
    required ModelStorageFit storageFit,
    required VoidCallback onFreeSpace,
  }) {
    if (isActiveModel) {
      return _ActiveBadge(theme: theme);
    }
    if (model.isDownloading || model.isRepacking) {
      return _ProgressIndicator(model: model);
    }
    if (_isRunnableInstalled) {
      if (_isCloud) return const SizedBox.shrink();
      return IconButton.filledTonal(
        key: Key('${_Keys.useActionPrefix}${model.id}'),
        tooltip: _Strings.use,
        visualDensity: VisualDensity.compact,
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.playTriangle,
          fallbackIcon: Icons.play_arrow_rounded,
          size: LayoutConstants.iconSizeSmall,
          color: theme.colorScheme.onSecondaryContainer,
        ),
        onPressed: () => unawaited(_use(context, ref)),
      );
    }
    if (!model.isDownloadable) return const SizedBox.shrink();
    if (storageFit.isInsufficient) {
      return Tooltip(
        message: storageFit.tooltip,
        child: FilledButton.tonal(
          key: Key(
            '${ComposerAndCardActionConstants.modelDownloadActionKeyPrefix}${model.id}',
          ),
          style: FilledButton.styleFrom(
            tapTargetSize: MaterialTapTargetSize.shrinkWrap,
            minimumSize: const Size(0.0, 28.0),
            padding: const EdgeInsets.symmetric(horizontal: 10.0),
          ),
          onPressed: _canDownload && storageFit.canFreeEnoughSpace
              ? onFreeSpace
              : null,
          child: Text(
            storageFit.compactActionLabel,
            style: const TextStyle(
              fontSize: 11.5,
              fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ),
      );
    }
    return IconButton.filledTonal(
      key: Key(
          '${ComposerAndCardActionConstants.modelDownloadActionKeyPrefix}${model.id}'),
      tooltip: StringConstants.downloadButton,
      visualDensity: VisualDensity.compact,
      icon: OnboardingSvgIcon(
        glyph: OnboardingSvgGlyph.download,
        fallbackIcon: Icons.download_rounded,
        size: LayoutConstants.iconSizeSmall,
        color: theme.colorScheme.onSurfaceVariant,
      ),
      onPressed: _canDownload ? () => notifier.downloadModel(model.id) : null,
    );
  }

  Future<void> _use(BuildContext context, WidgetRef ref) async {
    final bool proceed = await confirmSwitchModelIfStreaming(
      context,
      ref,
      targetLabel: model.name,
    );
    if (!proceed || !context.mounted) return;
    try {
      await ref.read(modelSelectionProvider.notifier).select(model.id);
    } on Object catch (err, stackTrace) {
      debugPrint('[ModelCard] select(${model.id}) failed: $err\n$stackTrace');
    }
  }

  Future<void> _confirmDelete(BuildContext context, WidgetRef ref) async {
    await confirmAndDeleteModels(
      context,
      ref,
      <ModelItem>[model],
      modelManagerNotifier: notifier,
    );
  }

  List<Widget> _transferProgress(ThemeData theme) {
    final DownloadProgress? progress = model.progress;
    if (model.isRepacking && progress is DownloadProgress_Repacking) {
      return <Widget>[
        const SizedBox(height: LayoutConstants.spacingSmall),
        RepackProgressCard(progress: progress),
      ];
    }
    if (progress is DownloadProgress_Downloading && !model.isReady) {
      return <Widget>[
        const SizedBox(height: LayoutConstants.spacingSmall),
        DownloadProgressCard(
          progress: progress,
          onPause: model.isDownloading
              ? () => notifier.pauseDownload(model.id)
              : null,
          onResume: model.isDownloading
              ? null
              : () => notifier.downloadModel(model.id),
          onCancel: () => notifier.cancelDownload(model.id),
        ),
      ];
    }
    if (model.isDownloading && progress is DownloadProgress_Verifying) {
      return <Widget>[
        const SizedBox(height: LayoutConstants.spacingSmall),
        DownloadProgressCard(
          title: '${_Strings.verifying}${model.name}',
          progress: DownloadProgress_Downloading(
            doneBytes: progress.bytesDone,
            totalBytes: progress.bytesTotal,
            bytesPerS: 0.0,
          ),
          onCancel: () => notifier.cancelDownload(model.id),
        ),
      ];
    }
    if (!model.isReady && progress is DownloadProgress_Failed) {
      return <Widget>[
        const SizedBox(height: LayoutConstants.spacingSmall),
        Text(
          '${ComposerAndCardActionConstants.downloadFailedPrefix}${HfBrowserDownloadCard.sanitizeBrowserStorageLabel(progress.error)}',
          key: Key(
              '${ComposerAndCardActionConstants.modelCardErrorKeyPrefix}${model.id}'),
          maxLines: 3,
          overflow: TextOverflow.ellipsis,
          style: theme.textTheme.bodySmall
              ?.copyWith(color: theme.colorScheme.error),
        ),
      ];
    }
    return const <Widget>[];
  }
}

abstract final class _Strings {
  static const String cloud = 'Cloud';
  static const String builtIn = 'Built into this device';
  static const String ready = 'Ready';
  static const String available = 'Available';
  static const String downloading = 'Downloading…';
  static const String downloadFailed = 'Download failed';
  static const String incompleteFiles = 'Incomplete files';
  static const String verifying = 'Verifying ';
  static const String active = 'Active';
  static const String use = 'Use';
  static const String details = 'Details';
  static const String assignTier = 'Assign tier…';
  static const String contextWindow = 'Context window…';
  static const String benchmark = 'Benchmark';
  static const String delete = 'Delete';
  static const String remove = 'Remove';
  static const String noTier = 'No tier';
  static const String assignTierFailedPrefix = 'Failed to assign model tier: ';
}

abstract final class _Keys {
  static const String cardTapPrefix = 'model_card_tap_';
  static const String statusPrefix = 'model_card_status_';
  static const String descriptionPrefix = 'model_card_description_';
  static const String useActionPrefix = 'model_use_action_';
  static const String menuPrefix = 'model_card_menu_';
  static const String assignTierDedupPrefix = 'model-card-assign-tier:';
}

class _ModelGlyph extends StatelessWidget {
  final ModelItem model;
  final ModelTierSlotOption tier;
  final bool highlighted;

  const _ModelGlyph({
    required this.model,
    required this.tier,
    required this.highlighted,
  });

  @override
  Widget build(BuildContext context) {
    final IconData fallbackIcon = model.isCloudApiModel
        ? Icons.cloud_outlined
        : model.isOsSystemModel
            ? Icons.developer_board_rounded
            : model.isMultimodal
                ? Icons.perm_media_outlined
                : Icons.memory_rounded;
    return ModelFamilyLogoSvg(
      repoId: model.hubRepo ?? model.id,
      modelName: model.name,
      author: model.providerLabel,
      architecture: model.architecture,
      isCloud: model.isCloudApiModel || model.id.startsWith('cloud:'),
      isOsSystem: model.isOsSystemModel,
      size: 40.0,
      highlighted: highlighted,
      fallbackIcon: fallbackIcon,
    );
  }
}

class _ActiveBadge extends StatelessWidget {
  final ThemeData theme;

  const _ActiveBadge({required this.theme});

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: 3.0,
      ),
      decoration: BoxDecoration(
        color: ThemeConstants.primarySeedColor.withValues(alpha: 0.14),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Text(
        _Strings.active,
        style: theme.textTheme.labelSmall?.copyWith(
          color: ThemeConstants.primarySeedColor,
          fontWeight: FontWeight.w700,
        ),
      ),
    );
  }
}

class _ProgressIndicator extends StatelessWidget {
  final ModelItem model;

  const _ProgressIndicator({required this.model});

  @override
  Widget build(BuildContext context) {
    final DownloadProgress? progress = model.progress;
    final double? fraction = progress is DownloadProgress_Downloading &&
            progress.totalBytes > BigInt.zero
        ? progress.doneBytes.toDouble() / progress.totalBytes.toDouble()
        : null;
    return SizedBox.square(
      dimension: LayoutConstants.spacingLarge,
      child: CircularProgressIndicator(
        value: fraction,
        strokeWidth: LayoutConstants.progressIndicatorSmallStrokeWidth,
      ),
    );
  }
}

enum _CardAction { details, assignTier, contextWindow, benchmark, delete }

class _OverflowMenu extends ConsumerWidget {
  final ModelItem model;
  final bool isCloud;
  final ModelTierSlotOption? assignedTier;
  final VoidCallback onDetails;
  final VoidCallback onDelete;

  const _OverflowMenu({
    required this.model,
    required this.isCloud,
    required this.assignedTier,
    required this.onDetails,
    required this.onDelete,
  });

  static const double _overflowIconSize = 18.0;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final bool isInstalled =
        model.isReady || model.isInstalled || model.status == ModelStatus.ready;
    final bool configurable = isInstalled || isCloud;
    final bool deletable = (model.isLocalWeightsModel &&
            (isInstalled || model.installState == ModelInstallState.failed)) ||
        isCloud;
    return PopupMenuButton<_CardAction>(
      key: Key('${_Keys.menuPrefix}${model.id}'),
      tooltip: 'Model options',
      icon: OnboardingSvgIcon(
        glyph: OnboardingSvgGlyph.moreVertical,
        fallbackIcon: Icons.more_vert_rounded,
        size: _overflowIconSize,
        color: theme.colorScheme.onSurfaceVariant,
      ),
      onSelected: (_CardAction action) => switch (action) {
        _CardAction.details => onDetails(),
        _CardAction.assignTier => _pickTier(context, ref),
        _CardAction.contextWindow => _pickContext(context, ref),
        _CardAction.benchmark =>
          showModelBenchmarkSheet(context, modelId: model.id),
        _CardAction.delete => onDelete(),
      },
      itemBuilder: (BuildContext context) => <PopupMenuEntry<_CardAction>>[
        _item(
            _CardAction.details, Icons.info_outline_rounded, _Strings.details),
        if (configurable) ...<PopupMenuEntry<_CardAction>>[
          _item(_CardAction.assignTier, Icons.layers_outlined,
              _Strings.assignTier),
          _item(
            _CardAction.contextWindow,
            Icons.straighten_rounded,
            _Strings.contextWindow,
          ),
        ],
        if (model.isLocalWeightsModel && isInstalled)
          _item(
            _CardAction.benchmark,
            Icons.speed_rounded,
            _Strings.benchmark,
            key: Key(
                '${ComposerAndCardActionConstants.modelBenchmarkActionKeyPrefix}${model.id}'),
          ),
        if (deletable) ...<PopupMenuEntry<_CardAction>>[
          const PopupMenuDivider(),
          _item(
            _CardAction.delete,
            isCloud ? Icons.link_off_rounded : Icons.delete_outline_rounded,
            isCloud ? _Strings.remove : _Strings.delete,
            color: theme.colorScheme.error,
            key: Key(
                '${ComposerAndCardActionConstants.modelDeleteActionKeyPrefix}${model.id}'),
          ),
        ],
      ],
    );
  }

  static PopupMenuItem<_CardAction> _item(
    _CardAction value,
    IconData icon,
    String label, {
    Color? color,
    Key? key,
  }) {
    return PopupMenuItem<_CardAction>(
      key: key,
      value: value,
      child: Row(
        children: <Widget>[
          Icon(icon, size: LayoutConstants.iconSizeSmall, color: color),
          const SizedBox(width: LayoutConstants.spacingMedium),
          Flexible(
            child: Text(
              label,
              overflow: TextOverflow.ellipsis,
              style: color == null ? null : TextStyle(color: color),
            ),
          ),
        ],
      ),
    );
  }

  Future<void> _pickTier(BuildContext context, WidgetRef ref) async {
    final List<ModelTierSlotOption> slots = ModelTierSlotOption.values
        .where((ModelTierSlotOption s) => s.isCloud == isCloud)
        .toList(growable: false);
    final _TierChoice? choice = await showDialog<_TierChoice>(
      context: context,
      builder: (BuildContext ctx) => SimpleDialog(
        title: Text(model.name),
        children: <Widget>[
          for (final ModelTierSlotOption slot in slots)
            _choiceOption(
              ctx,
              _TierChoice(slot),
              slot.label,
              slot == assignedTier,
              subtitle: slot.bestFor,
              glyph: slot.svgGlyph,
            ),
          _choiceOption(ctx, const _TierChoice(null), _Strings.noTier,
              assignedTier == null),
        ],
      ),
    );
    if (choice == null || !context.mounted) return;
    final UnifiedTierCatalogueNotifier tiers =
        ref.read(unifiedTierCatalogueProvider.notifier);
    final ModelTierSlotOption? slot = choice.slot;
    try {
      if (slot != null) {
        await tiers.setActiveTierModel(slot, model.id);
      } else if (assignedTier != null) {
        await tiers.setActiveTierModel(assignedTier!, null);
      }
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[ModelCard] setActiveTierModel(${model.id}) failed: $err\n$stackTrace',
      );
      if (context.mounted) {
        NotificationCoordinator.notifyFromSnackBar(
          context,
          SnackBar(content: Text('${_Strings.assignTierFailedPrefix}$err')),
          dedupKey: '${_Keys.assignTierDedupPrefix}${model.id}',
          severity: NoticeSeverity.error,
        );
      }
    }
  }

  Future<void> _pickContext(BuildContext context, WidgetRef ref) async {
    final int current =
        ref.read(unifiedTierCatalogueProvider).contextLengthFor(model.id);
    final int? tokens = await showDialog<int>(
      context: context,
      builder: (BuildContext ctx) => SimpleDialog(
        title: Text(model.name),
        children: <Widget>[
          for (final int option in kModelContextWindowOptions)
            _choiceOption(ctx, option, formatContextWindowBadge(option),
                option == current),
        ],
      ),
    );
    if (tokens != null && context.mounted) {
      ref
          .read(unifiedTierCatalogueProvider.notifier)
          .setModelContextLength(model.id, tokens);
    }
  }

  static Widget _choiceOption<T>(
    BuildContext context,
    T value,
    String label,
    bool selected, {
    String? subtitle,
    OnboardingSvgGlyph? glyph,
  }) {
    final ThemeData theme = Theme.of(context);
    return SimpleDialogOption(
      onPressed: () => Navigator.of(context).pop(value),
      child: Row(
        children: <Widget>[
          if (glyph != null) ...<Widget>[
            OnboardingSvgIcon(
              glyph: glyph,
              size: LayoutConstants.iconSizeSmallMedium,
              color: selected
                  ? theme.colorScheme.primary
                  : theme.colorScheme.onSurfaceVariant,
              isHighlighted: selected,
            ),
            const SizedBox(width: LayoutConstants.spacingMedium),
          ],
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Text(
                  label,
                  style: TextStyle(
                    fontWeight: selected ? FontWeight.w700 : FontWeight.normal,
                  ),
                ),
                if (subtitle != null)
                  Text(
                    subtitle,
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
              ],
            ),
          ),
          if (selected)
            const OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.readyCheck,
              fallbackIcon: Icons.check_rounded,
              size: LayoutConstants.iconSizeSmall,
              color: ThemeConstants.primarySeedColor,
            ),
        ],
      ),
    );
  }
}

/// Dialog result distinguishing "no tier" from a dismissed dialog.
class _TierChoice {
  final ModelTierSlotOption? slot;

  const _TierChoice(this.slot);
}

class _VerdictBanner extends StatelessWidget {
  final ModelItem model;
  final BrowserModelVerdict verdict;
  final bool runnable;

  const _VerdictBanner({
    required this.model,
    required this.verdict,
    required this.runnable,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final Color fg = runnable
        ? theme.colorScheme.onSecondaryContainer
        : theme.colorScheme.onErrorContainer;
    return Container(
      key: Key(
          '${ComposerAndCardActionConstants.browserVerdictBannerKeyPrefix}${model.id}'),
      width: double.infinity,
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: runnable
            ? theme.colorScheme.secondaryContainer
            : theme.colorScheme.errorContainer,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Icon(
            runnable ? Icons.info_outline_rounded : Icons.warning_amber_rounded,
            color: fg,
            size: LayoutConstants.iconSizeSmall,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text(
                  HfBrowserDownloadCard.sanitizeBrowserStorageLabel(
                    verdict.status.displayTitle,
                  ),
                  style: theme.textTheme.labelMedium?.copyWith(
                    color: fg,
                    fontWeight: FontWeight.w700,
                  ),
                ),
                Text(
                  HfBrowserDownloadCard.sanitizeBrowserStorageLabel(
                    verdict.reason,
                  ),
                  style: theme.textTheme.bodySmall?.copyWith(color: fg),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
