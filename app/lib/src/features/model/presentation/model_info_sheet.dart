import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/markdown/flm_markdown_view.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/services/worker_protocol_generated/verdict.dart';
import '../../../core/utils/formatting_utils.dart';
import '../../../core/widgets/model_fit_face_badge.dart';
import '../../../rust/api/dto.dart';
import '../models/model_fitness_dto.dart' as catalogue_fitness;
import '../models/model_item.dart';
import '../models/model_storage_fit.dart';
import '../providers/hf_browser_download_notifier.dart'
    show HfHubModelEntry, HfRepoDownloadEntry;
import '../providers/model_card_summary_provider.dart';
import 'hub_explorer_panel.dart';
import 'widgets/model_family_logo_svg.dart';
import 'widgets/onboarding_svg_icons.dart';

export '../domain/model_detailed_info_data.dart';

/// Interactive modal sheet/dialog displaying Rust-computed model metadata, capability symbols,
/// shard breakdown, estimated RAM & device fit, and HF Hub statistics (`L165.F.1`).
class ModelInfoSheet extends ConsumerWidget {
  static const Key sheetKey = Key('model_info_sheet');
  static const Key closeButtonKey = Key('model_info_sheet_close_button');
  static const Key actionButtonKey = Key('model_info_sheet_action_button');

  final ModelDetailedInfoData info;
  final String? description;
  final bool isReady;
  final bool isDownloading;
  final bool isPickerMode;
  final bool isSelectedInPicker;
  final VoidCallback? onPrimaryAction;
  final String? primaryActionLabel;
  final ModelStorageFit? storageFit;
  final VoidCallback? onFreeSpace;

  const ModelInfoSheet({
    super.key = sheetKey,
    required this.info,
    this.description,
    this.isReady = false,
    this.isDownloading = false,
    this.isPickerMode = false,
    this.isSelectedInPicker = false,
    this.onPrimaryAction,
    this.primaryActionLabel,
    this.storageFit,
    this.onFreeSpace,
  });

  static Widget _wrapDraggableSheet(
    double initialChildSize,
    Widget Function(BuildContext sheetContext) buildChild,
    BuildContext sheetContext,
  ) {
    return Align(
      alignment: Alignment.bottomCenter,
      child: DraggableScrollableSheet(
        expand: false,
        initialChildSize: initialChildSize,
        minChildSize: 0.45,
        maxChildSize: 0.94,
        builder: (_, ScrollController scrollController) => Material(
          borderRadius: const BorderRadius.vertical(
            top: Radius.circular(LayoutConstants.radiusLarge),
          ),
          clipBehavior: Clip.antiAlias,
          child: SingleChildScrollView(
            controller: scrollController,
            padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Container(
                  width: 36.0,
                  height: 4.0,
                  margin: const EdgeInsets.only(
                    bottom: LayoutConstants.spacingSmall + 2.0,
                  ),
                  decoration: BoxDecoration(
                    color: Theme.of(sheetContext)
                        .colorScheme
                        .onSurfaceVariant
                        .withValues(alpha: 0.28),
                    borderRadius: BorderRadius.circular(
                      LayoutConstants.radiusPill,
                    ),
                  ),
                ),
                buildChild(sheetContext),
              ],
            ),
          ),
        ),
      ),
    );
  }

  /// Opens [ModelInfoSheet] for a Hugging Face Hub [HubModelSummaryDto] (`L165.F.1`).
  static Future<void> showForHubModel(
    BuildContext context, {
    required HubModelSummaryDto item,
    ModelItem? localItem,
    HfRepoDownloadEntry? browserDownloadEntry,
    String? description,
    bool isPickerMode = false,
    bool isSelectedInPicker = false,
    VoidCallback? onActionPressed,
    ModelStorageFit? storageFit,
    VoidCallback? onFreeSpace,
  }) {
    final ModelDetailedInfoData info =
        ModelDetailedInfoData.fromHubModel(item, localItem: localItem);
    final bool isReady = (localItem != null && localItem.isReady) ||
        (browserDownloadEntry?.isVerified ?? false);
    final bool isDownloading = (localItem != null &&
            (localItem.isDownloading || localItem.isRepacking)) ||
        (browserDownloadEntry?.isDownloading ?? false);
    final String? effectiveDescription =
        (description != null && description.trim().isNotEmpty)
            ? description
            : (localItem != null &&
                    localItem.description.trim().isNotEmpty &&
                    !localItem.description
                        .trim()
                        .toLowerCase()
                        .startsWith(info.repoId.toLowerCase()))
                ? localItem.description
                : null;
    Widget sheetBuilder(BuildContext sheetContext) => _wrapDraggableSheet(
          0.78,
          (BuildContext ctx) => ModelInfoSheet(
            info: info,
            description: effectiveDescription,
            isReady: isReady,
            isDownloading: isDownloading,
            isPickerMode: isPickerMode,
            isSelectedInPicker: isSelectedInPicker,
            storageFit: storageFit,
            onFreeSpace: onFreeSpace != null
                ? () {
                    Navigator.of(ctx).pop();
                    onFreeSpace();
                  }
                : null,
            onPrimaryAction: onActionPressed != null
                ? () {
                    Navigator.of(ctx).pop();
                    onActionPressed();
                  }
                : null,
          ),
          sheetContext,
        );
    if (isPickerMode || ModalGate.activeModalCount > 0) {
      return showDialog<void>(context: context, builder: sheetBuilder);
    }
    return ModalGate.show<void>(context: context, builder: sheetBuilder);
  }

  /// Opens [ModelInfoSheet] for a catalogue [ModelItem] (`L165.F.1`).
  static Future<void> showForCatalogueModel(
    BuildContext context, {
    required ModelItem model,
    BrowserModelVerdict? verdict,
    catalogue_fitness.ModelFitnessDto? fitness,
    String? description,
    VoidCallback? onDownloadOrActivate,
    ModelStorageFit? storageFit,
    VoidCallback? onFreeSpace,
  }) {
    final ModelDetailedInfoData info = ModelDetailedInfoData.fromCatalogueModel(
      model,
      verdict: verdict,
      fitness: fitness,
    );
    final String? effectiveDescription =
        (description != null && description.trim().isNotEmpty)
            ? description
            : (model.description.trim().isNotEmpty ? model.description : null);
    return ModalGate.show<void>(
      context: context,
      builder: (BuildContext sheetContext) => _wrapDraggableSheet(
        0.76,
        (BuildContext ctx) => ModelInfoSheet(
          info: info,
          description: effectiveDescription,
          isReady: model.isReady,
          isDownloading: model.isDownloading || model.isRepacking,
          primaryActionLabel: model.isReady ? 'Use model' : 'Download',
          storageFit: storageFit,
          onFreeSpace: onFreeSpace != null
              ? () {
                  Navigator.of(ctx).pop();
                  onFreeSpace();
                }
              : null,
          onPrimaryAction: onDownloadOrActivate != null
              ? () {
                  Navigator.of(ctx).pop();
                  onDownloadOrActivate();
                }
              : null,
        ),
        sheetContext,
      ),
    );
  }

  /// Opens [ModelInfoSheet] for a browser Hugging Face [HfHubModelEntry].
  static Future<void> showForBrowserHubEntry(
    BuildContext context, {
    required HfHubModelEntry entry,
    bool isReady = false,
    bool isDownloading = false,
    VoidCallback? onDownloadOrActivate,
    ModelStorageFit? storageFit,
    VoidCallback? onFreeSpace,
  }) {
    final ModelDetailedInfoData info =
        ModelDetailedInfoData.fromBrowserHubEntry(entry);
    final String? effectiveDescription =
        (entry.summary != null && entry.summary!.trim().isNotEmpty)
            ? entry.summary!.trim()
            : null;
    return ModalGate.show<void>(
      context: context,
      builder: (BuildContext sheetContext) => _wrapDraggableSheet(
        0.76,
        (BuildContext ctx) => ModelInfoSheet(
          info: info,
          description: effectiveDescription,
          isReady: isReady,
          isDownloading: isDownloading,
          primaryActionLabel: isReady ? 'Use model' : 'Download',
          storageFit: storageFit,
          onFreeSpace: onFreeSpace != null
              ? () {
                  Navigator.of(ctx).pop();
                  onFreeSpace();
                }
              : null,
          onPrimaryAction: onDownloadOrActivate != null
              ? () {
                  Navigator.of(ctx).pop();
                  onDownloadOrActivate();
                }
              : null,
        ),
        sheetContext,
      ),
    );
  }

  Widget _buildMetaTile(
    ThemeData theme, {
    required Key valueKey,
    required String label,
    required String value,
    required IconData icon,
    required OnboardingSvgGlyph glyph,
  }) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingSmall,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: glyph,
            fallbackIcon: icon,
            size: 16.0,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: 8.0),
          Flexible(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Text(
                  label,
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
                Text(
                  value,
                  key: valueKey,
                  style: theme.textTheme.bodySmall?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildHeaderRow(BuildContext context, ThemeData theme) {
    final String trimmedModelName = info.modelName.trim();
    final String trimmedRepoId = info.repoId.trim();
    final bool showRepoId = trimmedRepoId.isNotEmpty &&
        trimmedRepoId.toLowerCase() != trimmedModelName.toLowerCase();
    final String trimmedAuthor = info.author.trim();
    final String trimmedCompat = info.compatibilityBadge.trim();
    final List<String> metaSegments = <String>[
      if (trimmedAuthor.isNotEmpty) 'Publisher: $trimmedAuthor',
      if (trimmedCompat.isNotEmpty &&
          trimmedCompat.toLowerCase() != trimmedAuthor.toLowerCase())
        trimmedCompat,
    ];
    final String metaLine = metaSegments.join(' · ');

    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        ModelFamilyLogoSvg(
          repoId: info.repoId,
          modelName: info.modelName,
          author: info.author,
          architecture: info.architectureFamily,
          size: 44.0,
        ),
        const SizedBox(width: LayoutConstants.spacingMedium),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Row(
                children: <Widget>[
                  Flexible(
                    child: Text(
                      info.modelName,
                      style: theme.textTheme.titleMedium?.copyWith(
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                  if (info.isPinnedOfficial) ...<Widget>[
                    const SizedBox(width: 6.0),
                    OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.recommendedStar,
                      fallbackIcon: Icons.verified_rounded,
                      size: 15.0,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ],
                ],
              ),
              if (showRepoId) ...<Widget>[
                const SizedBox(height: 2.0),
                Text(
                  info.repoId,
                  key: const Key('model_info_sheet_repo_id'),
                  style: theme.textTheme.bodySmall?.copyWith(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ],
              if (metaLine.isNotEmpty) ...<Widget>[
                const SizedBox(height: 2.0),
                Text(
                  metaLine,
                  key: const Key('model_info_sheet_author'),
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ],
            ],
          ),
        ),
        IconButton(
          key: closeButtonKey,
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.cancel,
            fallbackIcon: Icons.close_rounded,
            size: 18.0,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          tooltip: 'Close Model Info',
          onPressed: () => Navigator.of(context).pop(),
        ),
      ],
    );
  }

  Widget _buildCapabilitiesSection(ThemeData theme) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          'Capabilities & Modalities',
          style: theme.textTheme.labelMedium?.copyWith(
            fontWeight: FontWeight.w700,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingTiny),
        Wrap(
          key: const Key('model_info_sheet_capabilities_section'),
          spacing: 6.0,
          runSpacing: 6.0,
          children: info.capabilityBadges.map((HubModelCapabilityBadge b) {
            return Container(
              key: Key('model_info_capability_${b.slug}'),
              padding: const EdgeInsets.symmetric(
                horizontal: 8.0,
                vertical: 4.0,
              ),
              decoration: BoxDecoration(
                color: theme.colorScheme.surfaceContainerHighest
                    .withValues(alpha: 0.70),
                borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  OnboardingSvgIcon(
                    glyph: b.glyph,
                    fallbackIcon: b.icon,
                    size: 13.0,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                  const SizedBox(width: 5.0),
                  Text(
                    b.fullLabel,
                    style: theme.textTheme.labelSmall?.copyWith(
                      fontWeight: FontWeight.w600,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
                ],
              ),
            );
          }).toList(growable: false),
        ),
        const SizedBox(height: LayoutConstants.spacingMedium),
      ],
    );
  }

  Widget _buildArchitectureGrid(ThemeData theme) {
    return Wrap(
      key: const Key('model_info_sheet_metadata_grid'),
      spacing: LayoutConstants.spacingSmall,
      runSpacing: LayoutConstants.spacingSmall,
      children: <Widget>[
        _buildMetaTile(
          theme,
          valueKey: const Key('model_info_architecture_value'),
          label: 'Architecture Family',
          value: info.numHiddenLayers != null
              ? '${info.architectureFamily} (${info.numHiddenLayers}L)'
              : info.architectureFamily,
          icon: Icons.memory_rounded,
          glyph: OnboardingSvgGlyph.gpuSilicon,
        ),
        _buildMetaTile(
          theme,
          valueKey: const Key('model_info_params_value'),
          label: 'Parameters',
          value: info.parameterCountLabel,
          icon: Icons.auto_awesome_mosaic_outlined,
          glyph: OnboardingSvgGlyph.modelsCube,
        ),
        _buildMetaTile(
          theme,
          valueKey: const Key('model_info_quantization_value'),
          label: 'Quantization Scheme',
          value: info.quantizationScheme,
          icon: Icons.compress_rounded,
          glyph: OnboardingSvgGlyph.memoryChip,
        ),
        if (info.checkpointFormat != CheckpointFormatKind.unknown)
          _buildMetaTile(
            theme,
            valueKey: const Key('model_info_format_value'),
            label: 'Format',
            value: info.checkpointFormat.label,
            icon: Icons.inventory_2_outlined,
            glyph: OnboardingSvgGlyph.modelsCube,
          ),
        if (info.contextLengthTokens != null && info.contextLengthTokens! > 0)
          _buildMetaTile(
            theme,
            valueKey: const Key('model_info_context_length_value'),
            label: 'Context Window',
            value:
                '${FormattingUtils.formatCompactNumber(info.contextLengthTokens!)} tokens',
            icon: Icons.straighten_rounded,
            glyph: OnboardingSvgGlyph.compass,
          ),
        if (info.activeParamsLabel != null)
          _buildMetaTile(
            theme,
            valueKey: const Key('model_info_active_params_value'),
            label: 'Active Parameters (MoE)',
            value: '${info.activeParamsLabel} / token',
            icon: Icons.account_tree_outlined,
            glyph: OnboardingSvgGlyph.moeRouter,
          ),
        if (info.tensorDtypesLabel != null)
          _buildMetaTile(
            theme,
            valueKey: const Key('model_info_tensor_dtypes_value'),
            label: 'Tensor Types',
            value: info.tensorDtypesLabel!,
            icon: Icons.data_array_rounded,
            glyph: OnboardingSvgGlyph.memoryChip,
          ),
        if (info.licenseLabel != null)
          _buildMetaTile(
            theme,
            valueKey: const Key('model_info_license_value'),
            label: 'License',
            value: info.licenseLabel!,
            icon: Icons.verified_user_outlined,
            glyph: OnboardingSvgGlyph.shield,
          ),
      ],
    );
  }

  Widget _buildDeviceFitCard(ThemeData theme) {
    final ModelFitFaceTier fitTier =
        ModelFitFaceTier.fromWireOrLabel(info.deviceFitBadge);
    return Container(
      key: const Key('model_info_sheet_device_fit_section'),
      width: double.infinity,
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            children: <Widget>[
              ModelFitFaceBadge(
                tier: fitTier,
                size: 17.0,
              ),
              const SizedBox(width: 7.0),
              Expanded(
                child: Text(
                  info.deviceFitBadge,
                  key: const Key('model_info_device_fit_badge'),
                  style: theme.textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.w700,
                    color: theme.colorScheme.onSurface,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 4.0),
          Wrap(
            spacing: 12.0,
            runSpacing: 4.0,
            children: <Widget>[
              Text(
                'Disk: ${info.estimatedDiskBytes > 0 ? FormattingUtils.formatBytes(info.estimatedDiskBytes) : "0 B"}',
                key: const Key('model_info_disk_size_value'),
                style: theme.textTheme.bodySmall?.copyWith(
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
              Text(
                () {
                  if (info.estimatedRamBytes > 0) {
                    return 'Est. RAM: ~${FormattingUtils.formatBytes(info.estimatedRamBytes)}';
                  }
                  if (info.checkpointFormat ==
                          CheckpointFormatKind.strataPack &&
                      info.estimatedDiskBytes > 0) {
                    return 'Est. RAM: Streamed';
                  }
                  if (info.estimatedDiskBytes > 0) {
                    return 'Est. RAM: Pending probe';
                  }
                  return 'Est. RAM: 0 B';
                }(),
                key: const Key('model_info_ram_estimate_value'),
                style: theme.textTheme.bodySmall?.copyWith(
                  fontWeight: FontWeight.w600,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildShardsSection(ThemeData theme, int weightShardsCount) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        const SizedBox(height: LayoutConstants.spacingMedium),
        Row(
          children: <Widget>[
            Expanded(
              child: Text(
                'Repository Shards & Files',
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelMedium?.copyWith(
                  fontWeight: FontWeight.w700,
                ),
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Flexible(
              child: Text(
                '$weightShardsCount weight shard${weightShardsCount == 1 ? "" : "s"} · ${info.shardFiles.length} files',
                key: const Key('model_info_shard_count_label'),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                textAlign: TextAlign.end,
                style: theme.textTheme.labelSmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            ),
          ],
        ),
        const SizedBox(height: LayoutConstants.spacingTiny),
        Container(
          key: const Key('model_info_sheet_shards_section'),
          decoration: BoxDecoration(
            color: theme.colorScheme.surfaceContainerLow,
            borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
          ),
          child: Column(
            children: info.shardFiles.map((ModelShardFileDescriptor shard) {
              final bool isWeights = shard.kind == 'weights';
              return Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: 10.0,
                  vertical: 6.0,
                ),
                child: Row(
                  children: <Widget>[
                    OnboardingSvgIcon(
                      glyph: isWeights
                          ? OnboardingSvgGlyph.modelsCube
                          : OnboardingSvgGlyph.localFolder,
                      fallbackIcon: isWeights
                          ? Icons.folder_zip_outlined
                          : Icons.description_outlined,
                      size: 14.0,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                    const SizedBox(width: 8.0),
                    Expanded(
                      child: Text(
                        shard.path,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.bodySmall?.copyWith(
                          fontFamily: ThemeConstants.monospaceFontFamily,
                          fontFamilyFallback:
                              ThemeConstants.monospaceFontFallback,
                          fontSize: 11.5,
                        ),
                      ),
                    ),
                    const SizedBox(width: 8.0),
                    Text(
                      FormattingUtils.formatBytes(shard.sizeBytes),
                      style: theme.textTheme.labelSmall?.copyWith(
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                  ],
                ),
              );
            }).toList(growable: false),
          ),
        ),
      ],
    );
  }

  Widget _buildHubStatPill(
    ThemeData theme, {
    required Key valueKey,
    required OnboardingSvgGlyph glyph,
    required String text,
  }) {
    final Color muted = theme.colorScheme.onSurfaceVariant;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 5.0),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          OnboardingSvgIcon(glyph: glyph, size: 13.0, color: muted),
          const SizedBox(width: 5.0),
          Text(
            text,
            key: valueKey,
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurface,
              fontWeight: FontWeight.w600,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildHubStatsSection(ThemeData theme) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        const SizedBox(height: LayoutConstants.spacingMedium),
        Text(
          'Hugging Face Hub Statistics',
          style: theme.textTheme.labelMedium?.copyWith(
            fontWeight: FontWeight.w700,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        Wrap(
          key: const Key('model_info_sheet_hub_stats_section'),
          spacing: 8.0,
          runSpacing: 6.0,
          children: <Widget>[
            _buildHubStatPill(
              theme,
              valueKey: const Key('model_info_downloads_value'),
              glyph: OnboardingSvgGlyph.download,
              text:
                  'Downloads: ${HubExplorerPanel.formatCompactCount(info.downloads)}',
            ),
            _buildHubStatPill(
              theme,
              valueKey: const Key('model_info_likes_value'),
              glyph: OnboardingSvgGlyph.heart,
              text: 'Likes: ${HubExplorerPanel.formatCompactCount(info.likes)}',
            ),
            _buildHubStatPill(
              theme,
              valueKey: const Key('model_info_trending_value'),
              glyph: OnboardingSvgGlyph.bolt,
              text: 'Trending: ${info.trendingScore.toStringAsFixed(1)}',
            ),
            if (info.updatedAgeLabel != null)
              _buildHubStatPill(
                theme,
                valueKey: const Key('model_info_updated_value'),
                glyph: OnboardingSvgGlyph.clockHistory,
                text: info.updatedAgeLabel!,
              ),
          ],
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final int weightShardsCount =
        info.shardFiles.where((s) => s.kind == 'weights').length;
    final String effectiveActionLabel = primaryActionLabel ??
        (isPickerMode
            ? (isSelectedInPicker ? 'Selected' : 'Select Model')
            : (isReady
                ? 'Installed'
                : (isDownloading ? 'Downloading…' : 'Download Model')));
    final String? hubSummary =
        (description == null || description!.trim().isEmpty)
            ? ref.watch(modelCardSummaryProvider(info.repoId)).asData?.value
            : null;
    final String? displayDescription =
        (description != null && description!.trim().isNotEmpty)
            ? description
            : hubSummary;

    return Column(
      key: const Key('model_info_sheet_content'),
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        _buildHeaderRow(context, theme),
        const SizedBox(height: LayoutConstants.spacingMedium),
        if (displayDescription != null &&
            displayDescription.trim().isNotEmpty) ...<Widget>[
          KeyedSubtree(
            key: const Key('model_info_sheet_description'),
            child: FlmMarkdownDocumentView(
              markdown: displayDescription.trim(),
              scrollable: false,
              padding: EdgeInsets.zero,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingMedium),
        ],
        if (info.capabilityBadges.isNotEmpty) _buildCapabilitiesSection(theme),
        Text(
          'Architecture & Specification',
          style: theme.textTheme.labelMedium?.copyWith(
            fontWeight: FontWeight.w700,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingTiny),
        _buildArchitectureGrid(theme),
        const SizedBox(height: LayoutConstants.spacingMedium),
        _buildDeviceFitCard(theme),
        if (info.shardFiles.isNotEmpty)
          _buildShardsSection(theme, weightShardsCount),
        if (info.downloads > 0 || info.likes > 0 || info.trendingScore > 0)
          _buildHubStatsSection(theme),
        if (!isReady &&
            !isDownloading &&
            !isPickerMode &&
            storageFit != null &&
            storageFit!.isInsufficient) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingMedium),
          SizedBox(
            width: double.infinity,
            child: storageFit!.canFreeEnoughSpace && onFreeSpace != null
                ? FilledButton.tonalIcon(
                    key: actionButtonKey,
                    icon: const Icon(Icons.cleaning_services_outlined,
                        size: 16.0),
                    label: Text(storageFit!.compactActionLabel),
                    onPressed: onFreeSpace,
                  )
                : Tooltip(
                    message: storageFit!.tooltip,
                    child: FilledButton.tonal(
                      key: actionButtonKey,
                      onPressed: null,
                      child: Text(
                        '${storageFit!.compactActionLabel} '
                        '(${FormattingUtils.formatBytes(storageFit!.requiredBytes)} needed)',
                      ),
                    ),
                  ),
          ),
        ] else if (onPrimaryAction != null) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingMedium),
          SizedBox(
            width: double.infinity,
            child: FilledButton.icon(
              key: actionButtonKey,
              icon: Icon(
                isReady ? Icons.check_circle_outline : Icons.download_rounded,
                size: 16.0,
              ),
              label: Text(effectiveActionLabel),
              onPressed: (isDownloading ||
                      (isReady && !isPickerMode && primaryActionLabel == null))
                  ? null
                  : onPrimaryAction,
            ),
          ),
        ],
      ],
    );
  }
}
