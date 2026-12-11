import 'dart:async' show unawaited;

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/services/webgpu_worker_backend_service.dart';
import '../../../core/utils/formatting_utils.dart';
import '../providers/hf_browser_download_notifier.dart';
import '../providers/model_manager_provider.dart';
import 'model_info_sheet.dart';
import 'widgets/free_space_sheet.dart';
import 'widgets/model_family_logo_svg.dart';
import 'widgets/onboarding_svg_icons.dart';

part 'hf_browser_download_card_status_widgets.dart';

/// Friendly, SVG-led Hugging Face browser model explorer and downloader (`L67.6.5`, `L115.A.2`).
class HfBrowserDownloadCard extends ConsumerStatefulWidget {
  const HfBrowserDownloadCard({super.key});

  static String sanitizeBrowserStorageLabel(String raw) =>
      ModelStorageFit.formatQuotaErrorMessage(raw)
          .replaceAll('Browser OPFS Storage', 'Browser Storage')
          .replaceAll('Browser OPFS', 'Browser')
          .replaceAll('browser OPFS', 'browser storage')
          .replaceAll('OPFS storage', 'browser storage')
          .replaceAll('in OPFS', 'in browser storage')
          .replaceAll('OPFS', 'browser storage');

  static const String presetKeyPrefix = 'hf_preset_';

  static Key presetKey(KnownHubAlias alias) =>
      Key('$presetKeyPrefix${alias.widgetKeySuffix}');

  @override
  ConsumerState<HfBrowserDownloadCard> createState() =>
      _HfBrowserDownloadCardState();
}

class _HfBrowserDownloadCardState extends ConsumerState<HfBrowserDownloadCard> {
  static const double _logoSize = 42.0;
  static const double _toolbarGlyphSize = 14.0;
  static const double _metaGlyphSize = 13.0;
  static const double _cardRadius = 14.0;
  static const double _pillVerticalPad = 6.0;
  static const double _pillHorizontalPad = 10.0;
  static const String _customRepoLabel = 'Custom Hugging Face repo';
  static const String _sizeMenuPrefix = 'Size';

  late final TextEditingController _repoController;
  late final TextEditingController _tokenController;
  bool _customRepoExpanded = false;

  @override
  void initState() {
    super.initState();
    final HfBrowserDownloadState initial = ref.read(hfBrowserDownloadProvider);
    _repoController = TextEditingController(text: initial.repoId);
    _tokenController = TextEditingController();
    _customRepoExpanded = initial.hasRepoSelected;
    if (!initial.isLiveCatalog && !initial.isLoadingCatalog) {
      Future<void>.microtask(
        () {
          if (mounted) {
            unawaited(
              ref.read(hfBrowserDownloadProvider.notifier).refreshLiveCatalog(),
            );
          }
        },
      );
    }
  }

  @override
  void dispose() {
    _repoController.dispose();
    _tokenController.dispose();
    super.dispose();
  }

  void _selectPreset(KnownHubAlias alias) {
    _repoController.text = alias.repo;
    ref.read(hfBrowserDownloadProvider.notifier).selectPreset(alias);
    setState(() {});
  }

  Future<void> _startDownload([String? explicitRepoId]) async {
    if (explicitRepoId != null) {
      _repoController.text = explicitRepoId;
      ref.read(hfBrowserDownloadProvider.notifier).setRepoId(explicitRepoId);
    }
    final String tokenText = _tokenController.text.trim();
    await ref.read(hfBrowserDownloadProvider.notifier).startDownload(
          repoId: explicitRepoId ?? _repoController.text,
          hfToken: tokenText.isEmpty ? null : tokenText,
        );
  }

  void _openModelInfo(
    BuildContext context,
    HfHubModelEntry item, {
    required bool isReady,
    required bool isDownloading,
    required bool canDownload,
    required ModelStorageFit storageFit,
  }) {
    unawaited(
      ModelInfoSheet.showForBrowserHubEntry(
        context,
        entry: item,
        isReady: isReady,
        isDownloading: isDownloading,
        storageFit: storageFit,
        onFreeSpace: storageFit.canFreeEnoughSpace
            ? () => unawaited(
                  FreeSpaceSheet.showForFit(
                    context,
                    modelName: item.modelName,
                    fit: storageFit,
                    onSpaceFreedAndDownload: () =>
                        unawaited(_startDownload(item.repoId)),
                  ),
                )
            : null,
        onDownloadOrActivate:
            canDownload ? () => unawaited(_startDownload(item.repoId)) : null,
      ),
    );
  }

  OnboardingSvgGlyph _glyphForModality(HfHubModalityOption mod) {
    return switch (mod) {
      HfHubModalityOption.all => OnboardingSvgGlyph.modelsCube,
      HfHubModalityOption.multimodal => OnboardingSvgGlyph.gridGallery,
      HfHubModalityOption.vision => OnboardingSvgGlyph.visionEye,
      HfHubModalityOption.audio => OnboardingSvgGlyph.audioWave,
      HfHubModalityOption.video => OnboardingSvgGlyph.videoSlate,
      HfHubModalityOption.reasoning => OnboardingSvgGlyph.reasoningSpark,
      HfHubModalityOption.tools => OnboardingSvgGlyph.slidersTune,
    };
  }

  OnboardingSvgGlyph _glyphForSort(HfHubSortOption sort) {
    return switch (sort) {
      HfHubSortOption.optimal => OnboardingSvgGlyph.recommendedStar,
      HfHubSortOption.trending => OnboardingSvgGlyph.bolt,
      HfHubSortOption.novelty => OnboardingSvgGlyph.clockHistory,
      HfHubSortOption.downloads => OnboardingSvgGlyph.download,
      HfHubSortOption.stars => OnboardingSvgGlyph.heart,
      HfHubSortOption.smallest => OnboardingSvgGlyph.sortAsc,
      HfHubSortOption.largest => OnboardingSvgGlyph.sortDesc,
    };
  }

  Widget _buildToolbarPill(
    ThemeData theme, {
    required OnboardingSvgGlyph glyph,
    required String label,
    required bool isActive,
  }) {
    final Color fg = isActive
        ? theme.colorScheme.primary
        : theme.colorScheme.onSurfaceVariant;
    final Color bg = isActive
        ? ThemeConstants.primarySeedColor.withValues(alpha: 0.16)
        : theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.72);
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: _pillHorizontalPad,
        vertical: _pillVerticalPad,
      ),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: glyph,
            size: _toolbarGlyphSize,
            color: fg,
            isHighlighted: isActive,
          ),
          const SizedBox(width: 5.0),
          Text(
            label,
            style: theme.textTheme.labelMedium?.copyWith(
              color: fg,
              fontWeight: isActive ? FontWeight.w600 : FontWeight.w500,
            ),
          ),
          const SizedBox(width: 3.0),
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.chevronDown,
            size: 12.0,
            color: fg,
          ),
        ],
      ),
    );
  }

  Widget _buildFilterToolbar(ThemeData theme, HfBrowserDownloadState state) {
    final bool hasCustomSize = state.sizeOption != HfHubSizeOption.all;
    final String sizeLabel =
        hasCustomSize ? state.sizeOption.label : _sizeMenuPrefix;

    return SingleChildScrollView(
      key: const Key(ToolActionConstants.hfHubModalityBarKey),
      scrollDirection: Axis.horizontal,
      child: Row(
        children: <Widget>[
          PopupMenuButton<HfHubSortOption>(
            key: const Key(ToolActionConstants.hfHubSortMenuKey),
            tooltip: 'Sort models',
            onSelected: (HfHubSortOption opt) =>
                ref.read(hfBrowserDownloadProvider.notifier).setSortOption(opt),
            itemBuilder: (BuildContext context) => HfHubSortOption.values
                .map(
                  (HfHubSortOption opt) => PopupMenuItem<HfHubSortOption>(
                    key: Key('hf_sort_${opt.wireKey}'),
                    value: opt,
                    child: Row(
                      children: <Widget>[
                        OnboardingSvgIcon(
                          glyph: _glyphForSort(opt),
                          size: 15.0,
                          color: state.sortOption == opt
                              ? theme.colorScheme.primary
                              : theme.colorScheme.onSurfaceVariant,
                          isHighlighted: state.sortOption == opt,
                        ),
                        const SizedBox(width: 10.0),
                        Text(
                          opt.label,
                          style: TextStyle(
                            fontWeight: state.sortOption == opt
                                ? FontWeight.w600
                                : FontWeight.normal,
                          ),
                        ),
                      ],
                    ),
                  ),
                )
                .toList(growable: false),
            child: _buildToolbarPill(
              theme,
              glyph: _glyphForSort(state.sortOption),
              label: state.sortOption.label,
              isActive: state.sortOption != HfHubSortOption.trending,
            ),
          ),
          const SizedBox(width: 6.0),
          PopupMenuButton<HfHubSizeOption>(
            key: const Key(ToolActionConstants.hfHubSizeMenuKey),
            tooltip: 'Filter by model size',
            onSelected: (HfHubSizeOption sz) =>
                ref.read(hfBrowserDownloadProvider.notifier).setSizeOption(sz),
            itemBuilder: (BuildContext context) => HfHubSizeOption.values
                .map(
                  (HfHubSizeOption sz) => PopupMenuItem<HfHubSizeOption>(
                    key: Key('hf_size_${sz.wireKey}'),
                    value: sz,
                    child: Row(
                      children: <Widget>[
                        OnboardingSvgIcon(
                          glyph: OnboardingSvgGlyph.memoryChip,
                          size: 15.0,
                          color: state.sizeOption == sz
                              ? theme.colorScheme.primary
                              : theme.colorScheme.onSurfaceVariant,
                          isHighlighted: state.sizeOption == sz,
                        ),
                        const SizedBox(width: 10.0),
                        Text(
                          sz == HfHubSizeOption.all ? 'All sizes' : sz.label,
                          style: TextStyle(
                            fontWeight: state.sizeOption == sz
                                ? FontWeight.w600
                                : FontWeight.normal,
                          ),
                        ),
                      ],
                    ),
                  ),
                )
                .toList(growable: false),
            child: _buildToolbarPill(
              theme,
              glyph: OnboardingSvgGlyph.memoryChip,
              label: sizeLabel,
              isActive: hasCustomSize,
            ),
          ),
          Container(
            width: 1.0,
            height: 18.0,
            margin: const EdgeInsets.symmetric(horizontal: 8.0),
            color: theme.colorScheme.outlineVariant.withValues(alpha: 0.35),
          ),
          ...HfHubModalityOption.values.map((HfHubModalityOption mod) {
            final bool selected = state.modalityOption == mod;
            final Color fg = selected
                ? theme.colorScheme.primary
                : theme.colorScheme.onSurfaceVariant;
            return Padding(
              padding: const EdgeInsets.only(right: 4.0),
              child: InkWell(
                key: Key('hf_modality_${mod.wireKey}'),
                borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
                onTap: () => ref
                    .read(hfBrowserDownloadProvider.notifier)
                    .setModalityOption(mod),
                child: Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: _pillHorizontalPad,
                    vertical: _pillVerticalPad,
                  ),
                  decoration: BoxDecoration(
                    color: selected
                        ? ThemeConstants.primarySeedColor
                            .withValues(alpha: 0.16)
                        : Colors.transparent,
                    borderRadius:
                        BorderRadius.circular(LayoutConstants.radiusPill),
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      OnboardingSvgIcon(
                        glyph: _glyphForModality(mod),
                        size: _toolbarGlyphSize,
                        color: fg,
                        isHighlighted: selected,
                      ),
                      const SizedBox(width: 5.0),
                      Text(
                        mod.label,
                        style: theme.textTheme.labelMedium?.copyWith(
                          color: fg,
                          fontWeight:
                              selected ? FontWeight.w600 : FontWeight.w500,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            );
          }),
        ],
      ),
    );
  }

  Widget _buildExplorerItemInfo(ThemeData theme, HfHubModelEntry item) {
    const List<FontFeature> tabular = <FontFeature>[
      FontFeature.tabularFigures(),
    ];
    final Color muted = theme.colorScheme.onSurfaceVariant;
    final Color softMuted = muted.withValues(alpha: 0.80);
    final List<String> compactSpecs = <String>[
      item.paramsWithActive,
      if (item.diskBytes > 0) FormattingUtils.formatBytes(item.diskBytes),
      if (item.quantization != null && item.quantization!.isNotEmpty)
        item.quantization!,
      if (item.contextLengthLabel != null &&
          item.contextLengthLabel!.isNotEmpty)
        item.contextLengthLabel!,
    ];

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Row(
          children: <Widget>[
            Flexible(
              child: Text(
                item.modelName,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.w700,
                  letterSpacing: -0.1,
                ),
              ),
            ),
            if (item.author.isNotEmpty) ...<Widget>[
              const SizedBox(width: LayoutConstants.spacingSmall),
              Text(
                item.author,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelSmall?.copyWith(color: softMuted),
              ),
            ],
          ],
        ),
        const SizedBox(height: 3.0),
        Text(
          compactSpecs.join(ToolActionConstants.dotSeparatorWithSpaces),
          key: Key('${ToolActionConstants.hfFitBadgePrefix}${item.repoId}'),
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: theme.textTheme.labelSmall?.copyWith(
            color: muted,
            fontWeight: FontWeight.w500,
            fontFeatures: tabular,
          ),
        ),
        const SizedBox(height: 6.0),
        Wrap(
          spacing: 10.0,
          runSpacing: 4.0,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: <Widget>[
            if (item.supportsVision)
              Tooltip(
                message: 'Vision',
                child: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.visionEye,
                  size: _metaGlyphSize,
                  color: softMuted,
                ),
              ),
            if (item.supportsAudio)
              Tooltip(
                message: 'Audio',
                child: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.audioWave,
                  size: _metaGlyphSize,
                  color: softMuted,
                ),
              ),
            if (item.supportsVideo)
              Tooltip(
                message: 'Video',
                child: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.videoSlate,
                  size: _metaGlyphSize,
                  color: softMuted,
                ),
              ),
            if (item.supportsThinking)
              Tooltip(
                message: 'Reasoning',
                child: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.reasoningSpark,
                  size: _metaGlyphSize,
                  color: softMuted,
                ),
              ),
            if (item.supportsTools)
              Tooltip(
                message: 'Tool calling',
                child: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.slidersTune,
                  size: _metaGlyphSize,
                  color: softMuted,
                ),
              ),
            Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.heart,
                  size: 12.0,
                  color: softMuted,
                ),
                const SizedBox(width: 3.0),
                Text(
                  FormattingUtils.formatCompactNumber(item.likes),
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: softMuted,
                    fontFeatures: tabular,
                  ),
                ),
              ],
            ),
            Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.download,
                  size: 12.0,
                  color: softMuted,
                ),
                const SizedBox(width: 3.0),
                Text(
                  FormattingUtils.formatCompactNumber(item.downloads),
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: softMuted,
                    fontFeatures: tabular,
                  ),
                ),
              ],
            ),
          ],
        ),
      ],
    );
  }

  Widget _buildExplorerItemCard(
    BuildContext context,
    ThemeData theme,
    HfBrowserDownloadState state,
    ModelManagerState modelState,
    HfHubModelEntry item,
    bool isEffectivelyRunnable,
  ) {
    final HfRepoDownloadEntry? itemDownload = state.entryForModel(item.repoId);
    final bool itemDownloading = itemDownload?.isDownloading ?? false;
    final bool itemPaused = itemDownload?.isPaused ?? false;
    final bool itemVerified = itemDownload?.isVerified ?? false;
    final ModelStorageFit storageFit =
        modelState.storageFitForBytes(item.diskBytes);
    final bool blockedByStorage =
        !itemVerified && !itemDownloading && storageFit.isInsufficient;
    final bool canPullItem =
        isEffectivelyRunnable && !itemDownloading && !blockedByStorage;

    return Padding(
      padding: const EdgeInsets.only(bottom: LayoutConstants.spacingSmall),
      child: Material(
        key: Key('${ToolActionConstants.hfHubCardPrefix}${item.repoId}'),
        color: itemVerified
            ? theme.colorScheme.primaryContainer.withValues(alpha: 0.16)
            : theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.52),
        borderRadius: BorderRadius.circular(_cardRadius),
        clipBehavior: Clip.antiAlias,
        child: InkWell(
          key: Key('${ToolActionConstants.hfHubCardTapPrefix}${item.repoId}'),
          onTap: () => _openModelInfo(
            context,
            item,
            isReady: itemVerified,
            isDownloading: itemDownloading,
            canDownload: canPullItem,
            storageFit: storageFit,
          ),
          child: Padding(
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingMedium,
              vertical: LayoutConstants.spacingSmall + 4.0,
            ),
            child: LayoutBuilder(
              builder: (BuildContext _, BoxConstraints constraints) {
                final bool isNarrowItem = constraints.maxWidth <
                    LayoutConstants.modelCardCompactBreakpoint;
                final Widget leadingLogo = ModelFamilyLogoSvg(
                  repoId: item.repoId,
                  modelName: item.modelName,
                  author: item.author,
                  architecture: item.architecture,
                  size: _logoSize,
                  highlighted: itemVerified,
                );
                final Widget infoColumn = Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    _buildExplorerItemInfo(theme, item),
                    if (itemDownloading ||
                        itemPaused ||
                        itemVerified) ...<Widget>[
                      const SizedBox(height: LayoutConstants.spacingSmall),
                      ClipRRect(
                        borderRadius:
                            BorderRadius.circular(LayoutConstants.radiusPill),
                        child: LinearProgressIndicator(
                          key: Key('hf_card_progress_${item.repoId}'),
                          value: itemDownload!.progressFraction,
                          minHeight: LayoutConstants.linearProgressBarHeight,
                        ),
                      ),
                    ],
                  ],
                );
                final Widget actionRow = Row(
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    if (itemDownloading || itemPaused) ...<Widget>[
                      IconButton(
                        key: Key('hf_card_cancel_${item.repoId}'),
                        tooltip: 'Cancel download',
                        icon: OnboardingSvgIcon(
                          glyph: OnboardingSvgGlyph.cancel,
                          fallbackIcon: Icons.close_rounded,
                          size: LayoutConstants.iconSizeSmall,
                          color: theme.colorScheme.onSurfaceVariant,
                        ),
                        onPressed: () => unawaited(
                          ref
                              .read(hfBrowserDownloadProvider.notifier)
                              .cancelDownload(item.repoId),
                        ),
                      ),
                      const SizedBox(width: LayoutConstants.spacingTiny),
                    ],
                    if (blockedByStorage)
                      Tooltip(
                        message: storageFit.tooltip,
                        child: FilledButton.tonal(
                          key: Key(
                            '${ToolActionConstants.hfQuickDownloadPrefix}${item.repoId}',
                          ),
                          onPressed: isEffectivelyRunnable &&
                                  storageFit.canFreeEnoughSpace
                              ? () => unawaited(
                                    FreeSpaceSheet.showForFit(
                                      context,
                                      modelName: item.modelName,
                                      fit: storageFit,
                                      onSpaceFreedAndDownload: () => unawaited(
                                        _startDownload(item.repoId),
                                      ),
                                    ),
                                  )
                              : null,
                          child: Text(
                            storageFit.compactActionLabel,
                            style: const TextStyle(
                              fontFeatures: <FontFeature>[
                                FontFeature.tabularFigures(),
                              ],
                            ),
                          ),
                        ),
                      )
                    else
                      FilledButton.tonalIcon(
                        key: Key(
                          '${ToolActionConstants.hfQuickDownloadPrefix}${item.repoId}',
                        ),
                        onPressed: canPullItem
                            ? () => _startDownload(item.repoId)
                            : null,
                        icon: OnboardingSvgIcon(
                          glyph: itemVerified
                              ? OnboardingSvgGlyph.readyCheck
                              : OnboardingSvgGlyph.download,
                          fallbackIcon: itemVerified
                              ? Icons.verified_rounded
                              : Icons.download_rounded,
                          size: 15.0,
                          color: canPullItem
                              ? theme.colorScheme.onSecondaryContainer
                              : theme.colorScheme.onSurfaceVariant
                                  .withValues(alpha: 0.45),
                        ),
                        label: Text(
                          itemVerified
                              ? ToolActionConstants.cachedLocallyBadge
                              : (itemDownloading
                                  ? '${(itemDownload!.progressFraction * 100).round()}%'
                                  : ToolActionConstants.pullModelAction),
                          style: const TextStyle(
                            fontFeatures: <FontFeature>[
                              FontFeature.tabularFigures(),
                            ],
                          ),
                        ),
                      ),
                    const SizedBox(width: 6.0),
                    OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.chevronRight,
                      size: 15.0,
                      color: theme.colorScheme.onSurfaceVariant
                          .withValues(alpha: 0.55),
                    ),
                  ],
                );
                if (isNarrowItem) {
                  return Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: <Widget>[
                      Row(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: <Widget>[
                          leadingLogo,
                          const SizedBox(width: LayoutConstants.spacingMedium),
                          Expanded(child: infoColumn),
                        ],
                      ),
                      const SizedBox(height: LayoutConstants.spacingSmall),
                      Align(
                        alignment: Alignment.centerRight,
                        child: actionRow,
                      ),
                    ],
                  );
                }
                return Row(
                  crossAxisAlignment: CrossAxisAlignment.center,
                  children: <Widget>[
                    leadingLogo,
                    const SizedBox(width: LayoutConstants.spacingMedium),
                    Expanded(child: infoColumn),
                    const SizedBox(width: LayoutConstants.spacingMedium),
                    actionRow,
                  ],
                );
              },
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildCustomRepoSection(
    ThemeData theme,
    HfBrowserDownloadState state,
    BrowserModelVerdict verdict,
    bool isEffectivelyRunnable,
    bool canDownload,
    List<KnownHubAlias> webGpuAliases,
  ) {
    final bool expanded =
        _customRepoExpanded || !isEffectivelyRunnable || state.isDownloading;
    final String currentRepoText = _repoController.text.trim();
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        InkWell(
          key: const Key(ToolActionConstants.hfCustomRepoToggleKey),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
          onTap: () =>
              setState(() => _customRepoExpanded = !_customRepoExpanded),
          child: Padding(
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingSmall,
              vertical: LayoutConstants.spacingSmall,
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.huggingFaceHub,
                  size: 16.0,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Text(
                  _customRepoLabel,
                  style: theme.textTheme.labelMedium?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                const SizedBox(width: 4.0),
                OnboardingSvgIcon(
                  glyph: expanded
                      ? OnboardingSvgGlyph.chevronUp
                      : OnboardingSvgGlyph.chevronDown,
                  size: 14.0,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ],
            ),
          ),
        ),
        if (expanded) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          Container(
            padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
            decoration: BoxDecoration(
              color:
                  theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.48),
              borderRadius: BorderRadius.circular(_cardRadius),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Wrap(
                  spacing: LayoutConstants.spacingSmall,
                  runSpacing: LayoutConstants.spacingTiny,
                  children: webGpuAliases.map((KnownHubAlias alias) {
                    final bool isSelected = currentRepoText == alias.repo ||
                        state.repoId == alias.repo;
                    final String normAlias = alias.alias
                        .toLowerCase()
                        .replaceAll(RegExp(r'[^a-z0-9]'), '');
                    final String normRepo = alias.repoName
                        .toLowerCase()
                        .replaceAll(RegExp(r'[^a-z0-9]'), '');
                    final String chipLabel = normRepo.startsWith(normAlias)
                        ? alias.repoName
                        : '${alias.alias} (${alias.repoName})';
                    return ChoiceChip(
                      key: HfBrowserDownloadCard.presetKey(alias),
                      label: Text(chipLabel),
                      selected: isSelected,
                      showCheckmark: false,
                      side: BorderSide.none,
                      backgroundColor: theme.colorScheme.surfaceContainerHigh
                          .withValues(alpha: 0.45),
                      selectedColor: ThemeConstants.primarySeedColor
                          .withValues(alpha: 0.20),
                      onSelected: (bool selected) {
                        if (selected) _selectPreset(alias);
                      },
                    );
                  }).toList(growable: false),
                ),
                const SizedBox(height: LayoutConstants.spacingMedium),
                TextField(
                  key: const Key(ToolActionConstants.hfRepoIdInputKey),
                  controller: _repoController,
                  decoration: InputDecoration(
                    labelText: 'HuggingFace Repository ID',
                    hintText: 'owner/repository',
                    prefixIcon: const Padding(
                      padding: EdgeInsets.all(12.0),
                      child: OnboardingSvgIcon(
                        glyph: OnboardingSvgGlyph.modelsCube,
                        size: 18.0,
                      ),
                    ),
                    filled: true,
                    fillColor: theme.colorScheme.surfaceContainerHighest
                        .withValues(alpha: 0.35),
                    border: OutlineInputBorder(
                      borderRadius:
                          BorderRadius.circular(LayoutConstants.radiusMedium),
                      borderSide: BorderSide.none,
                    ),
                  ),
                  onChanged: (String value) {
                    ref
                        .read(hfBrowserDownloadProvider.notifier)
                        .setRepoId(value);
                    setState(() {});
                  },
                ),
                const SizedBox(height: LayoutConstants.spacingSmall),
                TextField(
                  key: const Key(ToolActionConstants.hfTokenInputKey),
                  controller: _tokenController,
                  obscureText: true,
                  decoration: InputDecoration(
                    labelText: 'Access token (optional, for gated models)',
                    hintText: 'hf_...',
                    prefixIcon: const Padding(
                      padding: EdgeInsets.all(12.0),
                      child: OnboardingSvgIcon(
                        glyph: OnboardingSvgGlyph.sshKey,
                        size: 18.0,
                      ),
                    ),
                    filled: true,
                    fillColor: theme.colorScheme.surfaceContainerHighest
                        .withValues(alpha: 0.35),
                    border: OutlineInputBorder(
                      borderRadius:
                          BorderRadius.circular(LayoutConstants.radiusMedium),
                      borderSide: BorderSide.none,
                    ),
                  ),
                ),
                const SizedBox(height: LayoutConstants.spacingMedium),
                SizedBox(
                  width: double.infinity,
                  child: FilledButton.icon(
                    key: const Key(
                      ToolActionConstants.hfDownloadToOpfsButtonKey,
                    ),
                    icon: const OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.download,
                      fallbackIcon: Icons.download_for_offline_outlined,
                      size: LayoutConstants.iconSizeSmall,
                      color: Colors.white,
                    ),
                    label: Text(
                      !isEffectivelyRunnable
                          ? '${ToolActionConstants.downloadDisabledPrefix}${HfBrowserDownloadCard.sanitizeBrowserStorageLabel(verdict.status.displayTitle)})'
                          : (state.isDownloading
                              ? ToolActionConstants.downloadingToOpfsAction
                              : ToolActionConstants.downloadToOpfsAction),
                      overflow: TextOverflow.ellipsis,
                    ),
                    onPressed: canDownload ? () => _startDownload() : null,
                  ),
                ),
              ],
            ),
          ),
        ],
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final HfBrowserDownloadState state = ref.watch(hfBrowserDownloadProvider);
    final ModelManagerState modelState = ref.watch(modelManagerProvider);
    final bool hasPrunableModels =
        ModelStorageFit.collectPruneCandidates(modelState.models).isNotEmpty;
    final ThemeData theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;
    final BrowserModelVerdict verdict = state.verdict;
    final bool isEffectivelyRunnable = state.isEffectivelyRunnable;
    final bool canDownload = isEffectivelyRunnable && !state.isDownloading;
    final List<KnownHubAlias> webGpuAliases = KnownHubAliases.all
        .where((KnownHubAlias a) => !a.repo.toLowerCase().contains('mlx'))
        .toList(growable: false);
    final List<HfHubModelEntry> explorerModels = state.filteredModels;

    final Widget cardBody = Container(
      key: const Key(ToolActionConstants.hfBrowserDownloadCardKey),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          if (state.isVerifiedInOpfs) ...<Widget>[
            _buildHeader(theme, state, isDark),
            const SizedBox(height: LayoutConstants.spacingSmall),
          ],
          _buildFilterToolbar(theme, state),
          if (state.isLoadingCatalog) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingTiny),
            const LinearProgressIndicator(minHeight: 2.0),
          ],
          if (state.shouldShowVerdictBanner) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildVerdictBanner(state),
          ],
          const SizedBox(height: LayoutConstants.spacingMedium),
          Column(
            key: const Key(ToolActionConstants.hfHubExplorerResultsKey),
            children: explorerModels
                .map(
                  (HfHubModelEntry item) => _buildExplorerItemCard(
                    context,
                    theme,
                    state,
                    modelState,
                    item,
                    isEffectivelyRunnable,
                  ),
                )
                .toList(growable: false),
          ),
          const SizedBox(height: LayoutConstants.spacingTiny),
          _buildCustomRepoSection(
            theme,
            state,
            verdict,
            isEffectivelyRunnable,
            canDownload,
            webGpuAliases,
          ),
          _buildProgressOrErrorStatus(
            context,
            theme,
            state,
            hasPrunableModels: hasPrunableModels,
          ),
        ],
      ),
    );
    return LayoutBuilder(
      builder: (BuildContext _, BoxConstraints constraints) {
        if (constraints.hasBoundedHeight) {
          return SingleChildScrollView(child: cardBody);
        }
        return cardBody;
      },
    );
  }
}
