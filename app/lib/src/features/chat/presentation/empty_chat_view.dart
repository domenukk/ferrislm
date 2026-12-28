import 'dart:async' show unawaited;

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/markdown/rust_markdown_bridge.dart';
import '../../../core/models/ferris_mood.dart';
import '../../../core/router/app_router.dart';
import '../../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../../core/services/frb_chat_event_ffi_io.dart'
    as ffi_bridge;
import '../../../core/services/known_hub_aliases_generated.dart';
import '../../../core/services/webgpu_worker_providers.dart'
    show hfBrowserDownloadProvider;
import '../../../core/utils/formatting_utils.dart';
import '../../../core/widgets/brand_icon.dart';
import '../../../rust/api/dto.dart'
    show
        DownloadProgress_Downloading,
        DownloadProgress_Repacking,
        DownloadProgress_Verifying;
import '../../composer/chat_composer.dart';
import '../../composer/providers/composer_provider.dart';
import '../../model/models/model_item.dart';
import '../../model/presentation/cloud_tier_controls.dart';
import '../../model/presentation/download_progress_card.dart';
import '../../model/presentation/hf_browser_download_card.dart'
    show BrowserVerdictBanner, HfBrowserDownloadCard;
import '../../model/presentation/repack_progress_card.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../model/providers/hf_browser_download_notifier.dart'
    show HfBrowserDownloadState;
import '../../model/providers/model_manager_provider.dart';
import '../../settings/providers/settings_provider.dart';
import '../providers/chat_provider.dart';
import '../providers/turn_queue_provider.dart';
import 'empty_chat_hardware_advisor.dart';
import 'empty_chat_onboarding_coordinator.dart' show hasReadyInferenceModel;

export 'empty_chat_hardware_advisor.dart';
export 'empty_chat_onboarding_coordinator.dart';

/// Friendly, calm start screen featuring the animated Ferris mascot,
/// welcome greeting, and 1-click model download + Hugging Face Hub links when needed.
class EmptyChatView extends ConsumerStatefulWidget {
  /// Hero mark dimension for the brand mascot.
  static const double heroIconSize = 96.0;

  /// Maximum content column width keeping the hero optically centered.
  static const double maxContentWidth = 440.0;

  /// Canonical recommended fast 4B model ID surfaced for everyday general chat (`KNOWN_HUB_ALIASES`).
  static const String recommendedModelId =
      EmptyChatHardwareAdvisor.recommendedModelId;

  /// Default approximate byte size of `qwen3.5-4b` used on Frame 0 before WASM fitness hydration finishes.
  static const int fallbackRecommendedBytes = 3038689280;

  /// Friendly fallback display title used before catalogue hydration finishes.
  static const String fallbackRecommendedDisplayName = 'Qwen 3.5 4B';

  static const Map<String, String> _friendlyBrandTokens = <String, String>{
    'qwen': 'Qwen',
    'gemma': 'Gemma',
    'edge0': 'Edge0',
    'llama': 'Llama',
    'deepseek': 'DeepSeek',
    'minicpm': 'MiniCPM',
    'mistral': 'Mistral',
    'mixtral': 'Mixtral',
    'gigachat': 'GigaChat',
    'inkling': 'Inkling',
    'glm': 'GLM',
    'phi': 'Phi',
    'gpt': 'GPT',
    'moe': 'MoE',
    'vl': 'VL',
    'vlm': 'VLM',
    'omni': 'Omni',
    'mlx': 'MLX',
    'gguf': 'GGUF',
    'mini': 'Mini',
    'pro': 'Pro',
    'flash': 'Flash',
    'nano': 'Nano',
    'preview': 'Preview',
  };

  static final RegExp _alphaDigitSplitPattern = RegExp(r'^([a-zA-Z]+)(\d.*)$');
  static final RegExp _paramScalePattern =
      RegExp(r'^[aeAE]?\d+(?:\.\d+)?[bBmM]$');

  /// Formats a raw model alias/slug (e.g. `qwen3.5-4b`, `gemma-4-e2b`) into a
  /// clean human-readable display title (`Qwen 3.5 4B`, `Gemma 4 E2B`).
  static String formatFriendlyModelName(String raw) {
    final String trimmed = raw.trim();
    if (trimmed.isEmpty) {
      return fallbackRecommendedDisplayName;
    }
    final bool hasSpaces = trimmed.contains(' ');
    final bool hasUppercase = trimmed != trimmed.toLowerCase();
    if (hasSpaces && hasUppercase) {
      return trimmed;
    }
    final List<String> rawParts = trimmed
        .split(RegExp(r'[-_\s]+'))
        .where((String p) => p.isNotEmpty)
        .toList(growable: false);
    if (rawParts.isEmpty) {
      return fallbackRecommendedDisplayName;
    }
    final List<String> formatted = <String>[];
    for (final String part in rawParts) {
      final String lower = part.toLowerCase();
      final String? knownDirect = _friendlyBrandTokens[lower];
      if (knownDirect != null) {
        formatted.add(knownDirect);
        continue;
      }
      if (_paramScalePattern.hasMatch(part)) {
        formatted.add(part.toUpperCase());
        continue;
      }
      final RegExpMatch? splitMatch = _alphaDigitSplitPattern.firstMatch(part);
      if (splitMatch != null) {
        final String alpha = splitMatch.group(1)!;
        final String tail = splitMatch.group(2)!;
        final String alphaLower = alpha.toLowerCase();
        final String alphaLabel = _friendlyBrandTokens[alphaLower] ??
            '${alpha[0].toUpperCase()}${alpha.substring(1).toLowerCase()}';
        formatted.add(alphaLabel);
        formatted.add(
          _paramScalePattern.hasMatch(tail) ? tail.toUpperCase() : tail,
        );
        continue;
      }
      formatted.add(
        part.length == 1
            ? part.toUpperCase()
            : '${part[0].toUpperCase()}${part.substring(1)}',
      );
    }
    return formatted.join(' ');
  }

  /// Short welcome prompt shown when no model is installed or connected yet.
  static const String welcomeSetupSubtitle =
      'Download a model to start chatting.';

  /// Quiet status text shown on Web while the worker reads cached OPFS models.
  static const String checkingSavedModelsLabel = 'Checking saved models…';

  /// Key for the quiet Web startup cache-check indicator.
  static const String checkingSavedModelsKey =
      'empty_chat_checking_saved_models';

  /// Direct link label opening the Hugging Face Hub Explorer tab.
  static const String browseHuggingFaceLabel = 'Browse Hugging Face';

  /// Key for the direct Hugging Face Hub Explorer link on the welcome screen.
  static const String openHfHubButtonKey = 'empty_chat_open_hf_hub_button';

  final int? availableMemoryBytesOverride;

  const EmptyChatView({
    this.availableMemoryBytesOverride,
    super.key,
  });

  /// Resolves the effective device RAM budget in bytes from [availableMemoryBytes],
  /// [probe], or [modelState.evaluatedRamBudgetBytes] (`L150.D.2`).
  static int resolveEffectiveRamBytes(
    ModelManagerState modelState, {
    ffi_bridge.HardwareProbeResult? probe,
    int? availableMemoryBytes,
  }) =>
      EmptyChatHardwareAdvisor.resolveEffectiveRamBytes(
        modelState,
        probe: probe,
        availableMemoryBytes: availableMemoryBytes,
      );

  /// Evaluates and ranks candidate models in [modelState] using Rust's
  /// `evaluate_model_fitness` / `recommend_models_for_ram_bytes` SSOT (`L150.D.2`).
  static List<ModelFitnessDto> evaluateCatalogueFitness(
    ModelManagerState modelState, {
    ffi_bridge.HardwareProbeResult? probe,
    int? availableMemoryBytes,
    ModelFitnessEvaluator evaluator = evaluateModelFitness,
  }) =>
      EmptyChatHardwareAdvisor.evaluateCatalogueFitness(
        modelState,
        probe: probe,
        availableMemoryBytes: availableMemoryBytes,
        evaluator: evaluator,
      );

  /// Resolves the recommended 1-click setup model directly from `evaluate_model_fitness`
  /// (`ModelFitnessDto` ranking), never blindly selecting `edge0-35b` when smaller
  /// models exist in the catalogue (`L150.D.2`).
  static ModelItem resolveRecommendedModel(
    ModelManagerState modelState, {
    ffi_bridge.HardwareProbeResult? probe,
    int? availableMemoryBytes,
    ModelFitnessEvaluator evaluator = evaluateModelFitness,
    List<ModelFitnessDto>? precomputedFitness,
  }) =>
      EmptyChatHardwareAdvisor.resolveRecommendedModel(
        modelState,
        probe: probe,
        availableMemoryBytes: availableMemoryBytes,
        evaluator: evaluator,
        precomputedFitness: precomputedFitness,
      );

  @override
  ConsumerState<EmptyChatView> createState() => _EmptyChatViewState();
}

class _EmptyChatViewState extends ConsumerState<EmptyChatView> {
  bool _webFitnessHydrationScheduled = false;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ModelManagerState modelState = ref.watch(modelManagerProvider);
    final HfBrowserDownloadState? hfDownloadState =
        kIsWeb ? ref.watch(hfBrowserDownloadProvider) : null;
    final String? selectedModelOverride = ref.watch(
      composerProvider.select((ComposerState c) => c.selectedModelOverride),
    );
    final bool hasReadyModel = hasReadyInferenceModel(
      modelState: modelState,
      settings: ref.watch(settingsProvider),
      tierState: ref.watch(unifiedTierCatalogueProvider),
      selectedModelOverride: selectedModelOverride,
      routingState: ref.watch(composerRoutingOverrideProvider),
      hfDownloadState: hfDownloadState,
    );
    final ffi_bridge.HardwareProbeResult? probe =
        ref.watch(hardwareProbeProvider);
    final ModelFitnessEvaluator fitnessEvaluator =
        ref.watch(modelFitnessEvaluatorProvider);

    final bool isCheckingSavedWebModels = !hasReadyModel &&
        kIsWeb &&
        modelState.catalogueState == ModelCatalogueLoadState.loading &&
        modelState.models.isEmpty &&
        !(hfDownloadState?.isDownloading ?? false) &&
        !(hfDownloadState?.isVerifiedInOpfs ?? false) &&
        !((hfDownloadState?.shouldShowVerdictBanner ?? false) &&
            !(hfDownloadState?.isEffectivelyRunnable ?? true));

    _listenForModelDownloadCompletion();

    return Center(
      child: SingleChildScrollView(
        padding: const EdgeInsets.fromLTRB(
          LayoutConstants.spacingLarge,
          LayoutConstants.spacingXLarge,
          LayoutConstants.spacingLarge,
          LayoutConstants.emptyChatBottomSpacing,
        ),
        child: ConstrainedBox(
          constraints:
              const BoxConstraints(maxWidth: EmptyChatView.maxContentWidth),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              BrandIcon(
                size: EmptyChatView.heroIconSize,
                showGlow: true,
                moodOverride: hasReadyModel ? null : FerrisMood.typing,
              ),
              const SizedBox(height: LayoutConstants.spacingMedium),
              Text(
                StringConstants.appTitle,
                style: theme.textTheme.headlineSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                  letterSpacing: -0.5,
                ),
              ),
              if (!hasReadyModel) ...<Widget>[
                if (isCheckingSavedWebModels) ...<Widget>[
                  const SizedBox(height: LayoutConstants.spacingMedium),
                  Row(
                    key: const Key(EmptyChatView.checkingSavedModelsKey),
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      SizedBox(
                        width: 14.0,
                        height: 14.0,
                        child: CircularProgressIndicator(
                          strokeWidth: 2.0,
                          color: theme.colorScheme.onSurfaceVariant,
                        ),
                      ),
                      const SizedBox(width: LayoutConstants.spacingSmall),
                      Text(
                        EmptyChatView.checkingSavedModelsLabel,
                        style: theme.textTheme.bodySmall?.copyWith(
                          color: theme.colorScheme.onSurfaceVariant,
                        ),
                      ),
                    ],
                  ),
                ] else ...<Widget>[
                  const SizedBox(height: LayoutConstants.spacingSmall),
                  Text(
                    EmptyChatView.welcomeSetupSubtitle,
                    textAlign: TextAlign.center,
                    style: theme.textTheme.bodyMedium?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                      height: 1.35,
                    ),
                  ),
                  const SizedBox(height: LayoutConstants.spacingLarge),
                  _buildSetupAction(
                    context,
                    theme,
                    modelState,
                    hfDownloadState,
                    probe,
                    fitnessEvaluator,
                  ),
                ],
              ],
            ],
          ),
        ),
      ),
    );
  }

  void _listenForModelDownloadCompletion() {
    ref.listen<ModelManagerState>(modelManagerProvider, (
      ModelManagerState? previous,
      ModelManagerState next,
    ) {
      if (previous == null || previous.models.isEmpty) {
        return;
      }
      final bool downloadJustCompleted =
          (!previous.hasActiveModel && next.hasActiveModel) ||
              next.models.any(
                (ModelItem m) =>
                    m.isReady &&
                    m.isLocalWeightsModel &&
                    previous.models.any(
                      (ModelItem prev) =>
                          prev.id == m.id &&
                          (prev.isDownloading ||
                              prev.isRepacking ||
                              !prev.isReady),
                    ),
              );
      if (downloadJustCompleted) {
        final Iterable<String> readyIds = next.models
            .where(
              (ModelItem m) =>
                  m.isReady && m.isLocalWeightsModel && !m.id.startsWith('os/'),
            )
            .map((ModelItem m) => m.id);
        ref
            .read(unifiedTierCatalogueProvider.notifier)
            .syncOnboardingTierSelections(readyLocalModelIds: readyIds);
        if (!ref.read(settingsProvider).hasCompletedOnboarding) {
          ref.read(settingsProvider.notifier).completeOnboarding();
        }
        unawaited(
          ref.read(chatProvider.notifier).drainQueuedTurnsIfModelReady(),
        );
      }
    });
  }

  ModelItem _resolvePreHydrationRecommendedModel(ModelManagerState modelState) {
    for (final ModelItem candidate in modelState.models) {
      if (candidate.id == EmptyChatView.recommendedModelId) {
        return candidate;
      }
    }
    return const ModelItem(
      id: EmptyChatView.recommendedModelId,
      name: EmptyChatView.fallbackRecommendedDisplayName,
      description: '',
      sizeBytes: EmptyChatView.fallbackRecommendedBytes,
      capabilities: ModelModalityCapabilities(
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsTools: true,
      ),
    );
  }

  Widget _buildSetupAction(
    BuildContext context,
    ThemeData theme,
    ModelManagerState modelState,
    HfBrowserDownloadState? hfDownloadState,
    ffi_bridge.HardwareProbeResult? probe,
    ModelFitnessEvaluator fitnessEvaluator,
  ) {
    final bool waitingForWebFitnessBridge = kIsWeb &&
        identical(fitnessEvaluator, evaluateModelFitness) &&
        !isCatalogueFitnessBridgeReady;
    if (waitingForWebFitnessBridge && !_webFitnessHydrationScheduled) {
      _webFitnessHydrationScheduled = true;
      unawaited(
        RustMarkdownBridge.ensureWebBridgeLoaded().whenComplete(() {
          _webFitnessHydrationScheduled = false;
          if (mounted) {
            setState(() {});
          }
        }),
      );
    }

    final ModelManagerNotifier modelNotifier =
        ref.read(modelManagerProvider.notifier);
    final int queuedCount = ref.watch(
      turnQueueProvider.select((s) => s.items.length),
    );

    final ModelItem? activeTransferModel = modelState.models
        .where(
          (ModelItem m) =>
              m.isDownloading || m.isRepacking || m.isDownloadPaused,
        )
        .firstOrNull;
    if (activeTransferModel != null) {
      return _buildActiveTransferSetupCard(
        modelNotifier: modelNotifier,
        effectiveModel: activeTransferModel,
        isPaused: activeTransferModel.isDownloadPaused,
        queuedCount: queuedCount,
      );
    }
    if (kIsWeb && (hfDownloadState?.isDownloading ?? false)) {
      final HfBrowserDownloadState dl = hfDownloadState!;
      final int knownTotalBytes = dl.totalBytes > 0
          ? dl.totalBytes
          : (KnownHubAliases.tryResolve(dl.repoId)?.weightBytes ?? 0);
      return Column(
        key: const Key(ToolActionConstants.emptyChatModelSetupCardKey),
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          DownloadProgressCard(
            key: const Key('empty_chat_active_download_card'),
            title: dl.repoId,
            progress: DownloadProgress_Downloading(
              doneBytes: BigInt.from(dl.doneBytes),
              totalBytes: BigInt.from(knownTotalBytes),
              bytesPerS: dl.bytesPerSec,
            ),
            onOpenSettings: () =>
                ref.read(routerProvider.notifier).openModels(),
            onCancel: () =>
                ref.read(hfBrowserDownloadProvider.notifier).cancelDownload(),
          ),
          if (queuedCount > 0)
            const SizedBox.shrink(key: Key('empty_chat_queued_turns_badge')),
        ],
      );
    }

    final List<ModelFitnessDto> rankedFitness = waitingForWebFitnessBridge
        ? const <ModelFitnessDto>[]
        : EmptyChatView.evaluateCatalogueFitness(
            modelState,
            probe: probe,
            availableMemoryBytes: widget.availableMemoryBytesOverride,
            evaluator: fitnessEvaluator,
          );
    final ModelItem targetModel = waitingForWebFitnessBridge
        ? _resolvePreHydrationRecommendedModel(modelState)
        : EmptyChatView.resolveRecommendedModel(
            modelState,
            probe: probe,
            availableMemoryBytes: widget.availableMemoryBytesOverride,
            evaluator: fitnessEvaluator,
            precomputedFitness: rankedFitness,
          );

    return _buildIdleSetupCard(
      theme: theme,
      modelNotifier: modelNotifier,
      targetModel: targetModel,
      rankedFitness: rankedFitness,
      queuedCount: queuedCount,
      hfDownloadState: hfDownloadState,
      errorMessage: modelState.errorMessage,
    );
  }

  Widget _buildActiveTransferSetupCard({
    required ModelManagerNotifier modelNotifier,
    required ModelItem effectiveModel,
    required bool isPaused,
    required int queuedCount,
  }) {
    final int fallbackTotalBytes = effectiveModel.sizeBytes > 0
        ? effectiveModel.sizeBytes
        : (KnownHubAliases.tryResolve(effectiveModel.id)?.weightBytes ?? 0);
    return Column(
      key: const Key(ToolActionConstants.emptyChatModelSetupCardKey),
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (effectiveModel.isRepacking &&
            effectiveModel.progress is DownloadProgress_Repacking)
          RepackProgressCard(
            progress: effectiveModel.progress! as DownloadProgress_Repacking,
          )
        else
          DownloadProgressCard(
            key: const Key('empty_chat_active_download_card'),
            title: effectiveModel.name,
            progress: switch (effectiveModel.progress) {
              final DownloadProgress_Downloading dl when isPaused =>
                DownloadProgress_Downloading(
                  doneBytes: dl.doneBytes,
                  totalBytes: dl.totalBytes > BigInt.zero
                      ? dl.totalBytes
                      : BigInt.from(fallbackTotalBytes),
                  bytesPerS: 0.0,
                ),
              final DownloadProgress_Downloading dl =>
                dl.totalBytes > BigInt.zero
                    ? dl
                    : DownloadProgress_Downloading(
                        doneBytes: dl.doneBytes,
                        totalBytes: BigInt.from(fallbackTotalBytes),
                        bytesPerS: dl.bytesPerS,
                        etaSecs: dl.etaSecs,
                      ),
              final DownloadProgress_Verifying v =>
                DownloadProgress_Downloading(
                  doneBytes: v.bytesDone,
                  totalBytes: v.bytesTotal > BigInt.zero
                      ? v.bytesTotal
                      : BigInt.from(fallbackTotalBytes),
                  bytesPerS: 0.0,
                ),
              _ => DownloadProgress_Downloading(
                  doneBytes: BigInt.zero,
                  totalBytes: BigInt.from(fallbackTotalBytes),
                  bytesPerS: 0.0,
                ),
            },
            onOpenSettings: () =>
                ref.read(routerProvider.notifier).openModels(),
            onPause: effectiveModel.isDownloading
                ? () => modelNotifier.pauseDownload(effectiveModel.id)
                : null,
            onResume: isPaused
                ? () => modelNotifier.downloadModel(effectiveModel.id)
                : null,
            onCancel: () => modelNotifier.cancelDownload(effectiveModel.id),
          ),
        if (queuedCount > 0)
          const SizedBox.shrink(key: Key('empty_chat_queued_turns_badge')),
      ],
    );
  }

  Widget _buildIdleSetupCard({
    required ThemeData theme,
    required ModelManagerNotifier modelNotifier,
    required ModelItem targetModel,
    required List<ModelFitnessDto> rankedFitness,
    required int queuedCount,
    required HfBrowserDownloadState? hfDownloadState,
    required String? errorMessage,
  }) {
    final bool showWebVerdict = kIsWeb &&
        hfDownloadState != null &&
        hfDownloadState.shouldShowVerdictBanner;
    final bool isDownloadAllowed =
        !kIsWeb || (hfDownloadState?.isEffectivelyRunnable ?? true);
    final String? cleanError = (!showWebVerdict &&
            errorMessage != null &&
            errorMessage.trim().isNotEmpty)
        ? HfBrowserDownloadCard.sanitizeBrowserStorageLabel(errorMessage.trim())
        : null;
    final ModelFitnessDto? targetFitness = rankedFitness
        .where((ModelFitnessDto f) => f.modelId == targetModel.id)
        .firstOrNull;
    final ModelFitVerdict targetVerdict =
        targetFitness?.verdict ?? ModelFitVerdict.fit;
    final String sizeText = targetModel.sizeBytes > 0
        ? FormattingUtils.formatBytes(targetModel.sizeBytes)
        : '';
    final String? fitWarning = switch (targetVerdict) {
      ModelFitVerdict.tight => 'Streams from disk',
      ModelFitVerdict.oom => 'Exceeds RAM',
      ModelFitVerdict.fit => null,
    };
    final String metaLabel = switch ((sizeText.isNotEmpty, fitWarning)) {
      (true, final String warn) => '$sizeText · $warn',
      (true, null) => sizeText,
      (false, final String warn) => warn,
      (false, null) => '',
    };
    final Color captionColor = theme.colorScheme.onSurfaceVariant;
    final Color linkColor = theme.colorScheme.primary;
    final TextStyle? captionStyle = theme.textTheme.labelSmall?.copyWith(
      color: captionColor,
      fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
    );
    final TextStyle? linkStyle = theme.textTheme.labelSmall?.copyWith(
      color: linkColor,
      fontWeight: FontWeight.w600,
    );

    return Column(
      key: const Key(ToolActionConstants.emptyChatModelSetupCardKey),
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (queuedCount > 0)
          const SizedBox.shrink(key: Key('empty_chat_queued_turns_badge')),
        if (showWebVerdict) ...<Widget>[
          BrowserVerdictBanner(
            state: hfDownloadState,
            onAllowBestEffortStorage: () => ref
                .read(hfBrowserDownloadProvider.notifier)
                .setAllowBestEffortStorage(true),
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
        ],
        FilledButton.tonalIcon(
          key: Key(
            '${ToolActionConstants.emptyChatDownloadModelPrefix}${targetModel.id}',
          ),
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.download,
            fallbackIcon: Icons.download_rounded,
            size: LayoutConstants.iconSizeSmall,
            color: theme.colorScheme.onSecondaryContainer,
          ),
          label: Text(
            'Download ${EmptyChatView.formatFriendlyModelName(targetModel.name)}',
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
          ),
          onPressed: isDownloadAllowed
              ? () => modelNotifier.downloadModel(targetModel.id)
              : null,
        ),
        if (cleanError != null) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingTiny),
          Text(
            cleanError,
            key: const Key('empty_chat_download_error_text'),
            textAlign: TextAlign.center,
            maxLines: 3,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.error,
            ),
          ),
        ],
        const SizedBox(height: LayoutConstants.spacingSmall),
        Wrap(
          alignment: WrapAlignment.center,
          crossAxisAlignment: WrapCrossAlignment.center,
          spacing: LayoutConstants.spacingMicro,
          runSpacing: LayoutConstants.spacingMicro,
          children: <Widget>[
            if (metaLabel.isNotEmpty) ...<Widget>[
              Tooltip(
                message: targetFitness?.badgeLabel ?? metaLabel,
                child: Text(
                  metaLabel,
                  key: const Key(
                    ToolActionConstants.emptyChatRecommendedFitBadgeKey,
                  ),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: captionStyle,
                ),
              ),
              Text(
                ToolActionConstants.dotSeparatorWithSpaces,
                style: captionStyle,
              ),
            ] else
              const SizedBox.shrink(
                key: Key(ToolActionConstants.emptyChatRecommendedFitBadgeKey),
              ),
            Semantics(
              button: true,
              label: EmptyChatView.browseHuggingFaceLabel,
              child: InkWell(
                key: const Key(EmptyChatView.openHfHubButtonKey),
                borderRadius:
                    BorderRadius.circular(LayoutConstants.radiusSmall),
                onTap: () => ref
                    .read(routerProvider.notifier)
                    .openModels(browseHuggingFace: true),
                child: Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: LayoutConstants.spacingMicro,
                    vertical: LayoutConstants.spacingMicro,
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      OnboardingSvgIcon(
                        glyph: OnboardingSvgGlyph.huggingFaceHub,
                        fallbackIcon: Icons.cloud_download_outlined,
                        size: LayoutConstants.iconSizeTiny,
                        color: linkColor,
                      ),
                      const SizedBox(width: LayoutConstants.spacingTiny),
                      Text(
                        EmptyChatView.browseHuggingFaceLabel,
                        style: linkStyle,
                      ),
                    ],
                  ),
                ),
              ),
            ),
            Text(
              ToolActionConstants.dotSeparatorWithSpaces,
              style: captionStyle,
            ),
            Semantics(
              button: true,
              label: ToolActionConstants.allModelsAction,
              child: InkWell(
                key:
                    const Key(ToolActionConstants.emptyChatOpenModelsButtonKey),
                borderRadius:
                    BorderRadius.circular(LayoutConstants.radiusSmall),
                onTap: () => ref.read(routerProvider.notifier).openModels(),
                child: Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: LayoutConstants.spacingMicro,
                    vertical: LayoutConstants.spacingMicro,
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      OnboardingSvgIcon(
                        glyph: OnboardingSvgGlyph.modelsCube,
                        fallbackIcon: Icons.view_in_ar_rounded,
                        size: LayoutConstants.iconSizeTiny,
                        color: linkColor,
                      ),
                      const SizedBox(width: LayoutConstants.spacingTiny),
                      Text(
                        ToolActionConstants.allModelsAction,
                        style: linkStyle,
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ],
        ),
      ],
    );
  }
}
