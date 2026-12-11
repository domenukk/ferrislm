import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/benchmark_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../providers/model_benchmark_provider.dart';
import 'widgets/benchmark_completed_scorecard.dart';
import 'widgets/benchmark_live_progress_card.dart';
import 'widgets/benchmark_preset_selector_card.dart';

export 'widgets/benchmark_completed_scorecard.dart';
export 'widgets/benchmark_live_progress_card.dart';
export 'widgets/benchmark_preset_selector_card.dart';

/// Opens the In-App Model Benchmark Studio modal bottom sheet for [modelId] (`L115.B.2`).
Future<void> showModelBenchmarkSheet(
  BuildContext context, {
  required String modelId,
}) {
  return ModalGate.show<void>(
    context: context,
    builder: (BuildContext ctx) {
      final Size screenSize = MediaQuery.sizeOf(ctx);
      final bool isCompact = screenSize.width < LayoutConstants.phoneBreakpoint;
      if (isCompact) {
        return Align(
          alignment: Alignment.bottomCenter,
          child: ConstrainedBox(
            constraints: BoxConstraints(
              maxWidth: screenSize.width,
              maxHeight:
                  screenSize.height * BenchmarkConstants.modalSheetHeightFactor,
            ),
            child: ClipRRect(
              borderRadius: const BorderRadius.vertical(
                top: Radius.circular(LayoutConstants.radiusLarge),
              ),
              child: ModelBenchmarkSheet(modelId: modelId),
            ),
          ),
        );
      }
      return Dialog(
        insetPadding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingLarge,
          vertical: LayoutConstants.spacingXLarge,
        ),
        clipBehavior: Clip.antiAlias,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
        ),
        child: ConstrainedBox(
          constraints: BoxConstraints(
            maxWidth: BenchmarkConstants.dialogMaxWidth,
            maxHeight:
                screenSize.height * BenchmarkConstants.modalSheetHeightFactor,
          ),
          child: ModelBenchmarkSheet(modelId: modelId),
        ),
      );
    },
  );
}

/// In-App Model Benchmark Studio Sheet (`L115.B.2`).
///
/// Coordinates preset workload selectors, live token stream and `tok/s` sparklines,
/// live RAM/VRAM vs budget gauges, error diagnostics banner, and completed Rust hardware
/// scorecard (`Prefill tok/s`, `Decode tok/s`, `TTFT`, `ITL` `p10/p50/p90/MPR`,
/// `GPU Saturation %`, stacked phase breakdown bar, `ResidencyClass`, `StreamMode`,
/// and Markdown/JSON export) with zero frontend math per Golden Rule 22.
class ModelBenchmarkSheet extends ConsumerStatefulWidget {
  final String modelId;

  const ModelBenchmarkSheet({
    super.key,
    required this.modelId,
  });

  @override
  ConsumerState<ModelBenchmarkSheet> createState() =>
      _ModelBenchmarkSheetState();
}

class _ModelBenchmarkSheetState extends ConsumerState<ModelBenchmarkSheet> {
  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) {
        ref.read(modelBenchmarkProvider.notifier).setModelId(widget.modelId);
      }
    });
  }

  Future<void> _copyToClipboard(
    BuildContext context,
    String text,
    String confirmationMessage,
  ) async {
    await Clipboard.setData(ClipboardData(text: text));
    if (!context.mounted) return;
    NotificationCoordinator.notifyFromSnackBar(
      context,
      SnackBar(content: Text(confirmationMessage)),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ModelBenchmarkSessionState state = ref.watch(modelBenchmarkProvider);
    final ModelBenchmarkNotifier notifier =
        ref.read(modelBenchmarkProvider.notifier);
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;

    final int effectiveRss = state.liveRssBytes > 0
        ? state.liveRssBytes
        : (state.completedReport?.peakRssBytes ?? 0);
    final int effectiveVram = state.liveVramBytes > 0
        ? state.liveVramBytes
        : (state.completedReport?.peakVramBytes ?? 0);
    final bool isCompleted = state.completedReport != null && !state.isRunning;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final Size viewportSize = MediaQuery.sizeOf(context);
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.phoneBreakpoint ||
                viewportSize.width < LayoutConstants.phoneBreakpoint;

        return CallbackShortcuts(
          bindings: <ShortcutActivator, VoidCallback>{
            const SingleActivator(LogicalKeyboardKey.escape): () =>
                Navigator.of(context).maybePop(),
          },
          child: Focus(
            autofocus: true,
            child: ConstrainedBox(
              constraints: BoxConstraints(
                maxWidth: isCompact
                    ? viewportSize.width
                    : BenchmarkConstants.dialogMaxWidth,
                maxHeight: viewportSize.height *
                    BenchmarkConstants.modalSheetHeightFactor,
              ),
              child: Material(
                key: BenchmarkConstants.sheetKey,
                color: colors.surface,
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: <Widget>[
                    _buildHeaderRow(
                      context: context,
                      theme: theme,
                      colors: colors,
                      state: state,
                      notifier: notifier,
                      isCompact: isCompact,
                    ),
                    Flexible(
                      child: SingleChildScrollView(
                        padding: const EdgeInsets.all(
                          LayoutConstants.spacingMedium,
                        ),
                        child: Column(
                          mainAxisSize: MainAxisSize.min,
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: <Widget>[
                            if (state.errorMessage != null &&
                                state.errorMessage!.isNotEmpty) ...<Widget>[
                              _buildErrorBanner(
                                theme: theme,
                                colors: colors,
                                errorMessage: state.errorMessage!,
                              ),
                              const SizedBox(
                                height: LayoutConstants.spacingMedium,
                              ),
                            ],
                            BenchmarkPresetSelectorCard(
                              selectedPreset: state.selectedPreset,
                              isRunning: state.isRunning,
                              promptTokens: state.promptTokens,
                              decodeTokens: state.decodeTokens,
                              onSelectPreset: notifier.selectPreset,
                            ),
                            const SizedBox(
                              height: LayoutConstants.spacingSmall,
                            ),
                            BenchmarkLiveProgressCard(
                              currentPhaseLabel: state.currentPhaseLabel,
                              isRunning: state.isRunning,
                              isCompleted: isCompleted,
                              completedDecodeTokens:
                                  state.completedDecodeTokens,
                              totalDecodeTokens: state.totalDecodeTokens,
                              instantaneousTokPerSHistory:
                                  state.instantaneousTokPerSHistory,
                              liveTokenStreamPreview:
                                  state.liveTokenStreamPreview,
                              effectiveRssBytes: effectiveRss,
                              rssBudgetBytes: state.rssBudgetBytes,
                              effectiveVramBytes: effectiveVram,
                              vramBudgetBytes: state.vramBudgetBytes,
                            ),
                            if (state.completedReport != null) ...<Widget>[
                              const SizedBox(
                                height: LayoutConstants.spacingSmall,
                              ),
                              BenchmarkCompletedScorecard(
                                report: state.completedReport!,
                                onCopyMarkdown: () => _copyToClipboard(
                                  context,
                                  state.completedReport!.markdownReceipt,
                                  ToolActionConstants
                                      .copiedMarkdownReceiptToast,
                                ),
                                onExportJson: () => _copyToClipboard(
                                  context,
                                  state.completedReport!.jsonReceipt,
                                  ToolActionConstants.copiedJsonReceiptToast,
                                ),
                              ),
                            ],
                          ],
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
      },
    );
  }

  Widget _buildHeaderRow({
    required BuildContext context,
    required ThemeData theme,
    required ColorScheme colors,
    required ModelBenchmarkSessionState state,
    required ModelBenchmarkNotifier notifier,
    required bool isCompact,
  }) {
    final bool canPop = Navigator.of(context).canPop();
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: BenchmarkConstants.headerHorizontalPadding,
        vertical: BenchmarkConstants.headerVerticalPadding,
      ),
      decoration: BoxDecoration(
        color: colors.surface,
        border: Border(
          bottom: BorderSide(
            color: colors.outlineVariant.withValues(
              alpha: BenchmarkConstants.headerDividerAlpha,
            ),
          ),
        ),
      ),
      child: Row(
        children: <Widget>[
          Expanded(
            child: isCompact
                ? Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      Text(
                        ToolActionConstants.benchmarkStudioTitle,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.titleSmall?.copyWith(
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      Text(
                        state.modelId,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.labelSmall?.copyWith(
                          color: colors.onSurfaceVariant,
                          fontFamily: ThemeConstants.monospaceFontFamily,
                          fontFamilyFallback:
                              ThemeConstants.monospaceFontFallback,
                        ),
                      ),
                    ],
                  )
                : Text(
                    '${ToolActionConstants.benchmarkStudioPrefix}${state.modelId}',
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.titleMedium?.copyWith(
                      fontWeight: FontWeight.w700,
                    ),
                  ),
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          if (state.isRunning)
            TextButton.icon(
              key: BenchmarkConstants.cancelButtonKey,
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.cancel,
                fallbackIcon: Icons.stop_circle_outlined,
                size: LayoutConstants.iconSizeSmall,
                color: colors.error,
              ),
              label: Text(
                ToolActionConstants.cancelAction,
                style: TextStyle(color: colors.error),
              ),
              onPressed: () => notifier.cancelBenchmark(),
            )
          else
            FilledButton.icon(
              key: BenchmarkConstants.runButtonKey,
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.gpuSilicon,
                fallbackIcon: Icons.speed,
                size: LayoutConstants.iconSizeSmall,
                color: colors.onPrimary,
              ),
              label: Text(
                isCompact
                    ? ComposerAndCardActionConstants.runAction
                    : ToolActionConstants.runBenchmarkAction,
              ),
              onPressed: () =>
                  notifier.startBenchmark(modelIdOverride: widget.modelId),
            ),
          if (canPop) ...<Widget>[
            const SizedBox(width: LayoutConstants.spacingTiny),
            IconButton(
              key: BenchmarkConstants.closeButtonKey,
              tooltip: BenchmarkConstants.closeTooltip,
              visualDensity: VisualDensity.compact,
              icon: const Icon(Icons.close_rounded),
              onPressed: () => Navigator.of(context).maybePop(),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildErrorBanner({
    required ThemeData theme,
    required ColorScheme colors,
    required String errorMessage,
  }) {
    return Container(
      key: BenchmarkConstants.errorBannerKey,
      width: double.infinity,
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color: colors.errorContainer.withValues(
          alpha: BenchmarkConstants.errorBannerBgAlpha,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Icon(
            Icons.error_outline_rounded,
            size: LayoutConstants.iconSizeMedium,
            color: colors.error,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              errorMessage,
              style: theme.textTheme.bodySmall?.copyWith(
                color: colors.onSurface,
                fontWeight: FontWeight.w500,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
