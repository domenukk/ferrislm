import 'dart:async' show unawaited;

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/studio_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/router/app_router.dart';
import '../../../core/router/route_paths.dart';
import '../../chat/providers/chat_provider.dart';
import '../../composer/providers/composer_provider.dart';
import '../../project/presentation/workspace_browser.dart';
import '../models/artifact.dart';
import '../models/studio_tab.dart';
import '../models/webview_observation_event.dart';
import '../providers/studio_provider.dart';
import 'artifact_renderer.dart';
import 'studio_activity_tab.dart';
import 'studio_header.dart';
import 'studio_preview_tab.dart';

export 'floating_studio_pill.dart';

/// Mobile 3-snap-point adaptive studio bottom sheet.
/// Snap points: 0.45 (Peek), 0.92 (Expanded), 1.0 (Full-Screen).
class AdaptiveStudioSheet extends ConsumerStatefulWidget {
  final ArtifactRecord? artifact;
  final List<WebViewObservationEvent>? events;
  final ValueChanged<WebViewObservationEvent>? onObservationEvent;
  final ValueChanged<String>? onTriggerRepair;
  final VoidCallback? onCloseSheet;

  const AdaptiveStudioSheet({
    super.key,
    this.artifact,
    this.events,
    this.onObservationEvent,
    this.onTriggerRepair,
    this.onCloseSheet,
  });

  @override
  ConsumerState<AdaptiveStudioSheet> createState() =>
      _AdaptiveStudioSheetState();
}

class _AdaptiveStudioSheetState extends ConsumerState<AdaptiveStudioSheet> {
  late final DraggableScrollableController _sheetController;

  void _handleTriggerRepair(String repairPrompt) {
    final ValueChanged<String>? customHandler = widget.onTriggerRepair;
    if (customHandler != null) {
      customHandler(repairPrompt);
      return;
    }
    widget.onCloseSheet?.call();
    final thinking = ref.read(composerProvider).thinkingMode;
    unawaited(
      ref.read(chatProvider.notifier).sendMessage(
            repairPrompt,
            const [],
            thinkingMode: thinking,
          ),
    );
    if (ref.read(routerProvider).currentRoute != AppRoute.chat) {
      ref.read(routerProvider.notifier).openChat();
    }
  }

  @override
  void initState() {
    super.initState();
    _sheetController = DraggableScrollableController();
    _sheetController.addListener(_onSheetExtentChanged);
  }

  @override
  void dispose() {
    _sheetController.removeListener(_onSheetExtentChanged);
    _sheetController.dispose();
    super.dispose();
  }

  void _onSheetExtentChanged() {
    if (!mounted || !_sheetController.isAttached) return;
    final currentExtent = _sheetController.size;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) {
        ref.read(studioProvider.notifier).setSheetSnapPoint(currentExtent);
      }
    });
  }

  void _animateToSnap(double target) {
    ref.read(studioProvider.notifier).setSheetSnapPoint(target);
    ref.read(studioProvider.notifier).setFullScreen(target >= 0.98);
    if (_sheetController.isAttached) {
      _sheetController.animateTo(
        target,
        duration: const Duration(milliseconds: 250),
        curve: Curves.easeOutCubic,
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final studio = ref.watch(studioProvider);
    final isFull = studio.isFullScreen || studio.sheetSnapPoint >= 0.98;
    final artifact = widget.artifact ?? studio.activeArtifact;

    if (artifact == null) {
      return const SizedBox.shrink();
    }

    return AppBackHandler(
      onBack: () {
        ref.read(studioProvider.notifier).closeStudio();
        widget.onCloseSheet?.call();
        return true;
      },
      child: DraggableScrollableSheet(
        key: const Key(StudioConstants.adaptiveSheetKey),
        controller: _sheetController,
        initialChildSize: studio.sheetSnapPoint.clamp(
          StudioConstants.sheetMinChildSize,
          StudioConstants.sheetMaxChildSize,
        ),
        minChildSize: StudioConstants.sheetMinChildSize,
        maxChildSize: StudioConstants.sheetMaxChildSize,
        snap: true,
        snapSizes: StudioConstants.sheetSnapSizes,
        builder: (context, scrollController) {
          return Material(
            elevation: 16.0,
            color: theme.colorScheme.surface,
            borderRadius: isFull
                ? BorderRadius.zero
                : const BorderRadius.vertical(
                    top: Radius.circular(LayoutConstants.radiusLarge),
                  ),
            clipBehavior: Clip.antiAlias,
            child: Stack(
              children: <Widget>[
                Column(
                  children: <Widget>[
                    // Drag Handle Bar (hidden when 100% full screen)
                    if (!isFull) _buildDragHandle(theme),

                    // Header
                    StudioHeader(
                      artifact: artifact,
                      showTabs: isFull,
                      showCloseButton: true,
                      onClose: () {
                        ref.read(studioProvider.notifier).closeStudio();
                        widget.onCloseSheet?.call();
                      },
                    ),

                    // Content Area
                    Expanded(
                      child: _buildActiveTabContent(
                        theme,
                        studio,
                        artifact,
                        scrollController,
                      ),
                    ),

                    // Bottom Navigation Bar (Expanded Mode)
                    if (studio.sheetSnapPoint > 0.60 && !isFull)
                      _buildBottomSegmentedBar(theme, studio),
                  ],
                ),

                // Floating translucent "Exit Full Screen" pill when 100% full
                if (isFull)
                  Positioned(
                    bottom: LayoutConstants.spacingLarge,
                    left: 0.0,
                    right: 0.0,
                    child: Center(
                      child: _buildExitFullScreenPill(theme),
                    ),
                  ),
              ],
            ),
          );
        },
      ),
    );
  }

  Widget _buildDragHandle(ThemeData theme) {
    return Semantics(
      button: true,
      label: StudioConstants.cycleHeightLabel,
      child: InkWell(
        key: const Key(StudioConstants.adaptiveSheetDragHandleKey),
        onTap: () {
          final current = _sheetController.isAttached
              ? _sheetController.size
              : ref.read(studioProvider).sheetSnapPoint;
          if (current < StudioConstants.sheetSnapPeekThreshold) {
            _animateToSnap(StudioConstants.sheetExpandedChildSize);
          } else if (current < StudioConstants.sheetSnapExpandedThreshold) {
            _animateToSnap(StudioConstants.sheetMaxChildSize);
          } else {
            _animateToSnap(StudioConstants.sheetMinChildSize);
          }
        },
        child: Container(
          width: double.infinity,
          padding: const EdgeInsets.symmetric(
            vertical: LayoutConstants.spacingSmall,
          ),
          child: Center(
            child: Container(
              width: StudioConstants.dragHandleWidth,
              height: StudioConstants.dragHandleHeight,
              decoration: BoxDecoration(
                color:
                    theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.4),
                borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildExitFullScreenPill(ThemeData theme) {
    return Material(
      color: Colors.black.withValues(alpha: 0.7),
      borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      child: InkWell(
        key: const Key(StudioConstants.exitFullScreenPillKey),
        onTap: () {
          _animateToSnap(StudioConstants.sheetExpandedChildSize);
          ref.read(studioProvider.notifier).setFullScreen(false);
        },
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        child: const Padding(
          padding: EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingLarge,
            vertical: LayoutConstants.spacingSmall,
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Icon(
                Icons.fullscreen_exit_rounded,
                size: 18.0,
                color: Colors.white,
              ),
              SizedBox(width: LayoutConstants.spacingFine),
              Text(
                StudioConstants.exitFullScreen,
                style: TextStyle(
                  color: Colors.white,
                  fontWeight: FontWeight.w600,
                  fontSize: 13.0,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildActiveTabContent(
    ThemeData theme,
    StudioState studio,
    ArtifactRecord artifact,
    ScrollController scrollController,
  ) {
    final events = widget.events ?? studio.events;

    switch (studio.activeTab) {
      case StudioTab.preview:
        if (artifact.kind == ArtifactKind.interactiveWebApp) {
          return StudioPreviewTab(
            artifact: artifact,
            onObservationEvent: widget.onObservationEvent ??
                (ev) => ref
                    .read(studioProvider.notifier)
                    .recordObservationEvent(ev),
          );
        }
        return ArtifactRenderer(
          artifact: artifact,
          isDiffMode: studio.compareDiff,
          baselineVersion: studio.compareOldVersion,
        );
      case StudioTab.source:
        return Container(
          width: double.infinity,
          padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
          color: theme.colorScheme.surfaceContainerLowest,
          child: SingleChildScrollView(
            controller: scrollController,
            child: SelectableText(
              artifact.currentContent,
              style: TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: 13.0,
                color: theme.colorScheme.onSurface,
                height: 1.5,
              ),
            ),
          ),
        );
      case StudioTab.activityConsole:
        return StudioActivityTab(
          events: events,
          sourceCode: artifact.currentContent,
          onClearLogs: () =>
              ref.read(studioProvider.notifier).clearObservationEvents(),
          onTriggerRepair: _handleTriggerRepair,
        );
      case StudioTab.files:
        return const WorkspaceBrowser();
    }
  }

  Widget _buildBottomSegmentedBar(ThemeData theme, StudioState studio) {
    return LayoutBuilder(
      builder: (context, constraints) {
        final isNarrow = constraints.maxWidth < 480.0;
        return Container(
          padding: EdgeInsets.symmetric(
            horizontal: isNarrow
                ? LayoutConstants.spacingSmall
                : LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingSmall,
          ),
          decoration: BoxDecoration(
            color: theme.colorScheme.surfaceContainerLowest,
            border: Border(
              top: BorderSide(
                color: theme.colorScheme.outlineVariant.withValues(
                  alpha: ThemeConstants.borderOpacitySubtle,
                ),
              ),
            ),
          ),
          child: SegmentedButton<StudioTab>(
            showSelectedIcon: false,
            segments: StudioTab.values.map((tab) {
              return ButtonSegment<StudioTab>(
                value: tab,
                icon: isNarrow ? null : Icon(tab.icon, size: 14.0),
                label: KeyedSubtree(
                  key: Key(StudioConstants.studioTabSegmentKey(tab.name)),
                  child: Text(
                    isNarrow ? tab.shortLabel : tab.displayName,
                    maxLines: 1,
                    softWrap: false,
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
                tooltip: tab.displayName,
              );
            }).toList(),
            selected: <StudioTab>{studio.activeTab},
            onSelectionChanged: (selected) {
              ref.read(studioProvider.notifier).selectTab(selected.first);
            },
            style: const ButtonStyle(
              visualDensity: VisualDensity.compact,
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
            ),
          ),
        );
      },
    );
  }
}
