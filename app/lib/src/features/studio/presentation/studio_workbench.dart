import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/studio_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/widgets/calm_empty_state_art.dart';
import '../../../core/widgets/ui_search_bar.dart';
import '../../../core/router/app_router.dart';
import '../../../core/router/route_paths.dart';
import '../../chat/providers/chat_provider.dart';
import '../../composer/providers/composer_provider.dart';
import '../../layout/presentation/resize_handle.dart';
import '../../project/presentation/workspace_browser.dart';
import '../../terminal/terminal_pane.dart';
import '../models/artifact.dart';
import '../models/webview_observation_event.dart';
import '../providers/studio_provider.dart';
import 'artifact_renderer.dart';
import 'code_snippet_view.dart';
import 'studio_activity_tab.dart';
import 'studio_header.dart';
import 'studio_preview_tab.dart';
import 'studio_screen.dart' show StudioScreen;
import 'webview_sandbox_bridge.dart';

/// Adaptive desktop split workbench panel replacing DesktopInspector (L27.8, L27.13–L27.15).
class StudioWorkbench extends ConsumerStatefulWidget {
  final ArtifactRecord? artifact;
  final StudioTab? initialTab;
  final List<WebViewObservationEvent>? events;
  final ValueChanged<StudioTab>? onTabChanged;
  final ValueChanged<int>? onVersionSelected;
  final ValueChanged<WebViewObservationEvent>? onObservationEvent;
  final void Function(String repairPrompt)? onTriggerRepair;
  final VoidCallback? onClearLogs;
  final VoidCallback? onClose;
  final WebViewSandboxController? sandboxController;

  const StudioWorkbench({
    super.key,
    this.artifact,
    this.initialTab,
    this.events,
    this.onTabChanged,
    this.onVersionSelected,
    this.onObservationEvent,
    this.onTriggerRepair,
    this.onClearLogs,
    this.onClose,
    this.sandboxController,
  });

  @override
  ConsumerState<StudioWorkbench> createState() => _StudioWorkbenchState();
}

class _StudioWorkbenchState extends ConsumerState<StudioWorkbench> {
  String _searchQuery = '';
  bool _showSearch = false;

  void _handleTriggerRepair(String repairPrompt) {
    final void Function(String repairPrompt)? customHandler =
        widget.onTriggerRepair;
    if (customHandler != null) {
      customHandler(repairPrompt);
      return;
    }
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
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      final StudioNotifier notifier = ref.read(studioProvider.notifier);
      unawaited(notifier.refreshWorkspaceSnapshot());
      if (widget.initialTab != null) {
        notifier.selectTab(widget.initialTab!);
      }
      if (widget.artifact != null &&
          !ref
              .read(studioProvider)
              .artifacts
              .containsKey(widget.artifact!.id)) {
        notifier.upsertArtifact(widget.artifact!);
      }
    });
  }

  void _selectTab(StudioTab tab) {
    widget.onTabChanged?.call(tab);
    ref.read(studioProvider.notifier).selectTab(tab);
  }

  String _resolveActiveCwd(StudioState studio) {
    final String? snapshotCwd = studio.workspaceSnapshot?.activeCwd.trim();
    if (snapshotCwd != null && snapshotCwd.isNotEmpty) {
      return snapshotCwd;
    }
    return StudioConstants.defaultWorkspaceCwd;
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final studio = ref.watch(studioProvider);
    final isDark = theme.brightness == Brightness.dark;

    final studioArt = (widget.artifact != null &&
            studio.artifacts.containsKey(widget.artifact!.id))
        ? studio.artifacts[widget.artifact!.id]
        : null;
    final activeArtifact =
        studioArt ?? widget.artifact ?? studio.activeArtifact;
    final isEmbedded = widget.artifact != null;

    if (!isEmbedded && !studio.isOpen) {
      return const SizedBox.shrink();
    }

    final activeTab = studio.activeTab;
    final activeEvents = widget.events ?? studio.events;
    final String activeCwd = _resolveActiveCwd(studio);

    if (isEmbedded) {
      return activeArtifact != null
          ? _buildActiveArtifactContent(
              theme,
              studio,
              activeArtifact,
              activeTab,
              activeEvents,
            )
          : (activeTab == StudioTab.terminal
              ? UserTerminalPane(
                  sessionId: 'studio_default',
                  cwd: activeCwd,
                  onDiagnosticTap:
                      (DiagnosticSlice slice, StudioTab targetTab) {
                    _selectTab(targetTab);
                  },
                )
              : _buildEmptyFallback(theme, isDark));
    }

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool hasFiniteWidth = constraints.maxWidth.isFinite;
        final bool showResizeHandle =
            !hasFiniteWidth || constraints.maxWidth > 600.0;
        final double effectiveWidth = hasFiniteWidth
            ? (showResizeHandle
                ? studio.splitWidth.clamp(
                    280.0,
                    (constraints.maxWidth - 8.0).clamp(280.0, 800.0),
                  )
                : constraints.maxWidth)
            : studio.splitWidth;

        return Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            if (showResizeHandle)
              ResizeHandle(
                semanticLabel: 'Resize Studio Split Pane',
                onResize: (delta) {
                  ref
                      .read(studioProvider.notifier)
                      .setSplitWidth(studio.splitWidth - delta);
                },
                onReset: () {
                  ref.read(studioProvider.notifier).setSplitWidth(360.0);
                },
              ),
            Container(
              width: effectiveWidth,
              color: theme.colorScheme.surface,
              child: activeArtifact != null
                  ? _buildActiveArtifactContent(
                      theme,
                      studio,
                      activeArtifact,
                      activeTab,
                      activeEvents,
                    )
                  : (activeTab == StudioTab.terminal
                      ? UserTerminalPane(
                          sessionId: 'studio_default',
                          cwd: activeCwd,
                          onDiagnosticTap:
                              (DiagnosticSlice slice, StudioTab targetTab) {
                            _selectTab(targetTab);
                          },
                        )
                      : _buildEmptyFallback(theme, isDark)),
            ),
          ],
        );
      },
    );
  }

  Widget _buildActiveArtifactContent(
    ThemeData theme,
    StudioState studio,
    ArtifactRecord artifact,
    StudioTab activeTab,
    List<WebViewObservationEvent> events,
  ) {
    final q = _searchQuery.trim().toLowerCase();
    final filteredEvents = q.isEmpty
        ? events
        : events
            .where((e) => e.summary.toLowerCase().contains(q))
            .toList(growable: false);
    final allLines = artifact.currentContent.split('\n');
    final filteredLines = q.isEmpty
        ? allLines
        : <String>[
            for (int i = 0; i < allLines.length; i++)
              if (allLines[i].toLowerCase().contains(q))
                '${i + 1}: ${allLines[i]}',
          ];

    return Column(
      children: <Widget>[
        StudioHeader(
          artifact: artifact,
          showTabs: true,
          showCloseButton: true,
          activeTab: activeTab,
          onTabSelected: _selectTab,
          onVersionSelected: widget.onVersionSelected,
          isSearchActive: _showSearch || _searchQuery.isNotEmpty,
          onToggleSearch: () => setState(() {
            _showSearch = !_showSearch;
            if (!_showSearch) {
              _searchQuery = '';
            }
          }),
          onClose: widget.onClose ??
              () => ref.read(studioProvider.notifier).closeStudio(),
        ),
        if (_showSearch || _searchQuery.isNotEmpty)
          Padding(
            padding: const EdgeInsets.fromLTRB(
              LayoutConstants.spacingSmall,
              LayoutConstants.spacingTiny,
              LayoutConstants.spacingSmall,
              LayoutConstants.spacingTiny,
            ),
            child: UiSearchBar(
              searchFieldKey: const Key('studio_workbench_search_field'),
              clearButtonKey: const Key('studio_workbench_search_clear_button'),
              hintText: StringConstants.searchStudioSourcePlaceholder,
              query: _searchQuery,
              matchCount: activeTab == StudioTab.activityConsole
                  ? filteredEvents.length
                  : filteredLines.length,
              totalCount: activeTab == StudioTab.activityConsole
                  ? events.length
                  : allLines.length,
              onQueryChanged: (v) => setState(() => _searchQuery = v),
            ),
          ),
        Expanded(
          child: _buildTabBody(
            theme,
            studio,
            artifact,
            activeTab,
            filteredEvents,
            filteredSourceText:
                q.isEmpty ? artifact.currentContent : filteredLines.join('\n'),
          ),
        ),
      ],
    );
  }

  Widget _buildTabBody(
    ThemeData theme,
    StudioState studio,
    ArtifactRecord artifact,
    StudioTab activeTab,
    List<WebViewObservationEvent> events, {
    required String filteredSourceText,
  }) {
    switch (activeTab) {
      case StudioTab.preview:
        if (artifact.kind == ArtifactKind.interactiveWebApp) {
          return StudioPreviewTab(
            artifact: artifact,
            onObservationEvent: widget.onObservationEvent ??
                (ev) => ref
                    .read(studioProvider.notifier)
                    .recordObservationEvent(ev),
            sandboxController: widget.sandboxController,
          );
        }
        return ArtifactRenderer(
          artifact: artifact,
          isDiffMode: studio.compareDiff,
          baselineVersion: studio.compareOldVersion,
          embeddedInStudio: true,
        );
      case StudioTab.source:
        if (_searchQuery.trim().isEmpty) {
          return CodeSnippetView(
            artifact: artifact,
            isDiffMode: studio.compareDiff,
            baselineVersion: studio.compareOldVersion,
          );
        }
        return Container(
          width: double.infinity,
          padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
          color: theme.colorScheme.surfaceContainerLowest,
          child: SelectableText(
            filteredSourceText.isEmpty
                ? StringConstants.searchNoMatchingItems
                : filteredSourceText,
            style: TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: 13.0,
              color: theme.colorScheme.onSurface,
              height: 1.5,
            ),
          ),
        );
      case StudioTab.activityConsole:
        final String activeCwd = _resolveActiveCwd(studio);
        final bool showActivityConsole = events.isNotEmpty ||
            artifact.kind == ArtifactKind.interactiveWebApp;
        if (!showActivityConsole) {
          return UserTerminalPane(
            sessionId: artifact.id,
            cwd: activeCwd,
            onDiagnosticTap: (DiagnosticSlice slice, StudioTab targetTab) {
              _selectTab(targetTab);
            },
          );
        }
        return LayoutBuilder(
          builder: (BuildContext context, BoxConstraints constraints) {
            final double terminalHeight = constraints.maxHeight.isFinite
                ? math.min(
                    220.0,
                    (constraints.maxHeight * 0.42).clamp(96.0, 220.0),
                  )
                : 220.0;
            return Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: <Widget>[
                Expanded(
                  child: StudioActivityTab(
                    events: events,
                    sourceCode: artifact.currentContent,
                    workspaceSnapshot: studio.workspaceSnapshot,
                    onRefreshSnapshot: () {
                      unawaited(
                        ref
                            .read(studioProvider.notifier)
                            .refreshWorkspaceSnapshot(),
                      );
                    },
                    onTriggerRepair: _handleTriggerRepair,
                    onClearLogs: widget.onClearLogs ??
                        () => ref
                            .read(studioProvider.notifier)
                            .clearObservationEvents(),
                  ),
                ),
                SizedBox(
                  height: terminalHeight,
                  child: UserTerminalPane(
                    sessionId: artifact.id,
                    cwd: activeCwd,
                    onDiagnosticTap:
                        (DiagnosticSlice slice, StudioTab targetTab) {
                      _selectTab(targetTab);
                    },
                  ),
                ),
              ],
            );
          },
        );
      case StudioTab.files:
        return const WorkspaceBrowser();
    }
  }

  Widget _buildEmptyFallback(ThemeData theme, bool isDark) {
    return CalmEmptyStateDeck(
      noteButtonKey: const Key('studio_workbench_empty_new_note_pill'),
      scriptButtonKey: const Key('studio_workbench_empty_new_script_pill'),
      title: StringConstants.studioEmptyBannerTitle,
      subtitle: StringConstants.studioEmptyBannerSubtitle,
      onCreateNote: () => StudioScreen.createStarterNote(ref),
      onCreatePythonScript: () => StudioScreen.createStarterScript(ref),
    );
  }
}
