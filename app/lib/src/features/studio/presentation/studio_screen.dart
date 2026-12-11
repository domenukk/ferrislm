import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/studio_constants.dart';
import '../../../core/platform/foldable_posture.dart';
import '../../../core/platform/foldable_split_layout.dart';
import '../../../core/router/app_router.dart';
import '../../../core/widgets/calm_empty_state_art.dart';
import '../../../core/widgets/ui_search_bar.dart';
import '../../../rust/api/dto.dart' show ExecutionPath;
import '../../../rust/api/workspace_inspect.dart';
import '../../chat/models/chat_state.dart';
import '../../chat/providers/chat_provider.dart';
import '../../composer/providers/composer_provider.dart';
import '../../model/providers/model_manager_provider.dart';
import '../../project/providers/project_provider.dart';
import '../models/artifact_kind.dart';
import '../models/artifact_record.dart';
import '../providers/studio_provider.dart';
import 'studio_workbench.dart';
import 'webview_sandbox_dom_inspector.dart';

/// Top-level Studio & Artifacts screen providing full-viewport access on Phone, Tablet & Desktop.
class StudioScreen extends ConsumerStatefulWidget {
  const StudioScreen({super.key, this.trailingAction});

  /// Extra action appended to the header.
  ///
  /// The docked workbench uses this to offer "Open full screen" from the
  /// header this screen already draws, rather than stacking a second band
  /// above it.
  final Widget? trailingAction;

  /// Label of the starter Markdown note action.
  static const String newNoteLabel = StudioConstants.newNoteLabel;

  /// Label of the starter Python script action.
  static const String newScriptLabel = StudioConstants.newScriptLabel;

  /// Text used in the starter note when the backend has not reported an execution path.
  static const String executionPathUnknownText =
      StudioConstants.executionPathUnknownText;

  /// Formats [ExecutionPath] into a clean user-facing hardware label.
  static String formatExecutionPathLabel(ExecutionPath? path) => switch (path) {
        ExecutionPath.gpuVulkan => 'Vulkan GPU',
        ExecutionPath.webGpu => 'WebGPU',
        ExecutionPath.cpuReference => 'CPU',
        ExecutionPath.remote => 'Remote Server',
        ExecutionPath.mock => 'Mock',
        null => executionPathUnknownText,
      };

  /// Builds the starter note body from the live model manager state.
  @visibleForTesting
  static String starterNoteContent(
    ModelManagerState modelState, {
    StudioSnapshot? workspaceSnapshot,
  }) {
    final String modelLine = modelState.hasActiveModel
        ? <String>[
            '`${modelState.activeModel.name}`',
            if (modelState.activeModel.architecture case final String arch)
              '($arch)',
          ].join(' ')
        : ModelManagerState.noActiveModelName;
    final String executionPath =
        formatExecutionPathLabel(modelState.executionPath);
    final String cwdLine = (workspaceSnapshot != null &&
            workspaceSnapshot.activeCwd.trim().isNotEmpty)
        ? '- **Active Directory**: `${workspaceSnapshot.activeCwd.trim()}`\n'
        : '';
    return '# Workspace Notes\n\n'
        '- **Active Model**: $modelLine\n'
        '- **Execution Path**: $executionPath\n'
        '$cwdLine';
  }

  /// Creates and opens a starter Markdown note artifact in [studioProvider].
  static void createStarterNote(WidgetRef ref) {
    final int now = DateTime.now().millisecondsSinceEpoch;
    ref.read(studioProvider.notifier).openArtifact(
          ArtifactRecord.initial(
            id: 'note_$now',
            title: 'Workspace Notes.md',
            kind: ArtifactKind.document,
            content: starterNoteContent(
              ref.read(modelManagerProvider),
              workspaceSnapshot: ref.read(studioProvider).workspaceSnapshot,
            ),
          ),
        );
  }

  /// Creates and opens a starter Python script artifact in [studioProvider].
  static void createStarterScript(WidgetRef ref) {
    final int now = DateTime.now().millisecondsSinceEpoch;
    final int existingScripts = ref
        .read(studioProvider)
        .artifacts
        .values
        .where(
          (ArtifactRecord a) =>
              a.title.startsWith(StudioConstants.defaultStarterScriptPrefix),
        )
        .length;
    final String title = existingScripts == 0
        ? StudioConstants.defaultStarterScriptFilename
        : '${StudioConstants.defaultStarterScriptPrefix}_${existingScripts + 1}.py';
    ref.read(studioProvider.notifier).openArtifact(
          ArtifactRecord.initial(
            id: 'script_$now',
            title: title,
            kind: ArtifactKind.codeSnippet,
            content: '#!/usr/bin/env python3\n'
                '"""Sandbox workspace automation script."""\n\n'
                'def main() -> None:\n'
                '    print("Hello from ferrisLM Sandbox")\n\n'
                'if __name__ == "__main__":\n'
                '    main()\n',
          ),
        );
  }

  @override
  ConsumerState<StudioScreen> createState() => _StudioScreenState();
}

class _StudioScreenState extends ConsumerState<StudioScreen> {
  String _searchQuery = '';

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) {
        unawaited(ref.read(studioProvider.notifier).refreshWorkspaceSnapshot());
      }
    });
  }

  List<ArtifactRecord> _filteredArtifacts(Map<String, ArtifactRecord> map) {
    final all = map.values.toList(growable: false);
    final q = _searchQuery.trim().toLowerCase();
    if (q.isEmpty) return all;
    return all.where((a) {
      return a.title.toLowerCase().contains(q) ||
          a.kind.displayName.toLowerCase().contains(q) ||
          a.latestContent.toLowerCase().contains(q);
    }).toList(growable: false);
  }

  Future<void> _refreshTrackedHtmlPreviews() async {
    final StudioNotifier studioNotifier = ref.read(studioProvider.notifier);
    final Map<String, String> tracked =
        studioNotifier.htmlSourcePathsByArtifactId;
    if (tracked.isEmpty) return;
    final ProjectNotifier projectNotifier = ref.read(projectProvider.notifier);
    for (final MapEntry<String, String> entry in tracked.entries) {
      if (!mounted) return;
      final String? rawHtml =
          await projectNotifier.readRelativeAssetText(entry.value);
      if (rawHtml == null || !mounted) continue;
      final Map<String, String> preloaded =
          await projectNotifier.preloadHtmlRelativeAssets(rawHtml, entry.value);
      if (!mounted) continue;
      final String bundled = WebviewSandboxDomInspector.bundleRelativeAssets(
        rawHtml,
        entry.value,
        resolvePageHtml: (String rel) =>
            preloaded[rel] ?? projectNotifier.resolveLoadedAssetContent(rel),
      );
      studioNotifier.refreshHtmlLivePreview(
        artifactId: entry.key,
        htmlContent: bundled,
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final StudioState studio = ref.watch(studioProvider);
    ref.listen<int>(
      chatProvider.select((ChatState s) => s.toolsRevision),
      (int? prev, int next) {
        if (prev != null && next != prev) {
          unawaited(_refreshTrackedHtmlPreviews());
        }
      },
    );
    ref.listen<ProjectState>(
      projectProvider,
      (ProjectState? prev, ProjectState next) {
        if (prev != null && prev.currentFiles != next.currentFiles) {
          unawaited(_refreshTrackedHtmlPreviews());
        }
      },
    );
    final List<ArtifactRecord> filteredArtifacts =
        _filteredArtifacts(studio.artifacts);
    final ArtifactRecord? activeArtifact = studio.activeArtifact;
    final FoldablePosture posture = resolveEffectiveFoldablePosture(
      context,
      ref.watch(foldablePostureProvider).valueOrNull,
    );
    final MediaQueryData mediaQuery = MediaQuery.of(context);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final double width =
            constraints.maxWidth.isFinite && constraints.maxWidth > 0
                ? constraints.maxWidth
                : mediaQuery.size.width;
        final bool isPhone = width < LayoutConstants.phoneBreakpoint;
        final bool isFoldableSplit = posture.hasHinge &&
            posture.preferredVerticalDivision != null &&
            width >= LayoutConstants.foldableTwoPaneMinWidth;
        final bool isWide = width >= 840.0 || isFoldableSplit;

        if (activeArtifact != null && studio.isOpen && isWide) {
          final double containerGlobalLeft =
              resolveRightAnchoredGlobalLeft(mediaQuery, width);
          return _buildWideSplitScaffold(
            theme,
            studio,
            filteredArtifacts,
            activeArtifact,
            containerWidth: width,
            containerGlobalLeft: containerGlobalLeft,
            posture: posture,
          );
        }

        if (activeArtifact != null && studio.isOpen && !isWide) {
          return AppBackHandler(
            onBack: () {
              ref.read(studioProvider.notifier).closeStudio();
              return true;
            },
            child: Scaffold(
              body: SafeArea(
                child: StudioWorkbench(
                  artifact: activeArtifact,
                  onTriggerRepair: _dispatchStudioRepair,
                ),
              ),
            ),
          );
        }

        return _buildHubScaffold(
          context,
          studio,
          filteredArtifacts,
          isPhone: isPhone,
          width: width,
        );
      },
    );
  }

  Widget _buildWideSplitScaffold(
    ThemeData theme,
    StudioState studio,
    List<ArtifactRecord> filteredArtifacts,
    ArtifactRecord activeArtifact, {
    required double containerWidth,
    required double containerGlobalLeft,
    required FoldablePosture posture,
  }) {
    final Widget sidebar = DecoratedBox(
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
      ),
      child: Material(
        color: Colors.transparent,
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            _buildWideSidebarHeader(theme),
            Padding(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingSmall,
                vertical: 4.0,
              ),
              child: UiSearchBar(
                searchFieldKey: const Key(
                  StudioConstants.studioArtifactSearchFieldKey,
                ),
                clearButtonKey: const Key(
                  StudioConstants.studioArtifactSearchClearKey,
                ),
                hintText: StudioConstants.compactArtifactSearchPlaceholder,
                query: _searchQuery,
                matchCount: filteredArtifacts.length,
                totalCount: studio.artifacts.length,
                onQueryChanged: (String v) => setState(() => _searchQuery = v),
              ),
            ),
            const SizedBox(height: 4.0),
            Expanded(
              child: _buildWideSidebarList(
                theme,
                filteredArtifacts,
                activeArtifact,
              ),
            ),
          ],
        ),
      ),
    );

    return Scaffold(
      body: FoldableVerticalSplit(
        leftPaneKey: const Key('studio_wide_sidebar_pane'),
        fallbackLeftWidth: StudioConstants.sidebarWidth,
        containerWidth: containerWidth,
        containerGlobalLeft: containerGlobalLeft,
        verticalHingeRect: posture.preferredVerticalDivision,
        isActiveFold: posture.isBookFolded,
        leftChild: sidebar,
        rightChild: StudioWorkbench(
          artifact: activeArtifact,
          onTriggerRepair: _dispatchStudioRepair,
        ),
      ),
    );
  }

  Widget _buildWideSidebarHeader(ThemeData theme) {
    return Container(
      height: StudioConstants.compactHeaderHeight,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
      ),
      child: Row(
        children: <Widget>[
          Expanded(
            child: Text(
              StringConstants.studioHubTitle,
              style: theme.textTheme.titleSmall?.copyWith(
                fontWeight: FontWeight.w700,
              ),
              overflow: TextOverflow.ellipsis,
            ),
          ),
          IconButton(
            key: const Key(StudioConstants.studioNewNoteButtonKey),
            icon: const Icon(
              Icons.description_outlined,
              size: StudioConstants.actionIconSize,
            ),
            tooltip: StudioScreen.newNoteLabel,
            visualDensity: VisualDensity.compact,
            onPressed: () => _openStarterNote(ref),
          ),
          IconButton(
            key: const Key(StudioConstants.studioNewScriptButtonKey),
            icon: const Icon(
              Icons.code_rounded,
              size: StudioConstants.actionIconSize,
            ),
            tooltip: StudioScreen.newScriptLabel,
            visualDensity: VisualDensity.compact,
            onPressed: () => _openStarterScript(ref),
          ),
        ],
      ),
    );
  }

  Widget _buildWideSidebarList(
    ThemeData theme,
    List<ArtifactRecord> filteredArtifacts,
    ArtifactRecord activeArtifact,
  ) {
    return ListView.builder(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: 4.0,
      ),
      itemCount: filteredArtifacts.length,
      itemBuilder: (BuildContext context, int index) {
        final ArtifactRecord item = filteredArtifacts[index];
        final bool isSelected = activeArtifact.id == item.id;
        return Padding(
          padding: const EdgeInsets.only(bottom: 2.0),
          child: ListTile(
            key: Key(StudioConstants.studioArtifactTileKey(item.id)),
            dense: true,
            visualDensity: VisualDensity.compact,
            selected: isSelected,
            selectedTileColor:
                theme.colorScheme.primaryContainer.withValues(alpha: 0.35),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
            ),
            leading: Icon(
              isSelected ? item.kind.selectedIcon : item.kind.icon,
              size: StudioConstants.actionIconSize,
              color: isSelected
                  ? theme.colorScheme.primary
                  : theme.colorScheme.onSurfaceVariant,
            ),
            title: Text(
              item.title,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.bodySmall?.copyWith(
                fontWeight: isSelected ? FontWeight.w700 : FontWeight.w500,
              ),
            ),
            subtitle: Text(
              '${item.kind.displayName} · v${item.currentVersion}',
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: 10.0,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            onTap: () {
              ref.read(studioProvider.notifier).openArtifact(item);
            },
          ),
        );
      },
    );
  }

  Widget _buildHubScaffold(
    BuildContext context,
    StudioState studio,
    List<ArtifactRecord> filteredArtifacts, {
    required bool isPhone,
    required double width,
  }) {
    final bool isDockedInInspector = widget.trailingAction != null;
    final bool hasArtifacts = studio.artifacts.isNotEmpty;
    final bool isWide = width >= 840.0;
    final bool canPopNavigator = Navigator.of(context).canPop();
    final bool canPopRouter = ref.watch(routerProvider).canPop;
    final bool showBackButton =
        !isDockedInInspector && (canPopNavigator || !isWide);
    return Scaffold(
      appBar: AppBar(
        automaticallyImplyLeading: !isDockedInInspector,
        titleSpacing:
            isDockedInInspector ? LayoutConstants.spacingMedium : null,
        leading: showBackButton
            ? IconButton(
                key: const Key(StudioConstants.studioBackButtonKey),
                tooltip: 'Back',
                icon: const Icon(Icons.arrow_back_rounded),
                onPressed: () {
                  if (canPopNavigator) {
                    Navigator.of(context).pop();
                  } else if (canPopRouter) {
                    ref.read(routerProvider.notifier).pop();
                  } else {
                    ref.read(routerProvider.notifier).openChat();
                  }
                },
              )
            : null,
        title: Text(
          StringConstants.studioHubTitle,
          style: isDockedInInspector
              ? Theme.of(context).textTheme.titleSmall?.copyWith(
                    fontWeight: FontWeight.w700,
                  )
              : null,
        ),
        actions: <Widget>[
          if (hasArtifacts) ...<Widget>[
            _StudioAction(
              key: const Key(StudioConstants.studioNewNoteButtonKey),
              label: CalmEmptyStateDeck.defaultNotePillLabel,
              icon: Icons.description_outlined,
              iconOnly: isPhone,
              onPressed: () => _openStarterNote(ref),
            ),
            const SizedBox(width: LayoutConstants.spacingTiny),
            _StudioAction(
              key: const Key(StudioConstants.studioNewScriptButtonKey),
              label: CalmEmptyStateDeck.defaultScriptPillLabel,
              icon: Icons.code_rounded,
              iconOnly: isPhone,
              onPressed: () => _openStarterScript(ref),
            ),
            const SizedBox(width: LayoutConstants.spacingTiny),
          ],
          if (widget.trailingAction case final Widget action) ...<Widget>[
            action,
            const SizedBox(width: LayoutConstants.spacingTiny),
          ],
        ],
      ),
      body: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Padding(
            padding: const EdgeInsets.fromLTRB(
              LayoutConstants.spacingMedium,
              LayoutConstants.spacingSmall,
              LayoutConstants.spacingMedium,
              LayoutConstants.spacingTiny,
            ),
            child: UiSearchBar(
              searchFieldKey: const Key(
                StudioConstants.studioArtifactSearchFieldKey,
              ),
              clearButtonKey: const Key(
                StudioConstants.studioArtifactSearchClearKey,
              ),
              hintText: StudioConstants.compactArtifactSearchPlaceholder,
              query: _searchQuery,
              matchCount: filteredArtifacts.length,
              totalCount: studio.artifacts.length,
              onQueryChanged: (String v) => setState(() => _searchQuery = v),
            ),
          ),
          if (filteredArtifacts.isNotEmpty)
            SizedBox(
              height: 44.0,
              child: ListView.separated(
                scrollDirection: Axis.horizontal,
                padding: const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.spacingMedium,
                ),
                itemCount: filteredArtifacts.length,
                separatorBuilder: (_, __) =>
                    const SizedBox(width: LayoutConstants.spacingSmall),
                itemBuilder: (BuildContext context, int index) {
                  final ArtifactRecord item = filteredArtifacts[index];
                  final bool isSelected = studio.activeArtifact?.id == item.id;
                  return ActionChip(
                    key: Key(
                      StudioConstants.studioArtifactActionChipKey(item.id),
                    ),
                    avatar: Icon(
                      isSelected ? item.kind.selectedIcon : item.kind.icon,
                      size: 15.0,
                      color: isSelected
                          ? Theme.of(context).colorScheme.primary
                          : Theme.of(context).colorScheme.onSurfaceVariant,
                    ),
                    label: Text('${item.title} (${item.kind.displayName})'),
                    onPressed: () {
                      ref.read(studioProvider.notifier).openArtifact(item);
                    },
                  );
                },
              ),
            ),
          Expanded(
            child: filteredArtifacts.isNotEmpty
                ? StudioWorkbench(
                    artifact: studio.activeArtifact ?? filteredArtifacts.first,
                    onTriggerRepair: _dispatchStudioRepair,
                  )
                : _buildHubEmptyState(context),
          ),
        ],
      ),
    );
  }

  Widget _buildHubEmptyState(BuildContext context) {
    return KeyedSubtree(
      key: const Key(StudioConstants.studioEmptyStateKey),
      child: CalmEmptyStateDeck(
        noteButtonKey: const Key(StudioConstants.studioNewNoteButtonKey),
        scriptButtonKey: const Key(StudioConstants.studioNewScriptButtonKey),
        title: StudioConstants.studioEmptyTitle,
        subtitle: StudioConstants.studioEmptySubtitle,
        onCreateNote: () => StudioScreen.createStarterNote(ref),
        onCreatePythonScript: () => StudioScreen.createStarterScript(ref),
      ),
    );
  }

  void _dispatchStudioRepair(String repairPrompt) {
    final thinking = ref.read(composerProvider).thinkingMode;
    unawaited(
      ref.read(chatProvider.notifier).sendMessage(
            repairPrompt,
            const [],
            thinkingMode: thinking,
          ),
    );
    ref.read(routerProvider.notifier).openChat();
  }

  void _openStarterNote(WidgetRef ref) => StudioScreen.createStarterNote(ref);

  void _openStarterScript(WidgetRef ref) =>
      StudioScreen.createStarterScript(ref);
}

/// AppBar action that collapses to an icon with a tooltip on phone widths.
class _StudioAction extends StatelessWidget {
  final String label;
  final IconData icon;
  final bool iconOnly;
  final VoidCallback onPressed;

  const _StudioAction({
    super.key,
    required this.label,
    required this.icon,
    required this.iconOnly,
    required this.onPressed,
  });

  @override
  Widget build(BuildContext context) {
    if (iconOnly) {
      return IconButton(
        tooltip: label,
        visualDensity: VisualDensity.compact,
        padding: EdgeInsets.zero,
        constraints: const BoxConstraints.tightFor(width: 28.0, height: 28.0),
        icon: Icon(icon, size: LayoutConstants.iconSizeSmall),
        onPressed: onPressed,
      );
    }
    return TextButton.icon(
      icon: Icon(icon, size: LayoutConstants.iconSizeSmall),
      label: Text(label),
      onPressed: onPressed,
    );
  }
}
