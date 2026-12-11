import 'dart:async';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/workspace_browser_constants.dart';
import '../../../core/platform/foldable_posture.dart';
import '../../../core/platform/foldable_split_layout.dart';
import '../../../core/widgets/calm_empty_state_art.dart';
import '../../../core/router/app_router.dart';
import '../../../core/router/route_paths.dart';
import '../../chat/models/chat_state.dart';
import '../../chat/presentation/chat_screen_panels.dart';
import '../../chat/providers/chat_provider.dart';
import '../../composer/models/composer_drop_payload.dart';
import '../../composer/presentation/widgets/external_composer_drop_zone.dart';
import '../../layout/providers/desktop_layout_provider.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../terminal/terminal_pane.dart';
import '../models/project_workspace.dart';
import '../models/workspace_browser_models.dart';
import '../providers/project_provider.dart';
import 'file_preview_workbench.dart';
import 'workspace_add_menu.dart';
import 'workspace_browser_file_actions.dart';
import 'workspace_browser_header.dart';
import 'workspace_directory_list_view.dart';
import 'workspace_file_resolver.dart';
import 'workspace_sidebar_controls.dart';
import 'workspace_terminal_drawer.dart';

export '../../../core/constants/workspace_browser_constants.dart';
export '../models/workspace_browser_models.dart';
export 'workspace_browser_breadcrumbs.dart';
export 'workspace_browser_file_actions.dart';
export 'workspace_browser_header.dart';
export 'workspace_browser_status_views.dart';
export 'workspace_directory_list_view.dart';
export 'workspace_file_list_widgets.dart';
export 'workspace_file_resolver.dart';
export 'workspace_sidebar_controls.dart';
export 'workspace_terminal_drawer.dart';

/// Global Riverpod provider holding the active workspace file path selected from Chat, Reasoning, Tool cards, or File Browser.
final StateProvider<String?> selectedWorkspaceFilePathProvider =
    StateProvider<String?>((Ref ref) => null);

/// Opens [rawDirPath] inside the Right Sidebar Files workbench (on tablet/foldable/desktop `>= 600dp`)
/// or the `/files` route on compact phones (`< 600dp`).
void openWorkspaceDirectoryInWorkbench(
  BuildContext context,
  String rawDirPath,
) {
  String cleaned = rawDirPath.trim();
  if (cleaned.startsWith('@file:')) {
    cleaned = cleaned.substring(6).trim();
  }
  final List<String> rawSegments = cleaned
      .split(RegExp(r'[/\\]'))
      .where((String s) => s.isNotEmpty)
      .toList();
  if (rawSegments.contains('..')) {
    return;
  }
  final String normalizedDir =
      rawSegments.where((String s) => s != '.').join('/');
  try {
    final ProviderContainer container = ProviderScope.containerOf(
      context,
      listen: false,
    );
    container.read(selectedWorkspaceFilePathProvider.notifier).state = null;
    _revealFilesSurface(context, container);
    unawaited(
      container
          .read(projectProvider.notifier)
          .navigateToDirectory(normalizedDir),
    );
  } on Object catch (error, stackTrace) {
    debugPrint(
      'openWorkspaceDirectoryInWorkbench navigation fallback: $error\n$stackTrace',
    );
  }
}

void _revealFilesSurface(BuildContext context, ProviderContainer container) {
  final double width = MediaQuery.sizeOf(context).width;
  if (width >= LayoutConstants.phoneBreakpoint) {
    container
        .read(chatScreenPanelsProvider.notifier)
        .setRightInspectorExplicitlyOpened(true);
    container
        .read(desktopLayoutProvider.notifier)
        .selectTab(DesktopWorkbenchTab.files);
  } else {
    container.read(routerProvider.notifier).navigateTo(AppRoute.files);
  }
}

Future<void> _syncSelectedFilePreviewContent(
  ProviderContainer container,
  String normalizedPath, {
  bool forceReload = false,
}) async {
  final ProjectNotifier notifier = container.read(projectProvider.notifier);
  await notifier.refreshCurrentDirectoryOrRoots();
  final ProjectState projectState = container.read(projectProvider);
  if (projectState.activeProject == null) {
    return;
  }
  final ProjectFileItem? resolved = WorkspaceFileResolver.resolve(
    projectState: projectState,
    notifier: notifier,
    selectedPath: normalizedPath,
  );
  if (resolved != null && (forceReload || resolved.content == null)) {
    await notifier.loadFileContent(resolved.path);
  } else if (forceReload && normalizedPath.isNotEmpty) {
    await notifier.loadFileContent(normalizedPath);
  }
}

/// Opens [rawPath] inside the Workspace File Preview Workbench on Desktop/Tablet/Foldable (Right Sidebar Files tab) and Mobile (`/files` route).
void openWorkspaceFileInWorkbench(BuildContext context, String rawPath) {
  String cleaned = rawPath.trim();
  final bool isShellCommand = cleaned.startsWith(r'$');
  if (isShellCommand) {
    cleaned = cleaned.substring(1).trim();
  }
  if (cleaned.startsWith('@file:')) {
    cleaned = cleaned.substring(6).trim();
  }
  if (!isShellCommand && cleaned.endsWith('/') && cleaned.length > 1) {
    openWorkspaceDirectoryInWorkbench(context, cleaned);
    return;
  }
  if (isShellCommand) {
    for (final String token in cleaned.split(RegExp(r'\s+'))) {
      if (token.contains('.') && !token.startsWith('-')) {
        cleaned = token;
        break;
      }
    }
  }
  final List<String> rawSegments = cleaned
      .split(RegExp(r'[/\\]'))
      .where((String s) => s.isNotEmpty)
      .toList();
  if (rawSegments.contains('..')) {
    return;
  }
  final List<String> segments =
      rawSegments.where((String s) => s != '.').toList();
  if (segments.isEmpty) {
    return;
  }
  final String normalized = segments.join('/');

  try {
    final ProviderContainer container = ProviderScope.containerOf(
      context,
      listen: false,
    );
    container.read(selectedWorkspaceFilePathProvider.notifier).state =
        normalized;
    _revealFilesSurface(context, container);
    unawaited(_syncSelectedFilePreviewContent(container, normalized));
  } on Object catch (error, stackTrace) {
    debugPrint(
      'openWorkspaceFileInWorkbench navigation fallback: $error\n$stackTrace',
    );
  }
}

/// Responsive Sandboxed File Browser with Live Previews, Script Runner, Chat Context Attachment, and External Editor Forwarding.
class WorkspaceBrowser extends ConsumerStatefulWidget {
  const WorkspaceBrowser({
    super.key,
    this.diffCount = 0,
    this.embeddedInInspector = false,
    this.externalTerminalActive = false,
    this.onToggleTerminalOverride,
    this.onOpenDiffs,
    this.onOpenCheckpoints,
    this.onOpenTasks,
    this.onOpenArtifactsGallery,
  });

  final int diffCount;
  final bool embeddedInInspector;
  final bool externalTerminalActive;
  final VoidCallback? onToggleTerminalOverride;
  final VoidCallback? onOpenDiffs;
  final VoidCallback? onOpenCheckpoints;
  final VoidCallback? onOpenTasks;
  final VoidCallback? onOpenArtifactsGallery;

  @override
  ConsumerState<WorkspaceBrowser> createState() => _WorkspaceBrowserState();
}

class _WorkspaceBrowserState extends ConsumerState<WorkspaceBrowser> {
  String? _selectedFilePath;
  FilePreviewMode? _forcedPreviewMode;
  WorkspaceFileCategory _category = WorkspaceFileCategory.all;
  WorkspaceFileSortField _sortField = WorkspaceFileSortField.lastModified;
  bool _sortAscending = false;
  String _searchQuery = '';
  bool _showTerminalDrawer = false;
  double _terminalDrawerHeight = 320.0;
  bool _terminalMaximized = false;
  double? _customSidebarWidth;
  bool _externalDragHovering = false;

  static const double _dropOverlayScrimAlpha = 0.14;
  static const double _dropOverlayCardAlpha = 0.96;
  static const double _dropOverlayIconSize = 22.0;

  bool get _isTerminalHighlighted => widget.onToggleTerminalOverride != null
      ? widget.externalTerminalActive
      : _showTerminalDrawer;

  void _handleToggleTerminal() {
    final VoidCallback? override = widget.onToggleTerminalOverride;
    if (override != null) {
      override();
      return;
    }
    setState(() => _showTerminalDrawer = !_showTerminalDrawer);
  }

  void _selectSortField(WorkspaceFileSortField field) {
    setState(() {
      if (_sortField == field) {
        _sortAscending = !_sortAscending;
      } else {
        _sortField = field;
        _sortAscending = field.defaultAscending;
      }
    });
  }

  void _toggleSortDirection() {
    setState(() => _sortAscending = !_sortAscending);
  }

  @override
  void initState() {
    super.initState();
    _selectedFilePath = ref.read(selectedWorkspaceFilePathProvider);
    if (kIsWeb) {
      final deepLink = WorkspaceDeepLink.fromQuery(Uri.base.queryParameters);
      if (deepLink != null) {
        _selectedFilePath = deepLink.filePath;
        _forcedPreviewMode = deepLink.mode;
      }
    }
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) {
        unawaited(
          ref.read(projectProvider.notifier).refreshCurrentDirectoryOrRoots(),
        );
      }
    });
  }

  @override
  void didUpdateWidget(covariant WorkspaceBrowser oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.diffCount != oldWidget.diffCount) {
      unawaited(
        ref.read(projectProvider.notifier).refreshCurrentDirectoryOrRoots(),
      );
    }
  }

  ProjectFileItem? _resolveSelectedFile(
    ProjectState projectState, {
    bool allowAutoSelectReadme = false,
  }) {
    final String? providerPath = ref.watch(selectedWorkspaceFilePathProvider);
    return WorkspaceFileResolver.resolve(
      projectState: projectState,
      notifier: ref.read(projectProvider.notifier),
      selectedPath: _selectedFilePath ?? providerPath,
      allowAutoSelectReadme: allowAutoSelectReadme,
    );
  }

  List<ProjectFileItem> _filteredFiles(ProjectState projectState) {
    final q = _searchQuery.trim().toLowerCase();
    final List<ProjectFileItem> allDeepFiles =
        ref.read(projectProvider.notifier).allLoadedFileItems;
    final bool useDeep = q.isNotEmpty || _category != WorkspaceFileCategory.all;
    final List<ProjectFileItem> source = useDeep && allDeepFiles.isNotEmpty
        ? allDeepFiles
        : projectState.filesInCurrentDirectory;
    final Iterable<ProjectFileItem> matching = source.where((item) {
      if (!_category.matches(item)) return false;
      if (q.isEmpty) return true;
      return item.name.toLowerCase().contains(q) ||
          item.path.toLowerCase().contains(q) ||
          (item.content ?? '').toLowerCase().contains(q);
    });
    return _sortField.sortList(matching, ascending: _sortAscending);
  }

  void _clearSelectedFile() {
    setState(() => _selectedFilePath = null);
    ref.read(selectedWorkspaceFilePathProvider.notifier).state = null;
  }

  Future<void> _refreshAfterWorkspaceMutation() async {
    final ProjectNotifier notifier = ref.read(projectProvider.notifier);
    await notifier.refreshCurrentDirectoryOrRoots();
    if (!mounted) return;
    final String? activePath =
        _selectedFilePath ?? ref.read(selectedWorkspaceFilePathProvider);
    if (activePath != null && activePath.isNotEmpty) {
      final ProjectFileItem? resolved = WorkspaceFileResolver.resolve(
        projectState: ref.read(projectProvider),
        notifier: notifier,
        selectedPath: activePath,
      );
      await notifier.loadFileContent(resolved?.path ?? activePath);
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final projectState = ref.watch(projectProvider);
    final filtered = _filteredFiles(projectState);

    ref.listen<String?>(selectedWorkspaceFilePathProvider, (prev, next) {
      if (next != _selectedFilePath) {
        setState(() {
          _selectedFilePath = next;
          if (next != null) {
            _forcedPreviewMode = FilePreviewMode.preview;
          }
        });
      }
    });

    ref.listen<int>(
      chatProvider.select((ChatState s) => s.toolsRevision),
      (int? prev, int next) {
        if (prev != null && next != prev) {
          unawaited(_refreshAfterWorkspaceMutation());
        }
      },
    );

    final FoldablePosture posture = resolveEffectiveFoldablePosture(
      context,
      ref.watch(foldablePostureProvider).valueOrNull,
    );
    final MediaQueryData mediaQuery = MediaQuery.of(context);

    final bool canWrite = projectState.activeProject?.writable ?? false;

    return ExternalComposerDropZone(
      onHoverChanged: (bool hovering) {
        if (mounted && _externalDragHovering != hovering) {
          setState(() => _externalDragHovering = hovering);
        }
      },
      onPayloadDropped: _handleExternalDrop,
      child: Material(
        color: theme.colorScheme.surface,
        child: KeyedSubtree(
          key: WorkspaceBrowserConstants.browserKey,
          child: Stack(
            children: <Widget>[
              LayoutBuilder(
                builder: (context, constraints) {
                  final useSplitView =
                      constraints.maxWidth >= LayoutConstants.phoneBreakpoint ||
                          (posture.hasHinge &&
                              constraints.maxWidth >=
                                  LayoutConstants.foldableTwoPaneMinWidth);
                  if (useSplitView) {
                    final double containerGlobalLeft =
                        resolveRightAnchoredGlobalLeft(
                      mediaQuery,
                      constraints.maxWidth,
                    );
                    return _buildDesktopSplitView(
                      theme,
                      projectState,
                      filtered,
                      constraints.maxWidth,
                      posture: posture,
                      containerGlobalLeft: containerGlobalLeft,
                    );
                  }
                  return _buildMobileView(projectState, filtered);
                },
              ),
              if (_externalDragHovering && canWrite)
                _buildExternalDropOverlay(theme),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildExternalDropOverlay(ThemeData theme) {
    return Positioned.fill(
      child: IgnorePointer(
        child: ColoredBox(
          key: WorkspaceBrowserConstants.dropOverlayKey,
          color: theme.colorScheme.primaryContainer
              .withValues(alpha: _dropOverlayScrimAlpha),
          child: Center(
            child: Container(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingXLarge,
                vertical: LayoutConstants.spacingLarge,
              ),
              decoration: BoxDecoration(
                color: theme.colorScheme.surfaceContainerHigh
                    .withValues(alpha: _dropOverlayCardAlpha),
                borderRadius:
                    BorderRadius.circular(LayoutConstants.radiusLarge),
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  OnboardingSvgIcon(
                    glyph: OnboardingSvgGlyph.download,
                    fallbackIcon: Icons.upload_file_outlined,
                    size: _dropOverlayIconSize,
                    color: theme.colorScheme.primary,
                    isHighlighted: true,
                  ),
                  const SizedBox(width: LayoutConstants.spacingMedium),
                  Text(
                    WorkspaceBrowserConstants.dropOverlayMessage,
                    style: theme.textTheme.titleSmall?.copyWith(
                      fontWeight: FontWeight.w600,
                      color: theme.colorScheme.onSurface,
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  void _handleExternalDrop(ComposerDropPayload payload) {
    if (_externalDragHovering && mounted) {
      setState(() => _externalDragHovering = false);
    }
    unawaited(
      WorkspaceBrowserFileActions.importDroppedPayload(
        context: context,
        ref: ref,
        payload: payload,
        onFileCreated: _selectCreatedOrImportedFile,
      ),
    );
  }

  void _selectCreatedOrImportedFile(String fullPath, FilePreviewMode mode) {
    if (!mounted) return;
    setState(() {
      _selectedFilePath = fullPath;
      _forcedPreviewMode = mode;
    });
    ref.read(selectedWorkspaceFilePathProvider.notifier).state = fullPath;
  }

  void _importFilesFromSystem() {
    unawaited(
      WorkspaceBrowserFileActions.importFilesFromSystem(
        context: context,
        ref: ref,
        onFileCreated: _selectCreatedOrImportedFile,
      ),
    );
  }

  Widget _buildMobileView(
    ProjectState projectState,
    List<ProjectFileItem> filtered,
  ) {
    if (_showTerminalDrawer) {
      final String cwdSuffix = projectState.currentDirectoryPath == '/'
          ? ''
          : projectState.currentDirectoryPath;
      return AppBackHandler(
        onBack: () {
          setState(() => _showTerminalDrawer = false);
          return true;
        },
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            WorkspaceBrowserHeader(
              projectState: projectState,
              isMobile: true,
              showTerminalDrawer: _showTerminalDrawer,
              diffCount: widget.diffCount,
              onOpenDiffs: widget.onOpenDiffs,
              onOpenCheckpoints: widget.onOpenCheckpoints,
              onOpenTasks: widget.onOpenTasks,
              onOpenArtifactsGallery: widget.onOpenArtifactsGallery,
              onToggleTerminal: () =>
                  setState(() => _showTerminalDrawer = !_showTerminalDrawer),
              onShowWorkspacesModal: () =>
                  WorkspaceBrowserFileActions.showWorkspacesModal(
                context: context,
                ref: ref,
                projectState: projectState,
                onClearSelection: _clearSelectedFile,
              ),
              onAddAction: _onAddAction,
            ),
            const Divider(height: 1.0),
            Expanded(
              child: UserTerminalPane(
                sessionId: 'workspace_cli_mobile',
                cwd: '/workspace$cwdSuffix',
              ),
            ),
          ],
        ),
      );
    }

    final selectedItem = _resolveSelectedFile(projectState);
    if (selectedItem != null) {
      return AppBackHandler(
        onBack: () {
          _clearSelectedFile();
          return true;
        },
        child: FilePreviewWorkbench(
          item: selectedItem,
          forcedMode: _forcedPreviewMode,
          onModeChanged: (m) => _forcedPreviewMode = m,
          onOpenStudio: () => _openInStudio(selectedItem),
          onBackToFiles: _clearSelectedFile,
          onToggleTerminal: () =>
              setState(() => _showTerminalDrawer = !_showTerminalDrawer),
        ),
      );
    }

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        _buildSidebarControls(projectState, filtered, isMobile: true),
        Expanded(
          child: _buildFileList(projectState, filtered, isMobile: true),
        ),
      ],
    );
  }

  Widget _buildSidebarControls(
    ProjectState projectState,
    List<ProjectFileItem> filtered, {
    required bool isMobile,
  }) {
    final bool useDeep = _searchQuery.trim().isNotEmpty ||
        _category != WorkspaceFileCategory.all;
    final List<ProjectFileItem> allDeepFiles =
        ref.read(projectProvider.notifier).allLoadedFileItems;
    final int totalCount = useDeep && allDeepFiles.isNotEmpty
        ? allDeepFiles.length
        : projectState.filesInCurrentDirectory.length;
    return WorkspaceSidebarControls(
      projectState: projectState,
      filteredFiles: filtered,
      totalCount: totalCount,
      searchQuery: _searchQuery,
      onQueryChanged: (v) => setState(() => _searchQuery = v),
      selectedCategory: _category,
      onCategoryChanged: (cat) => setState(() => _category = cat),
      sortField: _sortField,
      sortAscending: _sortAscending,
      onSortFieldSelected: _selectSortField,
      onToggleSortDirection: _toggleSortDirection,
      onNavigateToDirectory: (path) =>
          ref.read(projectProvider.notifier).navigateToDirectory(path),
      isMobile: isMobile,
      showTerminalDrawer: _isTerminalHighlighted,
      embeddedInInspector: widget.embeddedInInspector,
      diffCount: widget.diffCount,
      onOpenDiffs: widget.onOpenDiffs,
      onOpenCheckpoints: widget.onOpenCheckpoints,
      onOpenTasks: widget.onOpenTasks,
      onOpenArtifactsGallery: widget.onOpenArtifactsGallery,
      onToggleTerminal: _handleToggleTerminal,
      onShowWorkspacesModal: () =>
          WorkspaceBrowserFileActions.showWorkspacesModal(
        context: context,
        ref: ref,
        projectState: projectState,
        onClearSelection: _clearSelectedFile,
      ),
      onAddAction: _onAddAction,
    );
  }

  Widget _buildFileList(
    ProjectState projectState,
    List<ProjectFileItem> files, {
    required bool isMobile,
  }) {
    return WorkspaceDirectoryListView(
      projectState: projectState,
      files: files,
      selectedFilePath: _selectedFilePath,
      isMobile: isMobile,
      searchQuery: _searchQuery,
      isFiltered: _category != WorkspaceFileCategory.all,
      onRetryRoots: () => ref.read(projectProvider.notifier).refreshRoots(),
      onNavigateToDirectory: (path) =>
          ref.read(projectProvider.notifier).navigateToDirectory(path),
      onSelectFile: (item) {
        if (item.isDirectory) {
          ref.read(projectProvider.notifier).navigateToDirectory(item.path);
        } else {
          setState(() {
            _selectedFilePath = item.path;
            _forcedPreviewMode = FilePreviewMode.preview;
          });
          ref.read(selectedWorkspaceFilePathProvider.notifier).state =
              item.path;
        }
      },
      onOpenHistory: (item) {
        setState(() {
          _selectedFilePath = item.path;
          _forcedPreviewMode = FilePreviewMode.history;
        });
        ref.read(selectedWorkspaceFilePathProvider.notifier).state = item.path;
      },
      onRunScript: (item) {
        setState(() {
          _selectedFilePath = item.path;
          _forcedPreviewMode = FilePreviewMode.console;
        });
        ref.read(selectedWorkspaceFilePathProvider.notifier).state = item.path;
      },
      onMenuAction: (action, item) => _handleFileAction(action, item),
      onImportFile: (projectState.activeProject?.writable ?? false)
          ? _importFilesFromSystem
          : null,
    );
  }

  Widget _buildDesktopSplitView(
    ThemeData theme,
    ProjectState projectState,
    List<ProjectFileItem> filtered,
    double totalWidth, {
    required FoldablePosture posture,
    required double containerGlobalLeft,
  }) {
    final selectedItem = _resolveSelectedFile(
      projectState,
      allowAutoSelectReadme: false,
    );
    final LocalHingeSplit? hingeSplit = _customSidebarWidth == null
        ? computeLocalVerticalHingeSplit(
            globalHingeRect: posture.preferredVerticalDivision,
            containerGlobalLeft: containerGlobalLeft,
            containerWidth: totalWidth,
            minLeadingWidth: WorkspaceBrowserConstants.minSidebarWidth,
            minTrailingWidth: LayoutConstants.foldableMinPaneWidth,
            isActiveFold: posture.isBookFolded,
          )
        : null;
    final double defaultSidebar = totalWidth < 900.0
        ? WorkspaceBrowserConstants.compactSplitSidebarWidth
        : WorkspaceBrowserConstants.desktopSidebarWidth;
    final double maxSidebar = (totalWidth - 260.0).clamp(
      WorkspaceBrowserConstants.minSidebarWidth,
      WorkspaceBrowserConstants.maxSidebarWidth,
    );
    final double effectiveSidebarWidth = hingeSplit?.leadingExtent ??
        (_customSidebarWidth ?? defaultSidebar).clamp(
          WorkspaceBrowserConstants.minSidebarWidth,
          maxSidebar,
        );
    final double splitterWidth = hingeSplit != null
        ? hingeSplit.hingeGap.clamp(6.0, totalWidth * 0.2)
        : 6.0;

    final Widget topSplitRow = Row(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        SizedBox(
          key: const Key('workspace_browser_sidebar_pane'),
          width: effectiveSidebarWidth,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              _buildSidebarControls(projectState, filtered, isMobile: false),
              Expanded(
                child: _buildFileList(projectState, filtered, isMobile: false),
              ),
            ],
          ),
        ),
        MouseRegion(
          cursor: SystemMouseCursors.resizeColumn,
          child: GestureDetector(
            key: const Key('workspace_browser_sidebar_splitter'),
            behavior: HitTestBehavior.opaque,
            onHorizontalDragUpdate: (DragUpdateDetails details) {
              if (!details.delta.dx.isFinite) return;
              setState(() {
                _customSidebarWidth =
                    (effectiveSidebarWidth + details.delta.dx).clamp(
                  WorkspaceBrowserConstants.minSidebarWidth,
                  maxSidebar,
                );
              });
            },
            onDoubleTap: () => setState(() => _customSidebarWidth = null),
            child: SizedBox(
              key: hingeSplit != null
                  ? const Key('foldable_workspace_hinge_gap')
                  : null,
              width: splitterWidth,
              child: const Center(child: VerticalDivider(width: 1.0)),
            ),
          ),
        ),
        Expanded(
          child: selectedItem != null
              ? FilePreviewWorkbench(
                  item: selectedItem,
                  forcedMode: _forcedPreviewMode,
                  onModeChanged: (m) => _forcedPreviewMode = m,
                  onOpenStudio: () => _openInStudio(selectedItem),
                  onToggleTerminal: _handleToggleTerminal,
                )
              : KeyedSubtree(
                  key: WorkspaceBrowserConstants.previewEmptyKey,
                  child: CalmEmptyStateDeck(
                    noteButtonKey: const Key(
                      'workspace_browser_empty_new_note_pill',
                    ),
                    scriptButtonKey: const Key(
                      'workspace_browser_empty_new_script_pill',
                    ),
                    importButtonKey:
                        WorkspaceBrowserConstants.emptyImportFileButtonKey,
                    title: WorkspaceBrowserConstants.selectFilePrompt,
                    onCreateNote: () => _createQuickStarterFile(
                      rawName: 'notes.md',
                      initialContent: '# Workspace Notes\n\n',
                    ),
                    onCreatePythonScript: () => _createQuickStarterFile(
                      rawName: 'script.py',
                      initialContent: '#!/usr/bin/env python3\n'
                          '"""Workspace script."""\n\n'
                          'print("Hello from ferrisLM")\n',
                    ),
                    onImportFile:
                        (projectState.activeProject?.writable ?? false)
                            ? _importFilesFromSystem
                            : null,
                    dropHint: (projectState.activeProject?.writable ?? false)
                        ? WorkspaceBrowserConstants.dropFilesHint
                        : null,
                  ),
                ),
        ),
      ],
    );

    return WorkspaceTerminalDrawerLayout(
      currentDirectoryPath: projectState.currentDirectoryPath,
      sessionId: 'workspace_cli',
      showTerminal:
          widget.onToggleTerminalOverride == null && _showTerminalDrawer,
      terminalHeight: _terminalDrawerHeight,
      isMaximized: _terminalMaximized,
      onHeightChanged: (double newH) {
        setState(() {
          _terminalDrawerHeight = newH == _terminalDrawerHeight
              ? WorkspaceBrowserConstants.defaultTerminalHeight
              : newH;
        });
      },
      onToggleMaximize: () =>
          setState(() => _terminalMaximized = !_terminalMaximized),
      onClose: () => setState(() {
        _showTerminalDrawer = false;
        _terminalMaximized = false;
      }),
      child: topSplitRow,
    );
  }

  void _createQuickStarterFile({
    required String rawName,
    required String initialContent,
  }) {
    WorkspaceBrowserFileActions.createSandboxedFile(
      context: context,
      ref: ref,
      rawName: rawName,
      initialContent: initialContent,
      onFileCreated: (String fullPath, FilePreviewMode mode) {
        if (!mounted) return;
        setState(() {
          _selectedFilePath = fullPath;
          _forcedPreviewMode = mode;
        });
        ref.read(selectedWorkspaceFilePathProvider.notifier).state = fullPath;
      },
    );
  }

  void _onAddAction(WorkspaceAddAction action) {
    WorkspaceBrowserFileActions.handleAddAction(
      context: context,
      ref: ref,
      action: action,
      onClearSelection: _clearSelectedFile,
      onFileCreated: (fullPath, mode) {
        if (!mounted) return;
        setState(() {
          _selectedFilePath = fullPath;
          _forcedPreviewMode = mode;
        });
        ref.read(selectedWorkspaceFilePathProvider.notifier).state = fullPath;
      },
    );
  }

  void _openInStudio(ProjectFileItem item) {
    WorkspaceBrowserFileActions.openInStudio(
      context: context,
      ref: ref,
      item: item,
    );
  }

  void _handleFileAction(
    WorkspaceFileMenuAction action,
    ProjectFileItem item,
  ) {
    WorkspaceBrowserFileActions.handleFileAction(
      context: context,
      ref: ref,
      action: action,
      item: item,
      selectedFilePath: _selectedFilePath,
      onClearSelection: _clearSelectedFile,
      onSelectMode: (path, mode) {
        setState(() {
          _selectedFilePath = path;
          _forcedPreviewMode = mode;
        });
        ref.read(selectedWorkspaceFilePathProvider.notifier).state = path;
      },
    );
  }
}
