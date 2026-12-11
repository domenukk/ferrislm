import 'dart:async' show unawaited;

import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/file_preview_workbench_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/markdown/flm_markdown_view.dart';
import '../../../core/router/app_router.dart';
import '../../../core/services/script_runner_service.dart';
import '../../composer/models/line_review_comment.dart';
import '../../composer/providers/composer_provider.dart';
import '../../layout/providers/desktop_layout_provider.dart';
import '../../studio/presentation/webview_sandbox_bridge.dart';
import '../../studio/providers/studio_provider.dart';
import '../../tasks/domain/automation_agent_handoff.dart';
import '../domain/attach_file_to_chat.dart';
import '../domain/script_kind.dart';
import '../models/project_workspace.dart';
import '../providers/project_provider.dart';
import 'execution_console.dart';
import 'file_preview_workbench/file_history_panel.dart';
import 'file_preview_workbench/file_line_comment_sheet.dart';
import 'file_preview_workbench/forward_to_editor_panel.dart';
import 'file_preview_workbench/rich_element_and_editor_widgets.dart';
import 'file_preview_workbench/workbench_toolbar.dart';

export 'file_preview_workbench/file_history_panel.dart'
    show FileHistoryAndInfoPanel;
export 'file_preview_workbench/file_line_comment_sheet.dart'
    show FileLineCommentSheet;
export 'file_preview_workbench/file_revision_diff_sheet.dart'
    show FileRevisionDiffSheet;
export 'file_preview_workbench/forward_to_editor_panel.dart'
    show ExternalEditorTarget;
export 'file_preview_workbench/rich_element_and_editor_widgets.dart'
    show
        FlmAudioWaveformPreviewCard,
        FlmCsvDataPreviewCard,
        FlmInlineImagePreviewCard,
        FlmInteractiveJsonTreeCard,
        FlmRichCodeEditor,
        SyntaxHighlightingTextEditingController,
        isWorkspaceAudioFile,
        isWorkspaceCsvFile,
        isWorkspaceImageFile,
        isWorkspaceJsonFile,
        isWorkspaceWebPreviewableFile;

part 'file_preview_workbench/file_preview_content_view.dart';
part 'file_preview_workbench/file_execution_console_view.dart';

/// Strongly-typed mode for the interactive File Preview & Script Execution Workbench.
enum FilePreviewMode {
  preview(
      wireName: 'preview', label: 'Preview', icon: Icons.visibility_outlined),
  console(wireName: 'run', label: 'Console', icon: Icons.terminal_rounded),
  edit(wireName: 'edit', label: 'Edit', icon: Icons.edit_note_rounded),
  history(wireName: 'history', label: 'History', icon: Icons.history_rounded),
  forward(
      wireName: 'forward',
      label: 'Open in App',
      icon: Icons.open_in_new_rounded);

  final String wireName;
  final String label;
  final IconData icon;

  const FilePreviewMode({
    required this.wireName,
    required this.label,
    required this.icon,
  });
}

/// Left padding width of the line-number gutter in the code preview.
const double kLineNumberGutterWidth =
    FilePreviewWorkbenchConstants.lineNumberGutterWidth;

/// Interactive File Preview, Script Sandbox Runner, Inline Editor, and External App Forwarder.
class FilePreviewWorkbench extends ConsumerStatefulWidget {
  final ProjectFileItem item;
  final FilePreviewMode? forcedMode;
  final ValueChanged<FilePreviewMode>? onModeChanged;
  final VoidCallback? onOpenStudio;
  final VoidCallback? onBackToFiles;
  final VoidCallback? onToggleTerminal;
  final bool initialWordWrap;

  const FilePreviewWorkbench({
    super.key,
    required this.item,
    this.forcedMode,
    this.onModeChanged,
    this.onOpenStudio,
    this.onBackToFiles,
    this.onToggleTerminal,
    this.initialWordWrap = true,
  });

  /// Returns true when [fileName] can be executed by one of the script runners.
  static bool isRunnableScript(String fileName) =>
      isRunnableScriptFileName(fileName);

  @override
  ConsumerState<FilePreviewWorkbench> createState() =>
      _FilePreviewWorkbenchState();
}

class _FilePreviewWorkbenchState extends ConsumerState<FilePreviewWorkbench> {
  late FilePreviewMode _mode;
  late SyntaxHighlightingTextEditingController _editController;
  bool _renderMarkdown = true;
  late bool _wordWrap;

  /// Number of explicit run requests; `0` means the console has not run yet.
  int _runNonce = 0;
  ScriptRunner? _selectedRunner;
  bool _hasExternalEditNotice = false;

  bool _isMarkdownFile(String fileName) {
    final String lower = fileName.toLowerCase();
    return lower.endsWith('.md') ||
        lower.endsWith('.markdown') ||
        lower.endsWith('.mdx');
  }

  @override
  void initState() {
    super.initState();
    _mode = widget.forcedMode ?? FilePreviewMode.preview;
    if (widget.forcedMode == FilePreviewMode.console) {
      _runNonce = 1;
    }
    _wordWrap = widget.initialWordWrap;
    _editController = SyntaxHighlightingTextEditingController(
      text: widget.item.content ?? '',
      filenameOrLang: widget.item.name,
    );
  }

  @override
  void didUpdateWidget(covariant FilePreviewWorkbench oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.item.path != widget.item.path) {
      _editController.filenameOrLang = widget.item.name;
      _editController.value = TextEditingValue(
        text: widget.item.content ?? '',
        selection: const TextSelection.collapsed(offset: 0),
      );
      _runNonce = 0;
      _selectedRunner = null;
      _renderMarkdown = true;
      _hasExternalEditNotice = false;
    } else if (oldWidget.item.content != widget.item.content) {
      if (_mode != FilePreviewMode.edit) {
        _editController.filenameOrLang = widget.item.name;
        _editController.value = TextEditingValue(
          text: widget.item.content ?? '',
          selection: const TextSelection.collapsed(offset: 0),
        );
        _hasExternalEditNotice = false;
      } else if ((widget.item.content ?? '') != _editController.text) {
        _hasExternalEditNotice = true;
      }
    }
    if (widget.forcedMode != null && widget.forcedMode != _mode) {
      _mode = widget.forcedMode!;
      if (_mode == FilePreviewMode.console && _runNonce == 0) {
        _runNonce = 1;
      }
    }
  }

  @override
  void dispose() {
    _editController.dispose();
    super.dispose();
  }

  void _updateWorkbenchState(VoidCallback fn) {
    if (mounted) setState(fn);
  }

  void _setMode(FilePreviewMode next) {
    setState(() {
      _mode = next;
    });
    widget.onModeChanged?.call(next);
  }

  void _runScriptNow() {
    setState(() {
      _runNonce++;
      _mode = FilePreviewMode.console;
    });
    widget.onModeChanged?.call(FilePreviewMode.console);
  }

  void _attachToChat({String? runOutput}) {
    attachWorkspaceFileToChat(
      context: context,
      ref: ref,
      item: widget.item,
      runOutput: runOutput,
    );
  }

  Future<void> _openHtmlLivePreviewInStudio(
    ProjectFileItem item,
    ProjectWorkspace? root,
  ) async {
    final String? rawHtml =
        _mode == FilePreviewMode.edit ? _editController.text : item.content;
    if (rawHtml == null) return;
    final ProjectNotifier projectNotifier = ref.read(projectProvider.notifier);
    final Map<String, String> preloadedAssets =
        await projectNotifier.preloadHtmlRelativeAssets(rawHtml, item.path);
    if (!mounted) return;
    final String bundledHtml = WebviewSandboxDomInspector.bundleRelativeAssets(
      rawHtml,
      item.path,
      resolvePageHtml: (String rel) =>
          preloadedAssets[rel] ??
          projectNotifier.resolveLoadedAssetContent(rel),
    );
    ref.read(studioProvider.notifier).openHtmlLivePreview(
          filePath: item.path,
          fileName: item.name,
          htmlContent: bundledHtml,
          projectId: root?.id ?? 'workspace',
        );
    ref
        .read(desktopLayoutProvider.notifier)
        .selectTab(DesktopWorkbenchTab.studio);
    if (MediaQuery.sizeOf(context).width < LayoutConstants.desktopBreakpoint) {
      ref.read(routerProvider.notifier).openStudio();
    }
  }

  /// Resolves the runner to use for [kind]: the user's pick when it is still
  /// available, otherwise the first available runner, otherwise null.
  ScriptRunner? _effectiveRunner(ScriptKind kind, ScriptRunnerCaps caps) {
    final available = kind.runners
        .where((runner) => runner.availability(caps).available)
        .toList(growable: false);
    if (available.isEmpty) return null;
    final picked = _selectedRunner;
    if (picked != null && available.contains(picked)) return picked;
    return available.first;
  }

  void _automateScriptWithAgent() {
    AutomationAgentHandoff.openInChat(
      context: context,
      ref: ref,
      scriptItem: widget.item,
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final item = widget.item;
    final isRunnable = FilePreviewWorkbench.isRunnableScript(item.name);
    final root = ref.watch(
      projectProvider.select((state) => state.activeProject),
    );

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isTwoRowToolbar = constraints.maxWidth <
            FilePreviewWorkbenchConstants.singleRowToolbarMinWidth;
        final bool compactActions = constraints.maxWidth <
            FilePreviewWorkbenchConstants.expandedRunButtonMinWidth;
        final bool hugContentInPreview = _mode == FilePreviewMode.preview;
        final double horizontalPadding = compactActions
            ? FilePreviewWorkbenchConstants.workbenchCompactHorizontalPadding
            : FilePreviewWorkbenchConstants.workbenchHorizontalPadding;
        return Container(
          padding: EdgeInsets.fromLTRB(
            horizontalPadding,
            FilePreviewWorkbenchConstants.workbenchTopPadding,
            horizontalPadding,
            FilePreviewWorkbenchConstants.workbenchBottomPadding,
          ),
          color: theme.colorScheme.surface,
          alignment: Alignment.topCenter,
          child: Column(
            mainAxisSize:
                hugContentInPreview ? MainAxisSize.min : MainAxisSize.max,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              Container(
                padding: const EdgeInsets.symmetric(
                  horizontal:
                      FilePreviewWorkbenchConstants.toolbarHorizontalPadding,
                  vertical:
                      FilePreviewWorkbenchConstants.toolbarVerticalPadding,
                ),
                decoration: BoxDecoration(
                  color: theme.colorScheme.surfaceContainerLow,
                  borderRadius:
                      BorderRadius.circular(LayoutConstants.radiusMedium),
                ),
                child: _buildUnifiedToolbar(
                  item,
                  root,
                  isRunnable,
                  isMobile: isTwoRowToolbar,
                  compactActions: compactActions,
                ),
              ),
              const SizedBox(
                height: FilePreviewWorkbenchConstants.toolbarContentGap,
              ),
              Flexible(
                fit: hugContentInPreview ? FlexFit.loose : FlexFit.tight,
                child: switch (_mode) {
                  FilePreviewMode.preview => _buildRichPreview(theme, item),
                  FilePreviewMode.console => _buildExecutionConsole(
                      theme,
                      item,
                      root,
                    ),
                  FilePreviewMode.edit =>
                    _buildInlineEditor(context, theme, item),
                  FilePreviewMode.history => FileHistoryAndInfoPanel(
                      item: item,
                      onSwitchToPreview: () =>
                          _setMode(FilePreviewMode.preview),
                    ),
                  FilePreviewMode.forward => ForwardToEditorPanel(
                      item: item,
                      root: root,
                    ),
                },
              ),
            ],
          ),
        );
      },
    );
  }

  Widget _buildUnifiedToolbar(
    ProjectFileItem item,
    ProjectWorkspace? root,
    bool isRunnable, {
    required bool isMobile,
    required bool compactActions,
  }) {
    final onOpenStudio = widget.onOpenStudio;
    final bool isWebPreview = isWorkspaceWebPreviewableFile(item.name);
    final bool showRenderToggle =
        (_isMarkdownFile(item.name) || isWebPreview) &&
            _mode == FilePreviewMode.preview;
    return WorkbenchToolbar<FilePreviewMode>(
      item: item,
      isRunnable: isRunnable,
      isMobile: isMobile,
      compactActions: compactActions,
      selectedMode: _mode,
      modeTabs: <WorkbenchModeTab<FilePreviewMode>>[
        for (final FilePreviewMode m in FilePreviewMode.values)
          if ((m != FilePreviewMode.console || isRunnable || _mode == m) &&
              (m != FilePreviewMode.forward || _mode == m))
            WorkbenchModeTab<FilePreviewMode>(
              mode: m,
              key: FilePreviewWorkbenchConstants.modeTabKey(m.wireName),
              label: m.label,
            ),
      ],
      onModeChanged: _setMode,
      renderToggle: showRenderToggle
          ? WorkbenchRenderToggle(
              rendered: _renderMarkdown,
              renderedLabel: isWebPreview
                  ? FilePreviewWorkbenchConstants.webViewToggleLabel
                  : FilePreviewWorkbenchConstants.renderedToggleLabel,
              onChanged: (bool next) => setState(() => _renderMarkdown = next),
            )
          : null,
      onOpenLivePreview: isWebPreview && item.content != null
          ? () => unawaited(_openHtmlLivePreviewInStudio(item, root))
          : null,
      onRun: isRunnable &&
              _mode != FilePreviewMode.edit &&
              !(_mode == FilePreviewMode.console && _runNonce == 0)
          ? _runScriptNow
          : null,
      onAttachToChat: _attachToChat,
      onBackToFiles: widget.onBackToFiles,
      onToggleTerminal: widget.onToggleTerminal,
      moreActions: <WorkbenchMoreAction, VoidCallback?>{
        WorkbenchMoreAction.commentOnLine: () =>
            FileLineCommentSheet.show(context, item: item),
        if (isRunnable) WorkbenchMoreAction.schedule: _automateScriptWithAgent,
        if (onOpenStudio != null)
          WorkbenchMoreAction.openInStudio: onOpenStudio
        else if (isWebPreview && item.content != null)
          WorkbenchMoreAction.openInStudio: () =>
              unawaited(_openHtmlLivePreviewInStudio(item, root)),
        WorkbenchMoreAction.forward: () => _setMode(FilePreviewMode.forward),
      },
    );
  }

  // ---------------------------------------------------------------------------
  // Preview & Console extensions (delegated to part files:
  // file_preview_content_view.dart and file_execution_console_view.dart)
  // ---------------------------------------------------------------------------

  Widget _buildInlineEditor(
    BuildContext context,
    ThemeData theme,
    ProjectFileItem item,
  ) {
    if (item.content == null) {
      return _buildPreviewUnavailable(theme, item);
    }
    final Widget editor = FlmRichCodeEditor(
      item: item,
      controller: _editController,
      wordWrap: _wordWrap,
      onWordWrapChanged: (bool next) => setState(() => _wordWrap = next),
      onSave: () => _saveEdits(item),
      onSaveAndRun: FilePreviewWorkbench.isRunnableScript(item.name)
          ? () => _saveEdits(item, runAfterSave: true)
          : null,
    );
    if (!_hasExternalEditNotice) {
      return editor;
    }
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        Container(
          key: const Key('file_preview_external_edit_banner'),
          margin: const EdgeInsets.only(bottom: LayoutConstants.spacingSmall),
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingSmall,
          ),
          decoration: BoxDecoration(
            color: theme.colorScheme.secondaryContainer.withValues(alpha: 0.65),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
          ),
          child: Row(
            children: <Widget>[
              Icon(
                Icons.sync_problem_rounded,
                size: 16.0,
                color: theme.colorScheme.onSecondaryContainer,
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                child: Text(
                  'File changed on disk while editing. Reload to view disk changes or keep your unsaved edits.',
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onSecondaryContainer,
                  ),
                ),
              ),
              TextButton(
                onPressed: () {
                  setState(() {
                    _editController.filenameOrLang = item.name;
                    _editController.value = TextEditingValue(
                      text: item.content ?? '',
                      selection: const TextSelection.collapsed(offset: 0),
                    );
                    _hasExternalEditNotice = false;
                  });
                },
                child: const Text('Reload'),
              ),
              TextButton(
                onPressed: () => setState(() => _hasExternalEditNotice = false),
                child: const Text('Keep mine'),
              ),
            ],
          ),
        ),
        Expanded(child: editor),
      ],
    );
  }

  Future<void> _saveEdits(ProjectFileItem item,
      {bool runAfterSave = false}) async {
    final messenger = ScaffoldMessenger.of(context);
    await ref
        .read(projectProvider.notifier)
        .updateFileContent(item.path, _editController.text);
    if (!mounted) return;
    setState(() => _hasExternalEditNotice = false);
    final phase = ref.read(projectProvider).phase;
    final String? failure = switch (phase) {
      WorkspaceReady() || WorkspaceLoading() => null,
      WorkspaceFailed(:final message) =>
        FilePreviewWorkbenchConstants.saveFailedMessage(message),
      WorkspaceUnavailablePhase(:final reason) =>
        FilePreviewWorkbenchConstants.saveFailedMessage(reason.description),
    };
    if (failure != null) {
      NotificationCoordinator.notifyMessenger(
          messenger, SnackBar(content: Text(failure)));
      return;
    }
    if (runAfterSave && phase is WorkspaceReady) _runScriptNow();
  }
}
