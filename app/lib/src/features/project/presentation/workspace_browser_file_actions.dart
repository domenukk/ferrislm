import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart' show Uint8List, debugPrint, immutable;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/workspace_browser_constants.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../../core/router/app_router.dart';
import '../../../core/services/native_file_dialog_service.dart';
import '../../../core/services/workspace_service.dart' show WorkspaceRootKind;
import '../../../core/utils/file_ingestion_helper.dart';
import '../../composer/models/composer_drop_payload.dart';
import '../../composer/models/trajectory_ref.dart';
import '../../layout/providers/desktop_layout_provider.dart';
import '../../settings/ssh_keys_settings_sheet.dart';
import '../../settings/state_export_import_modal.dart';
import '../../studio/models/artifact_kind.dart';
import '../../studio/models/artifact_record.dart';
import '../../studio/providers/studio_provider.dart';
import '../../tasks/domain/automation_agent_handoff.dart';
import '../domain/attach_file_to_chat.dart';
import '../domain/webpage_markdown_extractor.dart';
import '../models/project_workspace.dart';
import '../models/workspace_browser_models.dart';
import '../providers/project_provider.dart';
import 'file_preview_workbench.dart';
import 'workspace_add_menu.dart';
import 'workspace_browser.dart' show selectedWorkspaceFilePathProvider;
import 'workspace_browser_dialogs.dart';

/// A system-picked or externally dropped file payload ready for workspace import.
@immutable
class PickedWorkspaceFile {
  final String name;
  final Uint8List bytes;
  final String? mimeType;

  const PickedWorkspaceFile({
    required this.name,
    required this.bytes,
    this.mimeType,
  });
}

/// Platform-agnostic picker for importing local files into the active workspace.
abstract interface class WorkspaceSystemFilePicker {
  /// Opens the platform file chooser and returns selected files (empty on cancel).
  Future<List<PickedWorkspaceFile>> pickFiles();
}

/// Default [WorkspaceSystemFilePicker] backed by `FilePicker.pickFiles` across Desktop, Mobile, and Web.
final class PlatformWorkspaceSystemFilePicker
    implements WorkspaceSystemFilePicker {
  const PlatformWorkspaceSystemFilePicker();

  @override
  Future<List<PickedWorkspaceFile>> pickFiles() async {
    final List<PickedPlatformFile> picked =
        await NativeFileDialogService.pickFiles(
      dialogTitle: WorkspaceBrowserConstants.importFilesDialogTitle,
    );
    if (picked.isEmpty) {
      return const <PickedWorkspaceFile>[];
    }
    final List<PickedWorkspaceFile> results = <PickedWorkspaceFile>[];
    for (final PickedPlatformFile file in picked) {
      final Uint8List bytes = await file.readAsBytes();
      results.add(
        PickedWorkspaceFile(
          name: file.name,
          bytes: bytes,
        ),
      );
    }
    return results;
  }
}

/// Provider exposing [WorkspaceSystemFilePicker]; tests override with an in-memory fake.
final Provider<WorkspaceSystemFilePicker> workspaceSystemFilePickerProvider =
    Provider<WorkspaceSystemFilePicker>(
  (Ref _) => const PlatformWorkspaceSystemFilePicker(),
);

/// Helper handling workspace file manipulation, action dispatch, creation, fetching, and studio transitions.
abstract final class WorkspaceBrowserFileActions {
  /// Infers the matching [ArtifactKind] from a file name extension or keyword.
  static ArtifactKind inferArtifactKind(String name) =>
      switch (name.toLowerCase()) {
        final s when s.contains('flashcard') || s.contains('deck') =>
          ArtifactKind.studyDeck,
        final s when s.endsWith('.html') || s.endsWith('.js') =>
          ArtifactKind.interactiveWebApp,
        final s when s.endsWith('.csv') || s.endsWith('.json') =>
          ArtifactKind.dataSheet,
        final s
            when s.endsWith('.svg') ||
                s.endsWith('.png') ||
                s.endsWith('.mmd') ||
                s.endsWith('.mermaid') =>
          ArtifactKind.visualDiagram,
        final s when const ['.py', '.rs', '.wgsl', '.dart'].any(s.endsWith) =>
          ArtifactKind.codeSnippet,
        _ => ArtifactKind.document,
      };

  /// Attaches [item] to the active Chat composer prompt.
  static void attachToChat({
    required BuildContext context,
    required WidgetRef ref,
    required ProjectFileItem item,
  }) {
    attachWorkspaceFileToChat(context: context, ref: ref, item: item);
  }

  /// Toggles the pinned status of [item] in the active workspace project.
  static void togglePin({
    required WidgetRef ref,
    required ProjectFileItem item,
  }) {
    final notifier = ref.read(projectProvider.notifier);
    if (item.isPinned) {
      notifier.unpinDocument(item.path);
    } else {
      final contentBytes = utf8.encode(item.content ?? '');
      final effectiveSizeBytes =
          contentBytes.isNotEmpty ? contentBytes.length : item.sizeBytes;
      final contentHash = computeWorkspaceFileSha256(item);
      final doc = PinnedDoc(
        id: 'pin_${DateTime.now().millisecondsSinceEpoch}',
        path: item.path,
        name: item.name,
        mimeType: item.mimeType,
        sizeBytes: effectiveSizeBytes,
        contentHash: contentHash,
        pinnedAtMs: DateTime.now().millisecondsSinceEpoch,
      );
      notifier.pinDocument(doc);
    }
  }

  /// Opens [item] in the Studio Workbench for live rendering and editing.
  static void openInStudio({
    required BuildContext context,
    required WidgetRef ref,
    required ProjectFileItem item,
  }) {
    final content = item.content;
    if (content == null) {
      final reason = item.previewUnavailableReason ??
          FilePreviewUnavailableReason.notLoaded;
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text(
            WorkspaceBrowserConstants.cannotOpenInStudio(
              item.name,
              reason.description,
            ),
          ),
        ),
      );
      return;
    }
    final artifact = ArtifactRecord.initial(
      id: 'art_${item.path.hashCode}',
      title: item.name,
      kind: inferArtifactKind(item.name),
      content: content,
    );
    ref.read(studioProvider.notifier).openArtifact(artifact, snapPoint: 0.92);
    ref
        .read(desktopLayoutProvider.notifier)
        .selectTab(DesktopWorkbenchTab.studio);
    if (MediaQuery.sizeOf(context).width < LayoutConstants.desktopBreakpoint) {
      ref.read(routerProvider.notifier).openStudio();
    }
  }

  /// Validates that [rawName] is a single file or folder name without path traversal or separators.
  static bool isValidSingleEntryName(String rawName) {
    final String name = rawName.trim();
    if (name.isEmpty || name == '.' || name == '..') {
      return false;
    }
    if (name.contains('/') || name.contains(r'\') || name.contains('..')) {
      return false;
    }
    return true;
  }

  /// Creates a new sandboxed file in the current workspace directory.
  static Future<void> createSandboxedFile({
    required BuildContext context,
    required WidgetRef ref,
    required String rawName,
    required void Function(String fullPath, FilePreviewMode mode) onFileCreated,
    String? initialContent,
  }) async {
    final name = rawName.trim();
    if (!isValidSingleEntryName(name)) return;
    final projectState = ref.read(projectProvider);
    final currentDir = projectState.currentDirectoryPath.trim();
    final cleanDir = currentDir.replaceAll(RegExp(r'^/+|/+$'), '');
    final fullPath = cleanDir.isEmpty ? name : '$cleanDir/$name';
    final content = initialContent ?? '';
    final newItem = ProjectFileItem(
      path: fullPath,
      name: name,
      isDirectory: false,
      sizeBytes: utf8.encode(content).length,
      modifiedAtMs: DateTime.now().millisecondsSinceEpoch,
      isModifiedByAi: false,
      content: content,
    );
    await ref.read(projectProvider.notifier).addFile(newItem);
    final mode =
        content.isNotEmpty ? FilePreviewMode.preview : FilePreviewMode.edit;
    onFileCreated(fullPath, mode);
  }

  /// Creates a new directory in the current workspace directory after validating [rawName].
  static Future<void> createDirectory({
    required WidgetRef ref,
    required String rawName,
  }) async {
    final String name = rawName.trim();
    if (!isValidSingleEntryName(name)) return;
    await ref.read(projectProvider.notifier).createDirectory(name);
  }

  /// Fetches a remote URL using Wget/HTTP transport and extracts reader-mode Markdown.
  static Future<void> addFetchedUrlMarkdownFile({
    required BuildContext context,
    required WidgetRef ref,
    required String rawUrl,
    required void Function(String fullPath, FilePreviewMode mode) onFileCreated,
  }) async {
    final url = rawUrl.trim();
    if (url.isEmpty) return;
    final uri = Uri.tryParse(url);
    if (uri == null || (!uri.hasScheme)) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text(WorkspaceBrowserConstants.invalidUrlMessage(url)),
        ),
      );
      return;
    }

    try {
      final response = await ref.read(workspaceHttpTransportProvider).get(uri);
      if (!context.mounted) return;
      if (!response.isSuccess) {
        NotificationCoordinator.notifyFromSnackBar(
          context,
          SnackBar(
            content: Text(
              WorkspaceBrowserConstants.fetchHttpError(
                url,
                response.statusCode,
              ),
            ),
          ),
        );
        return;
      }
      final doc = extractReaderModeMarkdown(url: url, rawBody: response.body);
      final currentDir = ref.read(projectProvider).currentDirectoryPath.trim();
      final cleanDir = currentDir.replaceAll(RegExp(r'^/+|/+$'), '');
      final fullPath =
          cleanDir.isEmpty ? doc.fileName : '$cleanDir/${doc.fileName}';
      final byteLength = utf8.encode(doc.markdown).length;
      final fetchedItem = ProjectFileItem(
        path: fullPath,
        name: doc.fileName,
        isDirectory: false,
        sizeBytes: byteLength,
        modifiedAtMs: DateTime.now().millisecondsSinceEpoch,
        isModifiedByAi: true,
        isPinned: true,
        content: doc.markdown,
      );
      await ref.read(projectProvider.notifier).addFile(fetchedItem);
      togglePin(ref: ref, item: fetchedItem.copyWith(isPinned: false));
      if (!context.mounted) return;
      onFileCreated(fullPath, FilePreviewMode.preview);
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[WorkspaceBrowser] addFetchedUrlMarkdownFile($url) failed: $err\n$stackTrace',
      );
      if (context.mounted) {
        NotificationCoordinator.notifyFromSnackBar(
          context,
          SnackBar(
            content:
                Text(WorkspaceBrowserConstants.fetchGenericError(url, err)),
          ),
        );
      }
    }
  }

  /// Sanitizes an imported or dropped filename into a safe single directory entry name.
  static String sanitizeImportedFileName(String rawName) {
    final String base = TrajectoryRef.extractFileBasename(rawName).trim();
    final String cleaned = base
        .replaceAll('/', '_')
        .replaceAll(r'\', '_')
        .replaceAll('..', '_')
        .trim();
    if (cleaned.isEmpty || cleaned == '.' || cleaned == '..') {
      return WorkspaceBrowserConstants.defaultImportedFileName;
    }
    return cleaned;
  }

  /// Encodes raw file [bytes] for [WorkspaceService.writeFile] and preview rendering.
  static ({String content, bool isBinary, String mimeType}) encodeImportedBytes(
    String fileName,
    Uint8List bytes, {
    String? mimeTypeOverride,
  }) {
    final String mime = (mimeTypeOverride?.trim().isNotEmpty ?? false)
        ? mimeTypeOverride!.trim().toLowerCase()
        : FileIngestionHelper.detectMimeType(fileName).toLowerCase();
    final bool isSvg =
        mime == 'image/svg+xml' || fileName.toLowerCase().endsWith('.svg');
    final bool isRasterImage = mime.startsWith('image/') && !isSvg;
    if (isRasterImage) {
      return (
        content: 'data:$mime;base64,${base64Encode(bytes)}',
        isBinary: true,
        mimeType: mime,
      );
    }
    try {
      final String decoded = utf8.decode(bytes, allowMalformed: false);
      return (
        content: decoded,
        isBinary: false,
        mimeType: mime,
      );
    } on FormatException {
      return (
        content: base64Encode(bytes),
        isBinary: true,
        mimeType: mime,
      );
    }
  }

  /// Writes one or more picked/dropped [files] into the active workspace directory and selects the last imported file.
  static Future<void> importByteFiles({
    required BuildContext context,
    required WidgetRef ref,
    required List<PickedWorkspaceFile> files,
    required void Function(String fullPath, FilePreviewMode mode) onFileCreated,
  }) async {
    if (files.isEmpty) return;
    final ProjectState projectState = ref.read(projectProvider);
    final bool canWrite = projectState.activeProject?.writable ?? false;
    if (!canWrite) {
      if (context.mounted) {
        NotificationCoordinator.notifyFromSnackBar(
          context,
          const SnackBar(
            content: Text(
              WorkspaceBrowserConstants.readOnlyImportBlockedMessage,
            ),
          ),
          dedupKey: 'workspace-import-readonly',
          severity: NoticeSeverity.warning,
        );
      }
      return;
    }

    final String currentDir = projectState.currentDirectoryPath.trim();
    final String cleanDir = currentDir.replaceAll(RegExp(r'^/+|/+$'), '');
    final ProjectNotifier notifier = ref.read(projectProvider.notifier);
    String? lastImportedPath;
    String? firstImportedName;
    int importedCount = 0;

    for (final PickedWorkspaceFile file in files) {
      final String safeName = sanitizeImportedFileName(file.name);
      final String fullPath =
          cleanDir.isEmpty ? safeName : '$cleanDir/$safeName';
      final ({String content, bool isBinary, String mimeType}) encoded =
          encodeImportedBytes(
        safeName,
        file.bytes,
        mimeTypeOverride: file.mimeType,
      );
      final ProjectFileItem item = ProjectFileItem(
        path: fullPath,
        name: safeName,
        isDirectory: false,
        sizeBytes: file.bytes.length,
        modifiedAtMs: DateTime.now().millisecondsSinceEpoch,
        isModifiedByAi: false,
        isBinary: encoded.isBinary,
        mimeType: encoded.mimeType,
        content: encoded.content,
      );
      await notifier.addFile(
        item,
        summary: WorkspaceBrowserConstants.importedFileSummary(safeName),
      );
      firstImportedName ??= safeName;
      lastImportedPath = fullPath;
      importedCount += 1;
    }

    if (!context.mounted) return;
    if (lastImportedPath != null) {
      onFileCreated(lastImportedPath, FilePreviewMode.preview);
    }
    if (importedCount > 0 && firstImportedName != null) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text(
            WorkspaceBrowserConstants.importedFilesNotice(
              importedCount,
              firstImportedName,
            ),
          ),
        ),
        dedupKey: 'workspace-import-success:$lastImportedPath',
      );
    }
  }

  /// Opens the system file picker and imports selected file(s) into the active workspace directory.
  static Future<void> importFilesFromSystem({
    required BuildContext context,
    required WidgetRef ref,
    required void Function(String fullPath, FilePreviewMode mode) onFileCreated,
  }) async {
    try {
      final List<PickedWorkspaceFile> picked =
          await ref.read(workspaceSystemFilePickerProvider).pickFiles();
      if (picked.isEmpty || !context.mounted) return;
      await importByteFiles(
        context: context,
        ref: ref,
        files: picked,
        onFileCreated: onFileCreated,
      );
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[WorkspaceBrowser] importFilesFromSystem failed: $err\n$stackTrace',
      );
      if (context.mounted) {
        NotificationCoordinator.notifyFromSnackBar(
          context,
          SnackBar(
            content: Text(WorkspaceBrowserConstants.importFilesFailed(err)),
          ),
          dedupKey: 'workspace-import-failed',
          severity: NoticeSeverity.error,
        );
      }
    }
  }

  /// Handles an external OS/Web drop payload onto the workspace browser.
  static Future<void> importDroppedPayload({
    required BuildContext context,
    required WidgetRef ref,
    required ComposerDropPayload payload,
    required void Function(String fullPath, FilePreviewMode mode) onFileCreated,
  }) async {
    if (payload is! ExternalMediaOrFileDropPayload) return;
    final String rawName = payload.filename.trim().isNotEmpty
        ? payload.filename
        : (payload.filePath ??
            WorkspaceBrowserConstants.defaultImportedFileName);
    await importByteFiles(
      context: context,
      ref: ref,
      files: <PickedWorkspaceFile>[
        PickedWorkspaceFile(
          name: rawName,
          bytes: payload.bytes,
          mimeType: payload.mimeType,
        ),
      ],
      onFileCreated: onFileCreated,
    );
  }

  /// Creates a named project subfolder inside the sandbox workspace root and switches into it.
  static Future<void> createNewWorkspaceFolder({
    required WidgetRef ref,
    required String rawName,
    VoidCallback? onClearSelection,
  }) async {
    final String name = rawName.trim();
    if (!isValidSingleEntryName(name)) return;
    final ProjectNotifier notifier = ref.read(projectProvider.notifier);
    final ProjectState current = ref.read(projectProvider);
    final ProjectWorkspace? sandbox = current.projects
            .where((ProjectWorkspace p) =>
                p.kind == WorkspaceRootKind.sandboxWorkspace)
            .firstOrNull ??
        current.activeProject;
    if (sandbox == null || !sandbox.writable) return;

    onClearSelection?.call();
    ref.read(selectedWorkspaceFilePathProvider.notifier).state = null;

    if (current.activeProject?.id != sandbox.id) {
      await notifier.selectProject(sandbox.id);
    } else if (current.currentDirectoryPath != workspaceRootPath) {
      await notifier.navigateToDirectory(workspaceRootPath);
    }
    final bool alreadyExists = ref.read(projectProvider).currentFiles.any(
          (ProjectFileItem entry) => entry.isDirectory && entry.name == name,
        );
    if (!alreadyExists) {
      await notifier.createDirectory(name);
    }
    await notifier.navigateToDirectory('/$name');
  }

  /// Dispatches top-level add actions (New File, New Folder, Import Files, Import URL, Mount Folder, Clone Repo).
  static void handleAddAction({
    required BuildContext context,
    required WidgetRef ref,
    required WorkspaceAddAction action,
    required void Function(String fullPath, FilePreviewMode mode) onFileCreated,
    VoidCallback? onClearSelection,
  }) {
    switch (action) {
      case WorkspaceAddAction.newFile:
        showAddWorkspaceFileDialog(
          context,
          onCreateFile: (name) => createSandboxedFile(
            context: context,
            ref: ref,
            rawName: name,
            onFileCreated: onFileCreated,
          ),
        );
        break;
      case WorkspaceAddAction.newFolder:
        showCreateWorkspaceDirectoryDialog(
          context,
          onCreateDirectory: (name) => createDirectory(
            ref: ref,
            rawName: name,
          ),
        );
        break;
      case WorkspaceAddAction.importFiles:
        unawaited(
          importFilesFromSystem(
            context: context,
            ref: ref,
            onFileCreated: onFileCreated,
          ),
        );
        break;
      case WorkspaceAddAction.importUrl:
        showFetchWebpageWgetDialog(
          context,
          onFetchUrl: (url) => addFetchedUrlMarkdownFile(
            context: context,
            ref: ref,
            rawUrl: url,
            onFileCreated: onFileCreated,
          ),
        );
        break;
      case WorkspaceAddAction.mountFolder:
        onClearSelection?.call();
        ref.read(selectedWorkspaceFilePathProvider.notifier).state = null;
        ref.read(projectProvider.notifier).pickAndRegisterFolder();
        break;
      case WorkspaceAddAction.cloneRepository:
        SshKeysSettingsSheet.showModal(context);
        break;
      case WorkspaceAddAction.exportImportWorkspace:
        unawaited(StateExportImportModal.show(context));
        break;
    }
  }

  static bool _matchesOrContainsPath(
    ProjectFileItem item,
    String? selectedPath,
  ) {
    if (selectedPath == null || selectedPath.isEmpty) return false;
    final String itemRel = ProjectNotifier.toRelPath(item.path);
    final String selectedRel = ProjectNotifier.toRelPath(selectedPath);
    if (itemRel == selectedRel) return true;
    if (item.isDirectory && selectedRel.startsWith('$itemRel/')) return true;
    return false;
  }

  /// Dispatches file menu actions (Add to chat, history, run, editor, studio, pin, delete).
  static void handleFileAction({
    required BuildContext context,
    required WidgetRef ref,
    required WorkspaceFileMenuAction action,
    required ProjectFileItem item,
    required void Function(String path, FilePreviewMode mode) onSelectMode,
    String? selectedFilePath,
    VoidCallback? onClearSelection,
  }) {
    void clearSelectionIfMatched() {
      final String? activeSelection =
          selectedFilePath ?? ref.read(selectedWorkspaceFilePathProvider);
      if (_matchesOrContainsPath(item, activeSelection)) {
        onClearSelection?.call();
        ref.read(selectedWorkspaceFilePathProvider.notifier).state = null;
      }
    }

    switch (action) {
      case WorkspaceFileMenuAction.addToChat:
        attachToChat(context: context, ref: ref, item: item);
      case WorkspaceFileMenuAction.historyInfo:
        onSelectMode(item.path, FilePreviewMode.history);
      case WorkspaceFileMenuAction.runScript:
        onSelectMode(item.path, FilePreviewMode.console);
      case WorkspaceFileMenuAction.automateWithAgent:
        AutomationAgentHandoff.openInChat(
          context: context,
          ref: ref,
          scriptItem: item,
        );
      case WorkspaceFileMenuAction.forwardEditor:
        onSelectMode(item.path, FilePreviewMode.forward);
      case WorkspaceFileMenuAction.openStudio:
        openInStudio(context: context, ref: ref, item: item);
      case WorkspaceFileMenuAction.togglePin:
        togglePin(ref: ref, item: item);
      case WorkspaceFileMenuAction.delete:
        if (item.isDirectory) {
          showConfirmDeleteDirectoryDialog(
            context,
            directory: item,
            onConfirm: () {
              clearSelectionIfMatched();
              ref.read(projectProvider.notifier).deleteFile(item.path);
            },
          );
        } else {
          clearSelectionIfMatched();
          ref.read(projectProvider.notifier).deleteFile(item.path);
        }
    }
  }

  /// Displays the workspace roots selector modal.
  static void showWorkspacesModal({
    required BuildContext context,
    required WidgetRef ref,
    required ProjectState projectState,
    VoidCallback? onClearSelection,
  }) {
    void clearSelection() {
      onClearSelection?.call();
      ref.read(selectedWorkspaceFilePathProvider.notifier).state = null;
    }

    showWorkspacesSelectorModal(
      context,
      projects: projectState.projects,
      activeProjectId: projectState.activeProject?.id,
      onSelectProject: (id) {
        clearSelection();
        ref.read(projectProvider.notifier).selectProject(id);
      },
      onUnmountProject: (project) => showConfirmUnmountRootDialog(
        context,
        project: project,
        onConfirm: () {
          clearSelection();
          ref.read(projectProvider.notifier).unregisterRoot(project.id);
        },
      ),
      onOpenFolder: () {
        clearSelection();
        ref.read(projectProvider.notifier).pickAndRegisterFolder();
      },
      onNewWorkspace: () => showCreateWorkspaceDialog(
        context,
        onCreateWorkspace: (String name) {
          unawaited(
            createNewWorkspaceFolder(
              ref: ref,
              rawName: name,
              onClearSelection: onClearSelection,
            ),
          );
        },
      ),
      onCloneRepo: () => SshKeysSettingsSheet.showModal(context),
      onExportImport: () => unawaited(StateExportImportModal.show(context)),
    );
  }
}
