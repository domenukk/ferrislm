import 'dart:io' show File;

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../../core/constants/forward_and_review_comment_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/notifications/notification_coordinator.dart';
import '../../../../core/services/url_launcher_service.dart';
import '../../../../core/services/workspace_service.dart'
    show WorkspaceRootAccess;
import '../../models/project_workspace.dart';
import 'forward_to_editor_banners.dart';
import 'forward_to_editor_cards.dart';
import 'forward_to_editor_models.dart';

export 'forward_to_editor_banners.dart';
export 'forward_to_editor_cards.dart';
export 'forward_to_editor_models.dart';

/// Panel offering OS-native ContentProvider / Share Sheet export on Android & iOS
/// and materialized host-filesystem editor URI launch on Desktop.
class ForwardToEditorPanel extends StatefulWidget {
  final ProjectFileItem item;
  final ProjectWorkspace? root;

  const ForwardToEditorPanel({
    super.key,
    required this.item,
    required this.root,
  });

  @override
  State<ForwardToEditorPanel> createState() => _ForwardToEditorPanelState();
}

class _ForwardToEditorPanelState extends State<ForwardToEditorPanel> {
  EditorForwardResult? _lastResult;
  String? _materializedPath;

  @override
  void initState() {
    super.initState();
    _ensureMaterializedOnHostDisk();
  }

  @override
  void didUpdateWidget(covariant ForwardToEditorPanel oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.item.path != widget.item.path ||
        oldWidget.item.content != widget.item.content ||
        oldWidget.root?.rootPath != widget.root?.rootPath) {
      _ensureMaterializedOnHostDisk();
    }
  }

  /// Stages the workspace file to a real host path when the root is virtual
  /// (`/workspace`) and content is not truncated so external editors can open
  /// a real file without ever overwriting existing host files.
  String? _ensureMaterializedOnHostDisk() {
    final root = widget.root;
    final content = widget.item.content;
    if (root == null) return null;
    final hostRoot = resolveMaterializedHostRoot(root.rootPath);
    final rel = widget.item.path.replaceAll(RegExp(r'^/+'), '');
    final resolvedPath = '$hostRoot/$rel';
    _materializedPath = resolvedPath;
    if (root.rootPath.trim().replaceAll(RegExp(r'/+$'), '') != '/workspace' ||
        widget.item.contentTruncated) {
      return resolvedPath;
    }
    if (!kIsWeb && content != null) {
      try {
        final file = File(resolvedPath);
        file.parent.createSync(recursive: true);
        file.writeAsStringSync(content);
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[ForwardToEditorPanel] Skipping materialized preview write in sandbox: $err\n$stackTrace',
        );
      }
    }
    return resolvedPath;
  }

  EditorForwardUnavailableReason? get _unavailableReason {
    final root = widget.root;
    if (root == null) return EditorForwardUnavailableReason.noActiveRoot;
    if (root.access != WorkspaceRootAccess.nativeFs) {
      return EditorForwardUnavailableReason.platformDocumentTree;
    }
    return null;
  }

  Uri get _contentProviderUri {
    final rel = widget.item.path.replaceAll(RegExp(r'^/+'), '');
    return Uri.parse('content://$kContentProviderAuthority/workspace/$rel');
  }

  static const MethodChannel _shareChannel = MethodChannel(
    'com.ferrislm.app/share',
  );

  Future<void> _shareViaContentProvider() async {
    _ensureMaterializedOnHostDisk();
    final String sharePayload =
        widget.item.content ?? _contentProviderUri.toString();
    await Clipboard.setData(
      ClipboardData(text: sharePayload),
    );
    bool shareSucceeded = false;
    try {
      await _shareChannel.invokeMethod<Object?>(
        'shareText',
        <String, Object?>{
          'text': sharePayload,
          'title': widget.item.name,
          'uri': _contentProviderUri.toString(),
          'path': _materializedPath ?? widget.item.path,
        },
      );
      shareSucceeded = true;
    } on MissingPluginException catch (err, stackTrace) {
      debugPrint(
        '[ForwardToEditorPanel] Native share channel not registered, clipboard fallback used: $err\n$stackTrace',
      );
    } on PlatformException catch (err, stackTrace) {
      debugPrint(
        '[ForwardToEditorPanel] Native share sheet invocation failed: $err\n$stackTrace',
      );
    }
    if (!mounted) return;
    if (shareSucceeded) {
      setState(() {
        _lastResult = EditorForwardLaunched(
          target: ExternalEditorTarget.systemDefault,
          uri: _contentProviderUri,
        );
      });
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text(
            ForwardAndReviewCommentConstants.openedShareSheetSnackBar(
              _contentProviderUri,
            ),
          ),
        ),
      );
    } else {
      setState(() {
        _lastResult = EditorForwardCopied(
          target: ExternalEditorTarget.systemDefault,
          uri: _contentProviderUri,
        );
      });
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text(
            'Share sheet unavailable on this platform. Copied ${_contentProviderUri.toString()} to clipboard.',
          ),
        ),
      );
    }
  }

  Future<void> _copyFileSource() async {
    final text = widget.item.content ?? '';
    await Clipboard.setData(ClipboardData(text: text));
    if (!mounted) return;
    NotificationCoordinator.notifyFromSnackBar(
      context,
      SnackBar(
        content: Text(
          ForwardAndReviewCommentConstants.copiedFileContentSnackBar(
            widget.item.name,
            text.length,
          ),
        ),
      ),
    );
  }

  Future<void> _launch(ExternalEditorTarget target, Uri uri) async {
    _ensureMaterializedOnHostDisk();
    EditorForwardResult result;
    try {
      final launched = await UrlLauncherService.launch(
        uri,
        mode: UrlLaunchMode.externalNonBrowserApplication,
      );
      result = launched
          ? EditorForwardLaunched(target: target, uri: uri)
          : EditorForwardNoHandler(target: target, uri: uri);
    } on Object catch (error, stackTrace) {
      debugPrint(
        '[ForwardToEditorPanel] launchUrl($uri) failed: $error\n$stackTrace',
      );
      final detail = error is PlatformException
          ? (error.message ?? error.code)
          : error.toString();
      result = EditorForwardFailed(
        target: target,
        uri: uri,
        detail: detail,
      );
    }
    _report(result);
  }

  Future<void> _copy(ExternalEditorTarget target, Uri uri) async {
    _ensureMaterializedOnHostDisk();
    await Clipboard.setData(ClipboardData(text: uri.toString()));
    _report(EditorForwardCopied(target: target, uri: uri));
  }

  void _report(EditorForwardResult result) {
    if (!mounted) return;
    setState(() {
      _lastResult = result;
    });
    NotificationCoordinator.notifyFromSnackBar(
      context,
      SnackBar(content: Text(result.message)),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final item = widget.item;
    final unavailable = _unavailableReason;
    final lastResult = _lastResult;
    final root = widget.root;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isMobileViewport =
            MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;

        return SingleChildScrollView(
          key: const Key(ForwardAndReviewCommentConstants.forwardPanelKey),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              if (!isMobileViewport) ...<Widget>[
                Text(
                  ForwardAndReviewCommentConstants.desktopPanelTitle(item.name),
                  style: theme.textTheme.titleSmall?.copyWith(
                    fontWeight: FontWeight.bold,
                  ),
                ),
                const SizedBox(height: LayoutConstants.spacingTiny),
                Text(
                  ForwardAndReviewCommentConstants.desktopPanelSubtitle(
                    _materializedPath ?? item.path,
                  ),
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
                const SizedBox(height: LayoutConstants.spacingSmall),
              ],
              if (lastResult != null)
                ResultNoticeBanner(theme: theme, result: lastResult),
              NativeShareCard(
                item: widget.item,
                materializedPath: _materializedPath,
                isMobileViewport: isMobileViewport,
                onShare: _shareViaContentProvider,
                onCopy: _copyFileSource,
              ),
              const SizedBox(height: LayoutConstants.spacingFine),
              if (unavailable != null)
                UnavailableNoticeBanner(theme: theme, reason: unavailable),
              if (unavailable == null && !isMobileViewport && root != null)
                ...ExternalEditorTarget.values.map(
                  (target) => EditorTargetCard(
                    target: target,
                    root: root,
                    item: widget.item,
                    onLaunch: (t, u) => _launch(t, u),
                    onCopy: (t, u) => _copy(t, u),
                  ),
                ),
            ],
          ),
        );
      },
    );
  }
}
