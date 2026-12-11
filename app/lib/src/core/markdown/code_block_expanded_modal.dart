import 'dart:async';

import 'package:ferrislm_app/src/core/markdown/code_block_runner.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_ast.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_view.dart';
import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/widgets/flm_commentable_selection_area.dart';
import 'package:ferrislm_app/src/features/composer/models/line_review_comment.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

class CodeBlockExpandedModal extends StatefulWidget {
  final String filenameOrLang, code;
  final String? sourceLabel;
  final List<FlmHighlightedLine> lines;
  final bool initialWordWrap;
  final ScriptRunnerService? scriptRunner;
  final CodeBlockSecurityPolicy? securityPolicy;
  final CodeBlockActionBridge? bridge;

  const CodeBlockExpandedModal(
    this.filenameOrLang,
    this.code,
    this.lines, [
    this.initialWordWrap = true,
    this.scriptRunner,
    Key? key,
    this.securityPolicy,
    this.bridge,
    this.sourceLabel,
  ]) : super(key: key);

  static Future<void> show(
    BuildContext context, {
    required String filenameOrLang,
    required String code,
    required List<FlmHighlightedLine> lines,
    String? sourceLabel,
    bool initialWordWrap = true,
    ScriptRunnerService? scriptRunner,
    CodeBlockSecurityPolicy? securityPolicy,
    CodeBlockActionBridge? bridge,
  }) =>
      showModalBottomSheet<void>(
        context: context,
        isScrollControlled: true,
        useSafeArea: true,
        backgroundColor: Colors.transparent,
        builder: (_) => FractionallySizedBox(
          heightFactor: 0.92,
          child: CodeBlockExpandedModal(
            filenameOrLang,
            code,
            lines,
            initialWordWrap,
            scriptRunner,
            null,
            securityPolicy,
            bridge,
            sourceLabel,
          ),
        ),
      );

  @override
  State<CodeBlockExpandedModal> createState() => _CodeBlockExpandedModalState();
}

class _CodeBlockExpandedModalState extends State<CodeBlockExpandedModal> {
  late bool _wordWrap = widget.initialWordWrap;
  CodeBlockExecutionResult? _runResult;

  Future<void> _run() async {
    ScriptRunnerService? r = widget.scriptRunner;
    if (r == null &&
        mounted &&
        !CodeBlockRunner.isShellLanguage(widget.filenameOrLang)) {
      try {
        r = ProviderScope.containerOf(context, listen: false)
            .read(scriptRunnerServiceProvider);
      } on StateError {
        r = null;
      }
    }
    final res = await CodeBlockRunner.executeSnippetAsync(
      language: widget.filenameOrLang,
      code: widget.code,
      scriptRunner: r,
      securityPolicy: widget.securityPolicy,
      bridge: widget.bridge,
      routeShellToTerminal: widget.scriptRunner == null,
    );
    if (mounted) setState(() => _runResult = res);
  }

  void _copy() {
    unawaited(Clipboard.setData(ClipboardData(text: widget.code)));
    if (mounted) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        const SnackBar(
          content: Text(SelectionCommentConstants.copiedCodeBlockNotice),
          duration: SelectionCommentConstants.copyNoticeDuration,
        ),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final t = widget.filenameOrLang,
        c = widget.code,
        b = widget.bridge,
        p = widget.securityPolicy;
    final String targetPath =
        (widget.sourceLabel != null && widget.sourceLabel!.trim().isNotEmpty)
            ? widget.sourceLabel!.trim()
            : t;
    final diff =
        CodeBlockRunner.isDiffOrFileModificationBlock(language: t, code: c);
    final eb = b ?? CodeBlockRunner.activeBridge;
    return CodeBlockStatusChipBar.buildModalScaffold(
      context,
      t,
      widget.lines.length,
      CodeBlockRunner.isRunnableLanguage(t),
      CodeBlockRunner.isExecutionAllowed(
        language: t,
        code: c,
        securityPolicy: p,
        bridge: b,
      ),
      CodeBlockRunner.resolveStatusChips(
        language: t,
        code: c,
        securityPolicy: p,
        bridge: b,
      ),
      _run,
      _copy,
      diff || eb?.onOpenDiffModal != null
          ? () => CodeBlockRunner.openInDiffModal(
                context,
                language: t,
                code: c,
                bridge: b,
              )
          : null,
      diff || eb?.onApplyToWorkspaceEditor != null
          ? () => CodeBlockRunner.applyToWorkspaceEditor(
                context,
                language: t,
                code: c,
                bridge: b,
              )
          : null,
      FlmCommentableSelectionArea.maybeContainerOf(context) != null
          ? Consumer(
              builder: (BuildContext consumerCtx, WidgetRef ref, Widget? _) {
                final List<LineReviewComment> allComments = ref.watch(
                  composerProvider.select((s) => s.lineComments),
                );
                final Map<int, List<String>> byLine = <int, List<String>>{};
                for (final LineReviewComment comment in allComments) {
                  if (LineReviewComment.matchesFilePath(
                    comment.filePath,
                    targetPath,
                    targetPath,
                  )) {
                    byLine
                        .putIfAbsent(comment.lineNumber, () => <String>[])
                        .add(comment.comment);
                  }
                }
                return FlmHighlightedCodeView(
                  filenameOrLang: t,
                  sourceLabel: targetPath,
                  code: c,
                  precomputedLines: widget.lines,
                  wordWrap: _wordWrap,
                  onWordWrapChanged: (v) => setState(() => _wordWrap = v),
                  lineCommentsByLine: byLine.isEmpty ? null : byLine,
                  onLineCommentSubmit: (int lineNumber, String commentText) {
                    final List<String> rawLines = c.split('\n');
                    final String snippet =
                        (lineNumber >= 1 && lineNumber <= rawLines.length)
                            ? rawLines[lineNumber - 1]
                            : '';
                    FlmCommentableSelectionArea.tryAttachLineComment(
                      consumerCtx,
                      filePath: targetPath,
                      lineNumber: lineNumber,
                      lineContent: snippet,
                      commentText: commentText,
                      fullFileSource: c,
                    );
                  },
                );
              },
            )
          : FlmHighlightedCodeView(
              filenameOrLang: t,
              sourceLabel: targetPath,
              code: c,
              precomputedLines: widget.lines,
              wordWrap: _wordWrap,
              onWordWrapChanged: (v) => setState(() => _wordWrap = v),
            ),
      _runResult,
      () => setState(() => _runResult = null),
    );
  }
}
