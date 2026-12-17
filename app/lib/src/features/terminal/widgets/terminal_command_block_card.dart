import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/terminal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/services/url_launcher_service.dart';
import '../../../core/widgets/flm_commentable_selection_area.dart';
import '../../../core/widgets/separated_selection_scope.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../studio/models/studio_tab.dart';
import '../models/terminal_models.dart';
import '../terminal_syntax_text_editing_controller.dart';
import '../terminal_venv_and_preview_helper.dart';
import 'terminal_block_card_parts.dart';

export '../models/terminal_models.dart';
export '../terminal_venv_and_preview_helper.dart'
    show
        TerminalLoopbackEndpoint,
        TerminalPythonVenvState,
        TerminalVenvAndPreviewHelper;

/// Renders a single structured [`TerminalCommandBlock`] as a lightweight console
/// transcript entry (Warp / IPython style) instead of a heavy card:
///
/// - The prompt line (`$ cmd` / `In [N]: code`) reads exactly like a real console;
///   multi-line input gets `...:` / `>` continuation prompts.
/// - Agent, running, and failed entries get a colored left rail plus a compact
///   meta line (origin badge, engine, live status, duration, exit code,
///   `[Ctrl+Z]` / `[Stop]`). Plain user entries stay chrome-free.
/// - Per-entry actions (`Load into console`, `Copy`, `Ask AI`) are compact icon
///   buttons that brighten on hover and stay reachable on touch.
/// - Output can be folded/unfolded by tapping the chevron or the prompt line.
class TerminalCommandBlockCard extends StatefulWidget {
  final TerminalCommandBlock block;
  final bool initiallyCollapsed;
  final bool isActiveStep;
  final ValueChanged<bool>? onToggleCollapsed;
  final ValueChanged<int>? onStopBlock;
  final ValueChanged<int>? onSuspendBlock;
  final void Function(DiagnosticSlice slice, StudioTab targetTab)?
      onDiagnosticTap;
  final void Function(TerminalCommandBlock block, String prefillPrompt)?
      onFixWithAi;
  final ValueChanged<TerminalCommandBlock>? onAttachBlock;
  final ValueChanged<TerminalCommandBlock>? onLoadIntoConsole;
  final void Function(int blockId, String input)? onSendStdin;
  final ValueChanged<TerminalLoopbackEndpoint>? onPreviewLoopbackUrl;

  const TerminalCommandBlockCard({
    super.key,
    required this.block,
    this.initiallyCollapsed = false,
    this.isActiveStep = false,
    this.onToggleCollapsed,
    this.onStopBlock,
    this.onSuspendBlock,
    this.onDiagnosticTap,
    this.onFixWithAi,
    this.onAttachBlock,
    this.onLoadIntoConsole,
    this.onSendStdin,
    this.onPreviewLoopbackUrl,
  });

  @override
  State<TerminalCommandBlockCard> createState() =>
      _TerminalCommandBlockCardState();
}

class _TerminalCommandBlockCardState extends State<TerminalCommandBlockCard> {
  /// Horizontal inset aligning output under the command text (after the chevron).
  static const double _contentInset = 20.0;

  late bool _collapsed;
  bool _showCommentInput = false;
  bool _copied = false;
  bool _hovered = false;
  final TextEditingController _commentController = TextEditingController();
  final TextEditingController _stdinController = TextEditingController();

  @override
  void initState() {
    super.initState();
    _collapsed = (widget.isActiveStep ||
            widget.block.status == TerminalBlockStatus.failed)
        ? false
        : widget.initiallyCollapsed;
  }

  @override
  void didUpdateWidget(covariant TerminalCommandBlockCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!oldWidget.isActiveStep && widget.isActiveStep) {
      _collapsed = false;
    } else if (oldWidget.block.status != TerminalBlockStatus.failed &&
        widget.block.status == TerminalBlockStatus.failed) {
      _collapsed = false;
    } else if (oldWidget.isActiveStep && !widget.isActiveStep) {
      _collapsed = true;
    } else if (oldWidget.initiallyCollapsed != widget.initiallyCollapsed) {
      _collapsed = widget.initiallyCollapsed;
    }
  }

  void _toggleCollapsed() {
    setState(() {
      _collapsed = !_collapsed;
    });
    widget.onToggleCollapsed?.call(_collapsed);
  }

  @override
  void dispose() {
    _stdinController.dispose();
    _commentController.dispose();
    super.dispose();
  }

  void _submitStdin() {
    final String text = _stdinController.text.trim();
    if (text.isEmpty) return;
    widget.onSendStdin?.call(widget.block.id, text);
    _stdinController.clear();
  }

  Future<void> _copyTranscript() async {
    await Clipboard.setData(
      ClipboardData(text: widget.block.formatTranscript()),
    );
    if (mounted) {
      setState(() => _copied = true);
    }
  }

  void _submitCommentToAi() {
    final String comment = _commentController.text.trim();
    final String prompt = widget.block.buildFixWithAiPrompt(
      userComment:
          comment.isEmpty ? 'Explain or review this terminal block:' : comment,
    );
    widget.onFixWithAi?.call(widget.block, prompt);
    setState(() {
      _showCommentInput = false;
      _commentController.clear();
    });
  }

  static bool _isPythonBlock(TerminalCommandBlock block) =>
      block.engine == TerminalEngineKind.montyRepl ||
      block.origin == TerminalExecutionOrigin.agentPython;

  static int _displayCellNumber(int rawId) =>
      rawId >= 1000 ? rawId - 999 : rawId;

  static TextStyle _mono(double size, Color color, {FontWeight? weight}) =>
      TextStyle(
        color: color,
        fontFamily: ThemeConstants.monospaceFontFamily,
        fontFamilyFallback: ThemeConstants.monospaceFontFallback,
        fontSize: size,
        fontWeight: weight,
        fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
      );

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final TerminalCommandBlock block = widget.block;
    final bool isRunning = block.status == TerminalBlockStatus.running;
    final bool isFailed = block.status == TerminalBlockStatus.failed;
    final bool isPython = _isPythonBlock(block);
    final bool isAgent =
        block.origin != TerminalExecutionOrigin.userInteractive;
    final int outputLines = (block.stdout.trim().isEmpty
            ? 0
            : block.stdout.trim().split('\n').length) +
        (block.stderr.trim().isEmpty
            ? 0
            : block.stderr.trim().split('\n').length);

    final Color railColor = isFailed
        ? TerminalConstants.stderrRed
        : (isRunning || widget.isActiveStep
            ? TerminalConstants.borderRunning
            : (isAgent
                ? TerminalConstants.agentAccent
                : (isPython
                    ? TerminalConstants.ipythonInPrompt.withValues(
                        alpha: _hovered
                            ? TerminalConstants.pythonTranscriptRailHoverAlpha
                            : TerminalConstants.pythonTranscriptRailAlpha,
                      )
                    : Colors.transparent)));
    final Color tint = isFailed
        ? TerminalConstants.failedTint
        : (isRunning
            ? TerminalConstants.runningTint
            : (isAgent ? TerminalConstants.agentTint : Colors.transparent));
    final Color background = _hovered
        ? Color.alphaBlend(tint, TerminalConstants.hoverSurface)
        : tint;
    final bool showMetaLine = isAgent || isRunning || isFailed;
    final EdgeInsets outerPadding = isPython && !isAgent
        ? const EdgeInsets.only(top: 2, bottom: 4)
        : const EdgeInsets.symmetric(vertical: 2);

    return MouseRegion(
      onEnter: (_) => setState(() => _hovered = true),
      onExit: (_) => setState(() => _hovered = false),
      child: Padding(
        padding: outerPadding,
        child: Container(
          key: Key('terminal_block_card_${block.id}'),
          decoration: BoxDecoration(
            color: background,
            borderRadius: background == Colors.transparent
                ? null
                : const BorderRadius.only(
                    topRight: Radius.circular(
                      TerminalConstants.transcriptHoverRadius,
                    ),
                    bottomRight: Radius.circular(
                      TerminalConstants.transcriptHoverRadius,
                    ),
                  ),
            border: Border(
              left: BorderSide(
                color: railColor,
                width: TerminalConstants.transcriptRailWidth,
              ),
            ),
          ),
          padding: const EdgeInsets.fromLTRB(4, 3, 2, 4),
          child: LayoutBuilder(
            builder: (BuildContext context, BoxConstraints constraints) {
              final bool isCompact = constraints.maxWidth <
                  TerminalConstants.compactBlockBreakpoint;
              return Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: <Widget>[
                  if (showMetaLine)
                    _buildMetaLine(
                      theme: theme,
                      block: block,
                      isRunning: isRunning,
                      isFailed: isFailed,
                      isPython: isPython,
                      isCompact: isCompact,
                    ),
                  _buildPromptRow(
                    theme: theme,
                    block: block,
                    isPython: isPython,
                    isFailed: isFailed,
                    outputLines: outputLines,
                    isCompact: isCompact,
                    showInlineMeta: !showMetaLine,
                  ),
                  Padding(
                    padding: const EdgeInsets.only(left: _contentInset),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: <Widget>[
                        if (!_collapsed) _buildOutputStreams(theme, block),
                        if (!_collapsed &&
                            isRunning &&
                            widget.onSendStdin != null)
                          _buildInteractiveStdinRow(block, isPython),
                        if (_showCommentInput) _buildCommentInput(block),
                        if (!_collapsed && block.diagnostics.isNotEmpty)
                          _buildDiagnosticsSection(block),
                        if (isFailed) _buildFailedActionsRow(block),
                      ],
                    ),
                  ),
                ],
              );
            },
          ),
        ),
      ),
    );
  }

  /// Compact status line shown above agent / running / failed entries.
  Widget _buildMetaLine({
    required ThemeData theme,
    required TerminalCommandBlock block,
    required bool isRunning,
    required bool isFailed,
    required bool isPython,
    required bool isCompact,
  }) {
    return Padding(
      padding: const EdgeInsets.only(left: _contentInset, bottom: 2),
      child: Row(
        children: <Widget>[
          Expanded(
            child: Wrap(
              spacing: 8,
              runSpacing: 2,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: <Widget>[
                TerminalBlockOriginBadge(block: block, isPython: isPython),
                if (!isCompact)
                  Text(
                    block.engine.label,
                    style: _mono(10.5, TerminalConstants.textMuted),
                  ),
                if (isRunning) const TerminalBlockRunningIndicator(),
                if (!isRunning || block.durationMs > 0)
                  _buildDurationText(block),
                if (isFailed && block.exitCode != null)
                  TerminalBlockExitChip(exitCode: block.exitCode!),
              ],
            ),
          ),
          if (isRunning) ...<Widget>[
            if (widget.onSuspendBlock != null)
              TerminalBlockTextAction(
                key: Key('terminal_block_suspend_${block.id}'),
                icon: Icons.pause_circle_outline,
                label: 'Ctrl+Z',
                color: TerminalConstants.warningAmber,
                onPressed: () => widget.onSuspendBlock?.call(block.id),
              ),
            TerminalBlockTextAction(
              key: Key('terminal_block_stop_${block.id}'),
              icon: Icons.stop_circle_outlined,
              label: TerminalConstants.stopLabel,
              color: TerminalConstants.stderrRed,
              onPressed: () => widget.onStopBlock?.call(block.id),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildDurationText(TerminalCommandBlock block) {
    return Text(
      TerminalConstants.formatDuration(block.durationMs),
      key: Key('terminal_block_timer_${block.id}'),
      style: _mono(10.5, TerminalConstants.textMuted),
    );
  }

  /// The console prompt line: chevron · `$ cmd` / `In [N]: code` · fold hint ·
  /// inline meta (plain user entries) · hover actions.
  Widget _buildPromptRow({
    required ThemeData theme,
    required TerminalCommandBlock block,
    required bool isPython,
    required bool isFailed,
    required int outputLines,
    required bool isCompact,
    required bool showInlineMeta,
  }) {
    final int cellNum = _displayCellNumber(block.id);
    final bool isAgentRun =
        block.origin != TerminalExecutionOrigin.userInteractive;
    // Agent Python runs use the classic `>>>` REPL prompt: they are not cells
    // of the user's IPython history, so they must not consume `In [N]` numbers.
    final String promptPrefix =
        isPython ? (isAgentRun ? '>>> ' : 'In [$cellNum]: ') : '\$ ';
    final Color promptColor = isPython
        ? TerminalConstants.ipythonInPrompt
        : TerminalConstants.shellPrompt;
    final TextStyle baseCommandStyle =
        (theme.textTheme.bodySmall ?? const TextStyle()).copyWith(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      fontSize: 12.5,
      height: 1.4,
      fontWeight: FontWeight.w600,
      color: TerminalConstants.textPrimary,
      letterSpacing: ThemeConstants.inlineCodeLetterSpacing,
    );
    final bool hasFoldableContent = outputLines > 0 ||
        block.diagnostics.isNotEmpty ||
        block.command.contains('\n');

    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        InkWell(
          key: Key('terminal_block_toggle_${block.id}'),
          borderRadius: BorderRadius.circular(4),
          onTap: _toggleCollapsed,
          child: Tooltip(
            message: _collapsed ? 'Show output' : 'Hide output',
            child: SizedBox(
              width: _contentInset,
              height: 22,
              child: Center(
                child: OnboardingSvgIcon(
                  glyph: _collapsed
                      ? OnboardingSvgGlyph.chevronRight
                      : OnboardingSvgGlyph.chevronDown,
                  fallbackIcon: _collapsed
                      ? Icons.chevron_right_rounded
                      : Icons.expand_more_rounded,
                  size: 13,
                  color: hasFoldableContent
                      ? TerminalConstants.textSecondary
                      : TerminalConstants.textMuted.withValues(alpha: 0.45),
                ),
              ),
            ),
          ),
        ),
        Expanded(
          child: GestureDetector(
            behavior: HitTestBehavior.opaque,
            onTap: _toggleCollapsed,
            child: Padding(
              padding: const EdgeInsets.only(top: 1.5),
              child: Text.rich(
                TerminalSyntaxTextEditingController.buildPromptAndCommandSpan(
                  promptPrefix: promptPrefix,
                  promptColor: promptColor,
                  command: block.command,
                  engineKind:
                      isPython ? TerminalEngineKind.montyRepl : block.engine,
                  baseStyle: baseCommandStyle,
                ),
                maxLines: _collapsed ? 2 : null,
                overflow: _collapsed ? TextOverflow.ellipsis : null,
              ),
            ),
          ),
        ),
        if (_collapsed && outputLines > 0)
          Padding(
            padding: const EdgeInsets.only(left: 8, top: 3),
            child: Text(
              isCompact
                  ? '$outputLines ${outputLines == 1 ? 'line' : 'lines'}'
                  : '$outputLines ${outputLines == 1 ? 'line' : 'lines'} hidden',
              key: Key('terminal_block_folded_hint_${block.id}'),
              style: _mono(10.5, TerminalConstants.textMuted),
            ),
          ),
        if (showInlineMeta)
          Padding(
            padding: const EdgeInsets.only(left: 8, top: 3),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                if (!isCompact) ...<Widget>[
                  TerminalBlockOriginBadge(
                    block: block,
                    isPython: isPython,
                    subtle: true,
                  ),
                  const SizedBox(width: 6),
                ],
                _buildDurationText(block),
              ],
            ),
          ),
        const SizedBox(width: 2),
        _buildActionCluster(
          block,
          isPython,
          isFailed: isFailed,
          isCompact: isCompact,
        ),
      ],
    );
  }

  Widget _buildActionCluster(
    TerminalCommandBlock block,
    bool isPython, {
    required bool isFailed,
    required bool isCompact,
  }) {
    final Color idle = _hovered
        ? TerminalConstants.textSecondary
        : TerminalConstants.textMuted;
    final double minExtent = isCompact
        ? TerminalConstants.compactBlockActionMinExtent
        : TerminalConstants.blockActionMinExtent;
    final double actionOpacity = (_hovered || _copied || _showCommentInput)
        ? 1.0
        : (isCompact
            ? TerminalConstants.touchBlockActionOpacity
            : TerminalConstants.idleBlockActionOpacity);
    return Opacity(
      opacity: actionOpacity,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          if (widget.onLoadIntoConsole != null)
            TerminalBlockIconAction(
              key: Key('replay_in_console_button_${block.id}'),
              icon: Icons.keyboard_return_rounded,
              svgGlyph: OnboardingSvgGlyph.refreshCw,
              tooltip: 'Load into console input',
              color: _hovered
                  ? (isPython
                      ? TerminalConstants.ipythonInPrompt
                      : TerminalConstants.shellPrompt)
                  : idle,
              highlighted: _hovered,
              minExtent: minExtent,
              onPressed: () => widget.onLoadIntoConsole?.call(block),
            ),
          TerminalBlockIconAction(
            key: Key('copy_block_button_${block.id}'),
            icon: _copied ? Icons.check_rounded : Icons.content_copy_rounded,
            svgGlyph: _copied
                ? OnboardingSvgGlyph.readyCheck
                : OnboardingSvgGlyph.copySheets,
            tooltip: _copied ? 'Copied!' : 'Copy command & output',
            color: _copied ? TerminalConstants.ipythonInPrompt : idle,
            highlighted: _copied,
            minExtent: minExtent,
            onPressed: _copyTranscript,
          ),
          if (widget.onAttachBlock != null && !isFailed)
            TerminalBlockIconAction(
              key: Key('attach_block_button_${block.id}'),
              icon: Icons.attach_file_rounded,
              svgGlyph: OnboardingSvgGlyph.paperclip,
              tooltip: 'Attach to chat',
              color: idle,
              minExtent: minExtent,
              onPressed: () => widget.onAttachBlock?.call(block),
            ),
          TerminalBlockIconAction(
            key: Key('comment_with_ai_button_${block.id}'),
            icon: Icons.auto_awesome_outlined,
            svgGlyph: OnboardingSvgGlyph.reasoningSpark,
            tooltip: 'Ask AI about this output',
            color: _showCommentInput ? TerminalConstants.agentAccent : idle,
            highlighted: _showCommentInput,
            minExtent: minExtent,
            onPressed: () =>
                setState(() => _showCommentInput = !_showCommentInput),
          ),
        ],
      ),
    );
  }

  Widget _buildOutputStreams(ThemeData theme, TerminalCommandBlock block) {
    final TextStyle monoStyle =
        (theme.textTheme.bodySmall ?? const TextStyle()).copyWith(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      fontSize: 12,
      height: 1.45,
      color: TerminalConstants.textPrimary,
    );

    final List<TerminalLoopbackEndpoint> loopbackEndpoints =
        TerminalVenvAndPreviewHelper.extractLoopbackEndpoints(block.stdout);

    return FlmCommentableSelectionArea(
      sourceLabel:
          '${SelectionCommentConstants.terminalLabelPrefix}${block.command.split('\n').first.trim()}',
      fullSourceText: block.formatTranscript(),
      child: SeparatedSelectionScope(
        separator: '\n',
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            if (block.stdout.isNotEmpty) ...<Widget>[
              const SizedBox(height: 3),
              Text.rich(
                TerminalSyntaxTextEditingController.buildStdoutSpan(
                  stdout: block.stdout,
                  baseStyle: monoStyle,
                ),
              ),
            ],
            if (loopbackEndpoints.isNotEmpty)
              SelectionContainer.disabled(
                child: _buildLoopbackPreviewChips(block, loopbackEndpoints),
              ),
            if (block.stderr.isNotEmpty) ...<Widget>[
              const SizedBox(height: 4),
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 5),
                decoration: const BoxDecoration(
                  color: TerminalConstants.stderrBackground,
                  borderRadius: BorderRadius.only(
                    topRight: Radius.circular(4),
                    bottomRight: Radius.circular(4),
                  ),
                  border: Border(
                    left: BorderSide(
                      color: TerminalConstants.stderrRed,
                      width: 2,
                    ),
                  ),
                ),
                child: Text(
                  block.stderr,
                  style: monoStyle.copyWith(
                    color: TerminalConstants.stderrRed,
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildLoopbackPreviewChips(
    TerminalCommandBlock block,
    List<TerminalLoopbackEndpoint> endpoints,
  ) {
    return Padding(
      padding: const EdgeInsets.only(top: 5),
      child: Wrap(
        spacing: 6,
        runSpacing: 4,
        children: <Widget>[
          for (final TerminalLoopbackEndpoint endpoint in endpoints)
            Tooltip(
              message: endpoint.tooltip,
              child: Material(
                key: TerminalConstants.previewPortKey(block.id, endpoint.port),
                color: TerminalConstants.shellPrompt.withValues(alpha: 0.14),
                borderRadius: BorderRadius.circular(6),
                child: InkWell(
                  borderRadius: BorderRadius.circular(6),
                  onTap: () => _handleLoopbackPreviewTap(endpoint),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 8,
                      vertical: 4,
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: <Widget>[
                        const OnboardingSvgIcon(
                          glyph: OnboardingSvgGlyph.globe,
                          fallbackIcon: Icons.open_in_browser_rounded,
                          size: 13,
                          color: TerminalConstants.shellPrompt,
                          isHighlighted: true,
                        ),
                        const SizedBox(width: 5),
                        Text(
                          endpoint.chipLabel,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: _mono(
                            11,
                            TerminalConstants.shellPrompt,
                            weight: FontWeight.w700,
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
        ],
      ),
    );
  }

  void _handleLoopbackPreviewTap(TerminalLoopbackEndpoint endpoint) {
    final ValueChanged<TerminalLoopbackEndpoint>? handler =
        widget.onPreviewLoopbackUrl;
    if (handler != null) {
      handler(endpoint);
      return;
    }
    unawaited(
      UrlLauncherService.launch(
        endpoint.uri,
        mode: UrlLaunchMode.externalApplication,
      ).then(
        (_) {},
        onError: (Object err, StackTrace st) {
          debugPrint(
            '[TerminalCommandBlockCard] Failed opening ${endpoint.url}: $err\n$st',
          );
        },
      ),
    );
  }

  Widget _buildInteractiveStdinRow(
    TerminalCommandBlock block,
    bool isPython,
  ) {
    final Color accentColor = isPython
        ? TerminalConstants.ipythonInPrompt
        : TerminalConstants.shellPrompt;
    return Padding(
      key: Key('terminal_block_stdin_row_${block.id}'),
      padding: const EdgeInsets.only(top: 6),
      child: Row(
        children: <Widget>[
          Text(
            isPython ? '>>>' : 'stdin >',
            style: _mono(11.5, accentColor, weight: FontWeight.w700),
          ),
          const SizedBox(width: 6),
          Expanded(
            child: TextField(
              key: Key('terminal_block_stdin_input_${block.id}'),
              controller: _stdinController,
              style: _mono(12, TerminalConstants.textPrimary),
              decoration: InputDecoration(
                isDense: true,
                filled: true,
                fillColor: TerminalConstants.elevatedSurface,
                contentPadding:
                    const EdgeInsets.symmetric(horizontal: 8, vertical: 6),
                hintText: isPython
                    ? 'Evaluate in the live agent session…'
                    : 'Send input to the running process…',
                hintStyle: const TextStyle(
                  color: TerminalConstants.textMuted,
                  fontSize: 11.5,
                ),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(5),
                  borderSide:
                      const BorderSide(color: TerminalConstants.borderStrong),
                ),
              ),
              onSubmitted: (_) => _submitStdin(),
            ),
          ),
          const SizedBox(width: 4),
          IconButton(
            key: Key('terminal_block_stdin_send_${block.id}'),
            icon: Icon(
              Icons.subdirectory_arrow_left_rounded,
              size: 15,
              color: accentColor,
            ),
            tooltip: 'Send input (Enter)',
            visualDensity: VisualDensity.compact,
            constraints: const BoxConstraints(minWidth: 28, minHeight: 28),
            padding: const EdgeInsets.all(4),
            onPressed: _submitStdin,
          ),
        ],
      ),
    );
  }

  Widget _buildCommentInput(TerminalCommandBlock block) {
    return Padding(
      padding: const EdgeInsets.only(top: 6),
      child: Row(
        children: <Widget>[
          Expanded(
            child: TextField(
              key: Key('comment_with_ai_input_${block.id}'),
              controller: _commentController,
              autofocus: true,
              style: _mono(12, TerminalConstants.textPrimary),
              decoration: InputDecoration(
                isDense: true,
                filled: true,
                fillColor: TerminalConstants.elevatedSurface,
                hintText:
                    'Ask AI about this output (e.g. "Why did this fail?")…',
                hintStyle: const TextStyle(
                  color: TerminalConstants.textMuted,
                  fontSize: 11.5,
                ),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(6),
                  borderSide:
                      const BorderSide(color: TerminalConstants.borderStrong),
                ),
              ),
              onSubmitted: (_) => _submitCommentToAi(),
            ),
          ),
          const SizedBox(width: 6),
          FilledButton.icon(
            key: Key('comment_with_ai_submit_${block.id}'),
            style: FilledButton.styleFrom(
              backgroundColor: TerminalConstants.agentAccent,
              foregroundColor: TerminalConstants.canvasBackground,
              visualDensity: VisualDensity.compact,
            ),
            onPressed: _submitCommentToAi,
            icon: const Icon(Icons.send_rounded, size: 14),
            label: const Text('Send'),
          ),
        ],
      ),
    );
  }

  Widget _buildDiagnosticsSection(TerminalCommandBlock block) {
    return Padding(
      padding: const EdgeInsets.only(top: 6),
      child: Wrap(
        spacing: 6,
        runSpacing: 4,
        children: <Widget>[
          for (int i = 0; i < block.diagnostics.length; i++)
            ActionChip(
              key: Key('diagnostic_chip_${block.id}_$i'),
              backgroundColor: TerminalConstants.elevatedSurface,
              side: BorderSide(
                color: TerminalConstants.stderrRed.withValues(alpha: 0.5),
              ),
              tooltip: block.diagnostics[i].chipLabel,
              avatar: const Icon(
                Icons.error_outline,
                size: 14,
                color: TerminalConstants.stderrRed,
              ),
              label: Text(
                block.diagnostics[i].displayChipLabel,
                style: _mono(11, TerminalConstants.textPrimary),
              ),
              onPressed: () => widget.onDiagnosticTap?.call(
                block.diagnostics[i],
                StudioTab.source,
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildFailedActionsRow(TerminalCommandBlock block) {
    return Padding(
      padding: const EdgeInsets.only(top: 6),
      child: Wrap(
        spacing: 4,
        runSpacing: 4,
        children: <Widget>[
          TerminalBlockTextAction(
            key: Key('fix_with_ai_button_${block.id}'),
            icon: Icons.auto_fix_high_rounded,
            label: 'Fix with AI',
            color: TerminalConstants.stderrRed,
            filled: true,
            onPressed: () => widget.onFixWithAi?.call(
              block,
              block.buildFixWithAiPrompt(),
            ),
          ),
          TerminalBlockTextAction(
            key: Key('attach_block_button_${block.id}'),
            icon: Icons.attach_file_rounded,
            label: 'Attach to chat',
            color: TerminalConstants.textSecondary,
            onPressed: () => widget.onAttachBlock?.call(block),
          ),
        ],
      ),
    );
  }
}
