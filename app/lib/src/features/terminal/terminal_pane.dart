import 'dart:async';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/constants/terminal_constants.dart';
import '../../core/notifications/notification_coordinator.dart';
import '../../core/router/app_router.dart';
import '../composer/models/trajectory_ref.dart';
import '../composer/providers/composer_provider.dart';
import '../project/models/project_workspace.dart';
import '../project/providers/project_provider.dart';
import '../studio/models/studio_tab.dart';
import '../studio/providers/studio_provider.dart';
import 'models/vt100_models.dart';
import 'terminal_agent_tool_dispatcher.dart';
import 'terminal_completion_helper.dart';
import 'terminal_vt100_client.dart';
import 'terminal_workspace_command_runner.dart';
import 'widgets/terminal_command_block_card.dart';
import 'widgets/terminal_header_bar.dart';
import 'widgets/terminal_input_footer.dart';
import 'widgets/terminal_scrollback_body.dart';
import 'widgets/terminal_toolbar.dart';
import 'widgets/terminal_vt100_view.dart';

export '../studio/models/studio_tab.dart';
export 'models/vt100_models.dart';
export 'terminal_agent_tool_dispatcher.dart';
export 'terminal_input_assist_helper.dart';
export 'terminal_vt100_client.dart';
export 'terminal_workspace_command_runner.dart';
export 'widgets/terminal_command_block_card.dart';
export 'widgets/terminal_completion_popup.dart';
export 'widgets/terminal_empty_session_deck.dart';
export 'widgets/terminal_header_bar.dart';
export 'widgets/terminal_input_bar.dart';
export 'widgets/terminal_input_footer.dart';
export 'widgets/terminal_toolbar.dart';
export 'widgets/terminal_vt100_grid_row.dart';
export 'widgets/terminal_vt100_view.dart';

/// Interactive user terminal & Python 3.12 REPL pane (`StudioTab.terminal`).
class UserTerminalPane extends ConsumerStatefulWidget {
  final String sessionId;
  final String cwd;
  final List<String> scrollbackLines;
  final List<TerminalCommandBlock> blocks;
  final TerminalEngineKind initialEngine;
  final bool initialSharedWithAgent;
  final List<String> sessionTabs;
  final int? focusedBlockId;
  final ValueChanged<String>? onSubmitCommand;
  final void Function(String sessionId, int startLine, int endLine)?
      onAttachLines;
  final ValueChanged<TerminalEngineKind>? onEngineChanged;
  final ValueChanged<bool>? onShareWithAgentChanged;
  final VoidCallback? onNewSession;
  final VoidCallback? onClear;
  final ValueChanged<int>? onStopBlock;
  final void Function(DiagnosticSlice slice, StudioTab targetTab)?
      onDiagnosticTap;
  final void Function(TerminalCommandBlock block, String prefillPrompt)?
      onFixWithAi;
  final ValueChanged<TerminalCommandBlock>? onAttachBlock;

  final bool? iosAppStoreRestricted;
  final bool initialLiveVt100;
  final String? initialVt100Program;
  final List<String> initialVt100Args;
  final Duration vt100PollInterval;
  final GlobalKey<TerminalVt100ViewState>? vt100ViewKey;

  const UserTerminalPane(
      {super.key,
      required this.sessionId,
      required this.cwd,
      this.scrollbackLines = const <String>[],
      this.blocks = const <TerminalCommandBlock>[],
      this.initialEngine = kIsWeb
          ? TerminalEngineKind.flmBox
          : TerminalEngineKind.sandboxedShell,
      this.initialSharedWithAgent = true,
      this.sessionTabs = const <String>[],
      this.focusedBlockId,
      this.onSubmitCommand,
      this.onAttachLines,
      this.onEngineChanged,
      this.onShareWithAgentChanged,
      this.onNewSession,
      this.onClear,
      this.onStopBlock,
      this.onDiagnosticTap,
      this.onFixWithAi,
      this.onAttachBlock,
      this.iosAppStoreRestricted,
      this.initialLiveVt100 = false,
      this.initialVt100Program,
      this.initialVt100Args = const <String>[],
      this.vt100PollInterval = TerminalVt100View.defaultPollInterval,
      this.vt100ViewKey});

  @override
  ConsumerState<UserTerminalPane> createState() => _UserTerminalPaneState();
}

class _UserTerminalPaneState extends ConsumerState<UserTerminalPane> {
  static const int _initialLocalBlockIdFloor = 999;
  static const int _interruptedExitCode = 130;
  static const int _defaultAttachLineCount = 20;
  static const Duration _liveStreamPollInterval = Duration(milliseconds: 40);

  late final TerminalSyntaxTextEditingController _controller;
  final FocusNode _inputFocusNode = FocusNode();
  final ScrollController _scrollController = ScrollController();
  final List<String> _commandHistory = <String>[];
  final List<TerminalCommandBlock> _localBlocks = <TerminalCommandBlock>[];
  int _historyCursor = -1;
  String _draftBeforeHistory = '';
  String _searchQuery = '';
  bool _searchVisible = false;
  late TerminalEngineKind _activeEngine;
  late bool _sharedWithAgent;
  late String _liveCwd;
  bool _cleared = false;
  bool? _allBlocksFoldedOverride;
  final Map<int, bool> _blockCollapsedOverrides = <int, bool>{};
  final Map<int, TerminalCommandBlock> _blockMutations =
      <int, TerminalCommandBlock>{};
  final Map<int, int> _arrivalOrder = <int, int>{};
  int _arrivalCounter = 0;
  final Map<int, GlobalKey> _blockKeys = <int, GlobalKey>{};
  bool _pinnedToBottom = true;
  bool _hasScrollbackContent = false;
  String? _rustPtySessionId;
  int _lastStreamSeq = 0;
  Future<String?>? _pendingSessionOpen;
  Timer? _activeStreamTimer;
  int? _lastViewportCols;
  int? _lastViewportRows;
  (String, int, int)? _lastDispatchedResize;
  List<String> _asyncRustSuggestions = const <String>[];
  String _asyncSuggestionInput = '';
  bool _reverseSearchVisible = false;
  String _reverseSearchQuery = '';
  int _reverseSearchSkip = 0;
  final TextEditingController _reverseSearchController =
      TextEditingController();
  late bool _liveVt100Active;
  String? _overrideVt100Program;
  List<String> _overrideVt100Args = const <String>[];
  Vt100FrameSnapshot? _latestVt100Frame;
  late final GlobalKey<TerminalVt100ViewState> _vt100Key;

  bool get _isLiveVt100Visible =>
      _liveVt100Active && _activeEngine == TerminalEngineKind.ptyHost;

  @override
  void initState() {
    super.initState();
    _activeEngine = (kIsWeb &&
            widget.initialEngine != TerminalEngineKind.flmBox &&
            widget.initialEngine != TerminalEngineKind.montyRepl)
        ? TerminalEngineKind.flmBox
        : widget.initialEngine;
    _sharedWithAgent = widget.initialSharedWithAgent;
    _liveCwd = widget.cwd;
    _liveVt100Active =
        widget.initialLiveVt100 && _activeEngine == TerminalEngineKind.ptyHost;
    _vt100Key = widget.vt100ViewKey ?? GlobalKey<TerminalVt100ViewState>();
    _controller =
        TerminalSyntaxTextEditingController(engineKind: _activeEngine);
    _controller.addListener(_onInputChanged);
    TerminalAgentToolDispatcher.liveBlocksNotifier
        .addListener(_onLiveAgentBlocksChanged);
    _scrollController.addListener(_onScroll);
    InlineTasksTerminalRegistry.registerIfMatching(this, widget.sessionId);
    _tryAttachRustPtySession();
  }

  void _onInputChanged() {
    if (!mounted) return;
    final String text = _controller.text;
    setState(() {
      if (text != _asyncSuggestionInput) {
        _asyncRustSuggestions = const <String>[];
      }
    });
    if (TerminalWorkspaceCommandRunner.isRustPtyInitialized &&
        text.trim().isNotEmpty &&
        text != _asyncSuggestionInput) {
      _refreshAsyncRustCompletions(text);
    }
  }

  void _refreshAsyncRustCompletions(String snapshotText) {
    final TerminalEngineKind snapEngine = _activeEngine;
    final String? sid = _rustPtySessionId;
    unawaited(TerminalWorkspaceCommandRunner.completeInputAsync(
            engineId: snapEngine.wireName, sessionId: sid, line: snapshotText)
        .then((List<String> items) {
      if (!mounted ||
          _controller.text != snapshotText ||
          _activeEngine != snapEngine) {
        return;
      }
      setState(() {
        _asyncSuggestionInput = snapshotText;
        _asyncRustSuggestions = items
            .take(TerminalCompletionHelper.maxAutocompleteSuggestions)
            .toList(growable: false);
      });
    }));
  }

  String? _currentReverseHistoryMatch() =>
      TerminalCompletionHelper.findReverseHistoryMatch(
        _commandHistory,
        query: _reverseSearchQuery,
        skip: _reverseSearchSkip,
      );

  void _resetReverseSearch({required bool visible}) {
    _reverseSearchVisible = visible;
    _reverseSearchQuery = '';
    _reverseSearchSkip = 0;
    _reverseSearchController.clear();
  }

  void _toggleReverseHistorySearch() => setState(() {
        if (!_reverseSearchVisible) {
          _resetReverseSearch(visible: true);
        } else {
          _reverseSearchSkip++;
        }
      });

  void _acceptReverseHistoryMatch() {
    final matched = _currentReverseHistoryMatch();
    setState(() {
      _resetReverseSearch(visible: false);
      if (matched != null) {
        _controller.text = matched;
        _controller.selection =
            TextSelection.fromPosition(TextPosition(offset: matched.length));
      }
    });
    _inputFocusNode.requestFocus();
  }

  void _cancelReverseHistorySearch() {
    setState(() => _resetReverseSearch(visible: false));
    _inputFocusNode.requestFocus();
  }

  void _onScroll() {
    if (!_scrollController.hasClients || !_hasScrollbackContent) return;
    final pos = _scrollController.position;
    final pinned = pos.maxScrollExtent - pos.pixels <=
        TerminalConstants.stickToBottomThreshold;
    if (pinned != _pinnedToBottom) setState(() => _pinnedToBottom = pinned);
  }

  void _scheduleStickToBottom({required bool isEmptyDeckVisible}) {
    if (isEmptyDeckVisible) return;
    if (!_pinnedToBottom) return;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted ||
          !_pinnedToBottom ||
          !_hasScrollbackContent ||
          !_scrollController.hasClients) {
        return;
      }
      final pos = _scrollController.position;
      if (pos.pixels < pos.maxScrollExtent) {
        _scrollController.jumpTo(pos.maxScrollExtent);
      }
    });
  }

  void _jumpToLatest() {
    setState(() => _pinnedToBottom = true);
    if (_scrollController.hasClients) {
      unawaited(_scrollController.animateTo(
          _scrollController.position.maxScrollExtent,
          duration: const Duration(milliseconds: 220),
          curve: Curves.easeOutCubic));
    }
  }

  void _jumpToBlock(TerminalCommandBlock block) {
    setState(() => _blockCollapsedOverrides[block.id] = false);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      final ctx = _blockKeys[block.id]?.currentContext;
      if (ctx != null && ctx.mounted) {
        unawaited(Scrollable.ensureVisible(ctx,
            duration: const Duration(milliseconds: 220),
            alignmentPolicy: ScrollPositionAlignmentPolicy.keepVisibleAtEnd));
      }
    });
  }

  void _toggleSearch({bool? visible}) {
    setState(() {
      _searchVisible = visible ?? !_searchVisible;
      if (!_searchVisible) _searchQuery = '';
    });
    if (!_searchVisible) _inputFocusNode.requestFocus();
  }

  KeyEventResult _onPaneKey(FocusNode node, KeyEvent event) {
    if (event is! KeyDownEvent) return KeyEventResult.ignored;
    final kb = HardwareKeyboard.instance;
    final key = event.logicalKey;
    if ((kb.isControlPressed || kb.isMetaPressed) &&
        key == LogicalKeyboardKey.keyF) {
      _toggleSearch(visible: true);
      return KeyEventResult.handled;
    }
    if (kb.isControlPressed && key == LogicalKeyboardKey.keyR) {
      _toggleReverseHistorySearch();
      return KeyEventResult.handled;
    }
    if (kb.isControlPressed && key == LogicalKeyboardKey.keyL) {
      _clearConsole();
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.escape && _reverseSearchVisible) {
      _cancelReverseHistorySearch();
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.escape && _searchVisible) {
      _toggleSearch(visible: false);
      return KeyEventResult.handled;
    }
    return KeyEventResult.ignored;
  }

  void _handleCtrlC() {
    if (_controller.text.isNotEmpty) {
      setState(() {
        _controller.clear();
        _historyCursor = -1;
        _draftBeforeHistory = '';
      });
      return;
    }
    final running = _resolveMergedBlocks()
        .where((b) => b.status == TerminalBlockStatus.running)
        .lastOrNull;
    if (running != null) _handleStopBlock(running.id);
  }

  void _clearConsole() {
    if (_isLiveVt100Visible) {
      unawaited(_vt100Key.currentState?.sendRaw('\x0c'));
      widget.onClear?.call();
      return;
    }
    setState(() {
      _cleared = true;
      _localBlocks.clear();
      _blockMutations.clear();
      _pinnedToBottom = true;
    });
    TerminalAgentToolDispatcher.resetLiveBlocks();
    try {
      ref.read(agentConsoleBridgeProvider.notifier).clear();
    } on StateError catch (err) {
      debugPrint('[UserTerminalPane] standalone clear without scope: $err');
    }
    widget.onClear?.call();
  }

  void _onLiveAgentBlocksChanged() {
    if (mounted) setState(() => _cleared = false);
  }

  void _tryAttachRustPtySession() {
    if (!TerminalWorkspaceCommandRunner.isRustPtyInitialized) return;
    final oldSid = _rustPtySessionId;
    _activeStreamTimer?.cancel();
    _activeStreamTimer = null;
    _rustPtySessionId = null;
    _pendingSessionOpen = null;
    _lastDispatchedResize = null;
    _lastStreamSeq = 0;
    if (oldSid != null) {
      unawaited(TerminalWorkspaceCommandRunner.closeRustPtySession(oldSid));
    }
    if (_isLiveVt100Visible) return;
    final openedCwd = _liveCwd;
    final openedCols =
        _lastViewportCols ?? TerminalWorkspaceCommandRunner.defaultPtyCols;
    final openedRows =
        _lastViewportRows ?? TerminalWorkspaceCommandRunner.defaultPtyRows;
    final opening = TerminalWorkspaceCommandRunner.openRustEngineSession(
        engine: _activeEngine,
        cwd: openedCwd,
        shareWithAgent: _sharedWithAgent,
        cols: openedCols,
        rows: openedRows);
    _pendingSessionOpen = opening;
    unawaited(opening.then<void>((sid) async {
      if (!mounted || sid == null || !identical(_pendingSessionOpen, opening)) {
        if (sid != null) {
          unawaited(TerminalWorkspaceCommandRunner.closeRustPtySession(sid));
        }
        return;
      }
      _rustPtySessionId = sid;
      _pendingSessionOpen = null;
      _lastDispatchedResize = (sid, openedCols, openedRows);
      final latestCols = _lastViewportCols;
      final latestRows = _lastViewportRows;
      if (latestCols != null &&
          latestRows != null &&
          (latestCols != openedCols || latestRows != openedRows)) {
        _dispatchPtyResize(sid, cols: latestCols, rows: latestRows);
      }
      if (_liveCwd != openedCwd) _syncRustSessionCwd(_liveCwd);
      final initialChunks =
          await TerminalWorkspaceCommandRunner.streamDecodedChunks(sid,
              sinceSeq: _lastStreamSeq);
      if (!mounted || initialChunks.isEmpty || _localBlocks.isEmpty) return;
      final (outDelta, _, nextSeq) =
          TerminalCompletionHelper.reduceStreamChunks(initialChunks,
              lastSeq: _lastStreamSeq);
      _lastStreamSeq = nextSeq;
      if (outDelta.isEmpty) return;
      setState(() {
        final last = _localBlocks.last;
        _localBlocks[_localBlocks.length - 1] =
            TerminalCompletionHelper.copyBlock(
          last,
          stdout: last.stdout.isEmpty ? outDelta : '${last.stdout}\n$outDelta',
        );
      });
    }, onError: (Object err, StackTrace st) {
      debugPrint('[UserTerminalPane] Rust session open error: $err\n$st');
    }));
  }

  TerminalCommandBlock? _findMergedBlock(int blockId) =>
      _resolveMergedBlocks().where((b) => b.id == blockId).firstOrNull;

  void _syncRustSessionCwd(String targetCwd) {
    final String? sid = _rustPtySessionId;
    if (sid == null) return;
    unawaited(TerminalWorkspaceCommandRunner.setRustSessionCwd(sid, targetCwd)
        .then<void>((String? updated) {
      if (!mounted ||
          _rustPtySessionId != sid ||
          updated == null ||
          updated.isEmpty ||
          updated == _liveCwd) {
        return;
      }
      setState(() => _liveCwd = updated);
    }, onError: (Object err, StackTrace st) {
      debugPrint('[UserTerminalPane] setRustSessionCwd error: $err\n$st');
    }));
  }

  void _onViewportConstraints(BoxConstraints constraints) {
    final (int, int)? grid =
        TerminalCompletionHelper.computeViewportGrid(constraints);
    if (grid == null) return;
    _lastViewportCols = grid.$1;
    _lastViewportRows = grid.$2;
    final String? sid = _rustPtySessionId;
    if (sid != null) {
      _dispatchPtyResize(sid, cols: grid.$1, rows: grid.$2);
    }
  }

  void _dispatchPtyResize(String sid, {required int cols, required int rows}) {
    final (String, int, int) next = (sid, cols, rows);
    if (_lastDispatchedResize == next) return;
    _lastDispatchedResize = next;
    unawaited(TerminalWorkspaceCommandRunner.resizeRustPty(sid,
            cols: cols, rows: rows)
        .then<void>((_) {}, onError: (Object err, StackTrace st) {
      debugPrint('[UserTerminalPane] resizeRustPty error: $err\n$st');
    }));
  }

  void _applyStreamedChunksToRunningBlock(
      int blockId, List<TerminalStreamChunk> chunks) {
    if (chunks.isEmpty || !mounted) return;
    final (String outDelta, String errDelta, int nextSeq) =
        TerminalCompletionHelper.reduceStreamChunks(chunks,
            lastSeq: _lastStreamSeq);
    _lastStreamSeq = nextSeq;
    if (outDelta.isEmpty && errDelta.isEmpty) return;
    final int idx =
        _localBlocks.indexWhere((TerminalCommandBlock b) => b.id == blockId);
    if (idx < 0 || _localBlocks[idx].status != TerminalBlockStatus.running) {
      return;
    }
    setState(() {
      final cur = _localBlocks[idx];
      _localBlocks[idx] = TerminalCompletionHelper.copyBlock(cur,
          stdout: '${cur.stdout}$outDelta', stderr: '${cur.stderr}$errDelta');
    });
  }

  @override
  void didUpdateWidget(covariant UserTerminalPane oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.sessionId != widget.sessionId) {
      InlineTasksTerminalRegistry.registerIfMatching(this, widget.sessionId);
    }
    if (oldWidget.cwd != widget.cwd) {
      _liveCwd = widget.cwd;
      _syncRustSessionCwd(widget.cwd);
    }
    if (oldWidget.blocks != widget.blocks) {
      _blockMutations.clear();
    }
    if (oldWidget.blocks.length != widget.blocks.length ||
        oldWidget.scrollbackLines.length != widget.scrollbackLines.length) {
      _cleared = false;
    }
  }

  @override
  void dispose() {
    InlineTasksTerminalRegistry.unregister(this);
    _activeStreamTimer?.cancel();
    _activeStreamTimer = null;
    TerminalAgentToolDispatcher.liveBlocksNotifier
        .removeListener(_onLiveAgentBlocksChanged);
    final String? sid = _rustPtySessionId;
    _rustPtySessionId = null;
    _pendingSessionOpen = null;
    _lastDispatchedResize = null;
    if (sid != null) {
      _rustPtySessionId = null;
      unawaited(TerminalWorkspaceCommandRunner.closeRustPtySession(sid));
    }
    _scrollController.dispose();
    _reverseSearchController.dispose();
    _inputFocusNode.dispose();
    _controller.dispose();
    super.dispose();
  }

  void _cycleHistory(int delta) {
    if (_commandHistory.isEmpty) {
      return;
    }
    if (_historyCursor == -1) {
      _draftBeforeHistory = _controller.text;
      _historyCursor = _commandHistory.length;
    }
    final int nextIdx =
        (_historyCursor + delta).clamp(0, _commandHistory.length);
    setState(() {
      _historyCursor = nextIdx;
      _controller.text = _historyCursor == _commandHistory.length
          ? _draftBeforeHistory
          : _commandHistory[_historyCursor];
      _controller.selection = TextSelection.fromPosition(
          TextPosition(offset: _controller.text.length));
    });
  }

  Future<void> _submitLine(String rawValue) async {
    final normalizedBlock =
        TerminalCommandHelpers.normalizeSnippetPreservingIndentation(rawValue);
    _historyCursor = -1;
    _draftBeforeHistory = '';
    if (normalizedBlock.isEmpty) {
      widget.onSubmitCommand?.call(rawValue);
      _controller.clear();
      return;
    }
    if (_commandHistory.isEmpty || _commandHistory.last != normalizedBlock) {
      _commandHistory.add(normalizedBlock);
    }
    if (_activeEngine == TerminalEngineKind.ptyHost &&
        TerminalVt100Client.isSupported) {
      final tuiCmd = TerminalCompletionHelper.parseInteractiveTuiCommand(
          normalizedBlock.trim());
      if (tuiCmd != null) {
        setState(() {
          _controller.clear();
          _overrideVt100Program = tuiCmd.$1;
          _overrideVt100Args = tuiCmd.$2;
          _liveVt100Active = true;
        });
        _tryAttachRustPtySession();
        widget.onSubmitCommand?.call(rawValue);
        return;
      }
    }
    final commandCwd = _liveCwd;
    final maxExistingId = <TerminalCommandBlock>[
      if (!_cleared) ...widget.blocks,
      ..._localBlocks
    ].fold<int>(_initialLocalBlockIdFloor, (m, b) => b.id > m ? b.id : m);
    final nextId = maxExistingId + 1;
    final engine = _activeEngine;
    final blockNumber = _localBlocks.length + 1;
    setState(() {
      _cleared = false;
      _pinnedToBottom = true;
      _controller.clear();
      _localBlocks.add(TerminalCommandBlock(
          id: nextId,
          command: normalizedBlock,
          cwd: commandCwd,
          exitCode: null,
          engine: engine,
          status: TerminalBlockStatus.running,
          origin: TerminalExecutionOrigin.userInteractive));
    });
    widget.onSubmitCommand?.call(rawValue);
    var activeSid = _rustPtySessionId;
    final pendingOpen = _pendingSessionOpen;
    if (activeSid == null && pendingOpen != null) {
      try {
        activeSid = await pendingOpen;
      } on Object {
        activeSid = null;
      }
    }
    final stopwatch = Stopwatch()..start();
    var execCompleted = false;
    var streamPollInFlight = false;
    _activeStreamTimer?.cancel();
    _activeStreamTimer = null;
    if (activeSid != null) {
      final streamSid = activeSid;
      _activeStreamTimer = Timer.periodic(_liveStreamPollInterval, (timer) {
        if (!mounted || execCompleted || _rustPtySessionId != streamSid) {
          timer.cancel();
          return;
        }
        if (streamPollInFlight) return;
        streamPollInFlight = true;
        unawaited(TerminalWorkspaceCommandRunner.streamDecodedChunks(streamSid,
                sinceSeq: _lastStreamSeq)
            .then<void>((liveChunks) {
          streamPollInFlight = false;
          if (!mounted || execCompleted || _rustPtySessionId != streamSid) {
            return;
          }
          _applyStreamedChunksToRunningBlock(nextId, liveChunks);
        }, onError: (Object err, StackTrace st) {
          streamPollInFlight = false;
          debugPrint('[UserTerminalPane] live stream poll error: $err\n$st');
        }));
      });
    }
    final TerminalCommandExecutionResult execResult;
    try {
      execResult = await TerminalWorkspaceCommandRunner.executeAsync(
          ref: ref,
          rawCommand: normalizedBlock,
          currentCwd: commandCwd,
          activeEngine: engine,
          blockNumber: blockNumber,
          ptySessionId: activeSid,
          shareWithAgent: _sharedWithAgent);
    } finally {
      execCompleted = true;
      _activeStreamTimer?.cancel();
      _activeStreamTimer = null;
    }
    stopwatch.stop();
    if (activeSid != null && mounted && _rustPtySessionId == activeSid) {
      final drainSid = activeSid;
      unawaited(TerminalWorkspaceCommandRunner.streamDecodedChunks(drainSid,
              sinceSeq: _lastStreamSeq)
          .then<void>((trailing) {
        for (final item in trailing) {
          if (item case TerminalDecodedChunk(:final seq)
              when seq > _lastStreamSeq) {
            _lastStreamSeq = seq;
          }
        }
      }, onError: (Object err, StackTrace st) {
        debugPrint('[UserTerminalPane] stream cursor sync error: $err\n$st');
      }));
    }
    if (!mounted) return;
    final resolvedDuration = execResult.elapsedMs > 0
        ? execResult.elapsedMs
        : stopwatch.elapsedMilliseconds;
    setState(() {
      _liveCwd = execResult.updatedCwd;
      final idx = _localBlocks.indexWhere((b) => b.id == nextId);
      final finished = TerminalCommandBlock(
          id: nextId,
          command: normalizedBlock,
          cwd: commandCwd,
          stdout: execResult.stdout,
          stderr: execResult.stderr,
          exitCode: execResult.exitCode,
          durationMs: resolvedDuration,
          engine: execResult.engine ?? engine,
          status: execResult.exitCode == 0
              ? TerminalBlockStatus.succeeded
              : TerminalBlockStatus.failed,
          origin: TerminalExecutionOrigin.userInteractive,
          diagnostics: execResult.diagnostics);
      idx >= 0
          ? _localBlocks[idx] = finished
          : (!_cleared ? _localBlocks.add(finished) : null);
    });
    try {
      unawaited(ref.read(projectProvider.notifier).reloadDirectory());
    } on StateError catch (err) {
      debugPrint('[UserTerminalPane] reloadDirectory skipped: $err');
    }
  }

  void _sendCtrlZ() {
    widget.onSubmitCommand?.call('ctrl+z');
  }

  List<TerminalCommandBlock> _resolveMergedBlocks(
      {List<TerminalCommandBlock> studioBlocks = const <TerminalCommandBlock>[],
      List<TerminalCommandBlock> bridgeBlocks =
          const <TerminalCommandBlock>[]}) {
    return TerminalCompletionHelper.mergeChronologicalBlocks(
        cleared: _cleared,
        widgetBlocks: widget.blocks,
        studioBlocks: studioBlocks,
        bridgeBlocks: bridgeBlocks,
        localBlocks: _localBlocks,
        blockMutations: _blockMutations,
        arrivalOrder: _arrivalOrder,
        nextArrivalIndex: () => _arrivalCounter++);
  }

  void _attachLastLines([int count = _defaultAttachLineCount]) {
    final Vt100FrameSnapshot? vtFrame = _isLiveVt100Visible
        ? (_vt100Key.currentState?.currentFrame ?? _latestVt100Frame)
        : null;
    final List<String> lines = TerminalCompletionHelper.resolveAttachableLines(
        vt100PlainText: vtFrame?.plainText(),
        activeScrollback: _cleared ? const <String>[] : widget.scrollbackLines,
        activeBlocks: _resolveMergedBlocks());
    final int total = lines.length;
    if (total == 0) {
      return;
    }
    final int startLine = (total - count + 1).clamp(1, total);
    if (widget.onAttachLines != null) {
      widget.onAttachLines!(widget.sessionId, startLine, total);
      return;
    }
    final String snippet = lines.sublist(startLine - 1, total).join('\n');
    ref.read(composerProvider.notifier).addReference(TrajectoryRef.toolCall(
        toolCallId: '${widget.sessionId}:$startLine-$total',
        toolName: 'Terminal ${widget.sessionId} L$startLine-$total',
        summary: snippet));
  }

  void _handleStopBlock(int blockId) {
    TerminalAgentToolDispatcher.stopBlock(blockId, widgetRef: ref);
    if (widget.onStopBlock != null) {
      widget.onStopBlock!(blockId);
      return;
    }
    setState(() {
      final target = _findMergedBlock(blockId);
      if (target != null && target.status == TerminalBlockStatus.running) {
        _blockMutations[blockId] = TerminalCompletionHelper.copyBlock(target,
            stderr:
                target.stderr.isEmpty ? '[Interrupted by user]' : target.stderr,
            exitCode: _interruptedExitCode,
            status: TerminalBlockStatus.failed);
      }
    });
    final String? sid = _rustPtySessionId;
    if (sid != null) {
      unawaited(TerminalWorkspaceCommandRunner.interruptRustPtySession(sid));
    }
  }

  void _switchEngine(TerminalEngineKind nextEngine) {
    final bool changed = _activeEngine != nextEngine;
    setState(() {
      _activeEngine = nextEngine;
      _controller.engineKind = nextEngine;
      if (nextEngine != TerminalEngineKind.ptyHost) {
        _liveVt100Active = false;
      }
    });
    if (changed) {
      _tryAttachRustPtySession();
      widget.onEngineChanged?.call(nextEngine);
    }
  }

  void _toggleLiveVt100(bool nextActive) {
    if (_liveVt100Active == nextActive) return;
    setState(() {
      _liveVt100Active = nextActive;
      if (!nextActive) {
        _overrideVt100Program = null;
        _overrideVt100Args = const <String>[];
        _latestVt100Frame = null;
      }
    });
    _tryAttachRustPtySession();
  }

  void _onVt100FrameUpdated(Vt100FrameSnapshot frame) {
    final String? nextCwd = frame.cwd;
    final bool cwdChanged =
        nextCwd != null && nextCwd.isNotEmpty && nextCwd != _liveCwd;
    if (cwdChanged || _latestVt100Frame == null) {
      setState(() {
        _latestVt100Frame = frame;
        if (cwdChanged) {
          _liveCwd = nextCwd;
        }
      });
    } else {
      _latestVt100Frame = frame;
    }
  }

  void _handleLoadBlockIntoConsole(TerminalCommandBlock block) {
    _switchEngine(TerminalCompletionHelper.resolveBlockConsoleEngine(block));
    setState(() {
      _controller.text = block.command;
      _controller.selection = TextSelection.fromPosition(
          TextPosition(offset: _controller.text.length));
    });
    _inputFocusNode.requestFocus();
  }

  void _handleInteractWithLiveAgentBlock(TerminalCommandBlock block) {
    setState(() => _blockCollapsedOverrides[block.id] = false);
    _switchEngine(TerminalCompletionHelper.resolveBlockConsoleEngine(block));
    _inputFocusNode.requestFocus();
  }

  void _handleSendStdinToBlock(int blockId, String input) {
    unawaited(_dispatchStdinToBlock(blockId, input));
  }

  Future<void> _dispatchStdinToBlock(int blockId, String input) async {
    final normalized =
        TerminalCommandHelpers.normalizeSnippetPreservingIndentation(input);
    if (normalized.isEmpty) return;
    final initialTarget = _findMergedBlock(blockId);
    final isPython =
        initialTarget?.origin == TerminalExecutionOrigin.agentPython ||
            initialTarget?.engine == TerminalEngineKind.montyRepl;
    final engine = isPython
        ? TerminalEngineKind.montyRepl
        : (initialTarget?.engine ?? _activeEngine);
    final matchingSid = _activeEngine == engine ? _rustPtySessionId : null;
    final execRes =
        await TerminalAgentToolDispatcher.sendInputToRunningBlockAsync(
            blockId: blockId,
            input: normalized,
            engine: engine,
            currentCwd: initialTarget?.cwd ?? _liveCwd,
            ptySessionId: matchingSid,
            widgetRef: ref);
    if (!mounted) return;
    final latestTarget = _findMergedBlock(blockId);
    final echoed = execRes.stdout.isNotEmpty
        ? '> $normalized\n${execRes.stdout}'
        : '> $normalized';
    setState(() {
      _liveCwd = execRes.updatedCwd;
      if (latestTarget != null && !latestTarget.stdout.endsWith(echoed)) {
        _blockMutations[blockId] = TerminalCompletionHelper.copyBlock(
            latestTarget,
            cwd: execRes.updatedCwd,
            stdout: latestTarget.stdout.isEmpty
                ? echoed
                : '${latestTarget.stdout}\n$echoed',
            stderr: execRes.stderr.isEmpty
                ? latestTarget.stderr
                : (latestTarget.stderr.isEmpty
                    ? execRes.stderr
                    : '${latestTarget.stderr}\n${execRes.stderr}'),
            diagnostics: execRes.diagnostics.isEmpty
                ? latestTarget.diagnostics
                : <DiagnosticSlice>[
                    ...latestTarget.diagnostics,
                    ...execRes.diagnostics
                  ]);
      }
    });
  }

  void _openLoopbackPreviewInStudio(TerminalLoopbackEndpoint endpoint) =>
      TerminalVenvAndPreviewHelper.openLoopbackEndpointInStudio(
          context: context, ref: ref, endpoint: endpoint);

  void _handleAttachBlock(TerminalCommandBlock block) {
    if (widget.onAttachBlock != null) return widget.onAttachBlock!(block);
    final summary = <String>[
      '\$ ${block.command}',
      if (block.stdout.isNotEmpty) block.stdout,
      if (block.stderr.isNotEmpty) block.stderr,
    ].join('\n');
    ref.read(composerProvider.notifier).addReference(TrajectoryRef.toolCall(
        toolCallId: 'term_block_${block.id}',
        toolName: block.command,
        summary: summary));
  }

  @override
  Widget build(BuildContext context) {
    final baseTheme = Theme.of(context);
    final consoleTheme = TerminalConstants.buildConsoleTheme(baseTheme);
    final normalized = _searchQuery.trim().toLowerCase();
    var studioBlocks = const <TerminalCommandBlock>[];
    var bridgeBlocks = const <TerminalCommandBlock>[];
    var snapshotScrollback = const <String>[];
    var workspaceItems = const <ProjectFileItem>[];
    try {
      final studioState = ref.watch(studioProvider);
      studioBlocks = TerminalAgentToolDispatcher.blocksFromStudioSnapshot(
          studioState.workspaceSnapshot);
      final rawSnap = studioState.workspaceSnapshot?.scrollback ?? '';
      if (rawSnap.trim().isNotEmpty) {
        snapshotScrollback = rawSnap.trimRight().split('\n');
      }
      bridgeBlocks = ref.watch(agentConsoleBridgeProvider);
      workspaceItems = ref.watch(projectProvider.select((s) => s.currentFiles));
    } on StateError catch (err) {
      debugPrint('[UserTerminalPane] standalone render without scope: $err');
    }
    final activeScrollback = _cleared
        ? const <String>[]
        : (widget.scrollbackLines.isNotEmpty
            ? widget.scrollbackLines
            : snapshotScrollback);
    final filteredLines =
        TerminalCompletionHelper.filterLines(activeScrollback, normalized);
    final activeBlocks = _resolveMergedBlocks(
        studioBlocks: studioBlocks, bridgeBlocks: bridgeBlocks);
    final filteredBlocks =
        TerminalCompletionHelper.filterBlocks(activeBlocks, normalized);
    final liveAgentBlock = activeBlocks
        .where((b) =>
            b.origin != TerminalExecutionOrigin.userInteractive &&
            b.status == TerminalBlockStatus.running)
        .lastOrNull;
    final vtFrame = _isLiveVt100Visible
        ? (_vt100Key.currentState?.currentFrame ?? _latestVt100Frame)
        : null;
    final totalCount = _isLiveVt100Visible
        ? (vtFrame?.rowsData.length ?? 0)
        : (activeBlocks.isNotEmpty
            ? activeBlocks.length
            : activeScrollback.length);
    final matchCount = _isLiveVt100Visible
        ? (vtFrame?.countMatches(normalized) ?? 0)
        : (activeBlocks.isNotEmpty
            ? filteredBlocks.length
            : filteredLines.length);
    final isEmptyDeckVisible = filteredBlocks.isEmpty && filteredLines.isEmpty;
    _hasScrollbackContent = !isEmptyDeckVisible;
    final artifactBlocks = activeBlocks
        .where((b) => b.origin.isFileMutation || b.origin.isScriptExecution)
        .toList(growable: false);
    final showSearch = _searchVisible || _searchQuery.isNotEmpty;
    final canSuspendWithCtrlZ = widget.onSubmitCommand != null;
    final isRestrictedIos = widget.iosAppStoreRestricted ??
        (baseTheme.platform == TargetPlatform.iOS &&
            !const bool.fromEnvironment('IOS_RESTRICTED_FEATURES'));
    final venvState = TerminalVenvAndPreviewHelper.resolveVenvState(
        engine: _activeEngine,
        isRestrictedIos: isRestrictedIos,
        cwd: _liveCwd,
        workspaceItems: workspaceItems,
        blocks: activeBlocks);
    _scheduleStickToBottom(isEmptyDeckVisible: isEmptyDeckVisible);

    return Theme(
        data: consoleTheme,
        child: Focus(
            canRequestFocus: false,
            skipTraversal: true,
            onKeyEvent: _onPaneKey,
            child: Material(
                color: TerminalConstants.canvasBackground,
                child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: <Widget>[
                      if (liveAgentBlock != null)
                        TerminalLiveAgentBanner(
                            sessionId: widget.sessionId,
                            liveAgentBlock: liveAgentBlock,
                            onStopBlock: _handleStopBlock,
                            onInteractWithBlock:
                                _handleInteractWithLiveAgentBlock,
                            onJumpToBlock: _jumpToBlock),
                      _buildHeaderBar(
                          activeBlocks, activeScrollback, vtFrame, venvState),
                      if (artifactBlocks.isNotEmpty)
                        TerminalRunArtifactsBar(
                            sessionId: widget.sessionId,
                            artifactBlocks: artifactBlocks,
                            onArtifactTap: _jumpToBlock),
                      if (showSearch)
                        TerminalSearchBar(
                            sessionId: widget.sessionId,
                            query: _searchQuery,
                            matchCount: matchCount,
                            totalCount: totalCount,
                            autofocus: _searchVisible && _searchQuery.isEmpty,
                            onQueryChanged: (String q) =>
                                setState(() => _searchQuery = q),
                            onClose: () => _toggleSearch(visible: false)),
                      if (_reverseSearchVisible && !_isLiveVt100Visible)
                        TerminalReverseSearchBar(
                            sessionId: widget.sessionId,
                            controller: _reverseSearchController,
                            previewMatch: _currentReverseHistoryMatch(),
                            onQueryChanged: (String v) => setState(() {
                                  _reverseSearchQuery = v;
                                  _reverseSearchSkip = 0;
                                }),
                            onAccept: _acceptReverseHistoryMatch,
                            onCancel: _cancelReverseHistorySearch),
                      Expanded(
                          child: _buildMainViewport(
                              filteredBlocks: filteredBlocks,
                              filteredLines: filteredLines,
                              isEmptyDeckVisible: isEmptyDeckVisible,
                              canSuspendWithCtrlZ: canSuspendWithCtrlZ)),
                      if (!_isLiveVt100Visible)
                        _buildInputFooter(canSuspendWithCtrlZ)
                    ]))));
  }

  Widget _buildMainViewport({
    required List<TerminalCommandBlock> filteredBlocks,
    required List<String> filteredLines,
    required bool isEmptyDeckVisible,
    required bool canSuspendWithCtrlZ,
  }) {
    if (_isLiveVt100Visible) {
      return TerminalVt100View(
          key: _vt100Key,
          sessionId: widget.sessionId,
          cwd: _liveCwd,
          shareWithAgent: _sharedWithAgent,
          program: _overrideVt100Program ?? widget.initialVt100Program,
          args: _overrideVt100Program != null
              ? _overrideVt100Args
              : widget.initialVt100Args,
          pollInterval: widget.vt100PollInterval,
          searchQuery: _searchQuery,
          onFrameUpdated: _onVt100FrameUpdated);
    }
    return LayoutBuilder(builder: (context, box) {
      _onViewportConstraints(box);
      return Stack(children: <Widget>[
        Positioned.fill(
            child: TerminalScrollbackBody(
                sessionId: widget.sessionId,
                cwd: _liveCwd,
                searchQuery: _searchQuery,
                activeEngine: _activeEngine,
                scrollController: _scrollController,
                filteredBlocks: filteredBlocks,
                filteredLines: filteredLines,
                blockCollapsedOverrides: _blockCollapsedOverrides,
                allBlocksFoldedOverride: _allBlocksFoldedOverride,
                blockKeys: _blockKeys,
                onEngineChanged: _switchEngine,
                onCommandSelected: _submitLine,
                onBlockToggleCollapsed: (id, collapsed) =>
                    setState(() => _blockCollapsedOverrides[id] = collapsed),
                onStopBlock: _handleStopBlock,
                onSuspendBlock:
                    canSuspendWithCtrlZ ? (_) => _sendCtrlZ() : null,
                onDiagnosticTap: widget.onDiagnosticTap,
                onFixWithAi: (b, prefillPrompt) {
                  if (widget.onFixWithAi != null) {
                    widget.onFixWithAi!(b, prefillPrompt);
                    return;
                  }
                  ref.read(composerProvider.notifier).updateText(prefillPrompt);
                  if (ref.read(routerProvider).isSecondaryRoute) {
                    ref.read(routerProvider.notifier).openChat();
                  }
                  NotificationCoordinator.notifyFromSnackBar(
                    context,
                    const SnackBar(
                      content:
                          Text(TerminalConstants.repairPromptPrefilledNotice),
                      duration: Duration(seconds: 2),
                    ),
                  );
                },
                onAttachBlock: _handleAttachBlock,
                onLoadIntoConsole: _handleLoadBlockIntoConsole,
                onSendStdin: _handleSendStdinToBlock,
                onPreviewLoopbackUrl: _openLoopbackPreviewInStudio)),
        if (!_pinnedToBottom && !isEmptyDeckVisible)
          Positioned(
              right: 12,
              bottom: 10,
              child: TerminalJumpToLatestButton(
                  key: Key('terminal_jump_to_latest_${widget.sessionId}'),
                  onPressed: _jumpToLatest))
      ]);
    });
  }

  Widget _buildInputFooter(bool canSuspendWithCtrlZ) => TerminalInputFooter(
        sessionId: widget.sessionId,
        controller: _controller,
        focusNode: _inputFocusNode,
        activeEngine: _activeEngine,
        rustPtySessionId: _rustPtySessionId,
        cellNumber: _localBlocks.length + 1,
        commandHistory: _commandHistory,
        asyncRustSuggestions: _asyncRustSuggestions,
        asyncSuggestionInput: _asyncSuggestionInput,
        canSuspendWithCtrlZ: canSuspendWithCtrlZ,
        onSubmit: _submitLine,
        onCycleHistory: _cycleHistory,
        onCtrlC: _handleCtrlC,
        onCtrlZ: _sendCtrlZ,
        onCtrlR: _toggleReverseHistorySearch,
      );

  Widget _buildHeaderBar(
      List<TerminalCommandBlock> activeBlocks,
      List<String> activeScrollback,
      Vt100FrameSnapshot? vtFrame,
      TerminalPythonVenvState venvState) {
    final hasVt100Text =
        vtFrame != null && vtFrame.plainText().trim().isNotEmpty;
    return TerminalHeaderBar(
        sessionId: widget.sessionId,
        cwd: _liveCwd,
        sessionTabs: widget.sessionTabs,
        activeEngine: _activeEngine,
        sharedWithAgent: _sharedWithAgent,
        allBlocksFoldedOverride: _allBlocksFoldedOverride,
        hasEntries: hasVt100Text ||
            activeBlocks.isNotEmpty ||
            activeScrollback.isNotEmpty,
        iosAppStoreRestricted: widget.iosAppStoreRestricted,
        liveVt100Active: _isLiveVt100Visible,
        pythonVenvState: venvState,
        onCreatePythonVenv: venvState == TerminalPythonVenvState.absent
            ? () => unawaited(
                _submitLine(TerminalConstants.createPythonVenvCommand))
            : null,
        onToggleLiveVt100: _activeEngine == TerminalEngineKind.ptyHost &&
                TerminalVt100Client.isSupported
            ? _toggleLiveVt100
            : null,
        onNewSession: widget.onNewSession,
        onEngineChanged: _switchEngine,
        onShareWithAgentChanged: (nextVal) {
          setState(() => _sharedWithAgent = nextVal);
          for (final sid in <String?>[
            _rustPtySessionId,
            _vt100Key.currentState?.rustSessionId
          ]) {
            if (sid != null) {
              unawaited(
                  TerminalVt100Client.setSharedWithAgent(sid, shared: nextVal));
            }
          }
          widget.onShareWithAgentChanged?.call(nextVal);
        },
        onToggleFoldAll: () => setState(() {
              _allBlocksFoldedOverride = !(_allBlocksFoldedOverride ?? false);
              _blockCollapsedOverrides.clear();
            }),
        searchVisible: _searchVisible || _searchQuery.isNotEmpty,
        onToggleSearch: _toggleSearch,
        onClear: _clearConsole,
        onAttachLines: _attachLastLines);
  }
}
