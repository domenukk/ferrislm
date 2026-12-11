import 'dart:async';

import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/terminal_constants.dart';
import '../models/vt100_models.dart';
import '../terminal_vt100_client.dart';
import 'terminal_vt100_chrome.dart';
import 'terminal_vt100_grid_row.dart';

/// Live full-screen `VT100` / xterm terminal emulator surface (`vim`, `htop`, `less`, `python3 -i`).
class TerminalVt100View extends StatefulWidget {
  static const double fontSize = 12.5;
  static const double gridPaddingH = 10.0;
  static const double gridPaddingV = 6.0;
  static const double touchStripHeight = 32.0;
  static const int minCols = 24;
  static const int maxCols = 300;
  static const int minRows = 6;
  static const int maxRows = 140;
  static const Duration defaultPollInterval = Duration(milliseconds: 16);
  static const Duration warmIdlePollInterval = Duration(milliseconds: 180);
  static const Duration deepIdlePollInterval = Duration(milliseconds: 600);
  static const Duration cursorBlinkPeriod = Duration(milliseconds: 530);

  final String sessionId;
  final String cwd;
  final bool shareWithAgent;
  final String? program;
  final List<String> args;
  final Duration pollInterval;
  final String searchQuery;
  final ValueChanged<Vt100FrameSnapshot>? onFrameUpdated;

  const TerminalVt100View({
    super.key,
    required this.sessionId,
    required this.cwd,
    this.shareWithAgent = true,
    this.program,
    this.args = const <String>[],
    this.pollInterval = defaultPollInterval,
    this.searchQuery = '',
    this.onFrameUpdated,
  });

  @override
  State<TerminalVt100View> createState() => TerminalVt100ViewState();
}

class TerminalVt100ViewState extends State<TerminalVt100View>
    with TextInputClient {
  static const String _imeSentinel = '\u200B';
  static const TextEditingValue _imeSentinelValue = TextEditingValue(
    text: _imeSentinel,
    selection: TextSelection.collapsed(offset: _imeSentinel.length),
  );

  final FocusNode _focusNode = FocusNode(debugLabel: 'TerminalVt100Focus');
  TextInputConnection? _imeConnection;
  TextEditingValue _imeValue = _imeSentinelValue;
  String? _rustSessionId;
  Future<String?>? _openingFuture;
  Timer? _pollTimer;
  Timer? _blinkTimer;
  Duration _activePollPeriod = Duration.zero;
  int _consecutiveEmptyPolls = 0;
  bool _pollInFlight = false;
  bool _blinkVisible = true;
  Vt100FrameSnapshot? _frame;
  int _lastSeq = 0;
  int _lastClipboardSeq = 0;
  int _viewportCols = 80;
  int _viewportRows = 24;
  int _appliedCols = 0;
  int _appliedRows = 0;
  double _activeCellWidth = 7.55;
  double _activeCellHeight = 17.0;
  Vt100MouseButtonKind _pressedButton = Vt100MouseButtonKind.none;
  Vt100CellCoord? _lastPointerCell;
  Vt100CellCoord? _selectionAnchor;
  Vt100CellCoord? _selectionExtent;

  /// Latest rendered `VT100` frame snapshot.
  Vt100FrameSnapshot? get currentFrame => _frame;

  /// Active native Rust terminal session ID, once opened.
  String? get rustSessionId => _rustSessionId;

  /// Currently selected text when `mouseMode == none`, or empty string.
  String get selectedText {
    final Vt100FrameSnapshot? snap = _frame;
    final Vt100CellCoord? a = _selectionAnchor;
    final Vt100CellCoord? b = _selectionExtent;
    if (snap == null || a == null || b == null || a == b) {
      return '';
    }
    return snap.extractSelection(a, b);
  }

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted && _rustSessionId == null && _openingFuture == null) {
        _openSession();
      }
    });
  }

  @override
  void didUpdateWidget(covariant TerminalVt100View oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.sessionId != widget.sessionId ||
        oldWidget.program != widget.program) {
      _closeCurrentSession();
      _frame = null;
      _lastSeq = 0;
      _lastClipboardSeq = 0;
      _clearSelection();
      _openSession();
      return;
    }
    if (oldWidget.shareWithAgent != widget.shareWithAgent) {
      final String? sid = _rustSessionId;
      if (sid != null) {
        unawaited(
          TerminalVt100Client.setSharedWithAgent(
            sid,
            shared: widget.shareWithAgent,
          ),
        );
      }
    }
    if (oldWidget.pollInterval != widget.pollInterval) {
      _rearmPollTimer(widget.pollInterval);
    }
  }

  void _closeCurrentSession() {
    _pollTimer?.cancel();
    _pollTimer = null;
    _activePollPeriod = Duration.zero;
    _blinkTimer?.cancel();
    _blinkTimer = null;
    final String? sid = _rustSessionId;
    _rustSessionId = null;
    _openingFuture = null;
    if (sid != null) {
      unawaited(TerminalVt100Client.closeSession(sid));
    }
  }

  void _openSession() {
    final int openCols = _viewportCols;
    final int openRows = _viewportRows;
    _appliedCols = openCols;
    _appliedRows = openRows;
    final Future<String?> fut = TerminalVt100Client.openSession(
      cwd: widget.cwd,
      shareWithAgent: widget.shareWithAgent,
      cols: openCols,
      rows: openRows,
      program: widget.program,
      args: widget.args,
    );
    _openingFuture = fut;
    unawaited(
      fut.then((String? sid) async {
        if (!mounted || sid == null || !identical(_openingFuture, fut)) {
          if (sid != null) {
            await TerminalVt100Client.closeSession(sid);
          }
          return;
        }
        _rustSessionId = sid;
        _openingFuture = null;
        if (_viewportCols != _appliedCols || _viewportRows != _appliedRows) {
          final int syncCols = _viewportCols;
          final int syncRows = _viewportRows;
          _appliedCols = syncCols;
          _appliedRows = syncRows;
          await TerminalVt100Client.resize(
            sid,
            cols: syncCols,
            rows: syncRows,
          );
        }
        await pollNow();
        if (mounted && (_frame?.processAlive ?? true)) {
          _wakeActivePolling();
        }
      }),
    );
  }

  void _wakeActivePolling() {
    _consecutiveEmptyPolls = 0;
    if (widget.pollInterval <= Duration.zero) {
      return;
    }
    _rearmPollTimer(widget.pollInterval);
  }

  void _rearmPollTimer(Duration nextPeriod) {
    if (nextPeriod <= Duration.zero) {
      _pollTimer?.cancel();
      _pollTimer = null;
      _activePollPeriod = Duration.zero;
      return;
    }
    if (_pollTimer != null && _activePollPeriod == nextPeriod) {
      return;
    }
    _pollTimer?.cancel();
    _activePollPeriod = nextPeriod;
    _pollTimer = Timer.periodic(nextPeriod, (_) {
      unawaited(pollNow());
    });
  }

  void _syncBlinkTimer(Vt100FrameSnapshot snap) {
    final bool shouldBlink = snap.cursorBlink &&
        snap.cursorVisible &&
        snap.processAlive &&
        widget.pollInterval > Duration.zero;
    if (!shouldBlink) {
      _blinkTimer?.cancel();
      _blinkTimer = null;
      if (!_blinkVisible) {
        _blinkVisible = true;
      }
      return;
    }
    _blinkTimer ??= Timer.periodic(TerminalVt100View.cursorBlinkPeriod, (_) {
      if (mounted) {
        setState(() => _blinkVisible = !_blinkVisible);
      }
    });
  }

  /// Triggers an immediate non-overlapping frame poll from Rust `terminal_stream`.
  Future<void> pollNow() async {
    final String? sid = _rustSessionId;
    if (sid == null || _pollInFlight || !mounted) {
      return;
    }
    _pollInFlight = true;
    try {
      final Vt100FrameSnapshot? next = await TerminalVt100Client.pollFrame(
        sid,
        sinceSeq: _lastSeq,
      );
      if (!mounted) {
        return;
      }
      if (next == null) {
        _consecutiveEmptyPolls++;
        if (widget.pollInterval > Duration.zero && _pollTimer != null) {
          if (_consecutiveEmptyPolls >= 60) {
            _rearmPollTimer(TerminalVt100View.deepIdlePollInterval);
          } else if (_consecutiveEmptyPolls >= 30) {
            _rearmPollTimer(TerminalVt100View.warmIdlePollInterval);
          }
        }
        return;
      }
      _consecutiveEmptyPolls = 0;
      _lastSeq = next.seq;
      final String? osc52 = next.clipboardOsc52;
      if (osc52 != null &&
          osc52.isNotEmpty &&
          next.clipboardSeq > _lastClipboardSeq) {
        _lastClipboardSeq = next.clipboardSeq;
        unawaited(Clipboard.setData(ClipboardData(text: osc52)));
      }
      if (!next.processAlive) {
        _pollTimer?.cancel();
        _pollTimer = null;
        _activePollPeriod = Duration.zero;
      } else if (widget.pollInterval > Duration.zero) {
        _rearmPollTimer(widget.pollInterval);
      }
      _syncBlinkTimer(next);
      setState(() {
        _frame = next;
      });
      widget.onFrameUpdated?.call(next);
    } finally {
      _pollInFlight = false;
    }
  }

  Future<String?> _ensureOpenSid() async {
    if (_rustSessionId == null && _openingFuture == null && mounted) {
      _openSession();
    }
    String? sid = _rustSessionId;
    final Future<String?>? pending = _openingFuture;
    if (sid == null && pending != null) {
      sid = await pending;
    }
    return sid;
  }

  /// Sends raw UTF-8 / control bytes directly to the live PTY and polls the updated grid.
  Future<void> sendRaw(String data) async {
    final String? sid = await _ensureOpenSid();
    if (sid == null) return;
    _blinkVisible = true;
    _wakeActivePolling();
    await TerminalVt100Client.writeRaw(sid, data);
    await pollNow();
  }

  /// Dispatches a structured [Vt100InputPacket] (`Key`, `Paste`, `Mouse`, `Scroll`, `SetShare`) to Rust.
  Future<void> sendPacket(Vt100InputPacket packet) async {
    final String? sid = await _ensureOpenSid();
    if (sid == null) return;
    _blinkVisible = true;
    _wakeActivePolling();
    await TerminalVt100Client.sendEvent(sid, packet);
    await pollNow();
  }

  /// Copies the active drag selection (if any) to the OS clipboard.
  Future<bool> copySelectionToClipboard() async {
    final String text = selectedText;
    if (text.isEmpty) {
      return false;
    }
    await Clipboard.setData(ClipboardData(text: text));
    return true;
  }

  void _clearSelection() {
    if (_selectionAnchor != null || _selectionExtent != null) {
      _selectionAnchor = null;
      _selectionExtent = null;
    }
  }

  Future<void> _pasteClipboard() async {
    try {
      final ClipboardData? clip = await Clipboard.getData(Clipboard.kTextPlain);
      final String? text = clip?.text;
      if (text != null && text.isNotEmpty) {
        await sendPacket(Vt100PasteInput(text));
      }
    } on Object catch (err) {
      debugPrint('[TerminalVt100View] clipboard read failed: $err');
    }
  }

  // --- Mobile / Touch Soft-Keyboard IME (`TextInputClient`) ---

  /// Opens or closes the platform soft-keyboard IME connection.
  void toggleSoftKeyboard() {
    final TextInputConnection? conn = _imeConnection;
    if (conn != null && conn.attached) {
      conn.close();
      _imeConnection = null;
      return;
    }
    openSoftKeyboard();
  }

  void openSoftKeyboard() {
    _focusNode.requestFocus();
    final TextInputConnection? existing = _imeConnection;
    if (existing != null && existing.attached) {
      existing.show();
      return;
    }
    final TextInputConnection conn = TextInput.attach(
      this,
      const TextInputConfiguration(
        inputType: TextInputType.visiblePassword,
        autocorrect: false,
        enableSuggestions: false,
        inputAction: TextInputAction.newline,
      ),
    );
    _imeValue = _imeSentinelValue;
    conn
      ..setEditingState(_imeValue)
      ..show();
    _imeConnection = conn;
  }

  @override
  TextEditingValue? get currentTextEditingValue => _imeValue;

  @override
  AutofillScope? get currentAutofillScope => null;

  @override
  void updateEditingValue(TextEditingValue value) {
    if (value.composing.isValid && !value.composing.isCollapsed) {
      _imeValue = value;
      return;
    }
    final String text = value.text;
    if (text.isEmpty) {
      unawaited(sendPacket(const Vt100KeyInput(kind: Vt100KeyKind.backspace)));
    } else if (text.startsWith(_imeSentinel) &&
        text.length > _imeSentinel.length) {
      final String inserted = text.substring(_imeSentinel.length);
      unawaited(sendRaw(inserted.replaceAll('\n', '\r')));
    } else if (text != _imeSentinel) {
      unawaited(sendRaw(text.replaceAll('\n', '\r')));
    }
    _imeValue = _imeSentinelValue;
    _imeConnection?.setEditingState(_imeValue);
  }

  @override
  void performAction(TextInputAction action) {
    unawaited(sendPacket(const Vt100KeyInput(kind: Vt100KeyKind.enter)));
  }

  @override
  void performPrivateCommand(String action, Map<String, dynamic> data) {}

  @override
  void updateFloatingCursor(RawFloatingCursorPoint point) {}

  @override
  void showAutocorrectionPromptRect(int start, int end) {}

  @override
  void connectionClosed() {
    _imeConnection = null;
  }

  @override
  void insertTextPlaceholder(Size size) {}

  @override
  void removeTextPlaceholder() {}

  @override
  void showToolbar() {}

  @override
  void didChangeInputControl(
    TextInputControl? oldControl,
    TextInputControl? newControl,
  ) {}

  @override
  void performSelector(String selectorName) {}

  @override
  void insertContent(KeyboardInsertedContent content) {}

  // --- Viewport Sizing, Hardware Keyboard & Pointer Handling ---

  void _syncGridDimensions(
    double maxWidth,
    double maxHeight,
    double cellW,
    double cellH,
  ) {
    if (!maxWidth.isFinite || !maxHeight.isFinite) {
      return;
    }
    _activeCellWidth = cellW;
    _activeCellHeight = cellH;
    final double usableW =
        (maxWidth - TerminalVt100View.gridPaddingH * 2).clamp(40.0, 8000.0);
    final double usableH =
        (maxHeight - TerminalVt100View.gridPaddingV * 2).clamp(24.0, 8000.0);
    final int cols = (usableW / cellW).floor().clamp(
          TerminalVt100View.minCols,
          TerminalVt100View.maxCols,
        );
    final int rows = (usableH / cellH).floor().clamp(
          TerminalVt100View.minRows,
          TerminalVt100View.maxRows,
        );
    _viewportCols = cols;
    _viewportRows = rows;
    final String? sid = _rustSessionId;
    if (sid != null && (cols != _appliedCols || rows != _appliedRows)) {
      _appliedCols = cols;
      _appliedRows = rows;
      unawaited(
        TerminalVt100Client.resize(sid, cols: cols, rows: rows)
            .then((_) => pollNow()),
      );
    }
  }

  Vt100ModifiersSpec _currentModifiers() {
    final HardwareKeyboard kb = HardwareKeyboard.instance;
    return Vt100ModifiersSpec(
      shift: kb.isShiftPressed,
      alt: kb.isAltPressed,
      ctrl: kb.isControlPressed,
    );
  }

  KeyEventResult _handleKeyEvent(FocusNode node, KeyEvent event) {
    if (event is! KeyDownEvent && event is! KeyRepeatEvent) {
      return KeyEventResult.ignored;
    }
    final HardwareKeyboard kb = HardwareKeyboard.instance;
    final Vt100ModifiersSpec mods = _currentModifiers();
    final LogicalKeyboardKey logical = event.logicalKey;

    if ((kb.isMetaPressed && logical == LogicalKeyboardKey.keyC) ||
        (kb.isControlPressed &&
            kb.isShiftPressed &&
            logical == LogicalKeyboardKey.keyC)) {
      if (selectedText.isNotEmpty) {
        unawaited(copySelectionToClipboard());
        return KeyEventResult.handled;
      }
    }

    if ((kb.isMetaPressed && logical == LogicalKeyboardKey.keyV) ||
        (kb.isControlPressed &&
            kb.isShiftPressed &&
            logical == LogicalKeyboardKey.keyV)) {
      unawaited(_pasteClipboard());
      return KeyEventResult.handled;
    }

    final Vt100InputPacket? mapped =
        TerminalVt100KeyMapper.mapLogicalKey(event, logical, mods);
    if (mapped == null) {
      return KeyEventResult.ignored;
    }
    if (_selectionAnchor != null) {
      setState(_clearSelection);
    }
    unawaited(sendPacket(mapped));
    return KeyEventResult.handled;
  }

  Vt100CellCoord _offsetToCell(Offset localPosition) {
    final int col =
        ((localPosition.dx - TerminalVt100View.gridPaddingH) / _activeCellWidth)
            .floor()
            .clamp(0, (_viewportCols - 1).clamp(0, 500));
    final int row = ((localPosition.dy - TerminalVt100View.gridPaddingV) /
            _activeCellHeight)
        .floor()
        .clamp(0, (_viewportRows - 1).clamp(0, 500));
    return Vt100CellCoord(row: row, col: col);
  }

  void _onPointerSignal(PointerSignalEvent signal) {
    if (signal is! PointerScrollEvent) {
      return;
    }
    final Vt100CellCoord cell = _offsetToCell(signal.localPosition);
    final bool up = signal.scrollDelta.dy < 0;
    final Vt100FrameSnapshot? snap = _frame;
    if (snap != null && snap.mouseMode.reportsPointer) {
      unawaited(
        sendPacket(
          Vt100MouseInput(
            action: up
                ? Vt100MouseActionKind.wheelUp
                : Vt100MouseActionKind.wheelDown,
            button: Vt100MouseButtonKind.none,
            col: cell.col,
            row: cell.row,
            modifiers: _currentModifiers(),
          ),
        ),
      );
    } else {
      unawaited(sendPacket(Vt100ScrollInput(up ? 3 : -3)));
    }
  }

  void _onPointerDown(PointerDownEvent event) {
    _focusNode.requestFocus();
    if (event.kind == PointerDeviceKind.touch) {
      final TargetPlatform plat = Theme.of(context).platform;
      if (plat == TargetPlatform.android || plat == TargetPlatform.iOS) {
        openSoftKeyboard();
      }
    }
    final Vt100CellCoord cell = _offsetToCell(event.localPosition);
    _lastPointerCell = cell;
    final Vt100MouseButtonKind btn =
        (event.buttons & kSecondaryMouseButton) != 0
            ? Vt100MouseButtonKind.right
            : (event.buttons & kMiddleMouseButton) != 0
                ? Vt100MouseButtonKind.middle
                : Vt100MouseButtonKind.left;
    _pressedButton = btn;
    final Vt100FrameSnapshot? snap = _frame;
    if (snap != null && snap.mouseMode.reportsPointer) {
      unawaited(
        sendPacket(
          Vt100MouseInput(
            action: Vt100MouseActionKind.press,
            button: btn,
            col: cell.col,
            row: cell.row,
            modifiers: _currentModifiers(),
          ),
        ),
      );
      return;
    }
    setState(() {
      _selectionAnchor = cell;
      _selectionExtent = cell;
    });
  }

  void _onPointerMove(PointerMoveEvent event) {
    final Vt100CellCoord cell = _offsetToCell(event.localPosition);
    if (cell == _lastPointerCell) {
      return;
    }
    _lastPointerCell = cell;
    final Vt100FrameSnapshot? snap = _frame;
    if (snap != null && snap.mouseMode.reportsDrag) {
      unawaited(
        sendPacket(
          Vt100MouseInput(
            action: Vt100MouseActionKind.drag,
            button: _pressedButton == Vt100MouseButtonKind.none
                ? Vt100MouseButtonKind.left
                : _pressedButton,
            col: cell.col,
            row: cell.row,
            modifiers: _currentModifiers(),
          ),
        ),
      );
      return;
    }
    if (_selectionAnchor != null &&
        !(snap?.mouseMode.reportsPointer ?? false)) {
      setState(() {
        _selectionExtent = cell;
      });
    }
  }

  void _onPointerHover(PointerHoverEvent event) {
    final Vt100FrameSnapshot? snap = _frame;
    if (snap == null || !snap.mouseMode.reportsHover) {
      return;
    }
    final Vt100CellCoord cell = _offsetToCell(event.localPosition);
    if (cell == _lastPointerCell) {
      return;
    }
    _lastPointerCell = cell;
    unawaited(
      sendPacket(
        Vt100MouseInput(
          action: Vt100MouseActionKind.move,
          button: Vt100MouseButtonKind.none,
          col: cell.col,
          row: cell.row,
          modifiers: _currentModifiers(),
        ),
      ),
    );
  }

  void _onPointerUp(PointerUpEvent event) {
    final Vt100MouseButtonKind releasedBtn =
        _pressedButton == Vt100MouseButtonKind.none
            ? Vt100MouseButtonKind.left
            : _pressedButton;
    _pressedButton = Vt100MouseButtonKind.none;
    final Vt100FrameSnapshot? snap = _frame;
    if (snap == null || !snap.mouseMode.reportsPointer) {
      return;
    }
    final Vt100CellCoord cell = _offsetToCell(event.localPosition);
    unawaited(
      sendPacket(
        Vt100MouseInput(
          action: Vt100MouseActionKind.release,
          button: releasedBtn,
          col: cell.col,
          row: cell.row,
          modifiers: _currentModifiers(),
        ),
      ),
    );
  }

  @override
  void dispose() {
    _imeConnection?.close();
    _imeConnection = null;
    _closeCurrentSession();
    _focusNode.dispose();
    super.dispose();
  }

  (int?, int?) _rowSelectionRange(int row, int maxCols) {
    final Vt100CellCoord? a = _selectionAnchor;
    final Vt100CellCoord? b = _selectionExtent;
    if (a == null || b == null || a == b) {
      return (null, null);
    }
    final (Vt100CellCoord start, Vt100CellCoord end) =
        a.isBefore(b) ? (a, b) : (b, a);
    if (row < start.row || row > end.row) {
      return (null, null);
    }
    final int c0 = row == start.row ? start.col : 0;
    final int c1 = row == end.row ? end.col + 1 : maxCols;
    return (c0, c1);
  }

  @override
  Widget build(BuildContext context) {
    final Vt100FrameSnapshot? snap = _frame;
    final String normSearch = widget.searchQuery.trim().toLowerCase();
    return Column(
      key: Key('terminal_vt100_view_${widget.sessionId}'),
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        if (snap != null &&
            (snap.alternateScreen ||
                snap.title.isNotEmpty ||
                snap.scrollbackOffset > 0 ||
                !snap.processAlive))
          TerminalVt100StatusStrip(
            sessionId: widget.sessionId,
            snapshot: snap,
            onSnapToBottom: () => unawaited(
              sendPacket(Vt100ScrollInput(-snap.scrollbackOffset)),
            ),
          ),
        Expanded(
          child: LayoutBuilder(
            builder: (BuildContext context, BoxConstraints box) {
              final TextScaler scaler = MediaQuery.textScalerOf(context);
              final double scaledFont =
                  scaler.scale(TerminalVt100View.fontSize);
              final (double cellW, double cellH) =
                  Vt100GlyphMetrics.resolve(scaledFont);
              _syncGridDimensions(box.maxWidth, box.maxHeight, cellW, cellH);
              final int maxFitRows = box.maxHeight.isFinite
                  ? ((box.maxHeight - TerminalVt100View.gridPaddingV * 2) /
                          cellH)
                      .floor()
                      .clamp(0, TerminalVt100View.maxRows)
                  : _viewportRows;
              return Listener(
                behavior: HitTestBehavior.opaque,
                onPointerDown: _onPointerDown,
                onPointerMove: _onPointerMove,
                onPointerHover: _onPointerHover,
                onPointerUp: _onPointerUp,
                onPointerSignal: _onPointerSignal,
                child: Focus(
                  focusNode: _focusNode,
                  autofocus: true,
                  onKeyEvent: _handleKeyEvent,
                  child: Container(
                    color: TerminalConstants.canvasBackground,
                    padding: const EdgeInsets.symmetric(
                      horizontal: TerminalVt100View.gridPaddingH,
                      vertical: TerminalVt100View.gridPaddingV,
                    ),
                    child: snap == null
                        ? const SizedBox.shrink()
                        : _buildCellGrid(
                            snap,
                            scaledFont: scaledFont,
                            cellW: cellW,
                            cellH: cellH,
                            maxFitRows: maxFitRows,
                            normSearch: normSearch,
                          ),
                  ),
                ),
              );
            },
          ),
        ),
        TerminalVt100TouchBar(
          sessionId: widget.sessionId,
          height: TerminalVt100View.touchStripHeight,
          hasSelection: selectedText.isNotEmpty,
          onToggleIme: toggleSoftKeyboard,
          onSendPacket: sendPacket,
          onCopySelection: () async {
            await copySelectionToClipboard();
          },
          onPasteClipboard: _pasteClipboard,
          onRequestFocus: _focusNode.requestFocus,
        ),
      ],
    );
  }

  Widget _buildCellGrid(
    Vt100FrameSnapshot snap, {
    required double scaledFont,
    required double cellW,
    required double cellH,
    required int maxFitRows,
    required String normSearch,
  }) {
    final int visibleRowCount =
        snap.rowsData.length < maxFitRows ? snap.rowsData.length : maxFitRows;
    final double cursorLeft = snap.cursorCol * cellW;
    final double cursorTop = snap.cursorRow * cellH;
    return ClipRect(
      child: Stack(
        children: <Widget>[
          Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              for (int r = 0; r < visibleRowCount; r++)
                TerminalVt100RowLine(
                  key: ValueKey<int>(r),
                  sessionId: widget.sessionId,
                  rowIndex: r,
                  spans: snap.rowsData[r],
                  scaledFont: scaledFont,
                  cellHeight: cellH,
                  selectionStartCol: _rowSelectionRange(r, snap.cols).$1,
                  selectionEndCol: _rowSelectionRange(r, snap.cols).$2,
                  normalizedSearchQuery: normSearch,
                ),
            ],
          ),
          if (snap.cursorVisible &&
              snap.processAlive &&
              snap.cursorRow < maxFitRows)
            Positioned(
              left: cursorLeft,
              top: cursorTop,
              child: IgnorePointer(
                child: TerminalVt100CursorOverlay(
                  sessionId: widget.sessionId,
                  shape: snap.cursorShape,
                  cellWidth: cellW,
                  cellHeight: cellH,
                  isWideCell: snap.cursorWide,
                  blinkVisible: _blinkVisible,
                ),
              ),
            ),
        ],
      ),
    );
  }
}
