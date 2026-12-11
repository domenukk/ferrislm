import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/rich_editor_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/notifications/notification_coordinator.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../../settings/data/settings_config_patches_ext.dart';
import '../../models/project_workspace.dart';
import 'code_editor_actions.dart';
import 'code_editor_completion_popup.dart';
import 'code_editor_completions.dart';
import 'code_editor_formatter.dart';
import 'code_editor_touch_bar.dart';
import 'syntax_highlighting_controller.dart';

export 'code_editor_actions.dart';
export 'code_editor_completion_popup.dart';
export 'code_editor_completions.dart';
export 'code_editor_formatter.dart';
export 'code_editor_touch_bar.dart';
export 'syntax_highlighting_controller.dart';

part 'rich_editor_chrome_widgets.dart';

/// Global reactive notifier for `[keybindings]` editor settings (`L150.C.2`).
///
/// Updated by `KeybindingsSettingsCard` whenever `[keybindings]` is hydrated or
/// modified so active [FlmRichCodeEditor] instances reflect `vim_mode` and
/// `leader_key` immediately.
final ValueNotifier<ConfigKeybindingsDto> activeEditorKeybindingsNotifier =
    ValueNotifier<ConfigKeybindingsDto>(const ConfigKeybindingsDto());

/// Full-featured inline code editor with live line-number gutter, synchronized
/// scrolling, active line/column indicator, language-aware auto-indentation,
/// multi-language completions & swipe-right-to-accept hints popup, document
/// formatting, touch accessory bar, bracket & find-match highlighting, undo/redo,
/// Find & Replace navigation, and 1-click `Save & Run` for runnable scripts.
class FlmRichCodeEditor extends StatefulWidget {
  final ProjectFileItem item;
  final TextEditingController controller;
  final bool wordWrap;
  final ValueChanged<bool> onWordWrapChanged;
  final VoidCallback onSave;
  final VoidCallback? onSaveAndRun;
  final bool vimModeEnabled;
  final String leaderKey;

  const FlmRichCodeEditor({
    super.key,
    required this.item,
    required this.controller,
    required this.wordWrap,
    required this.onWordWrapChanged,
    required this.onSave,
    this.onSaveAndRun,
    this.vimModeEnabled = false,
    this.leaderKey = ConfigKeybindingsDto.defaultLeaderKey,
  });

  static const Key vimModeBadgeKey = RichEditorConstants.vimModeBadgeKey;

  @override
  State<FlmRichCodeEditor> createState() => _FlmRichCodeEditorState();
}

class _FlmRichCodeEditorState extends State<FlmRichCodeEditor> {
  final UndoHistoryController _undoController = UndoHistoryController();
  final TextEditingController _findController = TextEditingController();
  final TextEditingController _replaceController = TextEditingController();
  final ScrollController _editorScrollController = ScrollController();
  final ScrollController _gutterScrollController = ScrollController();
  late final FocusNode _editorFocusNode = FocusNode(
    onKeyEvent: _handleEditorKeyEvent,
  );
  bool _showFindReplace = false;
  VimEditorMode _vimMode = VimEditorMode.insert;

  String _lastObservedText = '';
  EditorCompletionSnapshot? _completionSnapshot;
  int _selectedCompletionIndex = 0;
  bool _completionDismissed = false;
  String? _dismissedPrefix;
  bool _manualCompletionRequested = false;

  bool get _effectiveVimMode =>
      widget.vimModeEnabled || activeEditorKeybindingsNotifier.value.vimMode;

  String get _effectiveLeaderKey =>
      widget.leaderKey != ConfigKeybindingsDto.defaultLeaderKey
          ? widget.leaderKey
          : activeEditorKeybindingsNotifier.value.leaderKey;

  CodeLanguageProfile get _langProfile =>
      CodeLanguageProfile.fromFileName(widget.item.name);

  bool get _isCompletionPopupVisible =>
      _completionSnapshot != null &&
      _completionSnapshot!.isNotEmpty &&
      !_completionDismissed &&
      (!_effectiveVimMode || _vimMode == VimEditorMode.insert);

  EditorCompletionItem? get _selectedCompletionItem {
    if (!_isCompletionPopupVisible) {
      return null;
    }
    final List<EditorCompletionItem> items = _completionSnapshot!.items;
    return items[_selectedCompletionIndex.clamp(0, items.length - 1)];
  }

  @override
  void initState() {
    super.initState();
    _lastObservedText = widget.controller.text;
    widget.controller.addListener(_onControllerChanged);
    _findController.addListener(_onFindChanged);
    _editorScrollController.addListener(_syncGutterScroll);
    activeEditorKeybindingsNotifier.addListener(_onKeybindingsChanged);
    _syncControllerHighlights();
  }

  @override
  void didUpdateWidget(covariant FlmRichCodeEditor oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.controller != widget.controller) {
      oldWidget.controller.removeListener(_onControllerChanged);
      widget.controller.addListener(_onControllerChanged);
      _lastObservedText = widget.controller.text;
      _clearCompletions();
      _syncControllerHighlights();
    }
    if (oldWidget.item.name != widget.item.name) {
      _clearCompletions();
    }
    if (!_effectiveVimMode && _vimMode != VimEditorMode.insert) {
      _vimMode = VimEditorMode.insert;
    }
  }

  @override
  void dispose() {
    activeEditorKeybindingsNotifier.removeListener(_onKeybindingsChanged);
    widget.controller.removeListener(_onControllerChanged);
    _findController.removeListener(_onFindChanged);
    _editorScrollController.removeListener(_syncGutterScroll);
    _editorFocusNode.dispose();
    _editorScrollController.dispose();
    _gutterScrollController.dispose();
    _undoController.dispose();
    _findController.dispose();
    _replaceController.dispose();
    super.dispose();
  }

  void _syncControllerHighlights() {
    final TextEditingController ctrl = widget.controller;
    if (ctrl is SyntaxHighlightingTextEditingController) {
      ctrl.findQuery = _showFindReplace ? _findController.text : '';
    }
  }

  void _clearCompletions() {
    _completionSnapshot = null;
    _selectedCompletionIndex = 0;
    _completionDismissed = false;
    _dismissedPrefix = null;
    _manualCompletionRequested = false;
  }

  void _dismissCompletions() {
    _dismissedPrefix = _completionSnapshot?.prefix;
    _completionDismissed = true;
    _manualCompletionRequested = false;
    _completionSnapshot = null;
    _selectedCompletionIndex = 0;
  }

  void _triggerCompletionsManually() {
    if (_effectiveVimMode && _vimMode != VimEditorMode.insert) {
      return;
    }
    final EditorCompletionSnapshot? next = computeEditorCompletions(
      value: widget.controller.value,
      profile: _langProfile,
      forceTrigger: true,
    );
    setState(() {
      _completionDismissed = false;
      _dismissedPrefix = null;
      _manualCompletionRequested = next != null;
      _completionSnapshot = next;
      _selectedCompletionIndex = 0;
    });
    if (!_editorFocusNode.hasFocus) {
      _editorFocusNode.requestFocus();
    }
  }

  void _acceptCompletion(EditorCompletionItem item) {
    final EditorCompletionSnapshot? snapshot = _completionSnapshot;
    if (snapshot == null) {
      return;
    }
    final TextEditingValue updated =
        applyEditorCompletion(widget.controller.value, snapshot, item);
    _lastObservedText = updated.text;
    _clearCompletions();
    widget.controller.value = updated;
    if (mounted) {
      setState(() {});
    }
  }

  void _onKeybindingsChanged() {
    if (!mounted) {
      return;
    }
    setState(() {
      if (!_effectiveVimMode) {
        _vimMode = VimEditorMode.insert;
      }
    });
  }

  KeyEventResult _handleEditorKeyEvent(FocusNode node, KeyEvent event) {
    final bool isKeyDownOrRepeat =
        event is KeyDownEvent || event is KeyRepeatEvent;
    final bool isVimNonInsert =
        _effectiveVimMode && _vimMode != VimEditorMode.insert;

    if (isKeyDownOrRepeat && !isVimNonInsert) {
      final HardwareKeyboard kb = HardwareKeyboard.instance;
      final bool ctrl = kb.isControlPressed;
      final bool shift = kb.isShiftPressed;
      final bool alt = kb.isAltPressed;
      final bool meta = kb.isMetaPressed;
      final bool noModifiers = !ctrl && !shift && !alt && !meta;
      final LogicalKeyboardKey key = event.logicalKey;

      if (key == LogicalKeyboardKey.space && ctrl && !alt && !meta) {
        _triggerCompletionsManually();
        return KeyEventResult.handled;
      }

      if (_isCompletionPopupVisible) {
        final EditorCompletionSnapshot snapshot = _completionSnapshot!;
        final List<EditorCompletionItem> items = snapshot.items;
        if (key == LogicalKeyboardKey.escape) {
          setState(_dismissCompletions);
          if (!_effectiveVimMode) {
            return KeyEventResult.handled;
          }
        } else if (noModifiers && key == LogicalKeyboardKey.arrowDown) {
          setState(() {
            _selectedCompletionIndex =
                (_selectedCompletionIndex + 1) % items.length;
          });
          return KeyEventResult.handled;
        } else if (noModifiers && key == LogicalKeyboardKey.arrowUp) {
          setState(() {
            _selectedCompletionIndex =
                (_selectedCompletionIndex - 1 + items.length) % items.length;
          });
          return KeyEventResult.handled;
        } else if (noModifiers &&
            (key == LogicalKeyboardKey.tab ||
                key == LogicalKeyboardKey.enter ||
                key == LogicalKeyboardKey.numpadEnter)) {
          _acceptCompletion(items[_selectedCompletionIndex]);
          return KeyEventResult.handled;
        } else if (noModifiers && key == LogicalKeyboardKey.arrowRight) {
          final EditorCompletionItem selected = items[_selectedCompletionIndex];
          final String? ghost = computeEditorGhostSuffix(
            widget.controller.value,
            snapshot,
            selected,
          );
          if (ghost != null) {
            _acceptCompletion(selected);
            return KeyEventResult.handled;
          }
        }
      }
    }

    final VimModalKeyResult result = CodeEditorTextActions.handleVimModalKey(
      event: event,
      vimModeEnabled: _effectiveVimMode,
      currentMode: _vimMode,
      value: widget.controller.value,
    );
    if (!result.handled) {
      return KeyEventResult.ignored;
    }
    if (result.value != widget.controller.value) {
      widget.controller.value = result.value;
    }
    if (result.mode != _vimMode) {
      setState(() {
        _vimMode = result.mode;
        if (_vimMode != VimEditorMode.insert) {
          _clearCompletions();
        }
      });
    }
    return KeyEventResult.handled;
  }

  void _syncGutterScroll() {
    if (!_editorScrollController.hasClients ||
        !_gutterScrollController.hasClients) {
      return;
    }
    final double target = _editorScrollController.offset.clamp(
      0.0,
      _gutterScrollController.position.maxScrollExtent,
    );
    if ((_gutterScrollController.offset - target).abs() > 0.5) {
      _gutterScrollController.jumpTo(target);
    }
  }

  void _onFindChanged() {
    _syncControllerHighlights();
    if (mounted) {
      setState(() {});
    }
  }

  void _onControllerChanged() {
    final TextEditingValue val = widget.controller.value;
    final bool textChanged = val.text != _lastObservedText;
    _lastObservedText = val.text;

    if (_effectiveVimMode && _vimMode != VimEditorMode.insert) {
      _clearCompletions();
    } else if (textChanged || _manualCompletionRequested) {
      final EditorCompletionSnapshot? next = computeEditorCompletions(
        value: val,
        profile: _langProfile,
        forceTrigger: _manualCompletionRequested,
      );
      if (next == null) {
        _clearCompletions();
      } else {
        if (_completionDismissed && next.prefix != _dismissedPrefix) {
          _completionDismissed = false;
          _dismissedPrefix = null;
        }
        if (_completionDismissed) {
          _completionSnapshot = null;
        } else {
          _completionSnapshot = next;
          _selectedCompletionIndex =
              _selectedCompletionIndex.clamp(0, next.items.length - 1);
        }
      }
    } else if (_completionSnapshot != null) {
      final bool stillAtTokenEnd = val.selection.isValid &&
          val.selection.isCollapsed &&
          val.selection.baseOffset == _completionSnapshot!.replaceEnd;
      if (!stillAtTokenEnd) {
        _clearCompletions();
      }
    }

    if (mounted) {
      setState(() {});
    }
  }

  void _indentSelection() {
    if (_isCompletionPopupVisible) {
      final EditorCompletionItem? item = _selectedCompletionItem;
      if (item != null) {
        _acceptCompletion(item);
        return;
      }
    }
    widget.controller.value = CodeEditorTextActions.indentSelection(
      widget.controller.value,
      _langProfile,
    );
  }

  void _indentSelectionDirect() {
    widget.controller.value = CodeEditorTextActions.indentSelection(
      widget.controller.value,
      _langProfile,
    );
  }

  void _outdentSelection() {
    widget.controller.value = CodeEditorTextActions.outdentSelection(
      widget.controller.value,
      _langProfile,
    );
  }

  void _toggleLineComment() {
    widget.controller.value = CodeEditorTextActions.toggleLineComment(
      widget.controller.value,
      _langProfile,
    );
  }

  void _duplicateLine() {
    widget.controller.value = CodeEditorTextActions.duplicateLineOrSelection(
      widget.controller.value,
    );
  }

  void _nudgeCaret(int delta) {
    widget.controller.value = nudgeEditorCaret(widget.controller.value, delta);
  }

  void _insertTouchSymbol(EditorTouchSymbol symbol) {
    widget.controller.value =
        applyEditorTouchSymbol(widget.controller.value, symbol);
  }

  void _formatDocument() {
    final EditorFormatResult result = CodeEditorFormatter.format(
      widget.controller.text,
      _langProfile,
    );
    if (result.hasError) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(content: Text(result.errorMessage!)),
      );
      return;
    }
    if (result.changed) {
      final int oldOffset = widget.controller.selection.isValid
          ? widget.controller.selection.baseOffset
          : 0;
      final int clampedOffset = oldOffset.clamp(0, result.formatted.length);
      _lastObservedText = result.formatted;
      _clearCompletions();
      widget.controller.value = TextEditingValue(
        text: result.formatted,
        selection: TextSelection.collapsed(offset: clampedOffset),
      );
      NotificationCoordinator.notifyFromSnackBar(
        context,
        const SnackBar(
          content: Text(RichEditorConstants.formattedDocumentMessage),
        ),
      );
    } else {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        const SnackBar(
          content: Text(RichEditorConstants.alreadyFormattedMessage),
        ),
      );
    }
  }

  List<int> _findMatchOffsets(String needle) {
    if (needle.isEmpty) {
      return const <int>[];
    }
    final String haystack = widget.controller.text;
    final List<int> offsets = <int>[];
    int pos = 0;
    while (pos <= haystack.length - needle.length) {
      final int idx = haystack.indexOf(needle, pos);
      if (idx < 0) {
        break;
      }
      offsets.add(idx);
      pos = idx + needle.length;
    }
    return offsets;
  }

  int? _activeMatchOneBased(List<int> offsets, String needle) {
    if (offsets.isEmpty || needle.isEmpty) {
      return null;
    }
    final TextSelection sel = widget.controller.selection;
    if (!sel.isValid || sel.isCollapsed) {
      return null;
    }
    final int matchLen = needle.length;
    for (int i = 0; i < offsets.length; i++) {
      if (sel.start == offsets[i] && sel.end == offsets[i] + matchLen) {
        return i + 1;
      }
    }
    return null;
  }

  void _jumpToNextMatch() {
    final String needle = _findController.text;
    final List<int> offsets = _findMatchOffsets(needle);
    if (offsets.isEmpty) {
      return;
    }
    final TextSelection sel = widget.controller.selection;
    final int searchFrom =
        sel.isValid ? (sel.isCollapsed ? sel.start : sel.end) : 0;
    int target = offsets.first;
    for (final int offset in offsets) {
      if (offset >= searchFrom) {
        target = offset;
        break;
      }
    }
    widget.controller.value = widget.controller.value.copyWith(
      selection: TextSelection(
        baseOffset: target,
        extentOffset: target + needle.length,
      ),
    );
  }

  void _jumpToPreviousMatch() {
    final String needle = _findController.text;
    final List<int> offsets = _findMatchOffsets(needle);
    if (offsets.isEmpty) {
      return;
    }
    final TextSelection sel = widget.controller.selection;
    final int searchBefore =
        sel.isValid ? sel.start : widget.controller.text.length;
    int target = offsets.last;
    for (int i = offsets.length - 1; i >= 0; i--) {
      if (offsets[i] < searchBefore) {
        target = offsets[i];
        break;
      }
    }
    widget.controller.value = widget.controller.value.copyWith(
      selection: TextSelection(
        baseOffset: target,
        extentOffset: target + needle.length,
      ),
    );
  }

  void _replaceAll() {
    final String needle = _findController.text;
    if (needle.isEmpty) return;
    final String replacement = _replaceController.text;
    final String oldText = widget.controller.text;
    final int oldOffset = widget.controller.selection.baseOffset;
    final String updated = oldText.replaceAll(needle, replacement);
    final int newOffset =
        oldOffset < 0 ? 0 : oldOffset.clamp(0, updated.length);
    widget.controller.value = TextEditingValue(
      text: updated,
      selection: TextSelection.collapsed(offset: newOffset),
    );
  }

  void _toggleFindReplace() {
    setState(() {
      _showFindReplace = !_showFindReplace;
      _syncControllerHighlights();
    });
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    final bool isDark = theme.brightness == Brightness.dark;
    final CodeLanguageProfile profile = _langProfile;
    final String originalText = widget.item.content ?? '';
    final String currentText = widget.controller.text;
    final bool isDirty = currentText != originalText;
    final int deltaBytes = currentText.length - originalText.length;
    final String deltaLabel =
        deltaBytes >= 0 ? '+$deltaBytes B' : '$deltaBytes B';
    final List<String> lines =
        currentText.isEmpty ? const <String>[''] : currentText.split('\n');
    final int lineCount = lines.length;
    final String statsLabel =
        RichEditorConstants.statsLabel(lineCount, currentText.length);
    final CodeCursorPosition cursorPos =
        CodeEditorTextActions.computeCursorPosition(widget.controller.value);
    final String findNeedle = _findController.text;
    final List<int> matchOffsets = _findMatchOffsets(findNeedle);
    final int matchCount = matchOffsets.length;
    final int? activeMatchOneBased =
        _activeMatchOneBased(matchOffsets, findNeedle);
    final double gutterWidth = (lineCount.toString().length.clamp(2, 6) *
            RichEditorConstants.gutterCharWidth) +
        RichEditorConstants.gutterBasePadding;

    final Color editorCanvasBg = colors.surfaceContainerLow;
    final Color toolbarBg = colors.surfaceContainerHigh;
    final EditorCompletionItem? activeSuggestion = _selectedCompletionItem;

    final Widget editorField = _buildEditorTextField(
      isDark: isDark,
      profile: profile,
      editorCanvasBg: editorCanvasBg,
    );

    return CallbackShortcuts(
      bindings: _buildShortcutsMap(isDirty: isDirty),
      child: Column(
        key: RichEditorConstants.editorKey,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          _EditorHeaderToolbar(
            isDirty: isDirty,
            deltaLabel: deltaLabel,
            latestVersion: widget.item.latestVersion,
            toolbarBg: toolbarBg,
            profile: profile,
            wordWrap: widget.wordWrap,
            showFindReplace: _showFindReplace,
            showCompletions: _isCompletionPopupVisible,
            onIndent: _indentSelectionDirect,
            onOutdent: _outdentSelection,
            onToggleComment: _toggleLineComment,
            onFormat: _formatDocument,
            onTriggerCompletions: _triggerCompletionsManually,
            onUndo: _undoController.undo,
            onRedo: _undoController.redo,
            onToggleFindReplace: _toggleFindReplace,
            onWordWrapChanged: widget.onWordWrapChanged,
          ),
          if (_showFindReplace)
            _EditorFindReplaceBar(
              findController: _findController,
              replaceController: _replaceController,
              matchCount: matchCount,
              activeMatchOneBased: activeMatchOneBased,
              onPrevMatch: matchCount > 0 ? _jumpToPreviousMatch : null,
              onNextMatch: matchCount > 0 ? _jumpToNextMatch : null,
              onReplaceAll: matchCount > 0 ? _replaceAll : null,
            ),
          Expanded(
            child: LayoutBuilder(
              builder:
                  (BuildContext context, BoxConstraints middleConstraints) {
                final double canvasAndPopupHeight =
                    (middleConstraints.maxHeight -
                            RichEditorConstants.touchBarHeight)
                        .clamp(0.0, middleConstraints.maxHeight);
                const double minHeightForPopup =
                    RichEditorConstants.completionRowHeight +
                        RichEditorConstants.minEditorCanvasHeightWithPopup;
                final bool canFitPopup =
                    canvasAndPopupHeight >= minHeightForPopup;
                final bool showPopup = _isCompletionPopupVisible && canFitPopup;
                final double popupBudget = (canvasAndPopupHeight -
                        RichEditorConstants.minEditorCanvasHeightWithPopup)
                    .clamp(0.0, canvasAndPopupHeight);
                final EditorCompletionItem? touchBarSuggestion =
                    (_isCompletionPopupVisible && !canFitPopup)
                        ? activeSuggestion
                        : null;
                return Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: <Widget>[
                    Expanded(
                      child: _buildEditorCanvasBody(
                        isDark: isDark,
                        lineCount: lineCount,
                        gutterWidth: gutterWidth,
                        activeLine: cursorPos.line,
                        editorCanvasBg: editorCanvasBg,
                        editorField: editorField,
                      ),
                    ),
                    if (showPopup)
                      ColoredBox(
                        color: editorCanvasBg,
                        child: CodeEditorCompletionPopup(
                          snapshot: _completionSnapshot!,
                          profile: profile,
                          selectedIndex: _selectedCompletionIndex,
                          availableHeight: popupBudget,
                          onSelect: (int idx) {
                            setState(() => _selectedCompletionIndex = idx);
                          },
                          onAccept: _acceptCompletion,
                          onDismiss: () {
                            setState(_dismissCompletions);
                          },
                        ),
                      ),
                    CodeEditorTouchBar(
                      profile: profile,
                      activeSuggestion: touchBarSuggestion,
                      onAcceptSuggestion: touchBarSuggestion == null
                          ? null
                          : () => _acceptCompletion(touchBarSuggestion),
                      onTab: _indentSelectionDirect,
                      onMoveLeft: () => _nudgeCaret(-1),
                      onMoveRight: () => _nudgeCaret(1),
                      onInsertSymbol: _insertTouchSymbol,
                    ),
                  ],
                );
              },
            ),
          ),
          const SizedBox(height: RichEditorConstants.footerTopGap),
          _EditorFooterBar(
            effectiveVimMode: _effectiveVimMode,
            vimBadgeLabel: _vimMode.badgeLabel,
            effectiveLeaderKey: _effectiveLeaderKey,
            cursorPos: cursorPos,
            profile: profile,
            statsLabel: statsLabel,
            isDirty: isDirty,
            onRevert: () {
              _clearCompletions();
              widget.controller.text = originalText;
            },
            onSave: widget.onSave,
            onSaveAndRun: widget.onSaveAndRun,
          ),
        ],
      ),
    );
  }

  Widget _buildEditorCanvasBody({
    required bool isDark,
    required int lineCount,
    required double gutterWidth,
    required int activeLine,
    required Color editorCanvasBg,
    required Widget editorField,
  }) {
    return ColoredBox(
      color: editorCanvasBg,
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          _EditorLineGutter(
            scrollController: _gutterScrollController,
            lineCount: lineCount,
            gutterWidth: gutterWidth,
            activeLine: activeLine,
            isDark: isDark,
          ),
          Expanded(
            child: widget.wordWrap
                ? editorField
                : SingleChildScrollView(
                    key: RichEditorConstants.horizontalScrollViewKey,
                    scrollDirection: Axis.horizontal,
                    child: SizedBox(
                      width: RichEditorConstants.horizontalCodeWidth,
                      child: editorField,
                    ),
                  ),
          ),
        ],
      ),
    );
  }

  Widget _buildEditorTextField({
    required bool isDark,
    required CodeLanguageProfile profile,
    required Color editorCanvasBg,
  }) {
    return TextField(
      key: RichEditorConstants.editorFieldKey,
      focusNode: _editorFocusNode,
      controller: widget.controller,
      undoController: _undoController,
      scrollController: _editorScrollController,
      cursorColor: isDark
          ? RichEditorConstants.darkCursorColor
          : ThemeConstants.primarySeedColor,
      cursorWidth: RichEditorConstants.editorCursorWidth,
      inputFormatters: <TextInputFormatter>[
        CodeEditorSmartInputFormatter(profile: profile),
      ],
      maxLines: null,
      expands: true,
      textAlignVertical: TextAlignVertical.top,
      style: TextStyle(
        fontFamily: ThemeConstants.monospaceFontFamily,
        fontFamilyFallback: ThemeConstants.monospaceFontFallback,
        fontSize: RichEditorConstants.editorFontSize,
        height: RichEditorConstants.editorLineHeight,
        color: isDark
            ? RichEditorConstants.darkEditorText
            : RichEditorConstants.lightEditorText,
      ),
      decoration: InputDecoration(
        filled: true,
        fillColor: editorCanvasBg,
        isDense: true,
        contentPadding: const EdgeInsets.symmetric(
          horizontal: RichEditorConstants.editorCanvasHorizontalPadding,
          vertical: RichEditorConstants.editorCanvasVerticalPadding,
        ),
        border: InputBorder.none,
      ),
    );
  }

  Map<ShortcutActivator, VoidCallback> _buildShortcutsMap({
    required bool isDirty,
  }) {
    void saveIfDirty() {
      if (isDirty) widget.onSave();
    }

    return <ShortcutActivator, VoidCallback>{
      const SingleActivator(LogicalKeyboardKey.tab): _indentSelection,
      const SingleActivator(LogicalKeyboardKey.tab, shift: true):
          _outdentSelection,
      const SingleActivator(LogicalKeyboardKey.space, control: true):
          _triggerCompletionsManually,
      const SingleActivator(LogicalKeyboardKey.keyF, shift: true, alt: true):
          _formatDocument,
      const SingleActivator(
        LogicalKeyboardKey.keyZ,
        control: true,
        shift: true,
      ): _undoController.redo,
      const SingleActivator(
        LogicalKeyboardKey.keyZ,
        meta: true,
        shift: true,
      ): _undoController.redo,
      const SingleActivator(LogicalKeyboardKey.keyY, control: true):
          _undoController.redo,
      const SingleActivator(LogicalKeyboardKey.slash, control: true):
          _toggleLineComment,
      const SingleActivator(LogicalKeyboardKey.slash, meta: true):
          _toggleLineComment,
      const SingleActivator(LogicalKeyboardKey.keyD, control: true):
          _duplicateLine,
      const SingleActivator(LogicalKeyboardKey.keyD, meta: true):
          _duplicateLine,
      const SingleActivator(LogicalKeyboardKey.keyS, control: true):
          saveIfDirty,
      const SingleActivator(LogicalKeyboardKey.keyS, meta: true): saveIfDirty,
      const SingleActivator(LogicalKeyboardKey.keyF, control: true):
          _toggleFindReplace,
      const SingleActivator(LogicalKeyboardKey.keyF, meta: true):
          _toggleFindReplace,
      if (widget.onSaveAndRun != null) ...<ShortcutActivator, VoidCallback>{
        const SingleActivator(LogicalKeyboardKey.enter, control: true):
            widget.onSaveAndRun!,
        const SingleActivator(LogicalKeyboardKey.enter, meta: true):
            widget.onSaveAndRun!,
      },
    };
  }
}
