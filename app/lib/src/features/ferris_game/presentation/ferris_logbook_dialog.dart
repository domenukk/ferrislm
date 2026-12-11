import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/ferris_game_portal_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../constants/ferris_game_constants.dart';
import '../providers/ferris_game_provider.dart';
import 'ferris_quests_logbook_widgets.dart';

export '../../../core/constants/ferris_quests_logbook_constants.dart';
export 'ferris_quests_logbook_widgets.dart';

/// Theme-adaptive modal dialog displaying 24 cross-game achievements
/// with live progress counters, Sparks rewards, and exclusive cosmetic unlocks (`L156.F.2`).
class FerrisLogbookDialog extends ConsumerStatefulWidget {
  const FerrisLogbookDialog({super.key});

  /// Displays the modal logbook dialog over the active navigator context.
  static Future<void> show(BuildContext context) {
    return ModalGate.show<void>(
      context: context,
      barrierDismissible: true,
      barrierColor: Colors.black54,
      builder: (ctx) => const FerrisLogbookDialog(),
    );
  }

  @override
  ConsumerState<FerrisLogbookDialog> createState() =>
      _FerrisLogbookDialogState();
}

class _FerrisLogbookDialogState extends ConsumerState<FerrisLogbookDialog> {
  static const List<FilterTabOption> _tabs = <FilterTabOption>[
    FilterTabOption(
      label: FerrisLogbookConstants.categoryAllLabel,
      keyName: 'all',
      category: null,
    ),
    FilterTabOption(
      label: FerrisLogbookConstants.categoryReefLabel,
      keyName: 'reef',
      category: LogbookCategory.reef,
    ),
    FilterTabOption(
      label: FerrisLogbookConstants.categoryArcadeLabel,
      keyName: 'arcade',
      category: LogbookCategory.arcade,
    ),
    FilterTabOption(
      label: FerrisLogbookConstants.categoryPocketLabel,
      keyName: 'pocket',
      category: LogbookCategory.pocket,
    ),
    FilterTabOption(
      label: FerrisLogbookConstants.categoryCareLabel,
      keyName: 'care',
      category: LogbookCategory.sanctuary,
    ),
  ];

  int _selectedTabIndex = 0;
  int _focusedIndex = 0;
  final FocusNode _focusNode = FocusNode();
  final ScrollController _scrollController = ScrollController();

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) {
        _focusNode.requestFocus();
      }
    });
  }

  @override
  void dispose() {
    _focusNode.dispose();
    _scrollController.dispose();
    super.dispose();
  }

  List<LogbookAchievement> _filteredAchievements(List<LogbookAchievement> all) {
    final selectedCategory = _tabs[_selectedTabIndex].category;
    if (selectedCategory == null) return all;
    return all
        .where((a) => a.category == selectedCategory)
        .toList(growable: false);
  }

  KeyEventResult _handleKeyEvent(FocusNode node, KeyEvent event) {
    if (event is! KeyDownEvent) return KeyEventResult.ignored;

    final key = event.logicalKey;
    final allAchievements = ref.read(logbookAchievementsProvider);
    final filtered = _filteredAchievements(allAchievements);
    final totalFocusItems = filtered.length + 1;

    if (key == LogicalKeyboardKey.arrowDown || key == LogicalKeyboardKey.keyS) {
      setState(() {
        _focusedIndex = (_focusedIndex + 1) % totalFocusItems;
      });
      _scrollToFocusedIndex();
      return KeyEventResult.handled;
    } else if (key == LogicalKeyboardKey.arrowUp ||
        key == LogicalKeyboardKey.keyW) {
      setState(() {
        _focusedIndex = (_focusedIndex - 1 + totalFocusItems) % totalFocusItems;
      });
      _scrollToFocusedIndex();
      return KeyEventResult.handled;
    } else if (key == LogicalKeyboardKey.arrowRight ||
        key == LogicalKeyboardKey.keyD) {
      setState(() {
        _selectedTabIndex =
            (_selectedTabIndex + 1) % FerrisQuestsLogbookConstants.tabCount;
        _focusedIndex = 0;
      });
      _scrollToTop();
      return KeyEventResult.handled;
    } else if (key == LogicalKeyboardKey.arrowLeft ||
        key == LogicalKeyboardKey.keyA) {
      setState(() {
        _selectedTabIndex =
            (_selectedTabIndex - 1 + FerrisQuestsLogbookConstants.tabCount) %
                FerrisQuestsLogbookConstants.tabCount;
        _focusedIndex = 0;
      });
      _scrollToTop();
      return KeyEventResult.handled;
    } else if (key == LogicalKeyboardKey.enter ||
        key == LogicalKeyboardKey.space ||
        key == LogicalKeyboardKey.keyZ ||
        key == LogicalKeyboardKey.keyJ) {
      _executeActionForFocus(filtered);
      return KeyEventResult.handled;
    } else if (key == LogicalKeyboardKey.escape ||
        key == LogicalKeyboardKey.keyX ||
        key == LogicalKeyboardKey.backspace ||
        key == LogicalKeyboardKey.keyB) {
      Navigator.of(context).pop();
      return KeyEventResult.handled;
    }

    return KeyEventResult.ignored;
  }

  void _scrollToFocusedIndex() {
    if (!_scrollController.hasClients) return;
    const double itemEstimatedHeight = 110.0;
    final double maxExtent = _scrollController.position.maxScrollExtent;
    if (!maxExtent.isFinite || maxExtent <= 0.0) return;
    final targetOffset =
        (_focusedIndex * itemEstimatedHeight).clamp(0.0, maxExtent);
    _scrollController.animateTo(
      targetOffset,
      duration: const Duration(milliseconds: 100),
      curve: Curves.easeOut,
    );
  }

  void _scrollToTop() {
    if (!_scrollController.hasClients) return;
    _scrollController.jumpTo(0.0);
  }

  void _executeActionForFocus(List<LogbookAchievement> filtered) {
    if (_focusedIndex >= 0 && _focusedIndex < filtered.length) {
      final achievement = filtered[_focusedIndex];
      if (achievement.canClaim) {
        ref
            .read(ferrisGameProvider.notifier)
            .claimLogbookReward(achievement.id);
      }
    } else {
      Navigator.of(context).pop();
    }
  }

  @override
  Widget build(BuildContext context) {
    final FerrisGameThemePalette palette = FerrisGameThemePalette.of(context);
    final bool isTouchViewport = MediaQuery.sizeOf(context).width <
        FerrisGamePortalConstants.touchControlsBreakpoint;
    final game = ref.watch(ferrisGameProvider);
    final allAchievements = ref.watch(logbookAchievementsProvider);
    final filtered = _filteredAchievements(allAchievements);
    final int unlockedCount =
        allAchievements.where((a) => a.isCompleted).length;

    return Focus(
      focusNode: _focusNode,
      autofocus: true,
      onKeyEvent: _handleKeyEvent,
      child: Dialog(
        key: const Key(FerrisQuestsLogbookConstants.logbookDialogKey),
        backgroundColor: palette.cardBg,
        surfaceTintColor: Colors.transparent,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(16.0),
          side: BorderSide(color: palette.subtleBorder, width: 1.4),
        ),
        insetPadding: const EdgeInsets.symmetric(
          horizontal: FerrisQuestsLogbookConstants.sectionSpacing,
          vertical: FerrisQuestsLogbookConstants.sectionSpacing,
        ),
        child: ConstrainedBox(
          constraints: const BoxConstraints(
            maxWidth: FerrisQuestsLogbookConstants.dialogMaxWidth,
            maxHeight: FerrisQuestsLogbookConstants.dialogMaxHeight,
          ),
          child: Container(
            padding: const EdgeInsets.all(
              FerrisQuestsLogbookConstants.headerPadding,
            ),
            decoration: BoxDecoration(
              color: palette.cardBg,
              borderRadius: BorderRadius.circular(16.0),
            ),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: <Widget>[
                LogbookDialogHeader(
                  unlockedCount: unlockedCount,
                  totalCount: FerrisLogbookConstants.totalAchievementsCount,
                  sparks: game.sparks,
                ),
                const SizedBox(
                  height: FerrisQuestsLogbookConstants.itemSpacing,
                ),
                LogbookFilterTabs(
                  tabs: _tabs,
                  selectedIndex: _selectedTabIndex,
                  onTabSelected: (idx) {
                    setState(() {
                      _selectedTabIndex = idx;
                      _focusedIndex = 0;
                    });
                    _scrollToTop();
                  },
                ),
                const SizedBox(
                  height: FerrisQuestsLogbookConstants.itemSpacing,
                ),
                Flexible(
                  child: ListView.separated(
                    controller: _scrollController,
                    shrinkWrap: true,
                    physics: const ClampingScrollPhysics(),
                    itemCount: filtered.length,
                    separatorBuilder: (_, __) => const SizedBox(
                      height: FerrisQuestsLogbookConstants.itemSpacing,
                    ),
                    itemBuilder: (ctx, idx) => LogbookAchievementCard(
                      achievement: filtered[idx],
                      index: idx,
                      isFocused: _focusedIndex == idx,
                      onTap: () {
                        setState(() => _focusedIndex = idx);
                        if (filtered[idx].canClaim) {
                          ref
                              .read(ferrisGameProvider.notifier)
                              .claimLogbookReward(filtered[idx].id);
                        }
                      },
                    ),
                  ),
                ),
                const SizedBox(
                  height: FerrisQuestsLogbookConstants.itemSpacing,
                ),
                _buildFooter(palette, isTouchViewport, filtered.length),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildFooter(
    FerrisGameThemePalette palette,
    bool isTouchViewport,
    int closeIndex,
  ) {
    final bool isCloseFocused = _focusedIndex == closeIndex;
    return Row(
      mainAxisAlignment: isTouchViewport
          ? MainAxisAlignment.end
          : MainAxisAlignment.spaceBetween,
      children: <Widget>[
        if (!isTouchViewport)
          Flexible(
            child: Text(
              FerrisLogbookConstants.dpadHint,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                fontFamily: 'Roboto',
                fontSize: 10.5,
                fontWeight: FontWeight.w600,
                color: palette.secondaryText,
              ),
            ),
          ),
        if (!isTouchViewport) const SizedBox(width: 8.0),
        GestureDetector(
          key: const Key(FerrisQuestsLogbookConstants.closeButtonKey),
          onTap: () => Navigator.of(context).pop(),
          child: Container(
            padding:
                const EdgeInsets.symmetric(horizontal: 12.0, vertical: 6.0),
            decoration: BoxDecoration(
              color: isCloseFocused
                  ? const Color(0xFFE86F4A)
                  : palette.pillUnselectedBg,
              borderRadius: BorderRadius.circular(8.0),
            ),
            child: Text(
              FerrisLogbookConstants.closeButtonLabel,
              style: TextStyle(
                fontFamily: 'Roboto',
                fontSize: 11.5,
                fontWeight: FontWeight.w800,
                color: isCloseFocused ? Colors.white : palette.primaryText,
              ),
            ),
          ),
        ),
      ],
    );
  }
}
