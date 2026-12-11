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

/// Theme-adaptive modal displaying date-seeded Daily Quests and
/// consecutive play streak bonuses (`L156.F.1`).
class FerrisDailyQuestsDialog extends ConsumerStatefulWidget {
  const FerrisDailyQuestsDialog({super.key});

  /// Displays the modal dialog over the active navigator context.
  static Future<void> show(BuildContext context) {
    return ModalGate.show<void>(
      context: context,
      barrierDismissible: true,
      barrierColor: Colors.black54,
      builder: (ctx) => const FerrisDailyQuestsDialog(),
    );
  }

  @override
  ConsumerState<FerrisDailyQuestsDialog> createState() =>
      _FerrisDailyQuestsDialogState();
}

class _FerrisDailyQuestsDialogState
    extends ConsumerState<FerrisDailyQuestsDialog> {
  int _focusedIndex = 0;
  final FocusNode _focusNode = FocusNode();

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
    super.dispose();
  }

  KeyEventResult _handleKeyEvent(FocusNode node, KeyEvent event) {
    if (event is! KeyDownEvent) return KeyEventResult.ignored;

    final key = event.logicalKey;
    final notifier = ref.read(ferrisGameProvider.notifier);
    final quests = notifier.dailyQuests;
    final streak = notifier.streakState;

    if (key == LogicalKeyboardKey.arrowDown || key == LogicalKeyboardKey.keyS) {
      setState(() {
        _focusedIndex =
            (_focusedIndex + 1) % FerrisQuestsLogbookConstants.focusItemCount;
      });
      return KeyEventResult.handled;
    } else if (key == LogicalKeyboardKey.arrowUp ||
        key == LogicalKeyboardKey.keyW) {
      setState(() {
        _focusedIndex =
            (_focusedIndex - 1 + FerrisQuestsLogbookConstants.focusItemCount) %
                FerrisQuestsLogbookConstants.focusItemCount;
      });
      return KeyEventResult.handled;
    } else if (key == LogicalKeyboardKey.enter ||
        key == LogicalKeyboardKey.space ||
        key == LogicalKeyboardKey.keyZ ||
        key == LogicalKeyboardKey.keyJ) {
      _executeActionForFocus(notifier, quests, streak);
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

  void _executeActionForFocus(
    FerrisGameNotifier notifier,
    List<DailyQuest> quests,
    DailyStreakState streak,
  ) {
    if (_focusedIndex == FerrisQuestsLogbookConstants.streakBonusFocusIndex) {
      if (streak.canClaimBonus) {
        notifier.claimDailyStreakBonus();
      }
    } else if (_focusedIndex >=
            FerrisQuestsLogbookConstants.firstQuestFocusIndex &&
        _focusedIndex <= FerrisQuestsLogbookConstants.lastQuestFocusIndex) {
      final questIdx =
          _focusedIndex - FerrisQuestsLogbookConstants.firstQuestFocusIndex;
      if (questIdx < quests.length) {
        final quest = quests[questIdx];
        if (quest.canClaim) {
          notifier.claimQuestReward(quest.id);
        }
      }
    } else if (_focusedIndex ==
        FerrisQuestsLogbookConstants.closeButtonFocusIndex) {
      Navigator.of(context).pop();
    }
  }

  @override
  Widget build(BuildContext context) {
    final FerrisGameThemePalette palette = FerrisGameThemePalette.of(context);
    final bool isTouchViewport = MediaQuery.sizeOf(context).width <
        FerrisGamePortalConstants.touchControlsBreakpoint;
    final game = ref.watch(ferrisGameProvider);
    final notifier = ref.read(ferrisGameProvider.notifier);
    final quests = notifier.dailyQuests;
    final streak = notifier.streakState;
    final dateStr = streak.lastActiveDate.isNotEmpty
        ? streak.lastActiveDate
        : DailyQuestGenerator.formatDate(DateTime.now());

    return Focus(
      focusNode: _focusNode,
      autofocus: true,
      onKeyEvent: _handleKeyEvent,
      child: Dialog(
        key: FerrisQuestsLogbookConstants.questsDialogKey,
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
                QuestsDialogHeader(
                  dateStr: dateStr,
                  sparks: game.sparks,
                ),
                const SizedBox(
                  height: FerrisQuestsLogbookConstants.itemSpacing,
                ),
                DailyStreakBonusBanner(
                  streak: streak,
                  isFocused: _focusedIndex ==
                      FerrisQuestsLogbookConstants.streakBonusFocusIndex,
                  onTap: () {
                    setState(() => _focusedIndex =
                        FerrisQuestsLogbookConstants.streakBonusFocusIndex);
                    if (streak.canClaimBonus) notifier.claimDailyStreakBonus();
                  },
                ),
                const SizedBox(
                  height: FerrisQuestsLogbookConstants.itemSpacing,
                ),
                Flexible(child: _buildQuestsList(quests, notifier)),
                const SizedBox(
                  height: FerrisQuestsLogbookConstants.itemSpacing,
                ),
                _buildThemeFooter(palette, isTouchViewport),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildThemeFooter(
    FerrisGameThemePalette palette,
    bool isTouchViewport,
  ) {
    final bool isCloseFocused =
        _focusedIndex == FerrisQuestsLogbookConstants.closeButtonFocusIndex;
    return Row(
      mainAxisAlignment: isTouchViewport
          ? MainAxisAlignment.end
          : MainAxisAlignment.spaceBetween,
      children: <Widget>[
        if (!isTouchViewport)
          Flexible(
            child: Text(
              FerrisDailyQuestConstants.dpadHint,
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
          key: const Key(FerrisQuestsLogbookConstants.focusCloseKey),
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
              FerrisDailyQuestConstants.closeButtonLabel,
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

  Widget _buildQuestsList(
    List<DailyQuest> quests,
    FerrisGameNotifier notifier,
  ) {
    return ListView.separated(
      shrinkWrap: true,
      physics: const ClampingScrollPhysics(),
      itemCount: quests.length,
      separatorBuilder: (_, __) => const SizedBox(
        height: FerrisQuestsLogbookConstants.itemSpacing,
      ),
      itemBuilder: (ctx, idx) => DailyQuestCard(
        quest: quests[idx],
        index: idx,
        isFocused: _focusedIndex ==
            idx + FerrisQuestsLogbookConstants.firstQuestFocusIndex,
        onTap: () {
          setState(() => _focusedIndex =
              idx + FerrisQuestsLogbookConstants.firstQuestFocusIndex);
          if (quests[idx].canClaim) {
            notifier.claimQuestReward(quests[idx].id);
          }
        },
      ),
    );
  }
}
