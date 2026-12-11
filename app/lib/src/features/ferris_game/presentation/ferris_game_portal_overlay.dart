import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/ferris_game_portal_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../models/ferris_level_rewards.dart';
import '../providers/ferris_game_provider.dart';
import 'ferris_arcade_games_view.dart';
import 'ferris_daily_quests_dialog.dart';
import 'ferris_game_portal_widgets.dart';
import 'ferris_logbook_dialog.dart';
import 'ferris_pocket_battle_view.dart';
import 'ferris_reef_foundry_view.dart';
import 'ferris_wardrobe_sessions_view.dart';
import 'ferris_welcome_back_card.dart';
import 'reef_research_dialog.dart';

// Re-exports for backwards compatibility
export '../../../core/constants/ferris_game_portal_constants.dart';
export 'ferris_game_portal_widgets.dart';

/// Full-screen spring-animated portal overlay for the Ferris Cozy Den,
/// Coral Reef Foundry, Tide Dash & Parry Arcade, Pocket Crabs Battle, and Style.
class FerrisGamePortalOverlay extends ConsumerStatefulWidget {
  final Widget child;

  const FerrisGamePortalOverlay({
    super.key,
    required this.child,
  });

  @override
  ConsumerState<FerrisGamePortalOverlay> createState() =>
      _FerrisGamePortalOverlayState();
}

class _FerrisGamePortalOverlayState
    extends ConsumerState<FerrisGamePortalOverlay> {
  static const String _textInputHideMethod = 'TextInput.hide';
  static const String _levelUpTickerPrefix = 'LEVEL UP!';

  late final AppLifecycleListener _lifecycleListener;
  final FocusNode _overlayFocusNode = FocusNode(
    debugLabel: 'FerrisGamePortalOverlay',
  );
  final FocusScopeNode _gameContentFocusScopeNode = FocusScopeNode(
    debugLabel: 'FerrisGameContentScope',
  );
  final Map<FerrisSanctuaryTab, FocusScopeNode> _tabFocusScopeNodes =
      <FerrisSanctuaryTab, FocusScopeNode>{
    for (final FerrisSanctuaryTab tab in FerrisSanctuaryTab.values)
      tab: FocusScopeNode(debugLabel: 'FerrisGameTabScope_${tab.wireName}'),
  };
  final Set<FerrisSanctuaryTab> _mountedTabs = <FerrisSanctuaryTab>{};
  int? _bannerCelebratedLevel;
  bool _showLevelUpBanner = false;
  String? _toastMessage;
  bool _toastVisible = false;
  Timer? _toastTimer;

  bool get _isModalOpen =>
      ModalGate.activeModalCount > 0 ||
      !(ModalRoute.of(context)?.isCurrent ?? true);

  bool _isArcadeActivelyPlaying(FerrisGameState game) =>
      game.activeTab == FerrisSanctuaryTab.arcade &&
      !game.isPaused &&
      !game.arcadeIsGameOver;

  void _dismissSoftKeyboard() {
    final FocusNode? primary = FocusManager.instance.primaryFocus;
    if (primary != null &&
        primary.context != null &&
        primary.context!.widget is EditableText) {
      primary.unfocus();
    }
    unawaited(
      SystemChannels.textInput.invokeMethod<void>(_textInputHideMethod),
    );
  }

  void _showFeedbackToast(String message) {
    final String trimmed = message.trim();
    if (trimmed.isEmpty) return;
    _toastTimer?.cancel();
    setState(() {
      _toastMessage = trimmed;
      _toastVisible = true;
    });
    _toastTimer = Timer(
      const Duration(
        milliseconds: FerrisGamePortalConstants.feedbackToastDurationMs,
      ),
      () {
        if (mounted) {
          setState(() => _toastVisible = false);
        }
      },
    );
  }

  @override
  void initState() {
    super.initState();
    _lifecycleListener = AppLifecycleListener(
      onInactive: () =>
          ref.read(ferrisGameProvider.notifier).onAppLifecyclePaused(),
      onPause: () =>
          ref.read(ferrisGameProvider.notifier).onAppLifecyclePaused(),
      onHide: () =>
          ref.read(ferrisGameProvider.notifier).onAppLifecyclePaused(),
    );
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      if (ref.read(ferrisGameProvider).isOverlayOpen) {
        _dismissSoftKeyboard();
      }
    });
  }

  @override
  void dispose() {
    _toastTimer?.cancel();
    _lifecycleListener.dispose();
    for (final FocusScopeNode scope in _tabFocusScopeNodes.values) {
      scope.dispose();
    }
    _gameContentFocusScopeNode.dispose();
    _overlayFocusNode.dispose();
    super.dispose();
  }

  void _restoreActiveGameFocus() {
    if (!mounted ||
        !ref.read(ferrisGameProvider).isOverlayOpen ||
        _isModalOpen) {
      return;
    }
    final FocusNode? primary = FocusManager.instance.primaryFocus;
    if (primary != null &&
        primary.context != null &&
        primary.context!.widget is EditableText) {
      return;
    }
    final FerrisSanctuaryTab activeTab = ref.read(ferrisGameProvider).activeTab;
    final FocusScopeNode? activeTabScope = _tabFocusScopeNodes[activeTab];
    if (activeTabScope != null && activeTabScope.canRequestFocus) {
      final FocusNode? focusedChild = activeTabScope.focusedChild;
      if (focusedChild != null && focusedChild.canRequestFocus) {
        focusedChild.requestFocus();
        return;
      }
      for (final FocusNode child in activeTabScope.children) {
        if (child.canRequestFocus) {
          child.requestFocus();
          return;
        }
      }
      activeTabScope.requestFocus();
      return;
    }
    final FocusNode? focusedChild = _gameContentFocusScopeNode.focusedChild;
    if (focusedChild != null && focusedChild.canRequestFocus) {
      focusedChild.requestFocus();
      return;
    }
    for (final FocusNode child in _gameContentFocusScopeNode.children) {
      if (child.canRequestFocus) {
        child.requestFocus();
        return;
      }
    }
    _gameContentFocusScopeNode.requestFocus();
  }

  void _scheduleRestoreActiveGameFocus() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || _isModalOpen) return;
      final FerrisSanctuaryTab activeTab =
          ref.read(ferrisGameProvider).activeTab;
      final FocusScopeNode? activeTabScope = _tabFocusScopeNodes[activeTab];
      if (activeTabScope != null && activeTabScope.hasFocus) return;
      _restoreActiveGameFocus();
    });
  }

  /// Destructive restart always goes through an explicit confirmation.
  Future<void> _confirmStartNewGame(FerrisGameNotifier notifier) async {
    final bool? confirmed = await ModalGate.show<bool>(
      context: context,
      barrierColor: Colors.black54,
      builder: (BuildContext dialogContext) => AlertDialog(
        title: const Text(FerrisGamePortalConstants.newGameTitle),
        content: const Text(FerrisGamePortalConstants.newGameBody),
        actions: <Widget>[
          TextButton(
            key: const Key(FerrisGamePortalConstants.cancelNewGameButtonKey),
            autofocus: true,
            onPressed: () => Navigator.of(dialogContext).pop(false),
            child: const Text(FerrisGamePortalConstants.newGameCancel),
          ),
          FilledButton(
            key: const Key(FerrisGamePortalConstants.confirmNewGameButtonKey),
            onPressed: () => Navigator.of(dialogContext).pop(true),
            child: const Text(FerrisGamePortalConstants.newGameConfirm),
          ),
        ],
      ),
    );
    if (confirmed == true) {
      notifier.startNewGame();
    }
    _scheduleRestoreActiveGameFocus();
  }

  Future<void> _openVaultDialog(
    FerrisGameThemePalette palette,
    FerrisGameNotifier notifier,
  ) async {
    await ModalGate.show<void>(
      context: context,
      barrierColor: Colors.black54,
      builder: (BuildContext dialogContext) => _PortalModalFocusHost(
        child: Dialog(
          insetPadding: const EdgeInsets.symmetric(
            horizontal: FerrisWardrobeConstants.vaultDialogInsetPadH,
            vertical: FerrisWardrobeConstants.vaultDialogInsetPadV,
          ),
          backgroundColor: palette.scaffoldBg,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(
              FerrisWardrobeConstants.vaultDialogRadius,
            ),
            side: BorderSide(color: palette.subtleBorder),
          ),
          child: ConstrainedBox(
            constraints: const BoxConstraints(
              maxWidth: FerrisWardrobeConstants.vaultDialogWidth,
              maxHeight: FerrisWardrobeConstants.vaultDialogHeight,
            ),
            child: FerrisSessionsView(
              onRequestStartNewGame: () {
                Navigator.of(dialogContext).pop();
                unawaited(_confirmStartNewGame(notifier));
              },
            ),
          ),
        ),
      ),
    );
    _scheduleRestoreActiveGameFocus();
  }

  void _openResearchDialog() {
    unawaited(
      ModalGate.show<void>(
        context: context,
        barrierDismissible: true,
        barrierColor: Colors.black54,
        builder: (BuildContext dialogContext) => const _PortalModalFocusHost(
          child: ReefResearchDialog(),
        ),
      ).whenComplete(_scheduleRestoreActiveGameFocus),
    );
  }

  void _openDailyQuests() {
    unawaited(
      FerrisDailyQuestsDialog.show(context).whenComplete(
        _scheduleRestoreActiveGameFocus,
      ),
    );
  }

  void _openLogbook() {
    unawaited(
      FerrisLogbookDialog.show(context).whenComplete(
        _scheduleRestoreActiveGameFocus,
      ),
    );
  }

  void _openWelcomeBack(FerrisGameNotifier notifier) {
    final WelcomeBackReport? report = notifier.welcomeBackReport;
    if (report == null) return;
    unawaited(
      FerrisWelcomeBackCard.show(context, report: report).whenComplete(
        _scheduleRestoreActiveGameFocus,
      ),
    );
  }

  KeyEventResult _handlePortalKeyEvent(
    FocusNode node,
    KeyEvent event,
    FerrisGameState game,
    FerrisGameNotifier notifier,
  ) {
    if (event is! KeyDownEvent && event is! KeyRepeatEvent) {
      return KeyEventResult.ignored;
    }
    if (_isModalOpen) {
      return KeyEventResult.ignored;
    }
    // Avoid hijacking text input inside text fields
    final FocusNode? primaryFocus = FocusManager.instance.primaryFocus;
    if (primaryFocus != null &&
        primaryFocus.context != null &&
        primaryFocus.context!.widget is EditableText) {
      return KeyEventResult.ignored;
    }

    final LogicalKeyboardKey key = event.logicalKey;
    final bool isArcadePlaying = _isArcadeActivelyPlaying(game);
    if (_showLevelUpBanner && event is KeyDownEvent) {
      final bool allowSpaceDismiss = !isArcadePlaying;
      if ((allowSpaceDismiss && key == LogicalKeyboardKey.space) ||
          key == LogicalKeyboardKey.enter ||
          key == LogicalKeyboardKey.escape ||
          key == LogicalKeyboardKey.keyB) {
        setState(() {
          _showLevelUpBanner = false;
        });
        _scheduleRestoreActiveGameFocus();
        return KeyEventResult.handled;
      }
    }
    if (key == LogicalKeyboardKey.escape) {
      notifier.pauseAndMinimizeToChat();
      return KeyEventResult.handled;
    }
    // Consistent 1-5 tab-switch shortcuts across ALL 5 tabs
    if (event is KeyDownEvent) {
      if (key == LogicalKeyboardKey.digit1) {
        notifier.selectTab(FerrisSanctuaryTab.sanctuary);
        _scheduleRestoreActiveGameFocus();
        return KeyEventResult.handled;
      }
      if (key == LogicalKeyboardKey.digit2) {
        notifier.selectTab(FerrisSanctuaryTab.foundry);
        _scheduleRestoreActiveGameFocus();
        return KeyEventResult.handled;
      }
      if (key == LogicalKeyboardKey.digit3) {
        notifier.selectTab(FerrisSanctuaryTab.arcade);
        _scheduleRestoreActiveGameFocus();
        return KeyEventResult.handled;
      }
      if (key == LogicalKeyboardKey.digit4) {
        notifier.selectTab(FerrisSanctuaryTab.sessions);
        _scheduleRestoreActiveGameFocus();
        return KeyEventResult.handled;
      }
      if (key == LogicalKeyboardKey.digit5) {
        notifier.selectTab(FerrisSanctuaryTab.wardrobe);
        _scheduleRestoreActiveGameFocus();
        return KeyEventResult.handled;
      }
    }
    if (key == LogicalKeyboardKey.keyP && event is KeyDownEvent) {
      notifier.togglePauseInGame();
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.keyQ && event is KeyDownEvent) {
      _openDailyQuests();
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.keyL && event is KeyDownEvent) {
      _openLogbook();
      return KeyEventResult.handled;
    }
    if (game.activeTab == FerrisSanctuaryTab.sanctuary) {
      if (event is KeyDownEvent &&
          (key == LogicalKeyboardKey.space ||
              key == LogicalKeyboardKey.enter)) {
        notifier.performCompanionAction(FerrisCompanionAction.petHead);
        return KeyEventResult.handled;
      }
    }
    return KeyEventResult.ignored;
  }

  String _buildLevelTooltip(FerrisGameState game) {
    final int researchCoveRank =
        game.researchRank(ReefResearchPerk.coveDeliveryBonus);
    final String coveBonusText = researchCoveRank > 0
        ? ' • Cove delivery bonus: +${researchCoveRank * 15}% Shells (via Research)'
        : '';
    final FerrisLevelReward? nextReward =
        FerrisLevelRewards.rewardForLevel(game.level + 1);
    final String milestoneText = nextReward != null
        ? 'Next at Lv.${game.level + 1}: ${nextReward.title}'
        : 'Max Level 30 reached (Overflow XP -> Sparks)';
    return 'Ferris Level ${game.level}/${FerrisGameConstants.maxLevel} • $milestoneText$coveBonusText';
  }

  @override
  Widget build(BuildContext context) {
    final FerrisGameNotifier notifier = ref.read(ferrisGameProvider.notifier);
    ref.watch(
      ferrisGameProvider.select(
        (FerrisGameState s) => (
          s.isOverlayOpen,
          s.hasActiveSession,
          s.activeTab,
          s.isPaused,
          s.arcadeIsGameOver,
          s.soundEnabled,
          s.computeTokens,
          s.goldenSparks,
          s.level,
          s.xp,
          s.happiness,
          s.inferenceBanner,
          s.researchLevels,
          notifier.welcomeBackReport != null,
          notifier.dailyQuests.any((q) => q.canClaim) ||
              notifier.streakState.canClaimBonus,
          notifier.logbookAchievements.any((a) => a.canClaim),
        ),
      ),
    );
    final FerrisGameState game = ref.read(ferrisGameProvider);
    if (game.isOverlayOpen) {
      _mountedTabs.add(game.activeTab);
    }

    ref.listen<int>(
      ferrisGameProvider.select((FerrisGameState s) => s.level),
      (int? prev, int next) {
        if (prev != null && next > prev) {
          setState(() {
            _bannerCelebratedLevel = next;
            _showLevelUpBanner = true;
          });
        }
      },
    );
    ref.listen<String>(
      ferrisGameProvider.select((FerrisGameState s) => s.statusTickerMessage),
      (String? prev, String next) {
        final FerrisGameState current = ref.read(ferrisGameProvider);
        final bool duplicatedByDedicatedBanner =
            next.startsWith(_levelUpTickerPrefix) ||
                current.inferenceBanner is InferenceCompletedBanner ||
                current.inferenceBanner is InferenceAttentionBanner;
        if (prev != null &&
            prev != next &&
            next.isNotEmpty &&
            current.isOverlayOpen &&
            !duplicatedByDedicatedBanner) {
          _showFeedbackToast(next);
        }
      },
    );
    ref.listen<(bool, FerrisSanctuaryTab)>(
      ferrisGameProvider.select(
        (FerrisGameState s) => (s.isOverlayOpen, s.activeTab),
      ),
      ((bool, FerrisSanctuaryTab)? prev, (bool, FerrisSanctuaryTab) next) {
        Tooltip.dismissAllToolTips();
        if (!next.$1) {
          _mountedTabs.clear();
        } else {
          _mountedTabs.add(next.$2);
          _dismissSoftKeyboard();
          if (prev != null && prev.$2 != next.$2) {
            _scheduleRestoreActiveGameFocus();
          }
        }
      },
    );

    return Stack(
      children: <Widget>[
        ExcludeSemantics(
          excluding: game.isOverlayOpen,
          child: ExcludeFocus(
            excluding: game.isOverlayOpen,
            child: IgnorePointer(
              ignoring: game.isOverlayOpen,
              child: widget.child,
            ),
          ),
        ),
        AnimatedSwitcher(
          duration: const Duration(milliseconds: 340),
          switchInCurve: Curves.easeOutBack,
          switchOutCurve: Curves.easeInCubic,
          transitionBuilder: (Widget child, Animation<double> animation) {
            return FadeTransition(
              opacity: animation,
              child: ScaleTransition(
                scale: Tween<double>(begin: 0.92, end: 1.0).animate(animation),
                child: child,
              ),
            );
          },
          child: game.isOverlayOpen
              ? _buildFullScreenGameSurface(context, game, notifier)
              : const SizedBox.shrink(),
        ),
      ],
    );
  }

  double _resolveToastTopOffset(
    BuildContext context,
    FerrisSanctuaryTab activeTab,
  ) {
    final double width = MediaQuery.sizeOf(context).width;
    if (activeTab == FerrisSanctuaryTab.foundry &&
        width < FerrisGamePortalConstants.compactFoundryToastBreakpoint) {
      return FerrisGamePortalConstants.toastTopCompactFoundryOffset;
    }
    if (width < FerrisGamePortalConstants.touchControlsBreakpoint) {
      return FerrisGamePortalConstants.toastTopCompactOffset;
    }
    return FerrisGamePortalConstants.toastTopExpandedOffset;
  }

  Widget _buildFeedbackToastOverlay(
    BuildContext context,
    FerrisGameThemePalette palette,
    FerrisSanctuaryTab activeTab,
  ) {
    final String? msg = _toastMessage;
    if (msg == null || msg.isEmpty) return const SizedBox.shrink();
    return Positioned(
      left: 16.0,
      right: 16.0,
      top: _resolveToastTopOffset(context, activeTab),
      child: IgnorePointer(
        child: Center(
          child: AnimatedSlide(
            duration: const Duration(milliseconds: 220),
            curve: Curves.easeOutCubic,
            offset: _toastVisible ? Offset.zero : const Offset(0.0, -0.35),
            child: AnimatedOpacity(
              duration: const Duration(milliseconds: 220),
              opacity: _toastVisible ? 1.0 : 0.0,
              child: Container(
                key: const Key(FerrisGamePortalConstants.feedbackToastKey),
                constraints: const BoxConstraints(maxWidth: 460.0),
                padding: const EdgeInsets.symmetric(
                  horizontal: 14.0,
                  vertical: 7.0,
                ),
                decoration: BoxDecoration(
                  color: palette.elevatedCardBg.withValues(alpha: 0.94),
                  borderRadius: BorderRadius.circular(14.0),
                  boxShadow: <BoxShadow>[
                    BoxShadow(
                      color: Colors.black.withValues(
                        alpha: palette.isDark ? 0.36 : 0.12,
                      ),
                      blurRadius: 12.0,
                      offset: const Offset(0.0, 4.0),
                    ),
                  ],
                ),
                child: Text(
                  msg,
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                  textAlign: TextAlign.center,
                  style: TextStyle(
                    fontFamily: 'Roboto',
                    color: palette.primaryText,
                    fontSize: 11.5,
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildTabView(FerrisSanctuaryTab tab) => switch (tab) {
        FerrisSanctuaryTab.sanctuary => const FerrisSanctuaryCareView(),
        FerrisSanctuaryTab.foundry => const FerrisReefFoundryView(),
        FerrisSanctuaryTab.arcade => const FerrisArcadeGamesView(),
        FerrisSanctuaryTab.wardrobe => const FerrisWardrobeView(),
        FerrisSanctuaryTab.sessions => const FerrisPocketBattleView(),
      };

  Widget _buildPreservedTabs(FerrisGameState game) {
    final int activeIndex = FerrisSanctuaryTab.values.indexOf(game.activeTab);
    return IndexedStack(
      index: activeIndex,
      children: <Widget>[
        for (final FerrisSanctuaryTab tab in FerrisSanctuaryTab.values)
          if (!_mountedTabs.contains(tab))
            const SizedBox.shrink()
          else
            TooltipVisibility(
              visible: game.isOverlayOpen && game.activeTab == tab,
              child: TickerMode(
                enabled: game.isOverlayOpen && game.activeTab == tab,
                child: ExcludeSemantics(
                  excluding: game.activeTab != tab,
                  child: ExcludeFocus(
                    excluding: game.activeTab != tab,
                    child: FocusScope(
                      node: _tabFocusScopeNodes[tab],
                      canRequestFocus: game.activeTab == tab,
                      child: _buildTabView(tab),
                    ),
                  ),
                ),
              ),
            ),
      ],
    );
  }

  Widget _buildFullScreenGameSurface(
    BuildContext context,
    FerrisGameState game,
    FerrisGameNotifier notifier,
  ) {
    final FerrisGameThemePalette palette = FerrisGameThemePalette.of(context);
    final bool hasVisibleLevelUpBanner =
        _showLevelUpBanner && _bannerCelebratedLevel != null;

    return TickerMode(
      enabled: game.isOverlayOpen,
      child: FocusScope(
        autofocus: true,
        child: Focus(
          focusNode: _overlayFocusNode,
          autofocus: false,
          onFocusChange: (bool hasFocus) {
            if (!hasFocus && game.isOverlayOpen && mounted && !_isModalOpen) {
              WidgetsBinding.instance.addPostFrameCallback((_) {
                if (mounted &&
                    ref.read(ferrisGameProvider).isOverlayOpen &&
                    !_isModalOpen &&
                    !_overlayFocusNode.hasFocus) {
                  _restoreActiveGameFocus();
                }
              });
            }
          },
          onKeyEvent: (FocusNode node, KeyEvent event) =>
              _handlePortalKeyEvent(node, event, game, notifier),
          child: Material(
            key: const Key(FerrisGamePortalConstants.fullScreenOverlayKey),
            color: palette.scaffoldBg,
            child: SafeArea(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: <Widget>[
                  FerrisGameInferenceBannerStrip(
                    palette: palette,
                    banner: game.inferenceBanner,
                    onReturnToChat: () {
                      notifier.dismissInferenceBanner();
                      notifier.pauseAndMinimizeToChat();
                    },
                    onDismiss: notifier.dismissInferenceBanner,
                  ),
                  FerrisGameHudTopBar(
                    palette: palette,
                    game: game,
                    onBackToChat: notifier.pauseAndMinimizeToChat,
                    onTogglePause: notifier.togglePauseInGame,
                    onOpenResearch: _openResearchDialog,
                    onOpenVault: () =>
                        unawaited(_openVaultDialog(palette, notifier)),
                    onToggleSound: notifier.toggleSoundEffects,
                    onOpenDailyQuests: _openDailyQuests,
                    onOpenLogbook: _openLogbook,
                    onOpenWelcomeBack: notifier.welcomeBackReport != null
                        ? () => _openWelcomeBack(notifier)
                        : null,
                    hasClaimableQuests:
                        notifier.dailyQuests.any((q) => q.canClaim) ||
                            notifier.streakState.canClaimBonus,
                    hasClaimableLogbook:
                        notifier.logbookAchievements.any((a) => a.canClaim),
                    levelTooltip: _buildLevelTooltip(game),
                  ),
                  Expanded(
                    child: FerrisPortalBannerScope(
                      hasLevelUpBanner: hasVisibleLevelUpBanner,
                      child: Stack(
                        fit: StackFit.expand,
                        children: <Widget>[
                          FocusScope(
                            node: _gameContentFocusScopeNode,
                            autofocus: true,
                            child: _buildPreservedTabs(game),
                          ),
                          if (hasVisibleLevelUpBanner)
                            Positioned(
                              top: 0.0,
                              left: 0.0,
                              right: 0.0,
                              child: Material(
                                elevation: 6.0,
                                shadowColor: Colors.black.withValues(
                                  alpha: palette.isDark ? 0.45 : 0.18,
                                ),
                                color: Colors.transparent,
                                child: FerrisGameLevelUpBanner(
                                  palette: palette,
                                  level: _bannerCelebratedLevel!,
                                  onClaim: () {
                                    setState(() {
                                      _showLevelUpBanner = false;
                                    });
                                    _scheduleRestoreActiveGameFocus();
                                  },
                                ),
                              ),
                            ),
                          _buildFeedbackToastOverlay(
                            context,
                            palette,
                            game.activeTab,
                          ),
                        ],
                      ),
                    ),
                  ),
                  FerrisGameBottomNavBar(
                    palette: palette,
                    activeTab: game.activeTab,
                    onSelectTab: (FerrisSanctuaryTab tab) {
                      notifier.selectTab(tab);
                      _scheduleRestoreActiveGameFocus();
                    },
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// Requests modal focus on the first frame after mount so dialogs opened via
/// [ModalGate] immediately own keyboard navigation and single-`Escape` dismissal.
class _PortalModalFocusHost extends StatefulWidget {
  final Widget child;

  const _PortalModalFocusHost({required this.child});

  @override
  State<_PortalModalFocusHost> createState() => _PortalModalFocusHostState();
}

class _PortalModalFocusHostState extends State<_PortalModalFocusHost> {
  final FocusScopeNode _scopeNode = FocusScopeNode(
    debugLabel: 'FerrisPortalModalFocusHost',
  );

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted && !_scopeNode.hasFocus) {
        _scopeNode.requestFocus();
      }
    });
  }

  @override
  void dispose() {
    _scopeNode.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return FocusScope(
      node: _scopeNode,
      autofocus: true,
      child: widget.child,
    );
  }
}
