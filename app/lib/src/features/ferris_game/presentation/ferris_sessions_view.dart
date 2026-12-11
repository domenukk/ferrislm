import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/ferris_game_portal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/widgets/animated_ferris_mascot.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../providers/ferris_game_provider.dart';
import 'ferris_wardrobe_widgets.dart';

export '../../../core/constants/ferris_wardrobe_constants.dart';

/// Save Vault modal: clearly labeled `Save Slot` / `Load Slot` actions,
/// quick preset tags, hidden raw filesystem/OPFS paths, and destructive
/// `Start Over / Reset` tucked safely out of the main HUD top bar.
class FerrisSessionsView extends ConsumerStatefulWidget {
  final VoidCallback? onRequestStartNewGame;

  const FerrisSessionsView({
    super.key,
    this.onRequestStartNewGame,
  });

  @override
  ConsumerState<FerrisSessionsView> createState() => _FerrisSessionsViewState();
}

class _FerrisSessionsViewState extends ConsumerState<FerrisSessionsView> {
  static const String _autoName = '';
  static const String _saveSlotLabel = 'Save Slot';
  static const String _loadSlotLabel = 'Load Slot';
  static const String _startOverLabel = 'Start Over';
  static const String _localVaultNote = 'Saved locally on this device';

  final FocusNode _focusNode = FocusNode(
    debugLabel: 'FerrisSessionsVaultFocus',
  );
  String? _activeSlotId;
  String? _pendingDeleteSlotId;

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
    if (!(ModalRoute.of(context)?.isCurrent ?? true)) {
      return KeyEventResult.ignored;
    }
    if (event.logicalKey == LogicalKeyboardKey.escape) {
      if (_pendingDeleteSlotId != null) {
        setState(() => _pendingDeleteSlotId = null);
        return KeyEventResult.handled;
      }
      if (Navigator.of(context).canPop()) {
        Navigator.of(context).pop();
        return KeyEventResult.handled;
      }
    }
    return KeyEventResult.ignored;
  }

  void _storeNamed(FerrisGameNotifier notifier, String name) {
    final FerrisSaveSlotSummary stored = notifier.saveSessionSlot(name);
    setState(() {
      _activeSlotId = stored.slotId;
      _pendingDeleteSlotId = null;
    });
  }

  void _load(FerrisGameNotifier notifier, FerrisSaveSlotSummary slot) {
    notifier.loadSessionSlot(slot);
    setState(() {
      _activeSlotId = slot.slotId;
      _pendingDeleteSlotId = null;
    });
  }

  void _requestDelete(String slotId) {
    setState(() => _pendingDeleteSlotId = slotId);
  }

  void _cancelDelete() {
    setState(() => _pendingDeleteSlotId = null);
  }

  void _confirmDelete(FerrisGameNotifier notifier, String slotId) {
    notifier.deleteSessionSlot(slotId);
    setState(() {
      if (_activeSlotId == slotId) {
        _activeSlotId = null;
      }
      if (_pendingDeleteSlotId == slotId) {
        _pendingDeleteSlotId = null;
      }
    });
  }

  Future<void> _confirmStartNewGameFallback(
    BuildContext context,
    FerrisGameNotifier notifier,
  ) async {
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
  }

  bool _matchesLiveState(FerrisSaveSlotSummary slot, FerrisGameState game) {
    if (slot.slotId == _activeSlotId) return true;
    return slot.level == game.level &&
        slot.cosmetics == game.equippedCosmetics &&
        slot.computeTokens == game.computeTokens &&
        slot.xp == game.xp;
  }

  Widget _buildStoreButton(FerrisGameNotifier notifier) {
    return FilledButton.icon(
      key: FerrisGameConstants.saveNewSessionButtonKey,
      style: FilledButton.styleFrom(
        backgroundColor: ThemeConstants.rustAccentGlow,
        foregroundColor: Colors.white,
        padding: const EdgeInsets.symmetric(
          horizontal: FerrisWardrobeConstants.storeBtnPadH,
          vertical: FerrisWardrobeConstants.storeBtnPadV,
        ),
        visualDensity: VisualDensity.compact,
      ),
      icon: const Icon(
        Icons.bookmark_add_rounded,
        size: FerrisWardrobeConstants.buttonIconSize,
      ),
      label: Text(
        _saveSlotLabel,
        style: wardrobeText(
          color: Colors.white,
          size: FerrisWardrobeConstants.labelFontSize,
        ),
      ),
      onPressed: () => _storeNamed(notifier, _autoName),
    );
  }

  Widget _buildPresetButton(
    FerrisGameNotifier notifier,
    FerrisGameThemePalette palette,
    String preset,
  ) {
    return TextButton(
      key: Key(
        '${FerrisWardrobeConstants.presetButtonKeyPrefix}${preset.toLowerCase().replaceAll(' ', '_')}',
      ),
      style: TextButton.styleFrom(
        foregroundColor: palette.secondaryText,
        padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 4.0),
        minimumSize: Size.zero,
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        visualDensity: VisualDensity.compact,
      ),
      onPressed: () => _storeNamed(notifier, preset),
      child: Text(
        '+ $preset',
        style: wardrobeText(
          color: palette.secondaryText,
          size: FerrisWardrobeConstants.sessionsChipFontSize,
          weight: FontWeight.w600,
        ),
      ),
    );
  }

  Widget _buildCloseButton(
    BuildContext context,
    FerrisGameThemePalette palette,
  ) {
    return IconButton(
      key: FerrisWardrobeConstants.vaultCloseButtonKey,
      tooltip: FerrisWardrobeConstants.closeVaultTooltip,
      visualDensity: VisualDensity.compact,
      icon: Icon(
        Icons.close_rounded,
        size: FerrisWardrobeConstants.closeIconSize,
        color: palette.secondaryText,
      ),
      onPressed: () => Navigator.of(context).pop(),
    );
  }

  Widget _buildVaultHeader(
    BuildContext context,
    FerrisGameThemePalette palette,
    FerrisGameNotifier notifier,
    int slotCount,
  ) {
    final bool canPop = Navigator.of(context).canPop();
    final Widget titleText = Text(
      '${FerrisWardrobeConstants.vaultTitle} ($slotCount)',
      style: wardrobeText(
        color: palette.primaryText,
        size: FerrisWardrobeConstants.titleFontSize,
      ),
    );

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            FerrisWardrobeConstants.compactVaultBreakpoint;
        if (isCompact) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              Row(
                children: <Widget>[
                  titleText,
                  const Spacer(),
                  _buildStoreButton(notifier),
                  if (canPop) ...<Widget>[
                    const SizedBox(width: FerrisWardrobeConstants.smallGap),
                    _buildCloseButton(context, palette),
                  ],
                ],
              ),
              const SizedBox(height: FerrisWardrobeConstants.smallGap),
              Wrap(
                spacing: FerrisWardrobeConstants.tightGap,
                runSpacing: FerrisWardrobeConstants.tightGap,
                children: <Widget>[
                  for (final String preset
                      in FerrisWardrobeConstants.quickPresetNames)
                    _buildPresetButton(notifier, palette, preset),
                ],
              ),
            ],
          );
        }
        return Row(
          children: <Widget>[
            titleText,
            const Spacer(),
            for (final String preset
                in FerrisWardrobeConstants.quickPresetNames) ...<Widget>[
              _buildPresetButton(notifier, palette, preset),
              const SizedBox(width: FerrisWardrobeConstants.tightGap),
            ],
            _buildStoreButton(notifier),
            if (canPop) ...<Widget>[
              const SizedBox(width: FerrisWardrobeConstants.smallGap),
              _buildCloseButton(context, palette),
            ],
          ],
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final FerrisGameThemePalette palette = FerrisGameThemePalette.of(context);
    final FerrisGameState game = ref.watch(ferrisGameProvider);
    final FerrisGameNotifier notifier = ref.read(ferrisGameProvider.notifier);
    final List<FerrisSaveSlotSummary> slots =
        List<FerrisSaveSlotSummary>.of(game.savedSessions)
          ..sort(
            (FerrisSaveSlotSummary a, FerrisSaveSlotSummary b) =>
                b.savedAtIso.compareTo(a.savedAtIso),
          );
    final DateTime now = DateTime.now();

    return Focus(
      focusNode: _focusNode,
      autofocus: true,
      onKeyEvent: _handleKeyEvent,
      child: ListView(
        shrinkWrap: true,
        padding: const EdgeInsets.all(
          FerrisWardrobeConstants.sessionsSurfacePadding + 4.0,
        ),
        children: <Widget>[
          _buildVaultHeader(context, palette, notifier, slots.length),
          const SizedBox(height: FerrisWardrobeConstants.mediumGap),
          if (slots.isEmpty)
            SavedCrabEmptyVault(palette: palette)
          else
            for (final FerrisSaveSlotSummary slot in slots) ...<Widget>[
              const SizedBox(height: FerrisWardrobeConstants.mediumGap),
              SavedCrabCard(
                key: ValueKey<String>(
                  '${FerrisWardrobeConstants.savedSlotCardKeyPrefix}${slot.slotId}',
                ),
                slot: slot,
                palette: palette,
                isActive: _matchesLiveState(slot, game),
                isConfirmingDelete: _pendingDeleteSlotId == slot.slotId,
                now: now,
                loadLabel: _loadSlotLabel,
                onLoad: () => _load(notifier, slot),
                onDelete: () => _requestDelete(slot.slotId),
                onCancelDelete: _cancelDelete,
                onConfirmDelete: () => _confirmDelete(notifier, slot.slotId),
              ),
            ],
          const SizedBox(height: FerrisWardrobeConstants.footerTopGap),
          Row(
            children: <Widget>[
              Expanded(
                child: SessionDirectoryFooter(
                  palette: palette,
                  pathKey: FerrisWardrobeConstants.sessionDirectoryPathKey,
                  directoryPath: _localVaultNote,
                ),
              ),
              const SizedBox(width: 8.0),
              TextButton.icon(
                key: FerrisGameConstants.newGameButtonKey,
                style: TextButton.styleFrom(
                  foregroundColor: const Color(0xFFE06D85),
                  padding: const EdgeInsets.symmetric(
                    horizontal: 10.0,
                    vertical: 6.0,
                  ),
                  visualDensity: VisualDensity.compact,
                ),
                icon: const Icon(Icons.restart_alt_rounded, size: 15.0),
                label: Text(
                  _startOverLabel,
                  style: wardrobeText(
                    color: const Color(0xFFE06D85),
                    size: FerrisWardrobeConstants.labelFontSize,
                    weight: FontWeight.w700,
                  ),
                ),
                onPressed: () {
                  if (widget.onRequestStartNewGame != null) {
                    widget.onRequestStartNewGame!();
                  } else {
                    _confirmStartNewGameFallback(context, notifier);
                  }
                },
              ),
            ],
          ),
        ],
      ),
    );
  }
}

class SavedCrabEmptyVault extends StatelessWidget {
  final FerrisGameThemePalette palette;

  const SavedCrabEmptyVault({super.key, required this.palette});

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(
        vertical: FerrisWardrobeConstants.emptyVerticalPad,
        horizontal: FerrisWardrobeConstants.emptyHorizontalPad,
      ),
      decoration: BoxDecoration(
        color: palette.cardBg,
        borderRadius: BorderRadius.circular(
          FerrisWardrobeConstants.cardRadius,
        ),
        border: Border.all(
          color: palette.subtleBorder,
          width: FerrisWardrobeConstants.cardBorderWidth,
        ),
      ),
      child: Center(
        child: Text(
          FerrisWardrobeConstants.emptyVault,
          style: wardrobeText(
            color: palette.secondaryText,
            size: FerrisWardrobeConstants.labelFontSize,
            weight: FontWeight.w400,
          ),
        ),
      ),
    );
  }
}

class SavedCrabCard extends StatelessWidget {
  static const String confirmDeleteKeyPrefix = 'ferris_confirm_delete_slot_';
  static const String cancelDeleteKeyPrefix = 'ferris_cancel_delete_slot_';
  static const String _confirmDeleteLabel = 'Delete';
  static const String _cancelDeleteLabel = 'Cancel';
  static const Color _deleteDangerColor = Color(0xFFE06D85);

  final FerrisSaveSlotSummary slot;
  final FerrisGameThemePalette palette;
  final bool isActive;
  final bool isConfirmingDelete;
  final DateTime now;
  final String loadLabel;
  final VoidCallback onLoad;
  final VoidCallback onDelete;
  final VoidCallback? onCancelDelete;
  final VoidCallback? onConfirmDelete;

  const SavedCrabCard({
    super.key,
    required this.slot,
    required this.palette,
    required this.isActive,
    this.isConfirmingDelete = false,
    required this.now,
    this.loadLabel = 'Load Slot',
    required this.onLoad,
    required this.onDelete,
    this.onCancelDelete,
    this.onConfirmDelete,
  });

  String _formatSavedAgo() {
    final DateTime? saved = DateTime.tryParse(slot.savedAtIso);
    if (saved == null) return FerrisWardrobeConstants.savedJustNow;
    final Duration diff = now.difference(saved);
    if (diff.inSeconds < FerrisWardrobeConstants.secondsPerMinute) {
      return FerrisWardrobeConstants.savedJustNow;
    }
    if (diff.inMinutes < FerrisWardrobeConstants.minutesPerHour) {
      return FerrisWardrobeConstants.minutesAgo(diff.inMinutes);
    }
    if (diff.inHours < FerrisWardrobeConstants.hoursPerDay) {
      return FerrisWardrobeConstants.hoursAgo(diff.inHours);
    }
    return FerrisWardrobeConstants.daysAgo(diff.inDays);
  }

  Widget _buildAvatar() {
    return Container(
      width: FerrisWardrobeConstants.avatarBoxWidth,
      height: FerrisWardrobeConstants.avatarBoxHeight,
      clipBehavior: Clip.none,
      alignment: Alignment.center,
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(
          FerrisWardrobeConstants.avatarBoxRadius,
        ),
        color: slot.cosmetics.shellColor.baseColor.withValues(
          alpha: FerrisWardrobeConstants.avatarFillAlpha,
        ),
        border: Border.all(
          color: slot.cosmetics.shellColor.baseColor.withValues(
            alpha: FerrisWardrobeConstants.avatarBorderAlpha,
          ),
        ),
      ),
      child: FittedBox(
        fit: BoxFit.contain,
        child: AnimatedFerrisMascot(
          size: FerrisWardrobeConstants.avatarMascotSize,
          showGlow: false,
          isAnimated: false,
          cosmeticsOverride: slot.cosmetics,
          enableTapToPlay: false,
        ),
      ),
    );
  }

  Widget _buildSummaryColumn() {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Wrap(
          spacing: FerrisWardrobeConstants.mediumGap,
          runSpacing: FerrisWardrobeConstants.tightGap,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: <Widget>[
            Text(
              slot.displayName,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: wardrobeText(
                color: palette.primaryText,
                size: FerrisWardrobeConstants.titleFontSize,
              ),
            ),
            Text(
              FerrisWardrobeConstants.levelBadge(slot.level),
              style: wardrobeText(
                color: ThemeConstants.rustAccentGlow,
                size: FerrisWardrobeConstants.sessionsChipFontSize,
              ),
            ),
            if (isActive)
              Text(
                FerrisWardrobeConstants.activeBadge,
                style: wardrobeText(
                  color: FerrisWardrobeConstants.activeBadgeAccent,
                  size: FerrisWardrobeConstants.sessionsChipFontSize,
                ),
              ),
            Text(
              _formatSavedAgo(),
              style: wardrobeText(
                color: palette.secondaryText,
                size: FerrisWardrobeConstants.footerFontSize,
                weight: FontWeight.w400,
              ),
            ),
          ],
        ),
        const SizedBox(height: FerrisWardrobeConstants.smallGap),
        Text(
          '${slot.computeTokens} Shells  ·  Mood ${(slot.happiness * 100).round()}%',
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: wardrobeText(
            color: palette.secondaryText,
            size: FerrisWardrobeConstants.sessionsChipFontSize,
            weight: FontWeight.w500,
          ),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final Color border =
        isActive ? ThemeConstants.rustAccentGlow : palette.subtleBorder;
    final Color bg = isActive
        ? ThemeConstants.rustAccentGlow.withValues(
            alpha: FerrisWardrobeConstants.justStoredTintAlpha,
          )
        : palette.cardBg;

    return Container(
      padding: const EdgeInsets.all(FerrisWardrobeConstants.cardPadding),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(FerrisWardrobeConstants.cardRadius),
        border: Border.all(
          color: border,
          width: isActive
              ? FerrisWardrobeConstants.activeBorderWidth
              : FerrisWardrobeConstants.cardBorderWidth,
        ),
      ),
      child: Row(
        children: <Widget>[
          _buildAvatar(),
          const SizedBox(width: FerrisWardrobeConstants.avatarGap),
          Expanded(child: _buildSummaryColumn()),
          const SizedBox(width: FerrisWardrobeConstants.rowGap),
          if (isConfirmingDelete) ...<Widget>[
            TextButton(
              key: ValueKey<String>('$cancelDeleteKeyPrefix${slot.slotId}'),
              style: TextButton.styleFrom(
                foregroundColor: palette.secondaryText,
                padding:
                    const EdgeInsets.symmetric(horizontal: 8.0, vertical: 4.0),
                visualDensity: VisualDensity.compact,
              ),
              onPressed: onCancelDelete,
              child: Text(
                _cancelDeleteLabel,
                style: wardrobeText(
                  color: palette.secondaryText,
                  size: FerrisWardrobeConstants.sessionsChipFontSize,
                  weight: FontWeight.w600,
                ),
              ),
            ),
            const SizedBox(width: FerrisWardrobeConstants.smallGap),
            FilledButton(
              key: ValueKey<String>('$confirmDeleteKeyPrefix${slot.slotId}'),
              style: FilledButton.styleFrom(
                backgroundColor: _deleteDangerColor,
                foregroundColor: Colors.white,
                padding:
                    const EdgeInsets.symmetric(horizontal: 10.0, vertical: 4.0),
                visualDensity: VisualDensity.compact,
              ),
              onPressed: onConfirmDelete ?? onDelete,
              child: Text(
                _confirmDeleteLabel,
                style: wardrobeText(
                  color: Colors.white,
                  size: FerrisWardrobeConstants.sessionsChipFontSize,
                  weight: FontWeight.w700,
                ),
              ),
            ),
          ] else ...<Widget>[
            TextButton.icon(
              key: ValueKey<String>(
                '${FerrisWardrobeConstants.loadSlotKeyPrefix}${slot.slotId}',
              ),
              style: TextButton.styleFrom(
                foregroundColor: ThemeConstants.rustAccentGlow,
                padding:
                    const EdgeInsets.symmetric(horizontal: 8.0, vertical: 4.0),
                visualDensity: VisualDensity.compact,
              ),
              icon: const Icon(Icons.folder_open_rounded, size: 15.0),
              label: Text(
                loadLabel,
                style: wardrobeText(
                  color: ThemeConstants.rustAccentGlow,
                  size: FerrisWardrobeConstants.sessionsChipFontSize,
                  weight: FontWeight.w700,
                ),
              ),
              onPressed: onLoad,
            ),
            IconButton(
              key: ValueKey<String>(
                '${FerrisWardrobeConstants.deleteSlotKeyPrefix}${slot.slotId}',
              ),
              tooltip: FerrisWardrobeConstants.deleteTooltip,
              visualDensity: VisualDensity.compact,
              icon: Icon(
                Icons.delete_outline_rounded,
                color: palette.secondaryText,
              ),
              onPressed: onDelete,
            ),
          ],
        ],
      ),
    );
  }
}

class SessionDirectoryFooter extends StatelessWidget {
  final FerrisGameThemePalette palette;
  final Key pathKey;
  final String directoryPath;

  const SessionDirectoryFooter({
    super.key,
    required this.palette,
    required this.pathKey,
    required this.directoryPath,
  });

  static String _sanitizeDisplayLabel(String raw) {
    if (raw.contains('://') || raw.contains('/') || raw.contains('\\')) {
      return 'Saved locally on this device';
    }
    return raw.trim().isEmpty ? 'Saved locally on this device' : raw;
  }

  @override
  Widget build(BuildContext context) {
    return Row(
      children: <Widget>[
        Icon(
          Icons.shield_outlined,
          size: FerrisWardrobeConstants.footerIconSize,
          color: palette.secondaryText,
        ),
        const SizedBox(width: FerrisWardrobeConstants.tightGap),
        Expanded(
          child: Text(
            _sanitizeDisplayLabel(directoryPath),
            key: pathKey,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: wardrobeText(
              color: palette.secondaryText,
              size: FerrisWardrobeConstants.footerFontSize,
              weight: FontWeight.w400,
            ),
          ),
        ),
      ],
    );
  }
}
