import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/shortcuts_help_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../providers/keybindings_provider.dart';

/// Modal dialog dynamically rendering resolved keyboard shortcuts from `keybindingsProvider`
/// (`Track L84.J.4` — mirrors Rust `KeybindingsSnapshot` SSOT across all 7 contexts).
class ShortcutsHelpDialog extends ConsumerStatefulWidget {
  const ShortcutsHelpDialog({super.key});

  /// Displays the keyboard shortcuts help dialog via [`ModalGate`] (`max_concurrent_modals == 1`).
  static Future<void> show(BuildContext context) {
    return ModalGate.show<void>(
      context: context,
      builder: (context) => const ShortcutsHelpDialog(),
    );
  }

  @override
  ConsumerState<ShortcutsHelpDialog> createState() =>
      _ShortcutsHelpDialogState();
}

class _ShortcutsHelpDialogState extends ConsumerState<ShortcutsHelpDialog> {
  final ScrollController _scrollController = ScrollController();

  static bool _isGuiShortcutEntry(ResolvedKeybindingEntry entry) =>
      entry.action != KeyActionKind.appInterrupt &&
      entry.action != KeyActionKind.appExit;

  static List<ResolvedKeybindingEntry> _guiEntriesForContext(
    KeybindingsState state,
    KeyContextKind kind,
  ) =>
      state
          .entriesForContext(kind)
          .where(_isGuiShortcutEntry)
          .toList(growable: false);

  @override
  void dispose() {
    _scrollController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final keybindingsState = ref.watch(keybindingsProvider);
    final isPhone =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    final nonEmptyContexts = KeyContextKind.values
        .where(
            (kind) => _guiEntriesForContext(keybindingsState, kind).isNotEmpty)
        .toList(growable: false);

    return CallbackShortcuts(
      bindings: <ShortcutActivator, VoidCallback>{
        const SingleActivator(LogicalKeyboardKey.escape): () =>
            Navigator.of(context).maybePop(),
      },
      child: Focus(
        autofocus: true,
        child: AlertDialog(
          key: const Key(ShortcutsHelpConstants.shortcutsHelpDialogKey),
          insetPadding: EdgeInsets.symmetric(
            horizontal: isPhone ? 16.0 : 40.0,
            vertical: 24.0,
          ),
          title: Row(
            children: <Widget>[
              Icon(
                Icons.keyboard_outlined,
                size: LayoutConstants.iconSizeMedium,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              const Expanded(
                child: Text(
                  StringConstants.dialogTitleKeyboardShortcuts,
                  overflow: TextOverflow.ellipsis,
                ),
              ),
            ],
          ),
          content: ConstrainedBox(
            constraints: BoxConstraints(
              maxWidth: ShortcutsHelpConstants.dialogMaxWidth,
              maxHeight: MediaQuery.sizeOf(context).height *
                  (isPhone
                      ? ShortcutsHelpConstants.dialogPhoneMaxHeightFraction
                      : ShortcutsHelpConstants.dialogDesktopMaxHeightFraction),
            ),
            child: Scrollbar(
              key: const Key(ShortcutsHelpConstants.shortcutsHelpScrollbarKey),
              controller: _scrollController,
              thumbVisibility: isPhone,
              child: SingleChildScrollView(
                controller: _scrollController,
                padding: EdgeInsets.only(right: isPhone ? 14.0 : 4.0),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    for (int i = 0;
                        i < nonEmptyContexts.length;
                        i++) ...<Widget>[
                      ..._buildContextSection(
                        theme: theme,
                        contextKind: nonEmptyContexts[i],
                        entries: _guiEntriesForContext(
                          keybindingsState,
                          nonEmptyContexts[i],
                        ),
                        isMacOs: keybindingsState.isMacOs,
                        isPhone: isPhone,
                        showTrailingDivider: i < nonEmptyContexts.length - 1,
                      ),
                    ],
                  ],
                ),
              ),
            ),
          ),
          actions: <Widget>[
            TextButton(
              key:
                  const Key(ShortcutsHelpConstants.shortcutsHelpCloseButtonKey),
              onPressed: () => Navigator.of(context).pop(),
              child: const Text(ShortcutsHelpConstants.closeButtonLabel),
            ),
          ],
        ),
      ),
    );
  }

  List<Widget> _buildContextSection({
    required ThemeData theme,
    required KeyContextKind contextKind,
    required List<ResolvedKeybindingEntry> entries,
    required bool isMacOs,
    required bool isPhone,
    required bool showTrailingDivider,
  }) {
    if (entries.isEmpty) {
      return const <Widget>[];
    }
    return <Widget>[
      Text(
        contextKind.displayCategory,
        key: Key(ShortcutsHelpConstants.sectionCategoryKey(contextKind.name)),
        style: theme.textTheme.labelMedium?.copyWith(
          color: theme.colorScheme.onSurfaceVariant,
          fontWeight: FontWeight.bold,
        ),
      ),
      const SizedBox(height: ShortcutsHelpConstants.sectionSpacing),
      for (final entry in entries) ...<Widget>[
        _buildShortcutRow(
          theme,
          entry.formattedPrimaryChord(isMacOs: isMacOs),
          entry.label,
          actionName: entry.action.name,
          isPhone: isPhone,
        ),
        const SizedBox(height: ShortcutsHelpConstants.sectionSpacing),
      ],
      if (showTrailingDivider) ...<Widget>[
        const Divider(),
        const SizedBox(height: ShortcutsHelpConstants.sectionSpacing),
      ],
    ];
  }

  Widget _buildShortcutRow(
    ThemeData theme,
    String keysLabel,
    String description, {
    required String actionName,
    required bool isPhone,
  }) {
    return Row(
      key: Key(ShortcutsHelpConstants.shortcutRowKey(actionName)),
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: <Widget>[
        Expanded(
          child: Text(
            description,
            style: isPhone
                ? theme.textTheme.bodySmall
                : theme.textTheme.bodyMedium,
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Container(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall,
            vertical: ShortcutsHelpConstants.keyBadgeVerticalPadding,
          ),
          decoration: BoxDecoration(
            color: theme.colorScheme.surfaceContainerHighest,
            borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
          ),
          child: Text(
            keysLabel,
            style: theme.textTheme.labelSmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontWeight: FontWeight.w600,
            ),
          ),
        ),
      ],
    );
  }
}
