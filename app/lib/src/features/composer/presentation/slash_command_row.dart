import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../domain/composer_ghost_completion.dart';
import '../models/slash_command.dart';

/// One row of a slash command list, shared by the composer autocomplete and
/// the quick-access popup.
///
/// Both surfaces used to carry their own copy of this row and they drifted:
/// only one of them constrained the argument signature, and neither
/// constrained the command name or the category badge, so a long name beside a
/// long category overflowed the row on a narrow viewport.
class SlashCommandRow extends StatelessWidget {
  const SlashCommandRow({
    required this.command,
    required this.onSelect,
    this.isSelected = false,
    super.key,
  });

  final SlashCommand command;
  final ValueChanged<SlashCommand> onSelect;
  final bool isSelected;

  /// Gap between the leading icon and command text column.
  static const double _leadingIconGap = 10.0;

  /// Leading icon dimension sized cleanly for compact 46 px autocomplete rows.
  static const double _leadingIconSize = LayoutConstants.iconSizeSmallMedium;

  /// Vertical padding inside each compact autocomplete row.
  static const double _rowVerticalPadding = 5.0;

  /// Gap between the command title row and description subtitle.
  static const double _titleSubtitleGap = 1.0;

  /// Gap between the command name and its argument hint.
  static const double _argSignatureGap = 6.0;

  /// Gap between the command name and the subtle sub-options chevron cue.
  static const double _subOptionsChevronGap = 4.0;

  /// Size of the subtle monochrome chevron signaling Stage-2 sub-options.
  static const double _subOptionsChevronSize = 14.0;

  /// Resting alpha for the monochrome sub-options chevron.
  static const double _subOptionsChevronRestingAlpha = 0.62;

  /// Selected-row alpha for the highlighted sub-options chevron.
  static const double _subOptionsChevronSelectedAlpha = 0.82;

  /// Alpha applied to muted single-argument placeholder hints.
  static const double _argHintAlpha = 0.72;

  /// Gap before the trailing muted category label.
  static const double _categoryGap = 8.0;

  /// Font size of the command name.
  static const double _commandFontSize = 13.0;

  /// Font size of the argument hint.
  static const double _argSignatureFontSize = 11.0;

  /// Font size of the muted category label.
  static const double _categoryFontSize = 10.5;

  /// Alpha applied to the muted plain-text category label.
  static const double _categoryTextAlpha = 0.68;

  /// Font size of the description subtitle.
  static const double _subtitleFontSize = 11.5;

  static const Key acceptCueKey = Key('slash_command_row_accept_cue');

  /// Deterministic per-command key for the subtle sub-options chevron cue.
  static Key subOptionsCueKeyFor(String itemKeyName) =>
      ValueKey<String>('slash_command_sub_options_$itemKeyName');

  /// Maximum width of the trailing category label so the command name retains most of the row.
  static const double _categoryMaxWidth = 110.0;

  /// Gap before the monospace `→` accept cue on highlighted rows.
  static const double _acceptCueGap = 6.0;

  /// Font size of the highlighted-row `→` accept cue.
  static const double _acceptCueFontSize = 11.5;

  /// Alpha applied to the highlighted-row `→` accept cue.
  static const double _acceptCueAlpha = 0.78;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool hasSubOptions = command.hasSubOptions;
    final String displayArgHint = command.displayArgHint;
    return Semantics(
      button: true,
      selected: isSelected,
      child: Material(
        type: MaterialType.transparency,
        child: InkWell(
          onTap: () => onSelect(command),
          child: Padding(
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingMedium,
              vertical: _rowVerticalPadding,
            ),
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.center,
              children: <Widget>[
                Icon(
                  command.icon,
                  size: _leadingIconSize,
                  color: isSelected
                      ? theme.colorScheme.primary
                      : theme.colorScheme.onSurfaceVariant,
                ),
                const SizedBox(width: _leadingIconGap),
                Expanded(
                  child: Column(
                    mainAxisAlignment: MainAxisAlignment.center,
                    crossAxisAlignment: CrossAxisAlignment.start,
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      Row(
                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                        children: <Widget>[
                          Expanded(
                            child: Row(
                              mainAxisSize: MainAxisSize.min,
                              children: <Widget>[
                                Flexible(
                                  child: Text(
                                    command.command,
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: theme.textTheme.bodyMedium?.copyWith(
                                      fontSize: _commandFontSize,
                                      height: 1.2,
                                      fontWeight: isSelected
                                          ? FontWeight.w800
                                          : FontWeight.w700,
                                      fontFamily:
                                          ThemeConstants.monospaceFontFamily,
                                      fontFamilyFallback:
                                          ThemeConstants.monospaceFontFallback,
                                    ),
                                  ),
                                ),
                                if (hasSubOptions) ...<Widget>[
                                  const SizedBox(width: _subOptionsChevronGap),
                                  Icon(
                                    Icons.chevron_right_rounded,
                                    key: subOptionsCueKeyFor(
                                      command.itemKeyName,
                                    ),
                                    size: _subOptionsChevronSize,
                                    color: isSelected
                                        ? theme.colorScheme.primary.withValues(
                                            alpha:
                                                _subOptionsChevronSelectedAlpha,
                                          )
                                        : theme.colorScheme.onSurfaceVariant
                                            .withValues(
                                            alpha:
                                                _subOptionsChevronRestingAlpha,
                                          ),
                                  ),
                                ] else if (displayArgHint
                                    .isNotEmpty) ...<Widget>[
                                  const SizedBox(width: _argSignatureGap),
                                  Flexible(
                                    child: Text(
                                      displayArgHint,
                                      maxLines: 1,
                                      overflow: TextOverflow.ellipsis,
                                      style:
                                          theme.textTheme.bodySmall?.copyWith(
                                        fontFamily:
                                            ThemeConstants.monospaceFontFamily,
                                        fontFamilyFallback: ThemeConstants
                                            .monospaceFontFallback,
                                        fontSize: _argSignatureFontSize,
                                        height: 1.2,
                                        color: theme
                                            .colorScheme.onSurfaceVariant
                                            .withValues(alpha: _argHintAlpha),
                                      ),
                                    ),
                                  ),
                                ],
                              ],
                            ),
                          ),
                          const SizedBox(width: _categoryGap),
                          ConstrainedBox(
                            constraints: const BoxConstraints(
                              maxWidth: _categoryMaxWidth,
                            ),
                            child: Text(
                              command.compactCategory,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: theme.textTheme.labelSmall?.copyWith(
                                fontSize: _categoryFontSize,
                                fontWeight: FontWeight.w500,
                                height: 1.2,
                                color: theme.colorScheme.onSurfaceVariant
                                    .withValues(alpha: _categoryTextAlpha),
                              ),
                            ),
                          ),
                          if (isSelected) ...<Widget>[
                            const SizedBox(width: _acceptCueGap),
                            Text(
                              ComposerGhostCompletion.acceptCueGlyph,
                              key: acceptCueKey,
                              style: theme.textTheme.labelSmall?.copyWith(
                                fontFamily: ThemeConstants.monospaceFontFamily,
                                fontFamilyFallback:
                                    ThemeConstants.monospaceFontFallback,
                                fontSize: _acceptCueFontSize,
                                height: 1.2,
                                fontWeight: FontWeight.w700,
                                color: theme.colorScheme.primary.withValues(
                                  alpha: _acceptCueAlpha,
                                ),
                              ),
                            ),
                          ],
                        ],
                      ),
                      const SizedBox(height: _titleSubtitleGap),
                      Text(
                        command.description,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.bodySmall?.copyWith(
                          fontSize: _subtitleFontSize,
                          height: 1.2,
                          color: theme.colorScheme.onSurfaceVariant,
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
