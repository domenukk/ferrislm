import 'package:flutter/material.dart';

import '../../../core/constants/composer_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../domain/composer_inline_tokenizer.dart';
import '../models/slash_command.dart';
import 'slash_command_autocomplete.dart';

/// Non-destructively inserts or completes [cmd] inside [currentText] at [selection]
/// (defaulting to the end of [currentText]) without dropping surrounding prose.
String insertSlashCommandPreservingContent(
  String currentText,
  SlashCommand cmd, {
  TextSelection? selection,
  ComposerActiveTriggerToken? activeTrigger,
}) {
  if (currentText.trim().isEmpty) {
    return '${cmd.command} ';
  }
  final TextSelection effectiveSelection =
      selection ?? TextSelection.collapsed(offset: currentText.length);
  return insertSlashCommandAtCursor(
    text: currentText,
    selection: effectiveSelection,
    command: cmd,
    activeTrigger: activeTrigger,
  ).text;
}

/// Leading composer action strip (attach, voice input, and slash commands).
///
/// Collapses into a compact `>` unfold button while typing (`isCollapsed == true`),
/// and shows all three clean SVG actions directly without a redundant 4th `<` button
/// when open.
class ComposerLeadingActions extends StatelessWidget {
  static const double _compactActionWidth = 34.0;

  final bool isCollapsed;
  final bool isRecordingVoice;
  final bool? isCompact;
  final VoidCallback onUnfold;
  final VoidCallback onFold;
  final VoidCallback onAttachFile;
  final VoidCallback onToggleVoice;
  final VoidCallback onOpenSlashSheet;

  const ComposerLeadingActions({
    super.key,
    required this.isCollapsed,
    required this.isRecordingVoice,
    this.isCompact,
    required this.onUnfold,
    required this.onFold,
    required this.onAttachFile,
    required this.onToggleVoice,
    required this.onOpenSlashSheet,
  });

  Widget _buildSlashIconButton(ThemeData theme, double actionBtnWidth) {
    return IconButton(
      key: const ValueKey<String>(ComposerConstants.slashButtonKey),
      constraints: BoxConstraints(
        minWidth: actionBtnWidth,
        minHeight: LayoutConstants.minTouchTargetSize,
      ),
      style: IconButton.styleFrom(
        minimumSize: Size(actionBtnWidth, LayoutConstants.minTouchTargetSize),
        tapTargetSize: MaterialTapTargetSize.padded,
        padding: EdgeInsets.zero,
      ),
      padding: EdgeInsets.zero,
      icon: OnboardingSvgIcon(
        glyph: OnboardingSvgGlyph.slashCommand,
        fallbackIcon: Icons.code_rounded,
        size: LayoutConstants.iconSizeMedium,
        color: theme.colorScheme.onSurfaceVariant,
      ),
      tooltip: StringConstants.slashCommandsTooltip,
      onPressed: onOpenSlashSheet,
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isCompactPhone = isCompact ??
        (MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint);
    final double actionBtnWidth = isCompactPhone
        ? _compactActionWidth
        : LayoutConstants.minTouchTargetSize;
    final bool showCollapsedTrigger = isCollapsed && !isRecordingVoice;

    return AnimatedSize(
      duration: ThemeConstants.animationFast,
      curve: Curves.easeOutCubic,
      alignment: Alignment.centerLeft,
      child: Row(
        key: const ValueKey<String>(ComposerConstants.leadingActionsKey),
        mainAxisSize: MainAxisSize.min,
        children: showCollapsedTrigger
            ? <Widget>[
                IconButton(
                  key: const ValueKey<String>(
                    ComposerConstants.unfoldChevronKey,
                  ),
                  constraints: BoxConstraints(
                    minWidth: isCompactPhone
                        ? _compactActionWidth
                        : LayoutConstants.minTouchTargetSize,
                    minHeight: LayoutConstants.minTouchTargetSize,
                  ),
                  style: IconButton.styleFrom(
                    minimumSize: Size(
                      isCompactPhone
                          ? _compactActionWidth
                          : LayoutConstants.minTouchTargetSize,
                      LayoutConstants.minTouchTargetSize,
                    ),
                    tapTargetSize: MaterialTapTargetSize.padded,
                    padding: EdgeInsets.zero,
                  ),
                  padding: EdgeInsets.zero,
                  icon: OnboardingSvgIcon(
                    glyph: OnboardingSvgGlyph.chevronRight,
                    fallbackIcon: Icons.chevron_right_rounded,
                    size: LayoutConstants.iconSizeSmallMedium,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                  tooltip: StudioAndAttachmentStrings.showComposerToolsTooltip,
                  onPressed: onUnfold,
                ),
              ]
            : <Widget>[
                IconButton(
                  key: const ValueKey<String>(
                    ComposerConstants.attachButtonKey,
                  ),
                  constraints: BoxConstraints(
                    minWidth: actionBtnWidth,
                    minHeight: LayoutConstants.minTouchTargetSize,
                  ),
                  padding: EdgeInsets.zero,
                  icon: OnboardingSvgIcon(
                    glyph: OnboardingSvgGlyph.paperclip,
                    fallbackIcon: Icons.attach_file,
                    size: LayoutConstants.iconSizeMedium,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                  tooltip: StringConstants.attachFile,
                  style: IconButton.styleFrom(
                    foregroundColor: theme.colorScheme.onSurfaceVariant,
                    minimumSize: Size(
                      actionBtnWidth,
                      LayoutConstants.minTouchTargetSize,
                    ),
                    tapTargetSize: MaterialTapTargetSize.padded,
                    padding: EdgeInsets.zero,
                  ),
                  onPressed: onAttachFile,
                ),
                IconButton(
                  key: const ValueKey<String>(
                    ComposerConstants.voiceButtonKey,
                  ),
                  constraints: BoxConstraints(
                    minWidth: actionBtnWidth,
                    minHeight: LayoutConstants.minTouchTargetSize,
                  ),
                  style: IconButton.styleFrom(
                    minimumSize: Size(
                      actionBtnWidth,
                      LayoutConstants.minTouchTargetSize,
                    ),
                    tapTargetSize: MaterialTapTargetSize.padded,
                    padding: EdgeInsets.zero,
                  ),
                  padding: EdgeInsets.zero,
                  icon: OnboardingSvgIcon(
                    glyph: OnboardingSvgGlyph.microphone,
                    fallbackIcon: isRecordingVoice
                        ? Icons.mic_rounded
                        : Icons.mic_none_rounded,
                    size: LayoutConstants.iconSizeMedium,
                    color: isRecordingVoice
                        ? ThemeConstants.primarySeedColor
                        : theme.colorScheme.onSurfaceVariant,
                    isHighlighted: isRecordingVoice,
                  ),
                  tooltip: isRecordingVoice
                      ? StringConstants.stopVoiceDictation
                      : StringConstants.voiceInputTooltip,
                  onPressed: onToggleVoice,
                ),
                _buildSlashIconButton(theme, actionBtnWidth),
              ],
      ),
    );
  }
}
