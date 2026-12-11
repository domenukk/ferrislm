import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/rust/api/personal_assistant.dart';
import 'memory_vault_card_constants.dart';

/// Section for inspecting, editing, and saving static Persona Markdown slots
/// (`SOUL.md`, `USER.md`, `MEMORY.md`) with responsive token estimates.
class MemoryVaultPersonaSection extends StatelessWidget {
  final PersonaMarkdownFileKind selectedKind;
  final ValueChanged<PersonaMarkdownFileKind> onSelectPersonaKind;
  final Map<PersonaMarkdownFileKind, PersonaMarkdownSlotDto> slots;
  final TextEditingController personaEditorController;
  final VoidCallback onSavePersonaSlot;
  final String? statusNote;

  const MemoryVaultPersonaSection({
    super.key,
    required this.selectedKind,
    required this.onSelectPersonaKind,
    required this.slots,
    required this.personaEditorController,
    required this.onSavePersonaSlot,
    this.statusNote,
  });

  static String friendlyTitleFor(PersonaMarkdownFileKind kind) =>
      switch (kind) {
        PersonaMarkdownFileKind.soul =>
          MemoryVaultCardConstants.personaTabLabel,
        PersonaMarkdownFileKind.user =>
          MemoryVaultCardConstants.aboutYouTabLabel,
        PersonaMarkdownFileKind.memory =>
          MemoryVaultCardConstants.notesTabLabel,
      };

  static String friendlySubtitleFor(PersonaMarkdownFileKind kind) =>
      switch (kind) {
        PersonaMarkdownFileKind.soul =>
          MemoryVaultCardConstants.personaSlotSubtitle,
        PersonaMarkdownFileKind.user =>
          MemoryVaultCardConstants.aboutYouSlotSubtitle,
        PersonaMarkdownFileKind.memory =>
          MemoryVaultCardConstants.notesSlotSubtitle,
      };

  Widget _buildPersonaSegmentedButton(
    ThemeData theme, {
    required bool isCompact,
    required bool isVeryNarrow,
  }) {
    return SegmentedButton<PersonaMarkdownFileKind>(
      key: const Key(
        ToolActionConstants.memoryVaultPersonaSegmentedButtonKey,
      ),
      showSelectedIcon: !isCompact,
      style: ButtonStyle(
        visualDensity:
            isCompact ? VisualDensity.compact : VisualDensity.standard,
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        textStyle: isVeryNarrow
            ? WidgetStateProperty.all(
                theme.textTheme.labelMedium?.copyWith(
                  fontSize: LayoutConstants.fontSizeCaption,
                ),
              )
            : null,
        padding: WidgetStateProperty.all(
          EdgeInsets.symmetric(
            horizontal: isVeryNarrow
                ? LayoutConstants.spacingMicro
                : (isCompact
                    ? LayoutConstants.spacingTiny
                    : LayoutConstants.spacingMedium),
          ),
        ),
      ),
      segments: PersonaMarkdownFileKind.values
          .map(
            (PersonaMarkdownFileKind k) =>
                ButtonSegment<PersonaMarkdownFileKind>(
              value: k,
              label: Text(
                friendlyTitleFor(k),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
              ),
            ),
          )
          .toList(growable: false),
      selected: <PersonaMarkdownFileKind>{selectedKind},
      onSelectionChanged: (Set<PersonaMarkdownFileKind> next) {
        if (next.isNotEmpty) {
          onSelectPersonaKind(next.first);
        }
      },
    );
  }

  Widget _buildHeaderSelectorRow(ThemeData theme, int tokenEst) {
    final Widget tokenBadge = Text(
      MemoryVaultCardConstants.tokenBadge(tokenEst),
      key: const Key(
        ToolActionConstants.memoryVaultPersonaTokenCountKey,
      ),
      style: theme.textTheme.bodySmall?.copyWith(
        color: theme.colorScheme.onSurfaceVariant,
        fontWeight: FontWeight.w600,
        fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
      ),
    );

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.memoryVaultBreakpoint;
        final bool isVeryNarrow =
            constraints.maxWidth < LayoutConstants.memoryVaultNarrowBreakpoint;
        final Widget segmentedButton = _buildPersonaSegmentedButton(
          theme,
          isCompact: isCompact,
          isVeryNarrow: isVeryNarrow,
        );

        if (isCompact) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: <Widget>[
                  Text(
                    MemoryVaultCardConstants.personaHeaderLabel,
                    style: theme.textTheme.labelMedium?.copyWith(
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  tokenBadge,
                ],
              ),
              const SizedBox(height: LayoutConstants.spacingTiny),
              segmentedButton,
            ],
          );
        }

        return Row(
          children: <Widget>[
            Expanded(child: segmentedButton),
            const SizedBox(width: LayoutConstants.spacingSmall),
            tokenBadge,
          ],
        );
      },
    );
  }

  Widget _buildSaveFooterRow(ThemeData theme) {
    final Widget saveButton = OutlinedButton.icon(
      key: const Key(
        ToolActionConstants.memoryVaultSavePersonaButtonKey,
      ),
      icon: const Icon(
        Icons.save_outlined,
        size: LayoutConstants.iconSizeSmall,
      ),
      label: Text(
        MemoryVaultCardConstants.savePersonaLabel(
          friendlyTitleFor(selectedKind),
        ),
      ),
      onPressed: onSavePersonaSlot,
    );

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.memoryVaultBreakpoint;
        if (statusNote == null) {
          return Align(
            alignment: Alignment.centerLeft,
            child: saveButton,
          );
        }
        final Widget statusText = Text(
          statusNote!,
          key: const Key(
            ToolActionConstants.memoryVaultStatusNoteKey,
          ),
          style: theme.textTheme.bodySmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        );
        if (isCompact) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              saveButton,
              const SizedBox(height: LayoutConstants.spacingTiny),
              statusText,
            ],
          );
        }
        return Row(
          children: <Widget>[
            saveButton,
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(child: statusText),
          ],
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final PersonaMarkdownSlotDto? currentSlot = slots[selectedKind];
    final int tokenEst = currentSlot?.tokenEstimate ?? 0;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        _buildHeaderSelectorRow(theme, tokenEst),
        const SizedBox(height: LayoutConstants.spacingTiny),
        Text(
          friendlySubtitleFor(selectedKind),
          style: theme.textTheme.bodySmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        TextField(
          key: const Key(
            ToolActionConstants.memoryVaultPersonaEditorFieldKey,
          ),
          controller: personaEditorController,
          maxLines: 3,
          style: theme.textTheme.bodySmall?.copyWith(
            fontFamily: MemoryVaultCardConstants.monospaceFontFamily,
          ),
          decoration: InputDecoration(
            isDense: true,
            hintText: MemoryVaultCardConstants.editorHint(
              friendlyTitleFor(selectedKind),
            ),
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        _buildSaveFooterRow(theme),
      ],
    );
  }
}
