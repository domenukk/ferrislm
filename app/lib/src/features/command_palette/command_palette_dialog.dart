import 'dart:async' show unawaited;

import 'package:ferrislm_app/src/core/constants/command_palette_constants.dart';
import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../chat/providers/chat_provider.dart';
import '../composer/models/slash_command.dart';
import '../composer/providers/composer_provider.dart';
import 'command_palette_models.dart';
import 'goal_setup_sheet.dart';

class CommandPaletteModal extends StatefulWidget {
  final bool isAnonymousMode;
  final void Function(SlashCommandKind) onCommandSelected;
  final ValueChanged<String>? onSlashCommandText;

  const CommandPaletteModal({
    super.key,
    required this.isAnonymousMode,
    required this.onCommandSelected,
    this.onSlashCommandText,
  });

  @override
  State<CommandPaletteModal> createState() => _CommandPaletteModalState();
}

class _CommandPaletteModalState extends State<CommandPaletteModal> {
  final TextEditingController _searchController = TextEditingController();
  final FocusNode _searchFocus = FocusNode();
  String _searchQuery = '';

  late final List<_CommandEntry> _allCommands = SlashCommand.defaultCommands
      .map(
        (cmd) => _CommandEntry(
          kind: SlashCommandKind.fromCommand(cmd.command),
          label: cmd.command,
          description: cmd.description,
          isDestructive: cmd.isDestructive,
        ),
      )
      .toList();

  @override
  void initState() {
    super.initState();
    _searchController.addListener(() {
      setState(() {
        _searchQuery = _searchController.text.toLowerCase();
      });
    });
    // Request focus for keyboard navigation readiness
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      _searchFocus.requestFocus();
    });
  }

  @override
  void dispose() {
    _searchController.dispose();
    _searchFocus.dispose();
    super.dispose();
  }

  void _handleCommand(SlashCommandKind kind, BuildContext hostContext) {
    if (kind == SlashCommandKind.goal) {
      if (!hostContext.mounted) return;
      ModalGate.show<void>(
        context: hostContext,
        builder: (sheetCtx) => Align(
          alignment: Alignment.bottomCenter,
          child: GoalSetupSheet(
            onSubmit: (tokens, mins, stop) {
              Navigator.of(sheetCtx).pop();
              final String goalCommand =
                  CommandPaletteConstants.formatGoalSetSlashCommand(
                tokens: tokens,
                mins: mins,
                stop: stop,
              );
              final ValueChanged<String>? textCallback =
                  widget.onSlashCommandText;
              if (textCallback != null) {
                textCallback(goalCommand);
                return;
              }
              if (hostContext.mounted) {
                try {
                  final ProviderContainer container = ProviderScope.containerOf(
                    hostContext,
                    listen: false,
                  );
                  final thinking =
                      container.read(composerProvider).thinkingMode;
                  unawaited(
                    container.read(chatProvider.notifier).sendMessage(
                          goalCommand,
                          const [],
                          thinkingMode: thinking,
                        ),
                  );
                  return;
                } on StateError catch (err) {
                  debugPrint(
                    '[CommandPaletteModal] Fallback goal selection without ProviderScope: $err',
                  );
                }
              }
              widget.onCommandSelected(kind);
            },
          ),
        ),
      );
    } else {
      widget.onCommandSelected(kind);
    }
  }

  List<_CommandEntry> _filteredCommands() {
    return _allCommands.where((cmd) {
      if (cmd.label.toLowerCase().contains(_searchQuery) ||
          cmd.description.toLowerCase().contains(_searchQuery)) {
        if (widget.isAnonymousMode && cmd.kind == SlashCommandKind.schedule) {
          return false;
        }
        return true;
      }
      return false;
    }).toList();
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final Color errorColor = theme.colorScheme.error;
    final filteredCommands = _filteredCommands();

    return Padding(
      padding: EdgeInsets.only(
        bottom: MediaQuery.of(context).viewInsets.bottom,
      ),
      child: ConstrainedBox(
        key: const Key(CommandPaletteConstants.mobilePaletteModalKey),
        constraints: const BoxConstraints(
          maxHeight: CommandPaletteConstants.mobileModalMaxHeight,
        ),
        child: Column(
          children: <Widget>[
            Padding(
              padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
              child: TextField(
                key: const Key(
                  CommandPaletteConstants.mobilePaletteSearchFieldKey,
                ),
                controller: _searchController,
                focusNode: _searchFocus,
                decoration: const InputDecoration(
                  prefixIcon: Icon(Icons.search),
                  hintText: StudioAndAttachmentStrings.typeSlashCommand,
                ),
                onSubmitted: (_) {
                  if (filteredCommands.isNotEmpty) {
                    final NavigatorState nav = Navigator.of(context);
                    final BuildContext hostCtx = nav.context;
                    nav.pop();
                    _handleCommand(filteredCommands.first.kind, hostCtx);
                  }
                },
              ),
            ),
            if (widget.isAnonymousMode)
              Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.spacingLarge,
                  vertical: LayoutConstants.spacingTiny,
                ),
                child: Text(
                  StudioAndAttachmentStrings.anonymousModeExclusions,
                  style: TextStyle(
                    color: errorColor,
                    fontSize:
                        CommandPaletteConstants.mobileAnonymousNoticeFontSize,
                  ),
                ),
              ),
            Expanded(
              child: ListView.builder(
                itemCount: filteredCommands.length,
                itemBuilder: (context, index) => _buildCommandTile(
                  cmd: filteredCommands[index],
                  errorColor: errorColor,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildCommandTile({
    required _CommandEntry cmd,
    required Color errorColor,
  }) {
    return ListTile(
      key: Key(CommandPaletteConstants.mobileCommandItemKey(cmd.label)),
      title: Row(
        children: <Widget>[
          Flexible(
            child: Text(
              cmd.label,
              style: const TextStyle(fontWeight: FontWeight.bold),
              overflow: TextOverflow.ellipsis,
            ),
          ),
          if (cmd.isDestructive) ...<Widget>[
            const SizedBox(width: LayoutConstants.spacingSmall),
            Container(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingTiny,
                vertical: LayoutConstants.spacingMicro,
              ),
              decoration: BoxDecoration(
                color: errorColor.withValues(
                  alpha: CommandPaletteConstants.mobileDestructiveFillAlpha,
                ),
                borderRadius: BorderRadius.circular(
                  LayoutConstants.radiusSmall,
                ),
              ),
              child: Text(
                StringConstants.destructivePreview,
                style: TextStyle(
                  color: errorColor,
                  fontSize:
                      CommandPaletteConstants.mobileDestructiveBadgeFontSize,
                ),
              ),
            ),
          ],
        ],
      ),
      subtitle: Text(cmd.description),
      onTap: () {
        final NavigatorState nav = Navigator.of(context);
        final BuildContext hostCtx = nav.context;
        nav.pop();
        _handleCommand(cmd.kind, hostCtx);
      },
    );
  }
}

class _CommandEntry {
  final SlashCommandKind kind;
  final String label;
  final String description;
  final bool isDestructive;

  const _CommandEntry({
    required this.kind,
    required this.label,
    required this.description,
    this.isDestructive = false,
  });
}
