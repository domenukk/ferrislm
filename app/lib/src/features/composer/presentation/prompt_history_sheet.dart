import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../domain/prompt_history_controller.dart';
import '../providers/composer_provider.dart';
import 'widgets/attachment_dialog_helpers.dart';

/// Modal bottom sheet and desktop dialog for browsing, searching, and 1-tap
/// inserting or re-sending previously submitted user prompts.
class PromptHistorySheet extends ConsumerStatefulWidget {
  final ValueChanged<String> onInsertPrompt;
  final ValueChanged<String>? onSendPrompt;
  final PromptHistoryController? controller;

  const PromptHistorySheet({
    super.key,
    required this.onInsertPrompt,
    this.onSendPrompt,
    this.controller,
  });

  /// Opens the prompt history sheet.
  static Future<void> show(
    BuildContext context, {
    required ValueChanged<String> onInsertPrompt,
    ValueChanged<String>? onSendPrompt,
    PromptHistoryController? controller,
  }) {
    bool completed = false;
    return ModalGate.show<void>(
      context: context,
      builder: (ctx) => ModalGateDisposeGuard(
        isCompleted: () => completed,
        child: Align(
          alignment: Alignment.bottomCenter,
          child: Material(
            type: MaterialType.transparency,
            child: PromptHistorySheet(
              onInsertPrompt: onInsertPrompt,
              onSendPrompt: onSendPrompt,
              controller: controller,
            ),
          ),
        ),
      ),
    ).whenComplete(() {
      completed = true;
    });
  }

  @override
  ConsumerState<PromptHistorySheet> createState() => _PromptHistorySheetState();
}

class _PromptHistorySheetState extends ConsumerState<PromptHistorySheet> {
  late final TextEditingController _searchController;
  String _searchQuery = '';

  @override
  void initState() {
    super.initState();
    _searchController = TextEditingController();
    _searchController.addListener(_handleSearchChanged);
  }

  void _handleSearchChanged() {
    final query = _searchController.text.trim().toLowerCase();
    if (query != _searchQuery) {
      setState(() {
        _searchQuery = query;
      });
    }
  }

  @override
  void dispose() {
    _searchController.removeListener(_handleSearchChanged);
    _searchController.dispose();
    super.dispose();
  }

  List<String> _getFilteredEntries(List<String> allEntries) {
    if (_searchQuery.isEmpty) {
      return allEntries.reversed.toList(growable: false);
    }
    return allEntries.reversed
        .where((p) => p.toLowerCase().contains(_searchQuery))
        .toList(growable: false);
  }

  Widget _buildHeaderRow(ThemeData theme, int totalCount) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(16.0, 6.0, 16.0, 8.0),
      child: Row(
        children: <Widget>[
          Icon(
            Icons.history_rounded,
            size: 18.0,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: 8.0),
          Text(
            StudioAndAttachmentStrings.promptHistoryTitle,
            style: theme.textTheme.titleMedium?.copyWith(
              fontWeight: FontWeight.w700,
            ),
          ),
          const SizedBox(width: 8.0),
          Container(
            padding: const EdgeInsets.symmetric(
              horizontal: 6.0,
              vertical: 2.0,
            ),
            decoration: BoxDecoration(
              color: theme.colorScheme.surfaceContainerHighest,
              borderRadius: BorderRadius.circular(10.0),
            ),
            child: Text(
              '$totalCount',
              style: theme.textTheme.labelSmall?.copyWith(
                fontWeight: FontWeight.w700,
              ),
            ),
          ),
          const Spacer(),
          IconButton(
            icon: const Icon(Icons.close_rounded, size: 18.0),
            visualDensity: VisualDensity.compact,
            onPressed: () => Navigator.of(context).pop(),
          ),
        ],
      ),
    );
  }

  Widget _buildSearchField(ThemeData theme) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 16.0),
      child: TextField(
        key: const Key('prompt_history_search_input'),
        controller: _searchController,
        decoration: InputDecoration(
          isDense: true,
          hintText: StudioAndAttachmentStrings.searchPastPromptsPlaceholder,
          hintStyle: TextStyle(
            fontSize: 12.5,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          prefixIcon: const Icon(Icons.search_rounded, size: 16.0),
          suffixIcon: _searchQuery.isNotEmpty
              ? IconButton(
                  icon: const Icon(Icons.clear_rounded, size: 15.0),
                  onPressed: () => _searchController.clear(),
                )
              : null,
          filled: true,
          fillColor:
              theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.4),
          contentPadding: const EdgeInsets.symmetric(
            horizontal: 10.0,
            vertical: 8.0,
          ),
          border: OutlineInputBorder(
            borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
            borderSide: BorderSide.none,
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final PromptHistoryController historyController =
        widget.controller ?? ref.watch(promptHistoryControllerProvider);
    final composerState = ref.watch(composerProvider);
    final List<String> allEntries = historyController.entries.isNotEmpty
        ? historyController.entries
        : composerState.historyEntries;
    final List<String> filtered = _getFilteredEntries(allEntries);

    return Container(
      key: const Key('composer_prompt_history_sheet'),
      constraints: BoxConstraints(
        maxHeight: MediaQuery.of(context).size.height * 0.72,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainer,
        borderRadius: const BorderRadius.vertical(
          top: Radius.circular(LayoutConstants.radiusLarge),
        ),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Center(
            child: Container(
              margin: const EdgeInsets.only(top: 8.0, bottom: 4.0),
              width: 36.0,
              height: 4.0,
              decoration: BoxDecoration(
                color:
                    theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.4),
                borderRadius: BorderRadius.circular(2.0),
              ),
            ),
          ),
          _buildHeaderRow(theme, allEntries.length),
          _buildSearchField(theme),
          const SizedBox(height: 8.0),
          Expanded(
            child: filtered.isEmpty
                ? Center(
                    key: const Key('prompt_history_empty_view'),
                    child: Padding(
                      padding: const EdgeInsets.all(24.0),
                      child: Text(
                        allEntries.isEmpty
                            ? 'No prompts sent yet.\nPrompts you submit will appear here for fast recall.'
                            : 'No prompts match "$_searchQuery".',
                        textAlign: TextAlign.center,
                        style: theme.textTheme.bodyMedium?.copyWith(
                          color: theme.colorScheme.onSurfaceVariant,
                        ),
                      ),
                    ),
                  )
                : ListView.separated(
                    key: const Key('prompt_history_list'),
                    padding: const EdgeInsets.symmetric(
                      horizontal: 16.0,
                      vertical: 4.0,
                    ),
                    itemCount: filtered.length,
                    separatorBuilder: (_, __) => const Divider(height: 1.0),
                    itemBuilder: (context, index) => _buildPromptCard(
                      context,
                      theme,
                      index: index,
                      prompt: filtered[index],
                    ),
                  ),
          ),
        ],
      ),
    );
  }

  Widget _buildPromptCardActions(
    BuildContext context,
    ThemeData theme, {
    required int index,
    required String prompt,
  }) {
    final int lineCount = prompt.split('\n').length;
    return Row(
      children: <Widget>[
        Text(
          '#${index + 1}',
          style: TextStyle(
            fontSize: 11.0,
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontWeight: FontWeight.w700,
            color: theme.colorScheme.primary,
          ),
        ),
        const SizedBox(width: 6.0),
        Expanded(
          child: Text(
            '${lineCount}L · ${prompt.length} chars',
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelSmall?.copyWith(
              fontSize: 10.5,
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ),
        IconButton(
          key: Key('prompt_history_copy_button_$index'),
          icon: const Icon(Icons.copy_outlined, size: 14.0),
          tooltip: 'Copy prompt',
          visualDensity: VisualDensity.compact,
          constraints: const BoxConstraints(minWidth: 36, minHeight: 36),
          padding: EdgeInsets.zero,
          onPressed: () async {
            try {
              await Clipboard.setData(ClipboardData(text: prompt));
              if (context.mounted) {
                NotificationCoordinator.notifyFromSnackBar(
                  context,
                  const SnackBar(
                    content: Text('Prompt copied to clipboard'),
                    duration: Duration(milliseconds: 1200),
                  ),
                );
              }
            } catch (error) {
              debugPrint(
                'PromptHistorySheet: Failed to copy prompt to clipboard: $error',
              );
            }
          },
        ),
        const SizedBox(width: 4.0),
        FilledButton.tonalIcon(
          key: Key('prompt_history_insert_button_$index'),
          icon: const Icon(Icons.edit_note_rounded, size: 14.0),
          label: const Text('Insert', style: TextStyle(fontSize: 11.0)),
          style: FilledButton.styleFrom(
            visualDensity: VisualDensity.compact,
            padding: const EdgeInsets.symmetric(
              horizontal: 8.0,
              vertical: 2.0,
            ),
          ),
          onPressed: () {
            Navigator.of(context).pop();
            widget.onInsertPrompt(prompt);
          },
        ),
        if (widget.onSendPrompt != null) ...<Widget>[
          const SizedBox(width: 4.0),
          FilledButton.icon(
            key: Key('prompt_history_send_button_$index'),
            icon: const Icon(Icons.arrow_upward_rounded, size: 14.0),
            label: const Text('Send', style: TextStyle(fontSize: 11.0)),
            style: FilledButton.styleFrom(
              visualDensity: VisualDensity.compact,
              padding: const EdgeInsets.symmetric(
                horizontal: 8.0,
                vertical: 2.0,
              ),
            ),
            onPressed: () {
              Navigator.of(context).pop();
              widget.onSendPrompt!(prompt);
            },
          ),
        ],
      ],
    );
  }

  Widget _buildPromptCard(
    BuildContext context,
    ThemeData theme, {
    required int index,
    required String prompt,
  }) {
    return Padding(
      key: Key('prompt_history_item_$index'),
      padding: const EdgeInsets.symmetric(vertical: 8.0),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          _buildPromptCardActions(
            context,
            theme,
            index: index,
            prompt: prompt,
          ),
          const SizedBox(height: 4.0),
          InkWell(
            onTap: () {
              Navigator.of(context).pop();
              widget.onInsertPrompt(prompt);
            },
            child: Text(
              prompt,
              maxLines: 3,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.bodySmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: 12.0,
                height: 1.35,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
