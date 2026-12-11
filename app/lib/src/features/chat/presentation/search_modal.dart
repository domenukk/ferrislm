import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/router/app_router.dart';
import '../../../core/router/route_paths.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../rust/api/mirror/ids.dart';
import '../../../rust/api/mirror/models.dart';
import '../../layout/providers/desktop_layout_provider.dart';
import '../../project/presentation/workspace_browser.dart'
    show selectedWorkspaceFilePathProvider;
import '../../project/providers/project_provider.dart';
import '../../studio/providers/studio_provider.dart';
import '../providers/chat_provider.dart';

/// Instant full-text search modal supporting snippet highlights and branch jumping.
class SearchModal extends ConsumerStatefulWidget {
  const SearchModal({super.key});

  /// Displays the search modal dialog via [`ModalGate`] (`max_concurrent_modals == 1`).
  static Future<void> show(BuildContext context) {
    return ModalGate.show<void>(
      context: context,
      barrierDismissible: true,
      builder: (ctx) => const Dialog(
        insetPadding: EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingLarge,
        ),
        child: SearchModal(),
      ),
    );
  }

  @override
  ConsumerState<SearchModal> createState() => _SearchModalState();
}

class _SearchModalState extends ConsumerState<SearchModal> {
  final TextEditingController _searchController = TextEditingController();
  Timer? _debounceTimer;
  List<ConversationSearchResult> _results = <ConversationSearchResult>[];
  bool _isLoading = false;
  String _selectedFilter = StringConstants.searchFilterAll;

  final List<String> _filters = <String>[
    StringConstants.searchFilterAll,
    StringConstants.searchFilterChats,
    StringConstants.searchFilterArtifacts,
    StringConstants.searchFilterArticles,
  ];

  @override
  void dispose() {
    _debounceTimer?.cancel();
    _searchController.dispose();
    super.dispose();
  }

  static List<HighlightOffset> _computeHighlightOffsets(
    String text,
    String lowerNeedle,
  ) {
    if (lowerNeedle.isEmpty) return const <HighlightOffset>[];
    final String lowerText = text.toLowerCase();
    final List<HighlightOffset> offsets = <HighlightOffset>[];
    int start = 0;
    while (true) {
      final int idx = lowerText.indexOf(lowerNeedle, start);
      if (idx < 0) break;
      offsets.add(
        HighlightOffset(
          start: BigInt.from(idx),
          end: BigInt.from(idx + lowerNeedle.length),
        ),
      );
      start = idx + lowerNeedle.length;
    }
    return offsets;
  }

  static String _stripInlineMarkdown(String raw) => raw
      .replaceAll(RegExp(r'(\*\*|__|`)'), '')
      .replaceAll(RegExp(r'^\s*#{1,6}\s+', multiLine: true), '')
      .replaceAll(RegExp(r'\s+'), ' ')
      .trim();

  List<ConversationSearchResult> _collectLiveInMemoryResults(String query) {
    final lower = query.toLowerCase();
    final out = <ConversationSearchResult>[];
    final chatState = ref.read(chatProvider);
    final activeConvId =
        ref.read(routerProvider).selectedConversationId ?? 'active_session';
    for (int i = 0; i < chatState.messages.length; i++) {
      final msg = chatState.messages[i];
      if (msg.content.toLowerCase().contains(lower) ||
          msg.reasoning.text.toLowerCase().contains(lower)) {
        final String rawSnippet =
            msg.content.isNotEmpty ? msg.content : msg.reasoning.text;
        final String cleanSnippet = _stripInlineMarkdown(rawSnippet);
        final String effectiveSnippet =
            cleanSnippet.isNotEmpty ? cleanSnippet : rawSnippet;
        out.add(
          ConversationSearchResult(
            conversationId: ConversationId(field0: activeConvId),
            messageId: MessageId(field0: msg.id),
            conversationTitle: chatState.conversationTitle,
            role: msg.role.name == 'user' ? Role.user : Role.assistant,
            score: 1.0,
            snippet: effectiveSnippet,
            highlightOffsets: _computeHighlightOffsets(effectiveSnippet, lower),
            timestamp: BigInt.from(
              msg.createdAt.millisecondsSinceEpoch ~/ 1000,
            ),
          ),
        );
      }
    }
    final studioState = ref.read(studioProvider);
    for (final art in studioState.artifacts.values) {
      if (art.title.toLowerCase().contains(lower) ||
          art.latestContent.toLowerCase().contains(lower) ||
          art.kind.name.toLowerCase().contains(lower)) {
        final String snippet =
            'artifact (${art.kind.name}): ${_stripInlineMarkdown(art.latestContent)}';
        out.add(
          ConversationSearchResult(
            conversationId: ConversationId(field0: 'studio:${art.id}'),
            conversationTitle: '[Artifact] ${art.title}',
            role: null,
            score: 0.95,
            snippet: snippet,
            highlightOffsets: _computeHighlightOffsets(snippet, lower),
            timestamp: BigInt.from(
              DateTime.now().millisecondsSinceEpoch ~/ 1000,
            ),
          ),
        );
      }
    }
    final projectState = ref.read(projectProvider);
    final allLoaded = ref.read(projectProvider.notifier).allLoadedFileItems;
    final filesToSearch =
        allLoaded.isNotEmpty ? allLoaded : projectState.currentFiles;
    for (final file in filesToSearch) {
      if (file.isDirectory) continue;
      final contentText = file.content ?? '';
      if (file.name.toLowerCase().contains(lower) ||
          file.path.toLowerCase().contains(lower) ||
          contentText.toLowerCase().contains(lower)) {
        final String snippet = contentText.isNotEmpty
            ? 'workspace file: ${_stripInlineMarkdown(contentText)}'
            : 'workspace file (${file.sizeBytes} bytes): ${file.path}';
        out.add(
          ConversationSearchResult(
            conversationId: ConversationId(field0: 'workspace:${file.path}'),
            conversationTitle: '[Workspace] ${file.path}',
            role: null,
            score: 0.90,
            snippet: snippet,
            highlightOffsets: _computeHighlightOffsets(snippet, lower),
            timestamp: BigInt.from(
              DateTime.now().millisecondsSinceEpoch ~/ 1000,
            ),
          ),
        );
      }
    }
    return out;
  }

  void _onSearchChanged(String query) {
    _debounceTimer?.cancel();
    final q = query.trim();
    if (q.isEmpty) {
      setState(() {
        _results = <ConversationSearchResult>[];
        _isLoading = false;
      });
      return;
    }

    setState(() {
      _isLoading = true;
    });

    _debounceTimer = Timer(const Duration(milliseconds: 150), () async {
      final backend = ref.read(backendServiceProvider);
      final liveLocal = _collectLiveInMemoryResults(q);
      try {
        final res = await backend.searchConversations(q, limit: 50);
        final seen = <String>{
          for (final item in res)
            '${item.conversationId.field0}:${item.snippet}',
        };
        final combined = <ConversationSearchResult>[
          ...res,
          for (final item in liveLocal)
            if (seen.add('${item.conversationId.field0}:${item.snippet}')) item,
        ];
        if (mounted) {
          setState(() {
            _results = combined;
            _isLoading = false;
          });
        }
      } catch (err, stackTrace) {
        debugPrint('Conversation search failed: $err\n$stackTrace');
        if (mounted) {
          setState(() {
            _results = liveLocal;
            _isLoading = false;
          });
        }
      }
    });
  }

  void _selectResult(ConversationSearchResult result) {
    final bool isDesktop =
        MediaQuery.sizeOf(context).width >= LayoutConstants.desktopBreakpoint;
    Navigator.of(context).pop();
    final String convId = result.conversationId.field0;
    if (convId.startsWith('studio:')) {
      final String artId = convId.substring('studio:'.length);
      final art = ref.read(studioProvider).artifacts[artId];
      if (art != null) {
        ref.read(studioProvider.notifier).openArtifact(art);
      }
      if (isDesktop) {
        ref.read(routerProvider.notifier).openChat();
        ref
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.studio);
      } else {
        ref.read(routerProvider.notifier).openStudio();
      }
      return;
    }
    if (convId.startsWith('workspace:')) {
      final String rawPath = convId.substring('workspace:'.length).trim();
      if (rawPath.isNotEmpty) {
        ref.read(selectedWorkspaceFilePathProvider.notifier).state = rawPath;
        unawaited(ref.read(projectProvider.notifier).loadFileContent(rawPath));
      }
      if (isDesktop) {
        ref.read(routerProvider.notifier).openChat();
        ref
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.files);
      } else {
        ref.read(routerProvider.notifier).navigateTo(AppRoute.files);
      }
      return;
    }
    ref.read(routerProvider.notifier).openConversation(convId);
    ref.read(chatProvider.notifier).loadConversation(convId);
  }

  List<ConversationSearchResult> get _filteredResults {
    if (_selectedFilter == StringConstants.searchFilterAll) {
      return _results;
    }
    if (_selectedFilter == StringConstants.searchFilterChats) {
      return _results.where((r) => r.role != null).toList();
    }
    if (_selectedFilter == StringConstants.searchFilterArtifacts) {
      return _results
          .where(
            (r) =>
                r.conversationId.field0.startsWith('studio:') ||
                r.snippet.toLowerCase().contains('artifact'),
          )
          .toList();
    }
    if (_selectedFilter == StringConstants.searchFilterArticles) {
      return _results
          .where((r) => r.conversationId.field0.startsWith('workspace:'))
          .toList();
    }
    return _results;
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);

    return Material(
      color: theme.colorScheme.surfaceContainer,
      borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
      clipBehavior: Clip.antiAlias,
      child: Container(
        constraints: const BoxConstraints(
          maxWidth: 640.0,
          maxHeight: 520.0,
          minHeight: 360.0,
        ),
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            _buildSearchInput(theme),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildFilterChips(theme),
            const Divider(height: LayoutConstants.spacingMedium),
            Expanded(child: _buildResultsView(theme)),
          ],
        ),
      ),
    );
  }

  Widget _buildSearchInput(ThemeData theme) {
    return TextField(
      controller: _searchController,
      autofocus: true,
      onChanged: _onSearchChanged,
      decoration: InputDecoration(
        prefixIcon: const Icon(Icons.search),
        suffixIcon: _searchController.text.isNotEmpty
            ? IconButton(
                tooltip: StringConstants.searchClearTooltip,
                icon: const Icon(Icons.clear),
                constraints: const BoxConstraints(
                  minWidth: LayoutConstants.minTouchTargetSize,
                  minHeight: LayoutConstants.minTouchTargetSize,
                ),
                onPressed: () {
                  _searchController.clear();
                  _onSearchChanged('');
                },
              )
            : (Navigator.of(context).canPop()
                ? IconButton(
                    key: const Key('search_modal_close_button'),
                    tooltip: 'Close',
                    icon: const Icon(Icons.close_rounded, size: 18),
                    constraints: const BoxConstraints(
                      minWidth: LayoutConstants.minTouchTargetSize,
                      minHeight: LayoutConstants.minTouchTargetSize,
                    ),
                    onPressed: () => Navigator.of(context).maybePop(),
                  )
                : null),
        hintText:
            MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint
                ? StringConstants.searchModalCompactPlaceholder
                : StringConstants.searchModalPlaceholder,
        filled: true,
        fillColor:
            theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.45),
        contentPadding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingSmall,
        ),
      ),
    );
  }

  Widget _buildFilterChips(ThemeData theme) {
    final bool isCompact =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    return Wrap(
      spacing: isCompact ? 6.0 : LayoutConstants.spacingSmall,
      runSpacing: 6.0,
      children: _filters.map((filter) {
        final isSelected = _selectedFilter == filter;
        final String displayLabel =
            (isCompact && filter == StringConstants.searchFilterArticles)
                ? StringConstants.searchFilterFilesCompact
                : filter;
        return FilterChip(
          visualDensity: isCompact ? VisualDensity.compact : null,
          labelPadding:
              isCompact ? const EdgeInsets.symmetric(horizontal: 4.0) : null,
          label: Text(displayLabel),
          selected: isSelected,
          selectedColor:
              theme.colorScheme.primaryContainer.withValues(alpha: 0.35),
          side: BorderSide.none,
          onSelected: (selected) {
            if (selected) {
              setState(() {
                _selectedFilter = filter;
              });
            }
          },
        );
      }).toList(),
    );
  }

  Widget _buildResultsView(ThemeData theme) {
    if (_isLoading) {
      return const Center(child: CircularProgressIndicator.adaptive());
    }

    final query = _searchController.text.trim();
    if (query.isEmpty) {
      return Center(
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: <Widget>[
            Icon(
              Icons.manage_search_outlined,
              size: LayoutConstants.iconSizeXLarge,
              color: theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.4),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Text(
              StringConstants.searchEmptyPrompt,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ],
        ),
      );
    }

    final list = _filteredResults;
    if (list.isEmpty) {
      return Center(
        child: Text(
          StringConstants.searchNoResults,
          style: theme.textTheme.bodyMedium?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      );
    }

    return ListView.separated(
      itemCount: list.length,
      separatorBuilder: (_, __) => const Divider(height: 1),
      itemBuilder: (ctx, index) {
        final result = list[index];
        final convId = result.conversationId.field0;
        final IconData leadingIcon = convId.startsWith('workspace:')
            ? Icons.description_outlined
            : convId.startsWith('studio:')
                ? Icons.auto_awesome_mosaic_outlined
                : Icons.chat_bubble_outline;
        return ListTile(
          contentPadding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall,
            vertical: LayoutConstants.spacingTiny,
          ),
          leading: CircleAvatar(
            radius: LayoutConstants.spacingMedium,
            backgroundColor: theme.colorScheme.primaryContainer,
            child: Icon(
              leadingIcon,
              size: LayoutConstants.iconSizeSmall,
              color: theme.colorScheme.onPrimaryContainer,
            ),
          ),
          title: Text(
            result.conversationTitle,
            style: theme.textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.bold,
            ),
          ),
          subtitle: _buildHighlightedSnippet(theme, result),
          trailing: result.role != null
              ? Text(
                  result.role!.name,
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                )
              : null,
          onTap: () => _selectResult(result),
        );
      },
    );
  }

  Widget _buildHighlightedSnippet(
    ThemeData theme,
    ConversationSearchResult result,
  ) {
    final snippet = result.snippet;
    final offsets = result.highlightOffsets;

    if (offsets.isEmpty) {
      return Text(
        snippet,
        maxLines: 2,
        overflow: TextOverflow.ellipsis,
        style: theme.textTheme.bodySmall,
      );
    }

    final spans = <TextSpan>[];
    var currentIdx = 0;

    for (final offset in offsets) {
      final start = offset.start.toInt().clamp(0, snippet.length);
      final end = offset.end.toInt().clamp(start, snippet.length);

      if (start > currentIdx) {
        spans.add(TextSpan(text: snippet.substring(currentIdx, start)));
      }
      if (end > start) {
        spans.add(
          TextSpan(
            text: snippet.substring(start, end),
            style: TextStyle(
              backgroundColor:
                  ThemeConstants.rustAccentGlow.withValues(alpha: 0.3),
              fontWeight: FontWeight.bold,
              color: theme.colorScheme.onSurface,
            ),
          ),
        );
      }
      currentIdx = end;
    }

    if (currentIdx < snippet.length) {
      spans.add(TextSpan(text: snippet.substring(currentIdx)));
    }

    return Text.rich(
      TextSpan(
        style: theme.textTheme.bodySmall?.copyWith(
          color: theme.colorScheme.onSurfaceVariant,
        ),
        children: spans,
      ),
      maxLines: 2,
      overflow: TextOverflow.ellipsis,
    );
  }
}
