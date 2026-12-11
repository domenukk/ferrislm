import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';

/// Instant search filter input for narrowing down the conversation history list.
class ConversationSearchBar extends StatefulWidget {
  final String searchQuery;
  final ValueChanged<String> onChanged;
  final VoidCallback onClear;

  const ConversationSearchBar({
    super.key,
    String? searchQuery,
    String? query,
    required this.onChanged,
    required this.onClear,
  }) : searchQuery = searchQuery ?? query ?? '';

  /// Alias for [searchQuery].
  String get query => searchQuery;

  @override
  State<ConversationSearchBar> createState() => _ConversationSearchBarState();
}

class _ConversationSearchBarState extends State<ConversationSearchBar> {
  late final TextEditingController _controller;

  @override
  void initState() {
    super.initState();
    _controller = TextEditingController(text: widget.query)
      ..addListener(_handleControllerChanged);
  }

  void _handleControllerChanged() {
    if (mounted) {
      setState(() {});
    }
  }

  @override
  void didUpdateWidget(covariant ConversationSearchBar oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.query != oldWidget.query && widget.query != _controller.text) {
      _controller.value = TextEditingValue(
        text: widget.query,
        selection: TextSelection.collapsed(offset: widget.query.length),
      );
    }
  }

  @override
  void dispose() {
    _controller
      ..removeListener(_handleControllerChanged)
      ..dispose();
    super.dispose();
  }

  void _handleClear() {
    _controller.clear();
    widget.onClear();
  }

  @override
  Widget build(BuildContext context) {
    final bool hasText = widget.query.isNotEmpty || _controller.text.isNotEmpty;
    return Padding(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingTiny,
      ),
      child: TextField(
        controller: _controller,
        decoration: InputDecoration(
          hintText: StringConstants.searchConversationsHint,
          prefixIcon: const Icon(
            Icons.search,
            size: LayoutConstants.iconSizeSmall,
          ),
          suffixIcon: hasText
              ? IconButton(
                  icon: const Icon(
                    Icons.clear,
                    size: LayoutConstants.iconSizeSmall,
                  ),
                  onPressed: _handleClear,
                )
              : null,
          isDense: true,
          contentPadding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingSmall,
          ),
        ),
        onChanged: widget.onChanged,
      ),
    );
  }
}
