import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import 'settings_card_header.dart';

/// Shared borderless settings card that supports optional progressive disclosure.
///
/// When [collapsible] is `true` and [initiallyExpanded] is `false`, renders a
/// single compact header row with a live tabular [summary] that expands smoothly
/// on tap. Defaults to expanded for standalone usage and direct widget tests.
class CollapsibleSettingsCard extends StatefulWidget {
  const CollapsibleSettingsCard({
    super.key,
    this.cardKey,
    required this.icon,
    required this.title,
    required this.summary,
    required this.child,
    this.collapsible = false,
    this.initiallyExpanded = true,
    this.headerTrailing,
    this.margin,
    this.toggleKey,
  });

  final Key? cardKey;
  final IconData icon;
  final String title;
  final String summary;
  final Widget child;
  final bool collapsible;
  final bool initiallyExpanded;
  final Widget? headerTrailing;
  final EdgeInsetsGeometry? margin;
  final Key? toggleKey;

  @override
  State<CollapsibleSettingsCard> createState() =>
      _CollapsibleSettingsCardState();
}

class _CollapsibleSettingsCardState extends State<CollapsibleSettingsCard> {
  late bool _expanded;

  @override
  void initState() {
    super.initState();
    _expanded = !widget.collapsible || widget.initiallyExpanded;
  }

  @override
  void didUpdateWidget(covariant CollapsibleSettingsCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!widget.collapsible && !_expanded) {
      _expanded = true;
    } else if (widget.initiallyExpanded != oldWidget.initiallyExpanded) {
      _expanded = !widget.collapsible || widget.initiallyExpanded;
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    if (!widget.collapsible) {
      return Card(
        key: widget.cardKey,
        margin: widget.margin,
        child: Padding(
          padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Row(
                children: <Widget>[
                  Expanded(
                    child: SettingsCardHeader(
                      icon: widget.icon,
                      title: widget.title,
                    ),
                  ),
                  if (widget.headerTrailing != null) widget.headerTrailing!,
                ],
              ),
              widget.child,
            ],
          ),
        ),
      );
    }

    return Card(
      key: widget.cardKey,
      margin: widget.margin,
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          InkWell(
            key: widget.toggleKey,
            onTap: () => setState(() => _expanded = !_expanded),
            child: Padding(
              padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
              child: Row(
                children: <Widget>[
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: <Widget>[
                        SettingsCardHeader(
                          icon: widget.icon,
                          title: widget.title,
                        ),
                        if (!_expanded &&
                            widget.summary.isNotEmpty) ...<Widget>[
                          const SizedBox(height: LayoutConstants.spacingMicro),
                          Padding(
                            padding: const EdgeInsets.only(
                              left: LayoutConstants.iconSizeMedium +
                                  LayoutConstants.spacingSmall,
                            ),
                            child: Text(
                              widget.summary,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: theme.textTheme.bodySmall?.copyWith(
                                color: theme.colorScheme.onSurfaceVariant,
                                fontFeatures: const <FontFeature>[
                                  FontFeature.tabularFigures(),
                                ],
                              ),
                            ),
                          ),
                        ],
                      ],
                    ),
                  ),
                  if (_expanded && widget.headerTrailing != null) ...<Widget>[
                    widget.headerTrailing!,
                    const SizedBox(width: LayoutConstants.spacingTiny),
                  ],
                  Icon(
                    _expanded
                        ? Icons.expand_less_rounded
                        : Icons.expand_more_rounded,
                    size: LayoutConstants.iconSizeMedium,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ],
              ),
            ),
          ),
          if (_expanded)
            Padding(
              padding: const EdgeInsets.fromLTRB(
                LayoutConstants.spacingMedium,
                0,
                LayoutConstants.spacingMedium,
                LayoutConstants.spacingMedium,
              ),
              child: widget.child,
            ),
        ],
      ),
    );
  }
}
