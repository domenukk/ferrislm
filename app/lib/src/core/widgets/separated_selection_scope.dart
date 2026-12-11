import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/scheduler.dart';

/// Groups child [Selectable]s under a [SelectionContainer] whose copied plain
/// text joins distinct selected children with [separator] instead of Flutter's
/// default empty string (`""`).
///
/// Set [isScrollableListRoot] to `true` when wrapping a [ListView] / [Scrollable]
/// whose items each wrap themselves in a [SeparatedSelectionScope], so selections
/// spanning multiple list items join with [separator] despite [Scrollable]'s
/// internal viewport selection container.
class SeparatedSelectionScope extends StatefulWidget {
  final String separator;
  final bool skipEmpty;
  final bool isScrollableListRoot;
  final bool isTabularGrid;
  final Widget child;

  const SeparatedSelectionScope({
    super.key,
    this.separator = '\n',
    this.skipEmpty = true,
    this.isScrollableListRoot = false,
    this.isTabularGrid = false,
    required this.child,
  });

  @override
  State<SeparatedSelectionScope> createState() =>
      _SeparatedSelectionScopeState();
}

class _InheritedScrollableSelectionGroup extends InheritedWidget {
  final Set<SeparatedSelectionContainerDelegate>? items;

  const _InheritedScrollableSelectionGroup({
    required this.items,
    required super.child,
  });

  static Set<SeparatedSelectionContainerDelegate>? maybeOf(
    BuildContext context,
  ) {
    return context
        .dependOnInheritedWidgetOfExactType<
            _InheritedScrollableSelectionGroup>()
        ?.items;
  }

  @override
  bool updateShouldNotify(_InheritedScrollableSelectionGroup oldWidget) =>
      oldWidget.items != items;
}

class _SeparatedSelectionScopeState extends State<SeparatedSelectionScope> {
  final Set<SeparatedSelectionContainerDelegate> _scrollableItems =
      <SeparatedSelectionContainerDelegate>{};
  Set<SeparatedSelectionContainerDelegate>? _registeredParentSet;

  late final SeparatedSelectionContainerDelegate _delegate =
      SeparatedSelectionContainerDelegate(
    separator: widget.separator,
    skipEmpty: widget.skipEmpty,
    isTabularGrid: widget.isTabularGrid,
    scrollableItems: widget.isScrollableListRoot ? _scrollableItems : null,
  );

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    final Set<SeparatedSelectionContainerDelegate>? nextParent =
        widget.isScrollableListRoot
            ? null
            : _InheritedScrollableSelectionGroup.maybeOf(context);
    if (_registeredParentSet != nextParent) {
      _registeredParentSet?.remove(_delegate);
      _registeredParentSet = nextParent;
      _registeredParentSet?.add(_delegate);
    }
  }

  @override
  void didUpdateWidget(covariant SeparatedSelectionScope oldWidget) {
    super.didUpdateWidget(oldWidget);
    _delegate.separator = widget.separator;
    _delegate.skipEmpty = widget.skipEmpty;
    _delegate.isTabularGrid = widget.isTabularGrid;
    _delegate.scrollableItems =
        widget.isScrollableListRoot ? _scrollableItems : null;
  }

  @override
  void deactivate() {
    _registeredParentSet?.remove(_delegate);
    _registeredParentSet = null;
    super.deactivate();
  }

  @override
  void dispose() {
    _registeredParentSet?.remove(_delegate);
    _registeredParentSet = null;
    _delegate.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (SelectionContainer.maybeOf(context) == null) {
      return widget.child;
    }
    final Widget scopedChild = _InheritedScrollableSelectionGroup(
      items: widget.isScrollableListRoot ? _scrollableItems : null,
      child: widget.child,
    );
    return SelectionContainer(
      delegate: _delegate,
      child: scopedChild,
    );
  }
}

/// [StaticSelectionContainerDelegate] that joins selected child texts with [separator].
class SeparatedSelectionContainerDelegate
    extends StaticSelectionContainerDelegate {
  String separator;
  bool skipEmpty;
  bool isTabularGrid;
  Set<SeparatedSelectionContainerDelegate>? scrollableItems;

  SeparatedSelectionContainerDelegate({
    required this.separator,
    this.skipEmpty = true,
    this.isTabularGrid = false,
    this.scrollableItems,
  });

  @override
  void add(Selectable selectable) {
    super.add(selectable);
    if (SchedulerBinding.instance.schedulerPhase == SchedulerPhase.idle) {
      SchedulerBinding.instance.ensureVisualUpdate();
    }
  }

  @override
  void remove(Selectable selectable) {
    super.remove(selectable);
    if (SchedulerBinding.instance.schedulerPhase == SchedulerPhase.idle) {
      SchedulerBinding.instance.ensureVisualUpdate();
    }
  }

  @override
  void didChangeSelectables() {
    final bool prevHasContent = value.hasContent;
    super.didChangeSelectables();
    if (value.hasContent != prevHasContent &&
        SchedulerBinding.instance.schedulerPhase == SchedulerPhase.idle) {
      SchedulerBinding.instance.ensureVisualUpdate();
    }
  }

  @override
  SelectedContent? getSelectedContent() {
    final Set<SeparatedSelectionContainerDelegate>? listItems = scrollableItems;
    if (listItems != null && listItems.isNotEmpty) {
      final List<(double, double, String)> ordered =
          <(double, double, String)>[];
      for (final SeparatedSelectionContainerDelegate item in listItems) {
        if (!item.hasSize) continue;
        final SelectedContent? data = item.getSelectedContent();
        if (data == null || (skipEmpty && data.plainText.isEmpty)) continue;
        final Matrix4 transform = item.getTransformTo(null);
        final Offset origin =
            MatrixUtils.transformPoint(transform, Offset.zero);
        ordered.add((origin.dy, origin.dx, data.plainText));
      }
      if (ordered.isNotEmpty) {
        ordered.sort((a, b) {
          final int dyCmp = a.$1.compareTo(b.$1);
          return dyCmp != 0 ? dyCmp : a.$2.compareTo(b.$2);
        });
        return SelectedContent(
          plainText: ordered.map((e) => e.$3).join(separator),
        );
      }
    }

    if (isTabularGrid && selectables.isNotEmpty) {
      final List<(double, double, String)> cells = <(double, double, String)>[];
      for (final Selectable child in selectables) {
        final SelectedContent? data = child.getSelectedContent();
        if (data == null || (skipEmpty && data.plainText.isEmpty)) continue;
        final Offset origin =
            MatrixUtils.transformPoint(child.getTransformTo(null), Offset.zero);
        cells.add((origin.dy, origin.dx, data.plainText));
      }
      if (cells.isEmpty) return null;
      cells.sort((a, b) => a.$1.compareTo(b.$1));
      final List<List<(double, double, String)>> groupedRows =
          <List<(double, double, String)>>[];
      for (final cell in cells) {
        if (groupedRows.isEmpty ||
            (cell.$1 - groupedRows.last.first.$1).abs() > 10.0) {
          groupedRows.add(<(double, double, String)>[cell]);
        } else {
          groupedRows.last.add(cell);
        }
      }
      final List<String> formattedRows = <String>[];
      for (final row in groupedRows) {
        row.sort((a, b) => a.$2.compareTo(b.$2));
        formattedRows.add(row.map((c) => c.$3).join('\t'));
      }
      return SelectedContent(plainText: formattedRows.join('\n'));
    }

    final List<String> parts = <String>[];
    final int rawStart = currentSelectionStartIndex;
    final int rawEnd = currentSelectionEndIndex;
    final int minIdx = rawStart < rawEnd ? rawStart : rawEnd;
    final int maxIdx = rawStart > rawEnd ? rawStart : rawEnd;

    for (int i = 0; i < selectables.length; i++) {
      final Selectable child = selectables[i];
      final SelectedContent? data = child.getSelectedContent();
      if (data != null) {
        if (!skipEmpty || data.plainText.isNotEmpty) {
          parts.add(data.plainText);
        }
      } else if (!skipEmpty &&
          rawStart != -1 &&
          rawEnd != -1 &&
          i >= minIdx &&
          i <= maxIdx &&
          child.contentLength == 0) {
        parts.add('');
      }
    }

    if (parts.isEmpty) {
      return null;
    }
    return SelectedContent(plainText: parts.join(separator));
  }
}
