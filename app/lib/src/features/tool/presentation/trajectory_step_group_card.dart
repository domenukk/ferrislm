import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../project/presentation/workspace_browser.dart';
import '../models/tool_execution.dart';
import '../models/tool_lifecycle.dart';
import 'all_run_artifacts_sheet.dart';
import 'parsed_tool_activity.dart';
import 'tool_card.dart';

part 'trajectory_step_group_artifacts.dart';
part 'trajectory_step_group_header.dart';

/// Threshold above which consecutive tool executions collapse into a [TrajectoryStepGroupCard].
const int kCollapseToolStepsThreshold =
    LayoutConstants.collapseToolStepsThreshold;

/// Summary card for sequences of tool executions.
///
/// Summarizes agentic activity (`Explored X files · Edited Y files · Ran Z scripts`) above
/// the manifest of executed scripts, read files, and edited files and the individual
/// [ToolCard]s. Steps stay expanded by default, also after the turn completes, so the user
/// keeps full insight into what ran; the user can still fold the group or hide the noise.
class TrajectoryStepGroupCard extends StatefulWidget {
  final List<ToolExecution> tools;
  final ValueChanged<ToolExecution>? onReferenceTool;
  final ValueChanged<String>? onStopToolCall;
  final ValueChanged<String>? onRevertFile;
  final bool? initiallyExpanded;
  final bool alwaysShowHeader;
  final bool isTurnActiveToolsPhase;
  final VoidCallback? onExpanded;

  const TrajectoryStepGroupCard({
    super.key,
    required this.tools,
    this.onReferenceTool,
    this.onStopToolCall,
    this.onRevertFile,
    this.initiallyExpanded,
    this.alwaysShowHeader = false,
    this.isTurnActiveToolsPhase = false,
    this.onExpanded,
  });

  @override
  State<TrajectoryStepGroupCard> createState() =>
      _TrajectoryStepGroupCardState();
}

class _TrajectoryStepGroupCardState extends State<TrajectoryStepGroupCard> {
  bool _isExpanded = false;
  bool _hideAllSurfacedNoise = false;
  bool _hideOngoingNoise = false;
  bool _isMinimizedToSingleLine = false;
  ToolStepCategory _selectedCategory = ToolStepCategory.all;
  final Map<String, bool> _manualToolCollapseOverrides = <String, bool>{};

  static const int _maxInitialExpandedSteps = 24;
  static const double _filterBarVerticalPad = 4.0;
  static const double _filterChipGap = 6.0;
  static const double _expandMoreIconSize = 15.0;
  static const String _showAllPrefix = 'Show all ';
  static const String _toolStepsMid = ' tool steps (';
  static const String _moreSuffix = ' more)';

  @override
  void initState() {
    _isExpanded =
        widget.isTurnActiveToolsPhase || (widget.initiallyExpanded ?? true);
    super.initState();
  }

  @override
  void didUpdateWidget(covariant TrajectoryStepGroupCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    final bool activityStarted =
        !oldWidget.isTurnActiveToolsPhase && widget.isTurnActiveToolsPhase;
    final bool stepAdded = widget.isTurnActiveToolsPhase &&
        oldWidget.tools.length != widget.tools.length;
    if ((activityStarted || stepAdded) && !_hideOngoingNoise) {
      _isExpanded = true;
    }
    if (_selectedCategory != ToolStepCategory.all) {
      final List<ParsedToolActivity> activities = _getParsedActivities();
      if (!activities.any(
        (ParsedToolActivity a) => a.category == _selectedCategory,
      )) {
        _selectedCategory = ToolStepCategory.all;
      }
    }
  }

  void _toggleExpanded() {
    final bool nextExpanded = !_isExpanded;
    setState(() {
      _isExpanded = nextExpanded;
      if (_isExpanded) {
        _isMinimizedToSingleLine = false;
      }
      if (widget.isTurnActiveToolsPhase) {
        _hideOngoingNoise = !_isExpanded;
      }
    });
    if (nextExpanded) {
      widget.onExpanded?.call();
    }
  }

  void _toggleOngoingNoise() {
    setState(() {
      _hideOngoingNoise = !_hideOngoingNoise;
      if (_hideOngoingNoise) {
        _isExpanded = false;
        _hideAllSurfacedNoise = true;
      } else {
        _isExpanded = true;
        _hideAllSurfacedNoise = false;
      }
    });
    if (_isExpanded) {
      widget.onExpanded?.call();
    }
  }

  void _selectCategory(ToolStepCategory category) {
    setState(() {
      _selectedCategory = category;
    });
  }

  void _expandToCategory(ToolStepCategory category) {
    setState(() {
      _isExpanded = true;
      _isMinimizedToSingleLine = false;
      _selectedCategory = category;
    });
    widget.onExpanded?.call();
  }

  void _toggleSurfacedNoise() {
    setState(() {
      _hideAllSurfacedNoise = !_hideAllSurfacedNoise;
    });
  }

  void _toggleSingleLineMinimization() {
    setState(() {
      if (_isExpanded) {
        _isExpanded = false;
        _isMinimizedToSingleLine = true;
      } else {
        _isMinimizedToSingleLine = !_isMinimizedToSingleLine;
      }
    });
  }

  String? _formatTotalDuration() {
    final int totalMs = widget.tools.fold<int>(
      0,
      (int sum, ToolExecution item) =>
          sum + (item.duration?.inMilliseconds ?? 0),
    );
    if (totalMs <= 0) {
      return null;
    }
    if (totalMs < 100) {
      return '${totalMs}ms';
    }
    final double seconds = totalMs / 1000.0;
    return '${seconds.toStringAsFixed(1)}s';
  }

  int _cachedToolsSignature = 0;
  bool _hasCachedActivities = false;
  List<ParsedToolActivity> _cachedParsedActivities =
      const <ParsedToolActivity>[];
  List<ParsedToolActivity> _cachedExploredActivities =
      const <ParsedToolActivity>[];
  List<ParsedToolActivity> _cachedEditedActivities =
      const <ParsedToolActivity>[];
  List<ParsedToolActivity> _cachedScriptActivities =
      const <ParsedToolActivity>[];
  bool _showAllExpandedSteps = false;

  int _computeToolsSignature() {
    return Object.hashAll(
      widget.tools.map(
        (ToolExecution t) => Object.hash(
          t.id,
          t.lifecycle,
          t.rawArgs.length,
          t.resultPreview?.length ?? -1,
          t.streamLines.length,
          t.isError,
          t.isBookmarked,
        ),
      ),
    );
  }

  List<ParsedToolActivity> _getParsedActivities() {
    final int sig = _computeToolsSignature();
    if (_hasCachedActivities && _cachedToolsSignature == sig) {
      return _cachedParsedActivities;
    }
    final List<ParsedToolActivity> all = <ParsedToolActivity>[];
    final List<ParsedToolActivity> explored = <ParsedToolActivity>[];
    final List<ParsedToolActivity> edited = <ParsedToolActivity>[];
    final List<ParsedToolActivity> scripts = <ParsedToolActivity>[];
    for (final ToolExecution tool in widget.tools) {
      final ParsedToolActivity activity = ParsedToolActivity.classifyTool(tool);
      all.add(activity);
      switch (activity.category) {
        case ToolStepCategory.explored:
          explored.add(activity);
        case ToolStepCategory.edited:
          edited.add(activity);
        case ToolStepCategory.scripts:
          scripts.add(activity);
        case ToolStepCategory.all:
        case ToolStepCategory.other:
          break;
      }
    }
    _hasCachedActivities = true;
    _cachedToolsSignature = sig;
    _cachedParsedActivities = all;
    _cachedExploredActivities = explored;
    _cachedEditedActivities = edited;
    _cachedScriptActivities = scripts;
    return _cachedParsedActivities;
  }

  @override
  Widget build(BuildContext context) {
    if (widget.tools.length <= kCollapseToolStepsThreshold &&
        !widget.alwaysShowHeader) {
      return _buildFlatToolList();
    }

    final ThemeData theme = Theme.of(context);
    final List<ParsedToolActivity> parsedActivities = _getParsedActivities();
    final List<ParsedToolActivity> exploredList = _cachedExploredActivities;
    final List<ParsedToolActivity> editedList = _cachedEditedActivities;
    final List<ParsedToolActivity> scriptsList = _cachedScriptActivities;

    final List<ToolExecution> surfacedTools = _hideAllSurfacedNoise
        ? const <ToolExecution>[]
        : widget.tools
            .where((ToolExecution tool) => tool.isError || tool.isBookmarked)
            .toList(growable: false);

    final List<ParsedToolActivity> filteredActivities =
        _selectedCategory == ToolStepCategory.all
            ? parsedActivities
            : parsedActivities
                .where(
                  (ParsedToolActivity a) => a.category == _selectedCategory,
                )
                .toList(growable: false);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        _buildSummaryHeaderCard(
          theme,
          parsedActivities: parsedActivities,
          exploredList: exploredList,
          editedList: editedList,
          scriptsList: scriptsList,
        ),
        if (!_isExpanded &&
            !_isMinimizedToSingleLine &&
            surfacedTools.isNotEmpty)
          _buildSurfacedToolsList(surfacedTools),
        if (_isExpanded)
          _buildExpandedActivityList(
            theme,
            parsedActivities: parsedActivities,
            exploredList: exploredList,
            editedList: editedList,
            scriptsList: scriptsList,
            filteredActivities: filteredActivities,
          ),
      ],
    );
  }

  Widget _buildFlatToolList() {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: widget.tools.map((ToolExecution tool) {
        final bool effectiveCollapsed =
            _manualToolCollapseOverrides[tool.id] ?? tool.isCollapsed;
        return ToolCard(
          key: ValueKey<String>(tool.id),
          tool: tool.copyWith(isCollapsed: effectiveCollapsed),
          onToggleCollapse: () {
            setState(() {
              _manualToolCollapseOverrides[tool.id] = !effectiveCollapsed;
            });
          },
          onStopToolCall: widget.onStopToolCall,
          onRevertFile: widget.onRevertFile,
          onReference: widget.onReferenceTool != null
              ? () => widget.onReferenceTool!(tool)
              : null,
        );
      }).toList(),
    );
  }

  Widget _buildSurfacedToolsList(List<ToolExecution> surfacedTools) {
    return Padding(
      padding: const EdgeInsets.only(left: LayoutConstants.spacingMedium),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: surfacedTools.map((ToolExecution tool) {
          final bool effectiveCollapsed =
              _manualToolCollapseOverrides[tool.id] ?? false;
          return ToolCard(
            key: ValueKey<String>('surfaced_${tool.id}'),
            tool: tool.copyWith(isCollapsed: effectiveCollapsed),
            onToggleCollapse: () {
              setState(() {
                _manualToolCollapseOverrides[tool.id] = !effectiveCollapsed;
              });
            },
            onStopToolCall: widget.onStopToolCall,
            onRevertFile: widget.onRevertFile,
            onReference: widget.onReferenceTool != null
                ? () => widget.onReferenceTool!(tool)
                : null,
          );
        }).toList(),
      ),
    );
  }

  Widget _buildExpandedActivityList(
    ThemeData theme, {
    required List<ParsedToolActivity> parsedActivities,
    required List<ParsedToolActivity> exploredList,
    required List<ParsedToolActivity> editedList,
    required List<ParsedToolActivity> scriptsList,
    required List<ParsedToolActivity> filteredActivities,
  }) {
    final Iterable<ParsedToolActivity> visibleActivities =
        _showAllExpandedSteps ||
                filteredActivities.length <= _maxInitialExpandedSteps
            ? filteredActivities
            : filteredActivities.take(_maxInitialExpandedSteps);
    final bool showFilterBar = parsedActivities.length >=
        _TrajectoryStepGroupArtifactsExt._minStepsForFilterAndArtifacts;

    return Padding(
      padding: const EdgeInsets.only(left: LayoutConstants.spacingSmall),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          if (showFilterBar)
            Padding(
              padding: const EdgeInsets.symmetric(
                vertical: _filterBarVerticalPad,
              ),
              child: LayoutBuilder(
                builder: (BuildContext context, BoxConstraints constraints) {
                  final List<Widget> chips = <Widget>[
                    _buildFilterChip(
                      theme,
                      ToolStepCategory.all,
                      parsedActivities.length,
                    ),
                    if (exploredList.isNotEmpty)
                      _buildFilterChip(
                        theme,
                        ToolStepCategory.explored,
                        exploredList.length,
                      ),
                    if (editedList.isNotEmpty)
                      _buildFilterChip(
                        theme,
                        ToolStepCategory.edited,
                        editedList.length,
                      ),
                    if (scriptsList.isNotEmpty)
                      _buildFilterChip(
                        theme,
                        ToolStepCategory.scripts,
                        scriptsList.length,
                      ),
                  ];
                  if (constraints.maxWidth < LayoutConstants.phoneBreakpoint) {
                    return Wrap(
                      spacing: _filterChipGap,
                      runSpacing: _filterChipGap,
                      children: chips,
                    );
                  }
                  return SingleChildScrollView(
                    scrollDirection: Axis.horizontal,
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: <Widget>[
                        for (int i = 0; i < chips.length; i++) ...<Widget>[
                          if (i > 0) const SizedBox(width: _filterChipGap),
                          chips[i],
                        ],
                      ],
                    ),
                  );
                },
              ),
            ),
          for (final ParsedToolActivity activity in visibleActivities)
            _buildExpandedToolCard(activity.tool),
          if (filteredActivities.length > _maxInitialExpandedSteps)
            Padding(
              padding: const EdgeInsets.symmetric(
                vertical: _filterBarVerticalPad,
              ),
              child: TextButton.icon(
                onPressed: () => setState(
                  () => _showAllExpandedSteps = !_showAllExpandedSteps,
                ),
                icon: OnboardingSvgIcon(
                  glyph: _showAllExpandedSteps
                      ? OnboardingSvgGlyph.chevronUp
                      : OnboardingSvgGlyph.chevronDown,
                  fallbackIcon: _showAllExpandedSteps
                      ? Icons.unfold_less_rounded
                      : Icons.unfold_more_rounded,
                  size: _expandMoreIconSize,
                  color: ThemeConstants.primarySeedColor,
                ),
                label: Text(
                  _showAllExpandedSteps
                      ? ToolActionConstants.showFewerToolSteps
                      : '$_showAllPrefix${filteredActivities.length}$_toolStepsMid${filteredActivities.length - _maxInitialExpandedSteps}$_moreSuffix',
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontWeight: FontWeight.w600,
                    color: ThemeConstants.primarySeedColor,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                ),
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildExpandedToolCard(ToolExecution tool) {
    final bool effectiveCollapsed =
        _manualToolCollapseOverrides[tool.id] ?? tool.isCollapsed;
    return ToolCard(
      key: ValueKey<String>('expanded_${tool.id}'),
      tool: tool.copyWith(isCollapsed: effectiveCollapsed),
      onToggleCollapse: () {
        setState(() {
          _manualToolCollapseOverrides[tool.id] = !effectiveCollapsed;
        });
      },
      onStopToolCall: widget.onStopToolCall,
      onRevertFile: widget.onRevertFile,
      onReference: widget.onReferenceTool != null
          ? () => widget.onReferenceTool!(tool)
          : null,
    );
  }
}
