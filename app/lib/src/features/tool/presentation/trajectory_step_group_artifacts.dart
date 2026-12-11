part of 'trajectory_step_group_card.dart';

/// Extension on [_TrajectoryStepGroupCardState] providing filter chips
/// and run artifacts summary strip rendering (`L42.13`, `L158.B.2`, `L173.B.2`).
extension _TrajectoryStepGroupArtifactsExt on _TrajectoryStepGroupCardState {
  static const int _maxInlineEditedChips = 6;
  static const int _maxInlineScriptChips = 4;
  static const int _maxInlineExploredChips = 4;
  static const int _minStepsForFilterAndArtifacts = 3;
  static const int _minArtifactsForInspectAllButton = 4;
  static const double _filterIconSize = 14.0;
  static const double _stripWrapSpacing = 6.0;
  static const double _stripWrapRunSpacing = 4.0;
  static const double _chipRadius = 4.0;
  static const double _chipHorizontalPad = 6.0;
  static const double _chipVerticalPad = 2.0;
  static const double _chipBgAlpha = 0.45;
  static const double _chipIconSize = 11.0;
  static const double _chipIconGap = 4.0;
  static const double _chipMaxWidth = 260.0;
  static const double _chipFontSize = 10.5;
  static const String _editedPrefix = 'Edited: ';
  static const String _ranPrefix = 'Ran: ';
  static const String _inspectAllPrefix = 'Inspect all (';
  static const String _inspectAllSuffix = ')';

  Widget _buildFilterChip(
    ThemeData theme,
    ToolStepCategory category,
    int count,
  ) {
    final bool isSelected = _selectedCategory == category;
    return ChoiceChip(
      visualDensity: VisualDensity.compact,
      materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
      avatar: Icon(
        category.icon,
        size: _filterIconSize,
        color: isSelected
            ? theme.colorScheme.onPrimaryContainer
            : theme.colorScheme.onSurfaceVariant,
      ),
      label: Text(
        '${category.label} ($count)',
        style: theme.textTheme.labelSmall?.copyWith(
          fontWeight: isSelected ? FontWeight.bold : FontWeight.w500,
          fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
        ),
      ),
      selected: isSelected,
      onSelected: (_) {
        _selectCategory(category);
      },
    );
  }

  Widget _buildRunArtifactsSummaryStrip(
    ThemeData theme, {
    required List<ParsedToolActivity> editedList,
    required List<ParsedToolActivity> scriptsList,
    required List<ParsedToolActivity> exploredList,
  }) {
    final List<String> uniqueEdited = editedList
        .map((ParsedToolActivity e) => e.targetSummary)
        .toSet()
        .toList();
    final List<String> uniqueScripts = scriptsList
        .map((ParsedToolActivity s) => s.targetSummary)
        .toSet()
        .toList();
    final List<String> uniqueExplored = exploredList
        .map((ParsedToolActivity e) => e.targetSummary)
        .where((String f) => !uniqueEdited.contains(f))
        .toSet()
        .toList();
    final int totalArtifacts =
        uniqueEdited.length + uniqueScripts.length + uniqueExplored.length;

    final List<String> visibleEdited =
        uniqueEdited.take(_maxInlineEditedChips).toList();
    final List<String> visibleScripts =
        uniqueScripts.take(_maxInlineScriptChips).toList();
    final List<String> visibleExplored =
        uniqueExplored.take(_maxInlineExploredChips).toList();
    final bool hasOverflowArtifacts =
        uniqueEdited.length > visibleEdited.length ||
            uniqueScripts.length > visibleScripts.length ||
            uniqueExplored.length > visibleExplored.length;
    final bool showInspectAll =
        totalArtifacts >= _minArtifactsForInspectAllButton ||
            hasOverflowArtifacts;

    return Padding(
      key: const Key('run_artifacts_summary_strip'),
      padding: const EdgeInsets.only(top: LayoutConstants.spacingMicro),
      child: Wrap(
        spacing: _stripWrapSpacing,
        runSpacing: _stripWrapRunSpacing,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: <Widget>[
          Text(
            ToolActionConstants.runArtifactsPrefix,
            style: theme.textTheme.labelSmall?.copyWith(
              fontWeight: FontWeight.w600,
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          for (final String file in visibleEdited)
            _buildEditedArtifactChip(
              theme,
              file,
              alsoInScripts: uniqueScripts.contains(file),
            ),
          for (final String cmd in visibleScripts)
            _buildScriptArtifactChip(
              theme,
              cmd,
              alsoInEdited: uniqueEdited.contains(cmd),
            ),
          for (final String file in visibleExplored)
            _buildExploredArtifactChip(theme, file),
          if (showInspectAll)
            _buildInspectAllArtifactsButton(
              theme,
              totalArtifacts,
              editedList: editedList,
              scriptsList: scriptsList,
              exploredList: exploredList,
            ),
        ],
      ),
    );
  }

  Widget _buildEditedArtifactChip(
    ThemeData theme,
    String file, {
    required bool alsoInScripts,
  }) {
    return InkWell(
      key: Key('run_artifact_edit_$file'),
      borderRadius: BorderRadius.circular(_chipRadius),
      onTap: () => openWorkspaceFileInWorkbench(context, file),
      child: Container(
        padding: const EdgeInsets.symmetric(
          horizontal: _chipHorizontalPad,
          vertical: _chipVerticalPad,
        ),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerHighest.withValues(
            alpha: _chipBgAlpha,
          ),
          borderRadius: BorderRadius.circular(_chipRadius),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              Icons.edit_outlined,
              size: _chipIconSize,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(width: _chipIconGap),
            Flexible(
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: _chipMaxWidth),
                child: Text(
                  alsoInScripts ? '$_editedPrefix$file' : file,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: _chipFontSize,
                    fontWeight: FontWeight.w600,
                    color: theme.colorScheme.onSurface,
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildScriptArtifactChip(
    ThemeData theme,
    String cmd, {
    required bool alsoInEdited,
  }) {
    return InkWell(
      key: Key('run_artifact_script_$cmd'),
      borderRadius: BorderRadius.circular(_chipRadius),
      onTap: () {
        if (!_isExpanded) {
          _expandToCategory(ToolStepCategory.scripts);
        } else {
          _selectCategory(ToolStepCategory.scripts);
        }
      },
      child: Container(
        padding: const EdgeInsets.symmetric(
          horizontal: _chipHorizontalPad,
          vertical: _chipVerticalPad,
        ),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerHighest.withValues(
            alpha: _chipBgAlpha,
          ),
          borderRadius: BorderRadius.circular(_chipRadius),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              Icons.terminal_rounded,
              size: _chipIconSize,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(width: _chipIconGap),
            Flexible(
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: _chipMaxWidth),
                child: Text(
                  alsoInEdited ? '$_ranPrefix$cmd' : cmd,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: _chipFontSize,
                    fontWeight: FontWeight.w600,
                    color: theme.colorScheme.onSurface,
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildExploredArtifactChip(ThemeData theme, String file) {
    return InkWell(
      key: Key('run_artifact_read_$file'),
      borderRadius: BorderRadius.circular(_chipRadius),
      onTap: () => openWorkspaceFileInWorkbench(context, file),
      child: Container(
        padding: const EdgeInsets.symmetric(
          horizontal: _chipHorizontalPad,
          vertical: _chipVerticalPad,
        ),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerHighest.withValues(
            alpha: _chipBgAlpha,
          ),
          borderRadius: BorderRadius.circular(_chipRadius),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              Icons.description_outlined,
              size: _chipIconSize,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(width: _chipIconGap),
            Flexible(
              child: ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: _chipMaxWidth),
                child: Text(
                  file,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: _chipFontSize,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildInspectAllArtifactsButton(
    ThemeData theme,
    int totalArtifacts, {
    required List<ParsedToolActivity> editedList,
    required List<ParsedToolActivity> scriptsList,
    required List<ParsedToolActivity> exploredList,
  }) {
    return InkWell(
      key: const Key('view_all_artifacts_btn'),
      borderRadius: BorderRadius.circular(_chipRadius),
      onTap: () => showAllRunArtifactsModal(
        context,
        editedList: editedList,
        scriptsList: scriptsList,
        exploredList: exploredList,
      ),
      child: Container(
        padding: const EdgeInsets.symmetric(
          horizontal: _chipHorizontalPad,
          vertical: _chipVerticalPad,
        ),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerHighest.withValues(
            alpha: _chipBgAlpha,
          ),
          borderRadius: BorderRadius.circular(_chipRadius),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              Icons.inventory_2_outlined,
              size: _chipIconSize,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(width: _chipIconGap),
            Text(
              '$_inspectAllPrefix$totalArtifacts$_inspectAllSuffix',
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: _chipFontSize,
                fontWeight: FontWeight.w600,
                color: theme.colorScheme.onSurfaceVariant,
                fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
              ),
            ),
          ],
        ),
      ),
    );
  }
}
