part of 'trajectory_step_group_card.dart';

/// Extension on [_TrajectoryStepGroupCardState] providing the summary header card
/// and noise toggling row rendering (`L42.13`, `L158.B.2`, `L173.B.2`).
extension _TrajectoryStepGroupHeaderExt on _TrajectoryStepGroupCardState {
  static const double _cardVerticalMargin = 2.0;
  static const double _cardSurfaceAlpha = 0.36;
  static const double _cardHorizontalExtraPad = 2.0;
  static const double _cardVerticalPad = 5.0;
  static const double _rowGapSmall = 4.0;
  static const double _rowGapMedium = 6.0;
  static const double _leadIconSize = LayoutConstants.iconSizeMiniStandard;
  static const double _leadIconGap = 5.0;
  static const double _noisePillRightGap = 6.0;
  static const double _noisePillHorizontalPad = 6.0;
  static const double _noisePillVerticalPad = 2.0;
  static const double _activeAccentAlpha = 0.12;
  static const double _noiseIconSize = LayoutConstants.iconSizeTiny;
  static const double _noiseIconGap = 3.0;
  static const double _compactBadgeFontSize = 10.5;
  static const double _actionRightGap = 4.0;
  static const double _actionIconPad = 2.0;
  static const double _actionIconSize = LayoutConstants.iconSizeMini;
  static const double _runningVerticalPad = 1.5;
  static const String _summarySeparator = ' · ';
  static const String _exploredPrefix = 'Explored ';
  static const String _editedPrefix = 'Edited ';
  static const String _ranPrefix = 'Ran ';
  static const String _invokedPrefix = 'Invoked ';
  static const String _fileSingular = 'file';
  static const String _filePlural = 'files';
  static const String _scriptSingular = 'script';
  static const String _scriptPlural = 'scripts';
  static const String _activePrefix = 'Active: ';
  static const String _commaSeparator = ', ';
  static const int _maxInvokedPreviewNames = 3;

  Widget _buildSummaryHeaderCard(
    ThemeData theme, {
    required List<ParsedToolActivity> parsedActivities,
    required List<ParsedToolActivity> exploredList,
    required List<ParsedToolActivity> editedList,
    required List<ParsedToolActivity> scriptsList,
  }) {
    final String? durationStr = _formatTotalDuration();
    final String actionLabel = _isExpanded
        ? StringConstants.tapToCollapse
        : StringConstants.tapToExpand;
    final String stepUnit = widget.tools.length == 1
        ? StringConstants.toolStepSingularUnit
        : StringConstants.toolStepsUnit;
    final String baseSummary =
        '${StringConstants.executedStepsPrefix}${widget.tools.length}$stepUnit';
    final String summaryText = durationStr == null
        ? baseSummary
        : '$baseSummary$_summarySeparator$durationStr';

    final ParsedToolActivity? runningActivity = parsedActivities
        .where(
          (ParsedToolActivity a) =>
              a.tool.lifecycle == ToolLifecycleState.running,
        )
        .lastOrNull;
    // While actively streaming in expanded mode, the live ToolCard directly
    // below already shows the active tool — avoid duplicating an `Active:` pill.
    final ParsedToolActivity? visibleRunningActivity =
        (_isExpanded && widget.isTurnActiveToolsPhase) ? null : runningActivity;

    final List<String> breakdownParts = _buildBreakdownParts(
      parsedActivities: parsedActivities,
      exploredList: exploredList,
      editedList: editedList,
      scriptsList: scriptsList,
    );
    final bool showBreakdownLine = breakdownParts.isNotEmpty && !_isExpanded;
    final bool showArtifactsStrip = !_isMinimizedToSingleLine &&
        widget.tools.length >=
            _TrajectoryStepGroupArtifactsExt._minStepsForFilterAndArtifacts &&
        (editedList.isNotEmpty ||
            scriptsList.isNotEmpty ||
            exploredList.isNotEmpty);
    final Color restingColor = theme.colorScheme.onSurfaceVariant;

    return Card(
      elevation: 0,
      margin: const EdgeInsets.symmetric(vertical: _cardVerticalMargin),
      color: theme.colorScheme.surfaceContainerLow.withValues(
        alpha: _cardSurfaceAlpha,
      ),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: InkWell(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        onTap: _toggleExpanded,
        child: Padding(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall + _cardHorizontalExtraPad,
            vertical: _cardVerticalPad,
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              _buildSummaryTitleRow(
                theme,
                summaryText: summaryText,
                actionLabel: actionLabel,
                restingColor: restingColor,
              ),
              if (!_isMinimizedToSingleLine &&
                  (showBreakdownLine ||
                      visibleRunningActivity != null)) ...<Widget>[
                const SizedBox(height: _rowGapSmall),
                _buildBreakdownAndActiveRow(
                  theme,
                  breakdownParts: breakdownParts,
                  showBreakdownLine: showBreakdownLine,
                  runningActivity: visibleRunningActivity,
                ),
              ],
              if (showArtifactsStrip) ...<Widget>[
                const SizedBox(height: _rowGapMedium),
                _buildRunArtifactsSummaryStrip(
                  theme,
                  editedList: editedList,
                  scriptsList: scriptsList,
                  exploredList: exploredList,
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }

  List<String> _buildBreakdownParts({
    required List<ParsedToolActivity> parsedActivities,
    required List<ParsedToolActivity> exploredList,
    required List<ParsedToolActivity> editedList,
    required List<ParsedToolActivity> scriptsList,
  }) {
    return <String>[
      if (exploredList.isNotEmpty)
        '$_exploredPrefix${exploredList.length} ${exploredList.length == 1 ? _fileSingular : _filePlural}',
      if (editedList.isNotEmpty)
        '$_editedPrefix${editedList.length} ${editedList.length == 1 ? _fileSingular : _filePlural}',
      if (scriptsList.isNotEmpty)
        '$_ranPrefix${scriptsList.length} ${scriptsList.length == 1 ? _scriptSingular : _scriptPlural}',
      if (exploredList.isEmpty &&
          editedList.isEmpty &&
          scriptsList.isEmpty &&
          parsedActivities.isNotEmpty)
        '$_invokedPrefix${parsedActivities.map((ParsedToolActivity a) => a.tool.name).toSet().take(_maxInvokedPreviewNames).join(_commaSeparator)}',
    ];
  }

  Widget _buildSummaryTitleRow(
    ThemeData theme, {
    required String summaryText,
    required String actionLabel,
    required Color restingColor,
  }) {
    return Row(
      children: <Widget>[
        OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.taskList,
          fallbackIcon: Icons.bolt_rounded,
          size: _leadIconSize,
          color: restingColor,
        ),
        const SizedBox(width: _leadIconGap),
        Expanded(
          child: Text(
            summaryText,
            style: theme.textTheme.bodySmall?.copyWith(
              fontWeight: FontWeight.w500,
              color: restingColor,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ),
        if (widget.isTurnActiveToolsPhase || _hideOngoingNoise)
          _buildOngoingNoiseToggleButton(theme),
        ..._buildHeaderActionButtons(theme, actionLabel: actionLabel),
      ],
    );
  }

  Widget _buildOngoingNoiseToggleButton(ThemeData theme) {
    final Color fg = _hideOngoingNoise
        ? ThemeConstants.primarySeedColor
        : theme.colorScheme.onSurfaceVariant;
    return Padding(
      padding: const EdgeInsets.only(right: _noisePillRightGap),
      child: InkWell(
        key: const Key('toggle_ongoing_noise_btn'),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        onTap: _toggleOngoingNoise,
        child: Container(
          padding: const EdgeInsets.symmetric(
            horizontal: _noisePillHorizontalPad,
            vertical: _noisePillVerticalPad,
          ),
          decoration: BoxDecoration(
            color: _hideOngoingNoise
                ? ThemeConstants.primarySeedColor.withValues(
                    alpha: _activeAccentAlpha,
                  )
                : Colors.transparent,
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: _hideOngoingNoise
                    ? OnboardingSvgGlyph.eyeOff
                    : OnboardingSvgGlyph.visionEye,
                fallbackIcon: _hideOngoingNoise
                    ? Icons.visibility_off_outlined
                    : Icons.visibility_outlined,
                size: _noiseIconSize,
                color: fg,
                isHighlighted: _hideOngoingNoise,
              ),
              const SizedBox(width: _noiseIconGap),
              Text(
                _hideOngoingNoise
                    ? ToolActionConstants.noiseHidden
                    : ToolActionConstants.hideNoise,
                style: theme.textTheme.labelSmall?.copyWith(
                  color: fg,
                  fontWeight: FontWeight.w600,
                  fontSize: _compactBadgeFontSize,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  List<Widget> _buildHeaderActionButtons(
    ThemeData theme, {
    required String actionLabel,
  }) {
    final Color restingColor = theme.colorScheme.onSurfaceVariant;
    return <Widget>[
      if (!_isExpanded &&
          widget.tools.any((ToolExecution t) => t.isError || t.isBookmarked))
        Padding(
          padding: const EdgeInsets.only(right: _actionRightGap),
          child: InkWell(
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            onTap: _toggleSurfacedNoise,
            child: Padding(
              padding: const EdgeInsets.symmetric(
                horizontal: _noisePillHorizontalPad,
                vertical: _noisePillVerticalPad,
              ),
              child: Text(
                _hideAllSurfacedNoise
                    ? ToolActionConstants.showAlerts
                    : ToolActionConstants.hideNoise,
                style: theme.textTheme.labelSmall?.copyWith(
                  color: _hideAllSurfacedNoise
                      ? ThemeConstants.primarySeedColor
                      : restingColor,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
          ),
        ),
      if (!_isExpanded &&
          widget.onReferenceTool != null &&
          widget.tools.isNotEmpty)
        Padding(
          padding: const EdgeInsets.only(right: _actionRightGap),
          child: Tooltip(
            message: StringConstants.referenceTool,
            child: InkWell(
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
              onTap: () => widget.onReferenceTool!(widget.tools.first),
              child: Padding(
                padding: const EdgeInsets.all(_actionIconPad),
                child: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.linkChain,
                  fallbackIcon: Icons.alternate_email_rounded,
                  size: _actionIconSize,
                  color: restingColor,
                ),
              ),
            ),
          ),
        ),
      if (!_isExpanded || _isMinimizedToSingleLine)
        Padding(
          padding: const EdgeInsets.only(right: _actionRightGap),
          child: Tooltip(
            message: _isMinimizedToSingleLine
                ? ToolActionConstants.showStepSummary
                : ToolActionConstants.minimizeToSingleLine,
            child: InkWell(
              key: const Key('minimize_step_group_single_line_btn'),
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
              onTap: _toggleSingleLineMinimization,
              child: Padding(
                padding: const EdgeInsets.all(_actionIconPad),
                child: OnboardingSvgIcon(
                  glyph: _isMinimizedToSingleLine
                      ? OnboardingSvgGlyph.chevronDown
                      : OnboardingSvgGlyph.chevronUp,
                  fallbackIcon: _isMinimizedToSingleLine
                      ? Icons.unfold_more_double_rounded
                      : Icons.unfold_less_double_rounded,
                  size: _actionIconSize,
                  color: _isMinimizedToSingleLine
                      ? ThemeConstants.primarySeedColor
                      : restingColor,
                  isHighlighted: _isMinimizedToSingleLine,
                ),
              ),
            ),
          ),
        ),
      Tooltip(
        message: actionLabel,
        child: OnboardingSvgIcon(
          glyph: _isExpanded
              ? OnboardingSvgGlyph.chevronUp
              : OnboardingSvgGlyph.chevronDown,
          fallbackIcon: _isExpanded ? Icons.expand_less : Icons.expand_more,
          size: LayoutConstants.iconSizeSmall,
          color: restingColor,
        ),
      ),
    ];
  }

  Widget _buildBreakdownAndActiveRow(
    ThemeData theme, {
    required List<String> breakdownParts,
    required bool showBreakdownLine,
    required ParsedToolActivity? runningActivity,
  }) {
    return Wrap(
      spacing: _noisePillRightGap,
      runSpacing: _rowGapSmall,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: <Widget>[
        if (showBreakdownLine)
          Text(
            breakdownParts.join(_summarySeparator),
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        if (runningActivity != null)
          Container(
            padding: const EdgeInsets.symmetric(
              horizontal: _noisePillHorizontalPad,
              vertical: _runningVerticalPad,
            ),
            decoration: BoxDecoration(
              color: ThemeConstants.primarySeedColor.withValues(
                alpha: _activeAccentAlpha,
              ),
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            ),
            child: Text(
              '$_activePrefix${runningActivity.targetSummary}',
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                color: ThemeConstants.primarySeedColor,
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: _compactBadgeFontSize,
              ),
            ),
          ),
      ],
    );
  }
}
