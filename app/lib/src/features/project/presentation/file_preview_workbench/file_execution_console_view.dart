part of '../file_preview_workbench.dart';

/// Script execution console and sandbox runner extension for [FilePreviewWorkbench].
extension _FileExecutionConsoleExt on _FilePreviewWorkbenchState {
  Widget _buildExecutionConsole(
    ThemeData theme,
    ProjectFileItem item,
    ProjectWorkspace? root,
  ) {
    final kind = ScriptKind.forFileName(item.name);
    if (kind == null) {
      return _buildConsoleNotice(
        theme,
        key: FilePreviewWorkbenchConstants.notRunnableNoticeKey,
        text: '"${item.name}" has no script runner; only '
            '${ScriptKind.values.expand((k) => k.extensions).join(', ')} '
            'files can be executed.',
      );
    }
    if (root == null) {
      return _buildConsoleNotice(
        theme,
        key: FilePreviewWorkbenchConstants.noRootNoticeKey,
        text: FilePreviewWorkbenchConstants.noActiveRootNotice,
      );
    }
    final capsAsync = ref.watch(scriptRunnerCapsProvider);
    return capsAsync.when(
      loading: () => const Center(child: CircularProgressIndicator()),
      error: (error, stackTrace) => _buildConsoleNotice(
        theme,
        key: FilePreviewWorkbenchConstants.runnerCapsErrorKey,
        text: FilePreviewWorkbenchConstants.runnerCapsErrorMessage(error),
      ),
      data: (caps) => _buildConsoleWithCaps(theme, item, kind, root, caps),
    );
  }

  Widget _buildConsoleWithCaps(
    ThemeData theme,
    ProjectFileItem item,
    ScriptKind kind,
    ProjectWorkspace root,
    ScriptRunnerCaps caps,
  ) {
    final runner = _effectiveRunner(kind, caps);
    final unavailable = kind.runners
        .map((candidate) => (candidate, candidate.availability(caps)))
        .where((entry) => !entry.$2.available)
        .toList(growable: false);

    if (runner == null) {
      return _buildConsoleNotice(
        theme,
        key: FilePreviewWorkbenchConstants.runnerUnavailableNoticeKey,
        text: <String>[
          'No runner for ${kind.name} scripts is available on this host:',
          for (final (candidate, availability) in unavailable)
            '• ${candidate.label}: ${availability.reason ?? 'unavailable'}',
        ].join('\n'),
      );
    }

    final request = RunScriptRequest(
      rootId: root.id,
      relPath: item.path,
      runner: runner,
      args: const <String>[],
    );
    final available = kind.runners
        .where((candidate) => candidate.availability(caps).available)
        .toList(growable: false);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        Wrap(
          crossAxisAlignment: WrapCrossAlignment.center,
          spacing: LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingFine,
          children: <Widget>[
            Text(
              FilePreviewWorkbenchConstants.runnerLabel,
              style: theme.textTheme.labelMedium,
            ),
            SegmentedButton<ScriptRunner>(
              key: FilePreviewWorkbenchConstants.runnerPickerKey,
              showSelectedIcon: false,
              style: const ButtonStyle(visualDensity: VisualDensity.compact),
              segments: available
                  .map(
                    (candidate) => ButtonSegment<ScriptRunner>(
                      value: candidate,
                      label: Text(candidate.label),
                      tooltip: candidate.description,
                    ),
                  )
                  .toList(growable: false),
              selected: <ScriptRunner>{runner},
              onSelectionChanged: (Set<ScriptRunner> next) =>
                  _updateWorkbenchState(() => _selectedRunner = next.first),
            ),
          ],
        ),
        if (unavailable.isNotEmpty && available.isEmpty)
          Padding(
            padding: const EdgeInsets.only(top: LayoutConstants.spacingTiny),
            child: Text(
              unavailable
                  .map((e) => '${e.$1.label} unavailable: ${e.$2.reason}')
                  .join(' · '),
              key: FilePreviewWorkbenchConstants.runnerUnavailableHintKey,
              style: theme.textTheme.labelSmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        Expanded(
          child: _runNonce == 0
              ? _buildConsoleIdle(theme, request)
              : ExecutionConsole(
                  service: ref.watch(scriptRunnerServiceProvider),
                  request: request,
                  runNonce: _runNonce,
                  onRerun: _runScriptNow,
                  onAttachToChat: (state) =>
                      _attachToChat(runOutput: state.transcript),
                ),
        ),
      ],
    );
  }

  Widget _buildConsoleIdle(ThemeData theme, RunScriptRequest request) => Center(
        key: FilePreviewWorkbenchConstants.consoleIdleKey,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Text(
              FilePreviewWorkbenchConstants.readyToRunMessage(
                request.relPath,
                request.runner.label,
              ),
              style: theme.textTheme.bodyMedium,
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            FilledButton.tonalIcon(
              key: FilePreviewWorkbenchConstants.consoleRunButtonKey,
              icon: const Icon(Icons.play_arrow_rounded, size: 16.0),
              label: const Text(
                FilePreviewWorkbenchConstants.runScriptButtonLabel,
              ),
              onPressed: _runScriptNow,
            ),
          ],
        ),
      );

  Widget _buildConsoleNotice(
    ThemeData theme, {
    required Key key,
    required String text,
  }) =>
      Container(
        key: key,
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerHighest.withValues(
            alpha: FilePreviewWorkbenchConstants.consoleNoticeAlpha,
          ),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        ),
        child: Text(
          text,
          style: theme.textTheme.bodySmall?.copyWith(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      );
}
