import 'package:flutter/material.dart';

import '../../../core/constants/background_activity_constants.dart';
import '../../../core/constants/theme_constants.dart';

/// Card widget rendering a quick background task runner with input field and run button.
class ActivityQuickRunnerCard extends StatelessWidget {
  static const double _compactHintBreakpoint = 420.0;
  static const String _compactTaskInputHint = 'Command or script...';

  final TextEditingController controller;
  final VoidCallback onRun;

  const ActivityQuickRunnerCard({
    super.key,
    required this.controller,
    required this.onRun,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final String hintText = constraints.maxWidth < _compactHintBreakpoint
            ? _compactTaskInputHint
            : BackgroundActivityConstants.quickTaskInputHint;
        return Container(
          key: const Key(BackgroundActivityConstants.quickLaunchBarKey),
          padding: const EdgeInsets.all(12),
          decoration: BoxDecoration(
            color: theme.colorScheme.surfaceContainerLow,
            borderRadius: BorderRadius.circular(
              BackgroundActivityConstants.sectionCardRadius,
            ),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Row(
                children: <Widget>[
                  Icon(
                    Icons.rocket_launch_outlined,
                    size: 14,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                  const SizedBox(width: 6),
                  Expanded(
                    child: Text(
                      BackgroundActivityConstants.runBackgroundTaskTitle,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.labelMedium?.copyWith(
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              Row(
                children: <Widget>[
                  Expanded(
                    child: TextField(
                      key: const Key(
                        BackgroundActivityConstants.taskInputFieldKey,
                      ),
                      controller: controller,
                      onSubmitted: (_) => onRun(),
                      style: const TextStyle(
                        fontFamily: ThemeConstants.monospaceFontFamily,
                        fontFamilyFallback:
                            ThemeConstants.monospaceFontFallback,
                        fontSize: 12,
                      ),
                      decoration: InputDecoration(
                        isDense: true,
                        hintText: hintText,
                        filled: true,
                        fillColor:
                            theme.colorScheme.surface.withValues(alpha: 0.60),
                        border: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(
                            BackgroundActivityConstants.sectionCardRadius,
                          ),
                          borderSide: BorderSide.none,
                        ),
                        contentPadding: const EdgeInsets.symmetric(
                          horizontal: 10,
                          vertical: 8,
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  FilledButton.tonalIcon(
                    key: const Key(
                      BackgroundActivityConstants.runTaskButtonKey,
                    ),
                    icon: const Icon(Icons.play_arrow_rounded, size: 16),
                    label: const Text(BackgroundActivityConstants.runLabel),
                    onPressed: onRun,
                  ),
                ],
              ),
            ],
          ),
        );
      },
    );
  }
}
