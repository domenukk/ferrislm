import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../models/webview_observation_event.dart';

/// Prominent action button that packages runtime errors and DOM state into an autonomous repair prompt.
class FixWithAiButton extends StatelessWidget {
  final RuntimeErrorObservationEvent? runtimeError;
  final UnhandledRejectionObservationEvent? unhandledRejection;
  final DomSnapshotObservationEvent? domSnapshot;
  final String? sourceCode;
  final void Function(String repairPrompt)? onTriggerRepair;

  const FixWithAiButton({
    super.key,
    this.runtimeError,
    this.unhandledRejection,
    this.domSnapshot,
    this.sourceCode,
    this.onTriggerRepair,
  });

  /// Constructs a structured prompt turn instructing the agent to fix the detected error.
  static String buildRepairPrompt({
    RuntimeErrorObservationEvent? error,
    UnhandledRejectionObservationEvent? rejection,
    DomSnapshotObservationEvent? domSnapshot,
    String? sourceCode,
  }) {
    final buffer = StringBuffer();
    buffer.writeln(StringConstants.fixErrorPromptHeader);
    buffer.writeln();

    if (error != null) {
      buffer.writeln('**Error Message**: `${error.message}`');
      buffer.writeln('**Source Line**: ${error.sourceLine}');
      if (error.sourceUrl.isNotEmpty) {
        buffer.writeln('**Source URL**: `${error.sourceUrl}`');
      }
      buffer.writeln('**Stack Trace**:');
      buffer.writeln('```');
      buffer.writeln(error.stackTrace);
      buffer.writeln('```');
      buffer.writeln();
    } else if (rejection != null) {
      buffer.writeln('**Unhandled Promise Rejection**: `${rejection.message}`');
      buffer.writeln('**Stack Trace**:');
      buffer.writeln('```');
      buffer.writeln(rejection.stackTrace);
      buffer.writeln('```');
      buffer.writeln();
    }

    if (domSnapshot != null) {
      buffer.writeln('**DOM State Snapshot**:');
      buffer.writeln('- **Title**: "${domSnapshot.title}"');
      buffer.writeln(
        '- **Viewport**: ${domSnapshot.viewportWidth.toInt()}x${domSnapshot.viewportHeight.toInt()}',
      );
      buffer.writeln(
        '- **Overflow Detected**: ${domSnapshot.overflowDetected}',
      );
      if (domSnapshot.interactiveElements.isNotEmpty) {
        final elList =
            domSnapshot.interactiveElements.map((e) => e.selector).join(', ');
        buffer.writeln('- **Interactive Elements**: [$elList]');
      }
      buffer.writeln();
    }

    if (sourceCode != null && sourceCode.isNotEmpty) {
      buffer.writeln('**Current App Source**:');
      buffer.writeln('```html');
      buffer.writeln(sourceCode);
      buffer.writeln('```');
      buffer.writeln();
    }

    buffer.writeln(
      'Please emit a corrected, self-contained single-file HTML/CSS/JS version of this interactive app resolving the runtime error.',
    );
    return buffer.toString();
  }

  void _handleTap() {
    final prompt = buildRepairPrompt(
      error: runtimeError,
      rejection: unhandledRejection,
      domSnapshot: domSnapshot,
      sourceCode: sourceCode,
    );
    onTriggerRepair?.call(prompt);
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);

    return Material(
      color: Colors.transparent,
      child: InkWell(
        key: const Key('btn_fix_with_ai'),
        onTap: _handleTap,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        child: Container(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingSmall,
          ),
          decoration: BoxDecoration(
            gradient: const LinearGradient(
              colors: <Color>[
                ThemeConstants.primarySeedColor,
                ThemeConstants.rustAccentGlow,
              ],
            ),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
            boxShadow: <BoxShadow>[
              BoxShadow(
                color: ThemeConstants.primarySeedColor.withValues(alpha: 0.3),
                blurRadius: 8.0,
                offset: const Offset(0, 2),
              ),
            ],
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              const Icon(
                Icons.auto_awesome,
                size: LayoutConstants.iconSizeSmall,
                color: Colors.white,
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Text(
                StringConstants.fixWithAiButtonText,
                style: theme.textTheme.labelLarge?.copyWith(
                  color: Colors.white,
                  fontWeight: FontWeight.bold,
                  letterSpacing: 0.2,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
