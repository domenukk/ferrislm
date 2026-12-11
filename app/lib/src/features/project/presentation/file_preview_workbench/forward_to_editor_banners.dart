import 'package:flutter/material.dart';

import '../../../../core/constants/forward_and_review_comment_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import 'forward_to_editor_models.dart';

/// Banner notifying user of the outcome of a forward / launch attempt.
class ResultNoticeBanner extends StatelessWidget {
  final ThemeData theme;
  final EditorForwardResult result;

  const ResultNoticeBanner({
    super.key,
    required this.theme,
    required this.result,
  });

  @override
  Widget build(BuildContext context) {
    final isFailure =
        result is EditorForwardNoHandler || result is EditorForwardFailed;
    final accent =
        isFailure ? theme.colorScheme.error : ThemeConstants.primarySeedColor;
    return Container(
      key: const Key(ForwardAndReviewCommentConstants.forwardResultNoticeKey),
      margin: const EdgeInsets.only(bottom: LayoutConstants.spacingSmall),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall,
      ),
      decoration: BoxDecoration(
        color: accent.withValues(alpha: 0.14),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        border: Border.all(color: accent.withValues(alpha: 0.5)),
      ),
      child: Row(
        children: <Widget>[
          Icon(
            isFailure ? Icons.error_outline_rounded : Icons.launch_rounded,
            size: LayoutConstants.iconSizeSmall,
            color: accent,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              result.message,
              style: theme.textTheme.labelSmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontWeight: FontWeight.bold,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

/// Notice banner explaining why external editor targets are unavailable for the current workspace.
class UnavailableNoticeBanner extends StatelessWidget {
  final ThemeData theme;
  final EditorForwardUnavailableReason reason;

  const UnavailableNoticeBanner({
    super.key,
    required this.theme,
    required this.reason,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      key: const Key(
        ForwardAndReviewCommentConstants.forwardUnavailableNoticeKey,
      ),
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color:
            theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.35),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Text(
        reason.description,
        style: theme.textTheme.bodySmall?.copyWith(
          color: theme.colorScheme.onSurfaceVariant,
        ),
      ),
    );
  }
}
