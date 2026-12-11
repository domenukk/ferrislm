import 'dart:async';

import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/review_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'review_models.dart';

class ReviewSubmissionBar extends StatefulWidget {
  final Future<void> Function(ReviewVerdict verdict, String summary) onSubmit;

  const ReviewSubmissionBar({super.key, required this.onSubmit});

  @override
  State<ReviewSubmissionBar> createState() => _ReviewSubmissionBarState();
}

class _ReviewSubmissionBarState extends State<ReviewSubmissionBar> {
  ReviewVerdict _verdict = ReviewVerdict.commentOnly;
  final TextEditingController _summaryController = TextEditingController();
  bool _isSubmitting = false;

  @override
  void dispose() {
    _summaryController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return CallbackShortcuts(
      bindings: <ShortcutActivator, VoidCallback>{
        const SingleActivator(LogicalKeyboardKey.enter, control: true):
            _handleShortcutSubmit,
        const SingleActivator(LogicalKeyboardKey.enter, meta: true):
            _handleShortcutSubmit,
      },
      child: Container(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingSmall,
        ),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerLow,
          border: Border(
            top: BorderSide(
              color: theme.colorScheme.outlineVariant.withValues(
                alpha: ReviewConstants.submissionBarBorderAlpha,
              ),
            ),
          ),
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            _VerdictSelectorRow(
              verdict: _verdict,
              onChanged: (v) {
                if (v != null) setState(() => _verdict = v);
              },
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            TextField(
              key: ReviewConstants.reviewSummaryInputFieldKey,
              controller: _summaryController,
              decoration: const InputDecoration(
                hintText: StringConstants.enterSummaryNote,
                isDense: true,
              ),
              minLines: LayoutConstants.composerMinLines,
              maxLines: 2,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _SubmitReviewButton(
              isSubmitting: _isSubmitting,
              onSubmit: _submit,
            ),
          ],
        ),
      ),
    );
  }

  void _handleShortcutSubmit() {
    if (!_isSubmitting) {
      unawaited(_submit());
    }
  }

  Future<void> _submit() async {
    if (_isSubmitting) return;
    setState(() => _isSubmitting = true);
    try {
      await widget.onSubmit(_verdict, _summaryController.text);
      if (!mounted) return;
      _summaryController.clear();
    } on Object catch (err, st) {
      debugPrint('[ReviewSubmissionBar] onSubmit error: $err\n$st');
    } finally {
      if (mounted) {
        setState(() => _isSubmitting = false);
      }
    }
  }
}

class _VerdictSelectorRow extends StatelessWidget {
  final ReviewVerdict verdict;
  final ValueChanged<ReviewVerdict?> onChanged;

  const _VerdictSelectorRow({
    required this.verdict,
    required this.onChanged,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Row(
      children: [
        Text(
          StringConstants.verdictLabel,
          style: theme.textTheme.labelMedium?.copyWith(
            fontWeight: FontWeight.bold,
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: DropdownButton<ReviewVerdict>(
            key: ReviewConstants.reviewVerdictDropdownKey,
            underline: const SizedBox.shrink(),
            isExpanded: true,
            isDense: true,
            value: verdict,
            onChanged: onChanged,
            items: <ReviewVerdict>[
              ReviewVerdict.commentOnly,
              ReviewVerdict.approve,
              ReviewVerdict.requestChanges,
            ]
                .map(
                  (ReviewVerdict item) => DropdownMenuItem<ReviewVerdict>(
                    value: item,
                    child: Text(
                      item.label,
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                )
                .toList(growable: false),
          ),
        ),
      ],
    );
  }
}

class _SubmitReviewButton extends StatelessWidget {
  final bool isSubmitting;
  final VoidCallback onSubmit;

  const _SubmitReviewButton({
    required this.isSubmitting,
    required this.onSubmit,
  });

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      width: double.infinity,
      child: FilledButton.tonalIcon(
        key: ReviewConstants.reviewSubmitButtonKey,
        onPressed: isSubmitting ? null : onSubmit,
        icon: isSubmitting
            ? const SizedBox(
                width: LayoutConstants.iconSizeMini,
                height: LayoutConstants.iconSizeMini,
                child: CircularProgressIndicator(
                  strokeWidth: LayoutConstants.resizeDividerActiveWidth,
                ),
              )
            : const Icon(
                Icons.rate_review_outlined,
                size: LayoutConstants.iconSizeSmall,
              ),
        label: const Text(StringConstants.submitReview),
      ),
    );
  }
}
