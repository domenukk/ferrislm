import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../models/flashcard_item.dart';
import 'study_deck_types.dart';

/// Canvas hosting the multiple-choice quiz questions, interactive answer tiles,
/// and feedback explanation panel.
class StudyDeckQuizCanvas extends StatelessWidget {
  /// All cards in the active deck.
  final List<FlashcardItem> cards;

  /// Current 0-based question index.
  final int currentIndex;

  /// Total score earned so far.
  final int quizScore;

  /// Total number of questions answered so far.
  final int quizAnswered;

  /// 0-based index of the currently selected quiz option, if any.
  final int? selectedOption;

  /// Whether feedback (correct/incorrect highlighting and explanation) is visible.
  final bool showFeedback;

  /// Callback when user taps an option tile.
  final StudyQuizOptionSelectedCallback onOptionSelected;

  /// Callback to advance to the next question or view summary results.
  final VoidCallback onAdvance;

  /// Callback when resetting or restarting the quiz.
  final VoidCallback onRestart;

  const StudyDeckQuizCanvas({
    super.key,
    required this.cards,
    required this.currentIndex,
    required this.quizScore,
    required this.quizAnswered,
    required this.selectedOption,
    required this.showFeedback,
    required this.onOptionSelected,
    required this.onAdvance,
    required this.onRestart,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final int totalCards = cards.length;

    if (currentIndex >= totalCards) {
      return StudyDeckScoreSummary(
        score: quizScore,
        totalCards: totalCards,
        onRestart: onRestart,
      );
    }

    final FlashcardItem card = cards[currentIndex];
    final List<String> options = _buildOptionsForCard(card);

    return SingleChildScrollView(
      padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(
            maxWidth: StudyDeckConstants.cardMaxContentWidth,
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              _buildHeaderRow(theme, totalCards),
              const SizedBox(height: LayoutConstants.spacingLarge),
              Card(
                color: theme.colorScheme.surface,
                child: Padding(
                  padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
                  child: Text(
                    card.front,
                    style: theme.textTheme.titleMedium?.copyWith(
                      fontWeight: FontWeight.w600,
                      height: 1.4,
                    ),
                  ),
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingMedium),
              for (int idx = 0; idx < options.length; idx++)
                _buildOptionTile(theme, card, options, idx, options[idx]),
              if (showFeedback)
                ..._buildFeedbackSection(theme, card, totalCards),
            ],
          ),
        ),
      ),
    );
  }

  List<String> _buildOptionsForCard(FlashcardItem card) {
    if (card.options.isNotEmpty) {
      return card.options;
    }
    final List<String> distractors = <String>[];
    for (int i = 0; i < cards.length; i++) {
      final int candidateIdx = (currentIndex + 1 + i) % cards.length;
      final String candidateBack = cards[candidateIdx].back;
      if (candidateBack != card.back && !distractors.contains(candidateBack)) {
        distractors.add(candidateBack);
        if (distractors.length >= 2) break;
      }
    }
    const List<String> fallbackDistractors = <String>[
      'Incorrect statement A',
      'Incorrect statement B',
    ];
    for (final String fallback in fallbackDistractors) {
      if (distractors.length >= 2) break;
      if (fallback != card.back && !distractors.contains(fallback)) {
        distractors.add(fallback);
      }
    }
    final List<String> built = List<String>.from(distractors);
    final int insertIdx = currentIndex % (built.length + 1);
    built.insert(insertIdx, card.back);
    return built;
  }

  Widget _buildHeaderRow(ThemeData theme, int totalCards) {
    return Row(
      children: <Widget>[
        Expanded(
          child: Text(
            'Quiz Question ${currentIndex + 1} of $totalCards',
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelLarge?.copyWith(
              fontWeight: FontWeight.bold,
              color: theme.colorScheme.primary,
            ),
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Text(
          'Score: $quizScore / $quizAnswered',
          style: theme.textTheme.labelMedium?.copyWith(
            fontWeight: FontWeight.bold,
          ),
        ),
      ],
    );
  }

  Widget _buildOptionTile(
    ThemeData theme,
    FlashcardItem card,
    List<String> options,
    int idx,
    String opt,
  ) {
    final bool isSelected = selectedOption == idx;
    final bool hasValidCorrectIndex = card.correctOptionIndex != null &&
        card.correctOptionIndex! >= 0 &&
        card.correctOptionIndex! < options.length;
    final bool isCorrectOption = hasValidCorrectIndex
        ? idx == card.correctOptionIndex
        : opt == card.back;

    Color? btnColor;
    if (showFeedback) {
      if (isCorrectOption) {
        btnColor = Colors.green.withValues(alpha: 0.2);
      } else if (isSelected) {
        btnColor = Colors.red.withValues(alpha: 0.2);
      }
    }

    return Padding(
      padding: const EdgeInsets.only(bottom: LayoutConstants.spacingSmall),
      child: InkWell(
        onTap:
            showFeedback ? null : () => onOptionSelected(idx, isCorrectOption),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        child: Container(
          width: double.infinity,
          constraints: const BoxConstraints(
            minHeight: LayoutConstants.buttonHeightTouch,
          ),
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingLarge,
            vertical: LayoutConstants.spacingMedium,
          ),
          decoration: BoxDecoration(
            color: btnColor ?? theme.colorScheme.surfaceContainerLow,
            borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
            border: Border.all(
              color: isSelected
                  ? theme.colorScheme.primary
                  : theme.colorScheme.outlineVariant,
              width: isSelected
                  ? StudyDeckConstants.optionBorderSelectedWidth
                  : StudyDeckConstants.optionBorderStandardWidth,
            ),
          ),
          child: Row(
            children: <Widget>[
              CircleAvatar(
                radius: 14.0,
                backgroundColor: isSelected
                    ? theme.colorScheme.primary
                    : theme.colorScheme.surfaceContainerHighest,
                child: Text(
                  String.fromCharCode(65 + idx),
                  style: TextStyle(
                    fontSize: 12.0,
                    fontWeight: FontWeight.bold,
                    color: isSelected
                        ? theme.colorScheme.onPrimary
                        : theme.colorScheme.onSurface,
                  ),
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingMedium),
              Expanded(
                child: Text(
                  opt,
                  style: theme.textTheme.bodyMedium?.copyWith(
                    fontWeight:
                        isSelected ? FontWeight.bold : FontWeight.normal,
                  ),
                ),
              ),
              if (showFeedback)
                Icon(
                  isCorrectOption
                      ? Icons.check_circle
                      : (isSelected ? Icons.cancel : null),
                  color: isCorrectOption ? Colors.green : Colors.red,
                ),
            ],
          ),
        ),
      ),
    );
  }

  List<Widget> _buildFeedbackSection(
    ThemeData theme,
    FlashcardItem card,
    int totalCards,
  ) {
    return <Widget>[
      const SizedBox(height: LayoutConstants.spacingMedium),
      Container(
        width: double.infinity,
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerHigh,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              StudyDeckConstants.explanationHeader,
              style: theme.textTheme.labelMedium?.copyWith(
                fontWeight: FontWeight.bold,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(card.back, style: theme.textTheme.bodyMedium),
          ],
        ),
      ),
      const SizedBox(height: LayoutConstants.spacingLarge),
      SizedBox(
        width: double.infinity,
        height: StudyDeckConstants.actionButtonHeight,
        child: FilledButton(
          onPressed: onAdvance,
          child: Text(
            currentIndex < totalCards - 1
                ? StudyDeckConstants.nextQuestionLabel
                : StudyDeckConstants.viewResultsLabel,
          ),
        ),
      ),
    ];
  }
}
