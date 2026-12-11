import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';

/// Supported presentation modes for interactive study deck artifact.
enum StudyDeckMode {
  /// Interactive 3D flip flashcard review mode.
  cards(0, StudioAndAttachmentStrings.cardsView, Icons.style_outlined),

  /// Multiple-choice active recall and quiz assessment mode.
  quiz(1, StudioAndAttachmentStrings.quizView, Icons.quiz_outlined);

  const StudyDeckMode(this.value, this.label, this.icon);

  /// Numeric representation matching legacy state.
  final int value;

  /// User-visible label for navigation buttons.
  final String label;

  /// Material icon for mode segmented button.
  final IconData icon;

  /// Alias for [cards] flashcard review mode.
  static const StudyDeckMode flashcards = StudyDeckMode.cards;

  /// Resolves [StudyDeckMode] from numeric mode index.
  static StudyDeckMode fromValue(int value) =>
      value == 1 ? StudyDeckMode.quiz : StudyDeckMode.cards;
}

/// Callback when a card transition or deck state change action is triggered.
typedef StudyCardActionCallback = void Function();

/// Callback when an interactive quiz option is selected.
typedef StudyQuizOptionSelectedCallback = void Function(
  int optionIndex,
  bool isCorrect,
);

/// Layout and styling constants for study flashcards and quiz canvas.
abstract final class StudyDeckConstants {
  /// Badge label for the front of a flashcard.
  static const String questionLabel = 'QUESTION';

  /// Badge label for the back of a flashcard.
  static const String answerLabel = 'ANSWER';

  /// Action cue text shown on card face.
  static const String tapToFlipLabel = 'Tap to flip';

  /// Semantics label for screen readers.
  static const String flipCardSemanticsLabel = 'Flip study card';

  /// Prefix label for card hints.
  static const String hintPrefix = 'Hint: ';

  /// Header text for quiz answer explanation box.
  static const String explanationHeader = 'Explanation:';

  /// Action label to advance to the next quiz question.
  static const String nextQuestionLabel = 'Next Question';

  /// Action label to view final quiz summary score.
  static const String viewResultsLabel = 'View Results';

  /// Outstanding score title when percentage is >= 80%.
  static const String outstandingJobTitle = 'Outstanding Job!';

  /// Quiz completed title when percentage is < 80%.
  static const String quizCompletedTitle = 'Quiz Completed!';

  /// Maximum content width for flashcards and quiz container.
  static const double cardMaxContentWidth = 580.0;

  /// Minimum height for flashcard face container.
  static const double cardMinFaceHeight = 260.0;

  /// Compact height breakpoint below which vertical spacing and card height scale down.
  static const double compactHeightBreakpoint = 480.0;

  /// Minimum height for flashcard face container on compact viewports (`< 480px`).
  static const double compactCardMinFaceHeight = 136.0;

  /// Perspective factor for 3D flip animation transform.
  static const double flipPerspectiveFactor = 0.001;

  /// Passing threshold percentage for outstanding job badge.
  static const double quizPassingThresholdPct = 80.0;

  /// Restart deck button minimum touch target size.
  static const double headerIconButtonSize = 48.0;

  /// Restart deck button minimum touch target size on compact viewports.
  static const double compactHeaderIconButtonSize = 32.0;

  /// Card border width.
  static const double cardBorderWidth = 1.5;

  /// Quiz option selected border width.
  static const double optionBorderSelectedWidth = 2.0;

  /// Quiz option standard border width.
  static const double optionBorderStandardWidth = 1.0;

  /// Action button touch target height.
  static const double actionButtonHeight = 48.0;

  /// Action button touch target height on compact viewports.
  static const double compactActionButtonHeight = 36.0;
}

/// Visual scorecard and summary view shown upon completing all quiz questions.
class StudyDeckScoreSummary extends StatelessWidget {
  /// Total score earned on answered quiz questions.
  final int score;

  /// Total number of cards/questions evaluated.
  final int totalCards;

  /// Callback when restarting or resetting deck progress.
  final VoidCallback onRestart;

  const StudyDeckScoreSummary({
    super.key,
    required this.score,
    required this.totalCards,
    required this.onRestart,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final pct = totalCards > 0 ? ((score / totalCards) * 100).toInt() : 0;
    final isPassing = pct >= StudyDeckConstants.quizPassingThresholdPct;
    final bool isNarrow =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    final double pad = isNarrow
        ? LayoutConstants.spacingLarge
        : LayoutConstants.spacingXXLarge;

    return Center(
      child: SingleChildScrollView(
        padding: EdgeInsets.all(pad),
        child: Card(
          elevation: 4.0,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
          ),
          child: Padding(
            padding: EdgeInsets.all(pad),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Icon(
                  isPassing ? Icons.emoji_events : Icons.school,
                  size: 48.0,
                  color: isPassing ? Colors.amber : theme.colorScheme.primary,
                ),
                const SizedBox(height: LayoutConstants.spacingMedium),
                Text(
                  isPassing
                      ? StudyDeckConstants.outstandingJobTitle
                      : StudyDeckConstants.quizCompletedTitle,
                  style: theme.textTheme.titleLarge?.copyWith(
                    fontWeight: FontWeight.bold,
                  ),
                ),
                const SizedBox(height: LayoutConstants.spacingSmall),
                Text(
                  'You scored $score out of $totalCards ($pct%)',
                  style: theme.textTheme.bodyLarge?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
                const SizedBox(height: LayoutConstants.spacingLarge),
                FilledButton.icon(
                  icon: const Icon(Icons.restart_alt),
                  label: const Text(StringConstants.tryAgain),
                  style: FilledButton.styleFrom(
                    minimumSize: const Size(
                      160.0,
                      StudyDeckConstants.actionButtonHeight,
                    ),
                  ),
                  onPressed: onRestart,
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
