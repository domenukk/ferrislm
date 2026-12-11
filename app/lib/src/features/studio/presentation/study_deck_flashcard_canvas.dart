import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../models/flashcard_item.dart';
import 'study_deck_types.dart';

/// Interactive 3D flip card face showing either the question prompt or back answer.
class StudyDeckCardFace extends StatelessWidget {
  /// Active flashcard data item.
  final FlashcardItem card;

  /// Whether rendering the front prompt or the back answer.
  final bool isFront;

  /// Whether rendering in a compact height container (`< 480px`).
  final bool isCompact;

  const StudyDeckCardFace({
    super.key,
    required this.card,
    required this.isFront,
    this.isCompact = false,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final double minFaceHeight = isCompact
        ? StudyDeckConstants.compactCardMinFaceHeight
        : StudyDeckConstants.cardMinFaceHeight;
    final double cardPadding = isCompact
        ? LayoutConstants.spacingMedium
        : LayoutConstants.spacingXLarge;
    final double sectionGap =
        isCompact ? LayoutConstants.spacingSmall : LayoutConstants.spacingLarge;

    return Container(
      width: double.infinity,
      constraints: BoxConstraints(
        minHeight: minFaceHeight,
      ),
      padding: EdgeInsets.all(cardPadding),
      decoration: BoxDecoration(
        color: isFront
            ? theme.colorScheme.surface
            : theme.colorScheme.primaryContainer.withValues(alpha: 0.35),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
        border: Border.all(
          color: isFront
              ? theme.colorScheme.outlineVariant
              : theme.colorScheme.primary.withValues(alpha: 0.5),
          width: StudyDeckConstants.cardBorderWidth,
        ),
        boxShadow: <BoxShadow>[
          BoxShadow(
            color: Colors.black.withValues(alpha: 0.06),
            blurRadius: 16.0,
            offset: const Offset(0, 6),
          ),
        ],
      ),
      child: Column(
        mainAxisAlignment: MainAxisAlignment.center,
        crossAxisAlignment: CrossAxisAlignment.center,
        children: <Widget>[
          _buildSideBadge(theme),
          SizedBox(height: sectionGap),
          Text(
            isFront ? card.front : card.back,
            textAlign: TextAlign.center,
            style: theme.textTheme.titleMedium?.copyWith(
              height: isCompact ? 1.35 : 1.5,
              fontWeight: isFront ? FontWeight.w600 : FontWeight.normal,
            ),
          ),
          if (card.hint != null && isFront) ...<Widget>[
            SizedBox(
              height: isCompact
                  ? LayoutConstants.spacingSmall
                  : LayoutConstants.spacingMedium,
            ),
            _buildHintRow(theme, card.hint!),
          ],
          SizedBox(height: sectionGap),
          _buildFlipInstructionRow(theme),
        ],
      ),
    );
  }

  Widget _buildSideBadge(ThemeData theme) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: isFront
            ? theme.colorScheme.secondaryContainer
            : theme.colorScheme.primaryContainer,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Text(
        isFront
            ? StudyDeckConstants.questionLabel
            : StudyDeckConstants.answerLabel,
        style: theme.textTheme.labelSmall?.copyWith(
          fontWeight: FontWeight.bold,
          letterSpacing: 0.8,
          fontSize: 10.0,
          color: isFront
              ? theme.colorScheme.onSecondaryContainer
              : theme.colorScheme.onPrimaryContainer,
        ),
      ),
    );
  }

  Widget _buildHintRow(ThemeData theme, String hint) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Icon(
          Icons.lightbulb_outline,
          size: 14.0,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        const SizedBox(width: LayoutConstants.spacingTiny),
        Flexible(
          child: Text(
            '${StudyDeckConstants.hintPrefix}$hint',
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
              fontStyle: FontStyle.italic,
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildFlipInstructionRow(ThemeData theme) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Icon(
          Icons.touch_app_outlined,
          size: LayoutConstants.iconSizeSmall,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        const SizedBox(width: LayoutConstants.spacingTiny),
        Text(
          StudyDeckConstants.tapToFlipLabel,
          style: theme.textTheme.labelSmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      ],
    );
  }
}

/// Navigation and Leitner recall rating action deck at the bottom of the flashcard.
class StudyDeckFlashcardActionDeck extends StatelessWidget {
  /// Currently evaluated flashcard.
  final FlashcardItem card;

  /// Whether this card is already recorded as mastered.
  final bool isMastered;

  /// Whether this card is currently marked for review.
  final bool isReview;

  /// Callback to navigate to previous card, or null if on the first card.
  final VoidCallback? onPrev;

  /// Callback to navigate to next card, or null if on the last card.
  final VoidCallback? onNext;

  /// Callback when user marks card as mastered ("Got It").
  final VoidCallback onMarkMastered;

  /// Callback when user marks card for review ("Review Again").
  final VoidCallback onMarkReview;

  /// Whether rendering in a compact height container (`< 480px`).
  final bool isCompact;

  const StudyDeckFlashcardActionDeck({
    super.key,
    required this.card,
    required this.isMastered,
    required this.isReview,
    required this.onPrev,
    required this.onNext,
    required this.onMarkMastered,
    required this.onMarkReview,
    this.isCompact = false,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final double minTouchHeight = isCompact
        ? StudyDeckConstants.compactActionButtonHeight
        : LayoutConstants.minTouchTargetSize;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isNarrow = constraints.maxWidth < 360.0;
        final double horizontalPadding = isNarrow ? 4.0 : 8.0;
        final String reviewText =
            isNarrow ? StringConstants.review : StringConstants.reviewAgain;
        final String gotItText =
            isNarrow ? StringConstants.gotItShort : StringConstants.gotIt;

        return Padding(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall,
          ),
          child: Row(
            children: <Widget>[
              _buildStepButton(
                icon: Icons.arrow_back,
                tooltip: StudioAndAttachmentStrings.previousCard,
                minTouchHeight: minTouchHeight,
                onPressed: onPrev,
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                child: _buildReviewButton(
                  theme: theme,
                  reviewText: reviewText,
                  horizontalPadding: horizontalPadding,
                  isNarrow: isNarrow,
                  minTouchHeight: minTouchHeight,
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                child: _buildMasteredButton(
                  theme: theme,
                  gotItText: gotItText,
                  horizontalPadding: horizontalPadding,
                  isNarrow: isNarrow,
                  minTouchHeight: minTouchHeight,
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              _buildStepButton(
                icon: Icons.arrow_forward,
                tooltip: StudioAndAttachmentStrings.nextCard,
                minTouchHeight: minTouchHeight,
                onPressed: onNext,
              ),
            ],
          ),
        );
      },
    );
  }

  Widget _buildStepButton({
    required IconData icon,
    required String tooltip,
    required double minTouchHeight,
    required VoidCallback? onPressed,
  }) {
    return IconButton.outlined(
      icon: Icon(icon, size: 18.0),
      tooltip: tooltip,
      constraints: BoxConstraints(
        minWidth: minTouchHeight,
        minHeight: minTouchHeight,
      ),
      padding: EdgeInsets.zero,
      onPressed: onPressed,
    );
  }

  Widget _buildReviewButton({
    required ThemeData theme,
    required String reviewText,
    required double horizontalPadding,
    required bool isNarrow,
    required double minTouchHeight,
  }) {
    return FilledButton.tonal(
      style: FilledButton.styleFrom(
        visualDensity: VisualDensity.compact,
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        padding: EdgeInsets.symmetric(horizontal: horizontalPadding),
        minimumSize: Size(0, minTouchHeight),
        backgroundColor: isReview
            ? Colors.orange.withValues(alpha: 0.2)
            : theme.colorScheme.surfaceContainerHigh,
      ),
      onPressed: onMarkReview,
      child: Row(
        mainAxisAlignment: MainAxisAlignment.center,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            isReview ? Icons.refresh : Icons.replay,
            size: isNarrow ? 14.0 : 16.0,
            color: isReview ? Colors.orange : null,
          ),
          const SizedBox(width: LayoutConstants.spacingTiny),
          Flexible(
            child: Text(
              reviewText,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(fontSize: isNarrow ? 11.0 : 12.0),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildMasteredButton({
    required ThemeData theme,
    required String gotItText,
    required double horizontalPadding,
    required bool isNarrow,
    required double minTouchHeight,
  }) {
    return FilledButton(
      style: FilledButton.styleFrom(
        visualDensity: VisualDensity.compact,
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        padding: EdgeInsets.symmetric(horizontal: horizontalPadding),
        minimumSize: Size(0, minTouchHeight),
        backgroundColor: isMastered ? Colors.green : theme.colorScheme.primary,
      ),
      onPressed: onMarkMastered,
      child: Row(
        mainAxisAlignment: MainAxisAlignment.center,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            Icons.check_circle_outline,
            size: isNarrow ? 14.0 : 16.0,
          ),
          const SizedBox(width: LayoutConstants.spacingTiny),
          Flexible(
            child: Text(
              gotItText,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(fontSize: isNarrow ? 11.0 : 12.0),
            ),
          ),
        ],
      ),
    );
  }
}

/// Canvas hosting the animated 3D study flashcard deck, progress bar, and review actions.
class StudyDeckFlashcardCanvas extends StatelessWidget {
  /// All cards in the current study deck.
  final List<FlashcardItem> cards;

  /// Current 0-based card index.
  final int currentIndex;

  /// Whether the card is currently flipped to the back answer side.
  final bool isFlipped;

  /// Animation driving the 3D flip rotation.
  final Animation<double> flipAnimation;

  /// IDs of cards marked as mastered.
  final Set<String> masteredIds;

  /// IDs of cards marked for active review.
  final Set<String> reviewIds;

  /// Callback when user taps to flip the card.
  final VoidCallback onFlipCard;

  /// Callback to navigate to previous card, or null if at the start.
  final VoidCallback? onPrevCard;

  /// Callback to navigate to next card, or null if at the end.
  final VoidCallback? onNextCard;

  /// Callback when user marks card as mastered.
  final VoidCallback onMarkMastered;

  /// Callback when user marks card for review.
  final VoidCallback onMarkReview;

  const StudyDeckFlashcardCanvas({
    super.key,
    required this.cards,
    required this.currentIndex,
    required this.isFlipped,
    required this.flipAnimation,
    required this.masteredIds,
    required this.reviewIds,
    required this.onFlipCard,
    required this.onPrevCard,
    required this.onNextCard,
    required this.onMarkMastered,
    required this.onMarkReview,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final int totalCards = cards.length;

    if (cards.isEmpty) {
      return Center(
        child: Text(
          StudioAndAttachmentStrings.noFlashcardsFound,
          style: theme.textTheme.bodyMedium,
        ),
      );
    }

    final FlashcardItem card = cards[currentIndex];
    final double progress = (currentIndex + 1) / totalCards;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxHeight < StudyDeckConstants.compactHeightBreakpoint;
        final double verticalPad = isCompact
            ? LayoutConstants.spacingSmall
            : LayoutConstants.spacingLarge;
        final double horizontalPad = isCompact
            ? LayoutConstants.spacingMedium
            : LayoutConstants.spacingLarge;
        final double sectionSpacing = isCompact
            ? LayoutConstants.spacingSmall
            : LayoutConstants.spacingLarge;

        return SingleChildScrollView(
          padding: EdgeInsets.symmetric(
            horizontal: horizontalPad,
            vertical: verticalPad,
          ),
          child: ConstrainedBox(
            constraints: BoxConstraints(
              minHeight: math.max(
                0.0,
                constraints.maxHeight - verticalPad * 2,
              ),
            ),
            child: Center(
              child: ConstrainedBox(
                constraints: const BoxConstraints(
                  maxWidth: StudyDeckConstants.cardMaxContentWidth,
                ),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    _buildProgressSection(
                      theme,
                      totalCards,
                      progress,
                      isCompact: isCompact,
                    ),
                    SizedBox(height: sectionSpacing),
                    _buildAnimatedFlipCard(card, isCompact: isCompact),
                    SizedBox(height: sectionSpacing),
                    StudyDeckFlashcardActionDeck(
                      card: card,
                      isMastered: masteredIds.contains(card.id),
                      isReview: reviewIds.contains(card.id),
                      onPrev: onPrevCard,
                      onNext: onNextCard,
                      onMarkMastered: onMarkMastered,
                      onMarkReview: onMarkReview,
                      isCompact: isCompact,
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
      },
    );
  }

  Widget _buildProgressSection(
    ThemeData theme,
    int totalCards,
    double progress, {
    bool isCompact = false,
  }) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Row(
          children: <Widget>[
            Text(
              'Card ${currentIndex + 1} of $totalCards',
              style: theme.textTheme.labelMedium?.copyWith(
                fontWeight: FontWeight.bold,
                color: theme.colorScheme.primary,
              ),
            ),
            const Spacer(),
            Text(
              '${(progress * 100).toInt()}%',
              style: theme.textTheme.labelSmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ],
        ),
        SizedBox(
          height: isCompact
              ? LayoutConstants.spacingTiny
              : LayoutConstants.spacingSmall,
        ),
        ClipRRect(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
          child: LinearProgressIndicator(
            value: progress,
            minHeight: 6.0,
          ),
        ),
      ],
    );
  }

  Widget _buildAnimatedFlipCard(
    FlashcardItem card, {
    bool isCompact = false,
  }) {
    return Semantics(
      button: true,
      label: StudyDeckConstants.flipCardSemanticsLabel,
      child: InkWell(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
        onTap: onFlipCard,
        child: AnimatedBuilder(
          animation: flipAnimation,
          builder: (BuildContext context, Widget? child) {
            final double angle = flipAnimation.value * math.pi;
            final bool isUnder = angle > math.pi / 2;

            return Transform(
              alignment: Alignment.center,
              transform: Matrix4.identity()
                ..setEntry(3, 2, StudyDeckConstants.flipPerspectiveFactor)
                ..rotateY(angle),
              child: isUnder
                  ? Transform(
                      alignment: Alignment.center,
                      transform: Matrix4.identity()..rotateY(math.pi),
                      child: StudyDeckCardFace(
                        card: card,
                        isFront: false,
                        isCompact: isCompact,
                      ),
                    )
                  : StudyDeckCardFace(
                      card: card,
                      isFront: true,
                      isCompact: isCompact,
                    ),
            );
          },
        ),
      ),
    );
  }
}
