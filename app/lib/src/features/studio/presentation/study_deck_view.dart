import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../models/artifact.dart';
import '../models/flashcard_item.dart';
import 'study_deck_flashcard_canvas.dart';
import 'study_deck_quiz_canvas.dart';
import 'study_deck_types.dart';

export 'study_deck_flashcard_canvas.dart';
export 'study_deck_quiz_canvas.dart';
export 'study_deck_types.dart';

/// Interactive study flashcard deck and quiz test view.
class StudyDeckView extends StatefulWidget {
  final ArtifactRecord artifact;

  const StudyDeckView({super.key, required this.artifact});

  @override
  State<StudyDeckView> createState() => _StudyDeckViewState();
}

class _StudyDeckViewState extends State<StudyDeckView>
    with SingleTickerProviderStateMixin {
  late List<FlashcardItem> _cards;
  int _currentIndex = 0;
  bool _isFlipped = false;
  late AnimationController _flipController;
  late Animation<double> _flipAnimation;

  // Deck review tracking
  final Set<String> _masteredIds = <String>{};
  final Set<String> _reviewIds = <String>{};
  final Set<int> _quizScoredIndices = <int>{};

  StudyDeckMode _deckMode = StudyDeckMode.flashcards;
  int _quizScore = 0;
  int _quizAnswered = 0;
  int? _selectedQuizOption;
  bool _showQuizFeedback = false;

  static List<FlashcardItem> _parseOrDefault(String content) {
    final List<FlashcardItem> parsed = FlashcardItem.parse(content);
    if (parsed.isNotEmpty) {
      return parsed;
    }
    return <FlashcardItem>[
      const FlashcardItem(
        id: 'card_1',
        front: 'What is the primary topic?',
        back: 'Study Deck Content',
      ),
    ];
  }

  @override
  void initState() {
    super.initState();
    _cards = _parseOrDefault(widget.artifact.currentContent);

    _flipController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 300),
    );
    _flipAnimation = Tween<double>(begin: 0.0, end: 1.0).animate(
      CurvedAnimation(parent: _flipController, curve: Curves.easeInOut),
    );
  }

  @override
  void didUpdateWidget(covariant StudyDeckView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.artifact.currentContent != widget.artifact.currentContent) {
      setState(() {
        _cards = _parseOrDefault(widget.artifact.currentContent);
        _currentIndex = 0;
        _isFlipped = false;
        _flipController.reset();
        _masteredIds.clear();
        _reviewIds.clear();
        _quizScore = 0;
        _quizAnswered = 0;
        _quizScoredIndices.clear();
        _selectedQuizOption = null;
        _showQuizFeedback = false;
      });
    }
  }

  @override
  void dispose() {
    _flipController.dispose();
    super.dispose();
  }

  void _flipCard() {
    if (_isFlipped) {
      _flipController.reverse();
    } else {
      _flipController.forward();
    }
    setState(() {
      _isFlipped = !_isFlipped;
    });
  }

  void _nextCard() {
    if (_currentIndex < _cards.length - 1) {
      setState(() {
        _currentIndex++;
        _isFlipped = false;
        _flipController.reset();
      });
    }
  }

  void _prevCard() {
    if (_currentIndex > 0) {
      setState(() {
        _currentIndex--;
        _isFlipped = false;
        _flipController.reset();
      });
    }
  }

  void _markMastered() {
    final currentCard = _cards[_currentIndex];
    setState(() {
      _masteredIds.add(currentCard.id);
      _reviewIds.remove(currentCard.id);
    });
    if (_currentIndex < _cards.length - 1) {
      _nextCard();
    }
  }

  void _markReview() {
    final currentCard = _cards[_currentIndex];
    setState(() {
      _reviewIds.add(currentCard.id);
      _masteredIds.remove(currentCard.id);
    });
    if (_currentIndex < _cards.length - 1) {
      _nextCard();
    }
  }

  void _restartDeck() {
    setState(() {
      _currentIndex = 0;
      _isFlipped = false;
      _flipController.reset();
      _masteredIds.clear();
      _reviewIds.clear();
      _quizScore = 0;
      _quizAnswered = 0;
      _quizScoredIndices.clear();
      _selectedQuizOption = null;
      _showQuizFeedback = false;
    });
  }

  void _handleQuizSelection(int optionIndex, bool isCorrect) {
    if (_showQuizFeedback) return;
    setState(() {
      _selectedQuizOption = optionIndex;
      _showQuizFeedback = true;
      if (_quizScoredIndices.add(_currentIndex)) {
        _quizAnswered++;
        if (isCorrect) {
          _quizScore++;
        }
      }
      if (isCorrect) {
        _masteredIds.add(_cards[_currentIndex].id);
        _reviewIds.remove(_cards[_currentIndex].id);
      } else {
        _reviewIds.add(_cards[_currentIndex].id);
        _masteredIds.remove(_cards[_currentIndex].id);
      }
    });
  }

  void _advanceQuiz() {
    setState(() {
      _selectedQuizOption = null;
      _showQuizFeedback = false;
      if (_currentIndex < _cards.length - 1) {
        _currentIndex++;
      } else {
        // Quiz completed — set index to cards length so canvas presents summary
        _currentIndex = _cards.length;
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final totalCards = _cards.length;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints outerConstraints) {
        final bool isCompactHeight = outerConstraints.maxHeight <
            StudyDeckConstants.compactHeightBreakpoint;
        return Material(
          color: theme.colorScheme.surface,
          child: Column(
            children: <Widget>[
              _buildModeHeader(
                theme,
                totalCards,
                isCompactHeight: isCompactHeight,
              ),
              const Divider(height: 1.0),
              Expanded(
                child: _deckMode == StudyDeckMode.flashcards
                    ? StudyDeckFlashcardCanvas(
                        cards: _cards,
                        currentIndex: _cards.isEmpty
                            ? 0
                            : _currentIndex.clamp(0, _cards.length - 1),
                        isFlipped: _isFlipped,
                        flipAnimation: _flipAnimation,
                        masteredIds: _masteredIds,
                        reviewIds: _reviewIds,
                        onFlipCard: _flipCard,
                        onPrevCard: _currentIndex > 0 ? _prevCard : null,
                        onNextCard:
                            _currentIndex < totalCards - 1 ? _nextCard : null,
                        onMarkMastered: _markMastered,
                        onMarkReview: _markReview,
                      )
                    : StudyDeckQuizCanvas(
                        cards: _cards,
                        currentIndex: _currentIndex,
                        quizScore: _quizScore,
                        quizAnswered: _quizAnswered,
                        selectedOption: _selectedQuizOption,
                        showFeedback: _showQuizFeedback,
                        onOptionSelected: _handleQuizSelection,
                        onAdvance: _advanceQuiz,
                        onRestart: _restartDeck,
                      ),
              ),
            ],
          ),
        );
      },
    );
  }

  Widget _buildModeHeader(
    ThemeData theme,
    int totalCards, {
    bool isCompactHeight = false,
  }) {
    return LayoutBuilder(
      builder: (context, constraints) {
        final isNarrow = constraints.maxWidth < 320.0;
        final countText =
            '${_masteredIds.length} Mastered · ${_reviewIds.length} Review';
        final double iconButtonSize = isCompactHeight
            ? StudyDeckConstants.compactHeaderIconButtonSize
            : StudyDeckConstants.headerIconButtonSize;

        return Container(
          padding: EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall,
            vertical: isCompactHeight
                ? LayoutConstants.spacingTiny
                : LayoutConstants.spacingSmall,
          ),
          color: theme.colorScheme.surfaceContainerLowest,
          child: Row(
            children: <Widget>[
              SegmentedButton<StudyDeckMode>(
                showSelectedIcon: false,
                segments: <ButtonSegment<StudyDeckMode>>[
                  ButtonSegment<StudyDeckMode>(
                    value: StudyDeckMode.flashcards,
                    icon: const Icon(Icons.style_outlined, size: 14.0),
                    label: isNarrow
                        ? null
                        : const Text(StudioAndAttachmentStrings.cardsView),
                    tooltip: StudioAndAttachmentStrings.cardsView,
                  ),
                  ButtonSegment<StudyDeckMode>(
                    value: StudyDeckMode.quiz,
                    icon: const Icon(Icons.quiz_outlined, size: 14.0),
                    label: isNarrow
                        ? null
                        : const Text(StudioAndAttachmentStrings.quizView),
                    tooltip: StudioAndAttachmentStrings.quizView,
                  ),
                ],
                selected: <StudyDeckMode>{_deckMode},
                onSelectionChanged: (Set<StudyDeckMode> selected) {
                  final StudyDeckMode nextMode = selected.first;
                  setState(() {
                    _deckMode = nextMode;
                    if (nextMode == StudyDeckMode.flashcards &&
                        _currentIndex >= _cards.length) {
                      _currentIndex = _cards.isEmpty ? 0 : _cards.length - 1;
                    } else if (nextMode == StudyDeckMode.quiz &&
                        _currentIndex >= _cards.length) {
                      _currentIndex = 0;
                    }
                    _isFlipped = false;
                    _flipController.reset();
                    _selectedQuizOption = null;
                    _showQuizFeedback = false;
                  });
                },
                style: const ButtonStyle(
                  visualDensity:
                      VisualDensity(horizontal: -3.0, vertical: -3.0),
                  tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                  padding: WidgetStatePropertyAll(
                    EdgeInsets.symmetric(horizontal: 6.0, vertical: 2.0),
                  ),
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                child: Align(
                  alignment: Alignment.centerRight,
                  child: Text(
                    countText,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingTiny),
              IconButton(
                icon: const Icon(
                  Icons.restart_alt,
                  size: LayoutConstants.iconSizeSmall,
                ),
                tooltip: StudioAndAttachmentStrings.restartDeck,
                constraints: BoxConstraints(
                  minWidth: iconButtonSize,
                  minHeight: iconButtonSize,
                ),
                padding: EdgeInsets.zero,
                onPressed: _restartDeck,
              ),
            ],
          ),
        );
      },
    );
  }
}
