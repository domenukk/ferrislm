import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../providers/chat_decision_queue.dart';

/// Immutable view-model representing an open interactive question (`qst_<hex>`)
/// from `AgentActivitySnapshot.open_questions` (`TODO L72.E.6`, `L107.B.1`).
class OpenQuestionViewModel {
  const OpenQuestionViewModel({
    required this.questionId,
    required this.question,
    required this.options,
    this.allowMultiple = false,
    this.contextWhy,
    this.questions = const <QuestionStepSpec>[],
    this.optionSpecs = const <QuestionOptionItem>[],
  });

  /// Compact question handle (`qst_<hex>`).
  final String questionId;

  /// Question text presented to the user.
  final String question;

  /// Selectable option labels.
  final List<String> options;

  /// True if checkboxes (multi-select) should be rendered instead of radio options.
  final bool allowMultiple;

  /// Optional context explaining why this question is needed.
  final String? contextWhy;

  /// Ordered multi-question batch specifications (`L107.B.1`).
  final List<QuestionStepSpec> questions;

  /// Rich option specifications with `(Recommended)` badge and descriptions (`L107.B.1`).
  final List<QuestionOptionItem> optionSpecs;

  /// Returns normalized [`QuestionStepSpec`] steps (`questions` if non-empty, otherwise a single step built from `question` + `options`).
  List<QuestionStepSpec> get normalizedSteps {
    if (questions.isNotEmpty) {
      return questions;
    }
    final resolvedOptions = optionSpecs.isNotEmpty
        ? optionSpecs
        : options
            .map(QuestionOptionItem.fromLabelString)
            .toList(growable: false);
    return <QuestionStepSpec>[
      QuestionStepSpec(
        id: 'q1',
        question: question,
        options: resolvedOptions,
        allowMultiple: allowMultiple,
        allowWriteIn: true,
        contextWhy: contextWhy,
      ),
    ];
  }
}

/// Callback invoked when a user resolves an `OpenQuestionCard` (`L72.E.6`, `L107.B.1`).
typedef OpenQuestionResolvedCallback = void Function(
  String questionId,
  List<String> selectedOptions,
  String? writeInText,
  bool skipped,
);

/// Callback invoked with the full structured [`UserQuestionAnswerPayload`] (`L107.B.1`).
typedef OpenQuestionStructuredResolvedCallback = void Function(
  UserQuestionAnswerPayload answer,
);

/// Interactive single- and multi-question stepper card rendered inside `ComposerActionDeck` (`L72.E.6`, `L107.B.1`).
class OpenQuestionCard extends StatefulWidget {
  const OpenQuestionCard({
    super.key,
    required this.question,
    required this.onResolved,
    this.onStructuredResolved,
  });

  final OpenQuestionViewModel question;
  final OpenQuestionResolvedCallback onResolved;
  final OpenQuestionStructuredResolvedCallback? onStructuredResolved;

  @override
  State<OpenQuestionCard> createState() => _OpenQuestionCardState();
}

class _OpenQuestionCardState extends State<OpenQuestionCard> {
  int _activeStepIndex = 0;
  final Map<String, Set<String>> _selectedByStep = <String, Set<String>>{};
  final Map<String, TextEditingController> _writeInControllers =
      <String, TextEditingController>{};

  @override
  void dispose() {
    for (final c in _writeInControllers.values) {
      c.dispose();
    }
    super.dispose();
  }

  TextEditingController _controllerForStep(String stepId) {
    return _writeInControllers.putIfAbsent(stepId, TextEditingController.new);
  }

  Set<String> _selectionsForStep(String stepId) {
    return _selectedByStep.putIfAbsent(stepId, () => <String>{});
  }

  void _toggleOption(QuestionStepSpec step, String optionLabel) {
    setState(() {
      final sel = _selectionsForStep(step.id);
      if (step.allowMultiple) {
        if (sel.contains(optionLabel)) {
          sel.remove(optionLabel);
        } else {
          sel.add(optionLabel);
        }
      } else {
        sel
          ..clear()
          ..add(optionLabel);
      }
    });
  }

  void _submit({required bool skipped}) {
    final steps = widget.question.normalizedSteps;
    final allSelected = <String>[];
    final writeInParts = <String>[];
    final perQuestion = <PerQuestionAnswerPayload>[];

    for (final step in steps) {
      final stepSelected = skipped
          ? const <String>[]
          : _selectionsForStep(step.id).toList(growable: false);
      final rawWriteIn = skipped ? '' : _controllerForStep(step.id).text.trim();
      final stepWriteIn = rawWriteIn.isEmpty ? null : rawWriteIn;
      allSelected.addAll(stepSelected);
      if (stepWriteIn != null) {
        writeInParts.add(stepWriteIn);
      }
      perQuestion.add(
        PerQuestionAnswerPayload(
          id: step.id,
          selectedOptions: stepSelected,
          writeInText: stepWriteIn,
          skipped: skipped,
        ),
      );
    }

    final combinedWriteIn =
        writeInParts.isEmpty ? null : writeInParts.join(' | ');
    final structured = UserQuestionAnswerPayload(
      questionId: widget.question.questionId,
      selectedOptions: allSelected,
      writeInText: combinedWriteIn,
      skipped: skipped,
      perQuestionAnswers: perQuestion,
    );

    if (widget.onStructuredResolved != null) {
      widget.onStructuredResolved!(structured);
    }
    widget.onResolved(
      widget.question.questionId,
      allSelected,
      combinedWriteIn,
      skipped,
    );
  }

  @override
  Widget build(BuildContext context) {
    final String qid = widget.question.questionId;
    final steps = widget.question.normalizedSteps;
    final safeStepIdx = _activeStepIndex.clamp(0, steps.length - 1);
    final currentStep = steps[safeStepIdx];
    final currentSelections = _selectionsForStep(currentStep.id);
    final orderedOptions = currentStep.orderedOptions;

    return Card(
      key: Key(
          '${ComposerAndCardActionConstants.openQuestionCardKeyPrefix}$qid'),
      margin: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingTiny,
        horizontal: LayoutConstants.spacingSmall,
      ),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            if (steps.length > 1) ...<Widget>[
              _buildStepSelectorRow(qid, steps, safeStepIdx),
              const SizedBox(height: LayoutConstants.spacingSmall),
            ],
            Text(
              currentStep.question,
              style: Theme.of(context).textTheme.titleMedium,
            ),
            if (currentStep.contextWhy != null &&
                currentStep.contextWhy!.isNotEmpty) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingTiny),
              Text(
                currentStep.contextWhy!,
                style: Theme.of(context).textTheme.bodySmall,
              ),
            ],
            const SizedBox(height: LayoutConstants.spacingSmall),
            for (final QuestionOptionItem opt in orderedOptions)
              _buildOptionRow(
                context,
                qid,
                currentStep,
                currentSelections,
                opt,
              ),
            if (currentStep.allowWriteIn) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              TextField(
                key: Key(
                    '${ComposerAndCardActionConstants.openQuestionWriteInPrefix}$qid'),
                controller: _controllerForStep(currentStep.id),
                decoration: const InputDecoration(
                  labelText: ComposerAndCardActionConstants.writeInLabelText,
                  isDense: true,
                ),
              ),
            ],
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildActionButtonsBar(qid, steps, safeStepIdx),
          ],
        ),
      ),
    );
  }

  Widget _buildStepSelectorRow(
    String qid,
    List<QuestionStepSpec> steps,
    int safeStepIdx,
  ) {
    return SingleChildScrollView(
      scrollDirection: Axis.horizontal,
      child: Row(
        children: <Widget>[
          for (var i = 0; i < steps.length; i++)
            Padding(
              padding: const EdgeInsets.only(
                right: LayoutConstants.spacingFine,
              ),
              child: ChoiceChip(
                key: Key(
                  '${ComposerAndCardActionConstants.openQuestionStepTabPrefix}${qid}_$i',
                ),
                label: Text(steps[i].header ?? '${i + 1}. ${steps[i].id}'),
                selected: i == safeStepIdx,
                onSelected: (_) => setState(() => _activeStepIndex = i),
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildOptionRow(
    BuildContext context,
    String qid,
    QuestionStepSpec currentStep,
    Set<String> currentSelections,
    QuestionOptionItem opt,
  ) {
    final bool isSelected = currentSelections.contains(opt.label);
    return Semantics(
      button: true,
      checked: isSelected,
      inMutuallyExclusiveGroup: !currentStep.allowMultiple,
      child: InkWell(
        key: Key(
          '${ComposerAndCardActionConstants.openQuestionOptionPrefix}${qid}_${opt.label}',
        ),
        onTap: () => _toggleOption(currentStep, opt.label),
        child: ConstrainedBox(
          constraints: const BoxConstraints(
            minHeight: LayoutConstants.minTouchTargetSize,
          ),
          child: Padding(
            padding: const EdgeInsets.symmetric(
              vertical: LayoutConstants.spacingTiny,
              horizontal: LayoutConstants.spacingMicro,
            ),
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Icon(
                  currentStep.allowMultiple
                      ? (isSelected
                          ? Icons.check_box
                          : Icons.check_box_outline_blank)
                      : (isSelected
                          ? Icons.radio_button_checked
                          : Icons.radio_button_unchecked),
                  size: LayoutConstants.iconSizeMedium,
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: <Widget>[
                      Row(
                        children: <Widget>[
                          Flexible(child: Text(opt.label)),
                          if (opt.isRecommended) ...<Widget>[
                            const SizedBox(width: LayoutConstants.spacingFine),
                            Container(
                              padding: const EdgeInsets.symmetric(
                                horizontal: LayoutConstants.spacingFine,
                                vertical: LayoutConstants.spacingMicro,
                              ),
                              decoration: BoxDecoration(
                                color: Theme.of(context)
                                    .colorScheme
                                    .primaryContainer,
                                borderRadius: BorderRadius.circular(
                                  LayoutConstants.radiusSmall,
                                ),
                              ),
                              child: Text(
                                ComposerAndCardActionConstants.recommendedBadge,
                                style: Theme.of(context).textTheme.labelSmall,
                              ),
                            ),
                          ],
                        ],
                      ),
                      if (opt.description != null &&
                          opt.description!.isNotEmpty)
                        Text(
                          opt.description!,
                          style: Theme.of(context).textTheme.bodySmall,
                        ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildActionButtonsBar(
    String qid,
    List<QuestionStepSpec> steps,
    int safeStepIdx,
  ) {
    final minBtnSize = const Size(
      LayoutConstants.minTouchTargetSize,
      LayoutConstants.buttonHeightTouch,
    );
    return Align(
      alignment: Alignment.centerRight,
      child: Wrap(
        alignment: WrapAlignment.end,
        crossAxisAlignment: WrapCrossAlignment.center,
        spacing: LayoutConstants.spacingSmall,
        runSpacing: LayoutConstants.spacingTiny,
        children: <Widget>[
          if (steps.length > 1 && safeStepIdx > 0)
            TextButton(
              key: Key(
                  '${ComposerAndCardActionConstants.openQuestionPrevStepPrefix}$qid'),
              style: TextButton.styleFrom(minimumSize: minBtnSize),
              onPressed: () =>
                  setState(() => _activeStepIndex = safeStepIdx - 1),
              child: const Text(ComposerAndCardActionConstants.backAction),
            ),
          if (steps.length > 1 && safeStepIdx < steps.length - 1)
            TextButton(
              key: Key(
                  '${ComposerAndCardActionConstants.openQuestionNextStepPrefix}$qid'),
              style: TextButton.styleFrom(minimumSize: minBtnSize),
              onPressed: () =>
                  setState(() => _activeStepIndex = safeStepIdx + 1),
              child: const Text(ComposerAndCardActionConstants.nextStepAction),
            ),
          TextButton(
            key: Key(
                '${ComposerAndCardActionConstants.openQuestionSkipPrefix}$qid'),
            style: TextButton.styleFrom(minimumSize: minBtnSize),
            onPressed: () => _submit(skipped: true),
            child: const Text(StringConstants.questionSkipButton),
          ),
          FilledButton(
            key: Key(
                '${ComposerAndCardActionConstants.openQuestionSubmitPrefix}$qid'),
            style: FilledButton.styleFrom(minimumSize: minBtnSize),
            onPressed: () => _submit(skipped: false),
            child: const Text(StringConstants.questionSubmitButton),
          ),
        ],
      ),
    );
  }
}
