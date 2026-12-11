import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/rust/api/dto.dart';

import '../assertions/checkpoint_assertions.dart';
import '../assertions/nerd_stats_assertions.dart';
import '../models/checkpoint_model.dart';

/// Outcome record of a checkpoint behavioral evaluation.
class CheckpointEvaluation {
  final List<String> passedAssertions;
  final List<String> errors;

  const CheckpointEvaluation({
    required this.passedAssertions,
    required this.errors,
  });

  bool get isClean => errors.isEmpty;
}

/// Evaluates behavioural expectations configured on a [ScenarioCheckpoint].
abstract final class CheckpointEvaluator {
  /// Asserts all specified conditions and collects outcomes.
  static CheckpointEvaluation evaluate(
    WidgetTester tester,
    ScenarioCheckpoint checkpoint,
    ExecutionPath executionPath,
  ) {
    final passed = <String>[];
    final errors = <String>[];

    void runCheck(String description, void Function() check) {
      try {
        check();
        passed.add(description);
      } catch (e) {
        errors.add('$description: $e');
      }
    }

    if (checkpoint.expectedText != null) {
      runCheck(
        'Streamed text contains "${checkpoint.expectedText}"',
        () => CheckpointAssertions.assertStreamedTextMatches(
          tester,
          checkpoint.expectedText!,
        ),
      );
    }

    if (checkpoint.expectedToolState != null) {
      runCheck(
        'Tool card state is "${checkpoint.expectedToolState}"',
        () => CheckpointAssertions.assertToolCardState(
          tester,
          toolName: checkpoint.actionParameter ?? '',
          expectedLifecycle: checkpoint.expectedToolState,
        ),
      );
    }

    if (checkpoint.expectedSiblingCount != null) {
      final cur = (checkpoint.expectedActiveSiblingIndex ?? 0) + 1;
      runCheck(
        'Sibling indicator is ‹ $cur/${checkpoint.expectedSiblingCount} ›',
        () => CheckpointAssertions.assertSiblingIndicator(
          tester,
          current: cur,
          total: checkpoint.expectedSiblingCount!,
        ),
      );
    }

    if (checkpoint.expectReasoningExpanded == true) {
      runCheck(
        'Reasoning card is expanded by default',
        () => CheckpointAssertions.assertReasoningCardExpanded(tester),
      );
    }

    if (checkpoint.expectExecutionBanner != null) {
      runCheck(
        'Execution path banner matches $executionPath',
        () => CheckpointAssertions.assertExecutionPathBanner(
          tester,
          executionPath: executionPath,
        ),
      );
    }

    if (checkpoint.expectApprovalPrompt == true) {
      runCheck(
        'Tool approval bar is visible',
        () => CheckpointAssertions.assertApprovalPromptVisible(tester),
      );
    }

    if (checkpoint.expectErrorMessage != null) {
      runCheck(
        'Error banner displays "${checkpoint.expectErrorMessage}"',
        () => CheckpointAssertions.assertErrorMessageRendered(
          tester,
          checkpoint.expectErrorMessage!,
        ),
      );
    }

    if (checkpoint.expectBlockedNerdStatsBadge == true) {
      runCheck(
        'Blocked nerd stats render honest badge',
        () => NerdStatsAssertions.assertBlockedMetricsHonest(tester),
      );
    }

    return CheckpointEvaluation(passedAssertions: passed, errors: errors);
  }
}
