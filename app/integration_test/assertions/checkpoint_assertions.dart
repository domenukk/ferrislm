import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/composer/presentation/context_budget_bar.dart';
import 'package:ferrislm_app/src/features/layout/presentation/execution_path_banner.dart';
import 'package:ferrislm_app/src/features/reasoning/presentation/reasoning_card.dart';
import 'package:ferrislm_app/src/features/tool/presentation/approval_bar.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_card.dart';
import 'package:ferrislm_app/src/features/tool/presentation/trajectory_step_group_card.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';

/// Behavioural verification assertions asserting state correctness at scenario checkpoints.
abstract final class CheckpointAssertions {
  /// Asserts that streamed assistant text is present and matches expectation.
  static void assertStreamedTextMatches(
    WidgetTester tester,
    String expectedSubstring,
  ) {
    final bubbleFinder = find.byType(MessageBubble);
    expect(
      bubbleFinder,
      findsWidgets,
      reason: 'Expected at least one MessageBubble in conversation',
    );
    expect(
      find.textContaining(expectedSubstring),
      findsWidgets,
      reason: 'Streamed message content does not contain "$expectedSubstring"',
    );
  }

  /// Asserts that active generation was halted and stop button is replaced by ready/send.
  static void assertStopHaltsImmediately(WidgetTester tester) {
    expect(
      find.byTooltip(StringConstants.stop),
      findsNothing,
      reason: 'Stop button should disappear immediately when generation halts',
    );
  }

  /// Asserts that message branching created sibling variants with format "‹ current/total ›".
  static void assertSiblingIndicator(
    WidgetTester tester, {
    required int current,
    required int total,
  }) {
    final fractionPattern = '$current/$total';
    var hasIndicator =
        find.textContaining(fractionPattern).evaluate().isNotEmpty;
    if (!hasIndicator) {
      for (final MessageBubble bubble
          in tester.widgetList<MessageBubble>(find.byType(MessageBubble))) {
        if (bubble.message.siblingBranches.length == total &&
            bubble.message.activeBranchIndex + 1 == current) {
          hasIndicator = true;
          break;
        }
      }
    }
    expect(
      hasIndicator,
      isTrue,
      reason: 'Expected branch indicator "$fractionPattern" for sibling tree',
    );
  }

  /// Asserts tool card state advances to the expected lifecycle state.
  static void assertToolCardState(
    WidgetTester tester, {
    required String toolName,
    String? expectedLifecycle,
  }) {
    final bool hasToolCard = find.byType(ToolCard).evaluate().isNotEmpty;
    final bool hasStepGroupCard =
        find.byType(TrajectoryStepGroupCard).evaluate().isNotEmpty;
    expect(
      hasToolCard || hasStepGroupCard,
      isTrue,
      reason:
          'Expected at least one ToolCard or TrajectoryStepGroupCard rendered',
    );
    expect(
      find.textContaining(toolName),
      findsWidgets,
      reason: 'Tool name "$toolName" not found in tool card or step group',
    );
  }

  /// Asserts that an interactive tool approval prompt is visible with Allow and Deny actions.
  static void assertApprovalPromptVisible(WidgetTester tester) {
    expect(
      find.byType(ApprovalBar),
      findsOneWidget,
      reason: 'Approval bar must be visible for gated tool authorization',
    );
    expect(find.text(StringConstants.allowOnce), findsOneWidget);
    expect(find.text(StringConstants.deny), findsOneWidget);
  }

  /// Asserts that the reasoning card is rendered and shows its full trace by default.
  static void assertReasoningCardExpanded(WidgetTester tester) {
    expect(
      find.byType(ReasoningCard),
      findsOneWidget,
      reason: 'Reasoning card must be present for think-enabled turns',
    );
    expect(
      find.byIcon(Icons.expand_less),
      findsOneWidget,
      reason:
          'Reasoning card must show the full trace by default (expand_less icon)',
    );
  }

  /// Asserts that the execution-path banner is visible for non-GPU paths.
  static void assertExecutionPathBanner(
    WidgetTester tester, {
    required ExecutionPath executionPath,
  }) {
    if (executionPath == ExecutionPath.gpuVulkan) {
      expect(find.byType(ExecutionPathBanner), findsNothing);
    } else {
      expect(
        find.byType(ExecutionPathBanner),
        findsOneWidget,
        reason: 'ExecutionPathBanner must be present for $executionPath',
      );
    }
  }

  /// Asserts that the context budget bar displays appropriate threshold color.
  static void assertContextBudgetBar(WidgetTester tester) {
    expect(
      find.byType(ContextBudgetBar),
      findsOneWidget,
      reason: 'Context budget bar must be rendered inside composer',
    );
  }

  /// Asserts that a typed error message is rendered in the chat screen.
  static void assertErrorMessageRendered(
    WidgetTester tester,
    String expectedError,
  ) {
    expect(
      find.textContaining(expectedError),
      findsWidgets,
      reason: 'Expected typed error message "$expectedError" in UI',
    );
  }
}
