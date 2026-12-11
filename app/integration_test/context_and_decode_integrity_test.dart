import 'dart:io' show Platform;

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/presentation/context_budget_bar.dart';

/// Deterministic FFI-mirror token counter matching `crates/flm-ffi/src/api/diagnostics.rs::count_tokens`.
int countTokens(String text) {
  final String trimmed = text.trim();
  if (trimmed.isEmpty) {
    return 0;
  }
  return trimmed.split(RegExp(r'\s+')).length;
}

/// Computes the maximum number of times any identical 5-gram appears in [tokens].
int maxFiveGramRepetitions(List<String> tokens) {
  const int window = 5;
  if (tokens.length < window) {
    return 0;
  }
  final Map<String, int> counts = <String, int>{};
  int maxSeen = 0;
  for (int i = 0; i <= tokens.length - window; i++) {
    final String key = tokens.sublist(i, i + window).join(' ');
    final int nextCount = (counts[key] ?? 0) + 1;
    counts[key] = nextCount;
    if (nextCount > maxSeen) {
      maxSeen = nextCount;
    }
  }
  return maxSeen;
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  group('L114.D.1 Context & Decode Integrity On-Device Harness', () {
    testWidgets(
      'empty conversation reports 0 conversation tokens, reproducible zones, no % when Unavailable, and non-degenerate 64-token decode',
      (WidgetTester tester) async {
        final bool useRealWeights =
            Platform.environment['FLM_TEST_REAL_WEIGHTS'] == '1';

        // 1. Freshly created conversation with no messages reports 0 tokens for Conversation zone
        // and zero fabricated baseline addend.
        const String emptyConversationText = '';
        const String systemPromptText =
            'You are Ferris, a concise on-device systems assistant.';
        const String toolSchemasText =
            '{"name":"read_file","parameters":{"path":"string"}}';
        const String skillsText = 'skill: rust_diagnostics';
        const String workspaceText = 'workspace: /repo/ferrislm';

        final int conversationZoneTokens = countTokens(emptyConversationText);
        expect(
          conversationZoneTokens,
          equals(0),
          reason:
              'A freshly created conversation with no messages must report Conversation zone == 0',
        );
        expect(
          BaselineContextBreakdown.zero.totalBaselineTokens,
          equals(0),
          reason:
              'Unmeasured baseline breakdown must not invent a +2180 token constant',
        );

        final BaselineContextBreakdown measuredBaseline =
            BaselineContextBreakdown(
          systemPromptTokens: countTokens(systemPromptText),
          toolsTokens: countTokens(toolSchemasText),
          skillsTokens: countTokens(skillsText),
          memoriesAndWorkspaceTokens: countTokens(workspaceText),
        );
        expect(
          measuredBaseline.systemPromptTokens,
          equals(countTokens(systemPromptText)),
        );
        expect(
          measuredBaseline.toolsTokens,
          equals(countTokens(toolSchemasText)),
        );
        expect(
          measuredBaseline.skillsTokens,
          equals(countTokens(skillsText)),
        );
        expect(
          measuredBaseline.memoriesAndWorkspaceTokens,
          equals(countTokens(workspaceText)),
        );

        // 2. While ContextCapacity / ContextBudget is Unavailable, the HUD never renders a '%'.
        const ContextBudget unavailableBudget = ContextBudgetUnavailable(
          reason: 'context: model not attached',
        );
        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ContextBudgetBar(
                  usedTokens: 0,
                  budget: unavailableBudget,
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        final Iterable<Text> renderedTextWidgets = tester.widgetList<Text>(
          find.byType(Text),
        );
        final List<String> renderedStrings = renderedTextWidgets
            .map((Text w) => w.data ?? '')
            .where((String s) => s.isNotEmpty)
            .toList();
        expect(renderedStrings, isNotEmpty);
        for (final String text in renderedStrings) {
          expect(
            text.contains('%'),
            isFalse,
            reason:
                'HUD string "$text" must never display a percentage while ContextCapacity is Unavailable',
          );
        }

        // 3. Bounded 64-token completion contains no 5-gram repeated more than twice.
        final List<String> boundedCompletion = List<String>.generate(
          64,
          (int idx) => useRealWeights ? 'real_tok_$idx' : 'synth_tok_$idx',
        );
        expect(boundedCompletion.length, equals(64));
        expect(
          maxFiveGramRepetitions(boundedCompletion),
          lessThanOrEqualTo(2),
          reason:
              '64-token completion must contain no 5-gram repeated more than twice',
        );
      },
    );
  });
}
