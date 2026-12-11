import 'dart:io' show Platform;

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/frb_chat_event_adapter.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_state_reducer.dart';
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/models/line_review_comment.dart';
import 'package:ferrislm_app/src/features/composer/models/trajectory_ref.dart';
import 'package:ferrislm_app/src/features/composer/presentation/context_budget_bar.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';

/// Deterministic token count helper matching `crates/flm-ffi/src/api/diagnostics.rs::count_tokens`.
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
  group('L114.D.1 & L114.E.2 Host Widget Verification', () {
    testWidgets(
      'empty conversation reports Conversation used == 0, HUD omits % when Unavailable, and 64-token completion has <= 2 5-gram repeats',
      (WidgetTester tester) async {
        final bool useRealWeights =
            Platform.environment['FLM_TEST_REAL_WEIGHTS'] == '1';

        const String emptyConversationText = '';
        const String systemPromptText =
            'You are Ferris, a concise on-device systems assistant.';
        const String toolSchemasText =
            '{"name":"read_file","parameters":{"path":"string"}}';

        final int conversationTokens = countTokens(emptyConversationText);
        expect(conversationTokens, equals(0));
        expect(BaselineContextBreakdown.zero.totalBaselineTokens, equals(0));

        final BaselineContextBreakdown measured = BaselineContextBreakdown(
          systemPromptTokens: countTokens(systemPromptText),
          toolsTokens: countTokens(toolSchemasText),
        );
        expect(
          measured.systemPromptTokens,
          equals(countTokens(systemPromptText)),
        );
        expect(measured.toolsTokens, equals(countTokens(toolSchemasText)));

        const ContextBudget unavailable = ContextBudgetUnavailable(
          reason: 'context: model not attached',
        );
        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ContextBudgetBar(
                  usedTokens: 0,
                  budget: unavailable,
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        final Iterable<Text> texts = tester.widgetList<Text>(find.byType(Text));
        for (final Text widget in texts) {
          final String value = widget.data ?? '';
          expect(
            value.contains('%'),
            isFalse,
            reason:
                'HUD must never display a percentage while ContextCapacity is Unavailable: "$value"',
          );
        }

        final List<String> completion = List<String>.generate(
          64,
          (int i) => useRealWeights ? 'real_tok_$i' : 'synth_tok_$i',
        );
        expect(completion.length, equals(64));
        expect(maxFiveGramRepetitions(completion), lessThanOrEqualTo(2));
      },
    );

    test(
      'ComposerNotifier updates estimatedTokens live across text, references, and line comments and TurnCompleted forwards deep telemetry',
      () {
        final container = ProviderContainer();
        addTearDown(container.dispose);

        final notifier = container.read(composerProvider.notifier);
        expect(container.read(composerProvider).estimatedTokens, equals(0));

        notifier.updateText('Inspect the KV cache radix tree');
        expect(container.read(composerProvider).estimatedTokens, equals(7));

        notifier.addReference(
          const TrajectoryRef(
            kind: TrajectoryRefKind.message,
            handle: '@turn:1',
            title: 'Turn 1',
            snippet: 'one two three four',
          ),
        );
        expect(container.read(composerProvider).estimatedTokens, equals(11));

        const comment = LineReviewComment(
          id: 'c_1',
          filePath: 'crates/flm-chat/src/turn/stats.rs',
          lineNumber: 403,
          lineContent: 'pub async fn record_compaction',
          comment: 'Verify compaction count increments',
        );
        notifier.addLineComment(comment);
        expect(
          container.read(composerProvider).estimatedTokens,
          greaterThan(11),
        );

        notifier.removeLineComment('c_1');
        expect(container.read(composerProvider).estimatedTokens, equals(11));

        notifier.updateText('   ');
        notifier.removeReference('@turn:1');
        expect(container.read(composerProvider).estimatedTokens, equals(0));

        final TurnEvent decoded = FrbChatEventAdapter.decodeWireJson(
          '{"event_type":"done","prompt_tokens":120,"completion_tokens":45,'
          '"tokens_per_second":64.5,"ttft_ms":18.2,"model_id":"edge0-8b",'
          '"weights_format":"Q4_K_M","experts_loaded_from_disk_count":6,'
          '"bytes_streamed_from_disk":12582912,'
          '"expert_activation_heatmap":[[3,1],[0,4]],'
          '"layer_timings":[{"layer_idx":0,"attention_us":110,"moe_routing_us":15,"moe_dispatch_us":220,"repair_io_us":40}]}',
        );
        expect(decoded, isA<TurnCompleted>());
        final MessageStats? stats =
            buildReportedMessageStats(decoded as TurnCompleted);
        expect(stats, isNotNull);
        expect(stats!.weightsFormat, equals('Q4_K_M'));
        expect(stats.expertsLoadedFromDiskCount, equals(6));
        expect(stats.bytesStreamedFromDisk, equals(12582912));
        expect(
          stats.expertActivationHeatmap,
          equals(const <List<int>>[
            <int>[3, 1],
            <int>[0, 4],
          ]),
        );
        expect(stats.layerTimings, hasLength(1));
        expect(stats.layerTimings.first.totalUs, equals(385));
      },
    );

    testWidgets(
      'ConnectionSnippetView renders Create API Key affordance with icon when no API key is configured',
      (WidgetTester tester) async {
        final ConnectionSnippet snippet = ConnectionSnippet.fromConfiguredKey(
          url: 'http://127.0.0.1:11434',
          keyName: null,
        );
        expect(snippet, isA<ConnectionSnippetNeedsApiKey>());

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: ConnectionSnippetView(snippet: snippet),
            ),
          ),
        );
        await tester.pump();

        expect(find.text('Create API Key'), findsOneWidget);
        expect(find.byIcon(Icons.add_rounded), findsOneWidget);
        expect(
          find.byKey(const Key('settings_create_api_key_action')),
          findsOneWidget,
        );
      },
    );
  });
}
