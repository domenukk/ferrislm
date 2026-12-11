import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/frb_chat_event_adapter.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/inference_waiting_indicator.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_state_reducer.dart';

void main() {
  group('LiveRuntimePhaseSnapshot & Server Backoff / Inference UI', () {
    test(
        'FrbChatEventAdapter decodes live_phase_changed for server backoff retry',
        () {
      final event = FrbChatEventAdapter.decodeWireJson(
        jsonEncode(<String, dynamic>{
          'event_type': 'live_phase_changed',
          'model_id': 'cloud/gemini-2.5-flash',
          'runtime_family': 'cloud_api',
          'phase_kind': 'server_backoff_retry',
          'badge_label': 'Retry 2/6',
          'family_badge_label': 'CLOUD API',
          'composite_badge_label': 'CLOUD API · Retry 2/6',
          'cli_line':
              '⚠ [CLOUD API · Retry 2/6] Server unavailable — retrying in 600ms (attempt 2/6) — Elapsed 0.9s / 30.0s · HTTP 503 Service Unavailable',
          'text': 'Server unavailable — retrying in 600ms (attempt 2/6)',
          'summary': 'Elapsed 0.9s / 30.0s · HTTP 503 Service Unavailable',
          'is_degraded_or_retrying': true,
          'retry_attempt': 2,
          'max_retry_attempts': 6,
          'next_retry_in_ms': 600,
        }),
      );

      expect(event, isA<TurnLivePhaseChanged>());
      final snap = (event as TurnLivePhaseChanged).snapshot;
      expect(snap.modelId, 'cloud/gemini-2.5-flash');
      expect(snap.runtimeFamily, 'cloud_api');
      expect(snap.kind, LiveRuntimePhaseKind.serverBackoffRetry);
      expect(snap.badgeLabel, 'Retry 2/6');
      expect(snap.familyBadgeLabel, 'CLOUD API');
      expect(snap.compositeBadgeLabel, 'CLOUD API · Retry 2/6');
      expect(
        snap.cliLine,
        startsWith('⚠ [CLOUD API · Retry 2/6]'),
      );
      expect(
        snap.statusLine,
        'Server unavailable — retrying in 600ms (attempt 2/6)',
      );
      expect(
        snap.detail,
        'Elapsed 0.9s / 30.0s · HTTP 503 Service Unavailable',
      );
      expect(snap.isDegradedOrRetrying, isTrue);
      expect(snap.retryAttempt, 2);
      expect(snap.maxRetryAttempts, 6);
      expect(snap.nextRetryInMs, 600);
    });

    test(
        'ChatStateReducer applies livePhase and clears retry state when delta arrives',
        () {
      final initialMsg = ChatMessage(
        id: 'msg_1',
        role: MessageRole.assistant,
        content: '',
        isStreaming: true,
        createdAt: DateTime.utc(2026, 9, 25),
      );
      var state = ChatState(messages: <ChatMessage>[initialMsg]);

      const retrySnap = LiveRuntimePhaseSnapshot(
        modelId: 'cloud/gemini-2.5-flash',
        runtimeFamily: 'cloud_api',
        kind: LiveRuntimePhaseKind.serverBackoffRetry,
        badgeLabel: 'Retry 1/6',
        statusLine: 'Server unavailable — retrying in 300ms (attempt 1/6)',
        isDegradedOrRetrying: true,
        retryAttempt: 1,
        maxRetryAttempts: 6,
        nextRetryInMs: 300,
      );

      state = state.setLivePhase('msg_1', retrySnap);
      expect(state.messages.single.livePhase?.badgeLabel, 'Retry 1/6');
      expect(state.messages.single.livePhase?.isDegradedOrRetrying, isTrue);

      // Once tokens arrive, degraded/retry state is automatically cleared.
      state = state.appendDelta('msg_1', 'Hello ');
      expect(state.messages.single.content, 'Hello ');
      expect(state.messages.single.livePhase, isNull);
    });

    testWidgets(
        'InferenceWaitingIndicator displays server backoff retry and OS NPU phases',
        (
      WidgetTester tester,
    ) async {
      const backoffSnap = LiveRuntimePhaseSnapshot(
        modelId: 'cloud/gemini-2.5-flash',
        runtimeFamily: 'cloud_api',
        kind: LiveRuntimePhaseKind.serverBackoffRetry,
        badgeLabel: 'Retry 2/6',
        statusLine: 'Server unavailable — retrying in 600ms (attempt 2/6)',
        detail: 'Elapsed 0.9s / 30.0s · HTTP 503 Service Unavailable',
        isDegradedOrRetrying: true,
        retryAttempt: 2,
        maxRetryAttempts: 6,
        nextRetryInMs: 600,
      );

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: InferenceWaitingIndicator(
              livePhase: backoffSnap,
            ),
          ),
        ),
      );

      expect(find.text('Retry 2/6'), findsOneWidget);
      expect(
        find.byKey(const Key('inference_waiting_status_text')),
        findsOneWidget,
      );
      expect(
        find.text('Server unavailable — retrying in 600ms (attempt 2/6)'),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('inference_waiting_detail_text')),
        findsOneWidget,
      );
      expect(
        find.text('Elapsed 0.9s / 30.0s · HTTP 503 Service Unavailable'),
        findsOneWidget,
      );
    });
  });
}
