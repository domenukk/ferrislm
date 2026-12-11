import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

import '../models/checkpoint_model.dart';

/// Dispatches target user interactions for a scenario checkpoint.
abstract final class ActionExecutor {
  /// Executes the action defined on [checkpoint].
  static Future<void> executeAction(
    WidgetTester tester,
    ScenarioCheckpoint checkpoint,
    WidgetRef ref,
  ) async {
    final action = checkpoint.targetAction;
    switch (action) {
      case 'send_message':
        await _handleSendMessage(tester, checkpoint.actionParameter ?? '');
        break;
      case 'stop_turn':
        await _handleStopTurn(tester, ref);
        break;
      case 'regenerate':
        await _handleRegenerate(tester, ref);
        break;
      case 'deny_tool':
        await _handleDenyTool(tester, ref);
        break;
      case 'open_models':
        ref.read(routerProvider.notifier).navigateTo(AppRoute.models);
        break;
      case 'open_settings':
        ref.read(routerProvider.notifier).navigateTo(AppRoute.settings);
        break;
      case 'none':
      default:
        break;
    }
  }

  static Future<void> _handleSendMessage(
    WidgetTester tester,
    String text,
  ) async {
    final inputFinder = find.byType(TextField);
    if (inputFinder.evaluate().isNotEmpty) {
      await tester.enterText(inputFinder.first, text);
      await tester.pump();

      final sendFinder = find.byTooltip(StringConstants.send);
      if (sendFinder.evaluate().isNotEmpty) {
        await tester.tap(sendFinder.first);
        await tester.pump();
      }
    }
  }

  static Future<void> _handleStopTurn(
    WidgetTester tester,
    WidgetRef ref,
  ) async {
    final stopFinder = find.byTooltip(StringConstants.stop);
    if (stopFinder.evaluate().isNotEmpty) {
      await tester.tap(stopFinder.first);
      await tester.pump();
    } else {
      await ref.read(chatProvider.notifier).stopTurn();
    }
  }

  static Future<void> _handleRegenerate(
    WidgetTester tester,
    WidgetRef ref,
  ) async {
    final regenFinder = find.byTooltip(StringConstants.regenerate);
    if (regenFinder.evaluate().isNotEmpty) {
      await tester.tap(regenFinder.first);
      await tester.pump();
    } else {
      final messages = ref.read(chatProvider).messages;
      if (messages.isNotEmpty) {
        await ref.read(chatProvider.notifier).regenerate(messages.last.id);
      }
    }
  }

  static Future<void> _handleDenyTool(
    WidgetTester tester,
    WidgetRef ref,
  ) async {
    final denyFinder = find.text(StringConstants.deny);
    if (denyFinder.evaluate().isNotEmpty) {
      await tester.tap(denyFinder.first);
      await tester.pump();
    } else {
      await ref
          .read(chatProvider.notifier)
          .respondToApproval(ApprovalDecision.deny);
    }
  }
}
