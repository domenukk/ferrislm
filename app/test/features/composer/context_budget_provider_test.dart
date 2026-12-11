import 'dart:async';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/providers/context_budget_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('contextBudgetProvider', () {
    test('is loading until backend capabilities resolve', () async {
      final Completer<BackendCaps> caps = Completer<BackendCaps>();
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendCapsProvider.overrideWith((ref) => caps.future),
        ],
      );
      addTearDown(container.dispose);

      expect(
        container.read(contextBudgetProvider),
        isA<ContextBudgetLoading>(),
      );

      caps.complete(
        const BackendCaps(
          supportsReasoning: true,
          supportsTools: true,
          maxContextLength: 65536,
          executionPath: ExecutionPath.cpuReference,
        ),
      );
      await container.read(backendCapsProvider.future);

      final ContextBudget resolved = container.read(contextBudgetProvider);
      expect(resolved, isA<ContextBudgetKnown>());
      final ContextBudgetKnown known = resolved as ContextBudgetKnown;
      expect(known.maxTokens, 65536);
      expect(known.baseline.systemPromptTokens, greaterThan(0));
      expect(known.baseline.systemPromptBytes, greaterThan(0));
      expect(known.baseline.toolsTokens, greaterThan(0));
      expect(known.baseline.toolsBytes, greaterThan(0));
      expect(known.baseline.skillsTokens, greaterThan(0));
      expect(known.baseline.skillsBytes, greaterThan(0));
    });

    test(
        'gates pre-mounted tool schemas at t=0 for compact <=32k context windows',
        () async {
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendCapsProvider.overrideWith(
            (ref) async => const BackendCaps(
              supportsReasoning: true,
              supportsTools: true,
              maxContextLength: 8192,
              executionPath: ExecutionPath.cpuReference,
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      await container.read(backendCapsProvider.future);
      final ContextBudget resolved = container.read(contextBudgetProvider);
      expect(resolved, isA<ContextBudgetKnown>());
      final ContextBudgetKnown known = resolved as ContextBudgetKnown;
      expect(known.maxTokens, 8192);
      expect(known.baseline.systemPromptTokens, greaterThan(0));
      expect(known.baseline.toolsTokens, 0);
    });

    test('surfaces a failed capability query as unavailable', () async {
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendCapsProvider.overrideWith(
            (ref) => Future<BackendCaps>.error(StateError('engine offline')),
          ),
        ],
      );
      addTearDown(container.dispose);

      await expectLater(
        container.read(backendCapsProvider.future),
        throwsA(isA<StateError>()),
      );

      final ContextBudget budget = container.read(contextBudgetProvider);
      expect(budget, isA<ContextBudgetUnavailable>());
      expect(
        (budget as ContextBudgetUnavailable).reason,
        contains('engine offline'),
      );
    });
  });
}
