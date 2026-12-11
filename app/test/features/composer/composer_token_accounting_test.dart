import 'dart:async';

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/composer/models/line_review_comment.dart';
import 'package:ferrislm_app/src/features/composer/models/trajectory_ref.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';

void main() {
  tearDown(() {
    ComposerTokenCounter.ffiCountTokensOverride = null;
    ComposerTokenCounter.debugForceBridgeUnreadyForTest = false;
  });

  group('L150.D.1 Unified Composer BPE Token Accounting', () {
    test(
      'ComposerTokenCounter.countTokens returns 0 for empty and whitespace-only strings',
      () {
        expect(ComposerTokenCounter.countTokens(''), equals(0));
        expect(ComposerTokenCounter.countTokens('   \n\t  '), equals(0));
        expect(
          ComposerTokenCounter.countTokens('System prompt alpha beta'),
          equals(4),
        );
      },
    );

    test(
      'ComposerTokenCounter.countTokens splits code punctuation via Qwen2/cl100k_base BPE pre-tokenizer (> 4 tokens)',
      () {
        const String rustHello = 'fn main() { println!("hello"); }';
        final int helloTokens = ComposerTokenCounter.countTokens(rustHello);
        expect(
          helloTokens,
          greaterThan(4),
          reason:
              'BPE pre-tokenizer must split punctuation and operators rather than counting 4 whitespace words',
        );
        expect(helloTokens, equals(10));

        const String rustSnake = 'fn main() { println!("hello_world"); }';
        final int snakeTokens = ComposerTokenCounter.countTokens(rustSnake);
        expect(snakeTokens, greaterThan(4));
        expect(snakeTokens, equals(11));
      },
    );

    test(
      'ComposerTokenCounter.countTokens segments non-ASCII CJK and emoji spans into multiple byte-level BPE tokens',
      () {
        const String cjkText = 'こんにちは世界';
        final int cjkTokens = ComposerTokenCounter.countTokens(cjkText);
        expect(
          cjkTokens,
          greaterThan(1),
          reason:
              'Non-ASCII CJK text without spaces must produce multiple BPE tokens rather than 1 whitespace word',
        );
        expect(cjkTokens, equals(6));

        const String emojiText = '🦀🚀🎉';
        final int emojiTokens = ComposerTokenCounter.countTokens(emojiText);
        expect(emojiTokens, greaterThan(1));
        expect(emojiTokens, equals(3));
      },
    );

    test(
      'ComposerNotifier.estimatedTokens reflects BPE token counts across draft text, references, and line comments',
      () {
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        final ComposerNotifier notifier =
            container.read(composerProvider.notifier);
        expect(container.read(composerProvider).estimatedTokens, equals(0));

        notifier.updateText('fn main() { println!("hello_world"); }');
        expect(container.read(composerProvider).estimatedTokens, equals(11));

        notifier.addReference(
          const TrajectoryRef(
            kind: TrajectoryRefKind.message,
            handle: '@turn:1',
            title: 'Turn 1',
            snippet: 'こんにちは世界',
          ),
        );
        expect(container.read(composerProvider).estimatedTokens, equals(17));

        const LineReviewComment comment = LineReviewComment(
          id: 'c_bpe_1',
          filePath: 'crates/flm-ffi/src/api/diagnostics.rs',
          lineNumber: 100,
          lineContent: 'pub fn count_tokens(text: &str) -> u32',
          comment: 'Use Qwen2 BPE pre-tokenizer',
        );
        notifier.addLineComment(comment);
        expect(
          container.read(composerProvider).estimatedTokens,
          greaterThan(25),
        );

        notifier.removeLineComment('c_bpe_1');
        expect(container.read(composerProvider).estimatedTokens, equals(17));

        notifier.removeReference('@turn:1');
        notifier.updateText('   ');
        expect(container.read(composerProvider).estimatedTokens, equals(0));
      },
    );

    test(
      'ComposerTokenCounter.ffiCountTokensOverride intercepts ComposerNotifier token accounting',
      () {
        final List<String> capturedInputs = <String>[];
        ComposerTokenCounter.ffiCountTokensOverride = (String input) {
          capturedInputs.add(input);
          return 42;
        };

        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        final ComposerNotifier notifier =
            container.read(composerProvider.notifier);
        notifier.updateText('fn main() {}');

        expect(capturedInputs, contains('fn main() {}'));
        expect(container.read(composerProvider).estimatedTokens, equals(42));
      },
    );

    test(
      'Web cold-boot deferred hydration restores composer draft without StateError and reconciles exact Rust BPE tokens once bridge loads',
      () async {
        ComposerTokenCounter.debugForceBridgeUnreadyForTest = true;
        final Completer<void> wasmHydrated = Completer<void>();

        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        final ComposerNotifier notifier =
            container.read(composerProvider.notifier);
        notifier.debugEnsureTokenizerBridgeLoadedOverride =
            () => wasmHydrated.future;

        // Direct countTokensBpe still fails loudly if called unguarded while unready (L168.A.1).
        expect(
          () => ComposerTokenCounter.countTokensBpe('hello'),
          throwsA(isA<StateError>()),
        );

        // Restoring a persisted draft on cold Web boot before flm_web_bg.wasm finishes
        // must NOT throw StateError and must preserve the draft immediately.
        const String restoredDraft = 'fn main() { println!("hello_world"); }';
        notifier.applyBackendDraft(
          composerDraft: restoredDraft,
          promptHistory: const <String>['prior prompt'],
        );

        expect(
          container.read(composerProvider).text,
          equals(restoredDraft),
        );
        expect(
          container.read(composerProvider).errorMessage,
          isNull,
        );
        expect(
          container.read(composerProvider).estimatedTokens,
          equals(0),
        );

        // Simulate flm_web_bg.wasm completing deferred hydration on the main thread.
        ComposerTokenCounter.debugForceBridgeUnreadyForTest = false;
        wasmHydrated.complete();
        await Future<void>.delayed(Duration.zero);

        expect(
          container.read(composerProvider).estimatedTokens,
          equals(11),
        );
      },
    );
  });
}
