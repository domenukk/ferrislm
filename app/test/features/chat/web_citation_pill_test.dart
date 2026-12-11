import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/chat/presentation/widgets/web_citation_pill.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact_kind.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('L27.F Web Citation Pill Tests', () {
    testWidgets('parses raw pill string and renders domain and title', (
      tester,
    ) async {
      final pill = WebCitationPill.fromRawPill(
        '[🌐 arxiv.org — Attention Is All You Need]',
        url: 'https://arxiv.org/abs/1706.03762',
        markdownContent:
            '# Attention Is All You Need\n\nTransformer architecture paper...',
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(body: Center(child: pill)),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byIcon(Icons.public_rounded), findsOneWidget);
      expect(find.text('arxiv.org'), findsOneWidget);
      expect(find.text('Attention Is All You Need'), findsOneWidget);
    });

    testWidgets('tapping citation pill opens reader mode artifact in studio', (
      tester,
    ) async {
      final container = ProviderContainer();
      addTearDown(container.dispose);

      const pill = WebCitationPill(
        domain: 'docs.rs',
        title: 'Tokio Crate Documentation',
        url: 'https://docs.rs/tokio/latest',
        markdownContent:
            '# Tokio\n\nAsynchronous runtime for the Rust programming language.',
      );

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(
            home: Scaffold(body: Center(child: pill)),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byType(WebCitationPill));
      await tester.pumpAndSettle();

      final studio = container.read(studioProvider);
      expect(studio.isOpen, isTrue);
      expect(studio.activeArtifact?.title, 'Tokio Crate Documentation');
      expect(studio.activeArtifact?.kind, ArtifactKind.document);
      expect(
        studio.activeArtifact?.latestContent,
        contains('Asynchronous runtime for the Rust'),
      );
    });
  });
}
