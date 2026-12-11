import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/model/presentation/hf_browser_download_card.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_info_sheet.dart';
import 'package:ferrislm_app/src/features/model/providers/hf_browser_download_notifier.dart';

void main() {
  testWidgets(
      'HfBrowserDownloadCard supports Sort/Modality filtering, model family SVG logos, ModelInfoSheet tap, and 1-click download dispatch (L115.A.2)',
      (WidgetTester tester) async {
    final ProviderContainer container = ProviderContainer();
    addTearDown(container.dispose);

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: const MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: HfBrowserDownloadCard(),
            ),
          ),
        ),
      ),
    );

    // 1. Verify initial sort is Trending (Qwen/Qwen3-VL-4B-Instruct has highest trendingScore = 92.0)
    expect(
      container.read(hfBrowserDownloadProvider).sortOption,
      equals(HfHubSortOption.trending),
    );
    expect(
      container.read(hfBrowserDownloadProvider).filteredModels.first.repoId,
      equals('Qwen/Qwen3-VL-4B-Instruct'),
    );
    // Verify bespoke SVG family logos render for catalog models
    expect(find.byKey(const Key('model_family_logo_qwen')), findsWidgets);
    expect(find.byKey(const Key('model_family_logo_edge0')), findsWidgets);

    // 1b. Clicking a model card opens ModelInfoSheet with full details
    await tester.tap(
      find.byKey(const Key('hf_hub_card_tap_Qwen/Qwen3-VL-4B-Instruct')),
    );
    await tester.pumpAndSettle();
    expect(find.byKey(ModelInfoSheet.sheetKey), findsOneWidget);
    expect(find.text('Qwen/Qwen3-VL-4B-Instruct'), findsWidgets);
    await tester.tap(find.byKey(ModelInfoSheet.closeButtonKey));
    await tester.pumpAndSettle();
    expect(find.byKey(ModelInfoSheet.sheetKey), findsNothing);

    // 2. Switch sort to Likes via compact sort menu -> openai/whisper-large-v3-turbo has 1420 likes
    await tester.tap(find.byKey(const Key('hf_hub_sort_menu')));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('hf_sort_stars')));
    await tester.pumpAndSettle();
    expect(
      container.read(hfBrowserDownloadProvider).sortOption,
      equals(HfHubSortOption.stars),
    );
    expect(
      container.read(hfBrowserDownloadProvider).filteredModels.first.repoId,
      equals('openai/whisper-large-v3-turbo'),
    );

    // 3. Switch sort to Latest -> Qwen/Qwen2.5-Omni-7B is newest (2d ago)
    await tester.tap(find.byKey(const Key('hf_hub_sort_menu')));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('hf_sort_novelty')));
    await tester.pumpAndSettle();
    expect(
      container.read(hfBrowserDownloadProvider).sortOption,
      equals(HfHubSortOption.novelty),
    );
    expect(
      container.read(hfBrowserDownloadProvider).filteredModels.first.repoId,
      equals('Qwen/Qwen2.5-Omni-7B'),
    );

    // 4. Filter by Vision -> Whisper (audio-only) is excluded
    await tester.tap(find.byKey(const Key('hf_modality_vision')));
    await tester.pump();
    final List<HfHubModelEntry> visionModels =
        container.read(hfBrowserDownloadProvider).filteredModels;
    expect(
      visionModels.any(
        (HfHubModelEntry m) => m.repoId == 'openai/whisper-large-v3-turbo',
      ),
      isFalse,
    );
    expect(
      visionModels.every((HfHubModelEntry m) => m.supportsVision),
      isTrue,
    );

    // 5. Filter by Audio -> Qwen3-VL-4B (vision-only) is excluded, Whisper & Omni included
    await tester.tap(find.byKey(const Key('hf_modality_audio')));
    await tester.pump();
    final List<HfHubModelEntry> audioModels =
        container.read(hfBrowserDownloadProvider).filteredModels;
    expect(
      audioModels
          .any((HfHubModelEntry m) => m.repoId == 'Qwen/Qwen3-VL-4B-Instruct'),
      isFalse,
    );
    expect(
      audioModels.every((HfHubModelEntry m) => m.supportsAudio),
      isTrue,
    );

    // 6. Verify live device-fit badges and 1-click Stream-Transpose download dispatch
    expect(
      find.byKey(const Key('hf_fit_Edge0/Edge0-35B-A3B-preview')),
      findsOneWidget,
    );
    await tester.tap(
      find.byKey(const Key('hf_quick_download_Qwen/Qwen2.5-Omni-7B')),
    );
    await tester.pump();
    expect(
      container.read(hfBrowserDownloadProvider).repoId,
      equals('Qwen/Qwen2.5-Omni-7B'),
    );
  });
}
