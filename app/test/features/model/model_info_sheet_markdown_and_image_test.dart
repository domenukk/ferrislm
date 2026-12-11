import 'package:ferrislm_app/src/core/markdown/flm_markdown_view.dart';
import 'package:ferrislm_app/src/core/markdown/flm_table_view.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_info_sheet.dart';
import 'package:ferrislm_app/src/features/model/providers/model_card_summary_provider.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench/inline_image_preview_card.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('ModelInfoSheet Markdown & Image Rendering In-Depth', () {
    const String richMarkdownDescription = '''
# Model Overview

The **Edge0-35B** model is a high-efficiency *Streamed Mixture-of-Experts* architecture.

## Specifications
| Feature | Value |
| :--- | :--- |
| Active Params | 3.5B |
| Total Params | 35.1B |
| Context Window | 262k |

## Architecture Diagram
![Architecture Pipeline](https://ferrislm.ai/assets/diagram.png)

```rust
fn execute_moe_step() -> bool {
    true
}
```
''';

    final HubModelSummaryDto sampleHubModel = HubModelSummaryDto(
      repoId: 'Edge0/Edge0-35B-A3B-preview',
      author: 'FerrisLM',
      modelName: 'Edge0-35B-A3B-preview',
      downloads: 520000,
      likes: 2450,
      trendingScore: 99.1,
      formattedParams: '35.1B (3.5B active)',
      parameterCount: 35100000000,
      estimatedDiskBytes: 19250000000,
      quantizationHint: '4-bit',
      pipelineTag: 'text-generation',
      tags: const <String>['moe', 'safetensors', '4-bit', 'tools', 'code'],
      supportsVision: false,
      supportsAudio: false,
      supportsThinking: true,
      supportsTools: true,
      deviceFitBadge: 'Streamed MoE • 3.1 GB Spine',
      compatibilityBadge: 'Supported (Class S Streamed MoE)',
      isPinnedOfficial: true,
    );

    testWidgets(
      'renders rich GFM markdown, tables, fenced code, and inline images in ModelInfoSheet',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1200, 1000);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final ModelDetailedInfoData infoData =
            ModelDetailedInfoData.fromHubModel(sampleHubModel);

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: ModelInfoSheet(
                    info: infoData,
                    description: richMarkdownDescription,
                    isReady: false,
                    isDownloading: false,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Verify ModelInfoSheet content container and repo header
        expect(find.byKey(ModelInfoSheet.sheetKey), findsOneWidget);
        expect(
          find.byKey(const Key('model_info_sheet_repo_id')),
          findsOneWidget,
        );
        expect(find.text('Edge0/Edge0-35B-A3B-preview'), findsOneWidget);

        // 2. Verify FlmMarkdownDocumentView is mounted under model_info_sheet_description
        final Finder descFinder =
            find.byKey(const Key('model_info_sheet_description'));
        expect(descFinder, findsOneWidget);

        final Finder markdownDocFinder = find.descendant(
          of: descFinder,
          matching: find.byType(FlmMarkdownDocumentView),
        );
        expect(markdownDocFinder, findsOneWidget);

        // 3. Verify text headers and formatted content are rendered
        expect(find.text('Model Overview'), findsOneWidget);
        expect(find.text('Specifications'), findsOneWidget);
        expect(find.text('Architecture Diagram'), findsOneWidget);

        // 4. Verify GFM table is parsed and rendered
        expect(find.byType(FlmMarkdownTableView), findsOneWidget);
        expect(find.text('Active Params'), findsOneWidget);
        expect(find.text('3.5B'), findsOneWidget);
        expect(find.text('262k'), findsOneWidget);

        // 5. Verify inline image card is instantiated with the parsed URL and alt text
        final Finder imageCardFinder = find.byType(FlmInlineImagePreviewCard);
        expect(imageCardFinder, findsOneWidget);

        final FlmInlineImagePreviewCard imageWidget =
            tester.widget<FlmInlineImagePreviewCard>(imageCardFinder);
        expect(
          imageWidget.fileNameOrUrl,
          equals('https://ferrislm.ai/assets/diagram.png'),
        );
        expect(imageWidget.altText, equals('Architecture Pipeline'));
      },
    );

    testWidgets(
      'auto-hydrates markdown and images via modelCardSummaryProvider when description is omitted',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1200, 1000);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final ModelDetailedInfoData infoData =
            ModelDetailedInfoData.fromHubModel(sampleHubModel);

        const String asyncCardMarkdown = '''
### DeepSeek-R1 Distilled
![Badge](https://img.shields.io/badge/FLM-Verified-brightgreen)
Optimized 4-bit weights for fast inference.
''';

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            modelCardSummaryProvider(sampleHubModel.repoId)
                .overrideWith((Ref ref) async => asyncCardMarkdown),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: ModelInfoSheet(
                    info: infoData,
                    description: null, // triggers auto-hydration
                    isReady: false,
                    isDownloading: false,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Verify description is auto-hydrated and rendered as rich Markdown
        expect(
          find.byKey(const Key('model_info_sheet_description')),
          findsOneWidget,
        );
        expect(find.byType(FlmMarkdownDocumentView), findsOneWidget);
        expect(find.text('DeepSeek-R1 Distilled'), findsOneWidget);
        expect(
          find.textContaining('Optimized 4-bit weights for fast inference.'),
          findsOneWidget,
        );

        // Verify image card rendered the badge image
        final Finder badgeImageFinder = find.byType(FlmInlineImagePreviewCard);
        expect(badgeImageFinder, findsOneWidget);
        final FlmInlineImagePreviewCard badgeWidget =
            tester.widget<FlmInlineImagePreviewCard>(badgeImageFinder);
        expect(
          badgeWidget.fileNameOrUrl,
          equals('https://img.shields.io/badge/FLM-Verified-brightgreen'),
        );
        expect(badgeWidget.altText, equals('Badge'));
      },
    );
  });
}
