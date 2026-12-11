import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/markdown/flm_markdown_view.dart';
import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:ferrislm_app/src/core/notifications/top_system_health_banner.dart';
import 'package:ferrislm_app/src/core/startup/app_startup_controller.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/core/widgets/app_startup_screen.dart';
import 'package:ferrislm_app/src/core/widgets/ui_search_bar.dart';
import 'package:ferrislm_app/src/features/layout/presentation/desktop_status_bar.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _kAuditDir = '/tmp/ferrislm_visual_audit';

class _ViewportSpec {
  final String slug;
  final Size size;

  const _ViewportSpec(this.slug, this.size);
}

const List<_ViewportSpec> _kViewports = <_ViewportSpec>[
  _ViewportSpec('desktop', Size(1280, 820)),
  _ViewportSpec('tablet', Size(800, 820)),
  _ViewportSpec('phone', Size(390, 844)),
  _ViewportSpec('ultra_narrow', Size(320, 844)),
];

Future<void> _captureSurface({
  required WidgetTester tester,
  required String baseName,
  required Widget Function() builder,
  List<Override> Function()? overridesBuilder,
}) async {
  for (final _ViewportSpec vp in _kViewports) {
    tester.view.physicalSize = vp.size;
    tester.view.devicePixelRatio = 1.0;

    final GlobalKey boundaryKey = GlobalKey();
    await tester.pumpWidget(
      ProviderScope(
        key: ValueKey<String>('${baseName}_${vp.slug}'),
        overrides:
            overridesBuilder != null ? overridesBuilder() : const <Override>[],
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: AppTheme.dark(),
          home: RepaintBoundary(
            key: boundaryKey,
            child: Scaffold(
              body: SizedBox(
                width: vp.size.width,
                height: vp.size.height,
                child: builder(),
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pump(const Duration(milliseconds: 120));

    final RenderRepaintBoundary boundary = boundaryKey.currentContext!
        .findRenderObject()! as RenderRepaintBoundary;
    await tester.runAsync(() async {
      final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
      final ByteData? byteData =
          await image.toByteData(format: ui.ImageByteFormat.png);
      final Directory dir = Directory(_kAuditDir);
      if (!dir.existsSync()) {
        dir.createSync(recursive: true);
      }
      final File outFile = File('${dir.path}/${baseName}_${vp.slug}.png');
      await outFile.writeAsBytes(byteData!.buffer.asUint8List(), flush: true);
      image.dispose();
    });
  }
}

void main() {
  testWidgets(
    'Core Startup, Search, Health Banner, Markdown/Math & Desktop Status Bar multi-viewport audit',
    (WidgetTester tester) async {
      await _captureSurface(
        tester: tester,
        baseName: 'core_startup_screen',
        builder: () => const Column(
          children: <Widget>[
            Expanded(
              child: AppStartupScreen(
                state: AppStartupState(
                  phase: AppStartupPhase.openingWorkspace,
                ),
              ),
            ),
            Divider(height: 1),
            Expanded(
              child: AppStartupScreen(
                state: AppStartupState(
                  phase: AppStartupPhase.failed,
                  errorMessage:
                      'Native library libflm_ffi.so symbol verification failed during cold start.',
                ),
              ),
            ),
          ],
        ),
      );

      await _captureSurface(
        tester: tester,
        baseName: 'core_search_and_health_banner',
        overridesBuilder: () {
          final NotificationCoordinator seededCoordinator =
              NotificationCoordinator();
          seededCoordinator.notify(
            title: 'Vulkan GPU fallback active: using CPU SIMD kernels',
            detail: 'Adapter 0 reported VK_ERROR_OUT_OF_DEVICE_MEMORY',
            severity: NoticeSeverity.warning,
            placement: NoticePlacement.systemBanner,
            systemPriority: SystemNoticePriority.hardwareFallback,
            timestampMs: 1000,
          );
          seededCoordinator.notify(
            title: 'New checkpoint update available for Qwen3-4B-Instruct',
            severity: NoticeSeverity.info,
            placement: NoticePlacement.systemBanner,
            systemPriority: SystemNoticePriority.updateAvailable,
            timestampMs: 1050,
          );
          return <Override>[
            notificationCoordinatorProvider
                .overrideWith((ref) => seededCoordinator),
          ];
        },
        builder: () => Padding(
          padding: const EdgeInsets.all(12),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              const TopSystemHealthBanner(
                inlineErrorMessage:
                    'Approval required in background session: Deploy staging',
              ),
              const SizedBox(height: 16),
              UiSearchBar(
                searchFieldKey: const Key('audit_search_bar_active'),
                hintText: 'Search trajectories, tools, and artifacts…',
                query: 'safetensors quant',
                matchCount: 4,
                totalCount: 19,
                onQueryChanged: (_) {},
                onClose: () {},
              ),
              const SizedBox(height: 12),
              UiSearchBar(
                searchFieldKey: const Key('audit_search_bar_empty'),
                hintText: 'Filter workspace files…',
                query: '',
                dense: false,
                onQueryChanged: (_) {},
              ),
            ],
          ),
        ),
      );

      const String sampleMarkdown = r'''
# Engine Kernel & Math Audit

Inline energy equivalence $E = m c^2$ and Softmax attention scaling $\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$.

$$
\mathcal{L}_{\text{quant}}(W) = \left\| W - \Delta \cdot \text{round}\left(\frac{W}{\Delta}\right) \right\|_F^2
$$

| Kernel | Precision | Throughput | Speedup |
| :--- | :---: | :---: | ---: |
| `q4_k_m_gemv` | 4-bit | 148.2 tok/s | 3.4x |
| `flash_attn_v2` | FP16 | 312.0 tok/s | 2.1x |

- [x] Verify **Red-Before-Green** test gate
- [ ] Benchmark `vk-compute` subgroup reduction

> **Note:** All weights are memory-mapped with zero-copy page alignment.

```rust
pub fn dequantize_block_q4(scales: &[f16], packed: &[u8]) -> [f32; 32] {
    let mut out = [0.0f32; 32];
    out
}
```
''';

      await _captureSurface(
        tester: tester,
        baseName: 'core_markdown_and_math_view',
        builder: () => const FlmMarkdownDocumentView(
          markdown: sampleMarkdown,
          scrollable: true,
        ),
      );

      await _captureSurface(
        tester: tester,
        baseName: 'layout_desktop_status_bar',
        builder: () => const Column(
          mainAxisAlignment: MainAxisAlignment.end,
          children: <Widget>[
            Spacer(),
            DesktopStatusBar(),
          ],
        ),
      );
    },
  );
}
