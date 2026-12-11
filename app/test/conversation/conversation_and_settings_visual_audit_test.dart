import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import '../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/conversation/models/conversation_item.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/export_dialog.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_list_provider.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_category.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_category_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _screenshotDir = '/tmp/ferrislm_visual_audit';

const List<(String, Size)> _viewports = <(String, Size)>[
  ('desktop', Size(1280, 900)),
  ('tablet', Size(800, 900)),
  ('phone', Size(390, 844)),
  ('ultra_narrow', Size(320, 740)),
];

class _SeededConversationListNotifier extends ConversationListNotifier {
  _SeededConversationListNotifier(List<ConversationItem> items)
      : super(MockBackendService()) {
    state = ConversationListState(
      conversations: items,
      isLoading: false,
      hasMore: false,
    );
  }

  @override
  Future<void> loadConversations() async {}
}

class _SeededChatNotifier extends ChatNotifier {
  _SeededChatNotifier() : super(MockBackendService()) {
    state = state.copyWith(
      conversationId: 'conv_audit_1',
      conversationTitle: 'Vulkan Subgroup Reduction Kernel Audit',
      messages: <ChatMessage>[
        ChatMessage(
          id: 'm1',
          role: MessageRole.user,
          content: 'Verify GQA attention decode barrier alignment on RDNA3.',
          createdAt: DateTime.utc(2026, 10, 7, 18, 0),
        ),
        ChatMessage(
          id: 'm2',
          role: MessageRole.assistant,
          content:
              'Confirmed: `VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT` barrier is aligned with subgroup size 64.',
          createdAt: DateTime.utc(2026, 10, 7, 18, 1),
        ),
      ],
    );
  }
}

List<ConversationItem> _buildSeedConversations() {
  final DateTime now = DateTime.utc(2026, 10, 7, 19, 0);
  return <ConversationItem>[
    ConversationItem(
      id: 'conv_audit_1',
      title: 'Vulkan Subgroup Reduction Kernel Audit',
      createdAt: now.subtract(const Duration(hours: 2)),
      updatedAt: now.subtract(const Duration(minutes: 4)),
      lastActivityAt: now.subtract(const Duration(minutes: 4)),
      messageCount: 14,
      activeBranch: 'main',
      preset: 'default',
      isPinned: true,
      liveState: const ConversationGeneratingState(),
      unreadBadge: UnreadBadgeKindModel.none,
      totalPromptTokens: 12480,
      totalCompletionTokens: 3120,
      tokensPerSecond: 68,
      ttftMs: 142,
      lastMessagePreview: 'Subgroup reduction verified across 64 lanes.',
    ),
    ConversationItem(
      id: 'conv_audit_2',
      title: 'WebGPU OPFS Shard Eviction & Quota',
      createdAt: now.subtract(const Duration(hours: 6)),
      updatedAt: now.subtract(const Duration(minutes: 25)),
      lastActivityAt: now.subtract(const Duration(minutes: 25)),
      messageCount: 8,
      activeBranch: 'main',
      preset: 'default',
      isPinned: false,
      liveState: const ConversationAwaitingDecisionState(
        kind: PendingDecisionKindModel.toolApproval,
        promptPreview: 'OPFS cache prune',
      ),
      unreadBadge: UnreadBadgeKindModel.decisionRequired,
      unreadTurnCount: 1,
      totalPromptTokens: 6400,
      totalCompletionTokens: 1450,
      tokensPerSecond: 54,
      ttftMs: 185,
      lastMessagePreview: 'Approval requested for OPFS cache prune.',
    ),
    ConversationItem(
      id: 'conv_audit_3',
      title: 'GGUF Q4_K Imatrix Dequantization Parity',
      createdAt: now.subtract(const Duration(days: 1)),
      updatedAt: now.subtract(const Duration(hours: 3)),
      lastActivityAt: now.subtract(const Duration(hours: 3)),
      messageCount: 21,
      activeBranch: 'main',
      preset: 'default',
      isPinned: false,
      liveState: const ConversationIdleState(),
      unreadBadge: UnreadBadgeKindModel.completedUnread,
      unreadTurnCount: 2,
      totalPromptTokens: 28900,
      totalCompletionTokens: 7400,
      tokensPerSecond: 72,
      ttftMs: 118,
      lastMessagePreview: 'All 16 golden tensors match within 1e-5.',
    ),
  ];
}

Future<void> _captureBoundary(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String fileName,
) async {
  final RenderRepaintBoundary boundary =
      boundaryKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
  final ByteData? byteData =
      await image.toByteData(format: ui.ImageByteFormat.png);
  image.dispose();
  final Directory dir = Directory(_screenshotDir);
  if (!dir.existsSync()) {
    dir.createSync(recursive: true);
  }
  final File file = File('${dir.path}/$fileName');
  await file.writeAsBytes(byteData!.buffer.asUint8List(), flush: true);
}

void main() {
  testWidgets(
    'ConversationRail, ExportDialog & SettingsScreen multi-viewport visual audit',
    (WidgetTester tester) async {
      final List<ConversationItem> seededItems = _buildSeedConversations();

      for (final (String label, Size vpSize) in _viewports) {
        await tester.binding.setSurfaceSize(vpSize);
        tester.view.physicalSize = vpSize;
        tester.view.devicePixelRatio = 1.0;

        // 1. ConversationRail + ExportDialog surface
        final GlobalKey convKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            key: UniqueKey(),
            overrides: <Override>[
              conversationListProvider.overrideWith(
                (ref) => _SeededConversationListNotifier(seededItems),
              ),
              chatProvider.overrideWith((ref) => _SeededChatNotifier()),
            ],
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: convKey,
                child: Scaffold(
                  body: vpSize.width >= 760
                      ? Row(
                          children: <Widget>[
                            const ConversationRail(
                              width: 300,
                              showHeaderLogo: true,
                            ),
                            Expanded(
                              child: Center(
                                child: ExportDialog(
                                  loadExport: (_) async => Uint8List(0),
                                ),
                              ),
                            ),
                          ],
                        )
                      : ConversationRail(
                          width: vpSize.width,
                          showHeaderLogo: true,
                          showRightBorder: false,
                        ),
                ),
              ),
            ),
          ),
        );
        await tester.pump(const Duration(milliseconds: 250));
        expect(tester.takeException(), isNull);
        await tester.runAsync(
          () => _captureBoundary(
            tester,
            convKey,
            'conversation_rail_and_export_$label.png',
          ),
        );

        // 2. SettingsScreen (Models & Backend, Tools & Agents, Security & Privacy)
        for (final (String catSlug, SettingsCategory cat) in <(
          String,
          SettingsCategory,
        )>[
          ('models', SettingsCategory.modelsAndBackend),
          ('tools', SettingsCategory.toolsAndAgents),
          ('security', SettingsCategory.securityAndPrivacy),
        ]) {
          final GlobalKey settingsKey = GlobalKey();
          await tester.pumpWidget(
            ProviderScope(
              key: UniqueKey(),
              overrides: <Override>[
                settingsCategoryProvider.overrideWith(
                  (ref) => SettingsCategoryNotifier(
                    onPersist: (_) async => null,
                    initial: cat,
                  ),
                ),
              ],
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: RepaintBoundary(
                  key: settingsKey,
                  child: vpSize.width >= 600
                      ? const SettingsScreen()
                      : SettingsCategoryScreen(category: cat),
                ),
              ),
            ),
          );
          await tester.pump(const Duration(milliseconds: 250));
          expect(tester.takeException(), isNull);
          await tester.runAsync(
            () => _captureBoundary(
              tester,
              settingsKey,
              'settings_${catSlug}_$label.png',
            ),
          );
        }
      }

      await tester.pumpWidget(const SizedBox.shrink());
      await tester.pump(const Duration(seconds: 1));
    },
  );
}
