import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/services/ssh_key_vault_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/permissions_onboarding_panel.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/ssh_key_import_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/ssh_saved_keys_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/ssh_sheet_header.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/ssh_workspace_clone_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/state_export_import_types.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/state_export_tab.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/state_import_tab.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/state_recover_tab.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _kAuditDir = '/tmp/ferrislm_visual_audit';

Future<void> _loadRealFonts() async {
  TestWidgetsFlutterBinding.ensureInitialized();
  final File regularFile = File(
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
  );
  final File boldFile = File(
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
  );
  final File monoFile = File(
    '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
  );
  if (!regularFile.existsSync()) {
    return;
  }
  final ByteData regularBytes = ByteData.sublistView(
    await regularFile.readAsBytes(),
  );
  final ByteData boldBytes = boldFile.existsSync()
      ? ByteData.sublistView(await boldFile.readAsBytes())
      : regularBytes;
  final ByteData monoBytes = monoFile.existsSync()
      ? ByteData.sublistView(await monoFile.readAsBytes())
      : regularBytes;

  for (final String family in <String>[
    'Roboto',
    'Inter',
    '.SF Pro Text',
    '.SF Pro Display',
    'sans-serif',
  ]) {
    final FontLoader loader = FontLoader(family)
      ..addFont(Future<ByteData>.value(regularBytes))
      ..addFont(Future<ByteData>.value(boldBytes));
    await loader.load();
  }

  for (final String monoFamily in <String>[
    'JetBrains Mono',
    'JetBrainsMono',
    'monospace',
    'Courier',
  ]) {
    final FontLoader loader = FontLoader(monoFamily)
      ..addFont(Future<ByteData>.value(monoBytes));
    await loader.load();
  }
}

Future<void> _capturePng(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  await tester.pump(const Duration(milliseconds: 100));
  final RenderRepaintBoundary boundary =
      repaintKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  await tester.runAsync(() async {
    final ui.Image image = await boundary.toImage(pixelRatio: 1.5);
    final ByteData? byteData = await image.toByteData(
      format: ui.ImageByteFormat.png,
    );
    final Directory dir = Directory(_kAuditDir);
    if (!dir.existsSync()) {
      await dir.create(recursive: true);
    }
    final File outFile = File('${dir.path}/$filename');
    await outFile.writeAsBytes(byteData!.buffer.asUint8List(), flush: true);
    image.dispose();
  });
}

void main() {
  setUpAll(() async {
    await _loadRealFonts();
  });

  testWidgets(
    'Visual audit of PermissionsOnboardingPanel across desktop, tablet, phone, and ultra-narrow viewports',
    (WidgetTester tester) async {
      final List<(String, double, double)> viewports =
          <(String, double, double)>[
        ('desktop', 1280, 1850),
        ('tablet', 800, 1950),
        ('phone', 390, 2350),
        ('ultra_narrow', 320, 2600),
      ];

      for (final (String label, double width, double height) in viewports) {
        await tester.binding.setSurfaceSize(Size(width, height));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final GlobalKey repaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: repaintKey,
                child: Scaffold(
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(12),
                    child: PermissionsOnboardingPanel(),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        await _capturePng(
          tester,
          repaintKey,
          'permissions_onboarding_$label.png',
        );
      }
    },
  );

  testWidgets(
    'Visual audit of StateExportTab, StateImportTab, StateRecoverTab, and SSH Vault Cards across desktop, tablet, phone, and ultra-narrow viewports',
    (WidgetTester tester) async {
      final List<(String, double, double)> viewports =
          <(String, double, double)>[
        ('desktop', 1280, 2250),
        ('tablet', 800, 2350),
        ('phone', 390, 2650),
        ('ultra_narrow', 320, 2850),
      ];

      final List<SshKeyPublicDescriptor> sampleKeys = <SshKeyPublicDescriptor>[
        const SshKeyPublicDescriptor(
          keyId: 'key_ed25519_prod',
          label: 'GitHub Work Workstation Key',
          algorithm: SshKeyAlgorithm.ed25519,
          publicKeyOpenSsh: 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIWorkKey',
          fingerprintSha256: 'SHA256:9xK2mP8qR4vW7nL1jF5tY3cB6zH0dG8sA',
          allowedHosts: <String>['github.com', 'gitlab.internal.corp'],
          createdAtEpochMs: 1712000000000,
        ),
      ];
      const SshGitRemoteSpec sampleSpec = SshGitRemoteSpec(
        user: 'git',
        host: 'github.com',
        port: 22,
        repoPath: 'flm-org/flm-inference.git',
        scpString: 'git@github.com:flm-org/flm-inference.git',
        canonicalHttpsUri: 'https://github.com/flm-org/flm-inference.git',
        displayRepoName: 'flm-org/flm-inference',
      );

      for (final (String label, double width, double height) in viewports) {
        await tester.binding.setSurfaceSize(Size(width, height));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final bool isCompact = width < 480;
        final TextEditingController labelCtrl = TextEditingController(
          text: 'GitHub Work Workstation Key',
        );
        final TextEditingController hostsCtrl = TextEditingController(
          text: 'github.com, gitlab.internal.corp',
        );
        final TextEditingController pemCtrl = TextEditingController();
        final TextEditingController cloneUrlCtrl = TextEditingController(
          text: 'git@github.com:flm-org/flm-inference.git',
        );
        addTearDown(() {
          labelCtrl.dispose();
          hostsCtrl.dispose();
          pemCtrl.dispose();
          cloneUrlCtrl.dispose();
        });

        final GlobalKey repaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: repaintKey,
                child: Scaffold(
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(12),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: <Widget>[
                        Card(
                          child: Padding(
                            padding: const EdgeInsets.all(16),
                            child: StateExportTab(
                              onExport: (StateExportOptions opts) async =>
                                  <int>[1, 2, 3, 4],
                            ),
                          ),
                        ),
                        const SizedBox(height: 12),
                        Card(
                          child: Padding(
                            padding: const EdgeInsets.all(16),
                            child: StateImportTab(
                              importBytes: const <int>[1, 2, 3, 4, 5, 6, 7, 8],
                              onImportBytesChanged: (_) {},
                            ),
                          ),
                        ),
                        const SizedBox(height: 12),
                        Card(
                          child: Padding(
                            padding: const EdgeInsets.all(16),
                            child: StateRecoverTab(
                              onRecover: (String? extra) async =>
                                  const DeepStorageRecoverySummary(
                                conversationsRecovered: 4,
                                messagesRecovered: 28,
                                eventsRecovered: 64,
                                checkpointsRecovered: 2,
                                draftTextRecovered: true,
                                ledgerRecovered: true,
                                configKeysSalvaged: <String>['model.default'],
                                inspectedFiles: <String>['trajectories.db'],
                              ),
                            ),
                          ),
                        ),
                        const SizedBox(height: 12),
                        Card(
                          child: Padding(
                            padding: const EdgeInsets.all(16),
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.stretch,
                              children: <Widget>[
                                const SshSheetHeader(
                                  statusBannerText:
                                      'Ed25519 key "GitHub Work Workstation Key" generated and sealed in write-only vault.',
                                ),
                                const Divider(height: 24),
                                SshKeyImportCard(
                                  labelController: labelCtrl,
                                  hostsController: hostsCtrl,
                                  privateKeyController: pemCtrl,
                                  onPickKeyFile: () {},
                                  onPasteKeyFromClipboard: () {},
                                  onImportPrivateKey: () {},
                                  onGenerateEd25519Key: () {},
                                  isCompact: isCompact,
                                ),
                                const Divider(height: 24),
                                SshSavedKeysCard(
                                  keys: sampleKeys,
                                  onCopyPublicKey: (_) {},
                                  onDeleteKey: (_) {},
                                  isCompact: isCompact,
                                ),
                                const Divider(height: 24),
                                SshWorkspaceCloneCard(
                                  cloneUrlController: cloneUrlCtrl,
                                  parsedCloneSpec: sampleSpec,
                                  matchedKey: sampleKeys.first,
                                  effectiveTransportMode:
                                      GitSshTransportMode.inProcessPureRustSsh,
                                  onUrlChanged: (_) {},
                                  onClone: () {},
                                  isCompact: isCompact,
                                ),
                              ],
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        await _capturePng(
          tester,
          repaintKey,
          'state_and_ssh_cards_$label.png',
        );
      }
    },
  );
}
