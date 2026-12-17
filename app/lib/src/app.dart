import 'dart:async';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'core/constants/string_constants.dart';
import 'core/l10n/app_localizations.dart';
import 'core/platform/foldable_split_layout.dart';
import 'core/platform/gpu_cache_coordinator.dart';
import 'core/startup/app_startup_controller.dart';
import 'core/theme/app_theme.dart';
import 'core/theme/theme_provider.dart';
import 'core/widgets/app_startup_screen.dart';
import 'features/conversation/providers/conversation_list_provider.dart';
import 'features/layout/presentation/adaptive_scaffold.dart';
import 'features/model/presentation/cloud_tier_controls.dart';
import 'features/models/providers/model_provider.dart';
import 'features/nerd_stats/state/nerd_stats_providers.dart';
import 'features/project/providers/project_provider.dart';
import 'features/settings/providers/settings_load_state.dart';
import 'features/settings/providers/settings_provider.dart';
import 'features/tasks/providers/scheduled_wakeups_provider.dart';
import 'rust/api/app.dart';
import 'rust/frb_generated.dart';
import 'services/deeplink_service.dart';

/// Root Flm Application widget setting up theming, localization, deep-link routing, and adaptive scaffolding.
class FlmApp extends ConsumerStatefulWidget {
  const FlmApp({super.key});

  @override
  ConsumerState<FlmApp> createState() => _FerrisLmAppState();
}

typedef FerrisLmApp = FlmApp;

class _FerrisLmAppState extends ConsumerState<FlmApp> {
  late final GpuCacheCoordinator _gpuCacheCoordinator;

  @override
  void initState() {
    super.initState();
    _gpuCacheCoordinator = GpuCacheCoordinator(
      onFlush: () async {
        if (!kIsWeb && RustLib.instance.initialized) {
          await flushGpuCaches();
        }
      },
    )..attach();
  }

  @override
  void dispose() {
    _gpuCacheCoordinator.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final AppStartupState startupState = ref.watch(appStartupProvider);
    ref.listen<AppStartupState>(appStartupProvider, (
      AppStartupState? previous,
      AppStartupState next,
    ) {
      if ((previous != null && !previous.isBootstrapComplete) &&
          next.isBootstrapComplete) {
        final ConfigProjectionNotifier settingsNotifier =
            ref.read(settingsProvider.notifier);
        if (ref.read(settingsLoadStateProvider) is! SettingsReady ||
            settingsNotifier.needsPostBootstrapBridgeReload) {
          unawaited(settingsNotifier.reload());
        }
        unawaited(ref.read(unifiedTierCatalogueProvider.notifier).reload());
        unawaited(
          ref.read(conversationListProvider.notifier).loadConversations(),
        );
        unawaited(ref.read(modelManagerProvider.notifier).refreshCatalogue());
        unawaited(ref.read(projectProvider.notifier).refreshRoots());
        ref.invalidate(wakeupStatusProvider);
      }
    });
    if (!startupState.phase.isReady) {
      return MaterialApp(
        title: StringConstants.appTitle,
        debugShowCheckedModeBanner: false,
        theme: AppTheme.light(),
        darkTheme: AppThemeMode.unsetDefault.effectiveDarkThemeData,
        themeMode: AppThemeMode.unsetDefault.materialThemeMode,
        localizationsDelegates: const <LocalizationsDelegate<dynamic>>[
          AppLocalizations.delegate,
        ],
        supportedLocales: AppLocalizations.supportedLocales,
        home: AppStartupScreen(state: startupState),
      );
    }

    // Eagerly instantiate NerdStatsNotifier so the Android MemoryLimiter MethodChannel
    // handler is registered immediately on app launch even when Nerd Stats HUD is hidden.
    ref.watch(nerdStatsNotifierProvider.notifier);
    ref.watch(modelSelectionProvider.notifier);
    // Eagerly synchronize ScheduledScriptWakeups so Android/iOS live fireDue callbacks
    // are always handled and persisted timers arm AlarmManager/WorkManager on launch.
    ref.watch(wakeupStatusProvider);
    final DeepLinkService deepLinkService = ref.watch(
      deepLinkServiceProvider.notifier,
    );
    final appThemeMode = ref.watch(themeModeProvider);

    return MaterialApp(
      title: StringConstants.appTitle,
      debugShowCheckedModeBanner: false,
      theme: AppTheme.light(),
      darkTheme: appThemeMode.effectiveDarkThemeData,
      themeMode: appThemeMode.materialThemeMode,
      localizationsDelegates: const <LocalizationsDelegate<dynamic>>[
        AppLocalizations.delegate,
      ],
      supportedLocales: AppLocalizations.supportedLocales,
      builder: (BuildContext context, Widget? child) {
        return FoldableMediaQueryBridge(
          child: child ?? const SizedBox.shrink(),
        );
      },
      onGenerateRoute: (RouteSettings settings) {
        final String? name = settings.name;
        if (name != null && name.startsWith('$kFlmDeepLinkScheme://')) {
          Future<void>.microtask(() async {
            try {
              await deepLinkService.handleUri(name);
            } on DeepLinkFormatException catch (err, stackTrace) {
              debugPrint(
                '[FLM_DEEPLINK] Ignored invalid route deep link: $err\n$stackTrace',
              );
            }
          });
        }
        return MaterialPageRoute<void>(
          settings: settings,
          builder: (_) => const AdaptiveScaffold(),
        );
      },
      home: const AdaptiveScaffold(),
    );
  }
}
