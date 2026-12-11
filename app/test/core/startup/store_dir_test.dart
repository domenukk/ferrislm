import 'dart:io';

import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/startup/store_dir.dart';
import 'package:flutter_test/flutter_test.dart';

StoreDirEnvironment _env(
  TargetPlatformType platform, {
  Map<String, String> env = const <String, String>{},
  String temp = '/tmp',
}) =>
    StoreDirEnvironment(
      platform: platform,
      env: env,
      systemTempPath: temp,
    );

void main() {
  group('resolvePersistentStoreDir', () {
    test(
        'iOS derives Application Support from the sandbox tmp (including nested tmp subdirs) when HOME is unset',
        () {
      const String container =
          '/private/var/mobile/Containers/Data/Application/ABC';
      expect(
        resolvePersistentStoreDir(
            _env(TargetPlatformType.ios, temp: '$container/tmp/')),
        '$container/Library/Application Support/ferrislm',
      );
      expect(
        resolvePersistentStoreDir(
            _env(TargetPlatformType.ios, temp: '$container/tmp/nested')),
        '$container/Library/Application Support/ferrislm',
      );
    });

    test('iOS prefers HOME when present', () {
      expect(
        resolvePersistentStoreDir(
          _env(TargetPlatformType.ios,
              env: <String, String>{'HOME': '/c/'}, temp: '/x/tmp'),
        ),
        '/c/Library/Application Support/ferrislm',
      );
    });

    test('iOS refuses to guess instead of silently using temp', () {
      expect(
        () => resolvePersistentStoreDir(
            _env(TargetPlatformType.ios, temp: '/weird/place')),
        throwsA(isA<StoreDirUnavailableError>()),
      );
    });

    test(
        'Android resolves per-user files dir from cache, nested cache, or HOME',
        () {
      expect(
        resolvePersistentStoreDir(
          _env(TargetPlatformType.android,
              temp: '/data/user/10/com.ferrislm.app/cache'),
        ),
        '/data/user/10/com.ferrislm.app/files/flm_store',
      );
      expect(
        resolvePersistentStoreDir(
          _env(TargetPlatformType.android,
              temp: '/data/user/10/com.ferrislm.app/cache/sub'),
        ),
        '/data/user/10/com.ferrislm.app/files/flm_store',
      );
      expect(
        resolvePersistentStoreDir(
          _env(
            TargetPlatformType.android,
            env: <String, String>{'HOME': '/data/data/com.ferrislm.app'},
            temp: '/weird/place',
          ),
        ),
        '/data/data/com.ferrislm.app/files/flm_store',
      );
    });

    test('Android refuses to guess when neither cache nor HOME is available',
        () {
      expect(
        () => resolvePersistentStoreDir(
            _env(TargetPlatformType.android, temp: '/weird/place')),
        throwsA(isA<StoreDirUnavailableError>()),
      );
    });

    test('macOS uses XDG_DATA_HOME when set, else Application Support', () {
      expect(
        resolvePersistentStoreDir(
          _env(TargetPlatformType.macos,
              env: <String, String>{'HOME': '/Users/a'}),
        ),
        '/Users/a/Library/Application Support/ferrislm',
      );
      expect(
        resolvePersistentStoreDir(
          _env(
            TargetPlatformType.macos,
            env: <String, String>{'XDG_DATA_HOME': '/xdg/', 'HOME': '/Users/a'},
          ),
        ),
        '/xdg/ferrislm',
      );
    });

    test('Linux honours XDG_DATA_HOME, then ~/.local/share', () {
      expect(
        resolvePersistentStoreDir(
          _env(
            TargetPlatformType.linux,
            env: <String, String>{'XDG_DATA_HOME': '/xdg', 'HOME': '/h'},
          ),
        ),
        '/xdg/ferrislm',
      );
      expect(
        resolvePersistentStoreDir(
          _env(TargetPlatformType.linux, env: <String, String>{'HOME': '/h'}),
        ),
        '/h/.local/share/ferrislm',
      );
    });

    test('Windows uses LOCALAPPDATA, APPDATA, or USERPROFILE', () {
      expect(
        resolvePersistentStoreDir(
          _env(
            TargetPlatformType.windows,
            env: <String, String>{'LOCALAPPDATA': r'C:\Users\a\AppData\Local\'},
          ),
        ),
        r'C:\Users\a\AppData\Local\ferrislm',
      );
      expect(
        resolvePersistentStoreDir(
          _env(
            TargetPlatformType.windows,
            env: <String, String>{'APPDATA': r'D:\RoamingAppData'},
          ),
        ),
        r'D:\RoamingAppData\ferrislm',
      );
      expect(
        resolvePersistentStoreDir(
          _env(TargetPlatformType.windows,
              env: <String, String>{'USERPROFILE': r'C:\Users\a'}),
        ),
        r'C:\Users\a\AppData\Local\ferrislm',
      );
    });

    test('FLM_STORE_DIR override wins on every platform', () {
      for (final TargetPlatformType p in <TargetPlatformType>[
        TargetPlatformType.ios,
        TargetPlatformType.android,
        TargetPlatformType.macos,
        TargetPlatformType.linux,
        TargetPlatformType.windows,
      ]) {
        expect(
          resolvePersistentStoreDir(
            _env(p,
                env: <String, String>{kEnvStoreDir: '/custom/'},
                temp: '/x/tmp'),
          ),
          '/custom',
        );
      }
    });

    test('no platform ever resolves into the temp directory', () {
      const String temp =
          '/private/var/mobile/Containers/Data/Application/ABC/tmp';
      for (final TargetPlatformType p in <TargetPlatformType>[
        TargetPlatformType.ios,
        TargetPlatformType.macos,
        TargetPlatformType.linux,
      ]) {
        final String dir = resolvePersistentStoreDir(
          _env(p, env: <String, String>{'HOME': '/h'}, temp: temp),
        );
        expect(dir.startsWith(temp), isFalse,
            reason: '$p resolved into temp: $dir');
      }
    });

    test('web is rejected (OPFS persistence is handled by the worker)', () {
      expect(
        () => resolvePersistentStoreDir(_env(TargetPlatformType.web)),
        throwsA(isA<StoreDirUnavailableError>()),
      );
    });
  });

  group('legacyStoreDirCandidates', () {
    test('iOS includes the old temp store and Documents', () {
      final List<String> c = legacyStoreDirCandidates(
        _env(TargetPlatformType.ios, temp: '/c/tmp'),
      );
      expect(c, containsAll(<String>['/c/tmp/flm_store', '/c/Documents']));
    });

    test('Android includes the old hardcoded user-0 path', () {
      expect(
        legacyStoreDirCandidates(
          _env(TargetPlatformType.android,
              temp: '/data/user/0/com.ferrislm.app/cache'),
        ),
        contains('/data/data/com.ferrislm.app/files/flm_store'),
      );
    });

    test(
        'Desktop includes ~/.config/ferrislm alongside ~/.cache/ferrislm/store',
        () {
      final List<String> c = legacyStoreDirCandidates(
        _env(TargetPlatformType.linux, env: <String, String>{'HOME': '/h'}),
      );
      expect(
        c,
        containsAll(
            <String>['/h/.config/ferrislm', '/h/.cache/ferrislm/store']),
      );
    });
  });

  group('migrateStoreEntries', () {
    late Directory root;

    setUp(() =>
        root = Directory.systemTemp.createTempSync('flm_store_dir_test_'));
    tearDown(() => root.deleteSync(recursive: true));

    test('moves models and conversations from a legacy store', () {
      final Directory legacy = Directory('${root.path}/legacy')..createSync();
      Directory('${legacy.path}/models/Qwen3.5').createSync(recursive: true);
      File('${legacy.path}/models/Qwen3.5/config.json').writeAsStringSync('{}');
      File('${legacy.path}/trajectories.redb').writeAsStringSync('db');
      final Directory target =
          Directory('${root.path}/Application Support/ferrislm');

      migrateStoreEntries(legacy, target);

      expect(File('${target.path}/models/Qwen3.5/config.json').existsSync(),
          isTrue);
      expect(File('${target.path}/trajectories.redb').readAsStringSync(), 'db');
      expect(legacy.listSync(), isEmpty);
    });

    test('never overwrites entries already in the target', () {
      final Directory legacy = Directory('${root.path}/legacy')..createSync();
      File('${legacy.path}/trajectories.redb').writeAsStringSync('old');
      final Directory target = Directory('${root.path}/target')..createSync();
      File('${target.path}/trajectories.redb').writeAsStringSync('new');

      migrateStoreEntries(legacy, target);

      expect(
          File('${target.path}/trajectories.redb').readAsStringSync(), 'new');
      expect(
          File('${legacy.path}/trajectories.redb').readAsStringSync(), 'old');
    });
  });
}
