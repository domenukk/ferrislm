import 'package:flutter/material.dart';
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/constants/layout_constants.dart';
import '../../core/constants/terminal_constants.dart';
import '../../core/router/app_router.dart';
import '../layout/providers/desktop_layout_provider.dart';
import '../project/models/project_workspace.dart';
import '../project/providers/project_provider.dart';
import '../studio/providers/studio_provider.dart';
import 'models/terminal_models.dart';
import 'terminal_host_fs_probe_stub.dart'
    if (dart.library.io) 'terminal_host_fs_probe_io.dart' as host_fs;

/// Visibility and activation state of the workspace Python `.venv` indicator.
enum TerminalPythonVenvState {
  /// Hidden on unsupported engines (Web, restricted iOS, `montyRepl`, `flmBox`).
  hidden,

  /// Native host-shell active with no `.venv` or `venv` directory yet.
  absent,

  /// Native host-shell active with `.venv` or `venv` detected in the workspace.
  active,
}

/// Strongly-typed local development server URL detected in terminal output.
@immutable
class TerminalLoopbackEndpoint {
  final Uri uri;
  final int port;

  const TerminalLoopbackEndpoint({
    required this.uri,
    required this.port,
  });

  /// Canonical URL string (e.g. `http://127.0.0.1:5173/`).
  String get url => uri.toString();

  /// Compact 1-click chip label (e.g. `Preview :5173`).
  String get chipLabel => TerminalConstants.previewPortLabel(port);

  /// Tooltip describing the live preview target.
  String get tooltip => TerminalConstants.previewUrlTooltip(url);

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is TerminalLoopbackEndpoint &&
          other.port == port &&
          other.url == url;

  @override
  int get hashCode => Object.hash(port, url);
}

/// Pure helpers for Terminal `.venv` detection and loopback dev-server URL parsing.
abstract final class TerminalVenvAndPreviewHelper {
  static const String _httpLoopbackIpPrefix = 'http://127.0.0.1:';
  static const String _httpLocalhostPrefix = 'http://localhost:';
  static const String _loopbackIpHost = '127.0.0.1';
  static const String _localhostHost = 'localhost';
  static const String _httpScheme = 'http';
  static const int _minValidPort = 1;
  static const int _maxValidPort = 65535;
  static const int _ansiEscCodeUnit = 0x1B;
  static const int _openBracketCodeUnit = 0x5B;
  static const String _trailingPunctuation = '.,;:!?)>]}\'"';
  static const List<String> _venvDirectoryNames = <String>['.venv', 'venv'];
  static const String _uvVenvToken = 'uv venv ';
  static const String _pythonVenvToken = '-m venv ';

  /// Opens [endpoint] in Studio's interactive Web Sandbox preview and focuses Studio.
  static void openLoopbackEndpointInStudio({
    required BuildContext context,
    required WidgetRef ref,
    required TerminalLoopbackEndpoint endpoint,
  }) {
    final String projectId =
        ref.read(projectProvider).activeProject?.id ?? 'workspace';
    ref.read(studioProvider.notifier).openLiveLoopbackPreview(
          endpoint.uri,
          projectId: projectId,
        );
    ref
        .read(desktopLayoutProvider.notifier)
        .selectTab(DesktopWorkbenchTab.studio);
    if (MediaQuery.sizeOf(context).width < LayoutConstants.desktopBreakpoint) {
      ref.read(routerProvider.notifier).openStudio();
    }
  }

  /// Returns true when [engine] executes on a native host shell supporting `.venv`.
  static bool isHostShellEngine(TerminalEngineKind engine) =>
      engine == TerminalEngineKind.sandboxedShell ||
      engine == TerminalEngineKind.ptyHost;

  /// Resolves the [TerminalPythonVenvState] for the active terminal session.
  static TerminalPythonVenvState resolveVenvState({
    required TerminalEngineKind engine,
    required bool isRestrictedIos,
    required String cwd,
    List<ProjectFileItem> workspaceItems = const <ProjectFileItem>[],
    List<TerminalCommandBlock> blocks = const <TerminalCommandBlock>[],
    bool? isWebOverride,
  }) {
    final bool isWeb = isWebOverride ?? kIsWeb;
    if (isWeb || isRestrictedIos || !isHostShellEngine(engine)) {
      return TerminalPythonVenvState.hidden;
    }
    if (_workspaceItemsContainVenv(workspaceItems) ||
        _blocksCreatedVenv(blocks) ||
        host_fs.hostDirectoryContainsPythonVenv(cwd, _venvDirectoryNames)) {
      return TerminalPythonVenvState.active;
    }
    return TerminalPythonVenvState.absent;
  }

  static bool _workspaceItemsContainVenv(List<ProjectFileItem> items) {
    for (final ProjectFileItem item in items) {
      final String cleanName = item.name.trim();
      if (_venvDirectoryNames.contains(cleanName)) {
        return true;
      }
      final List<String> segments = item.path
          .split('/')
          .where((String s) => s.isNotEmpty)
          .toList(growable: false);
      if (segments.isNotEmpty && _venvDirectoryNames.contains(segments.first)) {
        return true;
      }
    }
    return false;
  }

  static bool _blocksCreatedVenv(List<TerminalCommandBlock> blocks) {
    for (final TerminalCommandBlock block in blocks) {
      if (block.status != TerminalBlockStatus.succeeded ||
          block.exitCode != 0) {
        continue;
      }
      final String cmd = block.command;
      if ((cmd.contains(_uvVenvToken) || cmd.contains(_pythonVenvToken)) &&
          (cmd.contains('.venv') || cmd.endsWith(' venv'))) {
        return true;
      }
    }
    return false;
  }

  /// Extracts deduplicated `http://127.0.0.1:<port>` and `http://localhost:<port>`
  /// endpoints from terminal [stdout] using deterministic character scanning.
  static List<TerminalLoopbackEndpoint> extractLoopbackEndpoints(
    String stdout,
  ) {
    if (stdout.isEmpty) return const <TerminalLoopbackEndpoint>[];
    final String clean = _stripAnsiSequences(stdout);
    final String lower = clean.toLowerCase();
    if (!lower.contains(_httpLoopbackIpPrefix) &&
        !lower.contains(_httpLocalhostPrefix)) {
      return const <TerminalLoopbackEndpoint>[];
    }

    final List<TerminalLoopbackEndpoint> results = <TerminalLoopbackEndpoint>[];
    final Set<int> seenPorts = <int>{};
    int cursor = 0;
    while (cursor < lower.length) {
      final int ipIdx = lower.indexOf(_httpLoopbackIpPrefix, cursor);
      final int localIdx = lower.indexOf(_httpLocalhostPrefix, cursor);
      final int matchStart = _earliestMatch(ipIdx, localIdx);
      if (matchStart < 0) break;

      int end = matchStart;
      while (end < clean.length && !_isUrlTerminator(clean.codeUnitAt(end))) {
        end++;
      }
      String candidate = clean.substring(matchStart, end);
      while (candidate.isNotEmpty &&
          _trailingPunctuation.contains(candidate[candidate.length - 1])) {
        candidate = candidate.substring(0, candidate.length - 1);
      }

      final Uri? uri = Uri.tryParse(candidate);
      if (uri != null &&
          uri.scheme.toLowerCase() == _httpScheme &&
          (uri.host == _loopbackIpHost ||
              uri.host.toLowerCase() == _localhostHost) &&
          uri.hasPort &&
          uri.port >= _minValidPort &&
          uri.port <= _maxValidPort &&
          seenPorts.add(uri.port)) {
        results.add(TerminalLoopbackEndpoint(uri: uri, port: uri.port));
      }
      cursor = end > matchStart ? end : matchStart + 1;
    }
    return results;
  }

  static int _earliestMatch(int a, int b) {
    if (a < 0) return b;
    if (b < 0) return a;
    return a < b ? a : b;
  }

  static bool _isUrlTerminator(int codeUnit) =>
      codeUnit <= 0x20 ||
      codeUnit == 0x22 || // "
      codeUnit == 0x27 || // '
      codeUnit == 0x3C || // <
      codeUnit == 0x3E || // >
      codeUnit == 0x60 || // `
      codeUnit == 0x7F;

  static String _stripAnsiSequences(String input) {
    if (!input.contains('\x1B')) return input;
    final StringBuffer out = StringBuffer();
    int i = 0;
    while (i < input.length) {
      final int cu = input.codeUnitAt(i);
      if (cu == _ansiEscCodeUnit &&
          i + 1 < input.length &&
          input.codeUnitAt(i + 1) == _openBracketCodeUnit) {
        i += 2;
        while (i < input.length) {
          final int csiCu = input.codeUnitAt(i++);
          if (csiCu >= 0x40 && csiCu <= 0x7E) break;
        }
        continue;
      }
      out.writeCharCode(cu);
      i++;
    }
    return out.toString();
  }
}
