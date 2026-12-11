/// Enumeration of all L18 UI/UX and Platform feature specification IDs.
enum L18FeatureId {
  l18_7('L18.7', 'App skeleton, Riverpod state, Material 3 theming'),
  l18_8('L18.8', 'Chat screen, virtualised list, streaming tokens'),
  l18_9(
    'L18.9',
    'Message actions, regenerate variant switcher, edit-and-branch',
  ),
  l18_10('L18.10', 'Tool cards, lifecycle states, interactive approval bar'),
  l18_11('L18.11', 'Reasoning card, collapsed by default, live timer'),
  l18_12('L18.12', 'Composer, context budget bar thresholds, attachments'),
  l18_13('L18.13', 'Conversation rail, search, pin, folders, export'),
  l18_14('L18.14', 'Settings, backend picker, TLS enforcement, presets'),
  l18_15(
    'L18.15',
    'Model manager, download, repack progress, capability check',
  ),
  l18_16('L18.16', 'Adaptive layouts (1/2/3 pane), keyboard shortcuts, a11y'),
  l18_17('L18.17', 'Execution-path banner for non-GPU execution'),
  l18_18('L18.18', 'Nerd stats panel, opt-in developer switch, off by default'),
  l18_19('L18.19', 'Live nerd stats metrics (tok/s, TTFT, RSS, latencies)'),
  l18_20('L18.20', 'Blocked nerd stats render unavailable badge honestly'),
  l18_21('L18.21', 'Trace export JSON bundle with schema compliance'),
  l18_22('L18.22', 'Desktop platform integration with LocalBackend'),
  l18_23('L18.23', 'Web platform integration with RemoteBackend'),
  l18_24('L18.24', 'Android platform integration, Vulkan 1.2 gate'),
  l18_25('L18.25', 'iOS platform integration, memory ceiling assessment');

  final String id;
  final String description;

  const L18FeatureId(this.id, this.description);

  /// Finds the [L18FeatureId] matching a string identifier (e.g. "L18.8").
  static L18FeatureId? fromString(String idString) {
    for (final val in L18FeatureId.values) {
      if (val.id == idString.trim().toUpperCase()) {
        return val;
      }
    }
    return null;
  }
}
