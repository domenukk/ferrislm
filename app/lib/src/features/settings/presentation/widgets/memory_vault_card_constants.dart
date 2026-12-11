/// Centralized layout strings, keys, and formatters for [MemoryVaultCard].
abstract final class MemoryVaultCardConstants {
  static const String cardTitle = 'Memory Vault & Persona';
  static const String cardSubtitle =
      'Persistent instructions and saved facts shared across conversations.';
  static const String personaHeaderLabel = 'Persona Instructions';
  static const String searchHint = 'Search memory topics…';
  static const String searchCompactHint = 'Search memory topics…';
  static const String searchNarrowHint = 'Search topics…';
  static const String emptyTopicsBanner = 'No saved memory topics yet.';
  static const String newTopicKeyHint = 'Topic slug';
  static const String newTopicContentHint = 'Topic markdown body…';
  static const String addTopicButtonLabel = 'Add Topic';
  static const String deleteTopicTooltip = 'Delete topic';
  static const String emptyTopicError =
      'Topic slug and markdown body cannot be empty';
  static const String monospaceFontFamily = 'monospace';

  static const String personaTabLabel = 'Persona';
  static const String aboutYouTabLabel = 'About You';
  static const String notesTabLabel = 'Notes';
  static const String personaSlotSubtitle =
      'Assistant tone, communication style, and working guidelines.';
  static const String aboutYouSlotSubtitle =
      'Your profile, preferences, and recurring conventions.';
  static const String notesSlotSubtitle =
      'Pinned notes kept across conversations (up to 1,200 tokens).';

  static String emptySearchBanner(String query) =>
      'No memory topics matching "$query"';
  static String editorHint(String sectionTitle) =>
      'Write instructions for $sectionTitle (0 tokens when empty)…';
  static String savePersonaLabel(String sectionTitle) => 'Save $sectionTitle';
  static String savedPersonaStatus(String sectionTitle) =>
      'Saved $sectionTitle';
  static String savedPersonaSlotStatus(String sectionTitle, int tokens) =>
      'Saved $sectionTitle ($tokens tok)';
  static String savedTopicStatus(String key) => 'Saved topic $key';
  static String removedTopicStatus(String key) => 'Removed topic $key';
  static String loadedTopicStatus(String key) => 'Loaded topic $key';
  static String operationFailedStatus(Object error) =>
      'Memory vault error: $error';
  static String tokenBadge(int tokenEst) => '$tokenEst tok';

  static String formatTopicSubtitle({
    required String description,
    required String relativePath,
    required List<String> tags,
  }) {
    final String trimmedDescription = description.trim();
    final String base =
        trimmedDescription.isEmpty ? relativePath : trimmedDescription;
    if (tags.isEmpty) {
      return base;
    }
    final String formattedTags = tags.map((String t) => '#$t').join(' ');
    return '$base · $formattedTags';
  }
}
