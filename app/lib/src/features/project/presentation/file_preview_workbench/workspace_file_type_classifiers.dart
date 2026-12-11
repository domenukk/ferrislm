// Pure utility predicates classifying workspace file extensions and mime types.

/// Returns true when [fileName] or [mimeType] represents an image or vector graphic.
bool isWorkspaceImageFile(String fileName, {String mimeType = ''}) {
  final String lower = fileName.toLowerCase();
  if (mimeType.toLowerCase().startsWith('image/')) return true;
  return const <String>[
    '.png',
    '.jpg',
    '.jpeg',
    '.webp',
    '.gif',
    '.bmp',
    '.svg',
    '.ico',
  ].any(lower.endsWith);
}

/// Returns true when [fileName] is a JSON or JSONL structured data file.
bool isWorkspaceJsonFile(String fileName) {
  final String lower = fileName.toLowerCase();
  return lower.endsWith('.json') || lower.endsWith('.jsonl');
}

/// Returns true when [fileName] is a CSV or TSV tabular data file.
bool isWorkspaceCsvFile(String fileName) {
  final String lower = fileName.toLowerCase();
  return lower.endsWith('.csv') || lower.endsWith('.tsv');
}

/// Returns true when [fileName] or [mimeType] represents an audio recording or waveform.
bool isWorkspaceAudioFile(String fileName, {String mimeType = ''}) {
  final String lower = fileName.toLowerCase();
  if (mimeType.toLowerCase().startsWith('audio/')) return true;
  return const <String>[
    '.wav',
    '.mp3',
    '.ogg',
    '.m4a',
    '.flac',
    '.aac',
    '.opus',
  ].any(lower.endsWith);
}

/// Returns true when [fileName] is a Mermaid diagram file (`.mmd`, `.mermaid`).
bool isWorkspaceDiagramFile(String fileName) {
  final String lower = fileName.toLowerCase();
  return lower.endsWith('.mmd') || lower.endsWith('.mermaid');
}

/// Returns true when [fileName] is a standalone HTML document (`.html`, `.htm`)
/// that can be rendered inside the live WebView preview.
bool isWorkspaceWebPreviewableFile(String fileName) {
  final String lower = fileName.toLowerCase();
  return lower.endsWith('.html') || lower.endsWith('.htm');
}
