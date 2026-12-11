/// Formatting strategy used by [CodeEditorFormatter].
enum CodeFormatStrategy {
  json,
  braceDelimited,
  indentSensitive,
  markdown,
  whitespaceNormalized,
}

/// Language-tailored quick symbol set for [CodeEditorTouchBar].
enum CodeTouchSymbolGroup {
  python,
  html,
  markdown,
  braceCode,
}

/// Language-specific indentation, comment, block, formatting, and touch-bar
/// rules for [FlmRichCodeEditor].
enum CodeLanguageProfile {
  python(
    displayBadge: 'Python',
    compactBadge: 'Py',
    indentSpaces: 4,
    lineCommentPrefix: '#',
    supportsColonBlockIndent: true,
    supportsPythonKeywordDedent: true,
    formatStrategy: CodeFormatStrategy.indentSensitive,
    touchSymbolGroup: CodeTouchSymbolGroup.python,
  ),
  rust(
    displayBadge: 'Rust',
    compactBadge: 'Rs',
    indentSpaces: 4,
    lineCommentPrefix: '//',
    supportsColonBlockIndent: false,
    supportsPythonKeywordDedent: false,
    formatStrategy: CodeFormatStrategy.braceDelimited,
    touchSymbolGroup: CodeTouchSymbolGroup.braceCode,
  ),
  wgsl(
    displayBadge: 'WGSL',
    compactBadge: 'WGSL',
    indentSpaces: 4,
    lineCommentPrefix: '//',
    supportsColonBlockIndent: false,
    supportsPythonKeywordDedent: false,
    formatStrategy: CodeFormatStrategy.braceDelimited,
    touchSymbolGroup: CodeTouchSymbolGroup.braceCode,
  ),
  dart(
    displayBadge: 'Dart',
    compactBadge: 'Dart',
    indentSpaces: 2,
    lineCommentPrefix: '//',
    supportsColonBlockIndent: false,
    supportsPythonKeywordDedent: false,
    formatStrategy: CodeFormatStrategy.braceDelimited,
    touchSymbolGroup: CodeTouchSymbolGroup.braceCode,
  ),
  javascript(
    displayBadge: 'JS/TS',
    compactBadge: 'JS',
    indentSpaces: 2,
    lineCommentPrefix: '//',
    supportsColonBlockIndent: false,
    supportsPythonKeywordDedent: false,
    formatStrategy: CodeFormatStrategy.braceDelimited,
    touchSymbolGroup: CodeTouchSymbolGroup.braceCode,
  ),
  html(
    displayBadge: 'HTML',
    compactBadge: 'HTML',
    indentSpaces: 2,
    lineCommentPrefix: '<!--',
    supportsColonBlockIndent: false,
    supportsPythonKeywordDedent: false,
    formatStrategy: CodeFormatStrategy.whitespaceNormalized,
    touchSymbolGroup: CodeTouchSymbolGroup.html,
  ),
  css(
    displayBadge: 'CSS',
    compactBadge: 'CSS',
    indentSpaces: 2,
    lineCommentPrefix: '//',
    supportsColonBlockIndent: false,
    supportsPythonKeywordDedent: false,
    formatStrategy: CodeFormatStrategy.braceDelimited,
    touchSymbolGroup: CodeTouchSymbolGroup.braceCode,
  ),
  braceCode(
    displayBadge: 'Code',
    compactBadge: 'Code',
    indentSpaces: 4,
    lineCommentPrefix: '//',
    supportsColonBlockIndent: false,
    supportsPythonKeywordDedent: false,
    formatStrategy: CodeFormatStrategy.braceDelimited,
    touchSymbolGroup: CodeTouchSymbolGroup.braceCode,
  ),
  shell(
    displayBadge: 'Shell',
    compactBadge: 'Sh',
    indentSpaces: 2,
    lineCommentPrefix: '#',
    supportsColonBlockIndent: false,
    supportsPythonKeywordDedent: false,
    formatStrategy: CodeFormatStrategy.whitespaceNormalized,
    touchSymbolGroup: CodeTouchSymbolGroup.python,
  ),
  sql(
    displayBadge: 'SQL',
    compactBadge: 'SQL',
    indentSpaces: 2,
    lineCommentPrefix: '--',
    supportsColonBlockIndent: false,
    supportsPythonKeywordDedent: false,
    formatStrategy: CodeFormatStrategy.whitespaceNormalized,
    touchSymbolGroup: CodeTouchSymbolGroup.braceCode,
  ),
  json(
    displayBadge: 'JSON',
    compactBadge: 'JSON',
    indentSpaces: 2,
    lineCommentPrefix: '//',
    supportsColonBlockIndent: false,
    supportsPythonKeywordDedent: false,
    formatStrategy: CodeFormatStrategy.json,
    touchSymbolGroup: CodeTouchSymbolGroup.braceCode,
  ),
  yaml(
    displayBadge: 'YAML',
    compactBadge: 'YAML',
    indentSpaces: 2,
    lineCommentPrefix: '#',
    supportsColonBlockIndent: true,
    supportsPythonKeywordDedent: false,
    formatStrategy: CodeFormatStrategy.indentSensitive,
    touchSymbolGroup: CodeTouchSymbolGroup.python,
  ),
  tomlYaml(
    displayBadge: 'Config',
    compactBadge: 'Cfg',
    indentSpaces: 2,
    lineCommentPrefix: '#',
    supportsColonBlockIndent: true,
    supportsPythonKeywordDedent: false,
    formatStrategy: CodeFormatStrategy.whitespaceNormalized,
    touchSymbolGroup: CodeTouchSymbolGroup.python,
  ),
  markdown(
    displayBadge: 'Markdown',
    compactBadge: 'MD',
    indentSpaces: 2,
    lineCommentPrefix: '#',
    supportsColonBlockIndent: false,
    supportsPythonKeywordDedent: false,
    formatStrategy: CodeFormatStrategy.markdown,
    touchSymbolGroup: CodeTouchSymbolGroup.markdown,
  ),
  generic(
    displayBadge: 'Code',
    compactBadge: 'Code',
    indentSpaces: 4,
    lineCommentPrefix: '#',
    supportsColonBlockIndent: true,
    supportsPythonKeywordDedent: false,
    formatStrategy: CodeFormatStrategy.whitespaceNormalized,
    touchSymbolGroup: CodeTouchSymbolGroup.braceCode,
  );

  final String displayBadge;
  final String compactBadge;
  final int indentSpaces;
  final String lineCommentPrefix;
  final bool supportsColonBlockIndent;
  final bool supportsPythonKeywordDedent;
  final CodeFormatStrategy formatStrategy;
  final CodeTouchSymbolGroup touchSymbolGroup;

  const CodeLanguageProfile({
    required this.displayBadge,
    required this.compactBadge,
    required this.indentSpaces,
    required this.lineCommentPrefix,
    required this.supportsColonBlockIndent,
    required this.supportsPythonKeywordDedent,
    required this.formatStrategy,
    required this.touchSymbolGroup,
  });

  String get indentUnit => ' ' * indentSpaces;

  /// Resolves the language profile from a filename or language identifier.
  static CodeLanguageProfile fromFileName(String filenameOrLang) {
    final String lower = filenameOrLang.trim().toLowerCase();
    if (lower.endsWith('.py') ||
        lower.endsWith('.pyw') ||
        lower == 'python' ||
        lower == 'py') {
      return CodeLanguageProfile.python;
    }
    if (lower.endsWith('.rs') || lower == 'rust' || lower == 'rs') {
      return CodeLanguageProfile.rust;
    }
    if (lower.endsWith('.wgsl') || lower == 'wgsl') {
      return CodeLanguageProfile.wgsl;
    }
    if (lower.endsWith('.dart') || lower == 'dart') {
      return CodeLanguageProfile.dart;
    }
    if (lower.endsWith('.ts') ||
        lower.endsWith('.tsx') ||
        lower.endsWith('.js') ||
        lower.endsWith('.jsx') ||
        lower.endsWith('.mjs') ||
        lower.endsWith('.cjs') ||
        lower == 'ts' ||
        lower == 'typescript' ||
        lower == 'js' ||
        lower == 'javascript') {
      return CodeLanguageProfile.javascript;
    }
    if (lower.endsWith('.html') ||
        lower.endsWith('.htm') ||
        lower.endsWith('.xml') ||
        lower.endsWith('.svg') ||
        lower == 'html' ||
        lower == 'xml') {
      return CodeLanguageProfile.html;
    }
    if (lower.endsWith('.css') ||
        lower.endsWith('.scss') ||
        lower.endsWith('.less') ||
        lower == 'css' ||
        lower == 'scss') {
      return CodeLanguageProfile.css;
    }
    if (lower.endsWith('.kt') ||
        lower.endsWith('.kts') ||
        lower.endsWith('.java') ||
        lower.endsWith('.swift') ||
        lower.endsWith('.c') ||
        lower.endsWith('.h') ||
        lower.endsWith('.cpp') ||
        lower.endsWith('.cc') ||
        lower.endsWith('.cxx') ||
        lower.endsWith('.hpp') ||
        lower.endsWith('.go') ||
        lower == 'kotlin' ||
        lower == 'java' ||
        lower == 'swift' ||
        lower == 'c' ||
        lower == 'cpp' ||
        lower == 'go') {
      return CodeLanguageProfile.braceCode;
    }
    if (lower.endsWith('.sh') ||
        lower.endsWith('.bash') ||
        lower.endsWith('.zsh') ||
        lower == 'sh' ||
        lower == 'bash' ||
        lower == 'shell') {
      return CodeLanguageProfile.shell;
    }
    if (lower.endsWith('.sql') || lower == 'sql') {
      return CodeLanguageProfile.sql;
    }
    if (lower.endsWith('.json') || lower == 'json') {
      return CodeLanguageProfile.json;
    }
    if (lower.endsWith('.yaml') ||
        lower.endsWith('.yml') ||
        lower == 'yaml' ||
        lower == 'yml') {
      return CodeLanguageProfile.yaml;
    }
    if (lower.endsWith('.toml') || lower == 'toml') {
      return CodeLanguageProfile.tomlYaml;
    }
    if (lower.endsWith('.md') ||
        lower.endsWith('.markdown') ||
        lower.endsWith('.mdx') ||
        lower == 'markdown' ||
        lower == 'md') {
      return CodeLanguageProfile.markdown;
    }
    return CodeLanguageProfile.generic;
  }
}
