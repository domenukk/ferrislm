part of 'code_editor_completions.dart';

const String _pyTryTail = '\nexcept Exception as err:\n    ';
const String _jsTryTail = '\n} catch (err) {\n  \n}';
const String _closeBraceNewline = '\n}';
const String _closeParen = ')';
const String _closeQuoteParen = '")';
const String _closeDiv = '</div>';
const String _closeSection = '</section>';
const String _closeButton = '</button>';
const String _closeScript = '</script>';
const String _closeStyle = '</style>';
const String _inputTail = '" />';
const String _mdFenceTail = '\n```';
const String _mdLinkTail = '](url)';

const List<EditorCompletionItem> _pythonCatalog = <EditorCompletionItem>[
  EditorCompletionItem(
    label: 'def name(args):',
    insertText: 'def name(args):\n    ',
    kind: EditorCompletionKind.snippet,
    detail: 'Define function block',
  ),
  EditorCompletionItem(
    label: 'def',
    insertText: 'def ',
    kind: EditorCompletionKind.keyword,
    detail: 'Function declaration',
  ),
  EditorCompletionItem(
    label: 'async def',
    insertText: 'async def ',
    kind: EditorCompletionKind.keyword,
    detail: 'Coroutine declaration',
  ),
  EditorCompletionItem(
    label: 'if __name__ == "__main__":',
    insertText: 'if __name__ == "__main__":\n    ',
    kind: EditorCompletionKind.snippet,
    detail: 'Script entrypoint guard',
  ),
  EditorCompletionItem(
    label: 'try/except',
    insertText: 'try:\n    $_pyTryTail',
    cursorBackOffset: _pyTryTail.length,
    kind: EditorCompletionKind.snippet,
    detail: 'Exception handler block',
  ),
  EditorCompletionItem(
    label: 'class',
    insertText: 'class ',
    kind: EditorCompletionKind.keyword,
    detail: 'Class declaration',
  ),
  EditorCompletionItem(
    label: 'for',
    insertText: 'for ',
    kind: EditorCompletionKind.keyword,
    detail: 'For-in loop',
  ),
  EditorCompletionItem(
    label: 'if',
    insertText: 'if ',
    kind: EditorCompletionKind.keyword,
    detail: 'Conditional branch',
  ),
  EditorCompletionItem(
    label: 'elif',
    insertText: 'elif ',
    kind: EditorCompletionKind.keyword,
    detail: 'Else-if branch',
  ),
  EditorCompletionItem(
    label: 'else',
    insertText: 'else:\n    ',
    kind: EditorCompletionKind.keyword,
    detail: 'Fallback branch',
  ),
  EditorCompletionItem(
    label: 'try',
    insertText: 'try:\n    ',
    kind: EditorCompletionKind.keyword,
    detail: 'Try block',
  ),
  EditorCompletionItem(
    label: 'except',
    insertText: 'except ',
    kind: EditorCompletionKind.keyword,
    detail: 'Catch exception clause',
  ),
  EditorCompletionItem(
    label: 'with',
    insertText: 'with ',
    kind: EditorCompletionKind.keyword,
    detail: 'Context manager block',
  ),
  EditorCompletionItem(
    label: 'return',
    insertText: 'return ',
    kind: EditorCompletionKind.keyword,
    detail: 'Return from function',
  ),
  EditorCompletionItem(
    label: 'yield',
    insertText: 'yield ',
    kind: EditorCompletionKind.keyword,
    detail: 'Yield generator value',
  ),
  EditorCompletionItem(
    label: 'import',
    insertText: 'import ',
    kind: EditorCompletionKind.keyword,
    detail: 'Import module',
  ),
  EditorCompletionItem(
    label: 'from',
    insertText: 'from ',
    kind: EditorCompletionKind.keyword,
    detail: 'Relative or named import',
  ),
  EditorCompletionItem(
    label: 'lambda',
    insertText: 'lambda ',
    kind: EditorCompletionKind.keyword,
    detail: 'Anonymous expression function',
  ),
  EditorCompletionItem(
    label: 'match',
    insertText: 'match ',
    kind: EditorCompletionKind.keyword,
    detail: 'Structural pattern match',
  ),
  EditorCompletionItem(
    label: 'print()',
    insertText: 'print()',
    cursorBackOffset: _closeParen.length,
    kind: EditorCompletionKind.builtin,
    detail: 'Write objects to stdout',
  ),
  EditorCompletionItem(
    label: 'len()',
    insertText: 'len()',
    cursorBackOffset: _closeParen.length,
    kind: EditorCompletionKind.builtin,
    detail: 'Return item count',
  ),
  EditorCompletionItem(
    label: 'range()',
    insertText: 'range()',
    cursorBackOffset: _closeParen.length,
    kind: EditorCompletionKind.builtin,
    detail: 'Integer sequence iterator',
  ),
  EditorCompletionItem(
    label: 'enumerate()',
    insertText: 'enumerate()',
    cursorBackOffset: _closeParen.length,
    kind: EditorCompletionKind.builtin,
    detail: 'Yield (index, item) pairs',
  ),
  EditorCompletionItem(
    label: 'isinstance()',
    insertText: 'isinstance()',
    cursorBackOffset: _closeParen.length,
    kind: EditorCompletionKind.builtin,
    detail: 'Check runtime type',
  ),
  EditorCompletionItem(
    label: 'dict()',
    insertText: 'dict()',
    cursorBackOffset: _closeParen.length,
    kind: EditorCompletionKind.builtin,
    detail: 'Construct dictionary',
  ),
  EditorCompletionItem(
    label: 'list()',
    insertText: 'list()',
    cursorBackOffset: _closeParen.length,
    kind: EditorCompletionKind.builtin,
    detail: 'Construct list',
  ),
  EditorCompletionItem(
    label: 'set()',
    insertText: 'set()',
    cursorBackOffset: _closeParen.length,
    kind: EditorCompletionKind.builtin,
    detail: 'Construct unique set',
  ),
];

const List<EditorCompletionItem> _rustCatalog = <EditorCompletionItem>[
  EditorCompletionItem(
    label: 'fn',
    insertText: 'fn name() {\n    $_closeBraceNewline',
    cursorBackOffset: _closeBraceNewline.length,
    kind: EditorCompletionKind.snippet,
    detail: 'Function definition',
  ),
  EditorCompletionItem(
    label: 'pub fn',
    insertText: 'pub fn name() {\n    $_closeBraceNewline',
    cursorBackOffset: _closeBraceNewline.length,
    kind: EditorCompletionKind.snippet,
    detail: 'Public function definition',
  ),
  EditorCompletionItem(
    label: 'async fn',
    insertText: 'async fn name() {\n    $_closeBraceNewline',
    cursorBackOffset: _closeBraceNewline.length,
    kind: EditorCompletionKind.snippet,
    detail: 'Async function definition',
  ),
  EditorCompletionItem(
    label: 'struct',
    insertText: 'struct ',
    kind: EditorCompletionKind.keyword,
    detail: 'Struct type declaration',
  ),
  EditorCompletionItem(
    label: 'enum',
    insertText: 'enum ',
    kind: EditorCompletionKind.keyword,
    detail: 'Tagged union declaration',
  ),
  EditorCompletionItem(
    label: 'impl',
    insertText: 'impl ',
    kind: EditorCompletionKind.keyword,
    detail: 'Implementation block',
  ),
  EditorCompletionItem(
    label: 'trait',
    insertText: 'trait ',
    kind: EditorCompletionKind.keyword,
    detail: 'Trait interface declaration',
  ),
  EditorCompletionItem(
    label: 'match',
    insertText: 'match expr {\n    $_closeBraceNewline',
    cursorBackOffset: _closeBraceNewline.length,
    kind: EditorCompletionKind.keyword,
    detail: 'Exhaustive pattern match',
  ),
  EditorCompletionItem(
    label: 'if let',
    insertText: 'if let Some(val) = ',
    kind: EditorCompletionKind.keyword,
    detail: 'Refutable pattern guard',
  ),
  EditorCompletionItem(
    label: 'let mut',
    insertText: 'let mut ',
    kind: EditorCompletionKind.keyword,
    detail: 'Mutable local binding',
  ),
  EditorCompletionItem(
    label: '#[derive(Debug, Clone)]',
    insertText: '#[derive(Debug, Clone)]',
    kind: EditorCompletionKind.snippet,
    detail: 'Derive standard traits',
  ),
  EditorCompletionItem(
    label: 'Result<T, E>',
    insertText: 'Result<T, E>',
    kind: EditorCompletionKind.builtin,
    detail: 'Fallible return type',
  ),
  EditorCompletionItem(
    label: 'Option<T>',
    insertText: 'Option<T>',
    kind: EditorCompletionKind.builtin,
    detail: 'Optional value type',
  ),
  EditorCompletionItem(
    label: 'tracing::warn!',
    insertText: 'tracing::warn!("$_closeQuoteParen',
    cursorBackOffset: _closeQuoteParen.length,
    kind: EditorCompletionKind.builtin,
    detail: 'Emit structured warning log',
  ),
  EditorCompletionItem(
    label: '#[test]',
    insertText: '#[test]\nfn test_case() {\n    $_closeBraceNewline',
    cursorBackOffset: _closeBraceNewline.length,
    kind: EditorCompletionKind.snippet,
    detail: 'Unit test attribute',
  ),
];

const List<EditorCompletionItem> _dartCatalog = <EditorCompletionItem>[
  EditorCompletionItem(
    label: 'class',
    insertText: 'class ',
    kind: EditorCompletionKind.keyword,
    detail: 'Class declaration',
  ),
  EditorCompletionItem(
    label: 'final',
    insertText: 'final ',
    kind: EditorCompletionKind.keyword,
    detail: 'Single-assignment variable',
  ),
  EditorCompletionItem(
    label: 'const',
    insertText: 'const ',
    kind: EditorCompletionKind.keyword,
    detail: 'Compile-time constant',
  ),
  EditorCompletionItem(
    label: 'Future<void>',
    insertText: 'Future<void> ',
    kind: EditorCompletionKind.builtin,
    detail: 'Async void return type',
  ),
  EditorCompletionItem(
    label: 'async',
    insertText: 'async ',
    kind: EditorCompletionKind.keyword,
    detail: 'Async function modifier',
  ),
  EditorCompletionItem(
    label: 'switch',
    insertText: 'switch (value) {\n  $_closeBraceNewline',
    cursorBackOffset: _closeBraceNewline.length,
    kind: EditorCompletionKind.keyword,
    detail: 'Exhaustive switch block',
  ),
  EditorCompletionItem(
    label: 'StatelessWidget',
    insertText:
        'class MyWidget extends StatelessWidget {\n  const MyWidget({super.key});\n\n  @override\n  Widget build(BuildContext context) {\n    return const SizedBox.shrink();\n  }$_closeBraceNewline',
    cursorBackOffset: _closeBraceNewline.length,
    kind: EditorCompletionKind.snippet,
    detail: 'Immutable Flutter widget',
  ),
  EditorCompletionItem(
    label: 'StatefulWidget',
    insertText: 'StatefulWidget',
    kind: EditorCompletionKind.builtin,
    detail: 'Mutable-state Flutter widget',
  ),
  EditorCompletionItem(
    label: 'override',
    insertText: '@override\n',
    kind: EditorCompletionKind.snippet,
    detail: 'Override superclass member',
  ),
];

const List<EditorCompletionItem> _jsTsCatalog = <EditorCompletionItem>[
  EditorCompletionItem(
    label: 'function',
    insertText: 'function name() {\n  $_closeBraceNewline',
    cursorBackOffset: _closeBraceNewline.length,
    kind: EditorCompletionKind.keyword,
    detail: 'Function declaration',
  ),
  EditorCompletionItem(
    label: 'async function',
    insertText: 'async function name() {\n  $_closeBraceNewline',
    cursorBackOffset: _closeBraceNewline.length,
    kind: EditorCompletionKind.snippet,
    detail: 'Async function declaration',
  ),
  EditorCompletionItem(
    label: 'const',
    insertText: 'const ',
    kind: EditorCompletionKind.keyword,
    detail: 'Block-scoped constant',
  ),
  EditorCompletionItem(
    label: 'interface',
    insertText: 'interface ',
    kind: EditorCompletionKind.keyword,
    detail: 'TypeScript interface',
  ),
  EditorCompletionItem(
    label: 'type',
    insertText: 'type ',
    kind: EditorCompletionKind.keyword,
    detail: 'TypeScript type alias',
  ),
  EditorCompletionItem(
    label: 'export',
    insertText: 'export ',
    kind: EditorCompletionKind.keyword,
    detail: 'Export module symbol',
  ),
  EditorCompletionItem(
    label: 'import',
    insertText: 'import ',
    kind: EditorCompletionKind.keyword,
    detail: 'Import module binding',
  ),
  EditorCompletionItem(
    label: 'fetch()',
    insertText: 'fetch()',
    cursorBackOffset: _closeParen.length,
    kind: EditorCompletionKind.builtin,
    detail: 'HTTP request returning Promise',
  ),
  EditorCompletionItem(
    label: 'console.log()',
    insertText: 'console.log()',
    cursorBackOffset: _closeParen.length,
    kind: EditorCompletionKind.builtin,
    detail: 'Log output to console',
  ),
  EditorCompletionItem(
    label: 'try/catch',
    insertText: 'try {\n  $_jsTryTail',
    cursorBackOffset: _jsTryTail.length,
    kind: EditorCompletionKind.snippet,
    detail: 'Try/catch error block',
  ),
  EditorCompletionItem(
    label: 'addEventListener()',
    insertText: 'addEventListener()',
    cursorBackOffset: _closeParen.length,
    kind: EditorCompletionKind.builtin,
    detail: 'Register DOM event handler',
  ),
];

const List<EditorCompletionItem> _htmlCatalog = <EditorCompletionItem>[
  EditorCompletionItem(
    label: '<!DOCTYPE html>',
    insertText: '<!DOCTYPE html>',
    kind: EditorCompletionKind.tag,
    detail: 'HTML5 document declaration',
  ),
  EditorCompletionItem(
    label: '<div>',
    insertText: '<div>$_closeDiv',
    cursorBackOffset: _closeDiv.length,
    kind: EditorCompletionKind.tag,
    detail: 'Generic flow container',
  ),
  EditorCompletionItem(
    label: '<section>',
    insertText: '<section>$_closeSection',
    cursorBackOffset: _closeSection.length,
    kind: EditorCompletionKind.tag,
    detail: 'Thematic document section',
  ),
  EditorCompletionItem(
    label: '<button>',
    insertText: '<button>$_closeButton',
    cursorBackOffset: _closeButton.length,
    kind: EditorCompletionKind.tag,
    detail: 'Interactive push button',
  ),
  EditorCompletionItem(
    label: '<input>',
    insertText: '<input type="text$_inputTail',
    cursorBackOffset: _inputTail.length,
    kind: EditorCompletionKind.tag,
    detail: 'Form input control',
  ),
  EditorCompletionItem(
    label: '<script>',
    insertText: '<script>$_closeScript',
    cursorBackOffset: _closeScript.length,
    kind: EditorCompletionKind.tag,
    detail: 'Embedded or external script',
  ),
  EditorCompletionItem(
    label: '<style>',
    insertText: '<style>$_closeStyle',
    cursorBackOffset: _closeStyle.length,
    kind: EditorCompletionKind.tag,
    detail: 'Embedded CSS stylesheet',
  ),
  EditorCompletionItem(
    label: '<link>',
    insertText: '<link rel="stylesheet" href="$_inputTail',
    cursorBackOffset: _inputTail.length,
    kind: EditorCompletionKind.tag,
    detail: 'External resource link',
  ),
];

const List<EditorCompletionItem> _cssCatalog = <EditorCompletionItem>[
  EditorCompletionItem(
    label: 'display: flex;',
    insertText: 'display: flex;',
    kind: EditorCompletionKind.keyword,
    detail: 'Flexbox layout container',
  ),
  EditorCompletionItem(
    label: 'display: grid;',
    insertText: 'display: grid;',
    kind: EditorCompletionKind.keyword,
    detail: 'CSS Grid layout container',
  ),
  EditorCompletionItem(
    label: 'grid-template-columns:',
    insertText: 'grid-template-columns: ',
    kind: EditorCompletionKind.keyword,
    detail: 'Define grid column tracks',
  ),
  EditorCompletionItem(
    label: 'border-radius:',
    insertText: 'border-radius: ',
    kind: EditorCompletionKind.keyword,
    detail: 'Round element corners',
  ),
  EditorCompletionItem(
    label: 'background:',
    insertText: 'background: ',
    kind: EditorCompletionKind.keyword,
    detail: 'Element background shorthand',
  ),
  EditorCompletionItem(
    label: 'transition:',
    insertText: 'transition: ',
    kind: EditorCompletionKind.keyword,
    detail: 'Animate property changes',
  ),
  EditorCompletionItem(
    label: '@media',
    insertText: '@media (max-width: 768px) {\n  $_closeBraceNewline',
    cursorBackOffset: _closeBraceNewline.length,
    kind: EditorCompletionKind.snippet,
    detail: 'Responsive media query',
  ),
];

const List<EditorCompletionItem> _markdownCatalog = <EditorCompletionItem>[
  EditorCompletionItem(
    label: '# ',
    insertText: '# ',
    kind: EditorCompletionKind.markdown,
    detail: 'Level 1 heading',
  ),
  EditorCompletionItem(
    label: '## ',
    insertText: '## ',
    kind: EditorCompletionKind.markdown,
    detail: 'Level 2 heading',
  ),
  EditorCompletionItem(
    label: '- [ ] ',
    insertText: '- [ ] ',
    kind: EditorCompletionKind.markdown,
    detail: 'Task checklist item',
  ),
  EditorCompletionItem(
    label: '```',
    insertText: '```\n$_mdFenceTail',
    cursorBackOffset: _mdFenceTail.length,
    kind: EditorCompletionKind.markdown,
    detail: 'Fenced code block',
  ),
  EditorCompletionItem(
    label: '| col | col |',
    insertText: '| col | col |\n| --- | --- |\n|  |  |',
    kind: EditorCompletionKind.markdown,
    detail: 'Markdown table block',
  ),
  EditorCompletionItem(
    label: '[label](url)',
    insertText: '[label$_mdLinkTail',
    cursorBackOffset: _mdLinkTail.length,
    kind: EditorCompletionKind.markdown,
    detail: 'Inline hyperlink',
  ),
];

const List<EditorCompletionItem> _shellCatalog = <EditorCompletionItem>[
  EditorCompletionItem(
    label: 'set -euo pipefail',
    insertText: 'set -euo pipefail',
    kind: EditorCompletionKind.snippet,
    detail: 'Strict bash error handling',
  ),
  EditorCompletionItem(
    label: 'export',
    insertText: 'export ',
    kind: EditorCompletionKind.keyword,
    detail: 'Export environment variable',
  ),
  EditorCompletionItem(
    label: 'local',
    insertText: 'local ',
    kind: EditorCompletionKind.keyword,
    detail: 'Function-local variable',
  ),
  EditorCompletionItem(
    label: 'function',
    insertText: 'function name() {\n  $_closeBraceNewline',
    cursorBackOffset: _closeBraceNewline.length,
    kind: EditorCompletionKind.snippet,
    detail: 'Shell function block',
  ),
  EditorCompletionItem(
    label: 'if',
    insertText: 'if [  ]; then\n  \nfi',
    kind: EditorCompletionKind.keyword,
    detail: 'Conditional block',
  ),
  EditorCompletionItem(
    label: 'for',
    insertText: 'for item in ; do\n  \ndone',
    kind: EditorCompletionKind.keyword,
    detail: 'For-in iteration loop',
  ),
  EditorCompletionItem(
    label: 'echo',
    insertText: 'echo ""',
    cursorBackOffset: 1,
    kind: EditorCompletionKind.builtin,
    detail: 'Print line to stdout',
  ),
];

const List<EditorCompletionItem> _tomlCatalog = <EditorCompletionItem>[
  EditorCompletionItem(
    label: '[package]',
    insertText: '[package]\nname = ""',
    kind: EditorCompletionKind.snippet,
    detail: 'Package metadata section',
  ),
  EditorCompletionItem(
    label: '[dependencies]',
    insertText: '[dependencies]\n',
    kind: EditorCompletionKind.snippet,
    detail: 'Dependency table header',
  ),
  EditorCompletionItem(
    label: 'version',
    insertText: 'version = ""',
    cursorBackOffset: 1,
    kind: EditorCompletionKind.keyword,
    detail: 'Semantic version field',
  ),
  EditorCompletionItem(
    label: 'enabled',
    insertText: 'enabled = true',
    kind: EditorCompletionKind.keyword,
    detail: 'Boolean feature toggle',
  ),
  EditorCompletionItem(
    label: 'default',
    insertText: 'default = ',
    kind: EditorCompletionKind.keyword,
    detail: 'Default setting value',
  ),
];

const List<EditorCompletionItem> _yamlCatalog = <EditorCompletionItem>[
  EditorCompletionItem(
    label: 'name:',
    insertText: 'name: ',
    kind: EditorCompletionKind.keyword,
    detail: 'Resource or job name',
  ),
  EditorCompletionItem(
    label: 'version:',
    insertText: 'version: ',
    kind: EditorCompletionKind.keyword,
    detail: 'Schema or app version',
  ),
  EditorCompletionItem(
    label: 'services:',
    insertText: 'services:\n  ',
    kind: EditorCompletionKind.keyword,
    detail: 'Service definitions map',
  ),
  EditorCompletionItem(
    label: 'steps:',
    insertText: 'steps:\n  - ',
    kind: EditorCompletionKind.keyword,
    detail: 'Ordered step sequence',
  ),
  EditorCompletionItem(
    label: 'env:',
    insertText: 'env:\n  ',
    kind: EditorCompletionKind.keyword,
    detail: 'Environment variables map',
  ),
  EditorCompletionItem(
    label: 'true',
    insertText: 'true',
    kind: EditorCompletionKind.keyword,
    detail: 'Boolean true literal',
  ),
  EditorCompletionItem(
    label: 'false',
    insertText: 'false',
    kind: EditorCompletionKind.keyword,
    detail: 'Boolean false literal',
  ),
];

const List<EditorCompletionItem> _sqlCatalog = <EditorCompletionItem>[
  EditorCompletionItem(
    label: 'SELECT',
    insertText: 'SELECT ',
    kind: EditorCompletionKind.keyword,
    detail: 'Project columns',
  ),
  EditorCompletionItem(
    label: 'FROM',
    insertText: 'FROM ',
    kind: EditorCompletionKind.keyword,
    detail: 'Target table source',
  ),
  EditorCompletionItem(
    label: 'WHERE',
    insertText: 'WHERE ',
    kind: EditorCompletionKind.keyword,
    detail: 'Filter predicate',
  ),
  EditorCompletionItem(
    label: 'JOIN',
    insertText: 'JOIN ',
    kind: EditorCompletionKind.keyword,
    detail: 'Inner table join',
  ),
  EditorCompletionItem(
    label: 'GROUP BY',
    insertText: 'GROUP BY ',
    kind: EditorCompletionKind.keyword,
    detail: 'Aggregate grouping keys',
  ),
  EditorCompletionItem(
    label: 'ORDER BY',
    insertText: 'ORDER BY ',
    kind: EditorCompletionKind.keyword,
    detail: 'Sort result rows',
  ),
  EditorCompletionItem(
    label: 'INSERT INTO',
    insertText: 'INSERT INTO ',
    kind: EditorCompletionKind.keyword,
    detail: 'Insert rows into table',
  ),
  EditorCompletionItem(
    label: 'CREATE TABLE',
    insertText: 'CREATE TABLE ',
    kind: EditorCompletionKind.keyword,
    detail: 'Define relational table',
  ),
  EditorCompletionItem(
    label: 'LIMIT',
    insertText: 'LIMIT ',
    kind: EditorCompletionKind.keyword,
    detail: 'Cap returned row count',
  ),
];

const List<EditorCompletionItem> _wgslCatalog = <EditorCompletionItem>[
  EditorCompletionItem(
    label: '@compute',
    insertText: '@compute @workgroup_size(64)\n',
    kind: EditorCompletionKind.snippet,
    detail: 'Compute shader entrypoint',
  ),
  EditorCompletionItem(
    label: 'fn',
    insertText: 'fn name() {\n    $_closeBraceNewline',
    cursorBackOffset: _closeBraceNewline.length,
    kind: EditorCompletionKind.keyword,
    detail: 'Shader function',
  ),
  EditorCompletionItem(
    label: 'struct',
    insertText: 'struct ',
    kind: EditorCompletionKind.keyword,
    detail: 'Buffer struct layout',
  ),
  EditorCompletionItem(
    label: 'var<storage, read>',
    insertText: 'var<storage, read> ',
    kind: EditorCompletionKind.keyword,
    detail: 'Read-only storage buffer',
  ),
  EditorCompletionItem(
    label: 'vec4<f32>',
    insertText: 'vec4<f32>',
    kind: EditorCompletionKind.builtin,
    detail: '4-lane float32 vector',
  ),
  EditorCompletionItem(
    label: 'return',
    insertText: 'return ',
    kind: EditorCompletionKind.keyword,
    detail: 'Return from function',
  ),
];

const List<EditorCompletionItem> _genericBraceCatalog = <EditorCompletionItem>[
  EditorCompletionItem(
    label: 'class',
    insertText: 'class ',
    kind: EditorCompletionKind.keyword,
    detail: 'Class declaration',
  ),
  EditorCompletionItem(
    label: 'struct',
    insertText: 'struct ',
    kind: EditorCompletionKind.keyword,
    detail: 'Struct declaration',
  ),
  EditorCompletionItem(
    label: 'enum',
    insertText: 'enum ',
    kind: EditorCompletionKind.keyword,
    detail: 'Enum declaration',
  ),
  EditorCompletionItem(
    label: 'return',
    insertText: 'return ',
    kind: EditorCompletionKind.keyword,
    detail: 'Return value',
  ),
  EditorCompletionItem(
    label: 'switch',
    insertText: 'switch () {\n    $_closeBraceNewline',
    cursorBackOffset: _closeBraceNewline.length,
    kind: EditorCompletionKind.keyword,
    detail: 'Switch statement',
  ),
];
