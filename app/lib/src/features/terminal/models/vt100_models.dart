import 'dart:convert';
import 'dart:ui';

/// Centralized wire keys and attribute bitmasks matching `flm_agent::terminal::vt100_emulator`.
abstract final class Vt100WireProtocol {
  static const String frameTypeVt100 = 'vt100_frame';
  static const String ctrlPrefix = '\u0000';
  static const String enginePtyHost = 'pty_host';
  static const String modeVt100 = 'vt100';

  static const int flagBold = 1 << 0;
  static const int flagDim = 1 << 1;
  static const int flagItalic = 1 << 2;
  static const int flagUnderline = 1 << 3;
  static const int flagInverse = 1 << 4;

  static const List<Color> ansi16Palette = <Color>[
    Color(0xFF1E1310),
    Color(0xFFE05A47),
    Color(0xFF6BBD78),
    Color(0xFFE3B341),
    Color(0xFF6A9FB5),
    Color(0xFFC87D9B),
    Color(0xFF6EC1B8),
    Color(0xFFD8C9C3),
    Color(0xFF7A665E),
    Color(0xFFF06255),
    Color(0xFF85D491),
    Color(0xFFF0C659),
    Color(0xFF87B8CC),
    Color(0xFFDE97B4),
    Color(0xFF8CD9D1),
    Color(0xFFF3EAE6),
  ];

  static const List<int> cubeLevels = <int>[0, 95, 135, 175, 215, 255];

  static Color resolveXtermIndex(int idx) {
    final int clamped = idx.clamp(0, 255);
    if (clamped < 16) {
      return ansi16Palette[clamped];
    }
    if (clamped < 232) {
      final int cube = clamped - 16;
      final int r = cubeLevels[(cube ~/ 36) % 6];
      final int g = cubeLevels[(cube ~/ 6) % 6];
      final int b = cubeLevels[cube % 6];
      return Color.fromARGB(0xFF, r, g, b);
    }
    final int gray = 8 + (clamped - 232) * 10;
    return Color.fromARGB(0xFF, gray, gray, gray);
  }

  /// Returns the terminal cell column width (`1` or `2`) of Unicode codepoint [rune].
  static int runeColumnWidth(int rune) {
    if (rune < 0x1100) {
      return 1;
    }
    final bool isWide = (rune >= 0x1100 && rune <= 0x115F) ||
        (rune >= 0x2600 && rune <= 0x27BF) ||
        (rune >= 0x2E80 && rune <= 0xA4CF && rune != 0x303F) ||
        (rune >= 0xAC00 && rune <= 0xD7A3) ||
        (rune >= 0xF900 && rune <= 0xFAFF) ||
        (rune >= 0xFE10 && rune <= 0xFE6F) ||
        (rune >= 0xFF01 && rune <= 0xFF60) ||
        (rune >= 0xFFE0 && rune <= 0xFFE6) ||
        (rune >= 0x1F300 && rune <= 0x1FAFF) ||
        (rune >= 0x20000 && rune <= 0x3FFFD);
    return isWide ? 2 : 1;
  }
}

/// 0-indexed `(row, col)` coordinate in the `VT100` viewport grid.
final class Vt100CellCoord {
  final int row;
  final int col;

  const Vt100CellCoord({required this.row, required this.col});

  bool isBefore(Vt100CellCoord other) =>
      row < other.row || (row == other.row && col < other.col);

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is Vt100CellCoord && other.row == row && other.col == col);

  @override
  int get hashCode => Object.hash(row, col);
}

/// Visual cursor geometry requested via `DECSCUSR`.
enum Vt100CursorShape {
  block(wireName: 'block'),
  underline(wireName: 'underline'),
  bar(wireName: 'bar');

  final String wireName;

  const Vt100CursorShape({required this.wireName});

  static Vt100CursorShape fromWire(String? raw) => switch (raw) {
        'underline' => Vt100CursorShape.underline,
        'bar' => Vt100CursorShape.bar,
        _ => Vt100CursorShape.block,
      };
}

/// Active mouse tracking protocol exposed by `Vt100Emulator`.
enum Vt100MouseMode {
  none(wireName: 'none', reportsPointer: false),
  press(wireName: 'press', reportsPointer: true),
  pressRelease(wireName: 'press_release', reportsPointer: true),
  buttonMotion(wireName: 'button_motion', reportsPointer: true),
  anyMotion(wireName: 'any_motion', reportsPointer: true);

  final String wireName;
  final bool reportsPointer;

  const Vt100MouseMode({
    required this.wireName,
    required this.reportsPointer,
  });

  bool get reportsDrag =>
      this == Vt100MouseMode.buttonMotion || this == Vt100MouseMode.anyMotion;

  bool get reportsHover => this == Vt100MouseMode.anyMotion;

  static Vt100MouseMode fromWire(String? raw) => switch (raw) {
        'press' => Vt100MouseMode.press,
        'press_release' => Vt100MouseMode.pressRelease,
        'button_motion' => Vt100MouseMode.buttonMotion,
        'any_motion' => Vt100MouseMode.anyMotion,
        _ => Vt100MouseMode.none,
      };
}

/// Logical key identifier matching `flm_agent::terminal::Vt100Key`.
enum Vt100KeyKind {
  up(wireKind: 'up'),
  down(wireKind: 'down'),
  right(wireKind: 'right'),
  left(wireKind: 'left'),
  home(wireKind: 'home'),
  end(wireKind: 'end'),
  pageUp(wireKind: 'page_up'),
  pageDown(wireKind: 'page_down'),
  insert(wireKind: 'insert'),
  delete(wireKind: 'delete'),
  backspace(wireKind: 'backspace'),
  tab(wireKind: 'tab'),
  backTab(wireKind: 'back_tab'),
  enter(wireKind: 'enter'),
  escape(wireKind: 'escape'),
  functionKey(wireKind: 'function'),
  character(wireKind: 'char');

  final String wireKind;

  const Vt100KeyKind({required this.wireKind});
}

/// Pointer button identifier matching `flm_agent::terminal::Vt100MouseButton`.
enum Vt100MouseButtonKind {
  left(wireName: 'left'),
  middle(wireName: 'middle'),
  right(wireName: 'right'),
  none(wireName: 'none');

  final String wireName;

  const Vt100MouseButtonKind({required this.wireName});
}

/// Pointer action identifier matching `flm_agent::terminal::Vt100MouseAction`.
enum Vt100MouseActionKind {
  press(wireName: 'press'),
  release(wireName: 'release'),
  drag(wireName: 'drag'),
  move(wireName: 'move'),
  wheelUp(wireName: 'wheel_up'),
  wheelDown(wireName: 'wheel_down');

  final String wireName;

  const Vt100MouseActionKind({required this.wireName});
}

/// Sealed cell color specification mapped from `Vt100Color`.
sealed class Vt100ColorSpec {
  const Vt100ColorSpec();

  Color resolve({required Color defaultColor});

  static Vt100ColorSpec fromJson(Object? raw) {
    if (raw is! Map<String, dynamic>) {
      return const Vt100DefaultColor();
    }
    return switch (raw['t'] as String?) {
      'idx' => Vt100IndexedColor((raw['i'] as num?)?.toInt() ?? 0),
      'rgb' => Vt100RgbColor(
          r: (raw['r'] as num?)?.toInt() ?? 0,
          g: (raw['g'] as num?)?.toInt() ?? 0,
          b: (raw['b'] as num?)?.toInt() ?? 0,
        ),
      _ => const Vt100DefaultColor(),
    };
  }
}

final class Vt100DefaultColor extends Vt100ColorSpec {
  const Vt100DefaultColor();

  @override
  Color resolve({required Color defaultColor}) => defaultColor;

  @override
  bool operator ==(Object other) => other is Vt100DefaultColor;

  @override
  int get hashCode => 0;
}

final class Vt100IndexedColor extends Vt100ColorSpec {
  final int index;

  const Vt100IndexedColor(this.index);

  @override
  Color resolve({required Color defaultColor}) =>
      Vt100WireProtocol.resolveXtermIndex(index);

  @override
  bool operator ==(Object other) =>
      other is Vt100IndexedColor && other.index == index;

  @override
  int get hashCode => Object.hash(1, index);
}

final class Vt100RgbColor extends Vt100ColorSpec {
  final int r;
  final int g;
  final int b;

  const Vt100RgbColor({
    required this.r,
    required this.g,
    required this.b,
  });

  @override
  Color resolve({required Color defaultColor}) => Color.fromARGB(
        0xFF,
        r.clamp(0, 255),
        g.clamp(0, 255),
        b.clamp(0, 255),
      );

  @override
  bool operator ==(Object other) =>
      other is Vt100RgbColor && other.r == r && other.g == g && other.b == b;

  @override
  int get hashCode => Object.hash(2, r, g, b);
}

/// Contiguous styled cell run within a single `VT100` screen row.
final class Vt100Span {
  final String text;
  final int cols;
  final Vt100ColorSpec fg;
  final Vt100ColorSpec bg;
  final int flags;

  const Vt100Span({
    required this.text,
    required this.cols,
    this.fg = const Vt100DefaultColor(),
    this.bg = const Vt100DefaultColor(),
    this.flags = 0,
  });

  bool get isBold => (flags & Vt100WireProtocol.flagBold) != 0;
  bool get isDim => (flags & Vt100WireProtocol.flagDim) != 0;
  bool get isItalic => (flags & Vt100WireProtocol.flagItalic) != 0;
  bool get isUnderline => (flags & Vt100WireProtocol.flagUnderline) != 0;
  bool get isInverse => (flags & Vt100WireProtocol.flagInverse) != 0;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is Vt100Span &&
          other.text == text &&
          other.cols == cols &&
          other.fg == fg &&
          other.bg == bg &&
          other.flags == flags);

  @override
  int get hashCode => Object.hash(text, cols, fg, bg, flags);

  factory Vt100Span.fromJson(Map<String, dynamic> json) {
    final String rawText = json['text'] as String? ?? '';
    return Vt100Span(
      text: rawText,
      cols: (json['cols'] as num?)?.toInt() ?? rawText.length,
      fg: Vt100ColorSpec.fromJson(json['fg']),
      bg: Vt100ColorSpec.fromJson(json['bg']),
      flags: (json['flags'] as num?)?.toInt() ?? 0,
    );
  }
}

/// Complete, cell-accurate frame snapshot of a live `Vt100Emulator` viewport.
final class Vt100FrameSnapshot {
  final int seq;
  final int cols;
  final int rows;
  final int cursorRow;
  final int cursorCol;
  final bool cursorWide;
  final bool cursorVisible;
  final Vt100CursorShape cursorShape;
  final bool cursorBlink;
  final bool alternateScreen;
  final bool applicationCursor;
  final bool applicationKeypad;
  final bool bracketedPaste;
  final Vt100MouseMode mouseMode;
  final bool sgrMouse;
  final String title;
  final String? cwd;
  final int bellCount;
  final int clipboardSeq;
  final String? clipboardOsc52;
  final int scrollbackLen;
  final int scrollbackOffset;
  final bool processAlive;
  final int? exitCode;
  final List<List<Vt100Span>> rowsData;

  const Vt100FrameSnapshot({
    required this.seq,
    required this.cols,
    required this.rows,
    required this.cursorRow,
    required this.cursorCol,
    this.cursorWide = false,
    required this.cursorVisible,
    required this.cursorShape,
    required this.cursorBlink,
    required this.alternateScreen,
    required this.applicationCursor,
    required this.applicationKeypad,
    required this.bracketedPaste,
    required this.mouseMode,
    required this.sgrMouse,
    required this.title,
    this.cwd,
    required this.bellCount,
    this.clipboardSeq = 0,
    this.clipboardOsc52,
    required this.scrollbackLen,
    required this.scrollbackOffset,
    required this.processAlive,
    this.exitCode,
    required this.rowsData,
  });

  /// Renders visible rows as trailing-whitespace-trimmed plain text separated by `\n`.
  String plainText() => rowsData
      .map(
        (List<Vt100Span> row) =>
            row.map((Vt100Span s) => s.text).join().trimRight(),
      )
      .join('\n');

  /// Counts case-insensitive substring occurrences of [normalizedQuery] across visible rows.
  int countMatches(String normalizedQuery) {
    if (normalizedQuery.isEmpty) {
      return 0;
    }
    int matches = 0;
    for (final List<Vt100Span> row in rowsData) {
      final String rowLower =
          row.map((Vt100Span s) => s.text).join().toLowerCase();
      int from = 0;
      while (true) {
        final int hit = rowLower.indexOf(normalizedQuery, from);
        if (hit < 0) {
          break;
        }
        matches++;
        from = hit + normalizedQuery.length;
      }
    }
    return matches;
  }

  /// Extracts plain text covered by the inclusive terminal-column cell selection `[a, b]`,
  /// honoring 2-column CJK/emoji cells and preserving UTF-16 surrogate pairs intact.
  String extractSelection(Vt100CellCoord a, Vt100CellCoord b) {
    final (Vt100CellCoord start, Vt100CellCoord end) =
        a.isBefore(b) ? (a, b) : (b, a);
    final List<String> outLines = <String>[];
    final int firstRow = start.row.clamp(0, rowsData.length);
    final int lastRow = end.row.clamp(-1, rowsData.length - 1);
    for (int r = firstRow; r <= lastRow; r++) {
      final int startCol = r == start.row ? start.col : 0;
      final int endColInclusive = r == end.row ? end.col : cols;
      final StringBuffer rowBuf = StringBuffer();
      int colCursor = 0;
      for (final Vt100Span s in rowsData[r]) {
        for (final int rune in s.text.runes) {
          final int w = Vt100WireProtocol.runeColumnWidth(rune);
          final int nextCol = colCursor + w;
          if (nextCol > startCol && colCursor <= endColInclusive) {
            rowBuf.write(String.fromCharCode(rune));
          }
          colCursor = nextCol;
        }
      }
      outLines.add(rowBuf.toString().trimRight());
    }
    return outLines.join('\n').trimRight();
  }

  static Vt100FrameSnapshot? tryParseJson(String rawJson) {
    if (rawJson.isEmpty) {
      return null;
    }
    try {
      final Object? decoded = jsonDecode(rawJson);
      if (decoded is! Map<String, dynamic>) {
        return null;
      }
      if (decoded['frame_type'] != Vt100WireProtocol.frameTypeVt100) {
        return null;
      }
      return Vt100FrameSnapshot.fromJson(decoded);
    } on FormatException {
      return null;
    }
  }

  factory Vt100FrameSnapshot.fromJson(Map<String, dynamic> json) {
    final List<Object?> rawRows =
        json['rows_data'] as List<Object?>? ?? const <Object?>[];
    final List<List<Vt100Span>> parsedRows = rawRows.map((Object? r) {
      if (r is! List<Object?>) {
        return const <Vt100Span>[];
      }
      return r
          .whereType<Map<String, dynamic>>()
          .map(Vt100Span.fromJson)
          .toList(growable: false);
    }).toList(growable: false);
    return Vt100FrameSnapshot(
      seq: (json['seq'] as num?)?.toInt() ?? 0,
      cols: (json['cols'] as num?)?.toInt() ?? 80,
      rows: (json['rows'] as num?)?.toInt() ?? 24,
      cursorRow: (json['cursor_row'] as num?)?.toInt() ?? 0,
      cursorCol: (json['cursor_col'] as num?)?.toInt() ?? 0,
      cursorWide: json['cursor_wide'] as bool? ?? false,
      cursorVisible: json['cursor_visible'] as bool? ?? true,
      cursorShape: Vt100CursorShape.fromWire(json['cursor_shape'] as String?),
      cursorBlink: json['cursor_blink'] as bool? ?? false,
      alternateScreen: json['alternate_screen'] as bool? ?? false,
      applicationCursor: json['application_cursor'] as bool? ?? false,
      applicationKeypad: json['application_keypad'] as bool? ?? false,
      bracketedPaste: json['bracketed_paste'] as bool? ?? false,
      mouseMode: Vt100MouseMode.fromWire(json['mouse_mode'] as String?),
      sgrMouse: json['sgr_mouse'] as bool? ?? false,
      title: json['title'] as String? ?? '',
      cwd: json['cwd'] as String?,
      bellCount: (json['bell_count'] as num?)?.toInt() ?? 0,
      clipboardSeq: (json['clipboard_seq'] as num?)?.toInt() ??
          (json['clipboard_osc52'] != null ? 1 : 0),
      clipboardOsc52: json['clipboard_osc52'] as String?,
      scrollbackLen: (json['scrollback_len'] as num?)?.toInt() ?? 0,
      scrollbackOffset: (json['scrollback_offset'] as num?)?.toInt() ?? 0,
      processAlive: json['process_alive'] as bool? ?? true,
      exitCode: (json['exit_code'] as num?)?.toInt(),
      rowsData: parsedRows,
    );
  }
}

/// Modifier flags accompanying a structured key or pointer input event.
final class Vt100ModifiersSpec {
  final bool shift;
  final bool alt;
  final bool ctrl;

  const Vt100ModifiersSpec({
    this.shift = false,
    this.alt = false,
    this.ctrl = false,
  });

  Map<String, dynamic> toJson() => <String, dynamic>{
        'shift': shift,
        'alt': alt,
        'ctrl': ctrl,
      };
}

/// Sealed structured input packet serialized to `\0`-prefixed Rust `Vt100InputEvent` JSON.
sealed class Vt100InputPacket {
  const Vt100InputPacket();

  Map<String, dynamic> toJson();

  String toFfiControlPayload() =>
      '${Vt100WireProtocol.ctrlPrefix}${jsonEncode(toJson())}';
}

final class Vt100RawInput extends Vt100InputPacket {
  final String data;

  const Vt100RawInput(this.data);

  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        'op': 'raw',
        'data': data,
      };
}

final class Vt100KeyInput extends Vt100InputPacket {
  final Vt100KeyKind kind;
  final String? character;
  final int? functionNumber;
  final Vt100ModifiersSpec modifiers;

  const Vt100KeyInput({
    required this.kind,
    this.character,
    this.functionNumber,
    this.modifiers = const Vt100ModifiersSpec(),
  });

  @override
  Map<String, dynamic> toJson() {
    final Map<String, dynamic> keyObj = switch (kind) {
      Vt100KeyKind.character => <String, dynamic>{
          'kind': kind.wireKind,
          'value': character ?? '',
        },
      Vt100KeyKind.functionKey => <String, dynamic>{
          'kind': kind.wireKind,
          'value': functionNumber ?? 1,
        },
      _ => <String, dynamic>{'kind': kind.wireKind},
    };
    return <String, dynamic>{
      'op': 'key',
      'key': keyObj,
      'modifiers': modifiers.toJson(),
    };
  }
}

final class Vt100PasteInput extends Vt100InputPacket {
  final String text;

  const Vt100PasteInput(this.text);

  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        'op': 'paste',
        'text': text,
      };
}

final class Vt100MouseInput extends Vt100InputPacket {
  final Vt100MouseActionKind action;
  final Vt100MouseButtonKind button;
  final int col;
  final int row;
  final Vt100ModifiersSpec modifiers;

  const Vt100MouseInput({
    required this.action,
    this.button = Vt100MouseButtonKind.left,
    required this.col,
    required this.row,
    this.modifiers = const Vt100ModifiersSpec(),
  });

  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        'op': 'mouse',
        'action': action.wireName,
        'button': button.wireName,
        'col': col.clamp(0, 65535),
        'row': row.clamp(0, 65535),
        'modifiers': modifiers.toJson(),
      };
}

final class Vt100ScrollInput extends Vt100InputPacket {
  final int delta;

  const Vt100ScrollInput(this.delta);

  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        'op': 'scroll',
        'delta': delta,
      };
}

final class Vt100SetShareInput extends Vt100InputPacket {
  final bool shared;

  const Vt100SetShareInput({required this.shared});

  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        'op': 'set_share',
        'shared': shared,
      };
}
