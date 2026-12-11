#![forbid(unsafe_code)]
//! Named constants for constrained decoding, JSON syntax, and schema representation.

/// Bits in a `u64` word for token bitmasks.
pub const BITS_PER_U64: usize = 64;

/// Bits in a standard byte.
pub const BITS_PER_BYTE: usize = 8;

/// Bytes in a `u64` word (`64 / 8 = 8`).
pub const BYTES_PER_U64: usize = 8;

/// Bit shift count for division/multiplication by 64 bits (`2^6 = 64`).
pub const BITS_SHIFT_U64: usize = 6;

/// Standard vocabulary size for Bailing / Flm-8b.
pub const DEFAULT_VOCAB_SIZE_BAILING: usize = 157_184;

/// Estimated storage bytes for 157,184-element bitmask (157,184 / 8 = 19,648 bytes = ~19.2 KiB).
pub const ESTIMATED_BYTES_PER_STATE_157K: usize = 19_648;

/// JSON structural character constants.
pub const CHAR_OPEN_BRACE: char = '{';
/// Closing brace character.
pub const CHAR_CLOSE_BRACE: char = '}';
/// Opening bracket character.
pub const CHAR_OPEN_BRACKET: char = '[';
/// Closing bracket character.
pub const CHAR_CLOSE_BRACKET: char = ']';
/// Double quote character.
pub const CHAR_QUOTE: char = '"';
/// Colon character.
pub const CHAR_COLON: char = ':';
/// Comma character.
pub const CHAR_COMMA: char = ',';
/// Backslash escape character.
pub const CHAR_BACKSLASH: char = '\\';
/// Minus sign character.
pub const CHAR_MINUS: char = '-';
/// Plus sign character.
pub const CHAR_PLUS: char = '+';
/// Decimal dot character.
pub const CHAR_DOT: char = '.';
/// Lowercase exponent character.
pub const CHAR_EXP_LOWER: char = 'e';
/// Uppercase exponent character.
pub const CHAR_EXP_UPPER: char = 'E';
/// Forward slash character.
pub const CHAR_SLASH: char = '/';
/// Lowercase b escape character.
pub const CHAR_B: char = 'b';
/// Lowercase f escape character.
pub const CHAR_F: char = 'f';
/// Lowercase n escape character.
pub const CHAR_N: char = 'n';
/// Lowercase r escape character.
pub const CHAR_R: char = 'r';
/// Lowercase t escape character.
pub const CHAR_T: char = 't';
/// Lowercase u unicode escape character.
pub const CHAR_U: char = 'u';
/// Space whitespace character.
pub const CHAR_SPACE: char = ' ';
/// Tab whitespace character.
pub const CHAR_TAB: char = '\t';
/// Newline whitespace character.
pub const CHAR_NEWLINE: char = '\n';
/// Carriage return whitespace character.
pub const CHAR_CR: char = '\r';

/// JSON Schema keywords and property names.
pub const KEY_TYPE: &str = "type";
/// Properties keyword.
pub const KEY_PROPERTIES: &str = "properties";
/// Required keyword.
pub const KEY_REQUIRED: &str = "required";
/// Additional properties keyword.
pub const KEY_ADDITIONAL_PROPERTIES: &str = "additionalProperties";
/// Items keyword.
pub const KEY_ITEMS: &str = "items";
/// Enum keyword.
pub const KEY_ENUM: &str = "enum";
/// Const keyword.
pub const KEY_CONST: &str = "const";
/// Minimum items keyword.
pub const KEY_MIN_ITEMS: &str = "minItems";
/// Maximum items keyword.
pub const KEY_MAX_ITEMS: &str = "maxItems";
/// Minimum length keyword.
pub const KEY_MIN_LENGTH: &str = "minLength";
/// Maximum length keyword.
pub const KEY_MAX_LENGTH: &str = "maxLength";
/// Minimum value keyword.
pub const KEY_MINIMUM: &str = "minimum";
/// Maximum value keyword.
pub const KEY_MAXIMUM: &str = "maximum";
/// `anyOf` keyword.
pub const KEY_ANY_OF: &str = "anyOf";
/// `oneOf` keyword.
pub const KEY_ONE_OF: &str = "oneOf";
/// Description keyword.
pub const KEY_DESCRIPTION: &str = "description";
/// Title keyword.
pub const KEY_TITLE: &str = "title";

/// Schema type values.
pub const TYPE_OBJECT: &str = "object";
/// Array type name.
pub const TYPE_ARRAY: &str = "array";
/// String type name.
pub const TYPE_STRING: &str = "string";
/// Integer type name.
pub const TYPE_INTEGER: &str = "integer";
/// Number type name.
pub const TYPE_NUMBER: &str = "number";
/// Boolean type name.
pub const TYPE_BOOLEAN: &str = "boolean";
/// Null type name.
pub const TYPE_NULL: &str = "null";
/// JSON object type name.
pub const TYPE_JSON_OBJECT: &str = "json_object";

/// JSON literal tokens.
pub const LITERAL_TRUE: &str = "true";
/// False literal text.
pub const LITERAL_FALSE: &str = "false";
/// Null literal text.
pub const LITERAL_NULL: &str = "null";

/// Number of characters in `true` literal.
pub const LEN_TRUE: usize = 4;
/// Number of characters in `false` literal.
pub const LEN_FALSE: usize = 5;
/// Number of characters in `null` literal.
pub const LEN_NULL: usize = 4;
/// Number of hex digits in standard Unicode `\uXXXX` escape sequence.
pub const UNICODE_ESCAPE_HEX_DIGITS: u8 = 4;

/// Maximum fractional digits allowed during constrained number decoding to prevent infinite loops.
pub const MAX_FRACTIONAL_DIGITS: usize = 6;

/// Maximum integer digits allowed during constrained integer/number decoding.
pub const MAX_INTEGER_DIGITS: usize = 9;

/// Maximum exponent digits allowed during constrained number decoding.
pub const MAX_EXPONENT_DIGITS: usize = 3;
