#![forbid(unsafe_code)]
//! Pushdown automaton frame hierarchy and stage definitions.

use crate::constrained::{
    constants::{MAX_EXPONENT_DIGITS, MAX_FRACTIONAL_DIGITS, MAX_INTEGER_DIGITS},
    schema::{ArraySchema, IntegerSchema, NumberSchema, ObjectSchema, SchemaNode, StringSchema},
};

/// Parsing frame in the automaton pushdown stack.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Frame {
    /// Object structural frame.
    Object(ObjectFrameState),
    /// Array structural frame.
    Array(ArrayFrameState),
    /// String primitive frame.
    String(StringFrameState),
    /// Integer primitive frame.
    Integer(IntegerFrameState),
    /// Number primitive frame.
    Number(NumberFrameState),
    /// Boolean primitive frame.
    Boolean(BooleanFrameState),
    /// Null primitive frame.
    Null(NullFrameState),
    /// Union alternative branches frame (`anyOf` / `oneOf`).
    Union(UnionFrameState),
    /// Untyped JSON frame matching any value.
    Any(AnyFrameState),
}

/// State tracking an Object being parsed.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ObjectFrameState {
    /// Associated object schema constraints.
    pub schema: ObjectSchema,
    /// Current stage of object parsing.
    pub stage: ObjectStage,
    /// Property keys emitted so far.
    pub emitted_keys: Vec<String>,
    /// Active property key being parsed.
    pub current_key: Option<String>,
}

/// Object parsing stage.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ObjectStage {
    /// Expecting `{` or key quote `"` or `}`.
    ExpectOpenOrKeyOrClose,
    /// Expecting key quote `"` or `}`.
    ExpectKeyOrClose,
    /// Expecting key quote `"` only (after comma).
    ExpectKey,
    /// Inside key literal with partial content.
    InsideKey {
        /// Partial key name accumulated so far.
        partial: String,
    },
    /// Encountered backslash `\` inside a key literal, expecting escape code.
    InsideKeyEscaped {
        /// Partial key name accumulated so far.
        partial: String,
    },
    /// Expecting colon separator `:`.
    ExpectColon,
    /// Expecting property value.
    ExpectValue,
    /// Expecting comma `,` or closing brace `}`.
    ExpectCommaOrClose,
}

impl ObjectFrameState {
    /// Check whether all required properties have been emitted.
    #[must_use]
    pub fn can_close(&self) -> bool {
        self.schema
            .required
            .iter()
            .all(|req| self.emitted_keys.contains(req))
    }

    /// Check whether additional properties can be added.
    #[must_use]
    pub fn can_add_more_properties(&self) -> bool {
        if self.schema.additional_properties {
            return true;
        }
        self.schema
            .properties
            .iter()
            .any(|(name, _)| !self.emitted_keys.contains(name))
    }

    /// Check whether candidate prefix matches an un-emitted property key.
    #[must_use]
    pub fn is_valid_key_prefix(&self, prefix: &str) -> bool {
        if self.schema.additional_properties {
            return true;
        }
        self.schema
            .properties
            .iter()
            .filter(|(name, _)| !self.emitted_keys.contains(name))
            .any(|(name, _)| name.starts_with(prefix))
    }

    /// Check whether completed key is permitted.
    #[must_use]
    pub fn is_valid_completed_key(&self, key: &str) -> bool {
        if self.emitted_keys.contains(&key.to_owned()) {
            return false;
        }
        if self.schema.additional_properties {
            return true;
        }
        self.schema.properties.iter().any(|(name, _)| name == key)
    }

    /// Resolve schema node for current property key.
    #[must_use]
    pub fn resolve_property_schema(&self) -> SchemaNode {
        if let Some(key) = &self.current_key {
            for (name, sub_node) in &self.schema.properties {
                if name == key {
                    return sub_node.clone();
                }
            }
        }
        SchemaNode::Any
    }
}

/// State tracking an Array being parsed.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ArrayFrameState {
    /// Associated array schema constraints.
    pub schema: ArraySchema,
    /// Current stage of array parsing.
    pub stage: ArrayStage,
    /// Count of elements emitted so far.
    pub item_count: usize,
}

/// Array parsing stage.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ArrayStage {
    /// Expecting `[` or element or `]`.
    ExpectOpenOrElementOrClose,
    /// Expecting element or `]`.
    ExpectElementOrClose,
    /// Expecting next element.
    ExpectElement,
    /// Expecting comma `,` or closing bracket `]`.
    ExpectCommaOrClose,
}

impl ArrayFrameState {
    /// Check whether array has reached minimum required item count.
    #[must_use]
    pub const fn can_close(&self) -> bool {
        match self.schema.min_items {
            Some(min) => self.item_count >= min,
            None => true,
        }
    }

    /// Check whether another element can be appended within max items bound.
    #[must_use]
    pub const fn can_add_item(&self) -> bool {
        match self.schema.max_items {
            Some(max) => self.item_count < max,
            None => true,
        }
    }

    /// Item schema for child elements.
    #[must_use]
    pub fn item_schema(&self) -> SchemaNode {
        self.schema
            .items
            .as_deref()
            .cloned()
            .unwrap_or(SchemaNode::Any)
    }
}

/// State tracking a String primitive being parsed.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StringFrameState {
    /// Associated string schema constraints.
    pub schema: StringSchema,
    /// Current stage of string parsing.
    pub stage: StringStage,
    /// Accumulated unescaped string contents.
    pub partial: String,
}

/// String parsing stage.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum StringStage {
    /// Expecting opening double quote `"`.
    ExpectOpenQuote,
    /// Inside string content before closing quote.
    InsideContent,
    /// Encountered backslash `\`, expecting escape code.
    Escaped,
    /// Parsing hexadecimal unicode escape digits.
    UnicodeEscape {
        /// Number of hex digits left to consume (1..=4).
        remaining_hex: u8,
    },
}

impl StringFrameState {
    /// Check whether candidate prefix is allowed by string schema.
    #[must_use]
    pub fn is_valid_prefix(&self, prefix: &str) -> bool {
        if let Some(max_len) = self.schema.max_length
            && prefix.chars().count() > max_len
        {
            return false;
        }
        if let Some(const_val) = &self.schema.const_value
            && !const_val.starts_with(prefix)
        {
            return false;
        }
        if let Some(enum_vals) = &self.schema.enum_values
            && !enum_vals.iter().any(|v| v.starts_with(prefix))
        {
            return false;
        }
        true
    }

    /// Check whether completed string satisfies all schema constraints.
    #[must_use]
    pub fn is_valid_completed(&self) -> bool {
        let val = &self.partial;
        if let Some(min_len) = self.schema.min_length
            && val.chars().count() < min_len
        {
            return false;
        }
        if let Some(max_len) = self.schema.max_length
            && val.chars().count() > max_len
        {
            return false;
        }
        if let Some(const_val) = &self.schema.const_value
            && val != const_val
        {
            return false;
        }
        if let Some(enum_vals) = &self.schema.enum_values
            && !enum_vals.iter().any(|v| v == val)
        {
            return false;
        }
        true
    }
}

/// State tracking an Integer primitive being parsed.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct IntegerFrameState {
    /// Associated integer schema constraints.
    pub schema: IntegerSchema,
    /// Current stage of integer parsing.
    pub stage: IntegerStage,
    /// Accumulated integer string characters.
    pub partial: String,
}

/// Integer parsing stage.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IntegerStage {
    /// Expecting optional `-` or first digit.
    Start,
    /// Encountered `-`, expecting first digit.
    Minus,
    /// Encountered `0`.
    Zero,
    /// Inside digits `1-9...`.
    Digits,
}

fn can_integer_prefix_reach_range(val: i64, min: Option<i64>, max: Option<i64>) -> bool {
    let (min_val, max_val) = match (min, max) {
        (Some(m), Some(x)) => (m, x),
        (Some(m), None) => (m, i64::MAX),
        (None, Some(x)) => (i64::MIN, x),
        (None, None) => (i64::MIN, i64::MAX),
    };

    if val == 0 {
        return min_val <= 0 && max_val >= 0;
    }

    if val > 0 {
        if max_val < 0 {
            return false;
        }
        let effective_min = min_val.max(0);
        let mut low = val;
        let mut high = val;
        while low <= max_val {
            if high >= effective_min && low <= max_val {
                return true;
            }
            let Some(next_low) = low.checked_mul(10) else {
                break;
            };
            let Some(next_high) = high.checked_mul(10).and_then(|h| h.checked_add(9)) else {
                break;
            };
            low = next_low;
            high = next_high;
        }
        false
    } else {
        if min_val > 0 {
            return false;
        }
        let pos_val = val.unsigned_abs();
        let target_min = if max_val <= 0 {
            max_val.unsigned_abs()
        } else {
            0
        };
        let target_max = if min_val <= 0 {
            min_val.unsigned_abs()
        } else {
            u64::MAX
        };

        let mut low = pos_val;
        let mut high = pos_val;
        while low <= target_max {
            if high >= target_min && low <= target_max {
                return true;
            }
            let Some(next_low) = low.checked_mul(10) else {
                break;
            };
            let Some(next_high) = high.checked_mul(10).and_then(|h| h.checked_add(9)) else {
                break;
            };
            low = next_low;
            high = next_high;
        }
        false
    }
}

impl IntegerFrameState {
    /// Check whether numeric prefix can potentially satisfy schema bounds.
    #[must_use]
    pub fn is_valid_prefix(&self, prefix: &str) -> bool {
        if prefix == "-" {
            return match self.schema.minimum {
                Some(min) => min <= 0,
                None => true,
            };
        }
        let int_len = prefix.trim_start_matches('-').len();
        if int_len > MAX_INTEGER_DIGITS {
            return false;
        }
        match prefix.parse::<i64>() {
            Ok(val) => {
                can_integer_prefix_reach_range(val, self.schema.minimum, self.schema.maximum)
            }
            Err(err) => {
                tracing::trace!("failed to parse integer prefix '{prefix}': {err}");
                false
            }
        }
    }

    /// Check whether parsed integer satisfies minimum and maximum constraints.
    #[must_use]
    pub fn is_valid_completed(&self) -> bool {
        let val = if self.partial.is_empty() {
            if matches!(self.stage, IntegerStage::Zero) {
                0
            } else {
                return false;
            }
        } else {
            match self.partial.parse::<i64>() {
                Ok(v) => v,
                Err(err) => {
                    tracing::trace!(
                        "failed to parse completed integer '{partial}': {err}",
                        partial = self.partial
                    );
                    return false;
                }
            }
        };
        let min_ok = self.schema.minimum.is_none_or(|min| val >= min);
        let max_ok = self.schema.maximum.is_none_or(|max| val <= max);
        min_ok && max_ok
    }
}

/// State tracking a Number being parsed.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NumberFrameState {
    /// Associated number schema constraints.
    pub schema: NumberSchema,
    /// Current stage of number parsing.
    pub stage: NumberStage,
    /// Accumulated numeric characters.
    pub partial: String,
}

/// Number parsing stage.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum NumberStage {
    /// Expecting optional `-` or first digit.
    Start,
    /// Encountered `-`, expecting first digit.
    Minus,
    /// Encountered `0`.
    Zero,
    /// Inside integer digits `1-9...`.
    IntDigits,
    /// Encountered decimal dot `.`.
    DecimalDot,
    /// Inside fractional digits.
    FracDigits,
    /// Encountered `e` or `E`.
    ExpLetter,
    /// Encountered exponent sign `+` or `-`.
    ExpSign,
    /// Inside exponent digits.
    ExpDigits,
}

impl NumberFrameState {
    /// Check whether numeric prefix can potentially satisfy schema bounds.
    #[must_use]
    pub fn is_valid_prefix(&self, prefix: &str) -> bool {
        if prefix == "-" {
            return self.schema.minimum.unwrap_or(i64::MIN) <= 0;
        }
        if let Some((int_part, frac)) = prefix.split_once('.') {
            let frac_part = frac.split(['e', 'E']).next().unwrap_or(frac);
            if frac_part.len() > MAX_FRACTIONAL_DIGITS {
                return false;
            }
            if !prefix.contains(['e', 'E']) {
                match int_part.parse::<i64>() {
                    Ok(int_val) => {
                        if let Some(min) = self.schema.minimum
                            && int_val < min
                        {
                            return false;
                        }
                        if let Some(max) = self.schema.maximum
                            && int_val > max
                        {
                            return false;
                        }
                    }
                    Err(err) => {
                        tracing::trace!("failed to parse integer part '{int_part}': {err}");
                    }
                }
            }
        }
        if let Some((_, exp)) = prefix.split_once(['e', 'E']) {
            let exp_digits = exp.trim_start_matches(['+', '-']);
            if exp_digits.len() > MAX_EXPONENT_DIGITS {
                return false;
            }
        }
        match prefix.parse::<f64>() {
            Ok(val) => {
                if let Some(max) = self.schema.maximum
                    && max >= 0
                    && val > i64_to_f64_lossy(max)
                {
                    return false;
                }
            }
            Err(err) => {
                tracing::trace!("failed to parse float prefix '{prefix}': {err}");
            }
        }
        if !prefix.contains('.') && !prefix.contains('e') && !prefix.contains('E') {
            let int_len = prefix.trim_start_matches('-').len();
            if int_len > MAX_INTEGER_DIGITS {
                return false;
            }
            match prefix.parse::<i64>() {
                Ok(val) => {
                    return can_integer_prefix_reach_range(
                        val,
                        self.schema.minimum,
                        self.schema.maximum,
                    );
                }
                Err(err) => {
                    tracing::trace!("failed to parse integer prefix '{prefix}': {err}");
                }
            }
        }
        true
    }

    /// Check whether parsed number satisfies minimum and maximum constraints.
    #[must_use]
    pub fn is_valid_completed(&self) -> bool {
        let val = if self.partial.is_empty() {
            if matches!(self.stage, NumberStage::Zero) {
                0.0
            } else {
                return false;
            }
        } else {
            match self.partial.parse::<f64>() {
                Ok(v) => v,
                Err(err) => {
                    tracing::trace!(
                        "failed to parse completed number '{partial}': {err}",
                        partial = self.partial
                    );
                    return false;
                }
            }
        };
        let min_ok = self
            .schema
            .minimum
            .is_none_or(|min| val >= i64_to_f64_lossy(min));
        let max_ok = self
            .schema
            .maximum
            .is_none_or(|max| val <= i64_to_f64_lossy(max));
        min_ok && max_ok
    }
}

fn i64_to_f64_lossy(val: i64) -> f64 {
    let sign = if val < 0 { -1.0 } else { 1.0 };
    let mag = val.unsigned_abs();
    let [b0, b1, b2, b3, b4, b5, b6, b7] = mag.to_le_bytes();
    let abs_f64 = f64::from(u32::from_le_bytes([b4, b5, b6, b7])) * 4_294_967_296.0
        + f64::from(u32::from_le_bytes([b0, b1, b2, b3]));
    sign * abs_f64
}

/// State tracking a Boolean literal being parsed.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum BooleanFrameState {
    /// Expecting `t` or `f`.
    Start,
    /// Matching prefix of `true` (characters consumed so far: 1..=4).
    TruePrefix(u8),
    /// Matching prefix of `false` (characters consumed so far: 1..=5).
    FalsePrefix(u8),
}

/// State tracking a Null literal being parsed.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NullFrameState {
    /// Characters of `null` matched so far (0..=4).
    pub matched_chars: u8,
}

/// State tracking alternative branches in a Union schema (`anyOf` / `oneOf`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UnionFrameState {
    /// Active alternative branch states (each branch is a pushdown frame stack).
    pub branches: Vec<Vec<Frame>>,
}

/// State tracking any generic JSON value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AnyFrameState;

impl Frame {
    /// Initialize a frame from a schema AST node.
    #[must_use]
    pub fn from_schema_node(node: &SchemaNode) -> Self {
        match node {
            SchemaNode::Object(schema) => Self::Object(ObjectFrameState {
                schema: schema.clone(),
                stage: ObjectStage::ExpectOpenOrKeyOrClose,
                emitted_keys: Vec::new(),
                current_key: None,
            }),
            SchemaNode::Array(schema) => Self::Array(ArrayFrameState {
                schema: schema.clone(),
                stage: ArrayStage::ExpectOpenOrElementOrClose,
                item_count: 0,
            }),
            SchemaNode::String(schema) => Self::String(StringFrameState {
                schema: schema.clone(),
                stage: StringStage::ExpectOpenQuote,
                partial: String::new(),
            }),
            SchemaNode::Integer(schema) => Self::Integer(IntegerFrameState {
                schema: schema.clone(),
                stage: IntegerStage::Start,
                partial: String::new(),
            }),
            SchemaNode::Number(schema) => Self::Number(NumberFrameState {
                schema: schema.clone(),
                stage: NumberStage::Start,
                partial: String::new(),
            }),
            SchemaNode::Boolean => Self::Boolean(BooleanFrameState::Start),
            SchemaNode::Null => Self::Null(NullFrameState { matched_chars: 0 }),
            SchemaNode::Union(variants) => {
                let branches = variants
                    .iter()
                    .map(|v| vec![Self::from_schema_node(v)])
                    .collect();
                Self::Union(UnionFrameState { branches })
            }
            SchemaNode::Any => Self::Any(AnyFrameState),
        }
    }
}
