#![forbid(unsafe_code)]
//! Finite-state JSON automaton validating token streams against compiled schemas.

pub use super::frames::*;
use crate::constrained::{
    constants::{
        CHAR_B, CHAR_BACKSLASH, CHAR_CLOSE_BRACE, CHAR_CLOSE_BRACKET, CHAR_COLON, CHAR_COMMA,
        CHAR_CR, CHAR_DOT, CHAR_EXP_LOWER, CHAR_EXP_UPPER, CHAR_F, CHAR_MINUS, CHAR_N,
        CHAR_NEWLINE, CHAR_OPEN_BRACE, CHAR_OPEN_BRACKET, CHAR_PLUS, CHAR_QUOTE, CHAR_R,
        CHAR_SLASH, CHAR_SPACE, CHAR_T, CHAR_TAB, CHAR_U, LEN_FALSE, LEN_NULL, LEN_TRUE,
        LITERAL_FALSE, LITERAL_NULL, LITERAL_TRUE, UNICODE_ESCAPE_HEX_DIGITS,
    },
    schema::{ArraySchema, CompiledSchema, NumberSchema, ObjectSchema, StringSchema},
};

/// Check if character is valid JSON whitespace.
#[must_use]
pub const fn is_json_whitespace(ch: char) -> bool {
    matches!(ch, CHAR_SPACE | CHAR_TAB | CHAR_NEWLINE | CHAR_CR)
}

/// Discrete snapshot of the automaton pushdown state.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AutomatonState {
    /// Hierarchy of open parser frames.
    pub frames: Vec<Frame>,
    /// Whether generation has reached a valid accepting termination point.
    pub is_accepting: bool,
    /// Whether the automaton entered an irrecoverable syntax error state.
    pub is_error: bool,
    /// Active GBNF pushdown stacks when evaluating context-free grammars (`L143.C.1`).
    pub gbnf: Option<crate::grammar::GbnfState>,
}

/// Deterministic Pushdown Automaton evaluating JSON Schemas against token sequences.
#[derive(Debug, Clone)]
pub struct JsonAutomaton {
    schema: CompiledSchema,
}

impl JsonAutomaton {
    /// Construct a new automaton for the given compiled schema.
    #[must_use]
    pub const fn new(schema: CompiledSchema) -> Self {
        Self { schema }
    }

    /// Return the initial start state of the automaton.
    #[must_use]
    pub fn initial_state(&self) -> AutomatonState {
        let initial_frame = Frame::from_schema_node(&self.schema.root);
        AutomatonState {
            frames: vec![initial_frame],
            is_accepting: false,
            is_error: false,
            gbnf: None,
        }
    }

    /// Check if the state is accepting (i.e. valid complete JSON matching schema).
    #[must_use]
    pub fn is_accepting(&self, state: &AutomatonState) -> bool {
        if state.is_error {
            return false;
        }
        if state.is_accepting || state.frames.is_empty() {
            return true;
        }
        Self::is_frame_stack_accepting(&state.frames)
    }

    fn is_frame_stack_accepting(frames: &[Frame]) -> bool {
        if frames.is_empty() {
            return true;
        }
        if frames.len() == 1 {
            match frames.first() {
                Some(Frame::Integer(int_st)) => {
                    matches!(int_st.stage, IntegerStage::Zero | IntegerStage::Digits)
                        && int_st.is_valid_completed()
                }
                Some(Frame::Number(num_st)) => {
                    matches!(
                        num_st.stage,
                        NumberStage::Zero
                            | NumberStage::IntDigits
                            | NumberStage::FracDigits
                            | NumberStage::ExpDigits
                    ) && num_st.is_valid_completed()
                }
                Some(Frame::Union(union_st)) => union_st
                    .branches
                    .iter()
                    .any(|b| Self::is_frame_stack_accepting(b)),
                _ => false,
            }
        } else {
            false
        }
    }

    /// Transition automaton by one character.
    #[must_use]
    pub fn transition_char(&self, state: &AutomatonState, ch: char) -> Option<AutomatonState> {
        if state.is_error {
            return None;
        }
        if state.is_accepting || state.frames.is_empty() {
            if is_json_whitespace(ch) {
                return Some(state.clone());
            }
            return None;
        }

        let mut next_state = state.clone();
        let frame = next_state.frames.pop()?;
        self.step_frame(&mut next_state, frame, ch)
    }

    /// Transition automaton by a full string slice.
    #[must_use]
    pub fn transition_str(&self, state: &AutomatonState, text: &str) -> Option<AutomatonState> {
        let mut curr = state.clone();
        for ch in text.chars() {
            curr = self.transition_char(&curr, ch)?;
        }
        Some(curr)
    }

    fn step_frame(
        &self,
        state: &mut AutomatonState,
        frame: Frame,
        ch: char,
    ) -> Option<AutomatonState> {
        match frame {
            Frame::Object(obj) => Self::step_object_frame(state, obj, ch),
            Frame::Array(arr) => self.step_array_frame(state, arr, ch),
            Frame::String(str_st) => Self::step_string_frame(state, str_st, ch),
            Frame::Integer(int_st) => self.step_integer_frame(state, int_st, ch),
            Frame::Number(num_st) => self.step_number_frame(state, num_st, ch),
            Frame::Boolean(bool_st) => Self::step_boolean_frame(state, bool_st, ch),
            Frame::Null(null_st) => Self::step_null_frame(state, null_st, ch),
            Frame::Union(union_st) => self.step_union_frame(state, union_st, ch),
            Frame::Any(any_st) => Self::step_any_frame(state, any_st, ch),
        }
    }

    fn step_object_frame(
        state: &mut AutomatonState,
        obj: ObjectFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        match &obj.stage {
            ObjectStage::ExpectOpenOrKeyOrClose => {
                Self::step_object_expect_open_or_key_or_close(state, obj, ch)
            }
            ObjectStage::ExpectKeyOrClose => Self::step_object_expect_key_or_close(state, obj, ch),
            ObjectStage::ExpectKey => Self::step_object_expect_key(state, obj, ch),
            ObjectStage::InsideKey { .. } | ObjectStage::InsideKeyEscaped { .. } => {
                Self::step_object_inside_key(state, obj, ch)
            }
            ObjectStage::ExpectColon => Self::step_object_expect_colon(state, obj, ch),
            ObjectStage::ExpectValue => None,
            ObjectStage::ExpectCommaOrClose => {
                Self::step_object_expect_comma_or_close(state, obj, ch)
            }
        }
    }

    fn step_object_expect_open_or_key_or_close(
        state: &mut AutomatonState,
        mut obj: ObjectFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if is_json_whitespace(ch) {
            state.frames.push(Frame::Object(obj));
            return Some(state.clone());
        }
        if ch == CHAR_OPEN_BRACE {
            obj.stage = ObjectStage::ExpectKeyOrClose;
            state.frames.push(Frame::Object(obj));
            return Some(state.clone());
        }
        None
    }

    fn step_object_expect_key_or_close(
        state: &mut AutomatonState,
        mut obj: ObjectFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if is_json_whitespace(ch) {
            state.frames.push(Frame::Object(obj));
            return Some(state.clone());
        }
        if ch == CHAR_QUOTE {
            obj.stage = ObjectStage::InsideKey {
                partial: String::new(),
            };
            state.frames.push(Frame::Object(obj));
            return Some(state.clone());
        }
        if ch == CHAR_CLOSE_BRACE && obj.can_close() {
            notify_value_completed(&mut state.frames, &mut state.is_accepting);
            return Some(state.clone());
        }
        None
    }

    fn step_object_expect_key(
        state: &mut AutomatonState,
        mut obj: ObjectFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if is_json_whitespace(ch) {
            state.frames.push(Frame::Object(obj));
            return Some(state.clone());
        }
        if ch == CHAR_QUOTE {
            obj.stage = ObjectStage::InsideKey {
                partial: String::new(),
            };
            state.frames.push(Frame::Object(obj));
            return Some(state.clone());
        }
        None
    }

    fn step_object_inside_key(
        state: &mut AutomatonState,
        mut obj: ObjectFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        match &obj.stage {
            ObjectStage::InsideKeyEscaped { partial } => {
                let unescaped = Self::unescape_json_char(ch)?;
                let mut candidate = partial.clone();
                candidate.push(unescaped);
                if obj.is_valid_key_prefix(&candidate) {
                    obj.stage = ObjectStage::InsideKey { partial: candidate };
                    state.frames.push(Frame::Object(obj));
                    return Some(state.clone());
                }
                None
            }
            ObjectStage::InsideKey { partial } => {
                let partial_str = partial.clone();
                if ch == CHAR_BACKSLASH {
                    obj.stage = ObjectStage::InsideKeyEscaped {
                        partial: partial_str,
                    };
                    state.frames.push(Frame::Object(obj));
                    return Some(state.clone());
                }
                if ch == CHAR_QUOTE {
                    if obj.is_valid_completed_key(&partial_str) {
                        obj.current_key = Some(partial_str);
                        obj.stage = ObjectStage::ExpectColon;
                        state.frames.push(Frame::Object(obj));
                        return Some(state.clone());
                    }
                    return None;
                }
                if ch < CHAR_SPACE {
                    return None;
                }
                let mut candidate = partial_str;
                candidate.push(ch);
                if obj.is_valid_key_prefix(&candidate) {
                    obj.stage = ObjectStage::InsideKey { partial: candidate };
                    state.frames.push(Frame::Object(obj));
                    return Some(state.clone());
                }
                None
            }
            _ => None,
        }
    }

    fn step_object_expect_colon(
        state: &mut AutomatonState,
        mut obj: ObjectFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if is_json_whitespace(ch) {
            state.frames.push(Frame::Object(obj));
            return Some(state.clone());
        }
        if ch == CHAR_COLON {
            obj.stage = ObjectStage::ExpectValue;
            let sub_node = obj.resolve_property_schema();
            let child_frame = Frame::from_schema_node(&sub_node);
            state.frames.push(Frame::Object(obj));
            state.frames.push(child_frame);
            return Some(state.clone());
        }
        None
    }

    fn step_object_expect_comma_or_close(
        state: &mut AutomatonState,
        mut obj: ObjectFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if is_json_whitespace(ch) {
            state.frames.push(Frame::Object(obj));
            return Some(state.clone());
        }
        if ch == CHAR_COMMA && obj.can_add_more_properties() {
            obj.stage = ObjectStage::ExpectKey;
            state.frames.push(Frame::Object(obj));
            return Some(state.clone());
        }
        if ch == CHAR_CLOSE_BRACE && obj.can_close() {
            notify_value_completed(&mut state.frames, &mut state.is_accepting);
            return Some(state.clone());
        }
        None
    }

    fn step_array_frame(
        &self,
        state: &mut AutomatonState,
        arr: ArrayFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        match arr.stage {
            ArrayStage::ExpectOpenOrElementOrClose => {
                Self::step_array_expect_open_or_elem_or_close(state, arr, ch)
            }
            ArrayStage::ExpectElementOrClose => {
                self.step_array_expect_elem_or_close(state, arr, ch)
            }
            ArrayStage::ExpectElement => self.step_array_expect_elem(state, arr, ch),
            ArrayStage::ExpectCommaOrClose => {
                Self::step_array_expect_comma_or_close(state, arr, ch)
            }
        }
    }

    fn step_array_expect_open_or_elem_or_close(
        state: &mut AutomatonState,
        mut arr: ArrayFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if is_json_whitespace(ch) {
            state.frames.push(Frame::Array(arr));
            return Some(state.clone());
        }
        if ch == CHAR_OPEN_BRACKET {
            arr.stage = ArrayStage::ExpectElementOrClose;
            state.frames.push(Frame::Array(arr));
            return Some(state.clone());
        }
        None
    }

    fn step_array_expect_elem_or_close(
        &self,
        state: &mut AutomatonState,
        arr: ArrayFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if is_json_whitespace(ch) {
            state.frames.push(Frame::Array(arr));
            return Some(state.clone());
        }
        if ch == CHAR_CLOSE_BRACKET && arr.can_close() {
            notify_value_completed(&mut state.frames, &mut state.is_accepting);
            return Some(state.clone());
        }
        self.push_array_item(state, arr, ch)
    }

    fn step_array_expect_elem(
        &self,
        state: &mut AutomatonState,
        arr: ArrayFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if is_json_whitespace(ch) {
            state.frames.push(Frame::Array(arr));
            return Some(state.clone());
        }
        self.push_array_item(state, arr, ch)
    }

    fn step_array_expect_comma_or_close(
        state: &mut AutomatonState,
        mut arr: ArrayFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if is_json_whitespace(ch) {
            state.frames.push(Frame::Array(arr));
            return Some(state.clone());
        }
        if ch == CHAR_COMMA && arr.can_add_item() {
            arr.stage = ArrayStage::ExpectElement;
            state.frames.push(Frame::Array(arr));
            return Some(state.clone());
        }
        if ch == CHAR_CLOSE_BRACKET && arr.can_close() {
            notify_value_completed(&mut state.frames, &mut state.is_accepting);
            return Some(state.clone());
        }
        None
    }

    fn push_array_item(
        &self,
        state: &mut AutomatonState,
        mut arr: ArrayFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if !arr.can_add_item() {
            return None;
        }
        arr.stage = ArrayStage::ExpectCommaOrClose;
        let sub_node = arr.item_schema();
        let child_frame = Frame::from_schema_node(&sub_node);
        state.frames.push(Frame::Array(arr));
        state.frames.push(child_frame);
        self.transition_char(state, ch)
    }

    fn step_string_frame(
        state: &mut AutomatonState,
        str_st: StringFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        match str_st.stage {
            StringStage::ExpectOpenQuote => Self::step_string_expect_open_quote(state, str_st, ch),
            StringStage::InsideContent => Self::step_string_inside_content(state, str_st, ch),
            StringStage::Escaped => Self::step_string_escaped(state, str_st, ch),
            StringStage::UnicodeEscape { .. } => {
                Self::step_string_unicode_escape(state, str_st, ch)
            }
        }
    }

    fn step_string_expect_open_quote(
        state: &mut AutomatonState,
        mut str_st: StringFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if is_json_whitespace(ch) {
            state.frames.push(Frame::String(str_st));
            return Some(state.clone());
        }
        if ch == CHAR_QUOTE {
            str_st.stage = StringStage::InsideContent;
            state.frames.push(Frame::String(str_st));
            return Some(state.clone());
        }
        None
    }

    fn step_string_inside_content(
        state: &mut AutomatonState,
        mut str_st: StringFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if ch == CHAR_QUOTE {
            if str_st.is_valid_completed() {
                notify_value_completed(&mut state.frames, &mut state.is_accepting);
                return Some(state.clone());
            }
            return None;
        }
        if ch == CHAR_BACKSLASH {
            str_st.stage = StringStage::Escaped;
            state.frames.push(Frame::String(str_st));
            return Some(state.clone());
        }
        if ch < CHAR_SPACE {
            return None;
        }
        let mut candidate = str_st.partial.clone();
        candidate.push(ch);
        if str_st.is_valid_prefix(&candidate) {
            str_st.partial = candidate;
            state.frames.push(Frame::String(str_st));
            return Some(state.clone());
        }
        None
    }

    const fn unescape_json_char(ch: char) -> Option<char> {
        match ch {
            CHAR_QUOTE => Some('"'),
            CHAR_BACKSLASH => Some('\\'),
            CHAR_SLASH => Some('/'),
            CHAR_B => Some('\x08'),
            CHAR_F => Some('\x0C'),
            CHAR_N => Some('\n'),
            CHAR_R => Some('\r'),
            CHAR_T => Some('\t'),
            _ => None,
        }
    }

    fn step_string_escaped(
        state: &mut AutomatonState,
        mut str_st: StringFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if let Some(unescaped) = Self::unescape_json_char(ch) {
            let mut candidate = str_st.partial.clone();
            candidate.push(unescaped);
            if str_st.is_valid_prefix(&candidate) {
                str_st.partial = candidate;
                str_st.stage = StringStage::InsideContent;
                state.frames.push(Frame::String(str_st));
                return Some(state.clone());
            }
            return None;
        }
        if ch == CHAR_U {
            str_st.stage = StringStage::UnicodeEscape {
                remaining_hex: UNICODE_ESCAPE_HEX_DIGITS,
            };
            state.frames.push(Frame::String(str_st));
            return Some(state.clone());
        }
        None
    }

    fn step_string_unicode_escape(
        state: &mut AutomatonState,
        mut str_st: StringFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        let StringStage::UnicodeEscape { remaining_hex } = &mut str_st.stage else {
            return None;
        };
        if ch.is_ascii_hexdigit() {
            str_st.partial.push(ch);
            if *remaining_hex > 1 {
                *remaining_hex -= 1;
            } else {
                str_st.stage = StringStage::InsideContent;
            }
            state.frames.push(Frame::String(str_st));
            return Some(state.clone());
        }
        None
    }

    fn step_integer_frame(
        &self,
        state: &mut AutomatonState,
        int_st: IntegerFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        match int_st.stage {
            IntegerStage::Start => Self::step_integer_start(state, int_st, ch),
            IntegerStage::Minus => Self::step_integer_minus(state, int_st, ch),
            IntegerStage::Zero => self.step_integer_zero(state, &int_st, ch),
            IntegerStage::Digits => self.step_integer_digits(state, int_st, ch),
        }
    }

    fn step_integer_start(
        state: &mut AutomatonState,
        mut int_st: IntegerFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if is_json_whitespace(ch) {
            state.frames.push(Frame::Integer(int_st));
            return Some(state.clone());
        }
        if ch == CHAR_MINUS && int_st.is_valid_prefix("-") {
            int_st.stage = IntegerStage::Minus;
            "-".clone_into(&mut int_st.partial);
            state.frames.push(Frame::Integer(int_st));
            return Some(state.clone());
        }
        if ch == '0' && int_st.is_valid_prefix("0") {
            int_st.stage = IntegerStage::Zero;
            "0".clone_into(&mut int_st.partial);
            state.frames.push(Frame::Integer(int_st));
            return Some(state.clone());
        }
        if ch.is_ascii_digit() && ch != '0' {
            let s = ch.to_string();
            if int_st.is_valid_prefix(&s) {
                int_st.stage = IntegerStage::Digits;
                int_st.partial = s;
                state.frames.push(Frame::Integer(int_st));
                return Some(state.clone());
            }
        }
        None
    }

    fn step_integer_minus(
        state: &mut AutomatonState,
        mut int_st: IntegerFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if ch == '0' && int_st.is_valid_prefix("-0") {
            int_st.stage = IntegerStage::Zero;
            "-0".clone_into(&mut int_st.partial);
            state.frames.push(Frame::Integer(int_st));
            return Some(state.clone());
        }
        if ch.is_ascii_digit() && ch != '0' {
            let s = format!("-{ch}");
            if int_st.is_valid_prefix(&s) {
                int_st.stage = IntegerStage::Digits;
                int_st.partial = s;
                state.frames.push(Frame::Integer(int_st));
                return Some(state.clone());
            }
        }
        None
    }

    fn step_integer_zero(
        &self,
        state: &mut AutomatonState,
        int_st: &IntegerFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if int_st.is_valid_completed() {
            notify_value_completed(&mut state.frames, &mut state.is_accepting);
            return self.transition_char(state, ch);
        }
        None
    }

    fn step_integer_digits(
        &self,
        state: &mut AutomatonState,
        mut int_st: IntegerFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if ch.is_ascii_digit() {
            let mut candidate = int_st.partial.clone();
            candidate.push(ch);
            if int_st.is_valid_prefix(&candidate) {
                int_st.partial = candidate;
                state.frames.push(Frame::Integer(int_st));
                return Some(state.clone());
            }
            return None;
        }
        if int_st.is_valid_completed() {
            notify_value_completed(&mut state.frames, &mut state.is_accepting);
            return self.transition_char(state, ch);
        }
        None
    }

    fn step_number_frame(
        &self,
        state: &mut AutomatonState,
        num_st: NumberFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        match num_st.stage {
            NumberStage::Start => Self::step_number_start(state, num_st, ch),
            NumberStage::Minus => Self::step_number_minus(state, num_st, ch),
            NumberStage::Zero | NumberStage::IntDigits => {
                self.step_number_int_digits(state, num_st, ch)
            }
            NumberStage::DecimalDot => Self::step_number_dot(state, num_st, ch),
            NumberStage::FracDigits => self.step_number_frac_digits(state, num_st, ch),
            NumberStage::ExpLetter => Self::step_number_exp_letter(state, num_st, ch),
            NumberStage::ExpSign => Self::step_number_exp_sign(state, num_st, ch),
            NumberStage::ExpDigits => self.step_number_exp_digits(state, num_st, ch),
        }
    }

    fn step_number_start(
        state: &mut AutomatonState,
        mut num_st: NumberFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if is_json_whitespace(ch) {
            state.frames.push(Frame::Number(num_st));
            return Some(state.clone());
        }
        if ch == CHAR_MINUS && num_st.is_valid_prefix("-") {
            num_st.stage = NumberStage::Minus;
            "-".clone_into(&mut num_st.partial);
            state.frames.push(Frame::Number(num_st));
            return Some(state.clone());
        }
        if ch == '0' && num_st.is_valid_prefix("0") {
            num_st.stage = NumberStage::Zero;
            "0".clone_into(&mut num_st.partial);
            state.frames.push(Frame::Number(num_st));
            return Some(state.clone());
        }
        if ch.is_ascii_digit() && ch != '0' {
            let s = ch.to_string();
            if num_st.is_valid_prefix(&s) {
                num_st.stage = NumberStage::IntDigits;
                num_st.partial = s;
                state.frames.push(Frame::Number(num_st));
                return Some(state.clone());
            }
        }
        None
    }

    fn step_number_minus(
        state: &mut AutomatonState,
        mut num_st: NumberFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if ch == '0' && num_st.is_valid_prefix("-0") {
            num_st.stage = NumberStage::Zero;
            "-0".clone_into(&mut num_st.partial);
            state.frames.push(Frame::Number(num_st));
            return Some(state.clone());
        }
        if ch.is_ascii_digit() && ch != '0' {
            let s = format!("-{ch}");
            if num_st.is_valid_prefix(&s) {
                num_st.stage = NumberStage::IntDigits;
                num_st.partial = s;
                state.frames.push(Frame::Number(num_st));
                return Some(state.clone());
            }
        }
        None
    }

    fn step_number_int_digits(
        &self,
        state: &mut AutomatonState,
        mut num_st: NumberFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if ch.is_ascii_digit() && matches!(num_st.stage, NumberStage::IntDigits) {
            let mut candidate = num_st.partial.clone();
            candidate.push(ch);
            if num_st.is_valid_prefix(&candidate) {
                num_st.partial = candidate;
                state.frames.push(Frame::Number(num_st));
                return Some(state.clone());
            }
            return None;
        }
        if ch == CHAR_DOT {
            let mut candidate = num_st.partial.clone();
            candidate.push(CHAR_DOT);
            if num_st.is_valid_prefix(&candidate) {
                num_st.stage = NumberStage::DecimalDot;
                num_st.partial = candidate;
                state.frames.push(Frame::Number(num_st));
                return Some(state.clone());
            }
            return None;
        }
        if ch == CHAR_EXP_LOWER || ch == CHAR_EXP_UPPER {
            num_st.stage = NumberStage::ExpLetter;
            num_st.partial.push(ch);
            state.frames.push(Frame::Number(num_st));
            return Some(state.clone());
        }
        if num_st.is_valid_completed() {
            notify_value_completed(&mut state.frames, &mut state.is_accepting);
            return self.transition_char(state, ch);
        }
        None
    }

    fn step_number_dot(
        state: &mut AutomatonState,
        mut num_st: NumberFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if ch.is_ascii_digit() {
            let mut candidate = num_st.partial.clone();
            candidate.push(ch);
            if num_st.is_valid_prefix(&candidate) {
                num_st.stage = NumberStage::FracDigits;
                num_st.partial = candidate;
                state.frames.push(Frame::Number(num_st));
                return Some(state.clone());
            }
        }
        None
    }

    fn step_number_frac_digits(
        &self,
        state: &mut AutomatonState,
        mut num_st: NumberFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if ch.is_ascii_digit() {
            let mut candidate = num_st.partial.clone();
            candidate.push(ch);
            if num_st.is_valid_prefix(&candidate) {
                num_st.partial = candidate;
                state.frames.push(Frame::Number(num_st));
                return Some(state.clone());
            }
            return None;
        }
        if ch == CHAR_EXP_LOWER || ch == CHAR_EXP_UPPER {
            num_st.stage = NumberStage::ExpLetter;
            num_st.partial.push(ch);
            state.frames.push(Frame::Number(num_st));
            return Some(state.clone());
        }
        if num_st.is_valid_completed() {
            notify_value_completed(&mut state.frames, &mut state.is_accepting);
            return self.transition_char(state, ch);
        }
        None
    }

    fn step_number_exp_letter(
        state: &mut AutomatonState,
        mut num_st: NumberFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if ch == CHAR_PLUS || ch == CHAR_MINUS {
            num_st.stage = NumberStage::ExpSign;
            num_st.partial.push(ch);
            state.frames.push(Frame::Number(num_st));
            return Some(state.clone());
        }
        if ch.is_ascii_digit() {
            num_st.stage = NumberStage::ExpDigits;
            num_st.partial.push(ch);
            state.frames.push(Frame::Number(num_st));
            return Some(state.clone());
        }
        None
    }

    fn step_number_exp_sign(
        state: &mut AutomatonState,
        mut num_st: NumberFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if ch.is_ascii_digit() {
            num_st.stage = NumberStage::ExpDigits;
            num_st.partial.push(ch);
            state.frames.push(Frame::Number(num_st));
            return Some(state.clone());
        }
        None
    }

    fn step_number_exp_digits(
        &self,
        state: &mut AutomatonState,
        mut num_st: NumberFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if ch.is_ascii_digit() {
            let mut candidate = num_st.partial.clone();
            candidate.push(ch);
            if num_st.is_valid_prefix(&candidate) {
                num_st.partial = candidate;
                state.frames.push(Frame::Number(num_st));
                return Some(state.clone());
            }
            return None;
        }
        if num_st.is_valid_completed() {
            notify_value_completed(&mut state.frames, &mut state.is_accepting);
            return self.transition_char(state, ch);
        }
        None
    }

    fn step_boolean_frame(
        state: &mut AutomatonState,
        bool_st: BooleanFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        match bool_st {
            BooleanFrameState::Start => {
                if is_json_whitespace(ch) {
                    state.frames.push(Frame::Boolean(bool_st));
                    return Some(state.clone());
                }
                if ch == CHAR_T {
                    state
                        .frames
                        .push(Frame::Boolean(BooleanFrameState::TruePrefix(1)));
                    return Some(state.clone());
                }
                if ch == CHAR_F {
                    state
                        .frames
                        .push(Frame::Boolean(BooleanFrameState::FalsePrefix(1)));
                    return Some(state.clone());
                }
                None
            }
            BooleanFrameState::TruePrefix(len) => {
                let idx = len as usize;
                if let Some(expected_char) = LITERAL_TRUE.chars().nth(idx)
                    && ch == expected_char
                {
                    let next_len = len.saturating_add(1);
                    if next_len as usize == LEN_TRUE {
                        notify_value_completed(&mut state.frames, &mut state.is_accepting);
                    } else {
                        state
                            .frames
                            .push(Frame::Boolean(BooleanFrameState::TruePrefix(next_len)));
                    }
                    return Some(state.clone());
                }
                None
            }
            BooleanFrameState::FalsePrefix(len) => {
                let idx = len as usize;
                if let Some(expected_char) = LITERAL_FALSE.chars().nth(idx)
                    && ch == expected_char
                {
                    let next_len = len.saturating_add(1);
                    if next_len as usize == LEN_FALSE {
                        notify_value_completed(&mut state.frames, &mut state.is_accepting);
                    } else {
                        state
                            .frames
                            .push(Frame::Boolean(BooleanFrameState::FalsePrefix(next_len)));
                    }
                    return Some(state.clone());
                }
                None
            }
        }
    }

    fn step_null_frame(
        state: &mut AutomatonState,
        mut null_st: NullFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if null_st.matched_chars == 0 && is_json_whitespace(ch) {
            state.frames.push(Frame::Null(null_st));
            return Some(state.clone());
        }
        let idx = null_st.matched_chars as usize;
        if let Some(expected_char) = LITERAL_NULL.chars().nth(idx)
            && ch == expected_char
        {
            null_st.matched_chars = null_st.matched_chars.saturating_add(1);
            if null_st.matched_chars as usize == LEN_NULL {
                notify_value_completed(&mut state.frames, &mut state.is_accepting);
            } else {
                state.frames.push(Frame::Null(null_st));
            }
            return Some(state.clone());
        }
        None
    }

    fn step_union_frame(
        &self,
        state: &mut AutomatonState,
        union_st: UnionFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if union_st.branches.is_empty() {
            return None;
        }

        let mut next_branches = Vec::new();
        let mut consumed_completed = false;
        let mut delegated_completed = false;

        for branch in union_st.branches {
            let can_delegate = !is_json_whitespace(ch) && Self::is_frame_stack_accepting(&branch);

            let sub_state = AutomatonState {
                frames: branch,
                is_accepting: false,
                is_error: false,
                gbnf: None,
            };

            if let Some(next_sub) = self.transition_char(&sub_state, ch) {
                if next_sub.is_accepting || next_sub.frames.is_empty() {
                    consumed_completed = true;
                } else {
                    next_branches.push(next_sub.frames);
                }
            } else if can_delegate {
                delegated_completed = true;
            }
        }

        if !next_branches.is_empty() {
            state.frames.push(Frame::Union(UnionFrameState {
                branches: next_branches,
            }));
            return Some(state.clone());
        }

        if consumed_completed {
            notify_value_completed(&mut state.frames, &mut state.is_accepting);
            return Some(state.clone());
        }

        if delegated_completed {
            notify_value_completed(&mut state.frames, &mut state.is_accepting);
            return self.transition_char(state, ch);
        }

        None
    }

    fn step_any_frame(
        state: &mut AutomatonState,
        any_st: AnyFrameState,
        ch: char,
    ) -> Option<AutomatonState> {
        if is_json_whitespace(ch) {
            state.frames.push(Frame::Any(any_st));
            return Some(state.clone());
        }
        if ch == CHAR_OPEN_BRACE {
            let obj_st = Frame::Object(ObjectFrameState {
                schema: ObjectSchema {
                    properties: Vec::new(),
                    required: Vec::new(),
                    additional_properties: true,
                },
                stage: ObjectStage::ExpectKeyOrClose,
                emitted_keys: Vec::new(),
                current_key: None,
            });
            state.frames.push(obj_st);
            return Some(state.clone());
        }
        if ch == CHAR_OPEN_BRACKET {
            let arr_st = Frame::Array(ArrayFrameState {
                schema: ArraySchema {
                    items: None,
                    min_items: None,
                    max_items: None,
                },
                stage: ArrayStage::ExpectElementOrClose,
                item_count: 0,
            });
            state.frames.push(arr_st);
            return Some(state.clone());
        }
        Self::step_any_frame_scalars(state, ch)
    }

    fn step_any_frame_scalars(state: &mut AutomatonState, ch: char) -> Option<AutomatonState> {
        if ch == CHAR_QUOTE {
            let str_st = Frame::String(StringFrameState {
                schema: StringSchema {
                    enum_values: None,
                    const_value: None,
                    min_length: None,
                    max_length: None,
                },
                stage: StringStage::InsideContent,
                partial: String::new(),
            });
            state.frames.push(str_st);
            return Some(state.clone());
        }
        if ch == CHAR_T {
            state
                .frames
                .push(Frame::Boolean(BooleanFrameState::TruePrefix(1)));
            return Some(state.clone());
        }
        if ch == CHAR_F {
            state
                .frames
                .push(Frame::Boolean(BooleanFrameState::FalsePrefix(1)));
            return Some(state.clone());
        }
        if ch == CHAR_N {
            state
                .frames
                .push(Frame::Null(NullFrameState { matched_chars: 1 }));
            return Some(state.clone());
        }
        Self::step_any_frame_numeric(state, ch)
    }

    fn step_any_frame_numeric(state: &mut AutomatonState, ch: char) -> Option<AutomatonState> {
        if ch == CHAR_MINUS {
            state.frames.push(Frame::Number(NumberFrameState {
                schema: NumberSchema::default(),
                stage: NumberStage::Minus,
                partial: "-".to_owned(),
            }));
            return Some(state.clone());
        }
        if ch == '0' {
            state.frames.push(Frame::Number(NumberFrameState {
                schema: NumberSchema::default(),
                stage: NumberStage::Zero,
                partial: "0".to_owned(),
            }));
            return Some(state.clone());
        }
        if ch.is_ascii_digit() {
            state.frames.push(Frame::Number(NumberFrameState {
                schema: NumberSchema::default(),
                stage: NumberStage::IntDigits,
                partial: ch.to_string(),
            }));
            return Some(state.clone());
        }
        None
    }
}

fn notify_value_completed(frames: &mut Vec<Frame>, is_accepting: &mut bool) {
    if frames.is_empty() {
        *is_accepting = true;
        return;
    }

    if let Some(parent) = frames.last_mut() {
        match parent {
            Frame::Object(obj) if obj.stage == ObjectStage::ExpectValue => {
                if let Some(k) = obj.current_key.take() {
                    obj.emitted_keys.push(k);
                }
                obj.stage = ObjectStage::ExpectCommaOrClose;
            }
            Frame::Array(arr) => {
                arr.item_count = arr.item_count.saturating_add(1);
                arr.stage = ArrayStage::ExpectCommaOrClose;
            }
            Frame::Any(_) => {
                frames.pop();
                notify_value_completed(frames, is_accepting);
            }
            _ => {}
        }
    }
}
