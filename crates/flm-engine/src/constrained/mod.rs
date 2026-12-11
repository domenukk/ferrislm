#![forbid(unsafe_code)]
//! Constrained decoding via JSON Schema pushdown automata and token bitmasking.
//!
//! Provides:
//! - [`AllowedTokensMask`]: Per-state 157k vocabulary allowed-token bitmask (~19.2 KiB).
//! - [`CompiledSchema`]: Strongly typed JSON Schema AST compiled from JSON or strings.
//! - [`JsonAutomaton`]: Pushdown state machine translating schemas into token transitions.
//! - [`SchemaConstraint`]: Interned, stateful logits processor masking disallowed logits with `-inf`.
//! - [`SchemaConstraintCache`]: Cache interning allowed token masks per automaton state.
//! - [`VocabTokens`]: Fast pre-decoded vocabulary lookup table.

pub mod automaton;
pub mod cache;
pub mod constants;
pub mod constraint;
pub mod frames;
pub mod mask;
pub mod schema;
pub mod thinking_dfa;

pub use automaton::{AutomatonState, JsonAutomaton};
pub use cache::{SchemaConstraintCache, VocabTokens};
pub use constants::{
    BITS_PER_BYTE, BITS_PER_U64, DEFAULT_VOCAB_SIZE_BAILING, ESTIMATED_BYTES_PER_STATE_157K,
};
pub use constraint::{ConstraintState, GrammarGateState, GrammarPhase, SchemaConstraint};
pub use frames::*;
pub use mask::AllowedTokensMask;
pub use schema::{
    ArraySchema, CompiledSchema, IntegerSchema, NumberSchema, ObjectSchema, SchemaNode,
    StringSchema,
};
pub use thinking_dfa::{
    AC_ALPHABET_SIZE, AcNode, AhoCorasickAutomaton, DEFAULT_THINKING_DELIMITERS,
    DEFAULT_THINKING_OPEN_DELIMITERS, MAX_UTF8_CONTINUATION_TOKENS, ReasoningBudget,
    ReasoningBudgetState, ThinkingDfa, ThinkingPhase,
};
