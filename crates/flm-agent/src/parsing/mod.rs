//! Incremental tool-call parsers, dialects, JSON repair, and grammar automaton (`L113.B.1`).

pub mod commands;
pub mod grammar_automaton;
/// Incremental streaming tool-call parser and JSON repair.
pub mod parser;
/// JSON Schema validator for tool arguments (`L72.A.2`).
pub mod schema_validator;
/// Streaming token and tool parsing primitives.
pub mod stream;

pub use commands::*;
pub use grammar_automaton::*;
pub use parser::*;
