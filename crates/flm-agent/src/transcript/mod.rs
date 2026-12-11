#![forbid(unsafe_code)]
//! Golden transcript testing framework, scripted `MockBackend`, and diff verifier.
//!
//! Provides deterministic JSONL replay, event stream normalization, and regression
//! verification (< 50 MB peak RSS, GPU-free).

pub mod harness;
pub mod script;

pub use harness::{
    FinishedEventDto, NormalizedEventDto, TranscriptHarness, normalize_event_to_json,
    normalize_outcome_to_json,
};
pub use script::{DirectiveKind, MockScriptBackend, ScriptDirective};
