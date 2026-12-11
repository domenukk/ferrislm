#![forbid(unsafe_code)]
//! Headless pure-Rust ECMAScript VM (`boa_engine`) + DOM host bindings (`dom-js` feature flag,
//! `L188.G(4)`).
//!
//! Replaces the ad-hoc pattern interpreter on headless hosts (Linux/Windows/CLI/WASM) with a
//! standards-compliant ECMAScript engine wired to a bounded [`DomTree`] with strict loop-iteration
//! fuel, recursion depth, stack size, host-op count, and DOM memory caps so malicious or infinite
//! scripts (`while (true) {}`, recursion bombs, DOM node floods) fail deterministically.

mod dom_parser;
pub mod dom_tree;
#[cfg(feature = "dom-js")]
mod host_ops;
#[cfg(feature = "dom-js")]
mod js_bootstrap;
#[cfg(feature = "dom-js")]
mod worker;

pub use dom_tree::{
    DEFAULT_MAX_DOM_NODES, DEFAULT_MAX_DOM_TEXT_BYTES, DomNode, DomNodeKind, DomTree,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default maximum ECMAScript loop iterations per evaluation (`while(true){}` fuel limit).
pub const DEFAULT_MAX_LOOP_ITERATIONS: u64 = 100_000;
/// Default maximum ECMAScript call-stack recursion depth.
pub const DEFAULT_MAX_RECURSION_DEPTH: usize = 128;
/// Default maximum ECMAScript VM value-stack slots.
pub const DEFAULT_MAX_STACK_SIZE: usize = 2_048;
/// Default maximum host DOM bridge calls per single evaluation.
pub const DEFAULT_MAX_HOST_OPS: usize = 10_000;
/// Default maximum JavaScript source length accepted per evaluation (512 KiB).
pub const DEFAULT_MAX_SCRIPT_BYTES: usize = 524_288;
/// Maximum number of persistent per-session Boa VM contexts retained in LRU order.
pub const MAX_BOA_SESSIONS: usize = 16;

/// Resource and `DoS` bounds enforced on every headless `boa_engine` execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomJsLimits {
    /// Hard loop-iteration fuel limit (`boa_engine::vm::RuntimeLimits::set_loop_iteration_limit`).
    pub max_loop_iterations: u64,
    /// Hard function recursion limit (`set_recursion_limit`).
    pub max_recursion_depth: usize,
    /// Hard VM stack-slot limit (`set_stack_size_limit`).
    pub max_stack_size: usize,
    /// Hard count of `__flmHostDispatch` DOM bridge calls per single evaluation.
    pub max_host_ops: usize,
    /// Maximum DOM nodes stored inside a session's [`DomTree`].
    pub max_dom_nodes: usize,
    /// Maximum cumulative text bytes stored inside a session's [`DomTree`].
    pub max_dom_text_bytes: usize,
    /// Maximum source length (bytes) accepted in a single script evaluation.
    pub max_script_bytes: usize,
}

impl Default for DomJsLimits {
    fn default() -> Self {
        Self {
            max_loop_iterations: DEFAULT_MAX_LOOP_ITERATIONS,
            max_recursion_depth: DEFAULT_MAX_RECURSION_DEPTH,
            max_stack_size: DEFAULT_MAX_STACK_SIZE,
            max_host_ops: DEFAULT_MAX_HOST_OPS,
            max_dom_nodes: DEFAULT_MAX_DOM_NODES,
            max_dom_text_bytes: DEFAULT_MAX_DOM_TEXT_BYTES,
            max_script_bytes: DEFAULT_MAX_SCRIPT_BYTES,
        }
    }
}

/// Typed failure returned by headless `boa_engine` DOM JavaScript evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DomJsError {
    /// Script exceeded [`DomJsLimits::max_loop_iterations`] (e.g. `while (true) {}`).
    #[error("FuelExhausted: JavaScript loop iteration limit ({limit}) exceeded")]
    FuelExhausted {
        /// Configured iteration ceiling that was tripped.
        limit: u64,
    },
    /// Script exceeded [`DomJsLimits::max_recursion_depth`].
    #[error("RecursionLimitExceeded: JavaScript recursion depth limit ({limit}) exceeded")]
    RecursionLimitExceeded {
        /// Configured recursion ceiling that was tripped.
        limit: usize,
    },
    /// Script exceeded [`DomJsLimits::max_stack_size`].
    #[error("StackLimitExceeded: JavaScript stack size limit ({limit}) exceeded")]
    StackLimitExceeded {
        /// Configured stack ceiling that was tripped.
        limit: usize,
    },
    /// Script exceeded [`DomJsLimits::max_host_ops`].
    #[error("HostOpLimitExceeded: DOM host operation budget ({limit}) exceeded")]
    HostOpLimitExceeded {
        /// Configured host-op ceiling that was tripped.
        limit: usize,
    },
    /// Script exceeded a DOM node, text-byte, or script-byte memory cap.
    #[error("MemoryLimitExceeded: {details}")]
    MemoryLimitExceeded {
        /// Diagnostic explaining which memory budget was exceeded.
        details: String,
    },
    /// ECMAScript parse error or uncaught runtime exception.
    #[error("{0}")]
    ScriptError(String),
    /// Feature `dom-js` is not compiled into this binary.
    #[error("dom-js feature disabled")]
    FeatureDisabled,
}

/// Resets the persistent headless `boa_engine` DOM VM for `session` from its current `html_source`.
pub fn reset_dom_js_session(session: &mut crate::tools::webview::WebViewSession) {
    #[cfg(feature = "dom-js")]
    worker::reset_document_impl(session, DomJsLimits::default());
    #[cfg(not(feature = "dom-js"))]
    {
        tracing::trace!(
            session_id = %session.session_id,
            "dom-js feature disabled; skipping boa_engine reset"
        );
    }
}

/// Evaluates `script` inside `session`'s headless `boa_engine` DOM VM under explicit [`DomJsLimits`].
///
/// # Errors
/// Returns a typed [`DomJsError`] if the script hits fuel, recursion, stack, host-op, or memory
/// limits, throws an uncaught JS error, or `dom-js` is disabled.
pub fn evaluate_dom_js_with_limits(
    session: &mut crate::tools::webview::WebViewSession,
    script: &str,
    limits: DomJsLimits,
) -> Result<String, DomJsError> {
    #[cfg(feature = "dom-js")]
    {
        worker::eval_script_impl(session, script, limits)
    }
    #[cfg(not(feature = "dom-js"))]
    {
        tracing::trace!(
            session_id = %session.session_id,
            script_len = script.len(),
            max_loops = limits.max_loop_iterations,
            "dom-js feature disabled; cannot evaluate script via boa_engine"
        );
        Err(DomJsError::FeatureDisabled)
    }
}

/// Dispatches a real DOM click event (invoking `addEventListener('click', ...)` closures AND
/// inline `onclick` handlers) inside `session`'s headless `boa_engine` VM.
///
/// # Errors
/// Returns [`DomJsError`] if any click listener hits resource limits or throws.
pub fn dispatch_dom_js_click(
    session: &mut crate::tools::webview::WebViewSession,
    selector: Option<&str>,
    limits: DomJsLimits,
) -> Result<bool, DomJsError> {
    #[cfg(feature = "dom-js")]
    {
        worker::dispatch_click_impl(session, selector, limits)
    }
    #[cfg(not(feature = "dom-js"))]
    {
        tracing::trace!(
            session_id = %session.session_id,
            ?selector,
            max_loops = limits.max_loop_iterations,
            "dom-js feature disabled; cannot dispatch click via boa_engine"
        );
        Err(DomJsError::FeatureDisabled)
    }
}

/// Updates an `<input>`/`<textarea>` value and dispatches `input` + `change` events inside
/// `session`'s headless `boa_engine` VM.
///
/// # Errors
/// Returns [`DomJsError`] if any listener hits resource limits or throws.
pub fn dispatch_dom_js_input(
    session: &mut crate::tools::webview::WebViewSession,
    selector: &str,
    value: &str,
    limits: DomJsLimits,
) -> Result<bool, DomJsError> {
    #[cfg(feature = "dom-js")]
    {
        worker::dispatch_input_impl(session, selector, value, limits)
    }
    #[cfg(not(feature = "dom-js"))]
    {
        tracing::trace!(
            session_id = %session.session_id,
            selector,
            value_len = value.len(),
            max_loops = limits.max_loop_iterations,
            "dom-js feature disabled; cannot dispatch input via boa_engine"
        );
        Err(DomJsError::FeatureDisabled)
    }
}

/// Releases the persistent `boa_engine` VM associated with `session_id`.
pub fn close_dom_js_session(session_id: &str) {
    #[cfg(feature = "dom-js")]
    worker::close_session_impl(session_id);
    #[cfg(not(feature = "dom-js"))]
    {
        tracing::trace!(
            session_id,
            "dom-js feature disabled; no boa_engine session to close"
        );
    }
}
